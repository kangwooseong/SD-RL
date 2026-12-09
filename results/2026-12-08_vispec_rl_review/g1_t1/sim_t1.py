"""CPU library for the G1 (T = 1) analyses: traces, T = 1 cost model, per-cycle cost matrices.

Reuses vispec.motivation.simulate (Trace, ranks, accept_table, rollout, confidence_rule). The
only structural change from the T = 0 simulator is that a cycle's time is a full matrix
C[position, budget] instead of a closed form, because ViSpec's T > 0 verification has a cost
that depends on the realised accepted length and on the number of root-to-leaf paths of the
verified tree (Python loop with host syncs, vispec/model/utils.py evaluate_posterior):

  C[p, b] = tree_part(d_b, m_b, L[p, b])                         budget-dependent draft time of the tree
          + verify(m_b, ctx_p, a[p, b] + 1, L[p, b])            target forward + acceptance + KV update
          + draft_fixed(a[p, b] + 1)                            fixed + catch-up part of the next tree
  final unused tree after the last cycle: tree_part(d, m, L) of the last budget (as in simulate.py)

with a[p, b] the accepted draft tokens (sampled continuation inside the budget's tree) and
L[p, b] the number of leaves of that tree (computed from the stored scores and parents). With
the 'base' cost form (no ntok / leaves terms) this reproduces simulate.rollout_time exactly.
"""

import glob
import json
import os
from dataclasses import dataclass, field

import numpy as np

ROOT = "/ceph_data/jsh030809/SD-RL"
SPLITS = os.path.join(ROOT, "results/2026-11-25_oracle_rl/splits.json")
T0_RUN = os.path.join(ROOT, "vispec_data/motivation/main")
T1_RUN = os.path.join(ROOT, "vispec_data/review_20261208/g1_t1/main")
LIVE = os.path.join(ROOT, "vispec_data/checklist/main")
DATASETS = ("coco_caption", "sqa", "textvqa", "docvqa")
EVAL_SPLITS = ("test", "unused")

import sys  # noqa: E402

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from vispec.motivation.simulate import (Budgets, CostModel, _robust_lstsq, accept_table,  # noqa: E402
                                        level_bounds, load_trace, prefix_base, rollout)
from vispec.motivation.store import read_jsonl  # noqa: E402


# --------------------------------------------------------------------------- traces
def split_of(dataset, splits_path=SPLITS):
    spec = json.load(open(splits_path))["datasets"].get(dataset, {})
    return {str(s): k for k in ("train", "val", "test") for s in spec.get(k, [])}


def trace_index(run_dir, dataset, seed_index=0):
    rows = {}
    for f in sorted(glob.glob(os.path.join(run_dir, dataset, "trace", "index*.jsonl"))):
        for r in read_jsonl(f):
            if int(r.get("seed_index", 0)) == seed_index:
                rows[str(r["sample_id"])] = r
    return rows


@dataclass
class TraceT1:
    """A simulate.Trace plus what the T = 1 analysis needs."""

    trace: object
    path: str
    split: str
    dataset: str
    leaves: np.ndarray = None  # [P, n_depths, n_sizes] for the grid it was computed on
    grid: tuple = None  # (depths, sizes)
    extra: dict = field(default_factory=dict)


def load_traces(run_dir, dataset, splits_path=SPLITS, seed_index=0, keep=None, limit=None):
    """All traces of a dataset with their split ("unused" = traced but in no split)."""
    labels = split_of(dataset, splits_path)
    out = []
    for sid, row in sorted(trace_index(run_dir, dataset, seed_index).items(),
                           key=lambda kv: kv[1].get("index", 0)):
        split = labels.get(sid, "unused")
        if keep is not None and split not in keep:
            continue
        path = os.path.join(run_dir, dataset, "trace", row["file"])
        if not os.path.exists(path):
            continue
        out.append(TraceT1(load_trace(path, row), path, split, dataset))
        if limit and len(out) >= limit:
            break
    return out


# --------------------------------------------------------------------------- leaves
def leaves_table(node_scores, node_parent, top_k, depths, sizes):
    """L[p, i, j]: root-to-leaf paths of ViSpec's tree for (depths[i], sizes[j]) at position p.

    ViSpec keeps the total_token - 1 candidates with the highest cumulative score among the
    first top_k + d * top_k**2 (ties: lower index first, as in simulate.path_ranks); leaves =
    selected - distinct non-root parents of selected nodes (cnets_ours.topK_genrate: leaf_num).
    """
    P = node_scores.shape[0]
    out = np.zeros((P, len(depths), len(sizes)), np.int32)
    if P == 0:
        return out
    bounds = level_bounds(top_k, max(depths))
    rows = np.arange(P)[:, None]
    for i, d in enumerate(depths):
        n = int(bounds[d])
        order = np.argsort(-node_scores[:, :n], axis=1, kind="stable")
        par = np.take_along_axis(node_parent[:, :n].astype(np.int64), order, axis=1)
        pos = np.broadcast_to(np.arange(n), par.shape)
        first = np.full((P, node_parent.shape[1] + 2), n, np.int64)
        np.minimum.at(first, (np.broadcast_to(rows, par.shape), par), pos)
        is_first = (np.take_along_axis(first, par, axis=1) == pos) & (par > 0)
        internal = np.cumsum(is_first, axis=1)
        for j, tt in enumerate(sizes):
            m = min(int(tt) - 1, n)
            out[:, i, j] = m - internal[:, m - 1]
    return out


def attach_leaves(t1, depths, sizes):
    with np.load(t1.path) as z:
        scores, parents = z["node_scores"], z["node_parent"]
    t1.leaves = leaves_table(scores, parents, t1.trace.top_k, list(depths), list(sizes))
    t1.grid = (tuple(depths), tuple(sizes))
    return t1


def leaves_for(t1, budgets):
    """[P, C] leaves of every budget in a Budgets object (grid must contain them)."""
    depths, sizes = t1.grid
    di = np.array([depths.index(int(d)) for d in budgets.depth])
    si = np.array([sizes.index(int(n)) for n in budgets.total_token])
    return t1.leaves[:, di, si]


# --------------------------------------------------------------------------- cost
FEATURES = {
    "one": lambda c: np.ones(len(c)),
    "levels": lambda c: c[:, 0],
    "size": lambda c: c[:, 1],
    "prev": lambda c: c[:, 2],
    "ctx_k": lambda c: c[:, 3] / 1000.0,
    "ntok": lambda c: c[:, 4],
    "leaves": lambda c: c[:, 8],
    "leaves_x_ntok": lambda c: c[:, 8] * c[:, 4],
}
FORMS = {
    "base": (("one", "levels", "size", "prev"), ("one", "size", "ctx_k")),
    "ntok": (("one", "levels", "size", "prev"), ("one", "size", "ctx_k", "ntok")),
    "ext": (("one", "levels", "size", "prev", "leaves"), ("one", "size", "ctx_k", "ntok", "leaves")),
    "ext2": (("one", "levels", "size", "prev", "leaves"), ("one", "size", "ctx_k", "ntok", "leaves", "leaves_x_ntok")),
}


@dataclass
class CostT1:
    form: str
    draft_names: tuple
    draft_w: np.ndarray
    verify_names: tuple
    verify_w: np.ndarray
    stats: dict = field(default_factory=dict)

    def _w(self, names, w, key):
        return float(w[names.index(key)]) if key in names else 0.0

    def tree_part(self, levels, size, leaves):
        n, w = self.draft_names, self.draft_w
        return self._w(n, w, "levels") * levels + self._w(n, w, "size") * size + self._w(n, w, "leaves") * leaves

    def draft_fixed(self, prev):
        n, w = self.draft_names, self.draft_w
        return self._w(n, w, "one") + self._w(n, w, "prev") * prev

    def verify(self, size, ctx, ntok, leaves):
        n, w = self.verify_names, self.verify_w
        return (self._w(n, w, "one") + self._w(n, w, "size") * size + self._w(n, w, "ctx_k") * ctx / 1000.0
                + self._w(n, w, "ntok") * ntok + self._w(n, w, "leaves") * leaves
                + self._w(n, w, "leaves_x_ntok") * leaves * ntok)

    def as_base(self):
        """vispec.motivation.simulate.CostModel with the base terms (for prefix_base)."""
        d = [self._w(self.draft_names, self.draft_w, k) for k in ("one", "levels", "size", "prev")]
        v = [self._w(self.verify_names, self.verify_w, k) for k in ("one", "size", "ctx_k")]
        return CostModel(np.array(d), np.array(v), self.stats)

    def to_dict(self):
        return {"form": self.form, "draft": dict(zip(self.draft_names, map(float, self.draft_w))),
                "verify": dict(zip(self.verify_names, map(float, self.verify_w))), "stats": self.stats}

    @classmethod
    def from_motivation(cls, cm):
        """Wrap a simulate.CostModel (T = 0 form)."""
        return cls("base", FORMS["base"][0], np.asarray(cm.draft_w, float), FORMS["base"][1],
                   np.asarray(cm.verify_w, float), dict(cm.stats))


def fit_cost(cycles, form="ext"):
    """cycles: rows [levels, size, prev, ctx, ntok, t_draft, t_verify, first(, leaves, tdepth)]."""
    r = np.asarray(cycles, dtype=np.float64)
    dn, vn = FORMS[form]
    if r.shape[1] < 9 and ("leaves" in dn or "leaves" in vn):
        raise ValueError(f"form {form} needs the leaves column (profile_t1 rows)")
    later = r[r[:, 7] == 0]
    Xd = np.column_stack([FEATURES[k](later) for k in dn])
    Xv = np.column_stack([FEATURES[k](r) for k in vn])
    dw, sd = _robust_lstsq(Xd, later[:, 5])
    vw, sv = _robust_lstsq(Xv, r[:, 6])
    return CostT1(form, dn, dw, vn, vw, {"draft": sd, "verify": sv, "n_cycles": int(len(r))})


def fit_cost_auto(cycles):
    """'ext' when its leaves weights are >= 0 (more paths cannot make a cycle cheaper), else 'ntok'."""
    ext = fit_cost(cycles, "ext")
    bad = [w for names, ws in ((ext.draft_names, ext.draft_w), (ext.verify_names, ext.verify_w))
           for n, w in zip(names, ws) if n == "leaves" and w < 0]
    if not bad:
        ext.stats["auto_choice"] = "ext"
        return ext
    alt = fit_cost(cycles, "ntok")
    alt.stats["auto_choice"] = f"ntok (ext had negative leaves weights {[round(float(b) * 1e3, 4) for b in bad]} ms)"
    return alt


def profile_cycles(rows, temperature=None, modes=None, ids=None):
    out = []
    for row in rows:
        if temperature is not None and abs(float(row.get("temperature", 0.0)) - temperature) > 1e-6:
            continue
        if modes is not None and row.get("mode") not in modes:
            continue
        if ids is not None and str(row["sample_id"]) not in ids:
            continue
        out += row["cycles"]
    return out


def motivation_cost(dataset, train_only=True, splits_path=SPLITS):
    """The 11-23 T = 0 cost model of a dataset (fit as oracle_train does: train prompts only)."""
    rows = read_jsonl(os.path.join(T0_RUN, dataset, "cycles.jsonl"))
    if train_only:
        ids = {s for s, k in split_of(dataset, splits_path).items() if k == "train"}
        rows = [r for r in rows if str(r["sample_id"]) in ids]
    cm = CostModel.fit([c for r in rows for c in r["cycles"]])
    return CostT1.from_motivation(cm), rows


def prefix_function(dataset, splits_path=SPLITS):
    """Per-prompt time before the first cycle (minus the first tree's budget part), from the
    11-23 T = 0 profile of all prompts (vision encoding + prefill do not depend on T)."""
    cost, _ = motivation_cost(dataset, train_only=False, splits_path=splits_path)
    rows = read_jsonl(os.path.join(T0_RUN, dataset, "cycles.jsonl"))
    per, fallback = prefix_base(rows, cost.as_base())
    return lambda t: max(0.0, per.get(str(t.sample_id), fallback(t.prompt_len)))


def load_cost(dataset, source, t1_run=T1_RUN, form="auto", splits_path=SPLITS):
    """source: 'gpu4_t1' (T = 1 random passes of profile_t1), 'gpu4_t0' (T = 0 random pass of
    profile_t1), 'motivation_t0' (11-23 profile, train prompts), or a path to a cycles_t1.jsonl."""
    if source == "motivation_t0":
        return motivation_cost(dataset, True, splits_path)[0]
    path = source if source.endswith(".jsonl") else os.path.join(t1_run, dataset, "cycles_t1.jsonl")
    rows = read_jsonl(path)
    temp = 0.0 if source == "gpu4_t0" else 1.0
    # every pass at this temperature (fixed default + random budgets), as the T = 0 motivation fit
    cyc = profile_cycles(rows, temperature=temp)
    return fit_cost_auto(cyc) if form == "auto" else fit_cost(cyc, form)


# --------------------------------------------------------------------------- per-trace simulation
class SimTrace:
    """Cost matrix and accepted lengths of one trace for a list of budgets."""

    def __init__(self, t1, budgets, cost, prefix):
        self.t1, self.trace, self.budgets, self.cost, self.prefix = t1, t1.trace, budgets, cost, float(prefix)
        tr = self.trace
        self.acc = accept_table(tr, budgets)  # [P, C]
        P = self.acc.shape[0]
        L = leaves_for(t1, budgets) if t1.leaves is not None else np.zeros_like(self.acc)
        self.L = L
        ctx = tr.prompt_len + np.arange(P)[:, None]
        d, m = budgets.depth[None, :], budgets.size[None, :]
        self.tree = cost.tree_part(d, m, L)
        self.C = self.tree + cost.verify(m, ctx, self.acc + 1, L) + cost.draft_fixed(self.acc + 1)

    def run(self, table):
        """Rollout of a position -> budget-index table. Returns (Rollout, wall seconds)."""
        ro = rollout(self.trace, self.acc, table)
        t = self.prefix + self.C[ro.positions, ro.actions].sum() + self.tree[ro.positions[-1], ro.actions[-1]]
        return ro, float(t)

    def fixed(self, j):
        return self.run(np.full(self.acc.shape[0], j))

    def dp_oracle(self, allowed=None):
        """Hindsight-optimal budget per cycle (DP over root positions), as simulate.oracle."""
        tr = self.trace
        allowed = np.arange(len(self.budgets)) if allowed is None else np.asarray(allowed)
        eos, limit, last = tr.eos_pos, tr.limit, tr.last_position
        final = float(self.tree[: last + 1][:, allowed].min())
        value = np.full(last + 2, np.inf)
        best = np.zeros(self.acc.shape[0], dtype=np.int64)
        for p in range(last, -1, -1):
            a = self.acc[p, allowed]
            nxt = p + a + 1
            stop = nxt > limit
            if eos is not None:
                stop |= p + a >= eos
            future = np.where(stop, final, value[np.minimum(nxt, last + 1)])
            total = self.C[p, allowed] + future
            j = int(np.argmin(total))
            value[p] = total[j]
            best[p] = allowed[j]
        return best

    def myopic(self, allowed=None):
        """One-cycle clairvoyant: per position the budget with the most tokens per second this cycle."""
        allowed = np.arange(len(self.budgets)) if allowed is None else np.asarray(allowed)
        a = self.acc[:, allowed]
        return allowed[np.argmax((a + 1) / self.C[:, allowed], axis=1)]


def confidence_table(sim, total_token, log_tau, max_depth):
    from vispec.motivation.simulate import confidence_rule

    return confidence_rule(sim.trace, sim.budgets, total_token, log_tau, max_depth)


# --------------------------------------------------------------------------- statistics
def strat_boot_ratio(groups, n_boot=10000, seed=0):
    """groups: list of (num [n], den [n]) per dataset (paired prompts). Statistic: pooled over
    datasets, 100 * (sum_d mean(num_d) / sum_d mean(den_d) ... ) is not used; we report the
    mean over prompts of all datasets: 100 * (mean(num) / mean(den) - 1), resampling prompts
    within every dataset. Returns (point, lo, hi, lo90, hi90)."""
    rng = np.random.default_rng(seed)
    num = np.concatenate([g[0] for g in groups])
    den = np.concatenate([g[1] for g in groups])
    point = 100 * (num.mean() / den.mean() - 1)
    offs = np.cumsum([0] + [len(g[0]) for g in groups])
    stats = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([offs[k] + rng.integers(0, len(g[0]), len(g[0])) for k, g in enumerate(groups)])
        stats[b] = 100 * (num[idx].mean() / den[idx].mean() - 1)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    lo90, hi90 = np.percentile(stats, [5, 95])
    return float(point), float(lo), float(hi), float(lo90), float(hi90)


def fmt_ci(t):
    return f"{t[0]:+.2f}% [{t[1]:+.2f}, {t[2]:+.2f}]"
