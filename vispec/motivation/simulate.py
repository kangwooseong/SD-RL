"""Offline replay of draft budgets from the recorded trees (CPU only, numpy only).

Why this is exact (up to floating point and score ties)
  At temperature 0 the target's output is its greedy sequence o_0, o_1, ... whatever the
  draft does. A draft-and-verify cycle is rooted at some o_p; the draft tree built there
  depends only on the committed prefix, and the trace stage stored the complete
  depth-``dmax`` tree for every p. The tree of a smaller budget (depth d, total_token n)
  is a subset of it: the first top_k + d * top_k**2 candidates, of which the n - 1 with
  the highest cumulative score are verified. The cycle accepts as many tokens as the
  greedy continuation o_{p+1}, o_{p+2}, ... stays inside that subset.

  So for every position p and every path depth j we store the rank of the greedy-path
  candidate inside the depth-d tree (``Trace.ranks``); the number of accepted tokens of
  any (d, n) is then a count of ranks below n - 1.

Time comes from a linear cost model fitted on the profile stage (``CostModel``):
    draft  = w0 + w1 * levels + w2 * size + w3 * prev_tokens
    verify = v0 + v1 * size   + v2 * ctx_len / 1000
The simulated numbers are only as good as that model; report.py validates them against
the measured sweep before using them.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

ABSENT = np.iinfo(np.int32).max  # rank of a path node that is not in the tree


# --------------------------------------------------------------------------- traces
@dataclass
class Trace:
    sample_id: str
    prompt_len: int
    n_img: int
    top_k: int
    dmax: int
    max_new_tokens: int
    greedy: np.ndarray  # known greedy tokens o_0 .. (ends with EOS if it was reached)
    eos_pos: Optional[int]  # index of EOS in greedy
    n_trees: int
    ranks: np.ndarray  # [P, dmax + 1, dmax + 1] int32, see path_ranks
    frontier: np.ndarray  # [P, dmax + 1] best cumulative log-prob of every level
    gv: Optional[np.ndarray] = None
    info: dict = field(default_factory=dict)  # index row (meta, image statistics, ...)

    @property
    def limit(self):
        """A cycle that leaves more than this many committed tokens ends the generation."""
        return min(self.max_new_tokens, self.n_trees - 2)

    @property
    def last_position(self):
        """Largest root position a real run can reach."""
        return self.eos_pos if self.eos_pos is not None and self.eos_pos <= self.limit else self.limit


def level_bounds(top_k, dmax):
    """Number of candidates of a depth-d tree, d = 0..dmax."""
    return np.array([top_k + d * top_k * top_k for d in range(dmax + 1)])


def path_ranks(greedy, node_tokens, node_scores, node_parent, top_k, dmax):
    """ranks[p, j, d]: rank (0 = best) of the candidate matching o_{p+j+1} among the
    candidates of the depth-d tree rooted at o_p, or ABSENT.

    Ties in the cumulative score are broken by the candidate index, which keeps a parent
    ahead of its child (a child can tie with its parent in half precision). torch.topk
    does not promise that order, so decisions that sit exactly on a tie are approximate.
    """
    n_pos = node_tokens.shape[0]
    bounds = level_bounds(top_k, dmax)
    index = np.arange(node_tokens.shape[1])
    ranks = np.full((n_pos, dmax + 1, dmax + 1), ABSENT, dtype=np.int32)
    for p in range(n_pos):
        tok, score, parent = node_tokens[p], node_scores[p], node_parent[p]
        node = -1  # the root
        for j in range(dmax + 1):
            if p + j + 1 >= len(greedy):
                break
            children = index[:top_k] if j == 0 else np.flatnonzero(parent == node + 1)
            hit = children[tok[children] == greedy[p + j + 1]]
            if hit.size == 0:
                break
            node = int(hit[0])
            better = (score > score[node]) | ((score == score[node]) & (index < node))
            ahead = np.cumsum(better)
            # the candidate at path depth j + 1 exists in trees with at least j expansions
            ranks[p, j, j:] = ahead[bounds[j:] - 1]
    return ranks


def frontier_scores(node_scores, top_k, dmax):
    """[P, dmax + 1]: highest cumulative log-prob among the candidates of every level."""
    bounds = np.concatenate(([0], level_bounds(top_k, dmax)))
    return np.stack([node_scores[:, bounds[i]:bounds[i + 1]].max(axis=1) for i in range(dmax + 1)], axis=1)


def make_trace(sample_id, out_tokens, roots, node_tokens, node_scores, node_parent, prompt_len,
               n_img, top_k, dmax, eos_id, max_new_tokens, gv=None, info=None):
    out_tokens = np.asarray(out_tokens)
    roots = np.asarray(roots)
    eos = np.flatnonzero(out_tokens == eos_id)
    if eos.size:
        eos_pos = int(eos[0])
        greedy = out_tokens[: eos_pos + 1]
    else:
        eos_pos = None
        greedy = roots  # includes the pending token after the last committed one
    return Trace(
        sample_id=str(sample_id), prompt_len=int(prompt_len), n_img=int(n_img), top_k=int(top_k),
        dmax=int(dmax), max_new_tokens=int(max_new_tokens), greedy=greedy, eos_pos=eos_pos,
        n_trees=int(node_tokens.shape[0]),
        ranks=path_ranks(greedy, node_tokens, node_scores, node_parent, int(top_k), int(dmax)),
        frontier=frontier_scores(node_scores, int(top_k), int(dmax)),
        gv=None if gv is None or len(gv) == 0 else np.asarray(gv, dtype=np.float32),
        info=info or {},
    )


def load_trace(npz_path, info=None):
    with np.load(npz_path) as z:
        return make_trace(
            (info or {}).get("sample_id", npz_path), z["out_tokens"], z["roots"], z["node_tokens"],
            z["node_scores"], z["node_parent"], int(z["prompt_len"]), int(z["n_img"]), int(z["top_k"]),
            int(z["dmax"]), int(z["eos_id"]), int(z["max_new_tokens"]), z["gv"], info,
        )


# --------------------------------------------------------------------------- budgets
@dataclass
class Budgets:
    """A list of (depth, total_token) budgets with their effective verification size."""

    depth: np.ndarray
    total_token: np.ndarray
    size: np.ndarray  # draft nodes actually verified

    @classmethod
    def grid(cls, depths, sizes, top_k):
        pairs = [(d, n) for d in depths for n in sizes]
        return cls.from_pairs(pairs, top_k)

    @classmethod
    def from_pairs(cls, pairs, top_k):
        depth = np.array([d for d, _ in pairs], dtype=np.int64)
        total = np.array([n for _, n in pairs], dtype=np.int64)
        size = np.minimum(total - 1, top_k + depth * top_k * top_k)
        return cls(depth, total, size)

    def __len__(self):
        return len(self.depth)

    def index(self, depth, total_token):
        hit = np.flatnonzero((self.depth == depth) & (self.total_token == total_token))
        if hit.size == 0:
            raise KeyError((depth, total_token))
        return int(hit[0])

    def keys(self):
        return [f"d{d}_n{n}" for d, n in zip(self.depth, self.total_token)]


def accept_table(trace, budgets):
    """[P, C]: draft tokens accepted at every position under every budget."""
    if budgets.depth.max() > trace.dmax:
        raise ValueError(f"budget depth {budgets.depth.max()} exceeds the traced depth {trace.dmax}")
    ranks = trace.ranks[:, :, budgets.depth]  # [P, J, C]
    return (ranks < budgets.size[None, None, :]).sum(axis=1).astype(np.int32)


# --------------------------------------------------------------------------- cost
def _robust_lstsq(X, y, rounds=2, k=5.0):
    """Least squares that drops gross outliers (GC pauses, page faults) and refits."""
    keep = np.ones(len(y), dtype=bool)
    w = np.linalg.lstsq(X, y, rcond=None)[0]
    for _ in range(rounds):
        res = y - X @ w
        mad = np.median(np.abs(res[keep] - np.median(res[keep]))) * 1.4826 + 1e-12
        keep = np.abs(res - np.median(res[keep])) <= k * mad
        if keep.sum() < X.shape[1] + 1:
            break
        w = np.linalg.lstsq(X[keep], y[keep], rcond=None)[0]
    res = y[keep] - X[keep] @ w
    tot = ((y[keep] - y[keep].mean()) ** 2).sum() + 1e-18
    return w, {"n": int(len(y)), "n_used": int(keep.sum()), "r2": float(1 - (res ** 2).sum() / tot),
               "mae_ms": float(np.abs(res).mean() * 1e3), "mean_ms": float(y[keep].mean() * 1e3)}


@dataclass
class CostModel:
    draft_w: np.ndarray  # w0, w1 (per level), w2 (per verified node), w3 (per committed token)
    verify_w: np.ndarray  # v0, v1 (per verified node), v2 (per 1000 context tokens)
    stats: dict = field(default_factory=dict)

    @classmethod
    def fit(cls, cycles):
        """cycles: rows [levels, size, prev_tokens, ctx_len, n_tokens, t_draft, t_verify, first]."""
        r = np.asarray(cycles, dtype=np.float64)
        if r.ndim != 2 or len(r) < 32:
            raise ValueError("not enough profiled cycles to fit the cost model")
        later = r[r[:, 7] == 0]  # the first tree of a generation also encodes the prompt
        Xd = np.column_stack([np.ones(len(later)), later[:, 0], later[:, 1], later[:, 2]])
        Xv = np.column_stack([np.ones(len(r)), r[:, 1], r[:, 3] / 1000.0])
        draft_w, sd = _robust_lstsq(Xd, later[:, 5])
        verify_w, sv = _robust_lstsq(Xv, r[:, 6])
        return cls(draft_w, verify_w, {"draft": sd, "verify": sv})

    def draft(self, levels, size, prev_tokens):
        w = self.draft_w
        return w[0] + w[1] * levels + w[2] * size + w[3] * prev_tokens

    def verify(self, size, ctx_len):
        v = self.verify_w
        return v[0] + v[1] * size + v[2] * ctx_len / 1000.0

    def tree_part(self, levels, size):
        """Part of the draft time that depends on the budget of the tree being built."""
        return self.draft_w[1] * levels + self.draft_w[2] * size

    def to_dict(self):
        return {"draft_w": [float(x) for x in self.draft_w], "verify_w": [float(x) for x in self.verify_w],
                "stats": self.stats}


def prefix_base(profile_rows, cost):
    """Per prompt: time before the first cycle minus the budget-dependent part of the first tree.

    profile_rows: rows of cycles.jsonl. Returns ({sample_id: seconds}, fallback) where
    fallback(prompt_len) is a linear fit for prompts that were not profiled.
    """
    per_sample, lens, vals = {}, [], []
    for row in profile_rows:
        if row.get("prefix") is None or not row["cycles"]:
            continue
        first = row["cycles"][0]
        base = row["prefix"] - cost.tree_part(first[0], first[1])
        per_sample.setdefault(str(row["sample_id"]), []).append(base)
        lens.append(row["prompt_len"])
        vals.append(base)
    per_sample = {k: float(np.median(v)) for k, v in per_sample.items()}
    if len(vals) >= 2 and np.ptp(lens) > 0:
        slope, intercept = np.polyfit(np.asarray(lens, float), np.asarray(vals, float), 1)
    else:
        slope, intercept = 0.0, float(np.mean(vals)) if vals else 0.0
    return per_sample, lambda prompt_len: float(intercept + slope * prompt_len)


# --------------------------------------------------------------------------- replay
@dataclass
class Rollout:
    positions: np.ndarray  # root position of every cycle
    actions: np.ndarray  # budget index of every cycle
    accepted: np.ndarray  # draft tokens accepted by every cycle
    n_out: int  # generated tokens (up to and including EOS)

    @property
    def cycles(self):
        return len(self.positions)


def rollout(trace, acc, action_of):
    """Replay a policy given as a table position -> budget index (constant for a fixed budget)."""
    eos, limit = trace.eos_pos, trace.limit
    pos, act, got = [], [], []
    p = 0
    while True:
        c = int(action_of[p])
        a = int(acc[p, c])
        pos.append(p)
        act.append(c)
        got.append(a)
        hit_eos = eos is not None and p + a >= eos
        if hit_eos or p + a + 1 > limit:
            break
        p += a + 1
    n_out = eos + 1 if hit_eos else p + a + 1
    return Rollout(np.array(pos), np.array(act), np.array(got), int(n_out))


def rollout_time(trace, ro, budgets, cost, prefix, final_tree=None):
    """Simulated wall time of a rollout.

    Every cycle pays: the budget-dependent part of its tree, the verification, and the
    fixed + catch-up part of the next tree (which is always built, also after the last
    cycle). ``final_tree`` is the budget-dependent part of that last, unused tree.
    """
    d = budgets.depth[ro.actions]
    m = budgets.size[ro.actions]
    per_cycle = (cost.tree_part(d, m) + cost.verify(m, trace.prompt_len + ro.positions)
                 + cost.draft(0, 0, ro.accepted + 1))
    if final_tree is None:
        final_tree = cost.tree_part(d[-1], m[-1])
    return float(prefix + per_cycle.sum() + final_tree)


def oracle(trace, acc, budgets, cost, allowed=None):
    """Hindsight-optimal budget per cycle (dynamic programme over root positions).

    Minimises the simulated time of the whole generation knowing, for every position,
    how many tokens each budget would get accepted. No causal policy can be faster under
    the cost model, so this is an upper bound for a learned controller.
    Returns (table position -> budget index, simulated decode time without the prefix).
    """
    allowed = np.arange(len(budgets)) if allowed is None else np.asarray(allowed)
    d, m = budgets.depth[allowed], budgets.size[allowed]
    eos, limit, last = trace.eos_pos, trace.limit, trace.last_position
    fixed = cost.tree_part(d, m) + cost.verify(m, trace.prompt_len) + cost.draft(0, 0, 1)
    final = float(cost.tree_part(d, m).min())  # cheapest possible unused last tree
    value = np.full(last + 2, np.inf)
    best = np.zeros(last + 1, dtype=np.int64)
    for p in range(last, -1, -1):
        a = acc[p, allowed]
        nxt = p + a + 1
        stop = nxt > limit
        if eos is not None:
            stop |= p + a >= eos
        future = np.where(stop, final, value[np.minimum(nxt, last + 1)])
        total = fixed + cost.verify_w[2] * p / 1000.0 + cost.draft_w[3] * a + future
        j = int(np.argmin(total))
        value[p] = total[j]
        best[p] = allowed[j]
    return best, float(value[0])


def confidence_rule(trace, budgets, total_token, log_tau, max_depth, min_depth=1):
    """Causal baseline: keep expanding while the best frontier path has probability >= tau.

    After expansion i (i >= min_depth) the tree stops growing when the highest cumulative
    log-probability among the candidates created by that expansion is below log_tau, or
    when i == max_depth. The verification size is fixed. Returns position -> budget index.
    """
    front = trace.frontier[:, 1:max_depth + 1]  # level created by expansion 1..max_depth
    below = front < log_tau
    below[:, :min_depth - 1] = False
    depth = np.where(below.any(axis=1), below.argmax(axis=1) + 1, max_depth)
    lookup = {int(dd): budgets.index(int(dd), total_token) for dd in np.unique(depth)}
    return np.array([lookup[int(dd)] for dd in depth], dtype=np.int64)
