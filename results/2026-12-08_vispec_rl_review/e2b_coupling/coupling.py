"""E2b: inter-cycle cost coupling on ViSpec depth-only trace episodes (CPU, numpy only).

Reusable module (no process-title setup here). Builds on vispec.rl.oracle_train episodes:
depth 1..6 at total_token 20 (19 verified nodes), per-dataset cost model fitted on the
11-25 train split, per-prompt prefix as in the 11-25 oracle RL work.

Carry-over mechanisms (state g = integer carried from the previous cycle, X = unit * g seconds):
  real      the real ViSpec coupling: the draft catches up on the tokens accepted in the
            previous cycle, w3 * (acc + 1), paid at the start of the next draft. kappa scales
            w3 (kappa = 1 is the fitted model). g = acc + 1, additive.
  additive  SYNTHETIC: clean-up of the draft-tree KV entries of the previous tree that were not
            accepted, g = 8 * depth - acc (8 entries per expansion, top_k = 8), paid in full at
            the start of the next cycle: X = lam * 0.2 ms * g. Real catch-up kept at kappa = 1.
  hidden    SYNTHETIC: same clean-up work, but it runs on a side stream during the next draft
            phase; only the part longer than that draft phase stalls the cycle:
            stall = max(0, X - D(depth_next)), D(d) = w0 + w1 * d + w2 * 19.
  additive_ver / hidden_ver  as above but the carried quantity is the number of rejected *verified*
            tree tokens, g = 19 - acc (the literal "KV clean-up of rejected tree tokens" example).
  backlog   SYNTHETIC, accumulating: the same draft-tree garbage (8 * depth - acc per cycle) goes into a
            clean-up backlog that a background compactor drains by R = 16 entries per cycle; every cycle
            is slowed by lam * 0.02 ms per backlog entry, B' = clip(B + garbage - 16, 0, 511). The backlog
            left at the end of the request is not paid. Today's depth raises the cost of all later cycles
            until it is drained (multi-step, state-dependent).
The carry-over created by the final cycle is paid in full at the end of the request (all variants).
"""

import glob
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path("/ceph_data/jsh030809/SD-RL")
SPLITS = ROOT / "results/2026-11-25_oracle_rl/splits.json"
MOT = ROOT / "vispec_data/motivation/main"
VSET = ROOT / "vispec_data/drafter_rl/runs/replay/A0_v_seq/trace"
DATASETS = ("coco_caption", "sqa", "textvqa", "docvqa")
N_ACT = 6  # depth 1..6
TOPK = 8
M_VER = 19
C_UNIT = 0.2e-3  # seconds per synthetic garbage token at lam = 1 (~ marginal verify cost of one tree node)
G_MAX = 64  # state table size (garbage <= 48, catch-up <= 8)
G_BACKLOG = 512  # backlog state table size (entries, saturating)
BACKLOG_R = 16  # entries drained per cycle by the background compactor
C_UNIT_B = 0.02e-3  # seconds per backlog entry per cycle at lam = 1
X_NORM = 10e-3  # state features are in units of 10 ms
FINE_TAUS = (0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0)


@dataclass
class Coupling:
    kind: str = "real"  # real | additive | hidden
    kappa: float = 1.0
    lam: float = 0.0

    def key(self):
        return f"{self.kind}_k{self.kappa:g}_l{self.lam:g}"


@dataclass
class CEp:
    ds: str
    sid: str
    src: str
    features: np.ndarray  # [P, 5, 5] causal depth features (oracle_train.trace_features)
    confidence: np.ndarray  # [P, 5] best cumulative log-prob after expansion 1..5
    acc: np.ndarray  # [P, 6] accepted draft tokens
    next_roots: np.ndarray  # [P, 6]
    terminal: np.ndarray  # [P, 6] bool
    base0: np.ndarray  # [P, 6] cycle time without the real catch-up (s)
    catch: np.ndarray  # [P, 6] w3 * (acc + 1) (s)
    draft_dur: np.ndarray  # [6] D(d) = w0 + w1 d + w2 m (s)
    prefix: float
    n_out: int
    cache: dict = field(default_factory=dict)

    @property
    def P(self):
        return len(self.next_roots)

    # ------------------------------------------------------------------ coupled cost pieces
    def pieces(self, cp):
        """(base [P,6], g_next [P,6] int, unit seconds per state unit, hidden flag)."""
        key = cp.key()
        if key in self.cache:
            return self.cache[key]
        depth = np.arange(1, N_ACT + 1)[None, :]
        if cp.kind == "real":
            base = self.base0
            g_next = self.acc + 1
            unit = cp.kappa * self.catch_w3
            hidden = False
        elif cp.kind == "backlog":
            base = self.base0 + self.catch
            g_next = TOPK * depth - np.minimum(self.acc, TOPK * depth)  # increment of the backlog
            unit = cp.lam * C_UNIT_B
            hidden = False
        else:
            base = self.base0 + self.catch  # real catch-up folded at kappa = 1 (as in the original accounting)
            if cp.kind.endswith("_ver"):
                # literal variant: rejected *verified* tree tokens (19 verified nodes, acc accepted)
                g_next = np.broadcast_to(M_VER - np.minimum(self.acc, M_VER), self.acc.shape)
            else:
                g_next = TOPK * depth - np.minimum(self.acc, TOPK * depth)
            unit = cp.lam * C_UNIT
            hidden = cp.kind.startswith("hidden")
        out = (base, np.minimum(g_next, G_MAX - 1).astype(np.int64), float(unit), hidden)
        self.cache[key] = out
        return out


def n_states(cp):
    return G_BACKLOG if cp is not None and cp.kind == "backlog" else G_MAX


def next_state(cp, g, inc):
    """State after a cycle: the carried quantity of that cycle, or the drained backlog (vectorised)."""
    if cp.kind == "backlog":
        return np.clip(g + inc - BACKLOG_R, 0, G_BACKLOG - 1)
    return inc


def terminal_pay(cp, unit, inc):
    """Carry-over paid at the end of the request (none for the backlog variant)."""
    return 0.0 * inc if cp.kind == "backlog" else unit * inc


def _extra(X, draft_dur, hidden):
    """Carry-over cost paid in the current cycle for every action: [len(X), 6]."""
    X = np.asarray(X, dtype=np.float64)[:, None]
    if hidden:
        return np.maximum(0.0, X - draft_dur[None, :])
    return np.repeat(X, N_ACT, axis=1)


# ---------------------------------------------------------------------- loading
def _cost_and_prefix(ds, split):
    from vispec.motivation.headroom import fit_cost
    from vispec.motivation.simulate import prefix_base
    from vispec.motivation.store import read_jsonl
    train_ids = set(map(str, split[ds]["train"]))
    profile = [r for r in read_jsonl(str(MOT / ds / "cycles.jsonl")) if str(r["sample_id"]) in train_ids]
    cost = fit_cost(profile)
    prefixes, fallback = prefix_base(profile, cost)
    return cost, (lambda t: max(0.0, prefixes.get(t.sample_id, fallback(t.prompt_len))))


def _wrap(ds, sid, src, path, info, cost, prefix_for):
    from vispec.rl import oracle_train as ot
    ep = ot.load_episode(path, info, cost, prefix_for)
    P = len(ep.next_roots)
    acc = np.asarray(ep.n_accepted, dtype=np.int64)
    catch = cost.draft_w[3] * (acc + 1)
    w = cost.draft_w
    d = np.arange(1, N_ACT + 1)
    c = CEp(ds=ds, sid=str(sid), src=src, features=np.asarray(ep.features, dtype=np.float64),
            confidence=np.asarray(ep.confidence, dtype=np.float64), acc=acc,
            next_roots=np.asarray(ep.next_roots, dtype=np.int64), terminal=np.asarray(ep.next_roots) == P,
            base0=np.asarray(ep.cycle_times, dtype=np.float64) - catch, catch=catch,
            draft_dur=w[0] + w[1] * d + w[2] * M_VER, prefix=float(ep.prefix), n_out=int(ep.n_out))
    c.catch_w3 = float(w[3])
    return c


def load_split_sets(names=("train", "val", "test")):
    """{split: [CEp]} for the 11-25 splits (motivation traces)."""
    from vispec.motivation.store import read_jsonl
    split = json.loads(SPLITS.read_bytes())["datasets"]
    out = {s: [] for s in names}
    for ds in DATASETS:
        cost, pf = _cost_and_prefix(ds, split)
        idx = {}
        for f in sorted(glob.glob(str(MOT / ds / "trace" / "index*.jsonl"))):
            idx.update({str(r["sample_id"]): r for r in read_jsonl(f)})
        for s in names:
            for sid in map(str, split[ds][s]):
                info = idx[sid]
                out[s].append(_wrap(ds, sid, "mot", MOT / ds / "trace" / info["file"], info, cost, pf))
    return out


def load_sealed():
    """The 246 unused traces: 46 unused motivation TextVQA + 200 A0 V-set replays (as sealed_probe.py)."""
    from vispec.motivation.store import read_jsonl
    split = json.loads(SPLITS.read_bytes())["datasets"]
    vrows = [json.loads(line) for line in open(VSET / "index.jsonl")]
    prefix_map = {"coco": "coco_caption", "sqa": "sqa", "textvqa": "textvqa", "docvqa": "docvqa"}
    eps = []
    for ds in DATASETS:
        cost, pf = _cost_and_prefix(ds, split)
        if ds == "textvqa":
            used = {str(x) for k in ("train", "val", "test") for x in split[ds][k]}
            idx = {}
            for f in sorted(glob.glob(str(MOT / ds / "trace" / "index*.jsonl"))):
                idx.update({str(r["sample_id"]): r for r in read_jsonl(f)})
            for sid, info in sorted(idx.items()):
                if sid not in used:
                    eps.append(_wrap(ds, sid, "mot", MOT / ds / "trace" / info["file"], info, cost, pf))
        for info in vrows:
            if prefix_map[info["file"].split("_")[0]] == ds:
                eps.append(_wrap(ds, info["sample_id"], "vset", VSET / info["file"], info, cost, pf))
    return eps


# ---------------------------------------------------------------------- planners
def dp(ce, cp):
    """Clairvoyant DP over (position, carried state). Returns V [P+1, G] (s, no prefix), A [P, G]."""
    base, g_next, unit, hidden = ce.pieces(cp)
    P = ce.P
    G = n_states(cp)
    X = unit * np.arange(G)
    extra = _extra(X, ce.draft_dur, hidden)  # [G, 6]
    V = np.zeros((P + 1, G))
    A = np.zeros((P, G), dtype=np.int64)
    gs = np.arange(G)[:, None]
    for p in range(P - 1, -1, -1):
        if cp.kind == "backlog":
            gn = next_state(cp, gs, g_next[p][None, :])  # [G, 6]
            fut = np.where(ce.terminal[p][None, :], 0.0, V[ce.next_roots[p][None, :], gn])
            tot = extra + base[p][None, :] + fut
        else:
            gn = g_next[p]
            fut = np.where(ce.terminal[p], unit * gn, V[ce.next_roots[p], gn])
            tot = extra + (base[p] + fut)[None, :]
        A[p] = tot.argmin(axis=1)
        V[p] = tot[np.arange(G), A[p]]
    return V, A


def myopic_table(ce, cp, fold=False):
    """One-cycle clairvoyant: argmax (acc + 1) / (cost paid in this cycle). fold=True also charges the
    carry-over this cycle creates (at its additive value). Table [P, G]."""
    base, g_next, unit, hidden = ce.pieces(cp)
    G = n_states(cp)
    X = unit * np.arange(G)
    extra = _extra(X, ce.draft_dur, hidden)  # [G, 6]
    cyc = base[:, None, :] + extra[None, :, :]  # [P, G, 6]
    if fold:
        if cp.kind == "backlog":  # one-step value of the new backlog (ignores that it persists)
            cyc = cyc + unit * next_state(cp, np.arange(G)[None, :, None], g_next[:, None, :])
        else:
            cyc = cyc + unit * g_next[:, None, :]
    return np.argmax((ce.acc[:, None, :] + 1) / cyc, axis=2)


def rollout_tables(ce, cp, tables):
    """Vectorised replay of R policies given as action tables [R, P, G].
    Returns total wall time incl. prefix [R], cycles [R], mean depth [R], carry-over seconds paid [R]."""
    base, g_next, unit, hidden = ce.pieces(cp)
    tables = np.asarray(tables)
    R = tables.shape[0]
    p = np.zeros(R, dtype=np.int64)
    g = np.zeros(R, dtype=np.int64)
    alive = np.ones(R, dtype=bool)
    total = np.full(R, ce.prefix)
    carry = np.zeros(R)
    cycles = np.zeros(R)
    depth_sum = np.zeros(R)
    rows = np.arange(R)
    while alive.any():
        r = rows[alive]
        pr, gr = p[r], g[r]
        a = tables[r, pr, gr]
        X = unit * gr
        if hidden:
            ex = np.maximum(0.0, X - ce.draft_dur[a])
        else:
            ex = X
        inc = g_next[pr, a]
        gn = next_state(cp, gr, inc)
        term = ce.terminal[pr, a]
        pay = term * terminal_pay(cp, unit, inc)
        total[r] += base[pr, a] + ex + pay
        carry[r] += ex + pay
        cycles[r] += 1
        depth_sum[r] += a + 1
        p[r] = np.where(term, pr, ce.next_roots[pr, a])
        g[r] = np.where(term, gr, gn)
        alive[r] = ~term
    return total, cycles, depth_sum / cycles, carry


# ---------------------------------------------------------------------- causal policy tables
def stop_table(cont):
    """cont [..., 5] bool (continue after expansion k=1..5) -> depth index 0..5 (first stop)."""
    stops = ~cont
    return np.where(stops.any(axis=-1), stops.argmax(axis=-1), N_ACT - 1)


def state_feats(ce, cp):
    """[G, 5, 2] state features at the 5 continue decisions: x = X / 10 ms (clipped at 5), and the
    hideable time left if one more level is drafted, max(0, X - D(k + 1)) / 10 ms (clipped at 5)."""
    _, _, unit, _ = ce.pieces(cp)
    G = n_states(cp)
    X = unit * np.arange(G)
    x = np.minimum(X / X_NORM, 5.0)
    if cp.kind == "backlog":  # backlog in units of 32 entries (clip 8) and its per-cycle cost
        b = np.minimum(np.arange(G) / 32.0, 8.0)
        return np.stack([np.repeat(b[:, None], 5, axis=1), np.repeat(x[:, None], 5, axis=1)], axis=-1)
    free = np.maximum(0.0, X[:, None] - ce.draft_dur[None, 1:N_ACT]) / X_NORM  # D(k+1) for k = 1..5
    free = np.minimum(free, 5.0)
    return np.stack([np.repeat(x[:, None], 5, axis=1), free], axis=-1)


def rule_tables(ce, cp, taus, betas=(0.0,), phis=(0.0,)):
    """Confidence rules; continue after expansion k iff conf_k >= log(tau) + beta * x  or  D(k+1) <= phi * X.
    Returns tables [R, P, G] in the order of itertools.product(taus, betas, phis)."""
    _, _, unit, _ = ce.pieces(cp)
    G = n_states(cp)
    X = unit * np.arange(G)
    x = np.minimum(np.arange(G) / 32.0, 8.0) if cp.kind == "backlog" else np.minimum(X / X_NORM, 5.0)
    conf = ce.confidence  # [P, 5]
    out = []
    for tau in taus:
        lt = math.log(tau) if tau < 1 else 1e9  # tau = 1: always stop at depth 1
        for beta in betas:
            thr = lt + beta * x  # [G]
            cont_conf = conf[:, None, :] >= thr[None, :, None]  # [P, G, 5]
            for phi in phis:
                if phi > 0:
                    free = ce.draft_dur[None, 1:N_ACT] <= phi * X[:, None]  # [G, 5]
                    cont = cont_conf | free[None, :, :]
                else:
                    cont = cont_conf
                out.append(stop_table(cont).astype(np.int8))
    return np.stack(out)


def linear_table(ce, cp, policy, with_state=True):
    """Linear stop/continue policy (logit > 0 continues) on [5 trace features, 2 state features]."""
    w = np.asarray(policy["weights"], dtype=np.float64)
    b = float(policy["bias"])
    logit = ce.features @ w[:5] + b  # [P, 5]
    logit = logit[:, None, :]
    if with_state and len(w) > 5:
        sf = state_feats(ce, cp)  # [G, 5, 2]
        logit = logit + (sf @ w[5:7])[None, :, :]
    else:
        logit = np.repeat(logit, n_states(cp), axis=1)
    return stop_table(logit > 0)


def fixed_table(ce, depth_index, cp=None):
    return np.full((ce.P, n_states(cp)), depth_index, dtype=np.int64)


# ---------------------------------------------------------------------- metrics
def speeds(eps, cp, table_fn):
    """Per-prompt (wall, n_out) for one policy given table_fn(ce) -> [P, G]."""
    walls = np.array([rollout_tables(ce, cp, table_fn(ce)[None])[0][0] for ce in eps])
    n = np.array([ce.n_out for ce in eps], dtype=np.float64)
    return walls, n


def pooled_ratio(speed_a, speed_b, dsid, idx=None):
    """Mean over datasets of (mean prompt tok/s of a) / (mean prompt tok/s of b) (11-25 metric)."""
    idx = np.arange(len(dsid)) if idx is None else idx
    r = []
    for d in DATASETS:
        m = idx[dsid[idx] == d]
        if len(m):
            r.append(speed_a[m].mean() / speed_b[m].mean())
    return float(np.mean(r))


def boot_indices(dsid, n_boot=4000, seed=0):
    rng = np.random.default_rng(seed)
    strata = [np.flatnonzero(dsid == d) for d in DATASETS if (dsid == d).any()]
    return [np.concatenate([rng.choice(s, len(s)) for s in strata]) for _ in range(n_boot)]


def ratio_ci(speed_a, speed_b, dsid, boots):
    pt = pooled_ratio(speed_a, speed_b, dsid)
    bs = np.array([pooled_ratio(speed_a, speed_b, dsid, b) for b in boots])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"pct": 100 * (pt - 1), "ci95": [100 * (lo - 1), 100 * (hi - 1)],
            "p_le_0": float(np.mean(bs <= 1.0))}


def share(t_my, t_dp, pre, idx=None):
    """Planning share S = (sum T_myopic - sum T_DP) / sum T_myopic, full request and decode only (%)."""
    idx = np.arange(len(t_my)) if idx is None else idx
    a, b, p = t_my[idx], t_dp[idx], pre[idx]
    full = 100 * (a.sum() - b.sum()) / a.sum()
    dec = 100 * ((a - p).sum() - (b - p).sum()) / (a - p).sum()
    return full, dec
