"""E2a library: a per-switch overhead (sigma) as a positive control for planning on the ViSpec trace simulator.

Imported by the e2a_* scripts in this folder; nothing here runs on import.

Environment (same as vispec/rl/oracle_train.py, depth-only): every draft-and-verify cycle picks a final
draft depth d in 1..6 at total_token 20. The time of a cycle is the oracle_train cycle time (cost model
fitted on the train profiles of each dataset, unused final tree included). New here: a cycle whose depth
differs from the previous cycle's depth pays an extra sigma seconds. The first cycle of a request has no
previous budget and pays nothing. Throughput of a prompt = n_out / (prefix + decode time), with the common
token cap n_out of oracle_train, so every policy generates the same tokens of a prompt.
"""

import glob
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path("/ceph_data/jsh030809/SD-RL")
RUN = ROOT / "vispec_data/motivation/main"
SPLITS = ROOT / "results/2026-11-25_oracle_rl/splits.json"
VSET = ROOT / "vispec_data/drafter_rl/runs/replay/A0_v_seq/trace"
OUT = ROOT / "results/2026-12-08_vispec_rl_review/e2a_switch"
DATASETS = ("coco_caption", "sqa", "textvqa", "docvqa")
ND = 6  # final depths 1..6 -> action index 0..5
NL = 5  # decision points (after expansions 1..5)


# --------------------------------------------------------------------------- loading
def _cost_for(ds, split):
    from vispec.motivation.headroom import fit_cost
    from vispec.motivation.simulate import prefix_base
    from vispec.motivation.store import read_jsonl
    train_ids = set(map(str, split[ds]["train"]))
    profile = [r for r in read_jsonl(str(RUN / ds / "cycles.jsonl")) if str(r["sample_id"]) in train_ids]
    cost = fit_cost(profile)
    prefixes, fallback = prefix_base(profile, cost)
    return cost, (lambda t: max(0.0, prefixes.get(t.sample_id, fallback(t.prompt_len))))


def _motivation_index(ds):
    from vispec.motivation.store import read_jsonl
    idx = {}
    for f in sorted(glob.glob(str(RUN / ds / "trace" / "index*.jsonl"))):
        idx.update({str(r["sample_id"]): r for r in read_jsonl(f)})
    return idx


def load_sets(sets=("train", "val", "sealed"), joint=False):
    """Returns {set: [(ds, source, sample_id, episode)]}; episodes are oracle_train.Episode objects.

    train/val/test: the 11-25 splits (results/2026-11-25_oracle_rl/splits.json).
    sealed: 246 traces never used for selection (46 unused motivation TextVQA + 200 A0 V-set replays),
            built exactly as evidence/c2_coldstart/sealed_probe.py does.
    joint=True also attaches ep.joint = (next_roots, cycle_times) over the 36 budgets depth 1..6 x
    total_token 10..60 (only for the planning-share curve of the joint space).
    """
    from vispec.rl import oracle_train as ot
    split = json.loads(SPLITS.read_bytes())["datasets"]
    vrows = [json.loads(line) for line in open(VSET / "index.jsonl")]
    vmap = {"coco": "coco_caption", "sqa": "sqa", "textvqa": "textvqa", "docvqa": "docvqa"}
    out = {s: [] for s in sets}
    for ds in DATASETS:
        cost, pf = _cost_for(ds, split)
        idx = _motivation_index(ds)
        for s in sets:
            items = []
            if s in ("train", "val", "test"):
                items = [("mot", str(sid), RUN / ds / "trace" / idx[str(sid)]["file"], idx[str(sid)])
                         for sid in split[ds][s]]
            elif s == "sealed":
                if ds == "textvqa":
                    used = {str(x) for k in ("train", "val", "test") for x in split[ds][k]}
                    items += [("mot", sid, RUN / ds / "trace" / info["file"], info)
                              for sid, info in sorted(idx.items()) if sid not in used]
                items += [("vset", str(info["sample_id"]), VSET / info["file"], info)
                          for info in vrows if vmap[info["file"].split("_")[0]] == ds]
            for src, sid, path, info in items:
                ep = ot.load_episode(path, info, cost, pf)
                if joint:
                    ep.joint = _joint_costs(path, info, cost)
                out[s].append((ds, src, sid, ep))
    return out


def _joint_costs(path, info, cost):
    from vispec.motivation.simulate import Budgets, load_trace
    from vispec.rl.oracle_train import action_costs
    trace = load_trace(path, info)
    budgets = Budgets.grid(range(1, 7), range(10, 61, 10), trace.top_k)
    nxt, cyc, _ = action_costs(trace, budgets, cost)
    return nxt, cyc


def cost_models():
    """{dataset: CostModel fitted on the train profiles} (as oracle_train)."""
    split = json.loads(SPLITS.read_bytes())["datasets"]
    return {ds: _cost_for(ds, split)[0] for ds in DATASETS}


# --------------------------------------------------------------------------- packed arrays
class Pack:
    """Padded arrays of one evaluation set, for lockstep simulation of many policies at once."""

    def __init__(self, items):
        self.items = items
        eps = [it[3] for it in items]
        self.ds = np.array([DATASETS.index(it[0]) for it in items])
        self.src = np.array([it[1] for it in items])
        self.N = len(eps)
        self.Pn = np.array([len(ep.next_roots) for ep in eps])
        Pm = int(self.Pn.max())
        self.Pm = Pm
        N = self.N
        self.nxt = np.zeros((N, Pm + 1, ND), dtype=np.int64)
        self.cyc = np.zeros((N, Pm + 1, ND))
        self.cred = np.zeros((N, Pm + 1, ND))
        self.conf = np.zeros((N, Pm + 1, NL))
        self.feat = np.zeros((N, Pm + 1, NL, 5), dtype=np.float32)
        for n, ep in enumerate(eps):
            P = self.Pn[n]
            self.nxt[n, :P] = ep.next_roots
            self.nxt[n, P:] = np.arange(P, Pm + 1)[:, None]
            self.cyc[n, :P] = ep.cycle_times
            self.cred[n, :P] = ep.next_roots - np.arange(P)[:, None]
            self.conf[n, :P] = ep.confidence
            self.feat[n, :P] = ep.features
        self.prefix = np.array([ep.prefix for ep in eps])
        self.n_out = np.array([ep.n_out for ep in eps], dtype=np.float64)
        self.fixed20 = np.array([ep.fixed20[0] for ep in eps])  # wall incl. prefix, depth 3, never switches

    def subset(self, mask):
        return Pack([it for it, m in zip(self.items, mask) if m])

    def speed(self, decode_time):
        return self.n_out / (self.prefix + decode_time)


def rel_score(pack, decode_time):
    """oracle_train.relative_speed: mean over datasets of mean prompt tok/s relative to fixed (3, 20).
    decode_time: [..., N] -> [...]."""
    sp = pack.n_out / (pack.prefix + decode_time)
    ref = pack.n_out / pack.fixed20
    out = []
    for d in range(len(DATASETS)):
        m = pack.ds == d
        if m.any():
            out.append(sp[..., m].mean(-1) / ref[m].mean())
    return np.mean(out, axis=0)


# --------------------------------------------------------------------------- lockstep simulation
def simulate(pack, decide, C, sigma, state=None):
    """Run C policies on every prompt of the pack in lockstep.

    decide(pos [C,N], prev [C,N] (-1 = first cycle), active [C,N], state) -> depth index [C,N].
    The decision must use only causal information (see each policy). Returns dict of [C,N] arrays.
    """
    N = pack.N
    nidx = np.arange(N)[None, :]
    pos = np.zeros((C, N), dtype=np.int64)
    prev = np.full((C, N), -1, dtype=np.int64)
    T = np.zeros((C, N))
    nsw = np.zeros((C, N), dtype=np.int64)
    ncyc = np.zeros((C, N), dtype=np.int64)
    dsum = np.zeros((C, N))
    Pn = pack.Pn[None, :]
    while True:
        active = pos < Pn
        if not active.any():
            break
        d = decide(pos, prev, active, state)
        sw = active & (prev >= 0) & (d != prev)
        T += np.where(active, pack.cyc[nidx, pos, d], 0.0) + sigma * sw
        nsw += sw
        ncyc += active
        dsum += np.where(active, d + 1, 0)
        pos = np.where(active, pack.nxt[nidx, pos, d], pos)
        prev = np.where(active, d, prev)
    return {"decode": T, "switches": nsw, "cycles": ncyc, "mean_depth": dsum / np.maximum(ncyc, 1)}


def first_true(mask, default):
    """Index of the first True along the last axis, else default."""
    return np.where(mask.any(-1), mask.argmax(-1), default)


# ---- fixed depth
def decide_fixed(depths):
    depths = np.asarray(depths)[:, None]

    def decide(pos, prev, active, state):
        return np.broadcast_to(depths, pos.shape)
    return decide


# ---- confidence rule (oracle_train.confidence_actions)
def decide_rule(pack, taus):
    lt = np.log(np.asarray(taus, dtype=np.float64))[:, None, None]
    nidx = np.arange(pack.N)[None, :]

    def decide(pos, prev, active, state):
        conf = pack.conf[nidx, pos]  # [C,N,5]
        return first_true(conf < lt, ND - 1)
    return decide


# ---- hysteresis rule
def decide_hysteresis(pack, taus, hs, dds, dus, inits):
    """Confidence rule with switch hysteresis, applied level by level (causal).

    State: current budget b (previous final depth). At expansion levels below b the tree stops early
    (switch down) if the level confidence is below log(tau) - dd; at level b it grows further (switch up)
    if the confidence is at least log(tau) + du, then follows the plain rule (stop below log(tau)).
    A switch is executed only when the same-direction switch condition held for h consecutive cycles
    (the counter resets after an agreeing cycle or a switch). First cycle: the plain rule (init=-1) or a
    fixed depth index init.
    """
    lt = np.log(np.asarray(taus, dtype=np.float64))[:, None]
    h = np.asarray(hs)[:, None]
    dd = np.asarray(dds, dtype=np.float64)[:, None]
    du = np.asarray(dus, dtype=np.float64)[:, None]
    init = np.asarray(inits)[:, None]
    nidx = np.arange(pack.N)[None, :]
    lev = np.arange(NL)[None, None, :]

    def decide(pos, prev, active, st):
        conf = pack.conf[nidx, pos]  # [C,N,5]
        first = prev < 0
        b = np.maximum(prev, 0)
        pref = first_true(conf < lt[..., None], ND - 1)
        down_m = (lev < b[..., None]) & (conf < (lt - dd)[..., None])
        has_down = down_m.any(-1)
        i_down = down_m.argmax(-1)
        conf_b = np.take_along_axis(conf, np.minimum(b, NL - 1)[..., None], -1)[..., 0]
        has_up = (~has_down) & (b < ND - 1) & (conf_b >= lt + du)
        up_target = first_true((lev > b[..., None]) & (conf < lt[..., None]), ND - 1)
        down_c = active & ~first & has_down
        up_c = active & ~first & has_up
        st["cd"] = np.where(active, np.where(down_c, st["cd"] + 1, 0), st["cd"])
        st["cu"] = np.where(active, np.where(up_c, st["cu"] + 1, 0), st["cu"])
        ex_down = down_c & (st["cd"] >= h)
        ex_up = up_c & (st["cu"] >= h)
        st["cd"] = np.where(ex_down, 0, st["cd"])
        st["cu"] = np.where(ex_up, 0, st["cu"])
        start = np.where(init < 0, pref, init)
        return np.where(first, start, np.where(ex_down, i_down, np.where(ex_up, up_target, b)))
    return decide


def hysteresis_state(C, N):
    return {"cd": np.zeros((C, N), dtype=np.int64), "cu": np.zeros((C, N), dtype=np.int64)}


# ---- one-cycle supervised (predicted per-depth cost + analytic switch cost)
def decide_supervised(pack, pred_cyc, pred_cred, refs, margins, ratio, sigma):
    """pred_cyc / pred_cred: [N, Pm+1, 5 levels, 6 depths] predictions made with information up to
    each level. At level k the policy compares stopping now with every deeper final depth using the
    one-cycle cost cyc - cred / ref (or the rate cred / cyc when ratio) plus (sigma + margin) for a
    switch; it stops at the first level whose best candidate is the current level."""
    refs = np.asarray(refs, dtype=np.float64)[:, None, None, None]
    pen = (sigma + np.asarray(margins, dtype=np.float64))[:, None, None, None]
    ratio = np.asarray(ratio, dtype=bool)[:, None, None, None]
    nidx = np.arange(pack.N)[None, :]
    dep = np.arange(ND)[None, None, None, :]
    levk = np.arange(NL)[None, None, :, None]
    valid = dep >= levk  # [1,1,5,6]

    def decide(pos, prev, active, st):
        pc = pred_cyc[nidx, pos]  # [C,N,5,6]
        pr = pred_cred[nidx, pos]
        first = (prev < 0)[..., None, None]
        sw = (~first) & (dep != prev[..., None, None])
        extra = np.where(sw, pen, 0.0)
        lin = pc + extra - pr / refs
        rat = -pr / (pc + extra)
        score = np.where(ratio, rat, lin)
        score = np.where(valid, score, np.inf)
        best = score.argmin(-1)  # [C,N,5]
        stop = best == np.arange(NL)[None, None, :]
        return first_true(stop, ND - 1)
    return decide


# ---- linear depth policy with previous-budget features (PPO)
PREV_DIM = 4  # has_prev, prev_depth/6, [level < prev], [level == prev]
FEAT_DIM = 5 + PREV_DIM


def prev_features(prev_idx, level_idx):
    """prev_idx: previous depth index (-1 none); level_idx: decision point 0..4 (after expansion k+1)."""
    has = (prev_idx >= 0).astype(np.float32)
    pd = np.where(prev_idx >= 0, (prev_idx + 1) / 6.0, 0.0).astype(np.float32)
    below = ((prev_idx >= 0) & (level_idx < prev_idx)).astype(np.float32)
    at = ((prev_idx >= 0) & (level_idx == prev_idx)).astype(np.float32)
    return np.stack(np.broadcast_arrays(has, pd, below, at), -1)


PREV_TABLE = np.stack([prev_features(np.full(NL, p), np.arange(NL)) for p in range(-1, ND)])  # [7,5,4]


def decide_linear(pack, W, B):
    """W: [C, FEAT_DIM], B: [C]. Continue at decision point k iff w.f + b > 0 (stop on ties, as live)."""
    W = np.asarray(W, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    nidx = np.arange(pack.N)[None, :]
    ws, wp = W[:, :5], W[:, 5:]
    prev_logit = np.einsum("pkf,cf->cpk", PREV_TABLE, wp)  # [C,7,5]
    cidx = np.arange(W.shape[0])[:, None]

    def decide(pos, prev, active, st):
        f = pack.feat[nidx, pos].astype(np.float64)  # [C,N,5,5]
        logit = np.einsum("cnkf,cf->cnk", f, ws) + B[:, None, None]
        logit = logit + prev_logit[cidx, prev + 1]  # [C,N,5]
        return first_true(~(logit > 0), ND - 1)
    return decide


# --------------------------------------------------------------------------- clairvoyant references
def dp_values(next_roots, cycle_times, sigma):
    """Hindsight DP with the previous budget in the state.
    Returns V [P+1, A] (cost-to-go given the previous budget), best [P, A], V0, a0 (first cycle)."""
    P, A = cycle_times.shape
    V = np.zeros((P + 1, A))
    best = np.zeros((P, A), dtype=np.int64)
    sw = sigma * (1.0 - np.eye(A))
    ar = np.arange(A)
    for p in range(P - 1, -1, -1):
        cont = cycle_times[p] + V[next_roots[p], ar]
        Q = cont[None, :] + sw
        best[p] = Q.argmin(1)
        V[p] = Q[ar, best[p]]
    cont0 = cycle_times[0] + V[next_roots[0], ar]
    a0 = int(cont0.argmin())
    return V, best, float(cont0[a0]), a0


def dp_rollout(next_roots, cycle_times, sigma):
    V, best, V0, a0 = dp_values(next_roots, cycle_times, sigma)
    P = len(next_roots)
    p, a, prev, T, nsw, nc = 0, a0, -1, 0.0, 0, 0
    while p < P:
        if prev >= 0:
            a = best[p, prev]
        T += cycle_times[p, a] + (sigma if prev >= 0 and a != prev else 0.0)
        nsw += int(prev >= 0 and a != prev)
        nc += 1
        prev = a
        p = next_roots[p, a]
    assert abs(T - V0) < 1e-9 * max(1.0, T)
    return T, nsw, nc


def myopic_rollout(next_roots, cycle_times, sigma, kind="ratio", rate=None):
    """Clairvoyant for the current cycle only, given the previous budget; ignores the future.
    ratio: max credited / (cycle time + switch cost); linear: min time + switch - credited / rate."""
    P, A = cycle_times.shape
    p, prev, T, nsw, nc = 0, -1, 0.0, 0, 0
    ar = np.arange(A)
    while p < P:
        c = cycle_times[p] + (sigma * (ar != prev) if prev >= 0 else 0.0)
        cred = next_roots[p] - p
        a = int(np.argmax(cred / c)) if kind == "ratio" else int(np.argmin(c - cred / rate))
        T += c[a]
        nsw += int(prev >= 0 and a != prev)
        nc += 1
        prev = a
        p = next_roots[p, a]
    return T, nsw, nc


# --------------------------------------------------------------------------- statistics
def boot_index(ds, B=5000, seed=0):
    """Stratified (by dataset) prompt-level bootstrap index matrix [B, N]."""
    rng = np.random.default_rng(seed)
    cols = []
    for d in np.unique(ds):
        m = np.flatnonzero(ds == d)
        cols.append(m[rng.integers(0, len(m), size=(B, len(m)))])
    return np.concatenate(cols, axis=1)


def ratio_metric(sp_a, sp_b, ds, idx=None):
    """Mean over datasets of (mean prompt tok/s of a) / (mean prompt tok/s of b); paired."""
    if idx is None:
        idx = np.arange(len(sp_a))[None, :]
    a, b, d = sp_a[idx], sp_b[idx], ds[idx]
    out = []
    for k in np.unique(ds):
        m = d == k
        na = np.where(m, a, 0).sum(-1)
        nb = np.where(m, b, 0).sum(-1)
        out.append(na / nb)
    return np.mean(out, axis=0)


def paired_ci(sp_a, sp_b, ds, B=5000, seed=0, alpha=0.05):
    """Point gain % and percentile CI of a vs b (stratified paired bootstrap)."""
    pt = 100 * (float(ratio_metric(sp_a, sp_b, ds)[0]) - 1)
    idx = boot_index(ds, B, seed)
    bs = 100 * (ratio_metric(sp_a, sp_b, ds, idx) - 1)
    lo, hi = np.percentile(bs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"gain_pct": pt, "ci95": [float(lo), float(hi)], "p_le_0": float(np.mean(bs <= 0)), "B": B}


def jdump(obj, path):
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.bool_,)):
            return bool(o)
        raise TypeError(type(o))
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=conv)


def tau_grid():
    return [0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.13, 0.16, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7]


def log(msg):
    import time as _t
    print(f"[{_t.strftime('%H:%M:%S')}] {msg}", flush=True)


def finite(x):
    return x is not None and math.isfinite(x)


# --------------------------------------------------------------------------- selection protocol
def select_two_stage(train_scores, val_scores, k=10):
    """Tune on train (keep the k best candidates), select on validation (best of those k)."""
    train_scores = np.asarray(train_scores)
    val_scores = np.asarray(val_scores)
    top = np.argsort(-train_scores, kind="stable")[:k]
    return int(top[np.argmax(val_scores[top])])


def select_rule(train, val, sigma, taus=None):
    """Confidence rule tuned under sigma: returns (tau, train score, val score, all scores)."""
    taus = list(taus or tau_grid())
    st = rel_score(train, simulate(train, decide_rule(train, taus), len(taus), sigma)["decode"])
    sv = rel_score(val, simulate(val, decide_rule(val, taus), len(taus), sigma)["decode"])
    j = select_two_stage(st, sv)
    return taus[j], float(st[j]), float(sv[j]), {"taus": taus, "train": st.tolist(), "val": sv.tolist()}


# --------------------------------------------------------------------------- hysteresis grid
HYS_H = (1, 2, 3, 5, 8)
HYS_D = (0.0, 0.5, 1.0, 2.0, 4.0, 100.0)  # nats of cumulative log-probability; 100 = never in that direction
HYS_INIT = (-1, 1, 2, 3, 4, 5)  # -1: plain rule in the first cycle; else fixed first depth index


def hysteresis_grid(h_set=HYS_H, d_set=HYS_D, init_set=HYS_INIT, taus=None):
    taus = list(taus or tau_grid())
    g = np.array([(t, h, dd, du, i) for t in taus for h in h_set for dd in d_set for du in d_set for i in init_set],
                 dtype=np.float64)
    # with no switching in either direction h is irrelevant: keep h = 1 only
    never = (g[:, 2] >= 100) & (g[:, 3] >= 100)
    g = g[~never | (g[:, 1] == 1)]
    return g


def eval_hysteresis(pack, grid, sigma, chunk=1500):
    scores, sw = [], []
    for s in range(0, len(grid), chunk):
        g = grid[s:s + chunk]
        C = len(g)
        r = simulate(pack, decide_hysteresis(pack, g[:, 0], g[:, 1].astype(int), g[:, 2], g[:, 3],
                                             g[:, 4].astype(int)), C, sigma, hysteresis_state(C, pack.N))
        scores.append(rel_score(pack, r["decode"]))
        sw.append(r["switches"].sum(1) / r["cycles"].sum(1))
    return np.concatenate(scores), np.concatenate(sw)


def select_schmitt(train, val, sigma):
    """Best h = 1, plain-first-cycle hysteresis (a Schmitt trigger on the confidence), two-stage selected.
    This rule is exactly representable by the linear PPO policy (used as a warm start)."""
    g = hysteresis_grid(h_set=(1,), init_set=(-1,))
    st, _ = eval_hysteresis(train, g, sigma)
    sv, _ = eval_hysteresis(val, g, sigma)
    j = select_two_stage(st, sv)
    tau, _, dd, du, _ = g[j]
    return float(tau), float(dd), float(du), float(st[j]), float(sv[j])


def schmitt_linear(tau, dd, du, cap=10.0):
    """Linear weights (FEAT_DIM) and bias reproducing the h = 1 hysteresis rule (oracle_train warm-start
    scale: logit = 3 * best - 3 * log(tau) + 3 * dd * [level < prev] - 3 * du * [level == prev])."""
    w = np.zeros(FEAT_DIM)
    w[1] = 12.0  # feature 1 = best / 4
    w[7] = 3.0 * min(dd, cap)  # [level < prev]
    w[8] = -3.0 * min(du, cap)  # [level == prev]
    return w, -3.0 * math.log(tau)


def fixed_linear(depth, c=4.0):
    """Linear weights reproducing a fixed final depth: logit = c * (depth - 0.5 - level depth)."""
    w = np.zeros(FEAT_DIM)
    w[0] = -6.0 * c  # feature 0 = level depth / 6
    return w, c * (depth - 0.5)
