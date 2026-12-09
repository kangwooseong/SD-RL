"""E2b follow-up: is PPO's edge over the carry-over-aware rule RL-specific, or just a richer policy class?

Usage: policy_search.py <setting_name> <variant> <kappa> <lam> <out.json> [ext]
  ext: wider depth-slope grid (the first run hit the grid edge on backlog); CEM is then read from
       search_<setting>.json instead of being re-run.
Two non-RL rivals in the same information set as PPO, both fitted/selected without the 246 traces:
  depth-slope aware rule  continue after expansion k iff conf_k >= log(tau) + beta * x + delta * (k - 1)
                          (grid over tau x beta x delta, selected on validation)
  CEM direct search       the same 7-feature linear stop/continue policy as PPO, optimised by the cross-entropy
                          method on the train split (fitness = the 11-25 speed metric vs fixed depth 3), the
                          generation mean is scored on validation every generation and the best is kept;
                          3 seeds, best seed by validation.
Scores on the 246 unused traces with paired bootstrap CIs against the plain rule, the aware rule and PPO
(policies taken from eval_<setting>.json).
"""
import itertools
import json
import math
import sys
import time

import numpy as np

sys.path.insert(0, "/ceph_data/jsh030809/SD-RL")
HERE = "/ceph_data/jsh030809/SD-RL/results/2026-12-08_vispec_rl_review/e2b_coupling"
sys.path.insert(0, HERE)

DELTAS = (-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0)
BETAS_EXT = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0)
DELTAS_EXT = (-0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)


def rollout_linear_pop(ce, cp, W, Bias):
    """Replay N linear policies (W [N, 7], Bias [N]) deciding on the fly. Returns total walls [N]."""
    import coupling as C
    base, g_next, unit, hidden = ce.pieces(cp)
    sf = C.state_feats(ce, cp)
    F = ce.features
    N = len(Bias)
    p = np.zeros(N, dtype=np.int64)
    g = np.zeros(N, dtype=np.int64)
    alive = np.ones(N, dtype=bool)
    total = np.full(N, ce.prefix)
    rows = np.arange(N)
    while alive.any():
        r = rows[alive]
        pr, gr = p[r], g[r]
        logit = np.einsum("nkf,nf->nk", F[pr], W[r, :5]) + np.einsum("nkf,nf->nk", sf[gr], W[r, 5:7]) + Bias[r][:, None]
        a = C.stop_table(logit > 0)
        X = unit * gr
        ex = np.maximum(0.0, X - ce.draft_dur[a]) if hidden else X
        inc = g_next[pr, a]
        gn = C.next_state(cp, gr, inc)
        term = ce.terminal[pr, a]
        total[r] += base[pr, a] + ex + term * C.terminal_pay(cp, unit, inc)
        p[r] = np.where(term, pr, ce.next_roots[pr, a])
        g[r] = np.where(term, gr, gn)
        alive[r] = ~term
    return total


def fitness(eps, cp, W, Bias, ref_speed, dsid):
    import coupling as C
    n = np.array([ce.n_out for ce in eps], dtype=np.float64)
    walls = np.stack([rollout_linear_pop(ce, cp, W, Bias) for ce in eps])  # [E, N]
    return np.array([C.pooled_ratio(n / walls[:, j], ref_speed, dsid) for j in range(len(Bias))])


def rollout_slope_pop(ce, cp, rules):
    """Replay N depth-slope rules (rows tau, beta, delta) deciding on the fly. Returns total walls [N]."""
    import coupling as C
    base, g_next, unit, hidden = ce.pieces(cp)
    rules = np.asarray(rules, dtype=np.float64)
    lt = np.where(rules[:, 0] < 1, np.log(np.minimum(rules[:, 0], 1.0)), 1e9)
    N = len(rules)
    k = np.arange(5)[None, :]
    p = np.zeros(N, dtype=np.int64)
    g = np.zeros(N, dtype=np.int64)
    alive = np.ones(N, dtype=bool)
    total = np.full(N, ce.prefix)
    rows = np.arange(N)
    while alive.any():
        r = rows[alive]
        pr, gr = p[r], g[r]
        X = unit * gr
        x = np.minimum(gr / 32.0, 8.0) if cp.kind == "backlog" else np.minimum(X / C.X_NORM, 5.0)
        thr = lt[r][:, None] + rules[r, 1][:, None] * x[:, None] + rules[r, 2][:, None] * k
        a = C.stop_table(ce.confidence[pr] >= thr)
        ex = np.maximum(0.0, X - ce.draft_dur[a]) if hidden else X
        inc = g_next[pr, a]
        gn = C.next_state(cp, gr, inc)
        term = ce.terminal[pr, a]
        total[r] += base[pr, a] + ex + term * C.terminal_pay(cp, unit, inc)
        p[r] = np.where(term, pr, ce.next_roots[pr, a])
        g[r] = np.where(term, gr, gn)
        alive[r] = ~term
    return total


def slope_rule_tables(ce, cp, tau, betas, deltas):
    import coupling as C
    G = C.n_states(cp)
    _, _, unit, _ = ce.pieces(cp)
    X = unit * np.arange(G)
    x = np.minimum(np.arange(G) / 32.0, 8.0) if cp.kind == "backlog" else np.minimum(X / C.X_NORM, 5.0)
    lt = math.log(tau) if tau < 1 else 1e9
    k = np.arange(5)
    out = []
    for beta in betas:
        for delta in deltas:
            thr = lt + beta * x[:, None] + delta * k[None, :]  # [G, 5]
            out.append(C.stop_table(ce.confidence[:, None, :] >= thr[None, :, :]).astype(np.int8))
    return np.stack(out)


def main():
    import coupling as C
    from evaluate import BETAS, BETAS_BACKLOG
    name, variant, kappa, lam, out_path = sys.argv[1:6]
    ext = len(sys.argv) > 6 and sys.argv[6] == "ext"
    cp = C.Coupling(variant, float(kappa), float(lam))
    t0 = time.time()
    sets = C.load_split_sets(("train", "val"))
    sealed = C.load_sealed()
    train, val = sets["train"], sets["val"]
    ev = json.load(open(f"{HERE}/eval_{name}.json"))
    sel = ev["selection"]
    groups = {"train": train, "val": val, "sealed246": sealed}
    dsid = {k: np.array([ce.ds for ce in v]) for k, v in groups.items()}
    nout = {k: np.array([ce.n_out for ce in v], dtype=np.float64) for k, v in groups.items()}
    ref = {}
    for k, v in groups.items():
        fw = np.array([C.rollout_tables(ce, cp, C.fixed_table(ce, 2, cp)[None])[0][0] for ce in v])
        ref[k] = nout[k] / fw
    print(f"[search {name}] loaded in {time.time()-t0:.1f}s", flush=True)

    # ---- depth-slope aware rule (validation grid search)
    betas = BETAS_BACKLOG if variant == "backlog" else BETAS
    deltas = DELTAS
    if ext:
        betas, deltas = BETAS_EXT, DELTAS_EXT
    combos = [(tau, b, d) for tau in C.FINE_TAUS for b in betas for d in deltas]
    walls = np.stack([rollout_slope_pop(ce, cp, combos) for ce in val])  # [E, R]
    scores = np.array([C.pooled_ratio(nout["val"] / walls[:, j], ref["val"], dsid["val"]) for j in range(len(combos))])
    j = int(np.argmax(scores))
    slope_rule = {"tau": combos[j][0], "beta": combos[j][1], "delta": combos[j][2], "val": float(scores[j])}
    print(f"[search {name}] depth-slope rule {slope_rule} ({time.time()-t0:.0f}s)", flush=True)

    # ---- CEM on train, generation mean selected on validation
    tau0 = sel["plain_rule_tau"]
    cem_runs = []
    if ext:
        prev = json.load(open(f"{HERE}/search_{name}.json"))
        cem_runs = prev["cem_runs"]
    for seed in (() if ext else (0, 1, 2)):
        rng = np.random.default_rng(100 + seed)
        mu = np.zeros(8)
        mu[1] = 12.0
        mu[7] = -3.0 * math.log(tau0)
        sd = np.full(8, 2.0)
        best = None
        curve = []
        for gen in range(30):
            pop = mu[None, :] + sd[None, :] * rng.standard_normal((32, 8))
            pop[0] = mu
            fit = fitness(train, cp, pop[:, :7], pop[:, 7], ref["train"], dsid["train"])
            elite = pop[np.argsort(-fit)[:8]]
            mu = 0.7 * elite.mean(axis=0) + 0.3 * mu
            sd = 0.7 * elite.std(axis=0) + 0.3 * sd + 0.05
            v = float(fitness(val, cp, mu[None, :7], mu[None, 7], ref["val"], dsid["val"])[0])
            curve.append([gen, float(fit.max()), v])
            if best is None or v > best["val"]:
                best = {"weights": mu[:7].tolist(), "bias": float(mu[7]), "val": v, "gen": gen, "seed": seed}
        cem_runs.append({"best": best, "curve": curve})
        print(f"[search {name}] CEM seed {seed}: best val {best['val']:.4f} at gen {best['gen']} ({time.time()-t0:.0f}s)",
              flush=True)
    cem = max((r["best"] for r in cem_runs), key=lambda b: b["val"])

    # ---- score on the 246 unused traces
    aw = sel["aware_rule"]
    ppo = sel["ppo"]["ppo_selected"]["policy"]
    arms = {
        "plain_rule": lambda ce: C.rule_tables(ce, cp, (sel["plain_rule_tau"],))[0],
        "aware_rule": lambda ce: C.rule_tables(ce, cp, (aw["tau"],), (aw["beta"],), (aw["phi"],))[0],
        "slope_aware_rule": "slope",
        "cem_linear": lambda ce: C.linear_table(ce, cp, cem),
        "ppo_selected": lambda ce: C.linear_table(ce, cp, ppo),
        "dp_clairvoyant": lambda ce: C.dp(ce, cp)[1],
    }
    boots = C.boot_indices(dsid["sealed246"], n_boot=4000, seed=1)
    speed = {}
    slope = [(slope_rule["tau"], slope_rule["beta"], slope_rule["delta"])]
    for arm, fn in arms.items():
        if fn == "slope":
            w = np.array([rollout_slope_pop(ce, cp, slope)[0] for ce in sealed])
        else:
            w = np.array([C.rollout_tables(ce, cp, fn(ce)[None])[0][0] for ce in sealed])
        speed[arm] = nout["sealed246"] / w
    paired = {}
    for a, b in [("slope_aware_rule", "plain_rule"), ("cem_linear", "plain_rule"), ("ppo_selected", "plain_rule"),
                 ("slope_aware_rule", "aware_rule"), ("cem_linear", "aware_rule"), ("ppo_selected", "slope_aware_rule"),
                 ("ppo_selected", "cem_linear"), ("dp_clairvoyant", "plain_rule"), ("aware_rule", "plain_rule"),
                 ("ppo_selected", "aware_rule")]:
        paired[f"{a}__vs__{b}"] = C.ratio_ci(speed[a], speed[b], dsid["sealed246"], boots)
    out = {"setting": name, "coupling": cp.__dict__, "slope_grid": {"betas": list(betas), "deltas": list(deltas),
                                                                      "taus": list(C.FINE_TAUS)},
           "slope_aware_rule": slope_rule, "cem_selected": cem,
           "cem_runs": cem_runs, "ppo_selected_val": sel["ppo"]["ppo_selected"]["val"], "aware_rule_val": aw["val"],
           "plain_rule_val": sel["plain_rule_val"],
           "vs_fixed_d3_sealed246_pct": {a: 100 * (C.pooled_ratio(s, ref["sealed246"], dsid["sealed246"]) - 1)
                                         for a, s in speed.items()},
           "paired_sealed246": paired, "seconds": time.time() - t0}
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"[search {name}] " + ", ".join(f"{k} {v['pct']:+.2f} [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]"
                                          for k, v in paired.items()), flush=True)
    print(f"[search {name}] wrote {out_path} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
