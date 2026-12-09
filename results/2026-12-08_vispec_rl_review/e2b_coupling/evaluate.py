"""E2b step 3: tuned rules, supervised one-cycle policy, PPO and clairvoyants under one coupling setting.

Usage: evaluate.py <setting_name> <variant> <kappa> <lam> <out.json>
Everything that is tuned or selected (rule thresholds, aware-rule parameters, PPO checkpoint/seed/kind)
uses the 11-25 validation split; supervised policies are fitted on the 11-25 train split. The 246 unused
traces (and, for continuity, the 71-prompt 11-25 test split) are only scored.
"""
import glob
import itertools
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, "/ceph_data/jsh030809/SD-RL")
HERE = "/ceph_data/jsh030809/SD-RL/results/2026-12-08_vispec_rl_review/e2b_coupling"
sys.path.insert(0, HERE)

BETAS = (-2.0, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0)
PHIS = (0.0, 0.5, 1.0, 2.0)
# backlog variant: threshold shift per 32 backlog entries (finer grid, positive = shallower when backlogged)
BETAS_BACKLOG = (-0.5, -0.25, 0.0, 0.05, 0.1, 0.15, 0.25, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)


def walls_of(eps, cp, table_fn):
    import coupling as C
    out = []
    for ce in eps:
        out.append(C.rollout_tables(ce, cp, table_fn(ce)[None])[0][0])
    return np.array(out)


def rollout_stats(eps, cp, table_fn):
    import coupling as C
    w, cyc, dep, car = [], [], [], []
    for ce in eps:
        t, c, d, x = C.rollout_tables(ce, cp, table_fn(ce)[None])
        w.append(t[0]); cyc.append(c[0]); dep.append(d[0]); car.append(x[0])
    return np.array(w), np.array(cyc), np.array(dep), np.array(car)


def tune_rules(val, cp, ref_speed, dsid, taus, betas, phis):
    import coupling as C
    n = np.array([ce.n_out for ce in val], dtype=np.float64)
    combos = list(itertools.product(taus, betas, phis))
    walls = np.zeros((len(val), len(combos)))
    for i, ce in enumerate(val):
        tabs = C.rule_tables(ce, cp, taus, betas, phis)
        walls[i] = C.rollout_tables(ce, cp, tabs)[0]
    scores = np.array([C.pooled_ratio(n / walls[:, j], ref_speed, dsid) for j in range(len(combos))])
    j = int(np.argmax(scores))
    return combos[j], float(scores[j]), scores, combos


def visited_states(ce, cp, table, eps_explore, rng):
    import coupling as C
    base, g_next, unit, hidden = ce.pieces(cp)
    p, g, out = 0, 0, []
    while True:
        a = int(table[p, g])
        if eps_explore and rng.random() < eps_explore:
            a = int(rng.integers(C.N_ACT))
        out.append((p, g))
        if ce.terminal[p, a]:
            return out
        p, g = int(ce.next_roots[p, a]), int(C.next_state(cp, g, g_next[p, a]))


def fit_supervised(train, cp, rule_tau, label, seed=0):
    """Logistic stop/continue policy imitating a clairvoyant's depth (label 'myopic' = one-cycle, 'dp' = planner)
    at states visited by the tuned plain rule with exploration 0 / 0.25 / 0.5 (train split only)."""
    import torch
    import coupling as C
    rng = np.random.default_rng(seed)
    X, Y = [], []
    for ce in train:
        sf = C.state_feats(ce, cp)
        rule = C.rule_tables(ce, cp, (rule_tau,))[0]
        target = C.myopic_table(ce, cp) if label == "myopic" else C.dp(ce, cp)[1]
        for ex in (0.0, 0.25, 0.5):
            for p, g in visited_states(ce, cp, rule, ex, rng):
                a = int(target[p, g])
                for k in range(min(a, 4) + 1):
                    X.append(np.concatenate([ce.features[p, k], sf[g, k]]))
                    Y.append(1.0 if k < a else 0.0)
    X = torch.tensor(np.array(X), dtype=torch.float64)
    Y = torch.tensor(np.array(Y), dtype=torch.float64)
    w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1, max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(X @ w + b, Y) + 1e-4 * (w ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        acc = float((((X @ w + b) > 0).double() == Y).double().mean())
    return {"weights": w.detach().tolist(), "bias": float(b.detach()), "n_decisions": int(len(Y)),
            "train_decision_accuracy": acc, "continue_rate": float(Y.mean())}


def main():
    import coupling as C
    name, variant, kappa, lam, out_path = sys.argv[1:6]
    cp = C.Coupling(variant, float(kappa), float(lam))
    t0 = time.time()
    sets = C.load_split_sets(("train", "val", "test"))
    sealed = C.load_sealed()
    train, val, test71 = sets["train"], sets["val"], sets["test"]
    print(f"[eval {name}] loaded in {time.time()-t0:.1f}s", flush=True)
    dsid = {"val": np.array([ce.ds for ce in val]), "test71": np.array([ce.ds for ce in test71]),
            "sealed246": np.array([ce.ds for ce in sealed])}
    groups = {"val": val, "test71": test71, "sealed246": sealed}
    nout = {k: np.array([ce.n_out for ce in v], dtype=np.float64) for k, v in groups.items()}
    fixed = {k: walls_of(v, cp, lambda ce: C.fixed_table(ce, 2, cp)) for k, v in groups.items()}
    ref = {k: nout[k] / fixed[k] for k in groups}

    # ---- rules (validation-tuned)
    (tau_p, _, _), s_plain, _, _ = tune_rules(val, cp, ref["val"], dsid["val"], C.FINE_TAUS, (0.0,), (0.0,))
    phis = PHIS if variant.startswith("hidden") else (0.0,)
    betas = BETAS_BACKLOG if variant == "backlog" else BETAS
    (tau_a, beta_a, phi_a), s_aware, scores_aware, combos = tune_rules(val, cp, ref["val"], dsid["val"], C.FINE_TAUS,
                                                                        betas, phis)
    tau_1125 = None
    (tau_1125, _, _), s_1125, _, _ = tune_rules(val, cp, ref["val"], dsid["val"],
                                                 (0.02, 0.05, 0.10, 0.20, 0.30, 0.50, 0.70), (0.0,), (0.0,))
    print(f"[eval {name}] plain tau={tau_p} val {s_plain:.4f}; aware tau={tau_a} beta={beta_a} phi={phi_a} val {s_aware:.4f}",
          flush=True)

    # ---- supervised one-cycle policy and supervised imitation of the DP planner
    sup = {}
    for label in ("myopic", "dp"):
        sup[label] = fit_supervised(train, cp, tau_p, label)
        sup[label]["val_score"] = C.pooled_ratio(
            nout["val"] / walls_of(val, cp, lambda ce, pol=sup[label]: C.linear_table(ce, cp, pol)), ref["val"], dsid["val"])
        print(f"[eval {name}] supervised-{label}: acc {sup[label]['train_decision_accuracy']:.3f} val {sup[label]['val_score']:.4f}",
              flush=True)

    # ---- PPO runs (selection on validation only)
    runs = []
    for f in sorted(glob.glob(os.path.join(HERE, "ppo", f"{name}_*.json"))):
        r = json.load(open(f))
        runs.append({"file": os.path.basename(f), "kind": r["kind"], "init": r["init"], "seed": r["seed"],
                     "updates": r["updates"], "best": r["best"],
                     "curve": [[e["update"], e["validation_vs_fixed20"]] for e in r["logs"] if "validation_vs_fixed20" in e]})
    ppo_sel = {}
    for kind, init in itertools.product(("oracle", "gain"), ("warm", "cold")):
        cand = [r for r in runs if r["kind"] == kind and r["init"] == init]
        if cand:
            ppo_sel[f"ppo_{kind}_{init}"] = max(cand, key=lambda r: r["best"]["validation_vs_fixed20"])
    if ppo_sel:
        ppo_sel["ppo_selected"] = max(ppo_sel.values(), key=lambda r: r["best"]["validation_vs_fixed20"])

    # ---- arms
    arms = {
        "fixed_d3": lambda ce: C.fixed_table(ce, 2, cp),
        "plain_rule": lambda ce: C.rule_tables(ce, cp, (tau_p,))[0],
        "plain_rule_1125grid": lambda ce: C.rule_tables(ce, cp, (tau_1125,))[0],
        "aware_rule": lambda ce: C.rule_tables(ce, cp, (tau_a,), (beta_a,), (phi_a,))[0],
        "supervised_one_cycle": lambda ce: C.linear_table(ce, cp, sup["myopic"]),
        "supervised_imitate_dp": lambda ce: C.linear_table(ce, cp, sup["dp"]),
        "myopic_clairvoyant": lambda ce: C.myopic_table(ce, cp),
        "myopic_clairvoyant_fold": lambda ce: C.myopic_table(ce, cp, fold=True),
        "dp_clairvoyant": lambda ce: C.dp(ce, cp)[1],
    }
    for k, r in ppo_sel.items():
        arms[k] = (lambda ce, pol=r["best"]["policy"]: C.linear_table(ce, cp, pol))
    res = {"setting": name, "coupling": cp.__dict__,
           "selection": {"plain_rule_tau": tau_p, "plain_rule_val": s_plain,
                         "plain_rule_1125grid_tau": tau_1125, "plain_rule_1125grid_val": s_1125,
                         "aware_rule": {"tau": tau_a, "beta": beta_a, "phi": phi_a, "val": s_aware},
                         "aware_rule_val_by_phi": {str(phi): float(max(s for s, c in zip(scores_aware, combos) if c[2] == phi))
                                                   for phi in phis},
                         "aware_rule_val_by_beta": {str(beta): float(max(s for s, c in zip(scores_aware, combos) if c[1] == beta))
                                                    for beta in betas},
                         "supervised": sup,
                         "ppo": {k: {"file": r["file"], "kind": r["kind"], "init": r["init"], "seed": r["seed"],
                                     "update": r["best"]["update"], "val": r["best"]["validation_vs_fixed20"],
                                     "policy": r["best"]["policy"]} for k, r in ppo_sel.items()},
                         "ppo_runs": [{"file": r["file"], "best_val": r["best"]["validation_vs_fixed20"],
                                       "best_update": r["best"]["update"], "curve": r["curve"]} for r in runs]},
           "groups": {}}
    for gname in ("val", "test71", "sealed246"):
        eps = groups[gname]
        boots = C.boot_indices(dsid[gname], n_boot=4000, seed=1)
        W, speed, stats = {}, {}, {}
        for arm, fn in arms.items():
            w, cyc, dep, car = rollout_stats(eps, cp, fn)
            W[arm] = w
            speed[arm] = nout[gname] / w
            stats[arm] = {"vs_fixed_d3_pct": 100 * (C.pooled_ratio(speed[arm], ref[gname], dsid[gname]) - 1),
                          "mean_wall_s": float(w.mean()), "cycles_per_prompt": float(cyc.mean()),
                          "mean_depth": float(dep.mean()), "carry_share_pct": float(100 * car.sum() / w.sum())}
        g = {"n": len(eps), "arms": stats, "paired": {}}
        pre = np.array([ce.prefix for ce in eps])
        full, dec = C.share(W["myopic_clairvoyant"], W["dp_clairvoyant"], pre)
        bs = np.array([C.share(W["myopic_clairvoyant"], W["dp_clairvoyant"], pre, b) for b in boots])
        g["S_full_pct"], g["S_decode_pct"] = full, dec
        g["S_full_ci95"] = [float(v) for v in np.percentile(bs[:, 0], [2.5, 97.5])]
        g["S_decode_ci95"] = [float(v) for v in np.percentile(bs[:, 1], [2.5, 97.5])]
        full_f, dec_f = C.share(W["myopic_clairvoyant_fold"], W["dp_clairvoyant"], pre)
        g["S_fold_full_pct"], g["S_fold_decode_pct"] = full_f, dec_f
        pairs = [(a, "plain_rule") for a in arms if a not in ("plain_rule",)]
        pairs += [(a, "aware_rule") for a in arms if a.startswith("ppo") or a.startswith("supervised")]
        for a, b in pairs:
            g["paired"][f"{a}__vs__{b}"] = C.ratio_ci(speed[a], speed[b], dsid[gname], boots)
        # share of the plain-rule -> DP gap closed
        gap = C.pooled_ratio(speed["dp_clairvoyant"], speed["plain_rule"], dsid[gname]) - 1
        g["gap_closed_vs_plain_to_dp"] = {a: float((C.pooled_ratio(speed[a], speed["plain_rule"], dsid[gname]) - 1) / gap)
                                          for a in arms if gap > 0}
        res["groups"][gname] = g
        print(f"[eval {name}] {gname}: " + ", ".join(
            f"{a} {g['paired'][f'{a}__vs__plain_rule']['pct']:+.2f}%" for a in arms if a != "plain_rule"), flush=True)
    res["seconds"] = time.time() - t0
    with open(out_path, "w") as f:
        json.dump(res, f, indent=1)
    print(f"[eval {name}] wrote {out_path} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
