"""E2b step 2: planning share S(kappa) = (T_myopic - T_DP) / T_myopic under inter-cycle coupling.

Usage: sweep_s.py <variant: real|additive|hidden|additive_ver|hidden_ver|backlog> <out.json>
Selection of the S~10% / S~20% strengths uses train+val of the 11-25 split only; the 246 unused
traces are only scored.
"""
import json
import sys
import time

import numpy as np

sys.path.insert(0, "/ceph_data/jsh030809/SD-RL")
sys.path.insert(0, "/ceph_data/jsh030809/SD-RL/results/2026-12-08_vispec_rl_review/e2b_coupling")


def evaluate_setting(eps, cp):
    import coupling as C
    t_dp, t_my, t_fold, carry_dp, carry_my, cyc_dp, cyc_my, dep_dp, dep_my = ([] for _ in range(9))
    for ce in eps:
        _, A = C.dp(ce, cp)
        tabs = np.stack([A, C.myopic_table(ce, cp), C.myopic_table(ce, cp, fold=True)])
        tot, cyc, dep, carry = C.rollout_tables(ce, cp, tabs)
        t_dp.append(tot[0]); t_my.append(tot[1]); t_fold.append(tot[2])
        carry_dp.append(carry[0]); carry_my.append(carry[1])
        cyc_dp.append(cyc[0]); cyc_my.append(cyc[1]); dep_dp.append(dep[0]); dep_my.append(dep[1])
    a = lambda v: np.asarray(v, dtype=np.float64)
    return {"t_dp": a(t_dp), "t_my": a(t_my), "t_fold": a(t_fold), "carry_dp": a(carry_dp), "carry_my": a(carry_my),
            "cyc_dp": a(cyc_dp), "cyc_my": a(cyc_my), "dep_dp": a(dep_dp), "dep_my": a(dep_my)}


def summarize(eps, r, boots=None):
    import coupling as C
    pre = np.array([ce.prefix for ce in eps])
    s_full, s_dec = C.share(r["t_my"], r["t_dp"], pre)
    f_full, f_dec = C.share(r["t_fold"], r["t_dp"], pre)
    out = {"S_full_pct": s_full, "S_decode_pct": s_dec, "S_fold_full_pct": f_full, "S_fold_decode_pct": f_dec,
           "carry_share_of_time_dp_pct": 100 * r["carry_dp"].sum() / r["t_dp"].sum(),
           "carry_share_of_time_myopic_pct": 100 * r["carry_my"].sum() / r["t_my"].sum(),
           "carry_per_cycle_ms_dp": 1e3 * r["carry_dp"].sum() / r["cyc_dp"].sum(),
           "cycles_per_prompt_dp": float(r["cyc_dp"].mean()), "cycles_per_prompt_myopic": float(r["cyc_my"].mean()),
           "mean_depth_dp": float(r["dep_dp"].mean()), "mean_depth_myopic": float(r["dep_my"].mean())}
    if boots is not None:
        bs = np.array([C.share(r["t_my"], r["t_dp"], pre, b) for b in boots])
        out["S_full_ci95"] = [float(v) for v in np.percentile(bs[:, 0], [2.5, 97.5])]
        out["S_decode_ci95"] = [float(v) for v in np.percentile(bs[:, 1], [2.5, 97.5])]
    return out


def main():
    import coupling as C
    variant, out_path = sys.argv[1], sys.argv[2]
    t0 = time.time()
    sets = C.load_split_sets(("train", "val", "test"))
    sel = sets["train"] + sets["val"]
    sealed = C.load_sealed()
    print(f"[{variant}] loaded {len(sel)} train+val, {len(sets['test'])} test71, {len(sealed)} sealed in {time.time()-t0:.1f}s",
          flush=True)
    ds_sealed = np.array([ce.ds for ce in sealed])
    boots = C.boot_indices(ds_sealed, n_boot=2000, seed=0)
    # sanity: kappa = 1 real model reproduces the oracle_train accounting
    if variant == "real":
        from vispec.rl import oracle_train as ot
        cp = C.Coupling("real", 1.0, 0.0)
        for ce in sel[:5]:
            V, A = C.dp(ce, cp)
            fold = C.myopic_table(ce, cp, fold=True)
            tot = C.rollout_tables(ce, cp, np.stack([A, fold]))[0]
            print(f"  check {ce.sid}: DP {tot[0]-ce.prefix:.6f} vs V[0,0] {V[0,0]:.6f}", flush=True)
    if variant == "real":
        grid = [0.0, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0]
        mk = lambda k: C.Coupling("real", k, 0.0)
    else:
        grid = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 7.5, 10.0, 20.0, 50.0]
        mk = lambda k: C.Coupling(variant, 1.0, k)
    rows = []
    for k in grid:
        cp = mk(k)
        r_sel = evaluate_setting(sel, cp)
        r_sea = evaluate_setting(sealed, cp)
        row = {"strength": k, "coupling": cp.__dict__, "trainval": summarize(sel, r_sel),
               "sealed246": summarize(sealed, r_sea, boots)}
        rows.append(row)
        print(f"[{variant}] k={k:g}: S_full trainval {row['trainval']['S_full_pct']:.2f}% (fold {row['trainval']['S_fold_full_pct']:.2f}%) "
              f"dec {row['trainval']['S_decode_pct']:.2f}% | sealed {row['sealed246']['S_full_pct']:.2f}% "
              f"{np.round(row['sealed246']['S_full_ci95'], 2)} | carry share DP {row['trainval']['carry_share_of_time_dp_pct']:.1f}% "
              f"| depth DP {row['trainval']['mean_depth_dp']:.2f} myopic {row['trainval']['mean_depth_myopic']:.2f} "
              f"({time.time()-t0:.0f}s)", flush=True)
    result = {"variant": variant, "grid": rows}
    # targets S ~ 10% and 20% (full request, train+val), bisection between grid points
    if variant != "real":
        targets = {}
        S = np.array([r["trainval"]["S_full_pct"] for r in rows])
        for target in (10.0, 20.0):
            above = np.flatnonzero(S >= target)
            if not len(above):
                targets[str(int(target))] = {"reachable": False, "max_S_full_pct": float(S.max()),
                                             "at_strength": float(grid[int(S.argmax())])}
                continue
            j = int(above[0])
            if j == 0:
                targets[str(int(target))] = {"reachable": True, "strength": grid[0]}
                continue
            lo, hi = grid[j - 1], grid[j]
            for _ in range(10):
                mid = 0.5 * (lo + hi)
                s_mid = summarize(sel, evaluate_setting(sel, mk(mid)))["S_full_pct"]
                if s_mid >= target:
                    hi = mid
                else:
                    lo = mid
            lam = round(hi, 4)
            cp = mk(lam)
            r_sel = evaluate_setting(sel, cp)
            r_sea = evaluate_setting(sealed, cp)
            targets[str(int(target))] = {"reachable": True, "strength": lam, "trainval": summarize(sel, r_sel),
                                         "sealed246": summarize(sealed, r_sea, boots)}
            print(f"[{variant}] target S={target}%: lam={lam} -> trainval {targets[str(int(target))]['trainval']['S_full_pct']:.2f}% "
                  f"sealed {targets[str(int(target))]['sealed246']['S_full_pct']:.2f}%", flush=True)
        result["targets"] = targets
    with open(out_path, "w") as f:
        json.dump(result, f, indent=1)
    print(f"[{variant}] wrote {out_path} in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
