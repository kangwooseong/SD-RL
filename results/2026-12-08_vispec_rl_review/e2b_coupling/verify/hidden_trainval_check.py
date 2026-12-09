"""Recompute hidden-variant S on train+val with the E2b code (coupling.py) and with the verifier's independent code."""
import json
import sys

import numpy as np

HERE = "/ceph_data/jsh030809/SD-RL/results/2026-12-08_vispec_rl_review/e2b_coupling"
sys.path.insert(0, "/ceph_data/jsh030809/SD-RL")
sys.path.insert(0, HERE)
sys.path.insert(0, HERE + "/verify")


def s_e2b(C, eps, cp):
    t_dp, t_my = [], []
    for ce in eps:
        _, A = C.dp(ce, cp)
        tot = C.rollout_tables(ce, cp, np.stack([A, C.myopic_table(ce, cp)]))[0]
        t_dp.append(tot[0]); t_my.append(tot[1])
    t_dp, t_my = np.array(t_dp), np.array(t_my)
    return 100 * (t_my.sum() - t_dp.sum()) / t_my.sum(), t_dp, t_my


def main():
    import coupling as C
    from verify_indep_S import dp_policy, myopic_policy, replay
    sets = C.load_split_sets(("train", "val"))
    sw = json.load(open(HERE + "/s_sweep_hidden.json"))
    for split_names in (("train", "val"),):
        eps = sets["train"] + sets["val"]
        for lam in (5.0, 10.0, 10.6738, 18.7988, 20.0):
            S, t_dp, t_my = s_e2b(C, eps, C.Coupling("hidden", 1.0, lam))
            t_dp2 = np.array([replay(ce, "hidden", lam, dp_policy(ce, "hidden", lam)) for ce in eps])
            t_my2 = np.array([replay(ce, "hidden", lam, myopic_policy(ce, "hidden", lam)) for ce in eps])
            S2 = 100 * (t_my2.sum() - t_dp2.sum()) / t_my2.sum()
            rep = [r["trainval"]["S_full_pct"] for r in sw["grid"] if abs(r["strength"] - lam) < 1e-9]
            rep += [t["trainval"]["S_full_pct"] for t in sw["targets"].values() if abs(t["strength"] - lam) < 1e-9]
            print(f"lam={lam}: S e2b-code {S:.3f}  indep {S2:.3f}  reported {rep}  max|dDP| {np.abs(t_dp-t_dp2).max():.2e} "
                  f"max|dMy| {np.abs(t_my-t_my2).max():.2e} n_my_diff {(np.abs(t_my-t_my2)>1e-9).sum()}", flush=True)


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
