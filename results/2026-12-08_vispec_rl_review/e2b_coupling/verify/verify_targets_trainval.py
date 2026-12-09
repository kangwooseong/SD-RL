"""Independent check that the selected strengths give S ~ 10% / 20% on train+val (283 prompts), using the
independent DP / myopic / replay of verify_indep_S.py."""
import sys

import numpy as np

HERE = "/ceph_data/jsh030809/SD-RL/results/2026-12-08_vispec_rl_review/e2b_coupling"
sys.path.insert(0, "/ceph_data/jsh030809/SD-RL")
sys.path.insert(0, HERE)
sys.path.insert(0, HERE + "/verify")


def main():
    import coupling as C
    from verify_indep_S import dp_policy, myopic_policy, replay
    sets = C.load_split_sets(("train", "val"))
    eps = sets["train"] + sets["val"]
    for name, kind, lam in (("additive_S10", "additive", 15.0488), ("additive_S20", "additive", 27.3242),
                            ("hidden_S10", "hidden", 10.6738), ("hidden_S20", "hidden", 18.7988),
                            ("backlog_S10", "backlog", 6.1743), ("backlog_S20", "backlog", 12.168)):
        t_dp = np.array([replay(ce, kind, lam, dp_policy(ce, kind, lam)) for ce in eps])
        t_my = np.array([replay(ce, kind, lam, myopic_policy(ce, kind, lam)) for ce in eps])
        print(name, "n", len(eps), "S_full train+val %.3f" % (100 * (t_my.sum() - t_dp.sum()) / t_my.sum()), flush=True)


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
