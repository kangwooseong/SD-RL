"""Smoke test after adding the backlog variant: old variants unchanged, DP == rollout for backlog."""
import sys, time
import numpy as np
sys.path.insert(0, "/ceph_data/jsh030809/SD-RL")
sys.path.insert(0, "/ceph_data/jsh030809/SD-RL/results/2026-12-08_vispec_rl_review/e2b_coupling")


def main():
    import coupling as C
    t0 = time.time()
    eps = C.load_split_sets(("val",))["val"]
    for kind, lam in (("additive", 1.0), ("hidden", 1.0), ("hidden", 5.0), ("backlog", 1.0), ("backlog", 5.0), ("backlog", 20.0)):
        cp = C.Coupling(kind, 1.0, lam)
        tdp, tmy, tf, dep, rule = [], [], [], [], []
        t1 = time.time()
        for ce in eps:
            V, A = C.dp(ce, cp)
            tabs = np.stack([A, C.myopic_table(ce, cp), C.myopic_table(ce, cp, fold=True)])
            tot, cyc, d, car = C.rollout_tables(ce, cp, tabs)
            assert abs(tot[0] - ce.prefix - V[0, 0]) < 1e-9, (kind, tot[0] - ce.prefix, V[0, 0])
            tdp.append(tot[0]); tmy.append(tot[1]); tf.append(tot[2]); dep.append(d)
            rule.append(C.rollout_tables(ce, cp, C.rule_tables(ce, cp, (0.1, 0.3, 0.5)))[0])
        tdp, tmy, tf, dep, rule = map(np.array, (tdp, tmy, tf, dep, rule))
        print(kind, lam, "S", round(100 * (tmy.sum() - tdp.sum()) / tmy.sum(), 2), "S_fold",
              round(100 * (tf.sum() - tdp.sum()) / tf.sum(), 2), "depth dp/my/fold", np.round(dep.mean(0), 2),
              "rule(0.1,0.3,0.5) vs dp time", np.round(rule.sum(0) / tdp.sum(), 3), f"{time.time()-t1:.1f}s", flush=True)


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
