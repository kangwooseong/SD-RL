"""Smoke test of coupling.py on a few episodes."""
import sys, time
import numpy as np
sys.path.insert(0, "/ceph_data/jsh030809/SD-RL")
sys.path.insert(0, "/ceph_data/jsh030809/SD-RL/results/2026-12-08_vispec_rl_review/e2b_coupling")


def main():
    import coupling as C
    from vispec.rl import oracle_train as ot
    t0 = time.time()
    sets = C.load_split_sets(("val",))
    eps = sets["val"]
    print("loaded", len(eps), f"{time.time()-t0:.1f}s")
    # check vs oracle_train accounting at kappa = 1
    cp = C.Coupling("real", 1.0, 0.0)
    for ce in eps[:3]:
        V, A = C.dp(ce, cp)
        tot = C.rollout_tables(ce, cp, A[None])[0][0]
        # reference: ot oracle values = cycle_times with catch-up folded
        ct = ce.base0 + ce.catch
        vals, acts = ot.oracle_values(ce.next_roots, ct)
        print(ce.sid, "DP", round(tot - ce.prefix, 6), "V00", round(V[0, 0], 6), "ot", round(vals[0], 6))
    t1 = time.time()
    for kind, lam in (("additive", 1.0), ("hidden", 1.0), ("hidden", 5.0)):
        cp = C.Coupling(kind, 1.0, lam)
        tdp, tmy, tf = [], [], []
        for ce in eps:
            V, A = C.dp(ce, cp)
            tabs = np.stack([A, C.myopic_table(ce, cp), C.myopic_table(ce, cp, fold=True)])
            tot = C.rollout_tables(ce, cp, tabs)[0]
            assert abs(tot[0] - ce.prefix - V[0, 0]) < 1e-9, (tot[0] - ce.prefix, V[0, 0])
            tdp.append(tot[0]); tmy.append(tot[1]); tf.append(tot[2])
        tdp, tmy, tf = map(np.array, (tdp, tmy, tf))
        print(kind, lam, "S", round(100 * (tmy.sum() - tdp.sum()) / tmy.sum(), 2), "S_fold", round(100 * (tf.sum() - tdp.sum()) / tf.sum(), 2),
              f"{time.time()-t1:.1f}s")
    # rules
    t2 = time.time()
    cp = C.Coupling("hidden", 1.0, 1.0)
    ce = eps[0]
    tabs = C.rule_tables(ce, cp, C.FINE_TAUS, (-1.0, 0.0, 1.0), (0.0, 1.0))
    tot = C.rollout_tables(ce, cp, tabs)[0]
    print("rules", tabs.shape, tot.min(), tot.max(), f"{time.time()-t2:.2f}s")


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
