"""Diagnose the train+val S mismatch at the hidden targets: replay sweep_s.py's bisection with and without the
CEp.pieces cache (key uses lam:g, 6 significant digits)."""
import sys

import numpy as np

HERE = "/ceph_data/jsh030809/SD-RL/results/2026-12-08_vispec_rl_review/e2b_coupling"
sys.path.insert(0, "/ceph_data/jsh030809/SD-RL")
sys.path.insert(0, HERE)


def S(C, eps, cp, clear):
    t_dp, t_my = [], []
    for ce in eps:
        if clear:
            ce.cache.clear()
        _, A = C.dp(ce, cp)
        tot = C.rollout_tables(ce, cp, np.stack([A, C.myopic_table(ce, cp)]))[0]
        t_dp.append(tot[0]); t_my.append(tot[1])
    t_dp, t_my = np.array(t_dp), np.array(t_my)
    return 100 * (t_my.sum() - t_dp.sum()) / t_my.sum()


def main():
    import coupling as C
    sets = C.load_split_sets(("train", "val"))
    eps = sets["train"] + sets["val"]
    for kind, grid_lo, grid_hi, target in (("hidden", 10.0, 20.0, 10.0), ("hidden", 10.0, 20.0, 20.0),
                                           ("additive", 10.0, 20.0, 10.0)):
        if kind == "additive":
            grid_lo, grid_hi = 10.0, 20.0
        if target == 20.0 and kind == "hidden":
            grid_lo, grid_hi = 10.0, 20.0
        for ce in eps:
            ce.cache.clear()
        mk = lambda k: C.Coupling(kind, 1.0, k)
        S(C, eps, mk(grid_lo), False); S(C, eps, mk(grid_hi), False)
        lo, hi, mids = grid_lo, grid_hi, []
        for _ in range(10):
            mid = 0.5 * (lo + hi)
            s_mid = S(C, eps, mk(mid), False)
            mids.append((mid, mk(mid).key(), round(s_mid, 3)))
            if s_mid >= target:
                hi = mid
            else:
                lo = mid
        lam = round(hi, 4)
        s_cached = S(C, eps, mk(lam), False)
        s_fresh = S(C, eps, mk(lam), True)
        print(f"{kind} target {target}: lam {lam} key {mk(lam).key()} | S with sweep cache {s_cached:.3f} | fresh {s_fresh:.3f}")
        print("   last mids", mids[-4:], flush=True)


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
