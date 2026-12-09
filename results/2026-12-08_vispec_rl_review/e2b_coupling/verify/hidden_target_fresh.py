"""Fresh (cache-cleared) train+val summaries at the hidden S10 / S20 strengths actually used downstream, and the
sensitivity of S to small changes in lambda (hidden and, for comparison, additive / backlog)."""
import sys

HERE = "/ceph_data/jsh030809/SD-RL/results/2026-12-08_vispec_rl_review/e2b_coupling"
sys.path.insert(0, "/ceph_data/jsh030809/SD-RL")
sys.path.insert(0, HERE)


def main():
    import coupling as C
    from sweep_s import evaluate_setting, summarize
    sets = C.load_split_sets(("train", "val"))
    eps = sets["train"] + sets["val"]

    def fresh(kind, lam):
        for ce in eps:
            ce.cache.clear()
        return summarize(eps, evaluate_setting(eps, C.Coupling(kind, 1.0, lam)))

    for kind, lam in (("hidden", 10.6738), ("hidden", 18.7988)):
        s = fresh(kind, lam)
        print(f"{kind} lam={lam} FRESH train+val: S {s['S_full_pct']:.3f} S_fold {s['S_fold_full_pct']:.3f} "
              f"carry share DP {s['carry_share_of_time_dp_pct']:.2f} depth DP {s['mean_depth_dp']:.3f}", flush=True)
    for kind, lam in (("hidden", 10.6738), ("hidden", 18.7988), ("additive", 15.0488), ("backlog", 6.1743)):
        vals = []
        for f in (0.99, 0.995, 0.999, 1.0, 1.001, 1.005, 1.01):
            vals.append(round(fresh(kind, lam * f)["S_full_pct"], 3))
        print(f"{kind} S(lam x [0.99, 0.995, 0.999, 1, 1.001, 1.005, 1.01]) = {vals}", flush=True)


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
