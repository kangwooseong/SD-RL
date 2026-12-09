"""Diagnostic for E2a: direct policy search (cross-entropy method) over the PPO policy class.

Same linear continue/stop policy and features as e2a_ppo.py (five oracle_train depth features + previous
budget), same environment and sigma. CEM maximises the exact simulated train-split throughput of the
deterministic policy (population 400, 40 elites, 25 iterations), from three starts: the Schmitt rule
(h = 1 hysteresis, as PPO warmhys), the best fixed depth (as PPO warmfix) and zero. Candidates: the best
train policy of every iteration and the final mean; the 10 best by train are scored on validation and the
best is kept (same two-stage protocol as the rules). This tells whether the policy class contains a causal
policy better than the hysteresis rule, independent of PPO's optimisation.
Usage: e2a_cem.py SIGMA_MS:START:SEED [...]. Writes cem_runs/<tag>.json.
"""

import sys
import time

import numpy as np

sys.path.insert(0, "/ceph_data/jsh030809/SD-RL")
sys.path.insert(0, "/ceph_data/jsh030809/SD-RL/results/2026-12-08_vispec_rl_review/e2a_switch")

POP, ELITE, ITERS = 400, 40, 25
_CACHE = {}


def data():
    import e2a_lib as L
    if not _CACHE:
        sets = L.load_sets(("train", "val"))
        _CACHE["train"], _CACHE["val"] = L.Pack(sets["train"]), L.Pack(sets["val"])
    return _CACHE


def score(L, pack, thetas, sigma):
    thetas = np.atleast_2d(thetas)
    out = []
    for s in range(0, len(thetas), 200):
        t = thetas[s:s + 200]
        r = L.simulate(pack, L.decide_linear(pack, t[:, :L.FEAT_DIM], t[:, L.FEAT_DIM]), len(t), sigma)
        out.append(L.rel_score(pack, r["decode"]))
    return np.concatenate(out)


def run(spec):
    import e2a_lib as L
    s_ms, start, seed = spec.split(":")
    s_ms, seed = float(s_ms), int(seed)
    sigma = s_ms / 1000
    tag = f"s{s_ms:g}_{start}_seed{seed}"
    out_dir = L.OUT / "cem_runs"
    out_dir.mkdir(exist_ok=True)
    if (out_dir / f"{tag}.json").exists():
        return
    d = data()
    tr, va = d["train"], d["val"]
    rng = np.random.default_rng(1000 + seed)
    if start == "schmitt":
        tau, dd, du, _, _ = L.select_schmitt(tr, va, sigma)
        w, b = L.schmitt_linear(tau, dd, du)
        std = np.full(L.FEAT_DIM + 1, 1.0)
    elif start == "fixed":
        ft = L.rel_score(tr, L.simulate(tr, L.decide_fixed(range(6)), 6, sigma)["decode"])
        fv = L.rel_score(va, L.simulate(va, L.decide_fixed(range(6)), 6, sigma)["decode"])
        w, b = L.fixed_linear(L.select_two_stage(ft, fv) + 1)
        std = np.full(L.FEAT_DIM + 1, 1.0)
    elif start == "zero":
        w, b = np.zeros(L.FEAT_DIM), 0.0
        std = np.full(L.FEAT_DIM + 1, 3.0)
    else:
        raise ValueError(start)
    mean = np.append(w, b)
    init_mean = mean.copy()
    init_train = float(score(L, tr, mean, sigma)[0])
    pool, hist = [(init_train, mean.copy(), -1)], []
    t0 = time.time()
    for it in range(ITERS):
        th = mean + std * rng.standard_normal((POP, len(mean)))
        th[0] = mean
        sc = score(L, tr, th, sigma)
        el = np.argsort(-sc)[:ELITE]
        mean = th[el].mean(0)
        std = 0.7 * th[el].std(0) + 0.3 * std + 0.02
        pool.append((float(sc[el[0]]), th[el[0]].copy(), it))
        hist.append({"iter": it, "best_train": float(sc[el[0]]), "elite_mean_train": float(sc[el].mean()),
                     "mean_std": float(std.mean())})
    final = float(score(L, tr, mean, sigma)[0])
    pool.append((final, mean.copy(), ITERS))
    pool.sort(key=lambda x: -x[0])
    top = pool[:10]
    vals = score(L, va, np.stack([p[1] for p in top]), sigma)
    k = int(np.argmax(vals))
    res = {"sigma_ms": s_ms, "start": start, "seed": seed, "pop": POP, "elite": ELITE, "iters": ITERS,
           "init_train": init_train,
           "init_policy": {"weights": init_mean[:L.FEAT_DIM].tolist(), "bias": float(init_mean[L.FEAT_DIM])},
           "selected": {"weights": top[k][1][:L.FEAT_DIM].tolist(), "bias": float(top[k][1][L.FEAT_DIM]),
                        "train": top[k][0], "val": float(vals[k]), "iter": top[k][2]},
           "top10": [{"train": p[0], "val": float(v), "iter": p[2]} for p, v in zip(top, vals)],
           "history": hist, "seconds": time.time() - t0}
    L.jdump(res, out_dir / f"{tag}.json")
    L.log(f"cem {tag}: init train {init_train:.4f} -> best train {top[0][0]:.4f}; selected val {vals[k]:.4f} "
          f"({time.time() - t0:.0f}s)")


def main():
    for spec in sys.argv[1:]:
        run(spec)


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
