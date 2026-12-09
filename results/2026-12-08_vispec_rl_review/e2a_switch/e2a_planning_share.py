"""Step 2 of E2a: planning share S(sigma) = 1 - T_DP / T_myopic under a per-switch overhead sigma.

DP clairvoyant: hindsight dynamic programme whose state includes the previous budget.
Myopic clairvoyant: best budget for the current cycle given the previous budget (max credited tokens /
(cycle time + switch cost)), ignoring the future. Both know the true acceptance of every budget.
Depth-only space (oracle_train: depth 1..6 at total_token 20) is primary; the joint space (depth 1..6 x
total_token 10..60) is reported as a secondary curve. The sigma values used for the policy comparison are
chosen on the train split only. Writes planning_share.json.
"""

import sys
import time

import numpy as np

sys.path.insert(0, "/ceph_data/jsh030809/SD-RL")
sys.path.insert(0, "/ceph_data/jsh030809/SD-RL/results/2026-12-08_vispec_rl_review/e2a_switch")

SIGMAS_MS = [0, 0.5, 1, 1.75, 2, 3, 4, 6, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 72, 80, 88, 96,
             112, 128, 160, 192, 256, 512, 1000, 10000]
B = 2000


def per_prompt(items, space, s):
    import e2a_lib as L
    rows = []
    for ds, src, sid, ep in items:
        nxt, cyc = (ep.next_roots, ep.cycle_times) if space == "depth" else ep.joint
        td, swd, cd = L.dp_rollout(nxt, cyc, s)
        tm, swm, cm = L.myopic_rollout(nxt, cyc, s)
        rows.append((ep.prefix, td, tm, swd, swm, cd, cm))
    return np.array(rows)


def shares(R, idx=None):
    pre, td, tm = R[:, 0], R[:, 1], R[:, 2]
    if idx is None:
        return (1 - (pre + td).sum() / (pre + tm).sum(), 1 - td.sum() / tm.sum())
    return (1 - (pre[idx] + td[idx]).sum(-1) / (pre[idx] + tm[idx]).sum(-1),
            1 - td[idx].sum(-1) / tm[idx].sum(-1))


def main():
    import e2a_lib as L
    t0 = time.time()
    sets = L.load_sets(("train", "val", "sealed"), joint=True)
    L.log(f"loaded {[(k, len(v)) for k, v in sets.items()]} in {time.time() - t0:.1f}s")
    costs = L.cost_models()
    ctx = {}
    for ds, _, _, ep in sets["train"]:
        ctx.setdefault(ds, []).append(ep)
    verify = {}
    for ds, eps in ctx.items():
        c = costs[ds]
        mean_ctx = np.mean([L.Pack([(ds, "mot", "x", ep)]).items[0][3].features[:, 0, 4].mean() * 4096 for ep in eps])
        verify[ds] = {"verify_ms_size19": float(1000 * c.verify(19, mean_ctx)), "mean_ctx": float(mean_ctx),
                      "draft_ms_per_level": float(1000 * c.draft_w[1]), "draft_ms_per_node": float(1000 * c.draft_w[2])}
    v_all = float(np.mean([v["verify_ms_size19"] for v in verify.values()]))
    L.log(f"verify cost per cycle (ms): {verify}")
    out = {"sigmas_ms": SIGMAS_MS, "verify": verify, "verify_ms_mean": v_all, "B": B, "curves": {}}
    for space in ("depth", "joint"):
        for name, items in sets.items():
            ds_arr = np.array([L.DATASETS.index(it[0]) for it in items])
            bidx = L.boot_index(ds_arr, B, seed=11)
            curve = []
            for s_ms in SIGMAS_MS:
                R = per_prompt(items, space, s_ms / 1000)
                sf, sd = shares(R)
                bf, bd = shares(R, bidx)
                curve.append({"sigma_ms": s_ms, "sigma_over_verify": s_ms / v_all,
                              "S_full_pct": 100 * sf, "S_full_ci95": list(100 * np.percentile(bf, [2.5, 97.5])),
                              "S_decode_pct": 100 * sd, "S_decode_ci95": list(100 * np.percentile(bd, [2.5, 97.5])),
                              "switch_per_cycle_dp": float(R[:, 3].sum() / R[:, 5].sum()),
                              "switch_per_cycle_myopic": float(R[:, 4].sum() / R[:, 6].sum()),
                              "cycles_per_prompt_dp": float(R[:, 5].mean()),
                              "cycles_per_prompt_myopic": float(R[:, 6].mean())})
            out["curves"][f"{space}/{name}"] = curve
            L.log(f"{space}/{name}: " + " ".join(f"{c['sigma_ms']}:{c['S_full_pct']:.2f}" for c in curve))
    # sigma selection on the train split, depth-only, full request time
    tr = out["curves"]["depth/train"]
    S = np.array([c["S_full_pct"] for c in tr])
    sig = np.array(SIGMAS_MS, dtype=float)
    i_max = int(np.argmax(S))
    cross10 = [i for i in range(len(S)) if S[i] >= 10.0]
    i10 = cross10[0] if cross10 else i_max
    cross5 = [i for i in range(len(S)) if S[i] >= 5.0]
    i5 = cross5[0] if cross5 else i_max
    out["selection"] = {
        "rule": "train split, depth-only, full-request S: smallest grid sigma with S >= 10%; grid sigma with max S; "
                "smallest grid sigma with S >= 5% (an intermediate point). S = 20% is not reached.",
        "sigma_S10_ms": float(sig[i10]), "S10_train_pct": float(S[i10]),
        "sigma_Smax_ms": float(sig[i_max]), "Smax_train_pct": float(S[i_max]),
        "sigma_S5_ms": float(sig[i5]), "S5_train_pct": float(S[i5]),
        "S20_reached": bool((S >= 20).any()),
    }
    L.log(f"selection: {out['selection']}")
    L.jdump(out, L.OUT / "planning_share.json")
    L.log(f"wrote planning_share.json in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
