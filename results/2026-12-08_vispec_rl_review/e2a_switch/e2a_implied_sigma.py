"""Side analysis for E2a: which per-switch overhead would by itself explain the sim-to-live loss of the rule?

The review found the confidence rule (tau 0.1, budget 20, max depth 6) at +4.29% over the default (3, 30)
in simulation but +1.67% live on the same 71 test prompts (evidence/sim_vs_live/sim_vs_live_rule.out.txt,
pooled mean prompt tok/s). Here the same rule is replayed in the oracle_train simulator with a switch cost
sigma, and sigma is scanned until the simulated gain equals the live gain. This is an upper bound on a
per-switch overhead (other live overheads are ignored), not a measurement. Writes implied_sigma.json.
"""

import sys

import numpy as np

sys.path.insert(0, "/ceph_data/jsh030809/SD-RL")
sys.path.insert(0, "/ceph_data/jsh030809/SD-RL/results/2026-12-08_vispec_rl_review/e2a_switch")

LIVE_GAIN = 1.67
SIM_GAIN_REVIEW = 4.29


def main():
    import e2a_lib as L
    sets = L.load_sets(("test",))
    p = L.Pack(sets["test"])
    default_speed = p.n_out / np.array([ep.default[0] for *_, ep in sets["test"]])
    grid = np.round(np.arange(0, 6.01, 0.05), 2)
    rows = []
    for s_ms in grid:
        r = L.simulate(p, L.decide_rule(p, [0.1]), 1, s_ms / 1000)
        sp = p.n_out / (p.prefix + r["decode"][0])
        rows.append({"sigma_ms": float(s_ms), "pooled_gain_vs_default_pct": float(100 * (sp.mean() / default_speed.mean() - 1)),
                     "switch_per_cycle": float(r["switches"].sum() / r["cycles"].sum())})
    g = np.array([x["pooled_gain_vs_default_pct"] for x in rows])
    i = int(np.argmin(np.abs(g - LIVE_GAIN)))
    out = {"prompts": int(p.N), "rule": {"tau": 0.1, "budget": 20, "max_depth": 6},
           "sim_gain_sigma0_pct": float(g[0]), "review_sim_gain_pct": SIM_GAIN_REVIEW, "live_gain_pct": LIVE_GAIN,
           "implied_sigma_ms": float(grid[i]), "gain_at_implied_pct": float(g[i]),
           "switch_per_cycle_sigma0": rows[0]["switch_per_cycle"], "curve": rows,
           "note": "cost model fitted on train profiles (oracle_train); the review's +4.29% used all profiles and "
                   "the motivation rollout, hence the small difference at sigma = 0"}
    L.jdump(out, L.OUT / "implied_sigma.json")
    L.log(f"rule tau 0.1 on {p.N} test prompts: sim gain vs default at sigma 0 = {g[0]:+.2f}% "
          f"(switches/cycle {rows[0]['switch_per_cycle']:.2f}); live +{LIVE_GAIN}% reached at sigma ~ {grid[i]} ms "
          f"(sim {g[i]:+.2f}%)")


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
