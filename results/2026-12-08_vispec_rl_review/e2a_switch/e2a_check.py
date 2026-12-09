"""Consistency checks of e2a_lib against vispec/rl/oracle_train.py at sigma = 0 (CPU)."""

import sys
import time

import numpy as np

sys.path.insert(0, "/ceph_data/jsh030809/SD-RL")
sys.path.insert(0, "/ceph_data/jsh030809/SD-RL/results/2026-12-08_vispec_rl_review/e2a_switch")


def main():
    import e2a_lib as L
    from vispec.rl import oracle_train as ot
    t0 = time.time()
    sets = L.load_sets(("train", "val"))
    L.log(f"loaded {[(k, len(v)) for k, v in sets.items()]} in {time.time() - t0:.1f}s")
    val = L.Pack(sets["val"])
    val_by_ds = {}
    for ds, _, _, ep in sets["val"]:
        val_by_ds.setdefault(ds, []).append(ep)
    # 1. DP at sigma 0 equals oracle_train's oracle values
    err = max(abs(L.dp_values(ep.next_roots, ep.cycle_times, 0.0)[2] - ep.oracle_values[0])
              for _, _, _, ep in sets["train"] + sets["val"])
    print("max |DP(sigma=0) - oracle_values[0]| =", err)
    # 2. rule and fixed via lockstep vs oracle_train.relative_speed
    taus = list(ot.CONFIDENCE_THRESHOLDS)
    r = L.simulate(val, L.decide_rule(val, taus), len(taus), 0.0)
    mine = L.rel_score(val, r["decode"])
    ref = [ot.relative_speed(val_by_ds, lambda ep, t=t: ot.confidence_actions(ep, t)) for t in taus]
    print("rule lockstep vs oracle_train:", np.round(mine, 5), np.round(ref, 5), "max abs diff", np.max(np.abs(mine - ref)))
    r = L.simulate(val, L.decide_fixed(range(6)), 6, 0.0)
    print("fixed depth 1..6 rel:", np.round(L.rel_score(val, r["decode"]), 5))
    # 3. linear policy (cold probe u90 weights, zero prev weights)
    probe = {"weights": [-0.5072166919708252, 1.683090329170227, 2.137833833694458, -2.461679697036743,
                         0.9029390811920166], "bias": 0.4401339888572693}
    W = np.zeros((1, L.FEAT_DIM))
    W[0, :5] = probe["weights"]
    r = L.simulate(val, L.decide_linear(val, W, [probe["bias"]]), 1, 0.0)
    print("probe u90 lockstep", L.rel_score(val, r["decode"]), "oracle_train",
          ot.relative_speed(val_by_ds, lambda ep: ot.policy_actions(ep, probe)))
    # 4. hysteresis with h=1, no margins, rule init == rule; timing for many combos
    C = len(taus)
    st = L.hysteresis_state(C, val.N)
    r2 = L.simulate(val, L.decide_hysteresis(val, taus, [1] * C, [0.0] * C, [0.0] * C, [-1] * C), C, 0.004, st)
    r1 = L.simulate(val, L.decide_rule(val, taus), C, 0.004)
    print("hysteresis(h=1,0,0) == rule at sigma 4ms:", np.allclose(r1["decode"], r2["decode"]))
    t1 = time.time()
    C = 600
    rng = np.random.default_rng(0)
    taus_r = rng.choice(L.tau_grid(), C)
    st = L.hysteresis_state(C, val.N)
    L.simulate(val, L.decide_hysteresis(val, taus_r, rng.integers(1, 6, C), rng.choice([0, .5, 1, 2], C),
                                        rng.choice([0, .5, 1, 2], C), rng.integers(-1, 6, C)), C, 0.004, st)
    print(f"hysteresis lockstep, {C} combos x {val.N} prompts: {time.time() - t1:.1f}s")
    # 5. DP / myopic at a few sigmas on val
    for s_ms in (0, 2, 8, 32):
        s = s_ms / 1000
        Td = np.array([L.dp_rollout(ep.next_roots, ep.cycle_times, s)[0] for _, _, _, ep in sets["val"]])
        Tm = np.array([L.myopic_rollout(ep.next_roots, ep.cycle_times, s)[0] for _, _, _, ep in sets["val"]])
        print(f"sigma {s_ms} ms: S(full) {100 * (1 - (val.prefix + Td).sum() / (val.prefix + Tm).sum()):.2f}%  "
              f"S(decode) {100 * (1 - Td.sum() / Tm.sum()):.2f}%")


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
