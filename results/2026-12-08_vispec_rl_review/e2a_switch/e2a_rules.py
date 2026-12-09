"""Step 3 (i)/(ii) of E2a: rule-based policies tuned under a per-switch overhead sigma.

  fixed       best fixed depth 1..6 (never switches)
  rule        confidence-threshold depth rule (oracle_train.confidence_actions), tau tuned under sigma
  hysteresis  the rule with switch hysteresis: persistence h (same-direction disagreement for h consecutive
              cycles) and margins dd / du on the log-confidence for switching down / up, plus the choice of
              the first-cycle depth (rule or fixed); 14,784 combinations
  schmitt     the h = 1, rule-first-cycle subset of hysteresis (exactly representable by the linear PPO)
Protocol: every candidate is scored on the train split; the 10 best are scored on validation and the best
of those is selected. Usage: e2a_rules.py SIGMA_MS [SIGMA_MS ...]. Writes rules_s<sigma>.json.
"""

import sys
import time

import numpy as np

sys.path.insert(0, "/ceph_data/jsh030809/SD-RL")
sys.path.insert(0, "/ceph_data/jsh030809/SD-RL/results/2026-12-08_vispec_rl_review/e2a_switch")


def main():
    import e2a_lib as L
    sets = L.load_sets(("train", "val"))
    tr, va = L.Pack(sets["train"]), L.Pack(sets["val"])
    grid = L.hysteresis_grid()
    for s_ms in map(float, sys.argv[1:]):
        t0 = time.time()
        s = s_ms / 1000
        out = {"sigma_ms": s_ms, "protocol": "train top-10 -> best on validation"}
        # fixed
        ft = L.rel_score(tr, L.simulate(tr, L.decide_fixed(range(6)), 6, s)["decode"])
        fv = L.rel_score(va, L.simulate(va, L.decide_fixed(range(6)), 6, s)["decode"])
        j = L.select_two_stage(ft, fv)
        out["fixed"] = {"depth_index": j, "depth": j + 1, "train": float(ft[j]), "val": float(fv[j]),
                        "all_train": ft.tolist(), "all_val": fv.tolist()}
        # confidence rule
        tau, st, sv, allr = L.select_rule(tr, va, s)
        out["rule"] = {"tau": tau, "train": st, "val": sv, "all": allr}
        # hysteresis grid
        ht, hsw_t = L.eval_hysteresis(tr, grid, s)
        top = np.argsort(-ht, kind="stable")[:10]
        hv_top, hsw_v = L.eval_hysteresis(va, grid[top], s)
        k = int(np.argmax(hv_top))
        j = int(top[k])
        g = grid[j]
        out["hysteresis"] = {"tau": g[0], "h": int(g[1]), "dd": g[2], "du": g[3], "init": int(g[4]),
                             "train": float(ht[j]), "val": float(hv_top[k]),
                             "train_switch_per_cycle": float(hsw_t[j]), "val_switch_per_cycle": float(hsw_v[k]),
                             "grid_size": int(len(grid)),
                             "top10": [{"tau": grid[i][0], "h": int(grid[i][1]), "dd": grid[i][2], "du": grid[i][3],
                                        "init": int(grid[i][4]), "train": float(ht[i]), "val": float(v)}
                                       for i, v in zip(top, hv_top)]}
        # Schmitt subset (h = 1, plain first cycle)
        sub = np.flatnonzero((grid[:, 1] == 1) & (grid[:, 4] == -1))
        top_s = sub[np.argsort(-ht[sub], kind="stable")[:10]]
        sv_s, _ = L.eval_hysteresis(va, grid[top_s], s)
        js = int(top_s[int(np.argmax(sv_s))])
        out["schmitt"] = {"tau": grid[js][0], "dd": grid[js][2], "du": grid[js][3], "train": float(ht[js]),
                          "val": float(sv_s.max())}
        # sanity: the grid's h = 1, no-margin, rule-first members equal the plain rule
        plain = np.flatnonzero((grid[:, 1] == 1) & (grid[:, 2] == 0) & (grid[:, 3] == 0) & (grid[:, 4] == -1))
        out["check_plain_rule_max_abs_diff"] = float(np.max(np.abs(ht[plain] - np.array(allr["train"]))))
        out["seconds"] = time.time() - t0
        L.jdump(out, L.OUT / f"rules_s{s_ms:g}.json")
        L.log(f"sigma {s_ms:g} ms: fixed d{out['fixed']['depth']} val {out['fixed']['val']:.4f} | rule tau {tau} "
              f"val {sv:.4f} | hysteresis {out['hysteresis']['tau']},{out['hysteresis']['h']},{out['hysteresis']['dd']},"
              f"{out['hysteresis']['du']},{out['hysteresis']['init']} val {out['hysteresis']['val']:.4f} | schmitt val "
              f"{out['schmitt']['val']:.4f} | check {out['check_plain_rule_max_abs_diff']:.2e} ({out['seconds']:.0f}s)")


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
