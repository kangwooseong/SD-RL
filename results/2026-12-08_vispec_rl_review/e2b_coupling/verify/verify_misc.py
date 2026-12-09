"""Verifier misc checks for E2b-coupling (CPU, read-only on the experiment files).

- paired numbers quoted in notes.md that are not in the main table (cold PPO at kappa = 1, 11-25 tau grid)
- integrity of ppo/*.json (update count, checkpoint spacing) after the duplicate-launch incident
- backlog state saturation (B = 511) under the compared policies on the 246
- validation score of always-depth-1 at hidden lambda = 5 (the claimed collapse target)
"""
import glob
import json
import os
import sys

import numpy as np

ROOT = "/ceph_data/jsh030809/SD-RL"
HERE = ROOT + "/results/2026-12-08_vispec_rl_review/e2b_coupling"
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)


def main():
    import coupling as C
    out = {}
    for s in ("real", "hidden_S5", "additive_S10", "hidden_S10", "additive_S20", "hidden_S20", "backlog_S10", "backlog_S20"):
        P = json.load(open(f"{HERE}/eval_{s}.json"))["groups"]["sealed246"]["paired"]
        keep = {k: [round(v["pct"], 2), [round(x, 2) for x in v["ci95"]]] for k, v in P.items()
                if k.startswith(("ppo_oracle", "ppo_gain", "plain_rule_1125grid", "supervised_imitate"))}
        out[s] = keep
        print(s, json.dumps(keep))
    # ppo json integrity
    bad = []
    for f in sorted(glob.glob(f"{HERE}/ppo/*.json")):
        r = json.load(open(f))
        ups = [e["update"] for e in r["logs"]]
        ck = [e["update"] for e in r["logs"] if "validation_vs_fixed20" in e]
        ok = ups == list(range(r["updates"] + 1)) and ck[-1] == r["updates"] and all(c % 10 == 0 for c in ck[:-1])
        if not ok:
            bad.append(os.path.basename(f))
    out["ppo_json_bad"] = bad
    print("ppo json files", len(glob.glob(f"{HERE}/ppo/*.json")), "bad", bad)
    # duplicate-run traces in logs: more than one 'loaded' line in a single log
    dup = []
    for f in sorted(glob.glob(f"{HERE}/logs/*.log")):
        txt = open(f).read()
        if txt.count("loaded in") > 1 or txt.count("] best val") > 1:
            dup.append(os.path.basename(f))
    out["logs_with_two_runs"] = dup
    print("logs with two runs", dup)
    # backlog saturation on the 246
    sealed = C.load_sealed()
    for name, lam in (("backlog_S10", 6.1743), ("backlog_S20", 12.168)):
        cp = C.Coupling("backlog", 1.0, lam)
        ev = json.load(open(f"{HERE}/eval_{name}.json"))["selection"]
        sat = {}
        for arm, fn in (("plain", lambda ce: C.rule_tables(ce, cp, (ev["plain_rule_tau"],))[0].astype(np.int64)),
                        ("ppo", lambda ce: C.linear_table(ce, cp, ev["ppo"]["ppo_selected"]["policy"])),
                        ("myopic", lambda ce: C.myopic_table(ce, cp)),
                        ("fixed_d3", lambda ce: C.fixed_table(ce, 2, cp)),
                        ("dp", lambda ce: C.dp(ce, cp)[1])):
            n_sat, maxB = 0, 0
            for ce in sealed:
                base, g_next, unit, hidden = ce.pieces(cp)
                tab = fn(ce)
                p, g, m = 0, 0, 0
                while True:
                    a = int(tab[p, g])
                    if ce.terminal[p, a]:
                        break
                    g = int(C.next_state(cp, g, g_next[p, a]))
                    m = max(m, g)
                    p = int(ce.next_roots[p, a])
                n_sat += int(m >= 511)
                maxB = max(maxB, m)
            sat[arm] = {"prompts_hitting_cap": n_sat, "max_backlog": maxB}
        out[f"{name}_saturation"] = sat
        print(name, sat)
    # always-depth-1 validation score at hidden lambda = 5
    sets = C.load_split_sets(("val",))
    val = sets["val"]
    cp = C.Coupling("hidden", 1.0, 5.0)
    dsid = np.array([ce.ds for ce in val])
    n = np.array([ce.n_out for ce in val], dtype=np.float64)
    w3 = np.array([C.rollout_tables(ce, cp, C.fixed_table(ce, 2, cp)[None])[0][0] for ce in val])
    w1 = np.array([C.rollout_tables(ce, cp, C.fixed_table(ce, 0, cp)[None])[0][0] for ce in val])
    out["hidden_S5_val_depth1_vs_fixed20"] = C.pooled_ratio(n / w1, n / w3, dsid)
    print("hidden_S5 val depth-1 vs fixed d3:", out["hidden_S5_val_depth1_vs_fixed20"])
    with open(HERE + "/verify/verify_misc.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
