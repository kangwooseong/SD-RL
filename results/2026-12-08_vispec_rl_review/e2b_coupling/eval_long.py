"""E2b follow-up: score the 1000-update cold-start PPO runs on the backlog settings against the rules and CEM.

Usage: eval_long.py <setting_name> <variant> <kappa> <lam> <out.json>
The long-run checkpoint is chosen on validation only (best of 6 runs: 2 rewards x 3 seeds, every 10 updates);
rule / CEM / short-PPO policies are read from eval_<setting>.json, search_<setting>.json and
search_ext_<setting>.json. Paired bootstrap on the 246 unused traces (4000 resamples, dataset strata).
"""
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, "/ceph_data/jsh030809/SD-RL")
HERE = "/ceph_data/jsh030809/SD-RL/results/2026-12-08_vispec_rl_review/e2b_coupling"
sys.path.insert(0, HERE)


def main():
    import coupling as C
    from policy_search import rollout_slope_pop
    name, variant, kappa, lam, out_path = sys.argv[1:6]
    cp = C.Coupling(variant, float(kappa), float(lam))
    t0 = time.time()
    sealed = C.load_sealed()
    dsid = np.array([ce.ds for ce in sealed])
    nout = np.array([ce.n_out for ce in sealed], dtype=np.float64)
    ev = json.load(open(f"{HERE}/eval_{name}.json"))["selection"]
    se = json.load(open(f"{HERE}/search_{name}.json"))
    ext_path = f"{HERE}/search_ext_{name}.json"
    sx = json.load(open(ext_path)) if os.path.exists(ext_path) else se
    runs = []
    for f in sorted(glob.glob(f"{HERE}/ppo/{name}long_*.json")):
        r = json.load(open(f))
        runs.append({"file": os.path.basename(f), "best": r["best"],
                     "curve": [[e["update"], e["validation_vs_fixed20"]] for e in r["logs"] if "validation_vs_fixed20" in e]})
    long_best = max(runs, key=lambda r: r["best"]["validation_vs_fixed20"])
    aw = ev["aware_rule"]
    slope = [(sx["slope_aware_rule"]["tau"], sx["slope_aware_rule"]["beta"], sx["slope_aware_rule"]["delta"])]
    arms = {
        "plain_rule": lambda ce: C.rollout_tables(ce, cp, C.rule_tables(ce, cp, (ev["plain_rule_tau"],)))[0][0],
        "aware_rule": lambda ce: C.rollout_tables(ce, cp, C.rule_tables(ce, cp, (aw["tau"],), (aw["beta"],), (aw["phi"],)))[0][0],
        "slope_aware_rule": lambda ce: rollout_slope_pop(ce, cp, slope)[0],
        "cem_linear": lambda ce: C.rollout_tables(ce, cp, C.linear_table(ce, cp, se["cem_selected"])[None])[0][0],
        "ppo_selected_400": lambda ce: C.rollout_tables(ce, cp, C.linear_table(ce, cp, ev["ppo"]["ppo_selected"]["policy"])[None])[0][0],
        "ppo_long_1000": lambda ce: C.rollout_tables(ce, cp, C.linear_table(ce, cp, long_best["best"]["policy"])[None])[0][0],
    }
    speed = {a: nout / np.array([fn(ce) for ce in sealed]) for a, fn in arms.items()}
    boots = C.boot_indices(dsid, n_boot=4000, seed=1)
    pairs = [("ppo_long_1000", "plain_rule"), ("ppo_long_1000", "aware_rule"), ("ppo_long_1000", "slope_aware_rule"),
             ("ppo_long_1000", "cem_linear"), ("ppo_long_1000", "ppo_selected_400"), ("slope_aware_rule", "plain_rule"),
             ("cem_linear", "plain_rule"), ("ppo_selected_400", "plain_rule"), ("slope_aware_rule", "cem_linear")]
    paired = {f"{a}__vs__{b}": C.ratio_ci(speed[a], speed[b], dsid, boots) for a, b in pairs}
    out = {"setting": name, "coupling": cp.__dict__, "long_runs": runs, "long_selected": {
        "file": long_best["file"], "update": long_best["best"]["update"], "val": long_best["best"]["validation_vs_fixed20"],
        "policy": long_best["best"]["policy"]},
        "val_scores": {"plain_rule": ev["plain_rule_val"], "aware_rule": aw["val"], "slope_aware_rule": sx["slope_aware_rule"]["val"],
                       "cem_linear": se["cem_selected"]["val"], "ppo_selected_400": ev["ppo"]["ppo_selected"]["val"],
                       "ppo_long_1000": long_best["best"]["validation_vs_fixed20"]},
        "slope_rule_used": sx["slope_aware_rule"], "paired_sealed246": paired, "seconds": time.time() - t0}
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"[long {name}] selected {long_best['file']} u{long_best['best']['update']} val {long_best['best']['validation_vs_fixed20']:.4f}; "
          + ", ".join(f"{k} {v['pct']:+.2f} [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]" for k, v in paired.items()), flush=True)


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
