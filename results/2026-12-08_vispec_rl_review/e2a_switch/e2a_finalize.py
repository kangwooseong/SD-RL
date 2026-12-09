"""Adds a compact "summary" block (key numbers, run inventory) to results.json. Run after e2a_evaluate.py."""

import collections
import glob
import json
import sys

sys.path.insert(0, "/ceph_data/jsh030809/SD-RL")
sys.path.insert(0, "/ceph_data/jsh030809/SD-RL/results/2026-12-08_vispec_rl_review/e2a_switch")


def main():
    import e2a_lib as L
    res = json.load(open(L.OUT / "results.json"))
    ps = json.load(open(L.OUT / "planning_share.json"))
    imp = json.load(open(L.OUT / "implied_sigma.json"))
    runs = [json.load(open(f)) for f in sorted(glob.glob(str(L.OUT / "ppo_runs" / "*.json")))]
    cems = [json.load(open(f)) for f in sorted(glob.glob(str(L.OUT / "cem_runs" / "*.json")))]
    inv = collections.Counter((r.get("recipe", "base"), r["init"], r["kind"]) for r in runs)
    always6 = collections.Counter()
    for r in runs:
        if r["sigma_ms"] >= 12 and r["init"] in ("cold", "warm"):
            always6["n"] += 1
            always6["collapsed"] += int(abs(r["best"]["validation_vs_fixed20"] - 0.96801) < 2e-4
                                        or r["best"]["validation_vs_fixed20"] < 0.9690)
    summary = {"ppo_runs": len(runs), "ppo_inventory": {"/".join(k): v for k, v in sorted(inv.items())},
               "cem_runs": len(cems),
               "ppo_cold_or_rule_start_at_sigma_ge_12ms_best_val_at_always_depth6_level":
                   f"{always6['collapsed']}/{always6['n']} runs (best validation <= 0.969 = always depth 6)",
               "implied_sigma": {k: imp[k] for k in ("implied_sigma_ms", "sim_gain_sigma0_pct", "live_gain_pct",
                                                    "switch_per_cycle_sigma0")},
               "per_sigma": {}}
    curves = {k: {c["sigma_ms"]: c for c in v} for k, v in ps["curves"].items()}
    for s, r in res["per_sigma"].items():
        sm = float(s)
        c = r["sets"]["sealed"]["comparisons"]
        ct = r["sets"]["test"]["comparisons"]
        a = r["sets"]["sealed"]["arms"]
        pp, br, bm = r["ppo_selected"], r["best_rival"], r["best_myopic"]
        pick = lambda d, k: ({"gain_pct": d[k]["gain_pct"], "ci95": d[k]["ci95"]} if k in d else None)
        summary["per_sigma"][s] = {
            "sigma_ms": sm, "sigma_over_verify": r["sigma_over_verify"],
            "S_full_pct": {name: {"value": curves[f"depth/{name}"][sm]["S_full_pct"],
                                  "ci95": curves[f"depth/{name}"][sm]["S_full_ci95"]}
                           for name in ("train", "val", "sealed")},
            "S_decode_pct": {name: {"value": curves[f"depth/{name}"][sm]["S_decode_pct"],
                                    "ci95": curves[f"depth/{name}"][sm]["S_decode_ci95"]}
                             for name in ("train", "val", "sealed")},
            "S_full_joint36_sealed_pct": curves["joint/sealed"][sm]["S_full_pct"],
            "best_rival": br, "best_myopic": bm, "ppo_selected": pp,
            "ppo_selected_info": {k: r["params"]["ppo"][pp][k] for k in ("recipe", "seed", "update", "val")},
            "sealed_gain_vs_fixed_d3_pct": {n: 100 * (a[n]["score_vs_fixed_d3"] - 1) for n in a},
            "sealed_switch_per_cycle": {n: a[n]["switch_per_cycle"] for n in a},
            "sealed": {"ppo_vs_best_rival": pick(c, f"{pp}|vs|{br}"), "ppo_vs_hysteresis": pick(c, f"{pp}|vs|hysteresis"),
                       "ppo_vs_best_myopic": pick(c, f"{pp}|vs|{bm}"), "ppo_vs_rule": pick(c, f"{pp}|vs|rule"),
                       "cem_vs_hysteresis": pick(c, "cem|vs|hysteresis"), "cem_vs_best_rival": pick(c, f"cem|vs|{br}"),
                       "cem_vs_ppo": pick(c, f"cem|vs|{pp}"), "hysteresis_vs_rule": pick(c, "hysteresis|vs|rule"),
                       "fixed_vs_best_myopic": pick(c, f"fixed|vs|{bm}"),
                       "dp_vs_best_rival": pick(c, f"dp_clairvoyant|vs|{br}"),
                       "dp_vs_myopic_clairvoyant": pick(c, "dp_clairvoyant|vs|myopic_clairvoyant"),
                       "dp_vs_best_fixed_per_prompt": pick(c, "dp_clairvoyant|vs|best_fixed_per_prompt")},
            "test71": {"ppo_vs_best_rival": pick(ct, f"{pp}|vs|{br}"), "ppo_vs_hysteresis": pick(ct, f"{pp}|vs|hysteresis"),
                       "ppo_vs_best_myopic": pick(ct, f"{pp}|vs|{bm}"), "cem_vs_hysteresis": pick(ct, "cem|vs|hysteresis")},
        }
    res["summary"] = summary
    res["planning_share_curves"] = ps["curves"]  # S(sigma) for every grid sigma, set and action space
    res["planning_share_verify"] = ps["verify"]
    res["implied_sigma"] = imp
    res["cem_runs"] = [{"sigma_ms": c["sigma_ms"], "start": c["start"], "seed": c["seed"], "init_train": c["init_train"],
                        "selected_train": c["selected"]["train"], "selected_val": c["selected"]["val"]} for c in cems]
    res["ppo_runs"] = [{"sigma_ms": r["sigma_ms"], "recipe": r.get("recipe", "base"), "init": r["init"], "kind": r["kind"],
                        "seed": r["seed"], "updates": r["updates"], "init_val": r["log"][0]["validation_vs_fixed20"],
                        "best_val": r["best"]["validation_vs_fixed20"], "best_update": r["best"]["update"]} for r in runs]
    L.jdump(res, L.OUT / "results.json")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_sigma"}, indent=1))


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
