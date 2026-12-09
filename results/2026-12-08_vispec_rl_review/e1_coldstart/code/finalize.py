"""Write results.json for E1 by merging eval_raw.json, eval_addendum.json and run metadata.
Print the markdown tables that notes.md uses."""
import json
from pathlib import Path

import numpy as np

OUT = Path("/ceph_data/jsh030809/SD-RL/results/2026-12-08_vispec_rl_review/e1_coldstart")
KINDS = ("oracle", "gain")
SEEDS = tuple(range(8))


def fmt_ci(s):
    return f"{s['pct']:+.2f}% [{s['ci90_pct'][0]:+.2f}, {s['ci90_pct'][1]:+.2f}]"


def main():
    raw = json.loads((OUT / "eval_raw.json").read_text())
    add = json.loads((OUT / "eval_addendum.json").read_text())
    h, t = raw["trace_sets"]["heldout246"], raw["trace_sets"]["test71"]
    a1 = add["A1_u1000"]
    rv = raw["validation_levels"]["rule_tau_0.1"]

    per_run, timing = {}, {}
    for kind in KINDS:
        for seed in SEEDS:
            key = f"{kind}_s{seed}"
            run = json.loads((OUT / f"runs/{key}.json").read_text())
            r = raw["runs"][key]
            cyc = {e["update"]: e["cycles"] for e in run["logs"]}
            timing[key] = run["timing_s"]
            p, l, q = h["primary_selected"][key], h["secondary_last"][key], t["primary_selected"][key]
            per_run[key] = {
                "escape_update": r["escape_update"], "cycles_at_escape": cyc.get(r["escape_update"]),
                "stays_above_1_from": r["stays_above_1_from"],
                "peak_validation": r["peak_validation"], "peak_update": r["peak_update"],
                "peak_minus_rule_validation_pct": 100 * (r["peak_validation"] / rv - 1),
                "final_validation_u300": r["final_validation"],
                "heldout_selected": {k: p[k] for k in ("R", "pct", "ci90", "ci90_pct", "tost_1pct", "mean_depth", "agree_with_rule", "per_dataset_R")},
                "heldout_last_u300": {k: l[k] for k in ("R", "pct", "ci90", "ci90_pct", "tost_1pct", "mean_depth")},
                "test71_selected_exploratory": {k: q[k] for k in ("R", "pct", "ci90", "ci90_pct", "tost_1pct")},
                "u1000_posthoc": {"selected_update": a1["runs"][key]["selected_update"],
                                  "selected_validation": a1["runs"][key]["selected_validation"],
                                  "final_validation": a1["runs"][key]["final_validation_u1000"],
                                  "heldout_selected": a1["runs"][key]["selected_heldout"],
                                  "heldout_last": a1["runs"][key]["last_heldout"]},
                "selected_policy": r["selected_policy"]}

    prim = [h["primary_selected"][k] for k in per_run]
    deploy = h["deployment"]
    interpretation = {
        "reaches_rule_all16_tost": all(p["tost_1pct"] for p in prim),
        "beats_rule_deployment": {k: bool(v["pct"] > 1.0 and v["ci90"][0] > 1.0) for k, v in deploy.items()},
        "fails_any_seed_ci_hi_below_0.99": [k for k in per_run if h["primary_selected"][k]["ci90"][1] < 0.99],
        "verdict": "reaches the rule (equivalent within +-1% on 246 held-out traces, 16/16 TOST); does not beat it",
    }
    headline = {
        "n_runs": 16, "n_escaped_plateau": raw["curve_summary"]["n_escaped"],
        "escape_update_range": [min(v["escape_update"] for v in per_run.values()), max(v["escape_update"] for v in per_run.values())],
        "escape_update_median": {k: float(np.median([per_run[f"{k}_s{s}"]["escape_update"] for s in SEEDS])) for k in KINDS},
        "validation_rule": rv, "validation_peak_range": [min(v["peak_validation"] for v in per_run.values()),
                                                        max(v["peak_validation"] for v in per_run.values())],
        "heldout_selected_pct_range": [min(p["pct"] for p in prim), max(p["pct"] for p in prim)],
        "heldout_selected_seed_mean_all16": h["pooled"]["all16_selected"]["seed_averaged"],
        "heldout_tost_pass_selected": h["pooled"]["all16_selected"]["n_tost_pass"],
        "heldout_ci_lo_above_0_selected": h["pooled"]["all16_selected"]["n_ci_lo_above_0"],
        "heldout_ci_hi_below_0_selected": h["pooled"]["all16_selected"]["n_ci_hi_below_0"],
        "heldout_tost_pass_last": h["pooled"]["all16_last"]["n_tost_pass"],
        "deployment": {k: {"run": v["run"], "update": v["update"], "pct": v["pct"], "ci90_pct": v["ci90_pct"], "tost_1pct": v["tost_1pct"]}
                       for k, v in deploy.items()},
        "u1000_posthoc_selected_seed_mean": a1["pooled_all16_selected"]["seed_averaged"],
        "dp_clairvoyant_vs_rule_heldout_pct": h["references_vs_rule"]["dp_clairvoyant"]["pct"],
        "myopic_clairvoyant_vs_rule_heldout_pct": h["references_vs_rule"]["myopic_clairvoyant"]["pct"],
    }
    results = {
        "experiment": "E1: cold-start trace PPO (per-cycle draft depth, ViSpec) trained to convergence; CPU-only simulation",
        "date": "2026-12-08", "protocol": "PROTOCOL.md (pre-registered 13:27 UTC; Addendum A post hoc 13:32 UTC)",
        "headline": headline, "interpretation": interpretation,
        "per_run": per_run,
        "heldout246": {"pooled": h["pooled"], "deployment": deploy, "references_vs_rule": h["references_vs_rule"],
                       "rule_mean_tok_s": h["rule_mean_tok_s"], "rule_mean_depth": h["rule_mean_depth"], "n_prompts": h["n_prompts"],
                       "exploratory_all_checkpoints_R": h["exploratory_all_checkpoints"]},
        "test71_exploratory": {"pooled": t["pooled"], "deployment": t["deployment"], "references_vs_rule": t["references_vs_rule"],
                               "primary_selected": t["primary_selected"], "secondary_last": t["secondary_last"],
                               "n_prompts": t["n_prompts"], "exploratory_all_checkpoints_R": t["exploratory_all_checkpoints"]},
        "validation_levels": raw["validation_levels"], "curve_summary": raw["curve_summary"],
        "validation_curves": {k: raw["runs"][k]["val_curve"] for k in raw["runs"]},
        "addendum_A1_u1000_posthoc": a1, "addendum_A2_per_source_posthoc": add["A2_per_source"],
        "reproducibility": raw["reproducibility"],
        "statistics": raw["protocol"],
        "compute": {"device": "CPU only (CUDA_VISIBLE_DEVICES empty), nice 10, OMP/MKL/OPENBLAS threads 2, torch threads 1",
                    "max_concurrent_processes": 8,
                    "train_seconds_per_run_u300": {k: round(v["train"], 2) for k, v in timing.items()},
                    "wall_seconds": {"16 runs x 300 updates (8 parallel)": 49.4, "16 runs x 1000 updates (8 parallel)": 121.1,
                                     "eval_heldout.py": 23.8, "eval_addendum.py": 10.7}},
    }
    (OUT / "results.json").write_text(json.dumps(results, indent=1))
    print("wrote results.json")

    # ---- markdown tables for notes.md
    print("\n| run | escape update | stays > 1.0 from | peak val (update) | peak - rule (val) | final val u300 | held-out R-1, selected [90% CI] | TOST | held-out R-1, u300 [90% CI] | TOST | mean depth (rule 3.75) | test71 R-1, selected (exploratory) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for key, r in per_run.items():
        hs, hl, ts = r["heldout_selected"], r["heldout_last_u300"], r["test71_selected_exploratory"]
        print(f"| {key} | {r['escape_update']} | {r['stays_above_1_from']} | {r['peak_validation']:.4f} ({r['peak_update']}) | "
              f"{r['peak_minus_rule_validation_pct']:+.2f}% | {r['final_validation_u300']:.4f} | {fmt_ci(hs)} | {'pass' if hs['tost_1pct'] else 'FAIL'} | "
              f"{fmt_ci(hl)} | {'pass' if hl['tost_1pct'] else 'FAIL'} | {hs['mean_depth']:.2f} | {fmt_ci(ts)} |")
    print("\n| pooled (held-out 246) | mean R-1 over seeds | SD | range | TOST pass | CI lo > 0 | CI hi < 0 | seed-averaged R-1 [90% CI] |")
    print("|---|---|---|---|---|---|---|---|")
    for k, v in h["pooled"].items():
        print(f"| {k} | {v['mean_pct']:+.2f}% | {v['sd_pct']:.2f} | [{v['min_pct']:+.2f}, {v['max_pct']:+.2f}] | {v['n_tost_pass']}/{v['n_runs']} | "
              f"{v['n_ci_lo_above_0']} | {v['n_ci_hi_below_0']} | {fmt_ci(v['seed_averaged'])} |")
    print("\n| pooled (test 71, exploratory) | mean R-1 | SD | range | TOST pass | CI lo > 0 | seed-averaged R-1 [90% CI] |")
    print("|---|---|---|---|---|---|---|")
    for k, v in t["pooled"].items():
        print(f"| {k} | {v['mean_pct']:+.2f}% | {v['sd_pct']:.2f} | [{v['min_pct']:+.2f}, {v['max_pct']:+.2f}] | {v['n_tost_pass']}/{v['n_runs']} | "
              f"{v['n_ci_lo_above_0']} | {fmt_ci(v['seed_averaged'])} |")
    print("\n| deployment checkpoint | run | update | validation | held-out R-1 [90% CI] | TOST | test71 R-1 [90% CI] |")
    print("|---|---|---|---|---|---|---|")
    for k, v in deploy.items():
        print(f"| {k} | {v['run']} | {v['update']} | {v['validation']:.4f} | {fmt_ci(v)} | {'pass' if v['tost_1pct'] else 'FAIL'} | {fmt_ci(t['deployment'][k])} |")
    print("\n| reference arm | held-out R-1 [90% CI] | mean depth | decision agreement with rule | test71 R-1 [90% CI] |")
    print("|---|---|---|---|---|")
    for k, v in h["references_vs_rule"].items():
        print(f"| {k} | {fmt_ci(v)} | {v['mean_depth']:.2f} | {v['agree_with_rule']:.3f} | {fmt_ci(t['references_vs_rule'][k])} |")
    print("\n| run | u1000: selected update | selected val | final val u1000 | held-out R-1 selected [90% CI] | TOST | held-out R-1 u1000 [90% CI] | TOST |")
    print("|---|---|---|---|---|---|---|---|")
    for key, r in a1["runs"].items():
        s, l = r["selected_heldout"], r["last_heldout"]
        print(f"| {key} | {r['selected_update']} | {r['selected_validation']:.4f} | {r['final_validation_u1000']:.4f} | {fmt_ci(s)} | "
              f"{'pass' if s['tost_1pct'] else 'FAIL'} | {fmt_ci(l)} | {'pass' if l['tost_1pct'] else 'FAIL'} |")
    print("\nA1 pooled:")
    for k, v in a1.items():
        if k.startswith("pooled"):
            print(f"| {k} | {v['mean_pct']:+.2f}% | {v['sd_pct']:.2f} | [{v['min_pct']:+.2f}, {v['max_pct']:+.2f}] | {v['n_tost_pass']} | {v['n_ci_lo_above_0']} | {fmt_ci(v['seed_averaged'])} |")
    print("\ncycles at escape:", {k: v["cycles_at_escape"] for k, v in per_run.items()})
    print("headline:", json.dumps(headline, indent=1))
    print("interpretation:", json.dumps(interpretation))


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
