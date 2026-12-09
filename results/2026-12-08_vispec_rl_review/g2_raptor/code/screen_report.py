"""Simulator screen: Raptor vs default 3x30, best fixed budget, 11-25 confidence rule (T = 0).

Screen prompts: validation split + traces not in results/2026-11-25_oracle_rl/splits.json
("unused": 46 TextVQA traces recorded after 11-25). The Raptor constants and the per-dataset
best fixed budget are chosen on the train split only; the rule's threshold (0.1) was chosen on
the validation split on 11-25 (so validation is not held out for the rule).

Writes <out>/screen.json and <out>/screen.md. CPU only.
"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import raptor_sim as rs  # noqa: E402
from raptor_core import RaptorConfig  # noqa: E402

DATASETS = rs.DATASETS


def boot(a, b, n_boot=10000, seed=0):
    return rs.boot_ratio(a, b, n_boot, seed)


def cross_fit(score, ref, n_folds=5, repeats=20, seed=0):
    """Best fixed budget picked on 4/5 of the prompts, scored on the held-out fifth."""
    rng = np.random.default_rng(seed)
    n = score.shape[0]
    out = np.zeros(n)
    cnt = np.zeros(n)
    for _ in range(repeats):
        perm = rng.permutation(n)
        for f in range(n_folds):
            test = perm[f::n_folds]
            train = np.setdiff1d(perm, test)
            j = int(np.argmax(score[train].mean(axis=0)))
            out[test] += score[test, j]
            cnt[test] += 1
    return out / cnt  # per-prompt speed of the cross-fitted choice (averaged over repeats)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--live-config", required=True)
    ap.add_argument("--calib", required=True, help="a calibrate output (train baselines for the best fixed budget)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--overhead-ms", type=float, default=0.25, help="per-cycle controller overhead for the 2nd Raptor row")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    live = json.load(open(args.live_config))
    variants = {
        "raptor_live": live,
        "raptor_uncalibrated": {},
        "raptor_live_no_exec_control": {**live, "exec_control": False},
        "raptor_stage2_best": {"a_ref": 2.0, "g_ref": 0.2, "w_ref": 0.4},
        "raptor_random_search_best": {"a_ref": 1.372, "g_ref": 0.091, "w_ref": 0.38, "s_a": 1.424, "s_g": 0.672,
                                      "s_w": 0.117, "beta": 0.433, "mu": 0.046, "eta": 0.994, "d_max": 6,
                                      "n_min": 9, "n_max": 59, "w_min": 2},
    }
    configs = [RaptorConfig(**{**RaptorConfig().to_dict(), **v}) for v in variants.values()]
    prompts, _ = rs.load_prompts()
    screen = [p for p in prompts if p.split in ("val", "unused")]
    res = rs.run_jobs(screen, configs, with_baselines=True, workers=args.workers)
    res_oh = rs.run_jobs(screen, configs[:1], with_baselines=False, workers=args.workers,
                         overhead=args.overhead_ms / 1000.0)
    train = json.load(open(args.calib))["results"]
    keys = sorted(k for k in train[0]["base"] if k.startswith("d"))
    best_fixed = {}
    for ds in DATASETS:
        rows = [r for r in train if r["ds"] == ds]
        sp = {k: np.mean([r["base"][k][0] for r in rows]) for k in keys}
        best_fixed[ds] = max(sp, key=sp.get)

    arms = {}
    for ds in DATASETS:
        rows = [r for r in res if r["ds"] == ds]
        rows_oh = {r["sid"]: r for r in res_oh if r["ds"] == ds}
        sp = {"default": np.array([r["base"]["d3_n30"][0] for r in rows]),
              "rule": np.array([r["base"]["rule"][0] for r in rows]),
              "best_fixed_train": np.array([r["base"][best_fixed[ds]][0] for r in rows])}
        grid = np.array([[r["base"][k][0] for k in keys] for r in rows])
        sp["best_fixed_crossfit"] = cross_fit(grid, sp["default"])
        for j, name in enumerate(variants):
            sp[name] = np.array([r["raptor"][j]["speed"] for r in rows])
        sp[f"raptor_live_overhead_{args.overhead_ms:g}ms"] = np.array([rows_oh[r["sid"]]["raptor"][0]["speed"] for r in rows])
        arms[ds] = {"n": len(rows), "splits": {s: sum(r["split"] == s for r in rows) for s in ("val", "unused")},
                    "speed": sp,
                    "raptor_live_detail": {
                        "mean_W": float(np.mean([r["raptor"][0]["mean_W"] for r in rows])),
                        "mean_expansions": float(np.mean([r["raptor"][0]["mean_E"] for r in rows])),
                        "mean_nodes": float(np.mean([r["raptor"][0]["mean_n"] for r in rows])),
                        "mean_accept": float(np.mean([r["raptor"][0]["mean_accept"] for r in rows])),
                        "truncated_cycles": int(sum(r["raptor"][0]["truncated_cycles"] for r in rows)),
                        "cycles": int(sum(r["raptor"][0]["cycles"] for r in rows))},
                    "default_accept": float(np.mean([r["base"]["d3_n30"][4] for r in rows])),
                    "rule_accept": float(np.mean([r["base"]["rule"][4] for r in rows]))}

    pairs = [("raptor_live", "default"), ("raptor_live", "rule"), ("rule", "default"),
             ("best_fixed_train", "default"), ("best_fixed_crossfit", "default"), ("raptor_live", "best_fixed_train"),
             (f"raptor_live_overhead_{args.overhead_ms:g}ms", "rule"),
             ("raptor_uncalibrated", "default"), ("raptor_live_no_exec_control", "default"),
             ("raptor_stage2_best", "default"), ("raptor_random_search_best", "default"),
             ("raptor_random_search_best", "rule")]
    table = {}
    for left, right in pairs:
        row = {}
        for ds in DATASETS:
            a, b = arms[ds]["speed"][left], arms[ds]["speed"][right]
            row[ds] = boot(a, b)
        a = np.concatenate([arms[ds]["speed"][left] for ds in DATASETS])
        b = np.concatenate([arms[ds]["speed"][right] for ds in DATASETS])
        row["pooled"] = boot(a, b)
        table[f"{left} / {right}"] = row

    out = {"prompts": {ds: arms[ds]["n"] for ds in DATASETS}, "splits": {ds: arms[ds]["splits"] for ds in DATASETS},
           "best_fixed_train": best_fixed, "variants": variants, "ratios": table,
           "raptor_live_detail": {ds: arms[ds]["raptor_live_detail"] for ds in DATASETS},
           "accept_default": {ds: arms[ds]["default_accept"] for ds in DATASETS},
           "accept_rule": {ds: arms[ds]["rule_accept"] for ds in DATASETS},
           "per_prompt_speed": {ds: {k: [float(x) for x in v] for k, v in arms[ds]["speed"].items()} for ds in DATASETS}}
    with open(os.path.join(args.out, "screen.json"), "w") as f:
        json.dump(out, f, indent=1)

    lines = ["# Raptor simulator screen (T = 0, traces + cost model; screen only)", "",
             f"Prompts (validation + unused traces): " + ", ".join(f"{ds} {arms[ds]['n']}" for ds in DATASETS) +
             f"; pooled {sum(arms[ds]['n'] for ds in DATASETS)}.",
             "Ratios of mean per-prompt simulated tok/s, paired bootstrap 95% CI over prompts (10,000 resamples).",
             f"Best fixed budget chosen on the train split per dataset: {best_fixed}.", "",
             "| comparison | " + " | ".join(DATASETS) + " | pooled |", "|---|" + "---|" * (len(DATASETS) + 1)]
    for name, row in table.items():
        cells = [f"{100 * (v[0] - 1):+.2f}% [{100 * (v[1] - 1):+.2f}, {100 * (v[2] - 1):+.2f}]" for v in
                 (row[ds] for ds in (*DATASETS, "pooled"))]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "Raptor (live config) behaviour in the simulator:", ""]
    for ds in DATASETS:
        d = arms[ds]["raptor_live_detail"]
        lines.append(f"- {ds}: mean W {d['mean_W']:.2f}, expansions {d['mean_expansions']:.2f}, verified nodes "
                     f"{d['mean_nodes']:.1f}, accepted/cycle {d['mean_accept']:.2f} (default {arms[ds]['default_accept']:.2f}, "
                     f"rule {arms[ds]['rule_accept']:.2f}); cycles possibly truncated by the width-8 trace "
                     f"{d['truncated_cycles']}/{d['cycles']}")
    with open(os.path.join(args.out, "screen.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
