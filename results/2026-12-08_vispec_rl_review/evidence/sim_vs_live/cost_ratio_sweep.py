"""CPU-only what-if: rescale the fitted cost model (draft weights x f_d, verify per-node slope x f_v)
and recompute the motivation headroom ladder on the same T=0 traces (public draft).
Acceptance is unchanged (same 7B target + draft); only the time model changes.
Usage: python cost_ratio_sweep.py <out_json> [source]
"""
import json
import sys
import time

ROOT = "/ceph_data/jsh030809/SD-RL"
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from vispec.motivation.headroom import DatasetSim, fit_cost, load_traces  # noqa: E402
from vispec.motivation.simulate import Budgets, CostModel, prefix_base  # noqa: E402
from vispec.motivation.store import read_jsonl  # noqa: E402

SRC = {
    "motivation": ROOT + "/vispec_data/motivation/main/{ds}",
    "S2": ROOT + "/vispec_data/drafter_rl/runs/replay/S2/{ds}",
}


def main():
    out_path = sys.argv[1]
    src = sys.argv[2] if len(sys.argv) > 2 else "motivation"
    res = {}
    for ds in ("coco_caption", "sqa", "textvqa", "docvqa"):
        rows = read_jsonl(f"{ROOT}/vispec_data/motivation/main/{ds}/cycles.jsonl")
        base = fit_cost(rows)
        traces = load_traces(SRC[src].format(ds=ds))
        budgets = Budgets.grid(list(range(1, 9)), list(range(10, 90, 10)), traces[0].top_k)
        action = np.isin(budgets.depth, list(range(1, 7))) & np.isin(budgets.total_token, list(range(10, 70, 10)))
        for f_d in (0.5, 1.0, 2.0, 4.0):
            for f_v in (0.0, 1.0, 3.0):
                t0 = time.time()
                vw = np.array(base.verify_w, dtype=float).copy()
                vw[1] *= f_v
                cost = CostModel(np.array(base.draft_w, dtype=float) * f_d, vw, {})
                per_sample, fallback = prefix_base(rows, cost)
                prefix_of = lambda t: per_sample.get(t.sample_id, fallback(t.prompt_len))
                sim = DatasetSim(ds, traces, cost, prefix_of, budgets, action, (3, 30))
                ladder, _ = sim.ladder()
                lad = {r["name"]: r for r in ladder}
                d = cost.draft(3, 29, 4)
                v = cost.verify(29, traces[0].prompt_len + 150)
                row = {
                    "f_draft": f_d, "f_verify_slope": f_v, "draft_share_default": float(d / (d + v)),
                    "best_fixed": lad["best fixed budget (this dataset)"]["gain_vs_default_pct"],
                    "best_fixed_cfg": lad["best fixed budget (this dataset)"].get("config"),
                    "rule": lad["confidence-threshold depth rule"]["gain_vs_default_pct"],
                    "rule_cv": lad["confidence-threshold depth rule"]["cross_fitted_gain_pct"],
                    "oracle_depth_size": lad["per-cycle oracle, depth and size"]["gain_vs_default_pct"],
                    "oracle_ext": lad["per-cycle oracle (extended space)"]["gain_vs_default_pct"],
                }
                res.setdefault(ds, []).append(row)
                print(f"{ds:13s} f_d={f_d:<4} f_v={f_v:<4} draft_share={row['draft_share_default']:.2f} "
                      f"bestfix={row['best_fixed']:+.2f}% ({row['best_fixed_cfg']}) rule_cv={row['rule_cv']:+.2f}% "
                      f"oracle={row['oracle_depth_size']:+.2f}% gap={row['oracle_depth_size'] - row['rule_cv']:.1f}pp "
                      f"[{time.time() - t0:.0f}s]", flush=True)
    with open(out_path, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
