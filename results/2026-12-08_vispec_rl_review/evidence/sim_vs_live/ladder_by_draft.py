"""CPU-only: per-cycle budget-control headroom ladder (motivation simulator) for several drafts.

Reads (never writes) the project. Traces: motivation (public draft, live trace mode) and the
drafter_rl replay traces (A0 = public draft replayed, S2/S4/R2 = fine-tuned drafts) on the same
T=0 target trajectories. Cost model and prefix: the motivation profile of each dataset (same draft
architecture, so draft time is assumed weight-independent).
Usage: python ladder_by_draft.py <out_json> [datasets] [sources]
"""
import json
import os
import sys
import time

ROOT = "/ceph_data/jsh030809/SD-RL"
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from vispec.motivation.headroom import build_sim  # noqa: E402
from vispec.motivation.store import read_jsonl  # noqa: E402

SRC = {
    "motivation": ROOT + "/vispec_data/motivation/main/{ds}",
    "A0": ROOT + "/vispec_data/drafter_rl/runs/replay/A0/{ds}",
    "S2": ROOT + "/vispec_data/drafter_rl/runs/replay/S2/{ds}",
    "S4": ROOT + "/vispec_data/drafter_rl/runs/replay/S4/{ds}",
    "R2": ROOT + "/vispec_data/drafter_rl/runs/replay/R2/{ds}",
}


def main():
    out_path = sys.argv[1]
    datasets = (sys.argv[2] if len(sys.argv) > 2 else "coco_caption,sqa,textvqa,docvqa").split(",")
    sources = (sys.argv[3] if len(sys.argv) > 3 else "motivation,A0,S2,S4").split(",")
    res = {}
    for ds in datasets:
        rows = read_jsonl(f"{ROOT}/vispec_data/motivation/main/{ds}/cycles.jsonl")
        for src in sources:
            t0 = time.time()
            d = SRC[src].format(ds=ds)
            sim = build_sim(ds, d, rows, list(range(1, 9)), list(range(10, 90, 10)),
                            list(range(1, 7)), list(range(10, 70, 10)), (3, 30))
            ladder, ros = sim.ladder()
            beh = sim.oracle_behaviour(ros)
            default_cycles = sim.cycles[:, sim.default]
            tok_cycle = float(sim.n_out[:, sim.default].sum() / default_cycles.sum())
            res.setdefault(ds, {})[src] = {
                "prompts": len(sim.traces),
                "default_tokens_per_cycle": tok_cycle,
                "ladder": [{k: v for k, v in r.items()} for r in ladder],
                "oracle_mean_depth": beh["mean_depth"],
                "oracle_mean_total_token": beh["mean_total_token"],
                "seconds": time.time() - t0,
            }
            lad = {r["name"]: r for r in ladder}
            rule = lad["confidence-threshold depth rule"]
            orc = lad["per-cycle oracle, depth and size"]
            print(f"{ds:13s} {src:10s} n={len(sim.traces):3d} def={ladder[0]['tokens_per_s']:.2f} tok/s "
                  f"tok/cyc={tok_cycle:.2f} bestfix={lad['best fixed budget (this dataset)']['gain_vs_default_pct']:+.2f}% "
                  f"({lad['best fixed budget (this dataset)'].get('config')}) "
                  f"rule={rule['gain_vs_default_pct']:+.2f}% (cv {rule['cross_fitted_gain_pct']:+.2f}, n{rule['total_token']} tau{rule['tau']}) "
                  f"oracle_d={lad['per-cycle oracle, depth only (size 30)']['gain_vs_default_pct']:+.2f}% "
                  f"oracle_ds={orc['gain_vs_default_pct']:+.2f}% ext={lad['per-cycle oracle (extended space)']['gain_vs_default_pct']:+.2f}% "
                  f"[{time.time() - t0:.0f}s]", flush=True)
    with open(out_path, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
