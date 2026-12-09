"""CPU-only: simulated vs live throughput of an adaptive policy (confidence rule, tau 0.1, budget 20,
max depth 6) and of the default (3, 30) on the 71 oracle_rl test prompts that have traces.
Live numbers: vispec_data/oracle_rl/20261125/eval/<ds>/prompts.jsonl (wall, n_out, cycles per arm).
Simulator: vispec/motivation/simulate.py with the motivation cost model of each dataset.
"""
import json
import math
import sys

ROOT = "/ceph_data/jsh030809/SD-RL"
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from vispec.motivation.headroom import fit_cost, load_traces  # noqa: E402
from vispec.motivation.simulate import (Budgets, accept_table, confidence_rule, prefix_base, rollout,  # noqa: E402
                                        rollout_time)
from vispec.motivation.store import read_jsonl  # noqa: E402


def main():
    splits = json.load(open(f"{ROOT}/results/2026-11-25_oracle_rl/splits.json"))["datasets"]
    tot = {"live_def": [], "live_conf": [], "sim_def": [], "sim_conf": []}
    for ds in ("coco_caption", "sqa", "textvqa", "docvqa"):
        test = set(map(str, splits[ds]["test"]))
        import glob
        live = {str(r["sample_id"]): r["runs"] for p in glob.glob(f"{ROOT}/vispec_data/oracle_rl/20261125/eval/{ds}/**/prompts.jsonl", recursive=True) for r in read_jsonl(p)}
        rows = read_jsonl(f"{ROOT}/vispec_data/motivation/main/{ds}/cycles.jsonl")
        cost = fit_cost(rows)
        per_sample, fallback = prefix_base(rows, cost)
        traces = [t for t in load_traces(f"{ROOT}/vispec_data/motivation/main/{ds}") if t.sample_id in test]
        budgets = Budgets.from_pairs([(3, 30)] + [(d, 20) for d in range(1, 7)], traces[0].top_k)
        r = {"live_def": [], "live_conf": [], "sim_def": [], "sim_conf": [], "cyc_live_conf": [], "cyc_sim_conf": [],
             "cyc_live_def": [], "cyc_sim_def": []}
        for t in traces:
            if t.sample_id not in live:
                continue
            acc = accept_table(t, budgets)
            pre = per_sample.get(t.sample_id, fallback(t.prompt_len))
            ro_d = rollout(t, acc, np.zeros(acc.shape[0], dtype=int))
            sim_d = ro_d.n_out / rollout_time(t, ro_d, budgets, cost, pre)
            table = confidence_rule(t, budgets, 20, math.log(0.1), 6)
            ro_c = rollout(t, acc, table)
            sim_c = ro_c.n_out / rollout_time(t, ro_c, budgets, cost, pre)
            lv = live[t.sample_id]
            r["live_def"].append(lv["default"]["n_out"] / lv["default"]["wall"])
            r["live_conf"].append(lv["confidence"]["n_out"] / lv["confidence"]["wall"])
            r["sim_def"].append(sim_d)
            r["sim_conf"].append(sim_c)
            r["cyc_live_conf"].append(lv["confidence"]["cycles"])
            r["cyc_sim_conf"].append(ro_c.cycles)
            r["cyc_live_def"].append(lv["default"]["cycles"])
            r["cyc_sim_def"].append(ro_d.cycles)
        a = {k: np.array(v, float) for k, v in r.items()}
        print(f"{ds:13s} n={len(a['live_def']):2d} live conf/def {100 * (a['live_conf'].mean() / a['live_def'].mean() - 1):+.2f}%  "
              f"sim conf/def {100 * (a['sim_conf'].mean() / a['sim_def'].mean() - 1):+.2f}%  "
              f"live def {a['live_def'].mean():.2f} sim def {a['sim_def'].mean():.2f}  "
              f"live conf {a['live_conf'].mean():.2f} sim conf {a['sim_conf'].mean():.2f}  "
              f"cycles conf live/sim {a['cyc_live_conf'].sum():.0f}/{a['cyc_sim_conf'].sum():.0f} "
              f"def live/sim {a['cyc_live_def'].sum():.0f}/{a['cyc_sim_def'].sum():.0f}")
        for k in tot:
            tot[k] += r[k]
    a = {k: np.array(v, float) for k, v in tot.items()}
    print(f"pooled        n={len(a['live_def'])} live conf/def {100 * (a['live_conf'].mean() / a['live_def'].mean() - 1):+.2f}%  "
          f"sim conf/def {100 * (a['sim_conf'].mean() / a['sim_def'].mean() - 1):+.2f}%")


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
