"""Verifier check: does the simulator reproduce the live Raptor trajectory on the smoke prompts?

For every smoke prompt whose Raptor output equals the default output, replay Raptor in the
simulator (same config) and compare, cycle by cycle, the live (W, executed expansions, verified
nodes, accepted, gap, waste, exhausted) with the simulated ones. Reports the first cycle where
they disagree and the match rate of each field over the common prefix of cycles.
CPU only. Read-only with respect to the build.
"""

import json
import os
import sys

import numpy as np

REPO = "/ceph_data/jsh030809/SD-RL"
CODE = os.path.join(REPO, "results/2026-12-08_vispec_rl_review/g2_raptor/code")
for _p in (REPO, CODE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import raptor_sim as rs  # noqa: E402
from raptor_core import RaptorConfig  # noqa: E402

SMOKE = os.path.join(REPO, "vispec_data/review_20261208/g2_raptor")


def main():
    prompts, _ = rs.load_prompts()
    by_sid = {(p.ds, p.sid): p for p in prompts}
    out = []
    for smoke in ("smoke1", "smoke2", "smoke3"):
        meta = json.load(open(os.path.join(SMOKE, smoke, "run_meta.json")))
        cfg_d = meta["protocol"]["raptor"]
        cfg = RaptorConfig(**{**RaptorConfig().to_dict(), **cfg_d})
        for line in open(os.path.join(SMOKE, smoke, "rows.jsonl")):
            row = json.loads(line)
            pr = by_sid.get((row["dataset"], str(row["sample_id"])))
            if pr is None:
                print(smoke, row["dataset"], row["sample_id"], "no trace")
                continue
            live = row["runs"]["raptor"]["raptor_cycles"]
            same = row["runs"]["raptor"]["tokens"] == row["runs"]["default"]["tokens"]
            trace, prefix = rs._materialise(pr)
            tp = rs._load_tp(pr.tp_path)
            wt = rs.WidthTrees(pr.npz, trace.greedy, trace.top_k, trace.dmax)
            sim = rs.raptor_rollout(trace, wt, tp, pr.cost, prefix, cfg, keep_log=True)
            log = sim["log"]
            n = min(len(live), len(sim["accept"]))
            first = None
            fields = {"W": 0, "E": 0, "n": 0, "a": 0, "exh": 0, "g_close": 0, "w_close": 0}
            gdiff = []
            for i in range(n):
                Wl, El, nl, al, gl, wl, xl = live[i]
                Ws, Es, ns, as_ = sim["W"][i], sim["E"][i], sim["n"][i], sim["accept"][i]
                if i < len(log):
                    gs, ws, xs = log[i]["g"], log[i]["w"], int(log[i]["exh"])
                else:
                    gs = ws = xs = None
                ok = (Wl == Ws, El == Es, nl == ns, al == as_)
                fields["W"] += ok[0]
                fields["E"] += ok[1]
                fields["n"] += ok[2]
                fields["a"] += ok[3]
                if gs is not None:
                    fields["exh"] += int(xl) == xs
                    fields["g_close"] += abs(gl - gs) <= 0.02
                    fields["w_close"] += abs(wl - ws) <= 1e-3
                    gdiff.append(gl - gs)
                if first is None and not all(ok):
                    first = {"cycle": i, "live": live[i], "sim": [Ws, Es, ns, as_, gs, ws, xs]}
            rec = {"smoke": smoke, "ds": row["dataset"], "sid": str(row["sample_id"]), "split": pr.split,
                   "raptor_output_equals_default": same, "live_cycles": len(live), "sim_cycles": len(sim["accept"]),
                   "compared": n, "match": fields, "first_mismatch": first,
                   "g_abs_diff_mean": float(np.mean(np.abs(gdiff))) if gdiff else None,
                   "g_abs_diff_max": float(np.max(np.abs(gdiff))) if gdiff else None,
                   "sim_truncated_cycles": sim["truncated_cycles"], "sim_missing_expansions": wt.missing}
            out.append(rec)
            print(json.dumps(rec), flush=True)
    path = os.path.join(REPO, "results/2026-12-08_vispec_rl_review/g2_raptor/verify/live_vs_sim.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
