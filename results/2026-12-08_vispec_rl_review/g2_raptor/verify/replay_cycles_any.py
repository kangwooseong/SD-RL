"""Verifier check: replay every live Raptor cycle of the smokes in the simulator's tree model.

For each smoke prompt whose Raptor output equals the trace's greedy output, walk the live cycles
(W, executed expansions E, verified nodes n, a, g, w, exhausted) at the live root positions and
ask the simulator's rebuilt width-W tree (raptor_sim.WidthTrees + eval_cycle) for the same
(position, W, E, n). Any difference is a simulator error that is independent of controller
divergence. Also counts how many of those cycles have a "lost" frontier node (children missing
from the width-8 trace) at a level whose children would be in the verified pool (level <= E).
CPU only; read-only with respect to the build.
"""

import json
import os
import sys
from collections import Counter

import numpy as np

REPO = "/ceph_data/jsh030809/SD-RL"
CODE = os.path.join(REPO, "results/2026-12-08_vispec_rl_review/g2_raptor/code")
for _p in (REPO, CODE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import raptor_sim as rs  # noqa: E402

SMOKE = os.path.join(REPO, "vispec_data/review_20261208/g2_raptor")


def main():
    prompts, _ = rs.load_prompts()
    by_sid = {(p.ds, p.sid): p for p in prompts}
    summary = Counter()
    by_w = {}
    details = []
    for smoke in sys.argv[1:] or ("smoke1", "smoke2", "smoke3"):
        for line in open(os.path.join(SMOKE, smoke, "rows.jsonl")):
            row = json.loads(line)
            pr = by_sid.get((row["dataset"], str(row["sample_id"])))
            if pr is None:
                continue
            trace, prefix = rs._materialise(pr)
            greedy = [int(x) for x in trace.greedy]
            toks = row["runs"]["raptor"]["tokens"]
            m = min(len(greedy), len(toks))
            same_prefix = 0
            while same_prefix < m and greedy[same_prefix] == toks[same_prefix]:
                same_prefix += 1
            tp = rs._load_tp(pr.tp_path)
            wt = rs.WidthTrees(pr.npz, trace.greedy, trace.top_k, trace.dmax)
            p = 0
            rec = Counter()
            for i, (W, E, n, a, g, w, x) in enumerate(row["runs"]["raptor"]["raptor_cycles"]):
                # only positions where the live output still equals the trace's greedy output
                if p + a + 1 > same_prefix or p + a + 1 > trace.limit:
                    break
                tree = wt.get(p, W)
                a_s, g_s, w_s, x_s, depth_s, n_s, trunc = rs.eval_cycle(tree, E, n, p, tp)
                lost_in_pool = bool(np.any(tree["lost"] & (tree["level"] <= E) & (tree["parent"] != -2)))
                rec["cycles"] += 1
                rec["a_eq"] += a_s == a
                rec["a_sim_gt_live"] += a_s > a
                rec["a_sim_lt_live"] += a_s < a
                rec["n_eq"] += n_s == n
                rec["exh_eq"] += int(x_s) == int(x)
                rec["g_close_0.02"] += abs(g_s - g) <= 0.02
                rec["w_close"] += abs(w_s - w) <= 1e-3
                rec["lost_in_pool"] += lost_in_pool
                rec["a_diff_and_lost"] += (a_s != a) and lost_in_pool
                bw = by_w.setdefault(int(W), Counter())
                bw["cycles"] += 1
                bw["a_eq"] += a_s == a
                bw["lost_in_pool"] += lost_in_pool
                if a_s != a and len(details) < 40:
                    details.append({"smoke": smoke, "ds": pr.ds, "sid": pr.sid, "cycle": i, "p": p, "W": W, "E": E,
                                    "n": n, "live": [a, g, w, x], "sim": [a_s, round(g_s, 4), round(w_s, 4), int(x_s)],
                                    "sim_n_sel": n_s, "lost_in_pool": lost_in_pool})
                p += a + 1
            print(smoke, pr.ds, pr.sid, "greedy-prefix", same_prefix, dict(rec), flush=True)
            summary.update(rec)
    out = {"summary": dict(summary), "by_width": {k: dict(v) for k, v in sorted(by_w.items())}, "a_mismatches": details}
    print(json.dumps(out["summary"]), json.dumps(out["by_width"]))
    for d in details[:20]:
        print(d)
    with open(os.path.join(REPO, "results/2026-12-08_vispec_rl_review/g2_raptor/verify/replay_" + "_".join(sys.argv[1:] or ["smokes"]) + ".json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
