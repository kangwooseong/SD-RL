"""Inspect per-dataset cost models (train-split fit) and cycle-cost composition (read-only)."""
import json
import sys

import numpy as np

ROOT = "/ceph_data/jsh030809/SD-RL"
sys.path.insert(0, ROOT)


def main():
    from vispec.motivation.headroom import fit_cost
    from vispec.motivation.simulate import prefix_base, load_trace, Budgets, accept_table, level_bounds
    from vispec.motivation.store import read_jsonl
    split = json.load(open(f"{ROOT}/results/2026-11-25_oracle_rl/splits.json"))["datasets"]
    mot = f"{ROOT}/vispec_data/motivation/main"
    for ds in ("coco_caption", "sqa", "textvqa", "docvqa"):
        train_ids = set(map(str, split[ds]["train"]))
        profile = [r for r in read_jsonl(f"{mot}/{ds}/cycles.jsonl") if str(r["sample_id"]) in train_ids]
        cost = fit_cost(profile)
        w, v = cost.draft_w * 1e3, cost.verify_w * 1e3
        print(ds, "draft_w(ms) w0 %.3f w1/level %.3f w2/node %.4f w3/prev_tok %.4f" % tuple(w),
              "| verify_w(ms) v0 %.3f v1/node %.4f v2/1k ctx %.3f" % tuple(v), "| stats", json.dumps(cost.stats))
        prefixes, fb = prefix_base(profile, cost)
        print("   mean prefix (s) %.3f" % np.mean(list(prefixes.values())))
        # composition for depth 1..6 at size 20 (19 verified)
        for d in (1, 3, 6):
            m = min(19, 8 + d * 64)
            tp = cost.tree_part(d, m) * 1e3
            ver = cost.verify(m, 1500) * 1e3
            dr0 = cost.draft(0, 0, 4) * 1e3
            print(f"   d={d}: tree_part {tp:.2f} ms, verify(ctx1500) {ver:.2f} ms, fixed+catchup(4 tok) {dr0:.2f} ms")
    # top_k and dmax of traces
    import glob
    f = sorted(glob.glob(f"{mot}/textvqa/trace/*.npz"))[0]
    with np.load(f) as z:
        print("top_k", int(z["top_k"]), "dmax", int(z["dmax"]), "node_tokens", z["node_tokens"].shape)


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
