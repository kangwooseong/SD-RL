"""Does the ViSpec draft get worse the deeper it drafts on its own features? (CPU only)

Reads the recorded draft trees of a motivation run (trace stage: <run-root>/<dataset>/trace/
*.npz, see recorder.TraceRecorder and simulate.py). For every output position p the trace
holds the complete draft tree rooted at the target's greedy token o_p.

1. Draft decay. Event (p, j): the greedy path o_{p+1..p+j} is inside the tree rooted at o_p
   and its last node was expanded.
     stale  the draft predicts o_{p+j+1} after j steps on its own features
     fresh  the tree rooted at o_{p+j} predicts the same token from the target's features
   Same token, same event set, so the gap is what the draft loses by drafting on its own
   features. top1 = the best child is right; top8 = some child is right. chain_* is the
   expected length of the matching chain over max_depth levels (product of the per-level
   rates).
2. Temporal structure a sequential policy could use: lag-1 correlation of the accepted
   tokens of consecutive cycles at ViSpec's default budget (depth 3, total_token 30), raw
   and after removing each prompt's mean.

    python -m vispec.motivation.draft_decay --run-root vispec_data/motivation/main \
        --out vispec_data/motivation/main/report/draft_decay.json
"""

import argparse
import glob
import json
import os

import numpy as np

from . import simulate as sim

DATASETS = ("coco_caption", "sqa", "textvqa", "docvqa")
RATES = ("stale1", "stale8", "fresh1", "fresh8")


def greedy_of(z):
    out, roots, eos_id = z["out_tokens"], z["roots"], int(z["eos_id"])
    eos = np.flatnonzero(out == eos_id)
    return out[: eos[0] + 1] if eos.size else roots


def accumulate(path, top_k, max_depth, stats):
    """Add the events of one trace to ``stats`` (per path depth j = 0..max_depth)."""
    with np.load(path) as z:
        greedy = greedy_of(z)
        tok, score, parent = z["node_tokens"], z["node_scores"], z["node_parent"]
    n_pos = tok.shape[0]
    index = np.arange(tok.shape[1])
    fresh1 = np.zeros(n_pos, bool)  # tree rooted at o_p: best root child == o_{p+1}
    fresh8 = np.zeros(n_pos, bool)  # tree rooted at o_p: some root child == o_{p+1}
    for p in range(min(n_pos, len(greedy) - 1)):
        kids = index[:top_k]
        fresh8[p] = (tok[p, kids] == greedy[p + 1]).any()
        fresh1[p] = tok[p, kids[np.argmax(score[p, kids])]] == greedy[p + 1]
    for p in range(n_pos):
        node = -1  # the root
        for j in range(max_depth + 1):
            if p + j + 1 >= len(greedy) or p + j >= n_pos:
                break
            kids = index[:top_k] if j == 0 else np.flatnonzero(parent[p] == node + 1)
            if kids.size == 0:  # the path node was not among the expanded ones
                stats["not_expanded"][j] += 1
                break
            best = kids[np.argmax(score[p, kids])]
            hit = kids[tok[p, kids] == greedy[p + j + 1]]
            stats["n"][j] += 1
            stats["stale1"][j] += int(tok[p, best] == greedy[p + j + 1])
            stats["stale8"][j] += int(hit.size > 0)
            stats["fresh1"][j] += int(fresh1[p + j])
            stats["fresh8"][j] += int(fresh8[p + j])
            if hit.size == 0:
                break
            node = int(hit[0])


def lag1(trace_path):
    """Accepted draft tokens per cycle at the default budget (first cycle included)."""
    trace = sim.load_trace(trace_path)
    budgets = sim.Budgets.from_pairs([(3, 30)], trace.top_k)
    acc = sim.accept_table(trace, budgets)
    return sim.rollout(trace, acc, np.zeros(trace.n_trees, np.int64)).accepted.astype(float)


def analyse(run_root, dataset, max_depth):
    files = sorted(glob.glob(os.path.join(run_root, dataset, "trace", "*.npz")))
    if not files:
        return None
    stats = {k: np.zeros(max_depth + 1, np.int64) for k in ("n", "not_expanded") + RATES}
    xs, ys, xw, yw = [], [], [], []
    for path in files:
        with np.load(path) as z:
            top_k = int(z["top_k"])
        accumulate(path, top_k, max_depth, stats)
        a = lag1(path)
        if len(a) >= 4:
            xs.append(a[:-1])
            ys.append(a[1:])
            xw.append(a[:-1] - a.mean())
            yw.append(a[1:] - a.mean())
    n = np.maximum(stats["n"], 1)
    row = {"prompts": len(files), "events": stats["n"].tolist(), "not_expanded": stats["not_expanded"].tolist()}
    for key, name in (("stale1", "stale_top1"), ("fresh1", "fresh_top1"), ("stale8", "stale_top8"), ("fresh8", "fresh_top8")):
        rate = stats[key] / n
        row[name] = rate.round(4).tolist()
        row["chain_" + name] = float(np.cumprod(rate[:max_depth]).sum())
    row["lag1_corr_raw"] = float(np.corrcoef(np.concatenate(xs), np.concatenate(ys))[0, 1])
    row["lag1_corr_within_prompt"] = float(np.corrcoef(np.concatenate(xw), np.concatenate(yw))[0, 1])
    row["cycles"] = int(sum(len(x) for x in xs))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run-root", required=True, help="motivation run folder with <dataset>/trace/*.npz")
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    out = {}
    for dataset in [d for d in args.datasets.split(",") if d]:
        row = analyse(args.run_root, dataset, args.max_depth)
        if row is None:
            print(f"{dataset}: no traces under {args.run_root}")
            continue
        out[dataset] = row
        print(dataset, json.dumps({k: row[k] for k in ("stale_top1", "fresh_top1", "chain_stale_top1", "chain_fresh_top1")}))
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    main()
