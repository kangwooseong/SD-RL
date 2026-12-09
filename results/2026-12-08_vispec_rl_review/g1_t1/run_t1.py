"""GPU entry point of the G1 (T = 1) runs: sampled-trajectory traces and the T = 1 / T = 0 cycle profile.

One process loads the model once and handles every requested dataset. Prompts are the
motivation bench prompts (vispec_data/bench_data, 100 per dataset) that the T = 0 traces in
vispec_data/motivation/main used, labelled with the split of
results/2026-11-25_oracle_rl/splits.json; prompts that have a T = 0 trace but no split entry
(46 TextVQA) are labelled "unused".

  trace    order = split groups (--split-order, default val,test,unused,train), datasets
           round-robin inside a group; --per-split-limit N keeps the first N of every
           (dataset, split) for smoke tests. --num-shards/--shard split the ordered list.
  profile  first --profile-prompts train prompts of every dataset (passes: profile_t1.PASSES).

Run from /ceph_data/jsh030809/SD-RL (SpecModel.from_pretrained reads a relative config path),
on exactly one visible GPU, through results/2026-12-08_vispec_rl_review/gpu4_run.sh.
"""

import argparse
import glob
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "/ceph_data/jsh030809/SD-RL"
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

SPLITS = os.path.join(ROOT, "results/2026-11-25_oracle_rl/splits.json")
T0_RUN = os.path.join(ROOT, "vispec_data/motivation/main")
DATASETS = ("coco_caption", "sqa", "textvqa", "docvqa")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True, choices=("trace", "profile"))
    p.add_argument("--datasets", default=",".join(DATASETS))
    p.add_argument("--out-root", required=True, help="e.g. vispec_data/review_20261208/g1_t1/main")
    p.add_argument("--splits", default=SPLITS)
    p.add_argument("--t0-run", default=T0_RUN, help="T = 0 trace run whose prompts are re-traced")
    p.add_argument("--data-root", default=os.path.join(ROOT, "vispec_data/bench_data"))
    p.add_argument("--base-model-path", default=None)
    p.add_argument("--spec-model-path", default=None)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--num-q", type=int, default=2)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--cpu-threads", type=int, default=4)
    p.add_argument("--stop-at", default="", help="UTC time YYYY-MM-DDTHH:MM after which no new prompt is started")
    # trace
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--dmax", type=int, default=6)
    p.add_argument("--base-seed", type=int, default=20261208)
    p.add_argument("--seed-index", type=int, default=0, help="0 = first sampled trajectory per prompt")
    p.add_argument("--split-order", default="val,test,unused,train")
    p.add_argument("--per-split-limit", type=int, default=0, help="smoke: first N prompts per (dataset, split)")
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    # profile
    p.add_argument("--profile-prompts", type=int, default=10, help="train prompts per dataset")
    p.add_argument("--profile-passes", type=int, default=5)
    p.add_argument("--profile-depths", default="1-6")
    p.add_argument("--profile-sizes", default="10-60:10")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--seed", type=int, default=0, help="budget sequences of the random profile passes")
    return p.parse_args()


def split_labels(splits_path, t0_run, dataset):
    """sample_id -> split for every prompt with a T = 0 trace ("unused" when not in the splits)."""
    from vispec.motivation.store import read_jsonl

    spec = json.load(open(splits_path))["datasets"].get(dataset, {})
    label = {str(sid): split for split in ("train", "val", "test") for sid in spec.get(split, [])}
    traced = {str(r["sample_id"]) for f in glob.glob(os.path.join(t0_run, dataset, "trace", "index*.jsonl"))
              for r in read_jsonl(f)}
    missing = set(label) - traced
    if missing:
        raise SystemExit(f"{dataset}: {len(missing)} split ids have no T=0 trace in {t0_run}")
    return {sid: label.get(sid, "unused") for sid in traced}


def build_items(args):
    from vispec.motivation.data import load_prompt_set

    order = [s.strip() for s in args.split_order.split(",") if s.strip()]
    groups = {s: [] for s in order}
    sets = {}
    for ds in [d.strip() for d in args.datasets.split(",") if d.strip()]:
        prompts = load_prompt_set(ds, args.data_root, 100)
        sets[ds] = prompts
        labels = split_labels(args.splits, args.t0_run, ds)
        per = {s: [] for s in order}
        for i in range(len(prompts)):
            s = labels.get(str(prompts.sample_id(i)))
            if s in per:
                per[s].append((prompts, i, s))
        for s in order:
            groups[s].append(per[s][: args.per_split_limit] if args.per_split_limit else per[s])
    items = []
    for s in order:  # round-robin over datasets inside a split group
        lists = groups[s]
        for k in range(max((len(x) for x in lists), default=0)):
            items += [x[k] for x in lists if k < len(x)]
    return items, sets


def main():
    args = parse_args()
    if not 0 <= args.shard < args.num_shards:
        raise SystemExit("--shard must be in [0, --num-shards)")
    if args.stage == "trace" and args.temperature <= 1e-5:
        raise SystemExit("this trace script is for T > 0; use vispec.motivation.run for T = 0")
    if os.getcwd() != ROOT:
        raise SystemExit(f"start from {ROOT}")
    args.stop_at_epoch = None
    if args.stop_at:
        import datetime as _dt

        args.stop_at_epoch = _dt.datetime.strptime(args.stop_at, "%Y-%m-%dT%H:%M").replace(
            tzinfo=_dt.timezone.utc).timestamp()

    from vispec.motivation.runtime import DEFAULT_BASE_MODEL, DEFAULT_SPEC_MODEL, env_info, load_model
    from vispec.motivation.store import write_json

    args.base_model_path = args.base_model_path or DEFAULT_BASE_MODEL
    args.spec_model_path = args.spec_model_path or DEFAULT_SPEC_MODEL
    items, _ = build_items(args)
    if args.stage == "profile":
        per = {}
        keep = []
        for it in items:
            if it[2] == "train" and per.get(it[0].name, 0) < args.profile_prompts:
                per[it[0].name] = per.get(it[0].name, 0) + 1
                keep.append(it)
        items = keep
    counts = {}
    for p, _, s in items:
        counts[f"{p.name}/{s}"] = counts.get(f"{p.name}/{s}", 0) + 1
    print(f"[run-t1] stage={args.stage} items={len(items)} {counts}", flush=True)

    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise SystemExit("exactly one visible CUDA device is required (use gpu4_run.sh)")
    torch.set_num_threads(args.cpu_threads)
    t0 = time.time()
    model = load_model(args.base_model_path, args.spec_model_path, top_k=args.top_k, num_q=args.num_q)
    torch.cuda.empty_cache()  # give back loading buffers (the GPU is shared with another experiment)
    print(f"[run-t1] model loaded in {time.time() - t0:.0f}s, "
          f"{torch.cuda.memory_allocated() / 2**30:.1f} GiB allocated, "
          f"{torch.cuda.memory_reserved() / 2**30:.1f} GiB reserved", flush=True)
    os.makedirs(args.out_root, exist_ok=True)
    tag = f"{args.stage}.{args.shard}of{args.num_shards}.s{args.seed_index}"
    write_json(os.path.join(args.out_root, f"run_meta.{tag}.json"),
               {"args": vars(args), "env": env_info(), "started": time.time(), "items": counts})
    t0 = time.time()
    if args.stage == "trace":
        from trace_t1 import run_trace_items

        n_tok = run_trace_items(model, items, args, args.out_root)
        print(f"[run-t1] trace finished: {n_tok} positions in {(time.time() - t0) / 60:.1f} min, "
              f"peak reserved {torch.cuda.max_memory_reserved() / 2**30:.1f} GiB", flush=True)
    else:
        from profile_t1 import run_profile_items

        run_profile_items(model, items, args, args.out_root)
        print(f"[run-t1] profile finished in {(time.time() - t0) / 60:.1f} min, "
              f"peak reserved {torch.cuda.max_memory_reserved() / 2**30:.1f} GiB", flush=True)


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
