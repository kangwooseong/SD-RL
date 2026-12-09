"""GPU entry point of the motivation experiments (plain ViSpec, no RL policy).

One process = one dataset on one GPU. The model is loaded once and the requested stages
run in order:

  sweep    measured throughput for a grid of fixed (depth, total_token) + target-only baseline
  profile  per-cycle draft / verification time (cost model)
  trace    full draft tree at every output position (offline simulation, oracles)

Example (GPU 6, COCO captions):
  CUDA_VISIBLE_DEVICES=6 python -m vispec.motivation.run --dataset coco_caption

Results go to vispec_data/motivation/<run-name>/<dataset>/ ; every stage resumes where it
stopped. The CPU-side analysis is vispec.motivation.report.
"""

import argparse
import os
import time

STAGES = ("sweep", "profile", "trace")
TIMED_STAGES = ("sweep", "profile")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, help="coco_caption | sqa | textvqa | docvqa | chartqa | mmvet")
    p.add_argument("--stages", default="sweep,profile,trace", help="comma separated subset of " + ",".join(STAGES))
    p.add_argument("--run-name", default="main")
    p.add_argument("--out-root", default=None, help="default: vispec_data/motivation/<run-name>")
    p.add_argument("--data-root", default=None, help="default: vispec_data/bench_data")
    p.add_argument("--base-model-path", default=None)
    p.add_argument("--spec-model-path", default=None)
    p.add_argument("--num-samples", type=int, default=100)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--num-q", type=int, default=2)
    p.add_argument("--max-new-tokens", type=int, default=512, help="as in specgenerate")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cpu-threads", type=int, default=8, help="torch intra-op threads of this process")
    p.add_argument("--allow-busy-gpu", action="store_true",
                   help="skip the idle-GPU check (only sensible for the trace stage)")
    # sweep
    p.add_argument("--depths", default="1-6", help="e.g. '1-6' or '1,2,3,5'")
    p.add_argument("--sizes", default="10-60:10", help="--total-token values, e.g. '10-60:10'")
    p.add_argument("--extra-configs", default="", help="extra depthxsize pairs, e.g. '8x60,8x80'")
    p.add_argument("--aa-repeats", type=int, default=1, help="extra runs of the default (3, 30) per prompt")
    p.add_argument("--no-baseline", action="store_true", help="skip the target-only baseline")
    p.add_argument("--temperature", type=float, default=0.0, help="sweep only; the other stages need 0")
    # profile
    p.add_argument("--profile-passes", type=int, default=3, help="pass 0 = default budget, others random")
    p.add_argument("--profile-depths", default="1-8")
    p.add_argument("--profile-sizes", default="10-80:10")
    # trace
    p.add_argument("--dmax", type=int, default=8, help="depth of the recorded trees")
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    return p.parse_args()


def main():
    import setproctitle

    setproctitle.setproctitle("JSH")

    args = parse_args()
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        raise SystemExit(f"unknown stage(s) {unknown}; choose from {STAGES}")
    if not 0 <= args.shard < args.num_shards:
        raise SystemExit("--shard must be in [0, --num-shards)")
    if args.num_shards > 1 and any(s in TIMED_STAGES for s in stages):
        raise SystemExit("--num-shards is only for the trace stage (timed stages need the GPU alone)")

    from .data import DEFAULT_DATA_ROOT, load_prompt_set
    from .runtime import DEFAULT_BASE_MODEL, DEFAULT_SPEC_MODEL
    from .store import write_json

    args.base_model_path = args.base_model_path or DEFAULT_BASE_MODEL
    args.spec_model_path = args.spec_model_path or DEFAULT_SPEC_MODEL
    args.data_root = args.data_root or DEFAULT_DATA_ROOT
    args.out_root = args.out_root or os.path.join("vispec_data", "motivation", args.run_name)
    out_dir = os.path.join(args.out_root, args.dataset)
    os.makedirs(out_dir, exist_ok=True)

    # fails here, before the model is loaded, when the data has not been prepared
    prompts = load_prompt_set(args.dataset, args.data_root, args.num_samples)
    print(f"[run] {args.dataset}: {len(prompts)} prompts, stages={stages}, out={out_dir}", flush=True)

    import torch

    from .runtime import assert_gpu_idle, env_info, load_model

    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device visible")
    if torch.cuda.device_count() != 1:
        raise SystemExit("set CUDA_VISIBLE_DEVICES to exactly one GPU (one process per GPU)")
    torch.set_num_threads(args.cpu_threads)
    if any(s in TIMED_STAGES for s in stages) and not args.allow_busy_gpu:
        assert_gpu_idle()

    t0 = time.time()
    model = load_model(args.base_model_path, args.spec_model_path, top_k=args.top_k, num_q=args.num_q)
    print(f"[run] model loaded in {time.time() - t0:.0f}s", flush=True)
    meta_name = "run_meta.json" if args.num_shards == 1 else f"run_meta.{args.shard}of{args.num_shards}.json"
    write_json(os.path.join(out_dir, meta_name),
               {"args": vars(args), "env": env_info(), "stages": stages, "started": time.time()})

    for stage in stages:
        t0 = time.time()
        if stage == "sweep":
            from .sweep import run_sweep

            run_sweep(model, prompts, args, out_dir)
        elif stage == "profile":
            from .cycle_profile import run_profile

            run_profile(model, prompts, args, out_dir)
        else:
            from .trace import run_trace

            run_trace(model, prompts, args, out_dir)
        print(f"[run] stage {stage} finished in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
