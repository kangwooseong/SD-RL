"""Stage "profile": per-cycle draft / verification time of plain ViSpec.

Pass 0 of every prompt uses ViSpec's default budget (time breakdown of the baseline
system); the following passes draw a random (depth, total_token) for every draft tree,
which gives the cost model in simulate.py coverage of the whole (depth, size) plane.
Every cycle is CUDA-synchronised, so the wall times of this stage are not benchmark
numbers; use the sweep stage for those.

Output: <out>/<dataset>/cycles.jsonl, one line per (prompt, pass):
  {"sample_id", "pass", "mode": "fixed" | "random", "prompt_len", "n_img", "n_out",
   "wall", "prefix",        seconds; prefix = start of specgenerate -> start of the first cycle
                            (vision encoding + prompt prefill + first draft tree)
   "cycles": [[levels, size, prev_tokens, ctx_len, n_tokens, t_draft, t_verify, first], ...],
   "last_draft": [levels, size, prev_tokens, t_draft]}   tree built after the last cycle (unused)
"""

import os
import time

import torch

from .recorder import CycleProfiler, attached
from .runtime import (DEFAULT_DEPTH, DEFAULT_TOTAL_TOKEN, prompt_stats, run_vispec, set_budget,
                      tokens_until_eos)
from .store import append_jsonl, parse_int_list, read_jsonl


@torch.inference_mode()
def run_profile(model, prompts, args, out_dir):
    path = os.path.join(out_dir, "cycles.jsonl")
    done = {(row["sample_id"], row["pass"]) for row in read_jsonl(path)}
    depths = parse_int_list(args.profile_depths)
    sizes = parse_int_list(args.profile_sizes)
    device = model.spec_layer.embed_tokens.weight.device
    eos = model.tokenizer.eos_token_id
    passes = range(args.profile_passes)
    todo = [i for i in range(len(prompts))
            if any((prompts.sample_id(i), p) not in done for p in passes)]
    print(f"[profile] {prompts.name}: {len(todo)} prompts x {args.profile_passes} passes, "
          f"random depth in {depths}, total_token in {sizes}", flush=True)
    if not todo:
        return

    set_budget(model, DEFAULT_DEPTH, DEFAULT_TOTAL_TOKEN)
    inputs = prompts.build_inputs(todo[0], args.base_model_path)
    for _ in range(args.warmup):
        run_vispec(model, inputs, 0.0, args.max_new_tokens)

    t_start = time.time()
    for n_done, i in enumerate(todo):
        sid = prompts.sample_id(i)
        inputs = prompts.build_inputs(i, args.base_model_path)
        prompt_len, n_img = prompt_stats(model, inputs)
        run_vispec(model, inputs, 0.0, 8)  # absorb the first-use cost of this image shape
        for p in passes:
            if (sid, p) in done:
                continue
            if p == 0:
                profiler = CycleProfiler(device)
            else:
                profiler = CycleProfiler(device, depths, sizes, seed=f"{args.seed}:{prompts.name}:{sid}:{p}")
            with attached(model, profiler):
                res = run_vispec(model, inputs, 0.0, args.max_new_tokens)
            ep = profiler.episode()
            append_jsonl(path, {
                "dataset": prompts.name, "sample_id": sid, "pass": p,
                "mode": "fixed" if p == 0 else "random",
                "prompt_len": prompt_len, "n_img": n_img,
                "n_out": tokens_until_eos(res["tokens"], eos),
                "wall": round(res["wall"], 6),
                "prefix": round(ep["t_first_cycle"] - res["t0"], 6) if ep["t_first_cycle"] else None,
                "cycles": [row[:5] + [round(row[5], 6), round(row[6], 6), row[7]] for row in ep["cycles"]],
                "last_draft": ep["last_draft"][:3] + [round(ep["last_draft"][3], 6)],
            })
        elapsed = time.time() - t_start
        eta = elapsed / (n_done + 1) * (len(todo) - n_done - 1)
        print(f"[profile] {prompts.name} {n_done + 1}/{len(todo)}  id={sid}  "
              f"elapsed={elapsed / 60:.1f}m  eta={eta / 60:.1f}m", flush=True)
