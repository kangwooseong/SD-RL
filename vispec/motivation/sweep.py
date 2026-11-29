"""Stage "sweep": measured throughput of plain ViSpec for a grid of fixed (depth, total_token).

The model is loaded once. For every prompt all configurations (and the target-only
baseline) are run back to back in a random order, so slow drifts of the GPU hit every
configuration equally and each prompt gives a paired comparison. The default
configuration is run more than once (A/A) to measure the timing noise.

Output: <out>/<dataset>/sweep.jsonl, one line per prompt:
  {"sample_id", "index", "meta", "prompt_len", "n_img", "order": [keys in run order],
   "outputs": [[token ids], ...]            distinct generations of this prompt (cut at EOS
                                            or at max_new_tokens + 1, where runs stay comparable)
   "runs": {"d3_n30": {"depth", "total_token", "wall", "new_token", "n_out", "cycles",
                       "accept": [accepted draft tokens per cycle], "out": index into outputs},
            "d3_n30#aa1": {...},            A/A repeat of the default configuration
            "baseline": {"wall", "decode_time", "n_out", "out"}}}
  wall     seconds for vision encoding + prompt prefill + decoding (as in the benchmark scripts)
  n_out    generated tokens up to and including the first EOS
"""

import os
import random
import time

import torch

from .runtime import (DEFAULT_DEPTH, DEFAULT_TOTAL_TOKEN, prompt_stats, run_baseline, run_vispec,
                      set_budget, tokens_until_eos)
from .store import append_jsonl, config_key, parse_int_list, read_jsonl, write_json

BASELINE = "baseline"


def build_configs(args):
    """Ordered config keys and key -> (depth, total_token)."""
    cfg = {}
    for d in parse_int_list(args.depths):
        for n in parse_int_list(args.sizes):
            cfg[config_key(d, n)] = (d, n)
    for item in (args.extra_configs or "").split(","):
        item = item.strip().lower()
        if item:
            d, n = item.split("x")
            cfg[config_key(int(d), int(n))] = (int(d), int(n))
    default = (DEFAULT_DEPTH, DEFAULT_TOTAL_TOKEN)
    cfg.setdefault(config_key(*default), default)
    for r in range(1, args.aa_repeats + 1):
        cfg[config_key(*default, repeat=r)] = default
    keys = list(cfg)
    if not args.no_baseline:
        keys.append(BASELINE)
    return keys, cfg


def _mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def quick_summary(rows, top=8):
    """Mean per-prompt throughput per configuration (the full analysis is in report.py)."""
    speed = {}
    mismatch = 0
    for row in rows:
        mismatch += len(row["outputs"]) > 1
        for key, run in row["runs"].items():
            if run["wall"] > 0:
                speed.setdefault(key, []).append(run["n_out"] / run["wall"])
    means = {k: _mean(v) for k, v in speed.items()}
    base = means.get(BASELINE)
    ranked = sorted((k for k in means if k != BASELINE), key=lambda k: -means[k])
    lines = [f"prompts: {len(rows)}   prompts with more than one distinct output: {mismatch}"]
    if base:
        lines.append(f"  {BASELINE:<14} {base:7.2f} tok/s")
    for key in ranked[:top]:
        ratio = f"   x{means[key] / base:.2f}" if base else ""
        lines.append(f"  {key:<14} {means[key]:7.2f} tok/s{ratio}")
    default = config_key(DEFAULT_DEPTH, DEFAULT_TOTAL_TOKEN)
    if default in means and default not in ranked[:top]:
        ratio = f"   x{means[default] / base:.2f}" if base else ""
        lines.append(f"  {default:<14} {means[default]:7.2f} tok/s{ratio}   (ViSpec default)")
    return "\n".join(lines)


@torch.inference_mode()
def run_sweep(model, prompts, args, out_dir):
    path = os.path.join(out_dir, "sweep.jsonl")
    keys, cfg = build_configs(args)
    rows = read_jsonl(path)
    for row in rows:
        if set(row["runs"]) != set(keys):
            raise RuntimeError(
                f"{path} was written with a different configuration grid; "
                "use another --run-name or delete the file."
            )
    done = {row["sample_id"] for row in rows}
    write_json(
        os.path.join(out_dir, "sweep_meta.json"),
        {"keys": keys, "configs": {k: list(v) for k, v in cfg.items()},
         "temperature": args.temperature, "max_new_tokens": args.max_new_tokens,
         "seed": args.seed, "num_prompts": len(prompts)},
    )
    eos = model.tokenizer.eos_token_id
    todo = [i for i in range(len(prompts)) if prompts.sample_id(i) not in done]
    print(f"[sweep] {prompts.name}: {len(keys)} runs per prompt, {len(todo)} prompts to do "
          f"({len(done)} already in {path})", flush=True)
    if not todo:
        print(quick_summary(rows), flush=True)
        return

    def generate(key, inputs, max_new_tokens):
        if args.temperature > 1e-5:
            torch.manual_seed(0)  # as the benchmark scripts do for the first choice
        if key == BASELINE:
            return run_baseline(model, inputs, args.temperature, max_new_tokens)
        set_budget(model, *cfg[key])
        return run_vispec(model, inputs, args.temperature, max_new_tokens)

    # warm-up (CUDA kernels, allocator), not recorded
    inputs = prompts.build_inputs(todo[0], args.base_model_path)
    for _ in range(args.warmup):
        generate(config_key(DEFAULT_DEPTH, DEFAULT_TOTAL_TOKEN), inputs, args.max_new_tokens)
        if BASELINE in keys:
            generate(BASELINE, inputs, 32)

    t_start = time.time()
    for n_done, i in enumerate(todo):
        sid = prompts.sample_id(i)
        inputs = prompts.build_inputs(i, args.base_model_path)
        prompt_len, n_img = prompt_stats(model, inputs)
        # every prompt has its own image shape: one short generation absorbs the
        # first-use cost before anything is timed
        generate(config_key(DEFAULT_DEPTH, DEFAULT_TOTAL_TOKEN), inputs, 8)

        order = list(keys)
        random.Random(f"{args.seed}:{prompts.name}:{sid}").shuffle(order)
        outputs, runs = [], {}
        for key in order:
            res = generate(key, inputs, args.max_new_tokens)
            n_out = tokens_until_eos(res["tokens"], eos)
            # comparable part of a generation: runs stop at different points once the
            # token cap is passed, and ViSpec may commit tokens after an EOS
            tokens = res["tokens"][: min(n_out, args.max_new_tokens + 1)]
            if tokens not in outputs:
                outputs.append(tokens)
            run = {"wall": round(res["wall"], 6), "n_out": n_out, "out": outputs.index(tokens)}
            if key == BASELINE:
                run["decode_time"] = round(res["decode_time"], 6)
            else:
                run.update(depth=cfg[key][0], total_token=cfg[key][1], new_token=res["new_token"],
                           cycles=res["cycles"], accept=res["accept"])
            runs[key] = run
        row = {"dataset": prompts.name, "index": i, "sample_id": sid, "meta": prompts.meta(i),
               "prompt_len": prompt_len, "n_img": n_img, "order": order, "outputs": outputs,
               "runs": runs}
        append_jsonl(path, row)
        rows.append(row)
        elapsed = time.time() - t_start
        eta = elapsed / (n_done + 1) * (len(todo) - n_done - 1)
        print(f"[sweep] {prompts.name} {n_done + 1}/{len(todo)}  id={sid}  "
              f"tokens={runs[order[0]]['n_out']}  elapsed={elapsed / 60:.1f}m  eta={eta / 60:.1f}m",
              flush=True)
    set_budget(model, DEFAULT_DEPTH, DEFAULT_TOTAL_TOKEN)
    print(quick_summary(rows), flush=True)
