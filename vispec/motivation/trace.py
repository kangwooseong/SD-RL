"""Stage "trace": the full draft tree at every output position (no timing).

One teacher-forced pass per prompt: the target advances one token per cycle (its own
greedy output) and, at every position, the draft model builds a depth-``dmax`` tree of
which every candidate is stored. At temperature 0 the target's output is fixed and the
tree at a position depends only on the committed prefix, so simulate.py can compute
from these files how many draft tokens ANY (depth, size) would get accepted at ANY
position, i.e. it can replay fixed budgets, oracles and simple rules offline.

No time is measured here, so several shards may share one GPU (--num-shards / --shard).

Output: <out>/<dataset>/trace/<sample_id>.npz
  out_tokens   [L]      committed tokens = greedy output of the target (EOS included if reached)
  roots        [P]      root token of every recorded tree; roots[p] == out_tokens[p] for p < L
  node_tokens  [P, N]   candidate tokens, N = top_k + dmax * top_k**2 (flattened as in topK_genrate)
  node_scores  [P, N]   cumulative log-probability of the candidate path (draft model)
  node_parent  [P, N]   0 = root, k >= 1 = candidate k - 1
  gv           [H]      ViSpec's global visual feature (spec_layer.last_img_hidden)
  + scalars: prompt_len, n_img, top_k, dmax, eos_id, max_new_tokens
and <out>/<dataset>/trace/index.jsonl (one line per prompt: ids, lengths, image statistics).
"""

import glob
import os
import time

import numpy as np
import torch

from .recorder import TraceRecorder, tracing
from .runtime import (DEFAULT_DEPTH, DEFAULT_TOTAL_TOKEN, image_stats, prompt_stats, run_vispec,
                      set_budget, tokens_until_eos)
from .store import append_jsonl, read_jsonl, safe_name


def trace_cap(max_new_tokens, dmax):
    """Token budget of the trace pass.

    A real run stops at the first cycle that leaves more than max_new_tokens committed
    tokens, and that cycle can commit up to dmax + 1 tokens. The trace has to cover them.
    """
    return max_new_tokens + dmax + 1


@torch.inference_mode()
def run_trace(model, prompts, args, out_dir):
    trace_dir = os.path.join(out_dir, "trace")
    os.makedirs(trace_dir, exist_ok=True)
    # every shard appends to its own index file; finished prompts are looked up in all of them
    index_path = os.path.join(trace_dir, f"index.{args.shard}of{args.num_shards}.jsonl"
                              if args.num_shards > 1 else "index.jsonl")
    done = {row["sample_id"] for p in glob.glob(os.path.join(trace_dir, "index*.jsonl"))
            for row in read_jsonl(p)}
    eos = model.tokenizer.eos_token_id
    recorder = TraceRecorder(model.spec_layer.top_k, args.dmax)
    todo = [i for i in range(len(prompts))
            if i % args.num_shards == args.shard and prompts.sample_id(i) not in done]
    print(f"[trace] {prompts.name}: shard {args.shard}/{args.num_shards}, {len(todo)} prompts, "
          f"dmax={args.dmax}, {recorder.n_nodes} candidates per position", flush=True)
    set_budget(model, DEFAULT_DEPTH, DEFAULT_TOTAL_TOKEN)

    t_start = time.time()
    for n_done, i in enumerate(todo):
        sid = prompts.sample_id(i)
        inputs = prompts.build_inputs(i, args.base_model_path)
        prompt_len, n_img = prompt_stats(model, inputs)
        with tracing(model, recorder):
            res = run_vispec(model, inputs, 0.0, trace_cap(args.max_new_tokens, args.dmax))
        ep = recorder.episode()
        tokens = np.asarray(res["tokens"], dtype=np.int32)
        if any(res["accept"]):
            raise RuntimeError(f"trace: a cycle accepted draft tokens for sample {sid}")
        if len(ep["roots"]) != len(tokens) + 1 or not np.array_equal(ep["roots"][: len(tokens)], tokens):
            raise RuntimeError(f"trace: recorded roots do not match the output of sample {sid}")
        gv = getattr(model.spec_layer, "last_img_hidden", None)
        gv = np.zeros(0, np.float32) if gv is None else gv.detach().float().reshape(-1).cpu().numpy()
        name = safe_name(sid) + ".npz"
        tmp = os.path.join(trace_dir, name + ".tmp.npz")
        np.savez_compressed(
            tmp, out_tokens=tokens, gv=gv, prompt_len=prompt_len, n_img=n_img,
            top_k=recorder.top_k, dmax=recorder.dmax, eos_id=-1 if eos is None else eos,
            max_new_tokens=args.max_new_tokens, **ep,
        )
        os.replace(tmp, os.path.join(trace_dir, name))
        append_jsonl(index_path, {
            "dataset": prompts.name, "index": i, "sample_id": sid, "file": name,
            "meta": prompts.meta(i), "prompt_len": prompt_len, "n_img": n_img,
            "n_out": tokens_until_eos(res["tokens"], eos), "n_trees": int(len(ep["roots"])),
            "image": image_stats(prompts.image(i)),
        })
        elapsed = time.time() - t_start
        eta = elapsed / (n_done + 1) * (len(todo) - n_done - 1)
        print(f"[trace] {prompts.name} {n_done + 1}/{len(todo)}  id={sid}  tokens={len(tokens)}  "
              f"elapsed={elapsed / 60:.1f}m  eta={eta / 60:.1f}m", flush=True)
