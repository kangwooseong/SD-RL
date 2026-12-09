"""Target-model top-k probabilities along the greedy output of every motivation trace.

Raptor's frontier gap g_t = 1 - sum_{y in Y} p_target(y | prefix) needs the target
distribution at the first rejected position. At T=0 the accepted prefix is the target's
greedy output, so the distribution at "root p + a accepted tokens" is the target
distribution of output token p + a + 1 given the prompt and o_0..o_{p+a}. One
teacher-forced target forward over prompt + greedy tokens gives all of them.

The existing traces (vispec_data/motivation/main/<ds>/trace/*.npz) store only draft-side
trees, so this file adds the missing target side for the offline Raptor simulator.

Output per prompt: <out>/<dataset>/<sample_id>.npz
  top_ids   [L + 1, K] int32    ids of the K most likely target tokens for output index k
  top_p     [L + 1, K] float32  their probabilities (softmax in float32)
  rest      [L + 1]    float32  1 - sum(top_p) (mass outside the top K)
  argmax_ok [L]        bool     argmax of row k equals greedy token k (teacher-forced check)
where row k is the distribution of output token k, L = len(greedy tokens of the trace).

No timing; run through gpu4_run.sh shared.
"""

import argparse
import glob
import json
import os
import sys
import time

REPO = "/ceph_data/jsh030809/SD-RL"
if REPO not in sys.path:
    sys.path.insert(0, REPO)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-root", default=os.path.join(REPO, "vispec_data/motivation/main"))
    p.add_argument("--out", default=os.path.join(REPO, "vispec_data/review_20261208/g2_raptor/target_probs"))
    p.add_argument("--datasets", default="coco_caption,sqa,textvqa,docvqa")
    p.add_argument("--top-k", type=int, default=32)
    p.add_argument("--limit", type=int, default=0, help="prompts per dataset (0 = all)")
    return p.parse_args()


def main_run(args):
    import numpy as np
    import torch

    from vispec.motivation.data import DEFAULT_DATA_ROOT, load_prompt_set
    from vispec.motivation.runtime import DEFAULT_BASE_MODEL, DEFAULT_SPEC_MODEL, _kv_cache, load_model
    from vispec.motivation.simulate import load_trace
    from vispec.motivation.store import read_jsonl, safe_name
    from vispec.model.utils import reset_tree_mode

    torch.set_num_threads(4)
    model = load_model(DEFAULT_BASE_MODEL, DEFAULT_SPEC_MODEL)
    print(f"[target_probs] model loaded, GPU mem {torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)
    t_start = time.time()
    for ds in args.datasets.split(","):
        prompts = load_prompt_set(ds, os.path.join(REPO, DEFAULT_DATA_ROOT))
        index_of = {str(s): i for i, s in enumerate(prompts.sample_ids())}
        rows = {}
        for path in sorted(glob.glob(os.path.join(args.run_root, ds, "trace", "index*.jsonl"))):
            for row in read_jsonl(path):
                rows[str(row["sample_id"])] = row
        out_dir = os.path.join(args.out, ds)
        os.makedirs(out_dir, exist_ok=True)
        todo = sorted(rows.items(), key=lambda kv: kv[1].get("index", 0))
        if args.limit:
            todo = todo[: args.limit]
        n_ok = n_tok = 0
        for n_done, (sid, row) in enumerate(todo):
            dst = os.path.join(out_dir, safe_name(sid) + ".npz")
            if os.path.exists(dst):
                continue
            trace = load_trace(os.path.join(args.run_root, ds, "trace", row["file"]), row)
            greedy = np.asarray(trace.greedy, dtype=np.int64)
            inputs = prompts.build_inputs(index_of[sid], DEFAULT_BASE_MODEL)
            prompt_ids = inputs["input_ids"]
            plen = prompt_ids.shape[1]
            if plen != trace.prompt_len:
                raise RuntimeError(f"{ds}/{sid}: prompt length {plen} != trace {trace.prompt_len}")
            full = torch.cat([prompt_ids, torch.as_tensor(greedy, device=prompt_ids.device)[None]], dim=1)
            extra = {k: v for k, v in inputs.items() if k not in ("input_ids", "attention_mask")}
            with torch.inference_mode():
                past = _kv_cache(model)
                reset_tree_mode(model)
                out = model.base_model(input_ids=full, past_key_values=past, use_cache=True, **extra)
                logits = out.logits[0, plen - 1:].float()  # row k predicts output token k
                del out
                probs = torch.softmax(logits, dim=-1)
                top = torch.topk(probs, args.top_k, dim=-1)
                top_p = top.values.cpu().numpy().astype(np.float32)
                top_ids = top.indices.cpu().numpy().astype(np.int32)
                del logits, probs, top
            argmax_ok = top_ids[: len(greedy), 0] == greedy
            n_ok += int(argmax_ok.sum())
            n_tok += len(greedy)
            tmp = dst + ".tmp.npz"
            np.savez_compressed(tmp, top_ids=top_ids, top_p=top_p, rest=(1.0 - top_p.sum(1)).astype(np.float32),
                                argmax_ok=argmax_ok, prompt_len=plen, n_greedy=len(greedy))
            os.replace(tmp, dst)
            if (n_done + 1) % 10 == 0 or n_done + 1 == len(todo):
                el = (time.time() - t_start) / 60
                print(f"[target_probs] {ds} {n_done + 1}/{len(todo)} argmax agreement {n_ok}/{n_tok} "
                      f"({el:.1f} min)", flush=True)
        summary = {"dataset": ds, "prompts": len(todo), "argmax_agreement": [n_ok, n_tok]}
        with open(os.path.join(out_dir, "_summary.json"), "w") as f:
            json.dump(summary, f)
    print(f"[target_probs] done in {(time.time() - t_start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main_run(parse_args())
