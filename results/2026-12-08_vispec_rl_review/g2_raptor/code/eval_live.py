"""Paired live timing at T=0: ViSpec default 3x30, the 11-25 confidence rule, Raptor.

Arms (same loaded model, same process, batch 1, fp16, top_k 8 unless Raptor changes it)
  default  ViSpec (depth 3, total_token 30, width 8), no controller
  rule     confidence-threshold depth rule of 11-25: expand while the best frontier path has
           probability >= 0.1, at most 6 expansions, total_token 20, width 8
           (vispec.rl.oracle_policy.DepthPolicy(threshold=0.1), exactly as oracle_evaluate.py)
  raptor   raptor_live.LiveRaptor with the calibrated config (--raptor-config)

Prompts: vispec_data/bench_data, datasets interleaved round-robin (coco, sqa, textvqa, docvqa,
coco, ...), so an early stop still leaves balanced datasets. Arm order rotates through the six
permutations prompt by prompt. Each prompt first gets one short default warm-up generation
(cap 8 tokens, not recorded), as in vispec/rl/oracle_evaluate.py.

Per run: request wall time (vision encoding + prefill + decode, CUDA synchronised), decode
time (specgenerate's own timer: after the first tree to the end), output tokens cut at the first
EOS (and at max_new_tokens + 1), accepted length per cycle; for Raptor also (W, expansions,
verified nodes, a, g, w, exhausted) per cycle and the time spent in its on_verified hook.

Resumable: rows.jsonl is appended prompt by prompt; a rerun skips finished prompts.
"""

import argparse
import itertools
import json
import os
import sys
import time

REPO = "/ceph_data/jsh030809/SD-RL"
HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (REPO, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

ARMS = ("default", "rule", "raptor")
PERMS = list(itertools.permutations(ARMS))
DATASETS = ("coco_caption", "sqa", "textvqa", "docvqa")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--raptor-config", required=True, help="json with RaptorConfig fields")
    p.add_argument("--datasets", default=",".join(DATASETS))
    p.add_argument("--per-dataset", type=int, default=100)
    p.add_argument("--start", type=int, default=0, help="first prompt index inside every dataset")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--warmup", type=int, default=2, help="untimed warm-up rounds over all arms")
    p.add_argument("--cpu-threads", type=int, default=4)
    p.add_argument("--deadline-utc", default="", help="stop starting new prompts after this ISO time")
    p.add_argument("--allow-busy-gpu", action="store_true", help="smoke only: skip the idle-GPU check")
    return p.parse_args()


def loadavg():
    return [round(x, 2) for x in os.getloadavg()]


def gpu_state():
    try:
        import subprocess
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,temperature.gpu,clocks.sm,power.draw,memory.used",
                              "--format=csv,noheader", "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0")],
                             capture_output=True, text=True, timeout=20).stdout.strip()
        return out
    except Exception as e:  # pragma: no cover
        return f"nvidia-smi failed: {e}"


def first_divergence(x, y):
    for i, (u, v) in enumerate(zip(x, y)):
        if u != v:
            return i
    return None if len(x) == len(y) else min(len(x), len(y))


def tie_check(model, inputs, ref_tokens, other_tokens):
    """Teacher-forced target logits at the first position where two outputs differ.

    Returns None when the outputs are equal; otherwise the divergence index and the target's
    top-2 tokens / probabilities there (a near-tie means the flip is an fp16 effect of the
    tree shape, not a lossiness bug)."""
    import torch

    from vispec.motivation.runtime import _kv_cache
    from vispec.model.utils import reset_tree_mode

    i = first_divergence(ref_tokens, other_tokens)
    if i is None:
        return None
    info = {"pos": i, "ref_len": len(ref_tokens), "other_len": len(other_tokens),
            "tok_ref": ref_tokens[i] if i < len(ref_tokens) else None,
            "tok_other": other_tokens[i] if i < len(other_tokens) else None}
    if info["tok_ref"] is None or info["tok_other"] is None:
        info["kind"] = "prefix"  # one output is a prefix of the other (cap / EOS bookkeeping)
        return info
    prompt_ids = inputs["input_ids"]
    full = torch.cat([prompt_ids, torch.tensor(ref_tokens[:i], device=prompt_ids.device, dtype=prompt_ids.dtype)[None]], 1)
    extra = {k: v for k, v in inputs.items() if k not in ("input_ids", "attention_mask")}
    past = _kv_cache(model)
    reset_tree_mode(model)
    out = model.base_model(input_ids=full, past_key_values=past, use_cache=True, **extra)
    z = out.logits[0, -1].float()
    p = torch.softmax(z, -1)
    top = torch.topk(p, 2)
    info.update({"kind": "flip", "top2_ids": top.indices.tolist(), "top2_p": [round(float(x), 6) for x in top.values],
                 "top2_logit_gap": float(z[top.indices[0]] - z[top.indices[1]]),
                 "p_ref": float(p[info["tok_ref"]]), "p_other": float(p[info["tok_other"]])})
    return info


def canary(model, data_root):
    """Teacher-forced argmax along one stored greedy output (coco_caption 12797): mismatches vs
    the target_probs reference flag a perturbed process (sd-rl-checklist-run note)."""
    import numpy as np
    import torch

    from vispec.motivation.data import load_prompt_set
    from vispec.motivation.runtime import DEFAULT_BASE_MODEL, _kv_cache
    from vispec.motivation.simulate import load_trace
    from vispec.model.utils import reset_tree_mode

    ref_path = os.path.join(REPO, "vispec_data/review_20261208/g2_raptor/target_probs/coco_caption/12797.npz")
    trace_path = os.path.join(REPO, "vispec_data/motivation/main/coco_caption/trace/12797.npz")
    if not (os.path.exists(ref_path) and os.path.exists(trace_path)):
        return {"skipped": True}
    ps = load_prompt_set("coco_caption", data_root)
    idx = ps.sample_ids().index("12797")
    inputs = ps.build_inputs(idx, DEFAULT_BASE_MODEL)
    greedy = np.asarray(load_trace(trace_path).greedy, dtype=np.int64)
    full = torch.cat([inputs["input_ids"], torch.as_tensor(greedy, device=inputs["input_ids"].device)[None]], 1)
    extra = {k: v for k, v in inputs.items() if k not in ("input_ids", "attention_mask")}
    past = _kv_cache(model)
    reset_tree_mode(model)
    plen = inputs["input_ids"].shape[1]
    out = model.base_model(input_ids=full, past_key_values=past, use_cache=True, **extra)
    logits = out.logits[0, plen - 1:].float()
    top1 = logits.argmax(-1).cpu().numpy()
    with np.load(ref_path) as z:
        ref = z["top_ids"][:, 0].astype(np.int64)
    m = min(len(ref), len(top1))
    bad = np.flatnonzero(ref[:m] != top1[:m])
    # logit gap (this process) between its argmax and the reference token; ~0 = tie-break difference
    gaps = [float(logits[i, top1[i]] - logits[i, ref[i]]) for i in bad]
    import hashlib
    return {"positions": int(m), "mismatch_vs_reference": int(bad.size),
            "mismatch_gap_gt_0.05": int(sum(g > 0.05 for g in gaps)), "mismatch_gaps": [round(g, 4) for g in gaps[:10]],
            "argmax_sha256": hashlib.sha256(top1[:m].tobytes()).hexdigest()[:16]}


def main(args):
    import datetime as dt

    import torch

    from raptor_core import RaptorConfig
    from raptor_live import LiveRaptor, raptor_attached, set_width
    from vispec.motivation.data import DEFAULT_DATA_ROOT, load_prompt_set
    from vispec.motivation.runtime import (DEFAULT_BASE_MODEL, DEFAULT_SPEC_MODEL, assert_gpu_idle, cuda_sync,
                                           env_info, load_model, set_budget, tokens_until_eos)
    from vispec.motivation.store import append_jsonl, read_json, read_jsonl, write_json
    from vispec.rl.oracle_policy import DepthPolicy

    os.makedirs(args.out_dir, exist_ok=True)
    rows_path = os.path.join(args.out_dir, "rows.jsonl")
    meta_path = os.path.join(args.out_dir, "run_meta.json")
    with open(args.raptor_config) as f:
        rcfg_dict = json.load(f)
    rcfg = RaptorConfig(**{**RaptorConfig().to_dict(), **rcfg_dict})
    datasets = [d for d in args.datasets.split(",") if d]
    plan = [(ds, i) for i in range(args.start, args.start + args.per_dataset) for ds in datasets]
    protocol = {"arms": list(ARMS), "datasets": datasets, "per_dataset": args.per_dataset, "start": args.start,
                "max_new_tokens": args.max_new_tokens, "temperature": 0.0, "batch_size": 1, "top_k": 8,
                "num_q": 2, "default": [3, 30], "rule": {"threshold": 0.1, "total_token": 20, "max_depth": 6},
                "raptor": rcfg.to_dict(), "order": "round-robin datasets; arm order = permutations[k % 6]"}
    meta = read_json(meta_path)
    if meta is not None and meta["protocol"] != protocol:
        raise SystemExit(f"{meta_path} was written with a different protocol")
    done = {(r["dataset"], r["index"]) for r in read_jsonl(rows_path)}
    todo = [(k, ds, i) for k, (ds, i) in enumerate(plan) if (ds, i) not in done]
    if not todo:
        print("[eval_live] nothing to do", flush=True)
        return
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise SystemExit("set CUDA_VISIBLE_DEVICES to exactly one GPU")
    torch.set_num_threads(args.cpu_threads)
    if not args.allow_busy_gpu:
        assert_gpu_idle()
    model = load_model(DEFAULT_BASE_MODEL, DEFAULT_SPEC_MODEL, top_k=8, num_q=2)
    layer = model.spec_layer
    eos = model.tokenizer.eos_token_id
    meta = meta or {"protocol": protocol, "sessions": []}
    session = {"environment": env_info(), "started_utc": dt.datetime.utcnow().isoformat(timespec="seconds"),
               "loadavg_start": loadavg(), "gpu_start": gpu_state(), "previous_rows": len(done)}
    meta["sessions"].append(session)
    write_json(meta_path, meta)
    prompt_sets = {ds: load_prompt_set(ds, os.path.join(REPO, DEFAULT_DATA_ROOT)) for ds in datasets}
    deadline = dt.datetime.fromisoformat(args.deadline_utc) if args.deadline_utc else None

    def generate(arm, inputs, cap):
        """One timed generation; returns (record, controller)."""
        ctrl = None
        if arm == "raptor":
            ctrl = LiveRaptor(layer, rcfg)
            set_budget(model, rcfg.init_depth, rcfg.init_total)
        else:
            set_width(layer, 8)
            if arm == "default":
                set_budget(model, 3, 30)
                layer.rl_controller = None
            else:
                set_budget(model, 3, 20)
                layer.rl_controller = DepthPolicy(threshold=0.1)
        prompt_len = inputs["input_ids"].shape[1]

        def call():
            cuda_sync()
            t0 = time.perf_counter()
            out = model.specgenerate(**inputs, temperature=0.0, log=True, return_acceptance_len=True,
                                     return_decode_time=True, max_new_tokens=cap)
            cuda_sync()
            return out, time.perf_counter() - t0

        if ctrl is not None:
            layer.rl_controller = None
            if hasattr(layer, "rl_controller"):
                del layer.rl_controller
            with raptor_attached(model, ctrl):
                (output_ids, new_token, idx, accept, decode_time), wall = call()
        else:
            (output_ids, new_token, idx, accept, decode_time), wall = call()
            layer.rl_controller = None
        tokens = output_ids[0, prompt_len:].tolist()
        n_out = tokens_until_eos(tokens, eos)
        keep = min(n_out, cap + 1)
        rec = {"wall": wall, "decode_time": float(decode_time), "n_out": n_out, "n_kept": keep,
               "new_token": int(new_token), "cycles": int(idx) + 1, "accept": [int(x) for x in accept],
               "tokens": tokens[:keep]}
        if ctrl is not None:
            rec["raptor_cycles"] = ctrl.rows
            rec["raptor_hook_ms_mean"] = 1000 * sum(ctrl.overhead) / max(len(ctrl.overhead), 1)
        return rec

    print(f"[eval_live] {len(todo)} prompts to run (of {len(plan)}), load {loadavg()}, GPU {gpu_state()}", flush=True)
    t_start = time.time()
    with torch.inference_mode():
        session["canary_start"] = canary(model, os.path.join(REPO, DEFAULT_DATA_ROOT))
        write_json(meta_path, meta)
        print(f"[eval_live] canary {session['canary_start']}", flush=True)
        if args.warmup:
            ds0, i0 = todo[0][1], todo[0][2]
            inputs = prompt_sets[ds0].build_inputs(i0, DEFAULT_BASE_MODEL)
            for _ in range(args.warmup):
                for arm in ARMS:
                    generate(arm, inputs, min(32, args.max_new_tokens))
        for n_done, (k, ds, i) in enumerate(todo):
            if deadline is not None and dt.datetime.utcnow() > deadline:
                print(f"[eval_live] deadline {args.deadline_utc} reached; stopping before {ds}#{i}", flush=True)
                break
            ps = prompt_sets[ds]
            inputs = ps.build_inputs(i, DEFAULT_BASE_MODEL)
            generate("default", inputs, min(8, args.max_new_tokens))  # per-prompt warm-up, not recorded
            order = list(PERMS[k % len(PERMS)])
            runs = {}
            for arm in order:
                runs[arm] = generate(arm, inputs, args.max_new_tokens)
            ties = {}
            for arm in ("rule", "raptor"):
                if runs[arm]["tokens"] != runs["default"]["tokens"]:
                    ties[arm] = tie_check(model, inputs, runs["default"]["tokens"], runs[arm]["tokens"])
            row = {"k": k, "dataset": ds, "index": i, "sample_id": str(ps.sample_id(i)), "order": order,
                   "session": len(meta["sessions"]) - 1, "utc": dt.datetime.utcnow().isoformat(timespec="seconds"),
                   "loadavg": loadavg(), "runs": runs, "tie_check": ties}
            append_jsonl(rows_path, row)
            el = (time.time() - t_start) / 60
            rates = " ".join(f"{a}={runs[a]['n_kept'] / runs[a]['wall']:.1f}" for a in ARMS)
            same = " ".join(f"{a}={'=' if runs[a]['tokens'] == runs['default']['tokens'] else 'DIFF'}"
                            for a in ("rule", "raptor"))
            print(f"[eval_live] {n_done + 1}/{len(todo)} {ds}#{i} {rates} tok/s | {same} | "
                  f"raptor hook {runs['raptor']['raptor_hook_ms_mean']:.3f} ms | {el:.1f} min | "
                  f"peak {torch.cuda.max_memory_reserved() / 2**30:.1f} GiB", flush=True)
    with torch.inference_mode():
        session["canary_end"] = canary(model, os.path.join(REPO, DEFAULT_DATA_ROOT))
    session["max_memory_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
    session["max_memory_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    session["ended_utc"] = dt.datetime.utcnow().isoformat(timespec="seconds")
    session["loadavg_end"] = loadavg()
    session["gpu_end"] = gpu_state()
    write_json(meta_path, meta)
    print(f"[eval_live] finished: {session}", flush=True)


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main(parse_args())
