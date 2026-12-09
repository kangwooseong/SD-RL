"""Live T=0 decoding of a drafter checkpoint on the bench sets (PREREG v2 section 6.3, reduced scope
2026-12-01): tau by the root-token rule, decode and end-to-end tok/s in the registered conventions, and
the losslessness readout against the target-only references. GPU entrypoint; the decoding code is the
repository's own and unchanged (``SpecModel.specgenerate`` through ``gen_greedy.decode_spec``, the
target-only reference through ``gen_greedy.decode_target`` = ``motivation.runtime.run_baseline``).

Per prompt: 3 warm-up generations, then every budget of ``--budgets`` (default 3x30, 5x40; 7x50 is reported only and costs about 1.1 GPU-h more) in a
per-prompt shuffled order (seed 0), each timed like the benchmark scripts: ``wall`` = vision + prefill +
decode (CUDA synchronised) and ``decode`` = seconds after prefill and the first tree
(``return_decode_time``). Guards: the GPU must be free (no other process, <= 1 GB used) and the 1-minute
load <= 0.75 x cores before a prompt is timed; if another process appears during a prompt its times are
discarded and the prompt is redone. Checkpoint hygiene: the live drafter's fp16 fingerprint must equal
the checkpoint's; the fp16 drafter canary is recorded (compared with ``--canary-ref`` when given).

Losslessness (v3 section 6.2). The EOS-cut live output is compared with the target-only reference(s): the
motivation sweep baseline (``<reference-sweep>/<set>/sweep.jsonl``) and the gen_greedy target records
(``<reference-target>/bench_<set>_target/records.jsonl``). A prompt counts only where the references agree;
for each first divergence the fp32 top-2 logit gap of the target at that position is recorded (one
teacher-forced forward over prompt + reference prefix). The near-tie classification (delta = the largest
gap among A0's own divergences, clipped to [0.05, 0.10]) is done by gate.py from the recorded gaps.

Public API
  load_sweep_baseline(path) / load_target_records(path) -> {sample_id: [tokens]}
  first_divergence(a, b) -> int | None            first index where two token lists differ (common prefix)
  reference_for(refs, sid) -> (tokens | None, n_refs, agree)
  top2_gap(model, inputs, prefix_tokens) -> float  fp32 top-2 logit gap of the target after the prefix
  cpu_busy(max_fraction=0.75) / other_gpu_processes() / wait_until_alone(poll, max_wait)
  live_prompt(model, inputs, budgets, max_new_tokens, warmup, order) -> {budget_key: decode_spec result}
  run_set(model, prompts, set_name, out_dir, args, refs, device=None, guard=True) -> rows written (resumable;
                                                  guard=False only for the CPU tests on the tiny model)
  summarise(out_dir, eos_id) -> summary dict (per set / budget: tau_live, tok/s, divergences with gaps)
  main(argv)
Command line
  python -m vispec.drafter_rl.eval_live --checkpoint <dir|hub id> --out-dir <dir> \
      [--sets coco_caption,sqa,textvqa,docvqa] [--budgets 3x30,5x40] [--num-samples 100] [--warmup 3] \
      [--seed 0] [--max-new-tokens 512] [--bench-root vispec_data/bench_data] [--base-model-path ...] \
      [--reference-sweep vispec_data/motivation/main] [--reference-target vispec_data/drafter_rl/data/gen] \
      [--canary-ref <json>] [--summarise-only]
Output: <out-dir>/<set>/live.jsonl (rows: sample_id, order, runs{budget: tokens_raw, n_out, cycles, accept, wall,
decode}, lossless{budget: ...}), <out-dir>/<set>/meta.json, <out-dir>/summary.json after every set.
Importing this module never imports setproctitle; nothing touches CUDA at import.
"""

import argparse
import json
import os
import random
import subprocess
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from vispec.drafter_rl.eval_tau import DEFAULT_EOS, budget_key, first_eos, parse_budget, root_token_rule  # noqa: E402
from vispec.motivation.store import append_jsonl, read_json, read_jsonl, write_json  # noqa: E402

DEFAULT_BUDGETS = ("3x30", "5x40")  # the six budgeted live runs (v3 section 6.2); 7x50 is "reported only": add it explicitly
MAX_LOAD_FRACTION = 0.75
DEFAULT_REFERENCE_SWEEP = "vispec_data/motivation/main"
DEFAULT_REFERENCE_TARGET = "vispec_data/drafter_rl/data/gen"
DEFAULT_MAX_NEW_TOKENS = 512


def log(message):
    print(f"[eval_live] {message}", flush=True)


# --------------------------------------------------------------------------- references
def load_sweep_baseline(path: str, cap: int = DEFAULT_MAX_NEW_TOKENS) -> Dict[str, List[int]]:
    """Target-only outputs of the motivation sweep (``runs.baseline.out`` -> outputs), cut at the first EOS
    and at cap + 1 tokens as sweep.py stores them."""
    out = {}
    for row in read_jsonl(path):
        run = row.get("runs", {}).get("baseline")
        if run is None:
            continue
        toks = [int(t) for t in row["outputs"][run["out"]]]
        out[str(row["sample_id"])] = toks[: min(len(toks), cap + 1)]
    return out


def load_target_records(path: str) -> Dict[str, List[int]]:
    """gen_greedy ``--mode target`` records.jsonl (tokens cut at EOS and at max_new_tokens)."""
    out = {}
    for row in read_jsonl(path):
        if row.get("mode") == "target" and "tokens" in row:
            out[str(row["sample_id"])] = [int(t) for t in row["tokens"]]
    return out


def first_divergence(a: Sequence[int], b: Sequence[int]) -> Optional[int]:
    n = min(len(a), len(b))
    for i in range(n):
        if int(a[i]) != int(b[i]):
            return i
    return None


def reference_for(refs: Dict[str, Dict[str, List[int]]], sid: str) -> Tuple[Optional[List[int]], int, bool]:
    """(reference tokens, number of references, agree): the references must agree on their common prefix;
    the longer one is used so that a live divergence past a shorter cap is still seen."""
    have = [r[sid] for r in refs.values() if sid in r]
    if not have:
        return None, 0, False
    base = max(have, key=len)
    agree = all(first_divergence(base, h) is None for h in have)
    return base, len(have), agree


def eos_cut(tokens: Sequence[int], eos_id: int) -> List[int]:
    e = first_eos(tokens, eos_id)
    return [int(t) for t in (tokens if e is None else tokens[: e + 1])]


# --------------------------------------------------------------------------- guards
def cpu_busy(max_fraction: float = MAX_LOAD_FRACTION) -> bool:
    return os.getloadavg()[0] > max_fraction * (os.cpu_count() or 1)


def other_gpu_processes() -> List[int]:
    """PIDs of other processes on this process's GPU (nvidia-smi); [] when it cannot tell."""
    import torch

    try:
        uuid = str(torch.cuda.get_device_properties(0).uuid).replace("GPU-", "").lower()
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout
    except Exception:  # noqa: BLE001 - timing guard only
        return []
    pids = []
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 2 and parts[0].replace("GPU-", "").lower() == uuid and parts[1].isdigit() and int(parts[1]) != os.getpid():
            pids.append(int(parts[1]))
    return pids


def wait_until_alone(poll: int = 30, max_wait: Optional[int] = None, max_fraction: float = MAX_LOAD_FRACTION) -> int:
    waited = 0
    while other_gpu_processes() or cpu_busy(max_fraction):
        if waited == 0:
            log("another process uses this GPU or the 1-minute load is above the limit: waiting")
        if max_wait is not None and waited >= max_wait:
            raise RuntimeError("the GPU / CPU did not become free in time")
        time.sleep(poll)
        waited += poll
    return waited


# --------------------------------------------------------------------------- target logits at a divergence
def top2_gap(model, inputs: dict, prefix_tokens: Sequence[int]) -> float:
    """fp32 top-2 logit gap of the target after prompt + prefix (teacher forced, tree mode reset)."""
    import torch

    from vispec.drafter_rl import features as F
    from vispec.model.utils import reset_tree_mode

    pid = inputs["input_ids"]
    merged = F.merge_inputs(model, pid, inputs.get("pixel_values"), inputs.get("image_sizes"))
    if len(prefix_tokens):
        resp = torch.as_tensor([int(t) for t in prefix_tokens], dtype=torch.long, device=merged.device)
        with torch.no_grad():
            merged = torch.cat((merged, model.base_model.get_input_embeddings()(resp[None]).to(merged.dtype)), dim=1)
    reset_tree_mode(model)
    with torch.no_grad():
        _, logits, _ = model(input_ids=None, inputs_embeds=merged, past_key_values=None, output_orig=True)
        top2 = torch.topk(logits[0, -1].float(), 2).values
    reset_tree_mode(model)
    return float(top2[0] - top2[1])


# --------------------------------------------------------------------------- one prompt
def live_prompt(model, inputs: dict, budgets: Sequence[Tuple[int, int]], max_new_tokens: int, warmup: int, order: Sequence[int]) -> Dict[str, dict]:
    from vispec.drafter_rl.gen_greedy import decode_spec
    from vispec.motivation import runtime as rt

    rt.set_budget(model, 3, 30)
    for _ in range(int(warmup)):
        decode_spec(model, inputs, min(32, max_new_tokens))
    runs = {}
    for k in order:
        d, t = budgets[k]
        rt.set_budget(model, d, t)
        res = decode_spec(model, inputs, max_new_tokens)
        runs[budget_key(d, t)] = res
    rt.set_budget(model, 3, 30)
    return runs


def run_set(model, prompts, set_name: str, out_dir: str, args, refs: Dict[str, Dict[str, List[int]]], device=None, guard: bool = True) -> int:
    """Decode every prompt of ``prompts`` that has no row yet into ``<out_dir>/<set_name>/live.jsonl``.
    ``args``: budget_list, seed, max_new_tokens, warmup, base_model_path. ``device`` defaults to the
    model's; ``guard=False`` skips the idle-GPU / load guards (CPU tests only; timings are then not
    meaningful). Returns the number of prompts decoded now."""
    import torch

    from vispec.motivation import runtime as rt

    if device is None:
        device = next(model.parameters()).device
    device = torch.device(device)
    budgets = [parse_budget(k) for k in args.budget_list]
    path = os.path.join(out_dir, set_name, "live.jsonl")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    done = {str(r["sample_id"]) for r in read_jsonl(path)}
    eos = model.tokenizer.eos_token_id
    todo = [i for i in range(len(prompts)) if prompts.sample_id(i) not in done]
    log(f"{set_name}: {len(todo)} of {len(prompts)} prompts to run ({len(done)} present), budgets {args.budget_list}")
    t_start, n_done = time.time(), 0
    for n, i in enumerate(todo):
        sid = prompts.sample_id(i)
        inputs = prompts.build_inputs(i, args.base_model_path, device)
        prompt_len, n_img = rt.prompt_stats(model, inputs)
        order = list(range(len(budgets)))
        random.Random(f"{args.seed}:{sid}").shuffle(order)
        waited, redone = 0, 0
        while True:
            waited += wait_until_alone() if guard else 0
            load_before = os.getloadavg()[0]
            runs = live_prompt(model, inputs, budgets, args.max_new_tokens, args.warmup, order)
            load_after = os.getloadavg()[0]
            if not guard or (not other_gpu_processes() and not cpu_busy()):
                break
            redone += 1
            log(f"another process appeared during {sid}: times discarded, redoing")
        ref, n_refs, agree = reference_for(refs, sid)
        rec_runs, lossless = {}, {}
        for key, res in runs.items():
            toks = res["tokens_raw"]
            e = first_eos(toks, eos)
            n_out = e + 1 if e is not None else len(toks)
            acc, cyc, _, zero = root_token_rule(toks, res["accept"], eos)
            rec_runs[key] = {"tokens_raw": toks, "n_out": n_out, "new_token": res["new_token"], "cycles": res["cycles"],
                             "accept": res["accept"], "wall": round(res["wall"], 6), "decode": None if res["decode"] is None else round(res["decode"], 6),
                             "acc_eos_cut": acc, "cycles_eos_cut": cyc, "zero_cycle_at_eos": zero, "eos_id": int(eos)}
            entry = {"reference_available": ref is not None, "n_references": n_refs, "references_agree": agree, "diverges": None}
            if ref is not None and agree:
                live_cut = eos_cut(toks, eos)
                idx = first_divergence(live_cut, ref)
                entry["diverges"] = idx is not None
                entry["compared_tokens"] = min(len(live_cut), len(ref))
                if idx is not None:
                    entry.update(index=idx, live_token=int(live_cut[idx]), ref_token=int(ref[idx]), gap=top2_gap(model, inputs, ref[:idx]))
            lossless[key] = entry
        append_jsonl(path, {"set": set_name, "sample_id": sid, "index": i, "meta": prompts.meta(i), "prompt_len": prompt_len, "n_img": n_img,
                            "order": [budget_key(*budgets[k]) for k in order], "waited_s": waited, "redone": redone,
                            "load": [round(load_before, 2), round(load_after, 2)], "runs": rec_runs, "lossless": lossless,
                            "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        n_done += 1
        el = time.time() - t_start
        log(f"{set_name} {n + 1}/{len(todo)} {sid} " + " ".join(f"{k}={r['n_out'] / max(r['decode'] or r['wall'], 1e-9):.0f}tok/s" for k, r in rec_runs.items())
            + f" elapsed={el / 60:.1f}m eta={el / (n + 1) * (len(todo) - n - 1) / 60:.1f}m")
    return n_done


# --------------------------------------------------------------------------- summary
def summarise(out_dir: str, eos_id: int = DEFAULT_EOS) -> dict:
    """Per set and budget: tau_live (root-token rule), tok/s (decode and wall; ratio of sums and the mean of
    per-prompt tok/s), prompts, the losslessness readout (divergences with their gaps)."""
    summary = {"sets": {}, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    for set_name in sorted(os.listdir(out_dir)):
        path = os.path.join(out_dir, set_name, "live.jsonl")
        if not os.path.isfile(path):
            continue
        rows = read_jsonl(path)
        per = {}
        for row in rows:
            for key, run in row["runs"].items():
                acc, cyc, _, zero = root_token_rule(run["tokens_raw"], run["accept"], eos_id)
                e = first_eos(run["tokens_raw"], eos_id)
                n_out = e + 1 if e is not None else len(run["tokens_raw"])
                p = per.setdefault(key, {"acc": 0, "cycles": 0, "n_out": 0, "wall": 0.0, "decode": 0.0, "decode_ok": True, "prompts": 0,
                                         "per_prompt_wall": [], "per_prompt_decode": [], "zero_cycle_prompts": 0,
                                         "lossless": {"compared": 0, "no_reference": 0, "references_disagree": 0, "divergences": []}})
                p["acc"] += acc
                p["cycles"] += cyc
                p["n_out"] += n_out
                p["wall"] += run["wall"]
                p["prompts"] += 1
                p["zero_cycle_prompts"] += int(zero)
                p["per_prompt_wall"].append(n_out / run["wall"])
                if run.get("decode") is not None:
                    p["decode"] += run["decode"]
                    p["per_prompt_decode"].append(n_out / run["decode"])
                else:
                    p["decode_ok"] = False
                ll = row.get("lossless", {}).get(key)
                if ll:
                    if not ll.get("reference_available"):
                        p["lossless"]["no_reference"] += 1
                    elif not ll.get("references_agree"):
                        p["lossless"]["references_disagree"] += 1
                    else:
                        p["lossless"]["compared"] += 1
                        if ll.get("diverges"):
                            p["lossless"]["divergences"].append({"sample_id": row["sample_id"], "index": ll.get("index"), "gap": ll.get("gap"),
                                                                 "live_token": ll.get("live_token"), "ref_token": ll.get("ref_token")})
        out = {}
        for key, p in per.items():
            out[key] = {
                "prompts": p["prompts"], "tau_live": p["acc"] / p["cycles"] if p["cycles"] else None, "acc": p["acc"], "cycles": p["cycles"],
                "n_out": p["n_out"], "zero_cycle_prompts": p["zero_cycle_prompts"],
                "tok_s_wall_ratio_of_sums": p["n_out"] / p["wall"] if p["wall"] else None,
                "tok_s_wall_mean_per_prompt": sum(p["per_prompt_wall"]) / len(p["per_prompt_wall"]) if p["per_prompt_wall"] else None,
                "tok_s_decode_ratio_of_sums": p["n_out"] / p["decode"] if p["decode_ok"] and p["decode"] else None,
                "tok_s_decode_mean_per_prompt": sum(p["per_prompt_decode"]) / len(p["per_prompt_decode"]) if p["decode_ok"] and p["per_prompt_decode"] else None,
                "lossless": dict(p["lossless"], n_divergences=len(p["lossless"]["divergences"])),
            }
        summary["sets"][set_name] = out
    write_json(os.path.join(out_dir, "summary.json"), summary)
    return summary


# --------------------------------------------------------------------------- command line
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="drafter checkpoint directory or Hub id (--spec-model-path)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--sets", default="coco_caption,sqa,textvqa,docvqa")
    p.add_argument("--budgets", default=",".join(DEFAULT_BUDGETS))
    p.add_argument("--num-samples", type=int, default=100)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--seed", type=int, default=0, help="per-prompt config order")
    p.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    p.add_argument("--bench-root", default="vispec_data/bench_data")
    p.add_argument("--base-model-path", default="llava-hf/llava-v1.6-vicuna-7b-hf")
    p.add_argument("--reference-sweep", default=DEFAULT_REFERENCE_SWEEP, help="<root>/<set>/sweep.jsonl baseline outputs")
    p.add_argument("--reference-target", default=DEFAULT_REFERENCE_TARGET, help="<root>/bench_<set>_target/records.jsonl")
    p.add_argument("--canary-ref", default=None, help="json with the stored GPU fp16 drafter canary")
    p.add_argument("--cpu-threads", type=int, default=8)
    p.add_argument("--summarise-only", action="store_true", help="no model: rebuild summary.json from live.jsonl files")
    args = p.parse_args(argv)
    args.set_list = [s for s in args.sets.split(",") if s]
    args.budget_list = [k for k in args.budgets.split(",") if k]
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.summarise_only:
        s = summarise(args.out_dir, DEFAULT_EOS)
        log(f"summary written for {sorted(s['sets'])}")
        return 0
    import torch

    from vispec.drafter_rl import drafter_io
    from vispec.drafter_rl.replay import assert_gpu_free
    from vispec.motivation import runtime as rt
    from vispec.motivation.data import load_prompt_set

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise SystemExit("set CUDA_VISIBLE_DEVICES to exactly one GPU (one process per GPU)")
    torch.set_num_threads(args.cpu_threads)
    guard = assert_gpu_free("cuda:0")
    if cpu_busy():
        log("the 1-minute load is above 0.75 x cores: waiting before loading the model")
        wait_until_alone()
    t0 = time.time()
    model = rt.load_model(args.base_model_path, args.checkpoint)
    head = model.base_model.language_model.lm_head if hasattr(model.base_model, "language_model") else model.base_model.lm_head
    live_fp = drafter_io.fingerprint(model.spec_layer, dtype=torch.float16)
    ckpt_fp = drafter_io.checkpoint_fingerprint(args.checkpoint, dtype=torch.float16)
    if live_fp != ckpt_fp:
        raise SystemExit(f"the live drafter's fp16 fingerprint {live_fp[:12]} differs from the checkpoint's {ckpt_fp[:12]} (G0.7)")
    canary = drafter_io.drafter_canary(model.spec_layer, head, dtype=torch.float16)
    meta = {"checkpoint": args.checkpoint, "fingerprint_fp16": live_fp, "canary_fp16": canary, "gpu_guard": guard,
            "env": rt.env_info(), "args": vars(args), "load_seconds": round(time.time() - t0, 1),
            "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if args.canary_ref:
        want = (read_json(args.canary_ref) or {}).get("drafter_canary_fp16") or (read_json(args.canary_ref) or {}).get("canary")
        meta["canary_ref"] = want
        if want is not None and want != canary:
            os.makedirs(args.out_dir, exist_ok=True)
            write_json(os.path.join(args.out_dir, "canary_mismatch.json"), meta)
            log(f"canary mismatch: {canary} != {want}; restart this job (G0.12)")
            return 3
    os.makedirs(args.out_dir, exist_ok=True)
    for set_name in args.set_list:
        prompts = load_prompt_set(set_name, args.bench_root, args.num_samples)
        refs = {}
        sweep = os.path.join(args.reference_sweep, set_name, "sweep.jsonl")
        if os.path.exists(sweep):
            refs["sweep_baseline"] = load_sweep_baseline(sweep, args.max_new_tokens)
        target = os.path.join(args.reference_target, f"bench_{set_name}_target", "records.jsonl")
        if os.path.exists(target):
            refs["gen_greedy_target"] = load_target_records(target)
        meta_set = dict(meta, set=set_name, references={k: len(v) for k, v in refs.items()})
        os.makedirs(os.path.join(args.out_dir, set_name), exist_ok=True)
        write_json(os.path.join(args.out_dir, set_name, "meta.json"), meta_set)
        n = run_set(model, prompts, set_name, args.out_dir, args, refs, device="cuda:0", guard=True)
        meta_set.update(finished=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), decoded_now=n)
        write_json(os.path.join(args.out_dir, set_name, "meta.json"), meta_set)
        summarise(args.out_dir, model.tokenizer.eos_token_id)
    log("done")
    return 0


if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(main())
