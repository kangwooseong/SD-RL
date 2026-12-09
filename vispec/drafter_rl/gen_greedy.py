"""Lossless ViSpec decoding of a prompt set at T=0 with the released head (A0, EAGLE-2 3x30),
and the target-only reference decode (losslessness checks on B).

PREREG_draft_v2.md section 3.2: Train responses are generated at max_new_tokens 512, V and probe at
521 (trace.trace_cap(512, 8)), cut at the first EOS. One record per prompt holds the token ids,
n, the accept array (bonus excluded, every cycle), wall and decode time, the cap flag and
loop_start (the response index of the first 8-gram seen 3 times). The decoding path is the
one of vispec/lossy/run.py (exact mode): SpecModel.specgenerate(temperature=0, log=True,
return_acceptance_len=True) on the model of motivation.runtime.load_model; the target-only mode
is motivation.runtime.run_baseline (the same KV-cache target, greedy, cut at EOS).

Prompts are sharded over a list of GPU ids by expected wall time (data_plan.md section 3 per-task
means; LPT greedy, deterministic), one worker process per GPU. A GPU is refused when any process
runs on it or more than 1 GB of its memory is in use. Every worker resumes from the per-prompt
records (<out>/records/<sample_id>.json), so a run can be restarted with any GPU list.

  python -m vispec.drafter_rl.gen_greedy --set train --gpus 0,1,2                    # Train at 512
  python -m vispec.drafter_rl.gen_greedy --set v --gpus 0,1,2                        # V at 521 (default by set)
  python -m vispec.drafter_rl.gen_greedy --set probe --gpus 0                        # probe at 521
  python -m vispec.drafter_rl.gen_greedy --set bench:coco_caption --mode target --gpus 1   # target-only reference on B
  python -m vispec.drafter_rl.gen_greedy --set train --gpus 0,1,2 --dry-run          # no model, no CUDA: sharding + records
  python -m vispec.drafter_rl.gen_greedy --set train --collect                        # records/ -> records.jsonl + summary.json

Output: <out-root>/<name>/ with name = <set>[_target]: records/<id>.json, shards.json, logs/,
meta_gpu<g>.json, and after --collect records.jsonl (manifest order) + summary.json.

Public API (library use; the CPU tests drive it with the tiny model): loop_start, expected_wall,
shard_by_wall, parse_gpu_status, nvidia_smi_status, gpu_is_idle, load_prompt_source, decode_spec,
decode_target, make_record, run_worker, dry_run, collect, record_path, done_ids, main.
Importing this module never imports setproctitle or torch.
"""

import argparse
import glob
import json
import os
import re
import socket
import subprocess
import sys
import time

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:  # `python -I vispec/drafter_rl/gen_greedy.py` and `python -m` both work
    sys.path.insert(0, _REPO_ROOT)

from vispec.motivation import data as md  # noqa: E402
from vispec.motivation.store import append_jsonl, read_json, safe_name, write_json  # noqa: E402

DEFAULT_DATA_ROOT = "vispec_data/drafter_rl"
DEFAULT_OUT_ROOT = os.path.join(DEFAULT_DATA_ROOT, "data", "gen")
DEFAULT_BASE_MODEL = "llava-hf/llava-v1.6-vicuna-7b-hf"
DEFAULT_SPEC_MODEL = "JLKang/ViSpec-llava-v1.6-vicuna-7b-hf"  # A0, the released head
BUDGET = (3, 30)  # depth x total_token of every generation (EAGLE-2 dynamic tree, top_k 8)
MAX_NEW_TOKENS = {"train": 512, "v": 521, "probe": 521}  # section 3.2; bench sets: 512 (the sweep baseline cap)
BENCH_MAX_NEW_TOKENS = 512
BENCH_TASK = {"coco_caption": "coco", "sqa": "sqa", "textvqa": "textvqa", "docvqa": "docvqa"}
# expected ViSpec 3x30 wall seconds per prompt (data_plan.md section 3 / 5: bench means, SQA train pool)
EXPECTED_WALL = {"coco": 2.8, "sqa": 1.35, "textvqa": 4.35, "docvqa": 4.55}
TARGET_WALL_FACTOR = 2.5  # the target's own decoding runs at 31-35 tok/s against 80-84 for ViSpec
GPU_MAX_USED_MB = 1024  # "> 1 GB used" refuses the GPU
LOOP_NGRAM, LOOP_TIMES = 8, 3


def log(message):
    print(f"[gen_greedy] {message}", flush=True)


# ---------------------------------------------------------------------------------------
# pure helpers
# ---------------------------------------------------------------------------------------
def loop_start(tokens, n=LOOP_NGRAM, times=LOOP_TIMES):
    """Response index of the first 8-gram seen 3 times: the earliest start index of an n-gram
    that occurs at least `times` times in `tokens` (occurrences may overlap). None when no
    n-gram repeats that often. Per-root terms use only roots before this index."""
    tokens = [int(t) for t in tokens]
    counts, first = {}, {}
    for i in range(len(tokens) - n + 1):
        gram = tuple(tokens[i : i + n])
        counts[gram] = counts.get(gram, 0) + 1
        first.setdefault(gram, i)
    starts = [first[g] for g, c in counts.items() if c >= times]
    return min(starts) if starts else None


def expected_wall(task, max_new_tokens, mode="spec"):
    """Planning value of the wall seconds of one prompt (relative weights for the sharding)."""
    wall = EXPECTED_WALL[task] * (max_new_tokens / 512.0)
    return wall * TARGET_WALL_FACTOR if mode == "target" else wall


def shard_by_wall(walls, gpus):
    """LPT assignment of prompts to GPUs: prompts in decreasing expected wall (ties by index) each
    go to the GPU with the smallest load so far (ties: the first GPU of the list). Deterministic.
    walls: [expected seconds per prompt index]; returns {gpu: [indices ascending]}."""
    gpus = list(gpus)
    if not gpus:
        raise ValueError("no GPUs given")
    load = {g: 0.0 for g in gpus}
    shards = {g: [] for g in gpus}
    for i in sorted(range(len(walls)), key=lambda i: (-walls[i], i)):
        g = min(gpus, key=lambda g: (load[g], gpus.index(g)))
        shards[g].append(i)
        load[g] += walls[i]
    return {g: sorted(ix) for g, ix in shards.items()}


def parse_gpu_status(gpu_csv, apps_csv):
    """{index: {"uuid", "used_mb", "pids"}} from `nvidia-smi --query-gpu=index,uuid,memory.used
    --format=csv,noheader,nounits` and `--query-compute-apps=gpu_uuid,pid --format=csv,noheader`."""
    status = {}
    for line in gpu_csv.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3 and parts[0].isdigit():
            status[int(parts[0])] = {"uuid": parts[1], "used_mb": float(parts[2]), "pids": []}
    by_uuid = {s["uuid"]: s for s in status.values()}
    for line in apps_csv.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[0] in by_uuid and parts[1].isdigit():
            by_uuid[parts[0]]["pids"].append(int(parts[1]))
    return status


def nvidia_smi_status():
    """parse_gpu_status of the live nvidia-smi output; RuntimeError when nvidia-smi fails (a GPU
    whose state cannot be verified is never used)."""
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=60, check=True).stdout
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=60, check=True).stdout
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"nvidia-smi is not available ({e}); the GPU state cannot be verified") from None
    return parse_gpu_status(gpu, apps)


def gpu_is_idle(index, status, max_used_mb=GPU_MAX_USED_MB, own_pid=None):
    """(idle, reason): no process (other than own_pid) and at most max_used_mb MiB in use."""
    s = status.get(int(index))
    if s is None:
        return False, f"GPU {index} is not listed by nvidia-smi"
    pids = [p for p in s["pids"] if p != own_pid]
    if pids:
        return False, f"GPU {index} has running process(es) {pids}"
    if s["used_mb"] > max_used_mb:
        return False, f"GPU {index} has {s['used_mb']:.0f} MiB in use (> {max_used_mb})"
    return True, f"GPU {index} idle ({s['used_mb']:.0f} MiB used)"


def record_path(out_dir, sample_id):
    return os.path.join(out_dir, "records", safe_name(sample_id) + ".json")


def done_ids(out_dir):
    """Sample ids with a complete record (a damaged file counts as not done)."""
    ids = set()
    for path in glob.glob(os.path.join(out_dir, "records", "*.json")):
        try:
            with open(path) as f:
                ids.add(json.load(f)["sample_id"])
        except (OSError, ValueError, KeyError):
            continue
    return ids


def write_record(out_dir, record):
    write_json(record_path(out_dir, record["sample_id"]), record)


# ---------------------------------------------------------------------------------------
# prompt sources
# ---------------------------------------------------------------------------------------
def load_prompt_source(spec, data_root=DEFAULT_DATA_ROOT, bench_root=md.DEFAULT_DATA_ROOT, limit=None):
    """(prompt set, task_of) for "train" / "v" / "probe" (drafter_rl manifests) or "bench:<name>"
    (the 100-prompt bench sets). task_of(i) is the task name used for the expected wall."""
    if spec.startswith("bench:"):
        name = spec[len("bench:"):]
        if name not in BENCH_TASK:
            raise ValueError(f"unknown bench set '{name}', choose from {', '.join(BENCH_TASK)}")
        prompts = md.load_prompt_set(name, bench_root, md.UPSTREAM_NUM_SAMPLES if limit is None else min(limit, 100))
        return prompts, (lambda i: BENCH_TASK[name])
    from vispec.drafter_rl import prompts as dp

    prompts = dp.load(spec, data_root, num_samples=limit)
    return prompts, prompts.task


def out_name(spec, mode):
    name = spec.replace(":", "_")
    return name if mode == "spec" else f"{name}_{mode}"


def default_max_new_tokens(spec):
    return BENCH_MAX_NEW_TOKENS if spec.startswith("bench:") else MAX_NEW_TOKENS[spec]


# ---------------------------------------------------------------------------------------
# decoding (GPU or the tiny CPU model)
# ---------------------------------------------------------------------------------------
def decode_spec(model, inputs, max_new_tokens):
    """One lossless ViSpec generation at T=0 (the lossy/run.py exact call), timed like the benchmark
    scripts. Returns tokens_raw (every committed token, post-EOS ones included), new_token, cycles,
    accept (per cycle, bonus excluded), wall and decode (seconds after prefill and the first tree;
    None on a CPU model)."""
    import torch

    cuda = torch.cuda.is_available() and next(model.parameters()).is_cuda
    prompt_len = int(inputs["input_ids"].shape[1])
    if cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model.specgenerate(**inputs, temperature=0.0, log=True, return_acceptance_len=True,
                                 return_decode_time=cuda, max_new_tokens=max_new_tokens)
    if cuda:
        torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    output_ids, new_token, idx, accept = out[:4]
    decode = float(out[4]) if cuda else None
    tokens = output_ids[0, prompt_len:].tolist()
    accept = [int(a) for a in accept]
    if len(tokens) != int(new_token) or int(new_token) != sum(accept) + len(accept) or int(idx) + 1 != len(accept):
        raise RuntimeError(f"specgenerate bookkeeping: {len(tokens)} tokens, new_token {int(new_token)}, "
                           f"{len(accept)} cycles, accepted {sum(accept)}")
    return {"tokens_raw": tokens, "new_token": int(new_token), "cycles": len(accept), "accept": accept,
            "wall": wall, "decode": decode}


def decode_target(model, inputs, max_new_tokens):
    """Target-only greedy decoding (motivation.runtime.run_baseline): the losslessness reference."""
    import torch

    from vispec.motivation import runtime as rt

    with torch.inference_mode():  # run_baseline has no decorator; without this autograd keeps every prefill activation (OOM, D11)
        res = rt.run_baseline(model, inputs, 0.0, max_new_tokens)
    return {"tokens_raw": [int(t) for t in res["tokens"]], "new_token": len(res["tokens"]), "cycles": None,
            "accept": None, "wall": float(res["wall"]), "decode": float(res["decode_time"])}


def make_record(res, eos_id, max_new_tokens, mode):
    """Cut the raw output at the first EOS and at max_new_tokens; n, cap, loop_start, eos_index."""
    from vispec.motivation import runtime as rt

    tokens_raw = res["tokens_raw"]
    n = min(rt.tokens_until_eos(tokens_raw, eos_id), max_new_tokens)
    tokens = tokens_raw[:n]
    eos_index = tokens_raw.index(eos_id) if eos_id in tokens_raw else None
    return {
        "mode": mode, "tokens": tokens, "n": n, "cap": eos_id not in tokens, "eos_index": eos_index,
        "n_generated": len(tokens_raw), "new_token": res["new_token"], "cycles": res["cycles"], "accept": res["accept"],
        "wall": round(res["wall"], 6), "decode": None if res["decode"] is None else round(res["decode"], 6),
        "loop_start": loop_start(tokens), "max_new_tokens": max_new_tokens, "budget": list(BUDGET), "temperature": 0.0,
    }


def run_worker(model, prompts, task_of, indices, out_dir, mode="spec", max_new_tokens=512, warmup=3,
               base_model_path=DEFAULT_BASE_MODEL, spec_model_path=DEFAULT_SPEC_MODEL, label="cpu", device="cuda:0",
               build_inputs=None):
    """Decode the prompts `indices` of a set and write one record per prompt (skipping the ones
    that already have a record). build_inputs(i) defaults to prompts.build_inputs(i,
    base_model_path, device). Returns the number of prompts decoded now."""
    from vispec.motivation import runtime as rt

    if mode not in ("spec", "target"):
        raise ValueError("mode must be 'spec' or 'target'")
    if build_inputs is None:
        def build_inputs(i):
            return prompts.build_inputs(i, base_model_path, device)
    decode = decode_spec if mode == "spec" else decode_target
    if mode == "spec":
        rt.set_budget(model, *BUDGET)
    eos = model.tokenizer.eos_token_id
    done = done_ids(out_dir)
    todo = [i for i in indices if prompts.sample_id(i) not in done]
    log(f"{label}: {len(todo)} of {len(indices)} prompts to do ({len(indices) - len(todo)} records present), "
        f"mode={mode}, max_new_tokens={max_new_tokens}, budget={BUDGET}")
    if not todo:
        return 0
    inputs = build_inputs(todo[0])
    for _ in range(int(warmup)):  # CUDA kernels and allocator, not recorded
        decode(model, inputs, min(32, max_new_tokens))
    t_start, done_now = time.time(), 0
    for k, i in enumerate(todo):
        sid = prompts.sample_id(i)
        inputs = build_inputs(i)
        prompt_len, n_img = rt.prompt_stats(model, inputs)
        res = decode(model, inputs, max_new_tokens)
        record = {"set": prompts.name, "sample_id": sid, "index": i, "task": task_of(i), "meta": prompts.meta(i),
                  "prompt_len": prompt_len, "n_img": n_img}
        record.update(make_record(res, eos, max_new_tokens, mode))
        record["rope_ok"] = prompt_len + record["n"] + 9 < 4096  # section 3.2: n + m + 9 < 4096
        record.update(worker=label, host=socket.gethostname(), base_model_path=base_model_path,
                      spec_model_path=spec_model_path if mode == "spec" else None,
                      time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        write_record(out_dir, record)
        done_now += 1
        elapsed = time.time() - t_start
        eta = elapsed / (k + 1) * (len(todo) - k - 1)
        log(f"{label}: {k + 1}/{len(todo)} {sid} n={record['n']} cap={record['cap']} cycles={record['cycles']} "
            f"loop={record['loop_start']} wall={record['wall']:.2f}s elapsed={elapsed / 60:.1f}m eta={eta / 60:.1f}m")
    return done_now


def dry_run(prompts, task_of, shards, out_dir, mode, max_new_tokens):
    """No model, no CUDA: one record per prompt with the sharding and the planning values."""
    done = done_ids(out_dir)
    written = 0
    for g, indices in shards.items():
        for i in indices:
            sid = prompts.sample_id(i)
            if sid in done:
                continue
            write_record(out_dir, {"set": prompts.name, "sample_id": sid, "index": i, "task": task_of(i),
                                   "meta": prompts.meta(i), "dry_run": True, "gpu": g, "mode": mode,
                                   "max_new_tokens": max_new_tokens,
                                   "expected_wall": expected_wall(task_of(i), max_new_tokens, mode)})
            written += 1
    return written


def collect(out_dir, prompts):
    """records/ -> records.jsonl in manifest order and summary.json (per task: prompts, tokens,
    cap share, loop share, accepted per cycle). Returns the summary."""
    records = {}
    for path in glob.glob(os.path.join(out_dir, "records", "*.json")):
        r = read_json(path)
        if r and "sample_id" in r:
            records[r["sample_id"]] = r
    ordered, missing = [], []
    for i in range(len(prompts)):
        sid = prompts.sample_id(i)
        (ordered.append(records[sid]) if sid in records else missing.append(sid))
    jsonl = os.path.join(out_dir, "records.jsonl")
    if os.path.exists(jsonl):
        os.remove(jsonl)
    for r in ordered:
        append_jsonl(jsonl, r)
    summary = {"records": len(ordered), "missing": len(missing), "missing_ids": missing[:50], "by_task": {}}
    real = [r for r in ordered if not r.get("dry_run")]
    for task in sorted({r["task"] for r in ordered}):
        rows = [r for r in real if r["task"] == task]
        if not rows:
            summary["by_task"][task] = {"prompts": sum(1 for r in ordered if r["task"] == task), "dry_run": True}
            continue
        tokens = sum(r["n"] for r in rows)
        loop_tokens = sum(r["n"] - r["loop_start"] for r in rows if r.get("loop_start") is not None)
        entry = {"prompts": len(rows), "tokens": tokens, "mean_n": round(tokens / len(rows), 1),
                 "cap_share": round(sum(r["cap"] for r in rows) / len(rows), 4),
                 "loop_share": round(loop_tokens / max(tokens, 1), 4),
                 "prompts_with_loop": sum(r.get("loop_start") is not None for r in rows),
                 "wall_s": round(sum(r["wall"] for r in rows), 1), "rope_ok": all(r.get("rope_ok", True) for r in rows)}
        cycles = [r for r in rows if r.get("cycles")]
        if cycles:
            entry["cycles"] = sum(r["cycles"] for r in cycles)
            entry["tau_raw"] = round(sum(sum(r["accept"]) for r in cycles) / entry["cycles"], 4)  # bonus excluded, no EOS cut
        summary["by_task"][task] = entry
    summary["total_tokens"] = sum(e.get("tokens", 0) for e in summary["by_task"].values())
    write_json(os.path.join(out_dir, "summary.json"), summary)
    return summary


# ---------------------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", required=True, help="train | v | probe | bench:<coco_caption|sqa|textvqa|docvqa>")
    p.add_argument("--mode", default="spec", choices=("spec", "target"), help="lossless ViSpec (default) or the target-only reference")
    p.add_argument("--gpus", default="", help="comma separated GPU ids, one worker each (e.g. 0,1,2)")
    p.add_argument("--max-new-tokens", type=int, default=None, help="default: 512 for train and bench sets, 521 for v / probe")
    p.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    p.add_argument("--bench-root", default=md.DEFAULT_DATA_ROOT)
    p.add_argument("--out-root", default=DEFAULT_OUT_ROOT, help="records go to <out-root>/<set>[_target]/")
    p.add_argument("--base-model-path", default=DEFAULT_BASE_MODEL)
    p.add_argument("--spec-model-path", default=DEFAULT_SPEC_MODEL)
    p.add_argument("--limit", type=int, default=None, help="only the first N prompts of the set (smoke tests)")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--cpu-threads", type=int, default=8)
    p.add_argument("--dry-run", action="store_true", help="no model, no CUDA: sharding and dry records")
    p.add_argument("--collect", action="store_true", help="merge records/ into records.jsonl + summary.json")
    p.add_argument("--worker-gpu", type=int, default=None, help=argparse.SUPPRESS)  # internal: one worker process
    args = p.parse_args(argv)
    args.gpu_list = [int(g) for g in args.gpus.split(",") if g.strip()]
    if args.max_new_tokens is None:
        args.max_new_tokens = default_max_new_tokens(args.set)
    if not (args.dry_run or args.collect) and not args.gpu_list:
        p.error("--gpus is required (or --dry-run / --collect)")
    return args


def plan(args, prompts, task_of):
    walls = [expected_wall(task_of(i), args.max_new_tokens, args.mode) for i in range(len(prompts))]
    shards = shard_by_wall(walls, args.gpu_list or [-1])
    return walls, shards


def launch(args, out_dir, shards, walls):
    """One worker process per GPU (CUDA_VISIBLE_DEVICES=<gpu>), after the idle check; waits for all."""
    status = nvidia_smi_status()
    for g in args.gpu_list:
        idle, reason = gpu_is_idle(g, status)
        if not idle:
            raise RuntimeError(f"refusing to launch: {reason}")
        log(reason)
    os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
    write_json(os.path.join(out_dir, "shards.json"), {
        "gpus": args.gpu_list, "mode": args.mode, "max_new_tokens": args.max_new_tokens,
        "expected_wall_s": {str(g): round(sum(walls[i] for i in ix), 1) for g, ix in shards.items()},
        "num_prompts": {str(g): len(ix) for g, ix in shards.items()}, "shards": {str(g): ix for g, ix in shards.items()},
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    procs = {}
    for g in args.gpu_list:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
        cmd = [sys.executable] + (["-I"] if sys.flags.isolated else []) + [os.path.abspath(__file__)]
        cmd += [a for a in sys.argv[1:] if a not in ("--dry-run", "--collect")] + ["--worker-gpu", str(g)]
        logfile = open(os.path.join(out_dir, "logs", f"gpu{g}.log"), "a")
        procs[g] = (subprocess.Popen(cmd, env=env, cwd=_REPO_ROOT, stdout=logfile, stderr=subprocess.STDOUT), logfile)
        log(f"GPU {g}: worker pid {procs[g][0].pid}, {len(shards[g])} prompts, expected {sum(walls[i] for i in shards[g]) / 60:.1f} min")
    codes = {}
    for g, (proc, logfile) in procs.items():
        codes[g] = proc.wait()
        logfile.close()
        log(f"GPU {g}: worker exit code {codes[g]}")
    return codes


def worker(args, out_dir, prompts, task_of, shards):
    import torch

    from vispec.motivation import runtime as rt

    g = args.worker_gpu
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(g):
        raise SystemExit(f"worker for GPU {g} must run with CUDA_VISIBLE_DEVICES={g}")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise SystemExit("exactly one CUDA device must be visible")
    torch.set_num_threads(args.cpu_threads)
    idle, reason = gpu_is_idle(g, nvidia_smi_status(), own_pid=os.getpid())
    used_mb = rt.gpu_used_mb()
    if not idle or used_mb > GPU_MAX_USED_MB:
        raise SystemExit(f"refusing GPU {g}: {reason}; {used_mb:.0f} MiB in use")
    t0 = time.time()
    model = rt.load_model(args.base_model_path, args.spec_model_path)
    log(f"GPU {g}: model loaded in {time.time() - t0:.0f}s")
    meta_path = os.path.join(out_dir, f"meta_gpu{g}.json")
    write_json(meta_path, {"args": vars(args), "env": rt.env_info(), "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                           "num_prompts": len(shards[g])})
    n = run_worker(model, prompts, task_of, shards[g], out_dir, args.mode, args.max_new_tokens, args.warmup,
                   args.base_model_path, args.spec_model_path, label=f"gpu{g}")
    meta = read_json(meta_path)
    meta.update(finished=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), decoded_now=n)
    write_json(meta_path, meta)


def main(argv=None):
    args = parse_args(argv)
    out_dir = os.path.join(args.out_root, out_name(args.set, args.mode))
    os.makedirs(os.path.join(out_dir, "records"), exist_ok=True)
    prompts, task_of = load_prompt_source(args.set, args.data_root, args.bench_root, args.limit)
    log(f"{args.set}: {len(prompts)} prompts, mode={args.mode}, max_new_tokens={args.max_new_tokens}, out={out_dir}")
    if args.collect:
        summary = collect(out_dir, prompts)
        log(f"collected {summary['records']} records ({summary['missing']} missing): {json.dumps(summary['by_task'])}")
        return 0 if not summary["missing"] else 1
    walls, shards = plan(args, prompts, task_of)
    if args.dry_run:
        n = dry_run(prompts, task_of, shards, out_dir, args.mode, args.max_new_tokens)
        write_json(os.path.join(out_dir, "shards.json"), {"dry_run": True, "gpus": args.gpu_list, "shards": {str(g): ix for g, ix in shards.items()},
                                                          "expected_wall_s": {str(g): round(sum(walls[i] for i in ix), 1) for g, ix in shards.items()}})
        log(f"dry run: {n} records written; expected wall per GPU: "
            + ", ".join(f"{g}: {sum(walls[i] for i in ix) / 60:.1f} min ({len(ix)} prompts)" for g, ix in shards.items()))
        return 0
    if args.worker_gpu is not None:
        worker(args, out_dir, prompts, task_of, shards)
        return 0
    codes = launch(args, out_dir, shards, walls)
    return 0 if all(c == 0 for c in codes.values()) else 1


if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(main())
