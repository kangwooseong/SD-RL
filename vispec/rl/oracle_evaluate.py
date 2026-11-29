"""Paired GPU timing of oracle-reward PPO and depth baselines on held-out prompts."""

import argparse
from collections import Counter
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

from ..motivation.data import DEFAULT_DATA_ROOT, ids_digest, load_prompt_set
from ..motivation.store import append_jsonl, read_json, read_jsonl, write_json
from .evaluate import DEFAULT, TUNED, _shard_dir


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--splits", type=Path)
    parser.add_argument("--out-root", required=True, type=Path)
    parser.add_argument("--dataset", required=True, choices=TUNED)
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    parser.add_argument("--base-model-path")
    parser.add_argument("--spec-model-path")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--limit", type=int, help="limit held-out prompts for a smoke run")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--audit-prompts", type=int, default=1)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--aggregate", action="store_true", help="merge completed shards on the CPU")
    args = parser.parse_args()
    if not 0 <= args.shard < args.num_shards:
        parser.error("--shard must be between zero and --num-shards minus one")
    if min(args.max_new_tokens, args.cpu_threads) < 1 or (args.limit is not None and args.limit < 1):
        parser.error("token limit, CPU threads and prompt limit must be positive")
    if min(args.warmup, args.audit_prompts) < 0:
        parser.error("warmup and audit prompt counts must be nonnegative")
    if args.aggregate and args.num_shards < 2:
        parser.error("--aggregate needs at least two shards")
    if not args.aggregate and (args.checkpoint is None or args.splits is None):
        parser.error("evaluation requires --checkpoint and --splits")
    return args


def _summary(rows):
    import numpy as np

    from ..motivation.measured import bootstrap_ratio

    keys = rows[0]["runs"].keys()
    walls = {key: np.array([row["runs"][key]["wall"] for row in rows]) for key in keys}
    speeds = {key: np.array([len(row["runs"][key]["tokens"]) for row in rows]) / walls[key] for key in keys}
    throughput = {key: float(values.mean()) for key, values in speeds.items()}
    latency = {key: float(values.mean()) for key, values in walls.items()}
    comparisons = {}
    for left, right in (("fixed20", "default"), ("confidence", "default"), ("confidence", "fixed20"),
                        ("oracle_ppo", "default"), ("oracle_ppo", "fixed20"), ("oracle_ppo", "confidence"),
                        ("gain_ppo", "default"), ("gain_ppo", "confidence"), ("oracle_ppo", "gain_ppo")):
        if left not in speeds or right not in speeds:
            continue
        same = np.array([row["runs"][left]["tokens"] == row["runs"][right]["tokens"] for row in rows])
        comparisons[f"{left}_vs_{right}"] = {
            "speedup": throughput[left] / throughput[right],
            "speedup_ci95": list(bootstrap_ratio(speeds[left], speeds[right])),
            "latency_ratio": latency[left] / latency[right],
            "latency_ratio_ci95": list(bootstrap_ratio(walls[left], walls[right])),
            "different_token_sequences": int((~same).sum()),
            "same_output_speedup": float(speeds[left][same].mean() / speeds[right][same].mean()) if same.any() else None,
        }
    return {
        "prompts": len(rows),
        "mean_prompt_tokens_per_second": throughput,
        "mean_prompt_latency_s": latency,
        "mean_cycles_per_prompt": {key: float(np.mean([row["runs"][key]["cycles"] for row in rows])) for key in keys},
        "paired_comparisons": comparisons,
    }


def _checkpoint(path, splits_sha):
    raw = path.read_bytes()
    checkpoint = json.loads(raw)
    if (checkpoint.get("version"), checkpoint.get("candidate_budget"), checkpoint.get("max_depth")) != (1, 20, 6):
        raise SystemExit("Expected a version-1 depth policy with candidate budget 20 and maximum depth 6")
    if checkpoint.get("splits_sha256", splits_sha) != splits_sha:
        raise SystemExit("Checkpoint was trained with a different prompt split")
    threshold = checkpoint["confidence_threshold"]
    if not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or not 0 < threshold <= 1:
        raise SystemExit("The checkpoint confidence threshold must be a probability in (0, 1]")
    if "oracle" not in checkpoint.get("policies", {}):
        raise SystemExit("Checkpoint has no oracle policy")
    return checkpoint, hashlib.sha256(raw).hexdigest()


def _prompt_indices(args, split):
    prompts = load_prompt_set(args.dataset, args.data_root)
    pieces = {key: [str(sid) for sid in split[key]] for key in ("train", "val", "test")}
    assigned = [sid for ids in pieces.values() for sid in ids]
    if len(assigned) != len(set(assigned)):
        raise SystemExit(f"Inconsistent train/validation/test IDs for {args.dataset}")
    ids = pieces["test"][:args.limit]
    index = {str(sid): i for i, sid in enumerate(prompts.sample_ids())}
    missing = set(ids) - index.keys()
    if missing or len(ids) < args.num_shards:
        raise SystemExit(f"Held-out IDs unavailable or too few for sharding: {sorted(missing)}")
    return prompts, ids, [index[sid] for sid in ids]


def _run(args, out):
    import torch

    from ..motivation.runtime import (DEFAULT_BASE_MODEL, DEFAULT_SPEC_MODEL, assert_gpu_idle, env_info,
                                      load_model, run_vispec, set_budget, tokens_until_eos)
    from .oracle_policy import DepthPolicy

    if any(os.environ.get(name) for name in ("VISPEC_RL_POLICY", "VISPEC_RL_DEPTH_MODE", "VISPEC_RL_SIZE_MODE", "VISPEC_RL_PROFILE")):
        raise SystemExit("Unset VISPEC_RL_* overrides before evaluating")
    split_bytes = args.splits.read_bytes()
    splits_sha = hashlib.sha256(split_bytes).hexdigest()
    split = json.loads(split_bytes)["datasets"][args.dataset]
    checkpoint, checkpoint_sha = _checkpoint(args.checkpoint, splits_sha)
    prompts, sample_ids, prompt_indices = _prompt_indices(args, split)
    shard_indices = range(args.shard, len(sample_ids), args.num_shards)

    policy_args = {"confidence": {"threshold": checkpoint["confidence_threshold"]}}
    for name in ("oracle", "gain"):
        if name in checkpoint["policies"]:
            params = checkpoint["policies"][name]
            policy_args[f"{name}_ppo"] = {"weights": params["weights"], "bias": params["bias"]}
    policies = {key: DepthPolicy(**params) for key, params in policy_args.items()}
    fixed20 = (3, checkpoint["candidate_budget"])
    budgets = {"default": DEFAULT, "fixed20": fixed20, **dict.fromkeys(policies, fixed20)}
    base_model = args.base_model_path or DEFAULT_BASE_MODEL
    spec_model = args.spec_model_path or DEFAULT_SPEC_MODEL
    protocol = {
        "dataset": args.dataset, "num_samples": len(sample_ids), "num_shards": args.num_shards,
        "sample_ids_sha256": ids_digest(sample_ids), "splits_sha256": splits_sha, "checkpoint_sha256": checkpoint_sha,
        "base_model": base_model, "spec_model": spec_model, "confidence_threshold": checkpoint["confidence_threshold"],
        "budgets": {key: list(budget) for key, budget in budgets.items()}, "max_depth": checkpoint["max_depth"],
        "max_new_tokens": args.max_new_tokens, "temperature": 0.0, "batch_size": 1, "top_k": 8, "num_q": 2,
        "warmup": args.warmup, "seed": args.seed, "audit_prompts": args.audit_prompts,
    }
    meta_path, data_path, summary_path = (str(out / name) for name in ("run_meta.json", "prompts.jsonl", "summary.json"))
    meta = read_json(meta_path)
    if meta is not None and (meta["protocol"] != protocol or meta["shard"] != args.shard):
        raise SystemExit(f"{out} was written with a different evaluation protocol")
    rows = read_jsonl(data_path)
    seen = {row["index"] for row in rows}
    if rows and (meta is None or len(seen) != len(rows) or any(
            row["index"] not in shard_indices or row["sample_id"] != sample_ids[row["index"]] or
            row["runs"].keys() != budgets.keys() for row in rows)):
        raise SystemExit(f"{data_path} contains duplicate or inconsistent measurements")
    todo = [i for i in shard_indices if i not in seen]
    if not todo and read_json(summary_path) is not None:
        print(f"[oracle-eval] {args.dataset} shard {args.shard} already complete", flush=True)
        return

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise SystemExit("Set CUDA_VISIBLE_DEVICES to exactly one available GPU")
    torch.set_num_threads(args.cpu_threads)
    assert_gpu_idle()
    model = load_model(base_model, spec_model, top_k=protocol["top_k"], num_q=protocol["num_q"])
    meta = meta or {"protocol": protocol, "shard": args.shard, "sessions": []}
    meta["sessions"].append({"environment": env_info(), "started": time.time(), "previous_prompts": len(rows),
                             "model_dtype": str(model.spec_layer.embed_tokens.weight.dtype)})
    write_json(meta_path, meta)
    if os.path.exists(data_path) and os.path.getsize(data_path):
        with open(data_path, "rb+") as journal:
            journal.seek(-1, os.SEEK_END)
            if journal.read(1) != b"\n":
                journal.write(b"\n")

    def generate(key, inputs, cap, policy=None):
        model.spec_layer.rl_controller = policy if policy is not None else policies.get(key)
        set_budget(model, *budgets[key])
        return run_vispec(model, inputs, temperature=0.0, max_new_tokens=cap)

    start = time.monotonic()
    eos = model.tokenizer.eos_token_id
    audit = {key: Counter() for key in policies}
    print(f"[oracle-eval] {args.dataset} shard {args.shard}: {len(rows)}/{len(shard_indices)} measured", flush=True)
    with torch.inference_mode():
        if todo and args.warmup:
            inputs = prompts.build_inputs(prompt_indices[todo[0]], base_model)
            for _ in range(args.warmup):
                for key in budgets:
                    generate(key, inputs, min(32, args.max_new_tokens))
        for i in todo:
            sid = sample_ids[i]
            inputs = prompts.build_inputs(prompt_indices[i], base_model)
            if args.warmup:
                generate("default", inputs, min(8, args.max_new_tokens))
            order = list(budgets)
            random.Random(f"{args.seed}:{args.dataset}:{sid}").shuffle(order)
            runs = {}
            for key in order:
                result = generate(key, inputs, args.max_new_tokens)
                n_out = tokens_until_eos(result["tokens"], eos)
                runs[key] = {"wall": result["wall"], "n_out": n_out, "cycles": result["cycles"],
                             "tokens": result["tokens"][:min(n_out, args.max_new_tokens + 1)]}
            row = {"index": i, "sample_id": sid, "order": order, "session": len(meta["sessions"]) - 1, "runs": runs}
            append_jsonl(data_path, row)
            rows.append(row)
            rates = " ".join(f"{key}={len(runs[key]['tokens']) / runs[key]['wall']:.1f}" for key in budgets)
            elapsed = (time.monotonic() - start) / 60
            print(f"[oracle-eval] {args.dataset} {len(rows)}/{len(shard_indices)} id={sid} {rates} tok/s ({elapsed:.1f}m)",
                  flush=True)

        audited = {key: DepthPolicy(**params, audit=True) for key, params in policy_args.items()}
        for i in shard_indices[:args.audit_prompts]:
            inputs = prompts.build_inputs(prompt_indices[i], base_model)
            for key, policy in audited.items():
                result = generate(key, inputs, min(64, args.max_new_tokens), policy=policy)
                if len(policy.verified_depths) != result["cycles"]:
                    raise RuntimeError(f"Depth audit missed verification cycles for {key} on {sample_ids[i]}")
                audit[key].update(policy.verified_depths)

    rows.sort(key=lambda row: row["index"])
    summary = _summary(rows)
    summary["policy_audit"] = _audit_summary(min(args.audit_prompts, len(shard_indices)), audit)
    write_json(summary_path, summary)
    print(f"[oracle-eval] wrote {summary_path}", flush=True)


def _audit_summary(n_prompts, audit):
    return {key: {"prompts": n_prompts, "verified_cycles": sum(counts.values()),
                  "depth_histogram": dict(sorted(counts.items()))} for key, counts in audit.items()}


def _aggregate(out, num_shards):
    rows, sessions, audit = [], [], {}
    protocol = None
    audit_prompts = 0
    for shard in range(num_shards):
        shard_path = _shard_dir(out, shard, num_shards)
        meta = read_json(str(shard_path / "run_meta.json"))
        summary = read_json(str(shard_path / "summary.json"))
        if meta is None or summary is None:
            raise SystemExit(f"{shard_path} has not completed")
        protocol = protocol or meta["protocol"]
        if meta["protocol"] != protocol or meta["shard"] != shard or protocol["num_shards"] != num_shards:
            raise SystemExit(f"{shard_path} uses a different evaluation protocol")
        raw = read_jsonl(shard_path / "prompts.jsonl")
        expected = list(range(shard, protocol["num_samples"], num_shards))
        if (sorted(row["index"] for row in raw) != expected or len(raw) != summary["prompts"] or
                any(row["runs"].keys() != protocol["budgets"].keys() for row in raw)):
            raise SystemExit(f"{shard_path} contains incomplete or inconsistent measurements")
        rows.extend(raw)
        audit_prompts += min(protocol["audit_prompts"], len(expected))
        for key, info in summary["policy_audit"].items():
            audit.setdefault(key, Counter()).update({int(depth): n for depth, n in info["depth_histogram"].items()})
        sessions.append({"shard": shard, "sessions": meta["sessions"]})

    rows.sort(key=lambda row: row["index"])
    if ids_digest(row["sample_id"] for row in rows) != protocol["sample_ids_sha256"]:
        raise SystemExit(f"{out} does not match the held-out prompt IDs")
    meta_path = str(out / "run_meta.json")
    existing = read_json(meta_path)
    if existing is not None and existing["protocol"] != protocol:
        raise SystemExit(f"{out} already contains the summary of a different evaluation")
    summary = _summary(rows)
    summary["policy_audit"] = _audit_summary(audit_prompts, audit)
    write_json(meta_path, {"protocol": protocol, "shard_sessions": sessions})
    write_json(str(out / "summary.json"), summary)
    print(f"[oracle-eval] aggregated {len(rows)} prompts into {out / 'summary.json'}", flush=True)


def main():
    import setproctitle

    setproctitle.setproctitle("JSH")
    args = _parse_args()
    out = args.out_root / args.dataset
    if not args.aggregate:
        out = _shard_dir(out, args.shard, args.num_shards)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / ".lock", "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"A writer is already evaluating into {out}") from None
        if args.aggregate:
            _aggregate(out, args.num_shards)
        else:
            _run(args, out)


if __name__ == "__main__":
    main()
