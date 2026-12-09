"""Paired GPU evaluation of history-conditioned verification budgets."""

import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import time

from ..motivation.data import PromptSet, ids_digest, image_file_ok, read_manifest
from ..motivation.store import append_jsonl, read_json, read_jsonl, write_json
from .evaluate import DEFAULT, TUNED, _shard_dir


LEARNED_ARMS = ("myopic", "sequential", "oracle")
FIXED_ARMS = ("confidence", "best_fixed")
BASE_POLICY_BUDGET = (3, 40)
AUDIT_FIELDS = ("depth_histogram", "budget_histogram", "action_histogram")


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--data-root", type=Path, help="root with the fresh evaluation manifests")
    parser.add_argument("--out-root", required=True, type=Path)
    parser.add_argument("--dataset", required=True, choices=TUNED)
    parser.add_argument("--base-model-path")
    parser.add_argument("--spec-model-path")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--limit", type=int, help="limit prompts for a smoke run")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--audit-prompts", type=int, default=1)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0, help="zero-based evaluation shard")
    parser.add_argument("--aggregate", action="store_true", help="merge completed shards on the CPU")
    args = parser.parse_args()
    if not 0 <= args.shard < args.num_shards:
        parser.error("--shard must be between zero and --num-shards minus one")
    if min(args.max_new_tokens, args.cpu_threads) < 1 or (args.limit is not None and args.limit < 1):
        parser.error("token limit, CPU threads and prompt limit must be positive")
    if min(args.warmup, args.audit_prompts) < 0:
        parser.error("warmup and audit prompt counts must be nonnegative")
    if args.aggregate:
        if args.num_shards < 2:
            parser.error("--aggregate needs at least two shards")
    elif args.checkpoint is None or args.data_root is None:
        parser.error("evaluation requires --checkpoint and --data-root")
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
    # Keep the reporting keys independent of whether the two fixed actions coincide.
    pairs = [(left, "default") for left in (*FIXED_ARMS, *LEARNED_ARMS)]
    pairs += [(left, right) for left in LEARNED_ARMS for right in FIXED_ARMS]
    pairs += [("best_fixed", "confidence"), ("sequential", "myopic"), ("oracle", "myopic"), ("oracle", "sequential")]
    for left, right in pairs:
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


def _checkpoint(path, available_actions):
    raw = path.read_bytes()
    checkpoint = json.loads(raw)
    actions = tuple(map(tuple, checkpoint.get("actions", [])))
    if checkpoint.get("version") != 1 or actions != available_actions or (0.10, 20) not in actions:
        raise SystemExit("Checkpoint version or action order differs from the history policy")
    best = checkpoint.get("best_fixed_action")
    if type(best) is not int or not 0 <= best < len(actions):
        raise SystemExit("Checkpoint is missing a valid validation-selected fixed action")
    try:
        params = {key: {field: checkpoint["policies"][key][field] for field in ("weight", "bias")}
                  for key in LEARNED_ARMS}
    except KeyError as exc:
        raise SystemExit(f"Checkpoint is missing a learned policy or parameters: {exc}") from exc
    fixed_actions = {"confidence": actions.index((0.10, 20)), "best_fixed": best}
    params = {**{key: {"fixed_action": index} for key, index in fixed_actions.items()}, **params}
    return params, fixed_actions, hashlib.sha256(raw).hexdigest()


def _prompts(args):
    manifest = read_manifest(args.data_root, args.dataset)
    if manifest is None:
        raise SystemExit(f"No fresh manifest for {args.dataset} under {args.data_root}")
    samples = manifest["samples"][:args.limit]
    root = args.data_root / args.dataset
    if len(samples) < args.num_shards:
        raise SystemExit(f"Need at least {args.num_shards} prompts in the selected manifest")
    if len({str(sample["sample_id"]) for sample in samples}) != len(samples):
        raise SystemExit("The manifest contains duplicate sample IDs")
    for sample in samples:
        if not image_file_ok(root, sample):
            raise SystemExit(f"Missing or truncated benchmark image {root / sample['image_file']}")
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return PromptSet(args.dataset, root, samples, manifest), digest


def _run(args, out):
    import torch

    from ..motivation.runtime import (DEFAULT_BASE_MODEL, DEFAULT_SPEC_MODEL, assert_gpu_idle, env_info,
                                      load_model, run_vispec, set_budget, tokens_until_eos)
    from .history_policy import ACTIONS, HistoryPolicy

    if any(os.environ.get(name) for name in ("VISPEC_RL_POLICY", "VISPEC_RL_DEPTH_MODE", "VISPEC_RL_SIZE_MODE", "VISPEC_RL_PROFILE")):
        raise SystemExit("Unset VISPEC_RL_* overrides before evaluating")
    actions = tuple(map(tuple, ACTIONS))
    policy_args, fixed_actions, checkpoint_sha = _checkpoint(args.checkpoint, actions)
    policies = {key: HistoryPolicy(**params) for key, params in policy_args.items()}
    prompts, manifest_sha = _prompts(args)
    sample_ids = [str(sid) for sid in prompts.sample_ids()]
    shard_indices = range(args.shard, len(sample_ids), args.num_shards)
    budgets = {"default": DEFAULT, **dict.fromkeys(policies, BASE_POLICY_BUDGET)}
    base_model = args.base_model_path or DEFAULT_BASE_MODEL
    spec_model = args.spec_model_path or DEFAULT_SPEC_MODEL
    protocol = {
        "dataset": args.dataset, "num_samples": len(sample_ids), "num_shards": args.num_shards,
        "sample_ids_sha256": ids_digest(sample_ids), "manifest_sha256": manifest_sha, "checkpoint_sha256": checkpoint_sha,
        "base_model": base_model, "spec_model": spec_model, "actions": [list(action) for action in actions],
        "fixed_actions": fixed_actions, "budgets": {key: list(budget) for key, budget in budgets.items()},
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
        print(f"[history-eval] {args.dataset} shard {args.shard} already complete", flush=True)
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
    audit = _new_audit(policies)
    print(f"[history-eval] {args.dataset} shard {args.shard}: {len(rows)}/{len(shard_indices)} measured", flush=True)
    with torch.inference_mode():
        if todo and args.warmup:
            inputs = prompts.build_inputs(todo[0], base_model)
            for _ in range(args.warmup):
                for key in budgets:
                    generate(key, inputs, min(32, args.max_new_tokens))
        for i in todo:
            sid = sample_ids[i]
            inputs = prompts.build_inputs(i, base_model)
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
            print(f"[history-eval] {args.dataset} {len(rows)}/{len(shard_indices)} id={sid} {rates} tok/s ({elapsed:.1f}m)",
                  flush=True)

        audited = {key: HistoryPolicy(**params, audit=True) for key, params in policy_args.items()}
        for i in shard_indices[:args.audit_prompts]:
            inputs = prompts.build_inputs(i, base_model)
            for key, policy in audited.items():
                result = generate(key, inputs, min(64, args.max_new_tokens), policy=policy)
                cycles = policy.verified_cycles
                used_actions = policy.verified_actions
                if len(cycles) != result["cycles"] or len(used_actions) != len(cycles):
                    raise RuntimeError(f"Policy audit missed verification cycles for {key} on {sample_ids[i]}")
                if key in fixed_actions and any(action != fixed_actions[key] for action in used_actions):
                    raise RuntimeError(f"Fixed policy {key} selected a different action")
                audit[key]["depth_histogram"].update(int(depth) for depth, _, _ in cycles)
                audit[key]["budget_histogram"].update(int(budget) for _, budget, _ in cycles)
                audit[key]["action_histogram"].update(map(int, used_actions))

    rows.sort(key=lambda row: row["index"])
    summary = _summary(rows)
    summary["policy_audit"] = _audit_summary(min(args.audit_prompts, len(shard_indices)), audit)
    write_json(summary_path, summary)
    print(f"[history-eval] wrote {summary_path}", flush=True)


def _new_audit(keys):
    return {key: {field: Counter() for field in AUDIT_FIELDS} for key in keys}


def _audit_summary(n_prompts, audit):
    return {key: {"prompts": n_prompts, "verified_cycles": sum(fields["action_histogram"].values()),
                  **{field: dict(sorted(counts.items())) for field, counts in fields.items()}}
            for key, fields in audit.items()}


def _aggregate(out, num_shards):
    rows, sessions = [], []
    audit = _new_audit((*FIXED_ARMS, *LEARNED_ARMS))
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
            for field in AUDIT_FIELDS:
                audit[key][field].update({int(value): count for value, count in info[field].items()})
        sessions.append({"shard": shard, "sessions": meta["sessions"]})

    rows.sort(key=lambda row: row["index"])
    if ids_digest(row["sample_id"] for row in rows) != protocol["sample_ids_sha256"]:
        raise SystemExit(f"{out} does not match the fresh benchmark prompt IDs")
    meta_path = str(out / "run_meta.json")
    existing = read_json(meta_path)
    if existing is not None and existing["protocol"] != protocol:
        raise SystemExit(f"{out} already contains the summary of a different evaluation")
    summary = _summary(rows)
    summary["policy_audit"] = _audit_summary(audit_prompts, audit)
    write_json(meta_path, {"protocol": protocol, "shard_sessions": sessions})
    write_json(str(out / "summary.json"), summary)
    print(f"[history-eval] aggregated {len(rows)} prompts into {out / 'summary.json'}", flush=True)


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
