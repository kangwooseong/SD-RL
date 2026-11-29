"""Measure a learned ViSpec policy on the held-out motivation benchmark prompts."""

import argparse
from collections import Counter
import fcntl
import hashlib
import os
from pathlib import Path
import random
import time

from ..motivation.data import DEFAULT_DATA_ROOT, ids_digest, load_prompt_set
from ..motivation.store import append_jsonl, read_json, read_jsonl, write_json


DEFAULT = (3, 30)
TUNED = {"coco_caption": (5, 30), "sqa": DEFAULT, "textvqa": (4, 30), "docvqa": (4, 30)}


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--out-root", required=True, type=Path)
    parser.add_argument("--dataset", required=True, choices=TUNED)
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    parser.add_argument("--base-model-path")
    parser.add_argument("--spec-model-path")
    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--audit-prompts", type=int, default=2)
    parser.add_argument("--target-only", action="store_true", help="also time autoregressive decoding")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0, help="zero-based evaluation shard")
    parser.add_argument("--aggregate", action="store_true", help="combine finished shards on the CPU")
    args = parser.parse_args()
    if min(args.num_samples, args.max_new_tokens, args.cpu_threads) < 1:
        parser.error("--num-samples, --max-new-tokens, and --cpu-threads must be positive")
    if min(args.warmup, args.audit_prompts) < 0:
        parser.error("--warmup and --audit-prompts must be nonnegative")
    if not 0 <= args.shard < args.num_shards:
        parser.error("--shard must be between zero and --num-shards minus one")
    if args.aggregate:
        if args.num_shards < 2:
            parser.error("--aggregate needs at least two shards")
    elif args.checkpoint is None or args.num_shards > args.num_samples:
        parser.error("evaluation requires --checkpoint and at least one sample per shard")
    return args


def _shard_dir(out, shard, num_shards):
    return out / f"shard-{shard:02d}-of-{num_shards:02d}" if num_shards > 1 else out


def _summary(rows, tuned_key):
    import numpy as np

    from ..motivation.measured import bootstrap_ratio

    arms = {key: [row["runs"][key] for row in rows] for key in rows[0]["runs"]}
    speed = {key: np.array([run["n_out"] / run["wall"] for run in runs]) for key, runs in arms.items()}
    throughput = {key: float(values.mean()) for key, values in speed.items()}

    def compare(left, right):
        lo, hi = bootstrap_ratio(speed[left], speed[right])
        same = [a["tokens"] == b["tokens"] for a, b in zip(arms[left], arms[right])]
        return {
            "speedup": throughput[left] / throughput[right],
            "speedup_ci95": [lo, hi],
            "different_token_sequences": len(rows) - sum(same),
            "different_token_counts": sum(a["n_out"] != b["n_out"] for a, b in zip(arms[left], arms[right])),
        }

    comparisons = {
        "ppo_vs_default": compare("ppo", "default"),
        "ppo_vs_tuned": compare("ppo", tuned_key),
        "tuned_vs_default": compare(tuned_key, "default"),
        "default_aa_vs_default": compare("default_aa", "default"),
    }
    if "target_only" in arms:
        comparisons["ppo_vs_target_only"] = compare("ppo", "target_only")
        comparisons["default_vs_target_only"] = compare("default", "target_only")
    return {
        "prompts": len(rows),
        "mean_prompt_tokens_per_second": throughput,
        "mean_prompt_latency_s": {key: sum(run["wall"] for run in runs) / len(rows) for key, runs in arms.items()},
        "paired_comparisons": comparisons,
    }


def _aggregate(out, num_shards):
    meta_path = str(out / "run_meta.json")
    existing = read_json(meta_path)
    rows = []
    audits = []
    sessions = []
    protocol = None
    for shard in range(num_shards):
        shard_path = _shard_dir(out, shard, num_shards)
        meta = read_json(str(shard_path / "run_meta.json"))
        summary = read_json(str(shard_path / "summary.json"))
        if meta is None or summary is None:
            raise SystemExit(f"{shard_path} has not completed")
        protocol = protocol or meta["protocol"]
        if meta["protocol"] != protocol or meta["shard"] != shard or protocol["num_shards"] != num_shards:
            raise SystemExit(f"{shard_path} was written with a different evaluation setup")
        raw = read_jsonl(str(shard_path / "prompts.jsonl"))
        expected_indices = list(range(shard, protocol["num_samples"], num_shards))
        if sorted(row["index"] for row in raw) != expected_indices or len(raw) != summary["prompts"]:
            raise SystemExit(f"{shard_path} has incomplete or duplicate prompt measurements")
        if any(row["runs"].keys() != protocol["budgets"].keys() for row in raw):
            raise SystemExit(f"{shard_path} contains inconsistent evaluation settings")
        rows.extend(raw)
        audits.append(summary["policy_audit"])
        sessions.append({"shard": shard, "environments": meta["sessions"]})

    rows.sort(key=lambda row: row["index"])
    if ids_digest(row["sample_id"] for row in rows) != protocol["sample_ids_sha256"]:
        raise SystemExit(f"{out} does not match the requested prompt manifest")
    if existing is not None and existing["protocol"] != protocol:
        raise SystemExit(f"{out} already contains the summary of a different evaluation")

    def pooled_histogram(field):
        pooled = Counter()
        for audit in audits:
            pooled.update(audit[field])
        return dict(sorted(pooled.items(), key=lambda item: int(item[0])))

    combined = _summary(rows, "tuned" if "tuned" in protocol["budgets"] else "default")
    combined["policy_audit"] = {
        "prompts": sum(audit["prompts"] for audit in audits),
        "verified_cycles_excluding_first": sum(audit["verified_cycles_excluding_first"] for audit in audits),
        "depth_histogram": pooled_histogram("depth_histogram"),
        "candidate_budget_histogram": pooled_histogram("candidate_budget_histogram"),
    }
    write_json(meta_path, {"protocol": protocol, "checkpoint": meta["checkpoint"], "shard_sessions": sessions})
    write_json(str(out / "summary.json"), combined)
    print(f"[evaluate] aggregated {len(rows)} prompts into {out / 'summary.json'}", flush=True)


def _run(args, out):
    import torch

    from ..motivation.runtime import (DEFAULT_BASE_MODEL, DEFAULT_SPEC_MODEL, assert_gpu_idle, env_info,
                                      load_model, run_baseline, run_vispec, set_budget, tokens_until_eos)
    from .controller import attach_from_env

    env_overrides = ("VISPEC_RL_POLICY", "VISPEC_RL_DEPTH_MODE", "VISPEC_RL_SIZE_MODE", "VISPEC_RL_PROFILE")
    if any(os.environ.get(name) for name in env_overrides):
        raise SystemExit("Unset VISPEC_RL_* overrides. This evaluator uses --checkpoint and paired timing.")
    base_model = args.base_model_path or DEFAULT_BASE_MODEL
    spec_model = args.spec_model_path or DEFAULT_SPEC_MODEL
    prompts = load_prompt_set(args.dataset, args.data_root, args.num_samples)
    sample_ids = prompts.sample_ids()
    shard_indices = range(args.shard, len(prompts), args.num_shards)
    shard_lookup = {sample_ids[i]: i for i in shard_indices}
    tuned = TUNED[args.dataset]
    budgets = {"default": DEFAULT, "default_aa": DEFAULT, "ppo": DEFAULT}
    if tuned != DEFAULT:
        budgets["tuned"] = tuned
    if args.target_only:
        budgets["target_only"] = None

    protocol = {
        "dataset": args.dataset,
        "num_samples": len(prompts),
        "num_shards": args.num_shards,
        "sample_ids_sha256": ids_digest(sample_ids),
        "base_model": base_model,
        "spec_model": spec_model,
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "budgets": {key: list(budget) if budget else None for key, budget in budgets.items()},
        "tuned_budget": list(tuned),
        "max_new_tokens": args.max_new_tokens,
        "temperature": 0.0,
        "batch_size": 1,
        "top_k": 8,
        "num_q": 2,
        "warmup": args.warmup,
        "seed": args.seed,
    }

    meta_path = str(out / "run_meta.json")
    data_path = str(out / "prompts.jsonl")
    summary_path = str(out / "summary.json")
    meta = read_json(meta_path)
    if meta is not None and (meta["protocol"] != protocol or meta.get("shard") != args.shard):
        raise SystemExit(f"{out} uses a different checkpoint or evaluation setup. Choose another --out-root.")
    rows = read_jsonl(data_path)
    if rows and meta is None:
        raise SystemExit(f"{data_path} has measurements without run metadata")
    seen = {row["sample_id"] for row in rows}
    if len(seen) != len(rows) or any(shard_lookup.get(row["sample_id"]) != row["index"] or
                                    row["runs"].keys() != budgets.keys() for row in rows):
        raise SystemExit(f"{data_path} contains duplicate or inconsistent measurements")
    todo = [i for i in shard_indices if sample_ids[i] not in seen]
    if not todo and read_json(summary_path) is not None:
        print(f"[evaluate] {args.dataset} already complete: {summary_path}", flush=True)
        return

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise SystemExit("Set CUDA_VISIBLE_DEVICES to exactly one available GPU")
    torch.set_num_threads(args.cpu_threads)
    assert_gpu_idle()
    model = load_model(base_model, spec_model, top_k=protocol["top_k"], num_q=protocol["num_q"])
    ctrl = attach_from_env(model, str(args.checkpoint))
    if not any(ctrl.trained.values()):
        raise SystemExit("The checkpoint contains no trained policy")
    meta = meta or {"protocol": protocol, "shard": args.shard, "sessions": []}
    meta["checkpoint"] = {"path": str(args.checkpoint.resolve()), "trained": ctrl.trained,
                          "depth_mode": ctrl.depth_mode, "size_mode": ctrl.size_mode,
                          "min_depth": ctrl.cfg.min_depth, "max_depth": ctrl.cfg.max_depth,
                          "size_choices": ctrl.cfg.size_choices, "use_visual": ctrl.cfg.use_visual}
    meta["sessions"].append({"environment": env_info(), "started": time.time(), "previous_prompts": len(rows),
                             "draft_dtype": str(model.spec_layer.embed_tokens.weight.dtype),
                             "policy_dtype": str(next(ctrl.depth_net.parameters()).dtype)})
    write_json(meta_path, meta)

    # A killed writer can leave a partial last line. Keep later rows independently readable.
    if os.path.exists(data_path) and os.path.getsize(data_path):
        with open(data_path, "rb+") as journal:
            journal.seek(-1, os.SEEK_END)
            if journal.read(1) != b"\n":
                journal.write(b"\n")

    eos = model.tokenizer.eos_token_id

    def generate(key, inputs, cap):
        model.spec_layer.rl_controller = ctrl if key == "ppo" else None
        budget = budgets[key]
        if budget is None:
            return run_baseline(model, inputs, max_new_tokens=cap)
        set_budget(model, *budget)
        return run_vispec(model, inputs, max_new_tokens=cap)

    start = time.monotonic()
    print(f"[evaluate] {args.dataset}: {len(rows)}/{len(shard_indices)} already measured", flush=True)
    with torch.inference_mode():
        if todo and args.warmup:
            inputs = prompts.build_inputs(todo[0], base_model)
            for _ in range(args.warmup):
                for key in budgets:
                    generate(key, inputs, min(32, args.max_new_tokens))
        for i in todo:
            sid = prompts.sample_id(i)
            inputs = prompts.build_inputs(i, base_model)
            generate("default", inputs, min(8, args.max_new_tokens))
            order = list(budgets)
            random.Random(f"{args.seed}:{args.dataset}:{sid}").shuffle(order)
            runs = {}
            for key in order:
                result = generate(key, inputs, args.max_new_tokens)
                n_out = tokens_until_eos(result["tokens"], eos)
                runs[key] = {"wall": result["wall"], "n_out": n_out,
                             "tokens": result["tokens"][:min(n_out, args.max_new_tokens + 1)]}
                if "cycles" in result:
                    runs[key].update(cycles=result["cycles"], accept=result["accept"])
            row = {"sample_id": sid, "index": i, "order": order,
                   "session": len(meta["sessions"]) - 1, "runs": runs}
            append_jsonl(data_path, row)
            rows.append(row)
            rates = " ".join(f"{key}={runs[key]['n_out'] / runs[key]['wall']:.1f}" for key in budgets)
            elapsed = (time.monotonic() - start) / 60
            print(f"[evaluate] {args.dataset} {len(rows)}/{len(shard_indices)} id={sid} {rates} tok/s ({elapsed:.1f}m)",
                  flush=True)

        # The controller synchronizes every cycle in this audit; keep it out of timed runs.
        ctrl.measure = True
        ctrl.log_cycles = True
        for i in shard_indices[:args.audit_prompts]:
            inputs = prompts.build_inputs(i, base_model)
            generate("ppo", inputs, min(64, args.max_new_tokens))

    summary = _summary(rows, "tuned" if "tuned" in budgets else "default")
    summary["policy_audit"] = {
        "prompts": min(args.audit_prompts, len(shard_indices)),
        "verified_cycles_excluding_first": len(ctrl.cycle_log),
        "depth_histogram": dict(sorted(Counter(cycle[0] for cycle in ctrl.cycle_log).items())),
        "candidate_budget_histogram": dict(sorted(Counter(cycle[1] + 1 for cycle in ctrl.cycle_log).items())),
    }
    write_json(summary_path, summary)
    print(f"[evaluate] wrote {summary_path}", flush=True)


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
