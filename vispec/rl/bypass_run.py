"""Calibrate draft bypass costs and evaluate exact bypass policies on a GPU."""

import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random

from ..motivation.data import load_prompt_set, read_manifest
from ..motivation.store import append_jsonl, read_json, read_jsonl, write_json


DATASETS = ("sqa", "docvqa")
ARMS = ("default", "confidence", "heuristic", "myopic", "sequential")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--calibration-ids", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("--calibrate", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.shard < args.num_shards:
        parser.error("--shard must be a zero-based index within --num-shards")
    if args.max_new_tokens < 1 or (args.limit is not None and args.limit < 1):
        parser.error("prompt and token limits must be positive")
    if not args.aggregate and (args.data_root is None or (args.calibration_ids is None if args.calibrate else args.checkpoint is None)):
        parser.error("Provide a data root and either calibration IDs or a policy checkpoint")
    return args


def calibration_policy():
    import time

    import torch

    from .bypass_policy import ACTIVE_BUDGET, BypassPolicy

    class CalibrationPolicy(BypassPolicy):
        def begin_episode(self, ctx_len, n_img):
            super().begin_episode(ctx_len, n_img)
            self.cycles = []
            self.current = None
            self.verified = None

        def now(self):
            torch.cuda.synchronize()
            return time.perf_counter()

        def select_skip(self):
            return self.rng.random() < 0.45

        def on_draft_start(self):
            self.started = self.now()
            self.verified = self.current
            self.current = {"context": self.context, "pending": self.pending, "previous": self.previous,
                            "first": not self.generated}
            super().on_draft_start()

        def on_draft_end(self):
            self.current.update(skip=self.skip, depth=self.depth, budget=1 if self.skip else ACTIVE_BUDGET,
                                draft_s=self.now() - self.started)

        def on_verified(self, n_tokens):
            self.current["committed"] = n_tokens
            super().on_verified(n_tokens)

        def end_cycle(self, iter_time):
            self.verified["verify_s"] = max(iter_time - self.current["draft_s"], 1e-6)
            self.cycles.append(self.verified)

    return CalibrationPolicy()


def jobs(args):
    manifests = {name: read_manifest(args.data_root, name) for name in DATASETS}
    if missing := [name for name, manifest in manifests.items() if manifest is None]:
        raise FileNotFoundError(f"Missing manifests under {args.data_root}: {', '.join(missing)}")
    prompts = {name: load_prompt_set(name, args.data_root, num_samples=len(manifest["samples"]))
               for name, manifest in manifests.items()}
    ids = read_json(str(args.calibration_ids)) if args.calibrate else {name: prompts[name].sample_ids() for name in DATASETS}
    indices = {name: {str(sid): i for i, sid in enumerate(prompts[name].sample_ids())} for name in DATASETS}
    if any(len({str(sid) for sid in ids[name]}) != len(ids[name]) for name in DATASETS):
        raise ValueError("Duplicate prompt IDs")
    # Interleave datasets before distributing prompts across workers.
    todo = [(name, str(ids[name][i])) for i in range(max(map(len, ids.values()))) for name in DATASETS if i < len(ids[name])]
    todo = todo[:args.limit]
    selected = [(name, sid, indices[name][sid]) for name, sid in todo[args.shard::args.num_shards]]
    if not selected:
        raise ValueError("A shard must include at least one prompt")
    digests = {name: hashlib.sha256(json.dumps(manifest, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
               for name, manifest in manifests.items()}
    return prompts, selected, todo, digests


def run(args, folder):
    import torch

    from ..motivation.runtime import (DEFAULT_BASE_MODEL, DEFAULT_SPEC_MODEL, assert_gpu_idle, env_info,
                                      load_model, run_vispec, set_budget, tokens_until_eos)
    from .bypass_policy import MAX_SKIP, BypassPolicy
    from .history_policy import ACTIONS, HistoryPolicy

    if any(os.environ.get(name) for name in ("VISPEC_RL_POLICY", "VISPEC_RL_DEPTH_MODE", "VISPEC_RL_SIZE_MODE", "VISPEC_RL_PROFILE")):
        raise SystemExit("Unset VISPEC_RL_* overrides before running")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise SystemExit("Select exactly one idle GPU with CUDA_VISIBLE_DEVICES")
    torch.set_num_threads(4)
    prompts, selected, todo, digests = jobs(args)
    if args.calibrate:
        policy = calibration_policy()
        checkpoint_digest = None
    else:
        checkpoint = args.checkpoint.read_bytes()
        checkpoint_digest = hashlib.sha256(checkpoint).hexdigest()
        params = json.loads(checkpoint)
        if (params["version"], params["max_skip"]) != (1, MAX_SKIP):
            raise SystemExit("Checkpoint uses a different bypass protocol")

        def controllers(audit=False):
            return {"default": None,
                    "confidence": HistoryPolicy(fixed_action=ACTIONS.index((0.1, 20)), audit=audit),
                    "heuristic": BypassPolicy(heuristic=params["heuristic"], audit=audit),
                    **{name: BypassPolicy(weights=params["policies"][name], audit=audit) for name in ("myopic", "sequential")}}

        policies = controllers()
        audited = controllers(audit=True)

    protocol = {"calibrate": args.calibrate, "num_shards": args.num_shards, "datasets": digests,
                "max_new_tokens": args.max_new_tokens, "jobs": todo, "checkpoint_sha256": checkpoint_digest,
                "base_model": DEFAULT_BASE_MODEL, "spec_model": DEFAULT_SPEC_MODEL, "batch_size": 1}
    # Normalize tuples before comparing against an existing JSON journal.
    protocol = json.loads(json.dumps(protocol))
    metadata_path, journal = folder / "meta.json", folder / "prompts.jsonl"
    meta = read_json(str(metadata_path))
    if meta and (meta["protocol"] != protocol or meta["shard"] != args.shard):
        raise ValueError("Existing shard uses a different run protocol")
    rows = read_jsonl(str(journal))
    seen = {(row["dataset"], row["sample_id"]) for row in rows}
    if len(seen) != len(rows) or not seen.issubset({(name, sid) for name, sid, _ in selected}):
        raise ValueError("Duplicate or unexpected prompt rows")
    remaining = [(name, sid, index) for name, sid, index in selected if (name, sid) not in seen]
    if not remaining:
        print(f"[bypass] shard {args.shard}: already complete", flush=True)
        return
    assert_gpu_idle()
    model = load_model(DEFAULT_BASE_MODEL, DEFAULT_SPEC_MODEL)
    meta = meta or {"protocol": protocol, "shard": args.shard, "sessions": []}
    meta["sessions"].append({"environment": env_info(), "draft_dtype": str(model.spec_layer.embed_tokens.weight.dtype)})
    write_json(str(metadata_path), meta)
    if journal.exists() and journal.stat().st_size:
        with journal.open("rb+") as file:
            file.seek(-1, os.SEEK_END)
            if file.read(1) != b"\n":
                file.write(b"\n")

    def generate(inputs, control, cap, default=False):
        model.spec_layer.rl_controller = control
        set_budget(model, 3, 30 if default else 20)
        return run_vispec(model, inputs, temperature=0.0, max_new_tokens=cap)

    eos = model.tokenizer.eos_token_id
    warmed = False
    with torch.inference_mode():
        for step, (name, sid, index) in enumerate(remaining, len(rows) + 1):
            inputs = prompts[name].build_inputs(index, DEFAULT_BASE_MODEL)
            if not warmed:
                for _ in range(2):
                    generate(inputs, None, 16, default=True)
                if not args.calibrate:
                    for arm, control in policies.items():
                        generate(inputs, control, min(16, args.max_new_tokens), arm == "default")
                warmed = True
            elif not args.calibrate:
                generate(inputs, None, 4, default=True)
            row = {"dataset": name, "sample_id": sid}
            if args.calibrate:
                policy.rng = random.Random(f"calibrate:{name}:{sid}")
                result = generate(inputs, policy, args.max_new_tokens)
                if len(policy.cycles) != result["cycles"] or any(c["skip"] and c["committed"] != 1 for c in policy.cycles):
                    raise RuntimeError("Calibration did not record every verification or a skip committed a draft token")
                row["cycles"] = policy.cycles
                note = f"{result['cycles']} cycles, {sum(c['skip'] for c in policy.cycles)} skipped"
            else:
                order = list(ARMS)
                random.Random(f"evaluate:{name}:{sid}").shuffle(order)
                measurements = {}
                for arm in order:
                    result = generate(inputs, policies[arm], args.max_new_tokens, arm == "default")
                    count = tokens_until_eos(result["tokens"], eos)
                    measurements[arm] = {"wall": result["wall"], "cycles": result["cycles"],
                                         "bypassed_cycles": getattr(policies[arm], "bypassed_cycles", 0),
                                         "raw_tokens": len(result["tokens"]),
                                         "tokens": result["tokens"][:min(count, args.max_new_tokens + 1)]}
                row.update(runs=measurements, order=order)
                row["audit"] = {}
                if step <= 4:
                    for arm in ARMS[1:]:
                        control = audited[arm]
                        result = generate(inputs, control, min(64, args.max_new_tokens))
                        if len(control.verified_cycles) != result["cycles"]:
                            raise RuntimeError("Action audit missed verification cycles")
                        row["audit"][arm] = Counter(str(depth) for depth, _, _ in control.verified_cycles)
                note = " ".join(f"{arm}={len(record['tokens']) / record['wall']:.1f}" for arm, record in measurements.items())
            append_jsonl(str(journal), row)
            print(f"[bypass] {step}/{len(selected)} {name} {sid} {note}", flush=True)


def metrics(rows):
    import numpy as np

    from ..motivation.measured import bootstrap_ratio

    walls = {arm: np.array([row["runs"][arm]["wall"] for row in rows]) for arm in ARMS}
    counts = {arm: np.array([len(row["runs"][arm]["tokens"]) for row in rows]) for arm in ARMS}
    rates = {arm: counts[arm] / walls[arm] for arm in ARMS}
    means = {arm: float(values.mean()) for arm, values in rates.items()}
    latency = {arm: float(values.mean()) for arm, values in walls.items()}
    pairs = [(arm, "confidence") for arm in ("heuristic", "myopic", "sequential")]
    pairs += [("confidence", "default"), ("sequential", "default"), ("sequential", "myopic"), ("sequential", "heuristic")]
    comparisons = {}
    for left, right in pairs:
        same = np.array([row["runs"][left]["tokens"] == row["runs"][right]["tokens"] for row in rows])
        comparisons[f"{left}_vs_{right}"] = {
            "speedup": means[left] / means[right], "speedup_ci95": list(bootstrap_ratio(rates[left], rates[right])),
            "latency_ratio": latency[left] / latency[right], "latency_ratio_ci95": list(bootstrap_ratio(walls[left], walls[right])),
            "same_output_prompts": int(same.sum()),
            "same_output_speedup": float(rates[left][same].mean() / rates[right][same].mean()) if same.any() else None,
            "same_output_speedup_ci95": list(bootstrap_ratio(rates[left][same], rates[right][same]))
            if same.any() else None,
        }
    audit = {arm: Counter() for arm in ARMS[1:]}
    for row in rows:
        for arm, depth_counts in row["audit"].items():
            audit[arm].update(depth_counts)
    return {"prompts": len(rows), "tok_s": means, "mean_latency_s": latency, "paired": comparisons,
            "total_tok_s": {arm: float(counts[arm].sum() / walls[arm].sum()) for arm in ARMS},
            "trimmed_tokens": {arm: sum(row["runs"][arm]["raw_tokens"] - len(row["runs"][arm]["tokens"]) for row in rows)
                               for arm in ARMS},
            "audit_depth_counts": audit,
            "verified_cycles": {arm: sum(row["runs"][arm]["cycles"] for row in rows) for arm in ARMS},
            "bypassed_cycles": {arm: sum(row["runs"][arm]["bypassed_cycles"] for row in rows) for arm in ARMS}}


def aggregate(args):
    root = args.out_root / ("calibration" if args.calibrate else "eval")
    batches = []
    sessions = []
    protocol = None
    for shard in range(args.num_shards):
        folder = root / f"shard-{shard}"
        meta = read_json(str(folder / "meta.json"))
        rows = read_jsonl(str(folder / "prompts.jsonl"))
        if not meta or meta["shard"] != shard or meta["protocol"]["num_shards"] != args.num_shards:
            raise ValueError(f"Missing or incompatible metadata in {folder}")
        protocol = protocol or meta["protocol"]
        if meta["protocol"] != protocol or protocol["calibrate"] != args.calibrate:
            raise ValueError(f"Incompatible protocol in {folder}")
        if [[row["dataset"], row["sample_id"]] for row in rows] != protocol["jobs"][shard::args.num_shards]:
            raise ValueError(f"Incomplete or inconsistent rows in {folder}")
        batches.extend(rows)
        sessions.extend(meta["sessions"])
    if args.calibrate:
        profile = root / "cycles.jsonl"
        tmp = profile.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as out:
            for row in batches:
                for cycle in row["cycles"]:
                    out.write(json.dumps({"dataset": row["dataset"], "sample_id": row["sample_id"], **cycle}) + "\n")
        tmp.replace(profile)
        print(f"[bypass] {len(batches)} calibration prompts, {sum(len(row['cycles']) for row in batches)} cycles in {profile}", flush=True)
    else:
        groups = {name: metrics([row for row in batches if row["dataset"] == name])
                  for name in DATASETS if any(row["dataset"] == name for row in batches)}
        write_json(str(root / "results.json"), {"protocol": protocol, "sessions": sessions,
                                                 "per_dataset": groups, "pooled": metrics(batches)})
        print(f"[bypass] aggregated {len(batches)} prompts in {root / 'results.json'}", flush=True)


def main():
    import setproctitle

    setproctitle.setproctitle("JSH")
    args = parse_args()
    if args.aggregate:
        aggregate(args)
        return
    folder = args.out_root / ("calibration" if args.calibrate else "eval") / f"shard-{args.shard}"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, folder)


if __name__ == "__main__":
    main()
