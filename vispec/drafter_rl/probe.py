"""Tree-pair mechanics probe (PREREG v2 section 8.3; v3 reduced "mechanics check"): on the probe
sequences, for one drafter checkpoint, the three per-root quantities

  A_det     the accepted length of the deterministic deployed tree (tree.build_trees, no noise),
  J_beta    the mean reward A-hat of the stochastic tree pi^beta over ``n_trees`` sampled trees per root
            (children, beams and cut sampled) with common random numbers: the Gumbel draws are a function of
            (seed, root position, sample index, stream) only, so every checkpoint sees the same draws,
  A_tilde   S4's soft acceptance at beta (tree.soft_margins on the TTT unroll, competitors fixed),

on the sampled roots P_s of every sequence (tree.sample_roots at root seed 0, epoch 0: fixed across
checkpoints), plus stop causes. ``compare`` turns the JSON files of A0 and of the arms into the rises
r_X(Q) = Q(X)/Q(A0) - 1 (pooled over roots, in points) and the sequence-cluster bootstrap SE of the
differences of rises that the mechanics check uses: M-R2 = r_R2(J_beta) - r_S2(J_beta) >= 1.0 point and
>= 2 SE (plus the advantage-share condition from the training logs, passed in by hand), M-S4 =
r_S4(A_tilde) - r_S2(A_tilde) >= 1.0 point and >= 2 SE. Seed variance is not estimated (one training
seed per arm); the bootstrap resamples the 64 probe sequences only.

Public API
  probe_sequence(model, head_weight, sample, roots, *, D, T, beta, n_trees, seed, chunk=1024, entry_chunk=256)
      -> dict(sample_id, n, m, roots, A_det, J_beta, A_tilde, causes, n_roots, sums)   (no gradient)
  run_probe(model, head_weight, samples, *, D, T, beta, n_trees, seed, root_seed=0, epoch=0, max_roots=64, log=print)
      -> dict(meta, per_sequence=[...], summary)   samples: iterable of (sample_id, FeatureSample)
  pooled(result, key) -> float                    sum over roots / number of roots of one quantity
  align(results) -> list of sample ids present in every result with identical roots
  arm_base(name), arm_step(name), resolve_arm(arms, base)   "R2@2000" -> "R2" / 2000; the entry of an arm at its largest step
  quantities(a0, arms, ids=None) -> dict          gate.py's {key: {"A0" | "<arm>@<step>": {"sum": [...], "n_roots": [...]}}}
  bootstrap_rises(a0, arms, key, pairs, n_boot=2000, seed=20261130) -> dict  (rises in points, SE, z)
  mechanics(a0, arms, *, n_boot=2000, seed=20261130, advantage_share=None) -> dict
      (M-R2, M-S4, every rise, plus the "quantities" / "advantage_share_first_100" block gate.py --mechanics reads)
  load_samples(features_dir, sample_ids=None, device="cpu") -> list of (sample_id, FeatureSample)
  main(argv) -> int

Command line
  python -m vispec.drafter_rl.probe run --checkpoint <dir|hub id> --base-model-path <llava path> \
      --features <dir with index.jsonl> [--manifest vispec_data/drafter_rl/data/manifests/probe.json] \
      --out <json> [--label S2@2000] [--device cpu|cuda:0] [--dtype float16] [--budget 3x30] [--beta 0.5] \
      [--n-trees 16] [--seed 20261130] [--root-seed 0] [--epoch 0] [--max-roots 64] [--limit N]
  python -m vispec.drafter_rl.probe compare --a0 <json> --arm S2=<json> --arm S4=<json> --arm R2=<json> \
      --out <json> [--n-boot 2000] [--boot-seed 20261130] [--advantage-share R2=0.31]
      (an arm name without "@<step>" takes the step stored in the file's meta by train.py's probe hook; the output
      is accepted by `gate.py run --mechanics`; `assemble_gate_inputs.py mechanics` builds it from run directories)
  python -m vispec.drafter_rl.probe run --tiny --out <json>        (CPU smoke: tiny model, synthetic sequences)
Importing this module never imports setproctitle; the title is set in the __main__ guard only.
"""

import argparse
import json
import os
import sys
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from vispec.drafter_rl import tree, unroll  # noqa: E402
from vispec.drafter_rl.features import FeatureSample  # noqa: E402

KEYS = ("A_det", "J_beta", "A_tilde")
DEFAULT_PAIRS = (("J_beta", "R2", "S2", "M-R2"), ("A_tilde", "S4", "S2", "M-S4"))
DEFAULT_MANIFEST = os.path.join(_REPO_ROOT, "vispec_data", "drafter_rl", "data", "manifests", "probe.json")


def parse_budget(text: str) -> Tuple[int, int]:
    d, t = str(text).lower().split("x")
    return int(d), int(t)


# --------------------------------------------------------------------------- one sequence
@torch.no_grad()
def probe_sequence(model, head_weight: torch.Tensor, sample: FeatureSample, roots: Sequence[int], *, D: int, T: int, beta: float,
                   n_trees: int, seed: int, chunk: int = 1024, entry_chunk: int = 256) -> dict:
    """A_det, J_beta and A_tilde at the given roots of one sequence (no gradient; the drafter's own dtype)."""
    weight = model.embed_tokens.weight
    device, dtype = weight.device, weight.dtype
    roots = [int(p) for p in roots]
    out = {"sample_id": sample.meta.get("sample_id"), "n": int(sample.n), "m": int(sample.m), "roots": roots, "n_roots": len(roots)}
    if not roots:
        out.update({"A_det": [], "J_beta": [], "A_tilde": [], "causes": [], "sums": {k: 0.0 for k in KEYS}})
        return out
    h, emb, mask = sample.pair_frame(weight, dtype=dtype, device=device)
    ids = sample.ids.long().to(device)
    prefix = unroll.prefix_pass(model, h, emb, mask if bool(mask.any()) else None)
    rt = torch.tensor(roots, dtype=torch.long, device=device)
    # the deterministic tree is "the deployed fp16 tree" (v3 section 8.3): log q and the cumulative sums are rounded
    # to the drafter's dtype as replay.batched_capture / tree.deployed_capture do (nothing to round in fp32)
    score_dtype = None if dtype == torch.float32 else dtype
    det = tree.build_trees(model, prefix, head_weight, ids, rt, D, T, chunk=chunk, entry_chunk=entry_chunk, compute_dtype=head_weight.dtype,
                           score_dtype=score_dtype)
    cause, _ = tree.stop_causes(det)
    R = len(roots)
    rep = rt.repeat_interleave(int(n_trees))
    sidx = torch.arange(int(n_trees), device=device).repeat(R)
    sto = tree.build_trees(model, prefix, head_weight, ids, rep, D, T, sample_index=sidx, stochastic=tree.Stochastic(float(beta), int(seed)),
                           chunk=chunk, entry_chunk=entry_chunk, compute_dtype=head_weight.dtype)
    J = sto.accept.view(R, int(n_trees)).float().mean(dim=1)
    un = unroll.ttt_unroll(model, prefix, emb, int(sample.n), D)
    A_tilde, _ = tree.soft_margins(det, un, head_weight, ids, float(beta), chunk=chunk, compute_dtype=head_weight.dtype, checkpoint=False)
    model.reset()
    a_det = det.accept.float().cpu()
    out.update({
        "A_det": a_det.tolist(), "J_beta": J.cpu().tolist(), "A_tilde": A_tilde.float().cpu().tolist(),
        "causes": cause.cpu().tolist(),
        "sums": {"A_det": float(a_det.sum()), "J_beta": float(J.sum()), "A_tilde": float(A_tilde.float().sum())},
    })
    return out


def run_probe(model, head_weight: torch.Tensor, samples: Iterable[Tuple[str, FeatureSample]], *, D: int, T: int, beta: float, n_trees: int,
              seed: int, root_seed: int = 0, epoch: int = 0, max_roots: int = 64, chunk: int = 1024, entry_chunk: int = 256,
              log=print, meta: Optional[dict] = None) -> dict:
    """The probe over several sequences; P_s per sequence = tree.sample_roots(eligible, sample_id, root_seed, epoch, max_roots)."""
    per_seq = []
    t0 = time.time()
    for i, (sid, sample) in enumerate(samples):
        el = tree.eligible_roots(sample)
        roots = tree.sample_roots(el, sid, seed=root_seed, epoch=epoch, max_roots=max_roots)
        t1 = time.time()
        res = probe_sequence(model, head_weight, sample, roots, D=D, T=T, beta=beta, n_trees=n_trees, seed=seed, chunk=chunk, entry_chunk=entry_chunk)
        res["sample_id"] = str(sid)
        res["n_eligible"] = int(el.numel())
        res["seconds"] = round(time.time() - t1, 3)
        per_seq.append(res)
        if log is not None:
            log(f"[probe] {i + 1}: {sid} n={sample.n} m={sample.m} roots={len(roots)}/{int(el.numel())} "
                f"A_det={np.mean(res['A_det']) if roots else float('nan'):.3f} J={np.mean(res['J_beta']) if roots else float('nan'):.3f} "
                f"A~={np.mean(res['A_tilde']) if roots else float('nan'):.3f} ({res['seconds']:.1f}s)")
    result = {
        "meta": dict(meta or {}, D=int(D), T=int(T), budget=f"{D}x{T}", beta=float(beta), n_trees=int(n_trees), seed=int(seed),
                     root_seed=int(root_seed), epoch=int(epoch), max_roots=int(max_roots), n_sequences=len(per_seq),
                     n_roots=int(sum(r["n_roots"] for r in per_seq)), seconds=round(time.time() - t0, 1),
                     dtype=str(model.embed_tokens.weight.dtype), device=str(model.embed_tokens.weight.device)),
        "per_sequence": per_seq,
    }
    result["summary"] = summary(result)
    return result


def pooled(result: dict, key: str, ids: Optional[Sequence[str]] = None) -> float:
    rows = result["per_sequence"] if ids is None else [r for r in result["per_sequence"] if r["sample_id"] in set(ids)]
    n = sum(r["n_roots"] for r in rows)
    return float(sum(r["sums"][key] for r in rows) / n) if n else float("nan")


def summary(result: dict) -> dict:
    rows = result["per_sequence"]
    n = sum(r["n_roots"] for r in rows)
    causes = np.zeros(len(tree.CAUSES), dtype=np.int64)
    for r in rows:
        causes += np.bincount(np.asarray(r["causes"], dtype=np.int64), minlength=len(tree.CAUSES)) if r["causes"] else 0
    out = {k: pooled(result, k) for k in KEYS}
    out.update({"n_sequences": len(rows), "n_roots": int(n), "sequences_without_roots": int(sum(1 for r in rows if r["n_roots"] == 0)),
                "stop_causes": {c: int(v) for c, v in zip(tree.CAUSES, causes.tolist())},
                "stop_shares": {c: (round(float(v) / n, 4) if n else None) for c, v in zip(tree.CAUSES, causes.tolist())},
                "exploration_cost": (1.0 - out["J_beta"] / out["A_det"]) if n and out["A_det"] > 0 else None})
    return out


# --------------------------------------------------------------------------- comparison across checkpoints
def align(results: Sequence[dict]) -> List[str]:
    """Sample ids present in every result, with identical sampled roots (sorted)."""
    tables = [{r["sample_id"]: r for r in res["per_sequence"]} for res in results]
    ids = sorted(set.intersection(*[set(t) for t in tables]))
    out = []
    for sid in ids:
        roots = [tuple(t[sid]["roots"]) for t in tables]
        if all(r == roots[0] for r in roots):
            out.append(sid)
        else:
            raise ValueError(f"{sid}: the sampled roots differ between results (P_s must be fixed across checkpoints)")
    return out


def _per_seq_arrays(result: dict, ids: Sequence[str], key: str):
    table = {r["sample_id"]: r for r in result["per_sequence"]}
    s = np.array([table[i]["sums"][key] for i in ids], dtype=np.float64)
    n = np.array([table[i]["n_roots"] for i in ids], dtype=np.float64)
    return s, n


def bootstrap_rises(a0: dict, arms: Dict[str, dict], key: str, pairs: Sequence[Tuple[str, str]], n_boot: int = 2000, seed: int = 20261130) -> dict:
    """Rises r_X = pooled_X / pooled_A0 - 1 (points) for every arm and the differences r_X - r_Y of ``pairs``,
    with the paired sequence-cluster bootstrap SE (resampling sequences with replacement; the same draw for
    A0 and every arm)."""
    ids = align([a0] + list(arms.values()))
    if not ids:
        raise ValueError("no sequence is shared by all results")
    s0, n0 = _per_seq_arrays(a0, ids, key)
    arrs = {name: _per_seq_arrays(res, ids, key)[0] for name, res in arms.items()}
    base = s0.sum() / n0.sum()
    rise = {name: 100.0 * (s.sum() / n0.sum() / base - 1.0) for name, s in arrs.items()}
    rng = np.random.default_rng(int(seed))
    m = len(ids)
    idx = rng.integers(0, m, size=(int(n_boot), m))
    nb = n0[idx].sum(axis=1)
    b0 = s0[idx].sum(axis=1) / nb
    rb = {name: 100.0 * (s[idx].sum(axis=1) / nb / b0 - 1.0) for name, s in arrs.items()}
    out = {"key": key, "n_sequences": m, "n_roots": int(n0.sum()), "A0": float(base), "pooled": {name: float(s.sum() / n0.sum()) for name, s in arrs.items()},
           "rise_points": {name: float(v) for name, v in rise.items()},
           "rise_se_points": {name: float(np.std(v, ddof=1)) for name, v in rb.items()}, "pairs": {}}
    for x, y in pairs:
        if x in arms and y in arms:
            d = rise[x] - rise[y]
            db = rb[x] - rb[y]
            se = float(np.std(db, ddof=1))
            out["pairs"][f"{x}-{y}"] = {"diff_points": float(d), "se_points": se, "z": (float(d / se) if se > 0 else None),
                                        "ci95": [float(np.quantile(db, 0.025)), float(np.quantile(db, 0.975))]}
    return out


def arm_base(name: str) -> str:
    """``R2@2000`` -> ``R2`` (the arm name without the checkpoint step)."""
    return str(name).split("@", 1)[0]


def arm_step(name: str) -> Optional[int]:
    """``R2@2000`` -> 2000; None when the name carries no step."""
    parts = str(name).split("@", 1)
    return int(parts[1]) if len(parts) == 2 and parts[1].strip().lstrip("-").isdigit() else None


def resolve_arm(arms: Dict[str, dict], base: str) -> Optional[str]:
    """The key of ``arms`` for arm ``base``: the bare name, else the ``base@step`` entry with the largest step."""
    if base in arms:
        return base
    cands = [k for k in arms if arm_base(k) == base]
    if not cands:
        return None
    return max(cands, key=lambda k: (arm_step(k) if arm_step(k) is not None else -1))


def quantities(a0: dict, arms: Dict[str, dict], ids: Optional[Sequence[str]] = None) -> dict:
    """gate.py's ``quantities`` schema: {key: {"A0": {"sum": [per sequence], "n_roots": [per sequence]}, "<arm>": {...}}}
    over the sequences shared by every result (identical roots)."""
    ids = list(ids) if ids is not None else align([a0] + list(arms.values()))
    out = {}
    for key in KEYS:
        s0, n0 = _per_seq_arrays(a0, ids, key)
        out[key] = {"A0": {"sum": s0.tolist(), "n_roots": n0.astype(int).tolist()}}
        for name, res in arms.items():
            s, n = _per_seq_arrays(res, ids, key)
            out[key][name] = {"sum": s.tolist(), "n_roots": n.astype(int).tolist()}
    return out


def mechanics(a0: dict, arms: Dict[str, dict], *, n_boot: int = 2000, seed: int = 20261130, advantage_share: Optional[Dict[str, float]] = None,
              min_points: float = 1.0, min_z: float = 2.0, min_advantage_share: float = 0.15) -> dict:
    """The mechanics check: every rise with SE, the registered pairs, the M-R2 / M-S4 verdicts, and the per-sequence
    ``quantities`` block that gate.py reads (plus ``advantage_share_first_100``). Arm names may carry the checkpoint
    step (``R2@2000``); the registered pairs then use each arm's largest step."""
    pairs = [(x, y) for _, x, y, _ in DEFAULT_PAIRS] + [(x, y) for x in arms for y in arms if x != y and (x, y) not in [(p[1], p[2]) for p in DEFAULT_PAIRS]]
    pairs = [(resolve_arm(arms, x) or x, resolve_arm(arms, y) or y) for x, y in pairs]
    pairs = list(dict.fromkeys(pairs))
    by_key = {key: bootstrap_rises(a0, arms, key, pairs, n_boot=n_boot, seed=seed) for key in KEYS}
    ids = align([a0] + list(arms.values()))
    verdicts = {}
    for key, xb, yb, label in DEFAULT_PAIRS:
        x, y = resolve_arm(arms, xb), resolve_arm(arms, yb)
        pair = by_key[key]["pairs"].get(f"{x}-{y}") if x and y else None
        if pair is None:
            verdicts[label] = {"status": "NOT RUN", "reason": f"arm {xb} or {yb} missing"}
            continue
        ok_points = pair["diff_points"] >= min_points
        ok_z = pair["z"] is not None and pair["z"] >= min_z
        v = {"key": key, "pair": f"{x}-{y}", "diff_points": pair["diff_points"], "se_points": pair["se_points"], "z": pair["z"],
             "rise_x_points": by_key[key]["rise_points"][x], "rise_y_points": by_key[key]["rise_points"][y],
             "min_points": min_points, "min_z": min_z, "points_ok": bool(ok_points), "z_ok": bool(ok_z)}
        if label == "M-R2":
            share = None if advantage_share is None else (advantage_share.get(x) if x in advantage_share else advantage_share.get(xb))
            v["advantage_share"] = share
            v["advantage_share_ok"] = None if share is None else bool(share >= min_advantage_share)
            if share is None:
                v["status"] = "PASS (advantage share not provided)" if ok_points and ok_z else "FAIL"
            else:
                v["status"] = "PASS" if ok_points and ok_z and share >= min_advantage_share else "FAIL"
        else:
            v["status"] = "PASS" if ok_points and ok_z else "FAIL"
        verdicts[label] = v
    shares = {arm_base(k): float(v) for k, v in (advantage_share or {}).items()}
    return {"n_boot": int(n_boot), "boot_seed": int(seed), "seed": int(seed), "cluster": "probe sequence",
            "seed_variance": "not estimated (one training seed per arm)", "sequence_ids": ids,
            "quantities": quantities(a0, arms, ids), "advantage_share_first_100": shares,
            "by_key": by_key, "verdicts": verdicts}


# --------------------------------------------------------------------------- loading
def read_index(features_dir: str) -> List[dict]:
    rows, seen = [], set()
    with open(os.path.join(features_dir, "index.jsonl")) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row["sample_id"] in seen:
                continue
            seen.add(row["sample_id"])
            rows.append(row)
    return rows


def load_samples(features_dir: str, sample_ids: Optional[Sequence[str]] = None, device="cpu") -> List[Tuple[str, FeatureSample]]:
    """(sample_id, FeatureSample) for the ids (default: every row of index.jsonl, in file order)."""
    rows = read_index(features_dir)
    table = {r["sample_id"]: r for r in rows}
    if sample_ids is None:
        sample_ids = [r["sample_id"] for r in rows]
    missing = [s for s in sample_ids if s not in table]
    if missing:
        raise FileNotFoundError(f"{len(missing)} probe ids have no features in {features_dir}: {missing[:5]}")
    out = []
    for sid in sample_ids:
        out.append((sid, FeatureSample.load(os.path.join(features_dir, table[sid]["file"]), device=str(device))))
    return out


def manifest_ids(path: str) -> List[str]:
    with open(path) as f:
        m = json.load(f)
    return [s["sample_id"] for s in m["samples"]]


def _tiny_setup(n_sequences: int = 4):
    """CPU smoke fixtures: the tiny model and synthetic sequences (tests.drafter_rl.common)."""
    from tests.drafter_rl import common

    model = common.tiny_model(0)
    layer, head = model.spec_layer, model.base_model.lm_head
    samples = []
    for i in range(int(n_sequences)):
        seq = common.make_sequence(model, prompt_seed=i, prompt_len=20 + i, n_new=30 + 3 * i, image_span=(5, 12) if i % 2 == 0 else None)
        seq.sample.meta["sample_id"] = f"tiny-{i}"
        samples.append((f"tiny-{i}", seq.sample))
    return layer, head.weight.detach(), samples


def _load_model(args, D, T):
    from vispec.drafter_rl import drafter_io

    dtype = getattr(torch, args.dtype)
    device = torch.device(args.device)
    if device.type == "cuda":
        from vispec.drafter_rl.replay import assert_gpu_free

        assert_gpu_free(device)
    model, cfg = drafter_io.load_drafter(args.checkpoint, total_token=T, depth=D, top_k=8, num_q=2, device=str(device), dtype=dtype)
    head = drafter_io.load_frozen_head(args.base_model_path, device=str(device))
    head_weight = head.weight.detach().to(dtype)
    meta = {"checkpoint": args.checkpoint, "fingerprint": drafter_io.fingerprint(model), "base_model_path": args.base_model_path}
    return model, head_weight, meta


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="compute A_det, J_beta, A_tilde for one checkpoint")
    r.add_argument("--checkpoint", help="drafter dir or Hub id (drafter_io.load_drafter)")
    r.add_argument("--base-model-path", help="LLaVA path (frozen lm_head)")
    r.add_argument("--features", help="features dir with index.jsonl (the probe's Train sequences)")
    r.add_argument("--manifest", default=DEFAULT_MANIFEST, help="probe manifest (sample ids); '' = every sequence of --features")
    r.add_argument("--out", required=True)
    r.add_argument("--label", default="", help="e.g. S2@2000 (stored in meta)")
    r.add_argument("--device", default="cpu")
    r.add_argument("--dtype", default="float16", help="float16 (as deployed) | float32 | bfloat16")
    r.add_argument("--budget", default="3x30")
    r.add_argument("--beta", type=float, default=0.5)
    r.add_argument("--n-trees", type=int, default=16)
    r.add_argument("--seed", type=int, default=20261130, help="Gumbel seed (common random numbers across checkpoints)")
    r.add_argument("--root-seed", type=int, default=0)
    r.add_argument("--epoch", type=int, default=0)
    r.add_argument("--max-roots", type=int, default=64)
    r.add_argument("--chunk", type=int, default=1024)
    r.add_argument("--entry-chunk", type=int, default=256)
    r.add_argument("--limit", type=int, default=None)
    r.add_argument("--tiny", action="store_true", help="CPU smoke with the tiny model and synthetic sequences")
    r.add_argument("--tiny-perturb", type=float, default=0.0, help="tiny: scale of a seeded perturbation of fc.weight (a fake 'trained' checkpoint)")
    c = sub.add_parser("compare", help="rises and the mechanics check from run outputs")
    c.add_argument("--a0", required=True)
    c.add_argument("--arm", action="append", default=[], help="NAME=path.json (repeat)")
    c.add_argument("--out", required=True)
    c.add_argument("--n-boot", type=int, default=2000)
    c.add_argument("--boot-seed", type=int, default=20261130)
    c.add_argument("--advantage-share", action="append", default=[], help="NAME=share (from the training log, e.g. R2=0.31)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.cmd == "run":
        D, T = parse_budget(args.budget)
        if args.tiny:
            model, head_weight, samples = _tiny_setup()
            if args.tiny_perturb:
                g = torch.Generator().manual_seed(1)
                with torch.no_grad():
                    model.fc.weight.add_(args.tiny_perturb * torch.randn(model.fc.weight.shape, generator=g))
            meta = {"checkpoint": "tiny", "tiny_perturb": args.tiny_perturb}
        else:
            if not (args.checkpoint and args.base_model_path and args.features):
                raise SystemExit("run needs --checkpoint, --base-model-path and --features (or --tiny)")
            model, head_weight, meta = _load_model(args, D, T)
            ids = manifest_ids(args.manifest) if args.manifest else None
            samples = load_samples(args.features, ids, device=args.device)
        if args.limit:
            samples = samples[: args.limit]
        meta["label"] = args.label
        result = run_probe(model, head_weight, samples, D=D, T=T, beta=args.beta, n_trees=args.n_trees, seed=args.seed, root_seed=args.root_seed,
                           epoch=args.epoch, max_roots=args.max_roots, chunk=args.chunk, entry_chunk=args.entry_chunk, meta=meta)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(result, f, indent=1)
        s = result["summary"]
        print(f"[probe] {args.label or args.checkpoint}: {s['n_sequences']} sequences, {s['n_roots']} roots: "
              f"A_det {s['A_det']:.4f}  J_beta {s['J_beta']:.4f}  A_tilde {s['A_tilde']:.4f}  -> {args.out}")
        return 0
    arms = {}
    for spec in args.arm:
        name, path = spec.split("=", 1)
        with open(path) as f:
            res = json.load(f)
        # gate.py keys the quantities by <arm>@<step>: a bare name takes the step recorded by train.py's probe hook
        step = (res.get("meta") or {}).get("step")
        if "@" not in name and step is not None:
            name = f"{name}@{int(step)}"
        arms[name] = res
    with open(args.a0) as f:
        a0 = json.load(f)
    shares = {}
    for spec in args.advantage_share:
        name, val = spec.split("=", 1)
        shares[name] = float(val)
    out = mechanics(a0, arms, n_boot=args.n_boot, seed=args.boot_seed, advantage_share=shares or None)
    out["inputs"] = {"a0": args.a0, "arms": dict(s.split("=", 1) for s in args.arm)}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    for label, v in out["verdicts"].items():
        if "diff_points" in v:
            print(f"[mechanics] {label}: {v['pair']} on {v['key']}: {v['diff_points']:+.2f} points, SE {v['se_points']:.2f}, z {v['z'] if v['z'] is None else round(v['z'], 2)} -> {v['status']}")
        else:
            print(f"[mechanics] {label}: {v['status']} ({v.get('reason', '')})")
    return 0


if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(main())
