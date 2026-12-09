"""M2 diagnostic (PREREG v2 / v3 section 12.3; not gating): on V sequences at one checkpoint (A0),

  (1) the cosine, in parameter space, between the gradient of S4's objective mean_p A_tilde_p (beta = 0.5,
      competitors not detached) and a K-tree REINFORCE estimate of the gradient of R2's objective
      E_{pi^beta}[A-hat] (K = 256 by default), disattenuated by split halves: the K trees are split into two
      independent halves, each giving its own estimate with a leave-one-out baseline inside the half; the
      reliability of the full estimate is the Spearman-Brown value 2 rho / (1 + rho) with rho = cos(half 1,
      half 2), and cos_disatt = cos(grad A_tilde, mean of the halves) / sqrt(reliability);
  (2) R2's gradient SNR at K = 8: the K trees of every root are cut into consecutive groups of 8, each group
      gives the estimate that one R2 step would use (leave-one-out baseline inside the group), and
      SNR_8 = || mean over groups || / sqrt(mean over groups || group estimate - mean ||^2), measured on the
      whole diagnostic batch (n sequences) and scaled to a 6-sequence training step by sqrt(6 / n).

Per-root REINFORCE term: (A-hat_i - b_i) * grad log pi(T_i), where log pi is the three-term policy
log-probability of tree.build_trees (children, beams, cut) and A-hat_i its accepted length; mean over the
sampled roots P_s of a sequence (tree.sample_roots, seed 0, epoch 0), then mean over sequences, as the
training loss is reduced. Everything is flattened over the trainable parameters in named order.

Memory: one CPU fp32 accumulator per group (K / 8 + 3 vectors of the trainable size: 1.28 GB each for A0,
so about 45 GB of host memory at K = 256); --groups limits the number of groups kept for the SNR.

Public API
  flat_grad(model) -> CPU fp32 tensor of the trainable parameters' gradients (named order; zeros if None)
  M2Accumulator(n_params, n_groups)             g_soft, g_half[2], g_group[n_groups], stats
  m2_sequence(model, head_weight, sample, roots, acc, *, D, T, beta, K, group, seed, chunk, entry_chunk, compute_dtype)
  finish(acc, n_sequences) -> dict              cos_raw, rho_half, reliability, cos_disatt, snr8, norms, stats
  run_m2(model, head_weight, samples, *, D, T, beta, K, group, seed, root_seed, epoch, max_roots, groups, log) -> dict
  stratified_ids(manifest_path, n_sequences, per_task=None) -> list of sample ids (the first n / tasks per task)
  main(argv) -> int

Command line
  python -m vispec.drafter_rl.mechanism --checkpoint <dir|hub id> --base-model-path <llava path> \
      --features <V features dir> [--manifest v.json] [--n-sequences 32] [--per-task 8] --out <json> [--device cpu|cuda:0] \
      [--dtype float32] [--compute-dtype bfloat16] [--budget 3x30] [--beta 0.5] [--K 256] [--group 8] [--groups 32] \
      [--seed 20261130] [--root-seed 0] [--epoch 0] [--max-roots 64]
  python -m vispec.drafter_rl.mechanism --tiny --out <json> [--K 32]      (CPU smoke on the tiny model)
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
from vispec.drafter_rl.probe import load_samples, manifest_ids, parse_budget  # noqa: E402


def trainable(model) -> List[torch.nn.Parameter]:
    return [p for _, p in model.named_parameters() if p.requires_grad]


def flat_grad(model) -> torch.Tensor:
    parts = []
    for p in trainable(model):
        g = p.grad
        parts.append(torch.zeros(p.numel(), dtype=torch.float32) if g is None else g.detach().reshape(-1).float().cpu())
    return torch.cat(parts)


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    na, nb = float(a.norm()), float(b.norm())
    return float(torch.dot(a, b) / (na * nb)) if na > 0 and nb > 0 else float("nan")


class M2Accumulator:
    def __init__(self, n_params: int, n_groups: int):
        self.g_soft = torch.zeros(n_params)
        self.g_half = [torch.zeros(n_params), torch.zeros(n_params)]
        self.g_group = [torch.zeros(n_params) for _ in range(int(n_groups))]
        self.n_groups = int(n_groups)
        self.stats = {"sequences": 0, "roots": 0, "A_det_sum": 0.0, "A_tilde_sum": 0.0, "A_sampled_sum": 0.0, "n_sampled": 0,
                      "group_root_pairs": 0, "group_root_pairs_with_advantage": 0}


def _loo_weights(A: torch.Tensor) -> torch.Tensor:
    """A [R, J] rewards -> A - leave-one-out mean over the J trees of the same root."""
    J = int(A.shape[1])
    if J < 2:
        return torch.zeros_like(A)
    return A - (A.sum(dim=1, keepdim=True) - A) / (J - 1)


def m2_sequence(model, head_weight: torch.Tensor, sample: FeatureSample, roots: Sequence[int], acc: M2Accumulator, *, D: int, T: int, beta: float,
                K: int, group: int, seed: int, chunk: int = 1024, entry_chunk: int = 256, compute_dtype=None) -> dict:
    """Accumulate the S4 gradient and the REINFORCE estimates of one sequence (mean over its roots)."""
    weight = model.embed_tokens.weight
    device = weight.device
    roots = [int(p) for p in roots]
    if not roots:
        return {"roots": 0}
    R = len(roots)
    h, emb, mask = sample.pair_frame(weight, dtype=weight.dtype, device=device)
    ids = sample.ids.long().to(device)
    rt = torch.tensor(roots, dtype=torch.long, device=device)
    cd = compute_dtype if compute_dtype is not None else head_weight.dtype
    sto = tree.Stochastic(float(beta), int(seed))
    # ---- (1) grad of mean_p A_tilde_p (S4, beta), competitors with graph
    model.zero_grad(set_to_none=True)
    prefix = unroll.prefix_pass(model, h, emb, mask if bool(mask.any()) else None)
    un = unroll.ttt_unroll(model, prefix, emb, int(sample.n), D)
    det = tree.build_trees(model, prefix, head_weight, ids, rt, D, T, grad=True, chunk=chunk, entry_chunk=entry_chunk, compute_dtype=cd, checkpoint_levels=True)
    A_tilde, _ = tree.soft_margins(det, un, head_weight, ids, float(beta), chunk=chunk, compute_dtype=cd)
    A_tilde.mean().backward()
    acc.g_soft += flat_grad(model)
    A_det = det.accept.detach().float().cpu()
    model.zero_grad(set_to_none=True)
    del un, det, A_tilde
    # ---- (2) K sampled trees per root: rewards first (no gradient), then log pi with gradient per group
    with torch.no_grad():
        prefix_ng = unroll.prefix_pass(model, h, emb, mask if bool(mask.any()) else None)
    n_groups_total = int(K) // int(group)
    rewards = torch.zeros(R, int(K))
    fixed_trees = []
    for b in range(n_groups_total):
        rep = rt.repeat_interleave(int(group))
        sidx = (b * int(group) + torch.arange(int(group), device=device)).repeat(R)
        with torch.no_grad():
            tb = tree.build_trees(model, prefix_ng, head_weight, ids, rep, D, T, sample_index=sidx, stochastic=sto, chunk=chunk, entry_chunk=entry_chunk, compute_dtype=cd)
        rewards[:, b * group : (b + 1) * group] = tb.accept.view(R, int(group)).float().cpu()
        fixed_trees.append(tb)
    half = int(K) // 2
    w_half = torch.cat([_loo_weights(rewards[:, :half]), _loo_weights(rewards[:, half:])], dim=1)  # LOO inside each half
    for b, tb in enumerate(fixed_trees):
        w_grp = _loo_weights(rewards[:, b * group : (b + 1) * group])  # [R, group]
        h_idx = 0 if (b + 1) * group <= half else 1
        model.zero_grad(set_to_none=True)
        prefix_g = unroll.prefix_pass(model, h, emb, mask if bool(mask.any()) else None)
        fx = tree.build_trees(model, prefix_g, head_weight, ids, tb.roots, D, T, sample_index=tb.sample_index, fixed=tb, grad=True, beta=float(beta),
                              chunk=chunk, entry_chunk=entry_chunk, compute_dtype=cd, checkpoint_levels=True)
        lp = fx.logpi()  # [R * group], root-major
        wg = w_grp.reshape(-1).to(lp.device)
        wh = w_half[:, b * group : (b + 1) * group].reshape(-1).to(lp.device)
        keep_group = b < acc.n_groups
        loss_h = (wh * lp).sum() / (R * half)
        loss_h.backward(retain_graph=keep_group)
        acc.g_half[h_idx] += flat_grad(model)
        if keep_group:
            model.zero_grad(set_to_none=True)
            loss_g = (wg * lp).sum() / (R * group)
            loss_g.backward()
            acc.g_group[b] += flat_grad(model)
        model.zero_grad(set_to_none=True)
        del fx, lp, prefix_g
        # advantage share per (root, group): R2's set advantage is non-zero unless all rewards equal (deterministic tree included)
        grp = rewards[:, b * group : (b + 1) * group]
        allsame = (grp == grp[:, :1]).all(dim=1) & (grp[:, 0] == A_det)
        acc.stats["group_root_pairs"] += R
        acc.stats["group_root_pairs_with_advantage"] += int((~allsame).sum())
    model.reset()
    acc.stats["sequences"] += 1
    acc.stats["roots"] += R
    acc.stats["A_det_sum"] += float(A_det.sum())
    acc.stats["A_sampled_sum"] += float(rewards.sum())
    acc.stats["n_sampled"] += int(rewards.numel())
    return {"roots": R, "A_det": float(A_det.mean()), "A_sampled": float(rewards.mean())}


def finish(acc: M2Accumulator, n_sequences: int, scale_to_sequences: int = 6) -> dict:
    n = max(int(n_sequences), 1)
    g_soft = acc.g_soft / n
    halves = [g / n for g in acc.g_half]
    g_rf = (halves[0] + halves[1]) / 2
    groups = [g / n for g in acc.g_group]
    cos_raw = _cos(g_soft, g_rf)
    rho = _cos(halves[0], halves[1])
    rel = 2 * max(rho, 1e-6) / (1 + max(rho, 1e-6))
    cos_disatt = float(np.clip(cos_raw / np.sqrt(rel), -1.0, 1.0)) if rel > 0 else float("nan")
    G = len(groups)
    out = {"cos_raw": cos_raw, "rho_half": rho, "reliability_spearman_brown": rel, "cos_disatt": cos_disatt,
           "cos_soft_half": [_cos(g_soft, h) for h in halves], "norm_soft": float(g_soft.norm()), "norm_reinforce": float(g_rf.norm()),
           "norm_half": [float(h.norm()) for h in halves], "n_groups": G}
    if G >= 2:
        gbar = torch.stack(groups).mean(dim=0)
        dev = torch.stack([(g - gbar).norm() ** 2 for g in groups]).mean()
        sd = float(torch.sqrt(dev))
        snr = float(gbar.norm()) / sd if sd > 0 else float("nan")
        out.update({"snr8_batch": snr, "snr8_batch_sequences": int(n_sequences),
                    "snr8_scaled_to_sequences": {str(scale_to_sequences): snr * float(np.sqrt(scale_to_sequences / n))},
                    "cos_group_vs_soft_mean": float(np.mean([_cos(g, g_soft) for g in groups])),
                    "cos_group_vs_soft_sd": float(np.std([_cos(g, g_soft) for g in groups])),
                    "cos_group_vs_full_mean": float(np.mean([_cos(g, g_rf) for g in groups]))})
    st = acc.stats
    out["stats"] = {"sequences": st["sequences"], "roots": st["roots"],
                    "A_det_mean": st["A_det_sum"] / max(st["roots"], 1), "A_sampled_mean": st["A_sampled_sum"] / max(st["n_sampled"], 1),
                    "exploration_cost": (1 - (st["A_sampled_sum"] / max(st["n_sampled"], 1)) / (st["A_det_sum"] / max(st["roots"], 1))) if st["A_det_sum"] > 0 else None,
                    "advantage_share_K8": st["group_root_pairs_with_advantage"] / max(st["group_root_pairs"], 1)}
    out["reading"] = ("cos >= 0.9 with low SNR predicts KILL" if cos_disatt >= 0.9 else
                      "cos <= 0.75: the relaxation is biased (the only way R2 can win)" if cos_disatt <= 0.75 else "between 0.75 and 0.9")
    return out


def run_m2(model, head_weight: torch.Tensor, samples: Iterable[Tuple[str, FeatureSample]], *, D: int, T: int, beta: float, K: int, group: int,
           seed: int, root_seed: int = 0, epoch: int = 0, max_roots: int = 64, groups: Optional[int] = None, chunk: int = 1024, entry_chunk: int = 256,
           compute_dtype=None, log=print, meta: Optional[dict] = None) -> dict:
    n_params = sum(p.numel() for p in trainable(model))
    n_groups = int(K) // int(group) if groups is None else min(int(groups), int(K) // int(group))
    acc = M2Accumulator(n_params, n_groups)
    per_seq = []
    t0 = time.time()
    for i, (sid, sample) in enumerate(samples):
        el = tree.eligible_roots(sample)
        roots = tree.sample_roots(el, sid, seed=root_seed, epoch=epoch, max_roots=max_roots)
        t1 = time.time()
        r = m2_sequence(model, head_weight, sample, roots, acc, D=D, T=T, beta=beta, K=K, group=group, seed=seed, chunk=chunk, entry_chunk=entry_chunk, compute_dtype=compute_dtype)
        r.update({"sample_id": str(sid), "seconds": round(time.time() - t1, 2)})
        per_seq.append(r)
        if log is not None:
            log(f"[m2] {i + 1}: {sid} roots={r['roots']} A_det={r.get('A_det', float('nan')):.3f} A_sampled={r.get('A_sampled', float('nan')):.3f} ({r['seconds']:.1f}s)")
    result = finish(acc, acc.stats["sequences"])
    result["meta"] = dict(meta or {}, D=int(D), T=int(T), budget=f"{D}x{T}", beta=float(beta), K=int(K), group=int(group), groups_kept=n_groups, seed=int(seed),
                          root_seed=int(root_seed), epoch=int(epoch), max_roots=int(max_roots), n_params=int(n_params), seconds=round(time.time() - t0, 1),
                          dtype=str(model.embed_tokens.weight.dtype), compute_dtype=str(compute_dtype), device=str(model.embed_tokens.weight.device))
    result["per_sequence"] = per_seq
    return result


def stratified_ids(manifest_path: str, n_sequences: int, per_task: Optional[int] = None) -> List[str]:
    """The first ``per_task`` sample ids of every task of a manifest, in manifest order (8 per task for the
    registered 32 V sequences: V lists its 50 COCO prompts first, so the first 32 rows would all be COCO).
    ``per_task`` None = n_sequences // number of tasks (the remainder is dropped); 0 = the first n_sequences rows."""
    with open(manifest_path) as f:
        m = json.load(f)
    rows = m["samples"] if isinstance(m, dict) else m
    if per_task == 0:
        return [str(r["sample_id"]) for r in rows[: int(n_sequences)]]
    by_task: Dict[str, List[str]] = {}
    for r in rows:
        sid = str(r["sample_id"])
        task = str(r.get("task") or (sid.split(":")[0] if ":" in sid else "unknown"))
        by_task.setdefault(task, []).append(sid)
    k = int(per_task) if per_task is not None else int(n_sequences) // max(len(by_task), 1)
    out = []
    for task in by_task:  # manifest order of first appearance
        out.extend(by_task[task][:k])
    return out


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--checkpoint")
    p.add_argument("--base-model-path")
    p.add_argument("--features", help="features dir with index.jsonl (V)")
    p.add_argument("--manifest", default="", help="manifest whose sample ids select the sequences ('' = index order)")
    p.add_argument("--n-sequences", type=int, default=32)
    p.add_argument("--per-task", type=int, default=None, help="with --manifest: sequences per task (default n-sequences / tasks = 8; 0 = the first n rows)")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--dtype", default="float32", help="parameter dtype (fp32 master weights as in training)")
    p.add_argument("--compute-dtype", default="", help="head matmul dtype, e.g. bfloat16 on a GPU ('' = the head's dtype)")
    p.add_argument("--budget", default="3x30")
    p.add_argument("--beta", type=float, default=0.5)
    p.add_argument("--K", type=int, default=256)
    p.add_argument("--group", type=int, default=8)
    p.add_argument("--groups", type=int, default=None, help="number of K/group groups kept for the SNR (default all)")
    p.add_argument("--seed", type=int, default=20261130)
    p.add_argument("--root-seed", type=int, default=0)
    p.add_argument("--epoch", type=int, default=0)
    p.add_argument("--max-roots", type=int, default=64)
    p.add_argument("--chunk", type=int, default=1024)
    p.add_argument("--entry-chunk", type=int, default=256)
    p.add_argument("--tiny", action="store_true", help="CPU smoke with the tiny model and synthetic sequences")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    D, T = parse_budget(args.budget)
    cd = getattr(torch, args.compute_dtype) if args.compute_dtype else None
    if args.tiny:
        from vispec.drafter_rl.probe import _tiny_setup

        model, head_weight, samples = _tiny_setup(max(2, min(args.n_sequences, 4)))
        meta = {"checkpoint": "tiny"}
    else:
        if not (args.checkpoint and args.base_model_path and args.features):
            raise SystemExit("needs --checkpoint, --base-model-path and --features (or --tiny)")
        from vispec.drafter_rl import drafter_io

        device = torch.device(args.device)
        if device.type == "cuda":
            from vispec.drafter_rl.replay import assert_gpu_free

            assert_gpu_free(device)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        dtype = getattr(torch, args.dtype)
        model, _ = drafter_io.load_drafter(args.checkpoint, total_token=T, depth=D, top_k=8, num_q=2, device=str(device), dtype=dtype)
        model.train(False)
        head = drafter_io.load_frozen_head(args.base_model_path, device=str(device))
        head_weight = head.weight.detach().to(dtype)
        ids = stratified_ids(args.manifest, args.n_sequences, args.per_task) if args.manifest else None
        samples = load_samples(args.features, ids, device=str(device))[: args.n_sequences]
        meta = {"checkpoint": args.checkpoint, "fingerprint": drafter_io.fingerprint(model), "base_model_path": args.base_model_path,
                "sample_ids": [s for s, _ in samples], "per_task": args.per_task}
    result = run_m2(model, head_weight, samples, D=D, T=T, beta=args.beta, K=args.K, group=args.group, seed=args.seed, root_seed=args.root_seed,
                    epoch=args.epoch, max_roots=args.max_roots, groups=args.groups, chunk=args.chunk, entry_chunk=args.entry_chunk, compute_dtype=cd, meta=meta)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    print(f"[m2] cos_raw {result['cos_raw']:.3f}  rho_half {result['rho_half']:.3f}  cos_disatt {result['cos_disatt']:.3f}  "
          f"snr8 {result.get('snr8_batch', float('nan')):.3f}  advantage share {result['stats']['advantage_share_K8']:.3f}  -> {args.out}")
    return 0


if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(main())
