"""Training objectives of the drafter-RL gate (PREREG v2 section 4.3 with the 2026-12-01 reduced
scope: arms S2, S4, R2 and the depth pair S4d / R2d), composed from ``unroll`` (prefix pass, TTT
unroll, chunked head) and ``tree`` (deterministic / stochastic EAGLE-2 trees, S4 margins, cuts).

Per-token loss (main_mtp.py:383-407, ``compute_loss``): for a drafter feature f and the target
feature h of the next position, with the frozen head H (W [V, H]),
    ell_V(H f; p) = 10 * sum_x |softmax(H f)_x - p_x| + 0.1 * (-sum_{m=1}^{10} [s_{x_m} - log sum_{m'>=m} exp s_{x_{m'}}]),
where p = softmax(H h) is the soft label, x_1..x_10 are the top-10 tokens of p (descending) and s
the student logits at them (the reversed logcumsumexp of main_mtp). Student logits are computed in
``compute_dtype`` (bf16 under training on a GPU) and upcast; the label logits always in fp32 (TF32
on a GPU). Rows are chunked and activation-checkpointed (``unroll.checkpointed_rows``): no [R, V]
tensor survives the forward.

S2:  L_S2 = sum_{j=0}^{J-1} w_j mean_{t in R_j} ell_V(H f^j_t; p_{t+1}) / sum_j w_j,  w_j = decay^j
     (decay 0.8 registered; 1.0 = uniform), J = 8 steps (f^0..f^7, which 7x50 uses).
S4:  L_S4 = L_S2 - lambda * mean_{p in P_s} A_tilde_p      (tree.soft_margins at beta, competitors not detached)
R2:  L_R2 = L_S2 - lambda * PG_tree with the nested-cut leave-one-out estimator of v2 section 4.3:
     deterministic tree T_0 (no gradient); K sampled child/beam sets B_i (Gumbel-top-k children and
     beams at beta, built with gradient) each with its deterministic cut c_{i,0} and K' sampled
     frontier-PL cuts c_{i,m}; A_{i,m} = A-hat(B_i, c_{i,m}) - mean_{m' != m, m' in 0..K'} A-hat(B_i, c_{i,m'});
     Rbar_i = mean_{m=1..K'} A-hat(B_i, c_{i,m}); A_i = Rbar_i - (A-hat(T_0) + sum_{l != i} Rbar_l) / K;
     PG_tree = mean_p [(1/K) sum_i sg(A_i) log pi(B_i) + (1/(K K')) sum_{i,m} sg(A_{i,m}) log pi(c_{i,m} | B_i)],
     log pi(B_i) = the children + beams terms, log pi(c | B_i) = the frontier-PL cut term. No KL, no
     std scaling. E[grad PG_tree] = grad E_{pi^beta}[A-hat] (test T6).
Roots: P^e (eligible, before loop_start) and P_s (<= 64 roots in blocks of 8) come from ``tree``.

Public API
  ARMS                                   {"S2", "S4", "R2", "S4d", "R2d"} -> {"kind": s2|soft|pg, "D", "T"}
  S2_STEPS = 8
  step_weights(decay, n_steps=S2_STEPS) -> [decay**j]
  vispec_token_loss(f, h_next, W, *, student_W=None, compute_dtype=None, topk=10) -> per-row loss [R]
  vispec_loss_sum(f, h_next, W, *, student_W=None, compute_dtype=None, chunk=1024, topk=10) -> scalar
                                         (sum over rows, row-chunked and activation-checkpointed)
  s2_loss(un, full_h, W, weights, *, student_W=None, compute_dtype=None, chunk=1024, topk=10)
                                         -> (L_S2 scalar, info {"per_step": [...], "rows": [...]})
  sequence_roots(sample, sample_id, seed, epoch, max_roots=64) -> list[int]      P_s of one FeatureSample
  soft_tree_term(model, prefix, un, W, ids, roots, D, T, beta, *, top_k=8, chunk=1024, entry_chunk=None,
                 compute_dtype=None, construct_fp32=False, checkpoint_levels=True)
                                         -> (mean A_tilde over the roots [scalar, grad], info)
  nested_cut_advantages(A_det [R], rewards [R, K, 1 + n_cuts]) -> (A_set [R, K], A_cut [R, K, n_cuts], Rbar [R, K])
  tree_pg_term(model, prefix, W, ids, roots, D, T, beta, *, K=8, n_cuts=32, seed=0, top_k=8, chunk=1024,
               entry_chunk=None, compute_dtype=None, construct_fp32=False, checkpoint_levels=True)
                                         -> (PG_tree [scalar, grad], info: A_det, A_sampled, exploration_cost,
                                             advantage_share, ...)
Everything runs on the device of ``prefix`` / the inputs; nothing here initialises CUDA.
"""

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from . import tree
from .unroll import Unroll, checkpointed_rows

ARMS = {
    "S2": {"kind": "s2", "D": 3, "T": 30},
    "S4": {"kind": "soft", "D": 3, "T": 30},
    "R2": {"kind": "pg", "D": 3, "T": 30},
    "S4d": {"kind": "soft", "D": 5, "T": 40},
    "R2d": {"kind": "pg", "D": 5, "T": 40},
}
S2_STEPS = 8
L1_WEIGHT = 10.0
RANK_WEIGHT = 0.1
RANK_TOPK = 10


def step_weights(decay: float, n_steps: int = S2_STEPS) -> List[float]:
    """w_j = decay ** j for j = 0..n_steps-1 (decay 1.0 = uniform, 0.8 = the registered geometric weights)."""
    return [float(decay) ** j for j in range(int(n_steps))]


# --------------------------------------------------------------------------- ell_V
def _token_loss_chunk(f_c: torch.Tensor, h_c: torch.Tensor, W: torch.Tensor, student_W: torch.Tensor, cd, topk: int) -> torch.Tensor:
    """Per-row ell_V for one row chunk (autocast disabled; student matmul in ``cd``, labels in fp32)."""
    with torch.autocast(device_type=f_c.device.type, enabled=False):
        s = F.linear(f_c.to(cd), student_W.to(cd)).float()  # [r, V] student logits
        with torch.no_grad():
            t = F.linear(h_c.float(), W.float())  # [r, V] label logits, fp32
            p = torch.softmax(t, dim=-1)
            top = torch.topk(p, int(topk), dim=-1).indices
        q = torch.softmax(s, dim=-1)
        l1 = (q - p).abs().sum(dim=-1)
        st = s.gather(1, top)  # [r, topk] student logits at the label's top-k (descending p)
        den = torch.flip(torch.logcumsumexp(torch.flip(st, dims=[-1]), dim=-1), dims=[-1])
        ll = (st - den).sum(dim=-1)
        return L1_WEIGHT * l1 - RANK_WEIGHT * ll


def vispec_token_loss(f: torch.Tensor, h_next: torch.Tensor, W: torch.Tensor, *, student_W: Optional[torch.Tensor] = None,
                      compute_dtype=None, topk: int = RANK_TOPK) -> torch.Tensor:
    """ell_V(H f_t; softmax(H h_next_t)) per row [R] (no chunking; for tests and small inputs)."""
    sw = W if student_W is None else student_W
    cd = compute_dtype if compute_dtype is not None else sw.dtype
    return _token_loss_chunk(f, h_next, W, sw, cd, topk)


def vispec_loss_sum(f: torch.Tensor, h_next: torch.Tensor, W: torch.Tensor, *, student_W: Optional[torch.Tensor] = None,
                    compute_dtype=None, chunk: int = 1024, topk: int = RANK_TOPK) -> torch.Tensor:
    """Sum over rows of ell_V, computed in row chunks under activation checkpointing (the [r, V]
    logits of a chunk are recomputed in backward)."""
    if f.shape[0] != h_next.shape[0]:
        raise ValueError(f"f has {f.shape[0]} rows, h_next {h_next.shape[0]}")
    sw = W if student_W is None else student_W
    cd = compute_dtype if compute_dtype is not None else sw.dtype

    def fn(f_c, h_c):
        return _token_loss_chunk(f_c, h_c, W, sw, cd, topk).sum()

    return checkpointed_rows(fn, f, h_next, chunk=chunk)


def s2_loss(un: Unroll, full_h: torch.Tensor, W: torch.Tensor, weights: Sequence[float], *, student_W: Optional[torch.Tensor] = None,
            compute_dtype=None, chunk: int = 1024, topk: int = RANK_TOPK) -> Tuple[torch.Tensor, dict]:
    """L_S2 = sum_j w_j mean_{t in R_j} ell_V(H f^j_t; p_{t+1}) / sum_j w_j over the steps j < min(len(weights), un.steps).

    ``full_h`` is the sample's [1, N, H] target features (``FeatureSample.full_h``): row t of step j
    (position t = un.t_lo[j] + row) takes the label h_{t+1}. A sequence without a row (m = 1) gives 0.
    """
    n_steps = min(len(weights), un.steps)
    per_step, rows = [], []
    total = None
    wsum = 0.0
    for j in range(n_steps):
        f = un.feats[j]
        Q = int(f.shape[0])
        if Q == 0:
            continue
        lo = int(un.t_lo[j])
        h_next = full_h[0, lo + 1 : lo + 1 + Q]
        if h_next.shape[0] != Q:
            raise ValueError("full_h is shorter than the unroll expects")
        s = vispec_loss_sum(f, h_next, W, student_W=student_W, compute_dtype=compute_dtype, chunk=chunk, topk=topk)
        mean_j = s / Q
        per_step.append(float(mean_j.detach()))
        rows.append(Q)
        total = mean_j * float(weights[j]) if total is None else total + mean_j * float(weights[j])
        wsum += float(weights[j])
    if total is None:
        dev = full_h.device
        return torch.zeros((), dtype=torch.float32, device=dev), {"per_step": [], "rows": [], "weights": []}
    return total / wsum, {"per_step": per_step, "rows": rows, "weights": [float(w) for w in weights[:n_steps]]}


# --------------------------------------------------------------------------- roots
def sequence_roots(sample, sample_id, seed: int, epoch: int, max_roots: int = 64) -> List[int]:
    """P_s of v2 section 4.2 for one FeatureSample: tree.sample_roots over the eligible roots P^e."""
    return tree.sample_roots(tree.eligible_roots(sample), sample_id, seed=int(seed), epoch=int(epoch), max_roots=int(max_roots))


# --------------------------------------------------------------------------- S4
def soft_tree_term(model, prefix, un: Unroll, W: torch.Tensor, ids: torch.Tensor, roots: Sequence[int], D: int, T: int, beta: float, *,
                   top_k: int = 8, chunk: int = 1024, entry_chunk: Optional[int] = None, compute_dtype=None, construct_fp32: bool = False,
                   checkpoint_levels: bool = True) -> Tuple[torch.Tensor, dict]:
    """mean_{p in roots} A_tilde_p at ``beta`` (S4, v2 section 4.3 steps 1-4) with gradient.

    The deployed D x T trees are built with the discrete choices on detached values and the
    competitor scores / children log-probs on the graph (``build_trees(grad=True)``: the no-gradient
    build and the gradient recompute of a realised tree in one forward). With ``construct_fp32`` the
    construction runs first without gradient in fp32 / TF32 (the G0.13 fallback) and the realised
    trees are recomputed with gradient (``fixed=``). Needs ``un`` with at least D + 1 steps.
    """
    device = prefix.f0.device
    rt = torch.as_tensor(list(roots), dtype=torch.long, device=device)
    if rt.numel() == 0:
        raise ValueError("no roots")
    cd = compute_dtype if compute_dtype is not None else W.dtype
    if construct_fp32:
        det = tree.build_trees(model, prefix, W, ids, rt, D, T, top_k=top_k, grad=False, construct_fp32=True, compute_dtype=cd, chunk=chunk, entry_chunk=entry_chunk)
        tb = tree.build_trees(model, prefix, W, ids, rt, D, T, top_k=top_k, fixed=det, grad=True, compute_dtype=cd, chunk=chunk, entry_chunk=entry_chunk,
                              checkpoint_levels=checkpoint_levels)
    else:
        tb = tree.build_trees(model, prefix, W, ids, rt, D, T, top_k=top_k, grad=True, compute_dtype=cd, chunk=chunk, entry_chunk=entry_chunk,
                              checkpoint_levels=checkpoint_levels)
    A_tilde, margins = tree.soft_margins(tb, un, W, ids, float(beta), chunk=chunk, compute_dtype=cd, checkpoint=True)
    with torch.no_grad():
        cause, _ = tree.stop_causes(tb)
        counts = torch.bincount(cause, minlength=len(tree.CAUSES)).tolist()
    info = {
        "n_roots": int(rt.numel()),
        "A_det": float(tb.accept.float().mean()),
        "A_tilde": float(A_tilde.detach().float().mean()),
        "stop_causes": {c: int(v) for c, v in zip(tree.CAUSES, counts)},
    }
    return A_tilde.mean(), info


# --------------------------------------------------------------------------- R2
def nested_cut_advantages(A_det: torch.Tensor, rewards: torch.Tensor):
    """The leave-one-out advantages of v2 section 4.3 (R2) from the rewards alone (no gradient).

    A_det [R]: A-hat(T_0) per root. rewards [R, K, 1 + n_cuts]: column 0 = the deterministic cut c_{i,0}
    of set B_i, columns 1.. = its sampled cuts. Returns (A_set [R, K], A_cut [R, K, n_cuts], Rbar [R, K]).
    """
    with torch.no_grad():
        rw = rewards.float()
        R, K, M1 = rw.shape
        n_cuts = M1 - 1
        if n_cuts < 1:
            raise ValueError("at least one sampled cut per set is required")
        total = rw.sum(dim=2, keepdim=True)
        sampled = rw[:, :, 1:]
        A_cut = sampled - (total - sampled) / float(n_cuts)  # mean over the other n_cuts of the 1 + n_cuts cuts
        Rbar = sampled.mean(dim=2)  # [R, K]
        others = (A_det.float().reshape(R, 1) + Rbar.sum(dim=1, keepdim=True) - Rbar) / float(K)
        A_set = Rbar - others
    return A_set, A_cut, Rbar


def tree_pg_term(model, prefix, W: torch.Tensor, ids: torch.Tensor, roots: Sequence[int], D: int, T: int, beta: float, *, K: int = 8, n_cuts: int = 32,
                 seed: int = 0, top_k: int = 8, chunk: int = 1024, entry_chunk: Optional[int] = None, compute_dtype=None, construct_fp32: bool = False,
                 checkpoint_levels: bool = True) -> Tuple[torch.Tensor, dict]:
    """PG_tree of v2 section 4.3 (R2) over ``roots`` (mean over roots), with gradient through log pi.

    The K sampled child/beam sets of a root use the noise streams (seed, root, sample_index 0..K-1); the
    K' cuts of a set the streams of ``tree.sample_cuts`` (first_stream 1). Advantages are stop-gradient.
    ``info`` logs A-hat(T_0), the mean sampled reward (over the K K' sampled cuts; also with the
    deterministic cuts of the sets), the exploration cost 1 - mean A-hat(sampled) / mean A-hat(T_0), and
    the share of roots with any non-zero advantage.
    """
    device = prefix.f0.device
    rt = torch.as_tensor(list(roots), dtype=torch.long, device=device)
    R = int(rt.numel())
    if R == 0:
        raise ValueError("no roots")
    K, n_cuts = int(K), int(n_cuts)
    cd = compute_dtype if compute_dtype is not None else W.dtype
    det = tree.build_trees(model, prefix, W, ids, rt, D, T, top_k=top_k, grad=False, construct_fp32=construct_fp32, compute_dtype=cd, chunk=chunk, entry_chunk=entry_chunk)
    A0 = det.accept.detach().float()  # [R]
    rep = rt.repeat_interleave(K)
    sidx = torch.arange(K, device=device).repeat(R)
    sto = tree.Stochastic(float(beta), int(seed), children=True, beams=True, cut=False)
    tb = tree.build_trees(model, prefix, W, ids, rep, D, T, top_k=top_k, sample_index=sidx, stochastic=sto, grad=True, beta=float(beta), compute_dtype=cd,
                          chunk=chunk, entry_chunk=entry_chunk, checkpoint_levels=checkpoint_levels)
    logpi_set = tb.logpi_children
    if tb.logpi_beams is not None:
        logpi_set = logpi_set + tb.logpi_beams
    cuts, _, acc_cuts = tree.sample_cuts(tb, n_cuts, int(seed), float(beta))  # [R K, n_cuts, n_keep], _, [R K, n_cuts]
    lp_cuts = tree.cut_logprob(tb, cuts, float(beta))  # [R K, n_cuts] with gradient through the scores
    rewards = torch.cat((tb.accept.detach()[:, None], acc_cuts), dim=1).float().view(R, K, 1 + n_cuts)
    A_set, A_cut, Rbar = nested_cut_advantages(A0, rewards)
    pg_root = (A_set * logpi_set.view(R, K)).sum(dim=1) / K + (A_cut * lp_cuts.view(R, K, n_cuts)).sum(dim=(1, 2)) / (K * n_cuts)
    pg = pg_root.mean()
    with torch.no_grad():
        nonzero = (A_set.abs() > 1e-9).any(dim=1) | (A_cut.abs() > 1e-9).flatten(1).any(dim=1)
        a_det = float(A0.mean())
        a_sampled = float(rewards[:, :, 1:].mean())
        a_sampled_all = float(rewards.mean())
        info = {
            "n_roots": R, "K": K, "n_cuts": n_cuts,
            "A_det": a_det, "A_sampled": a_sampled, "A_sampled_with_det_cuts": a_sampled_all,
            "A_det_cut_of_sets": float(rewards[:, :, 0].mean()),
            "exploration_cost": (1.0 - a_sampled / a_det) if a_det > 0 else None,
            "advantage_share": float(nonzero.float().mean()),
            "roots_with_advantage": int(nonzero.sum()),
            "mean_abs_A_set": float(A_set.abs().mean()), "mean_abs_A_cut": float(A_cut.abs().mean()),
            "logpi_set_mean": float(logpi_set.detach().float().mean()), "logpi_cut_mean": float(lp_cuts.detach().float().mean()),
            "pg": float(pg.detach()),
        }
    return pg, info
