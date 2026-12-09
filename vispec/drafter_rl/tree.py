"""Batched multi-root EAGLE-2 tree builder with exact ``topK_genrate`` semantics, the stochastic
tree policy pi^beta of PREREG v2 section 4.3 (R2), acceptance against the trajectory, and the
soft-acceptance margins of S4 (v2 section 4.3). Nothing here touches ``cnets_ours``'s code; it
re-runs ``model.layers[0]``, ``fc``, ``img_fc`` and the frozen embedding on top of the step-0
prefix of ``unroll.prefix_pass`` (code_map.md sections 3.1 and 4; API.md section 4.5).

Deployed semantics reproduced per root p (code_map.md section 3.1): level 1 = top-8 of
log_softmax(H f^0_{p-1}); then D expansions, each forwarding the 8 beams of level i+1 at RoPE
position p+i with attention to the compressed prefix keys of positions <= p-1, the beams'
ancestors and themselves; the 8 children of every beam by top-8 of log q; cumulative scores
S = S(parent) + log q(child); the next beams = the global top-8 of the 64 level candidates; all
8 + 64 D candidates are kept in ``topK_genrate``'s flat order (8 level-1 nodes, then one block of
64 per expansion, children in top-k order under their beam, beams in selection order) and the
final tree = the top-(T-1) candidates by score, in index order. Several roots (and several noise
samples of the same root) are one batch: every query row carries its own mask row over the shared
prefix keys and the batch's expansion keys.

Public API
  TreeBatch                         one batch of trees (fields documented on the class); .slice, .capture(b),
                                    .selected_tree(b), .parents_1based()
  Stochastic(beta, seed, children=True, beams=True, cut=True)
                                    the policy pi^beta: Gumbel-top-8 children of log q / beta, Gumbel-top-8
                                    beams of S / beta per level, frontier Plackett-Luce cut; the Gumbel noise of
                                    an entry is a function of (seed, root, sample_index, stream) only, so the
                                    same seed gives common random numbers across checkpoints
  build_trees(model, prefix, head_weight, ids, roots, D, T, *, top_k=8, sample_index=None,
              stochastic=None, fixed=None, grad=False, beta=None, construct_fp32=False,
              compute_dtype=None, score_dtype=None, chunk=1024, entry_chunk=None,
              checkpoint_levels=False) -> TreeBatch
                                    grad=False: no-gradient construction (deterministic or stochastic).
                                    grad=True: the same forward under autograd; discrete choices are made on
                                    detached values, or taken from ``fixed`` (teacher-forced recompute of a
                                    realised tree: competitor scores, children log-probs, log pi, not detached).
                                    beta (or stochastic.beta) adds the three log pi terms of v2 section 4.3.
  sample_cuts(tree, n_cuts, seed, beta, first_stream=1) -> (cuts [B, n_cuts, n_keep], selected [B, n_cuts, C],
                                    accept [B, n_cuts])   frontier-PL cuts of a fixed child/beam set (no gradient)
  cut_logprob(tree, cuts, beta) -> [B, n_cuts]   log pi(cut | child/beam set), differentiable through tree.scores
  accept_length(gt, selected) -> [B]           A-hat: largest k with the level-k greedy node verified (consecutive)
  soft_margins(tree, un, head_weight, ids, beta, *, chunk, compute_dtype) -> (A_tilde [B], margins dict)
                                    S4's u / b / r margins (competitors not detached) and the soft acceptance
  head_terms(f, W, picks, *, beta=None, kth_excluding=None, exclude=None, chunk, compute_dtype, checkpoint=True)
                                    log q at picks [R, G]; Plackett-Luce denominators over V minus the earlier
                                    picks [R, G]; the k-th largest log q outside ``exclude`` [R]; row-chunked,
                                    activation-checkpointed (logits are recomputed in backward)
  stop_causes(tree) -> (cause [B] long, gap [B] float)   0 full, 1 miss, 2 beam, 3 cut, 4 end (readouts)
  entry_seed(seed, root, sample_index, stream) -> int      the noise seed rule (blake2b)
  STREAM_CHILD, STREAM_BEAM, STREAM_CUT                     noise stream bases
  deployed_capture(drafter, head, sample, dmax, *, entry_chunk=64, score_dtype="auto") -> CaptureArrays
                                    replay.py's ``--batched`` builder contract: every root p = n..N-1 of a
                                    FeatureSample, ``dmax`` expansions, every candidate kept (roots = the root
                                    tokens, node_tokens / node_scores / node_parent [m, C], gv [H])
  hash64(text) -> int               blake2b-64 of the utf-8 text (the ``hash64(prompt_id)`` of v2 section 4.2)
  eligible_roots(sample) -> LongTensor   P^e = {p in n..N-2 : not loop_mask[p]} of a FeatureSample
  sample_roots(eligible, sample_id, seed=0, epoch=0, max_roots=64, block=8) -> list[int]
                                    P_s of v2 section 4.2: all eligible roots when <= max_roots, else the roots of
                                    max_roots // block consecutive blocks drawn without replacement with
                                    numpy.random.default_rng(hash64(sample_id) ^ (1000 * seed + epoch))

Conventions: ``ids`` is the full token sequence z [N] (prompt + response); a root p needs
1 <= p <= N-1 and drafts z_{p+1}, z_{p+2}, ... (greedy nodes exist for k <= K_p = min(D+1, N-1-p)).
``prefix`` is ``unroll.prefix_pass(model, h, emb, image_mask)`` over the pairs of the same
sequence. Scores are fp32 (``score_dtype`` rounds the construction's log-probs and sums to the
deployed dtype, e.g. fp16, for G0.5-style replays). Devices follow ``prefix``.
"""

import hashlib
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint

from .unroll import MASK_MIN, Prefix, Unroll, prefix_pass

NEG_INF = float("-inf")
STREAM_CHILD = 1  # + level of the expanded node (0 = root, i = level-i beams)
STREAM_BEAM = 100  # + level of the beams being chosen (2..D)
STREAM_CUT = 200  # + cut index (0 inside build_trees; sample_cuts uses first_stream..)
CAUSES = ("full", "miss", "beam", "cut", "end")


# --------------------------------------------------------------------------- noise
def entry_seed(seed: int, root: int, sample_index: int, stream: int) -> int:
    """Noise seed of one entry and stream: blake2b over (seed, root, sample_index, stream)."""
    msg = f"{int(seed)}|{int(root)}|{int(sample_index)}|{int(stream)}".encode()
    return int.from_bytes(hashlib.blake2b(msg, digest_size=8).digest(), "little") & ((1 << 63) - 1)


def _gumbel(shape, seed: int, device) -> torch.Tensor:
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    u = torch.rand(tuple(shape), generator=gen, device=device, dtype=torch.float32).clamp_(min=1e-20)
    return -torch.log(-torch.log(u))


def _entry_gumbels(shape, seed, roots: torch.Tensor, sidx: torch.Tensor, stream: int) -> torch.Tensor:
    """Stack of per-entry Gumbel draws [B, *shape]; entry b uses entry_seed(seed, roots[b], sidx[b], stream)."""
    out = []
    for p, s in zip(roots.tolist(), sidx.tolist()):
        out.append(_gumbel(shape, entry_seed(seed, p, s, stream), roots.device))
    return torch.stack(out, 0)


@dataclass
class Stochastic:
    beta: float
    seed: int
    children: bool = True
    beams: bool = True
    cut: bool = True


# --------------------------------------------------------------------------- the batch
@dataclass
class TreeBatch:
    """One batch of B trees (entries). Flat candidate order is topK_genrate's: slots 0..k-1 are the
    level-1 nodes, slot k + k*k*i + k*s + j is child j of the level-(i+1) beam s (i = 0..D-1).

    roots [B] long            root positions p
    sample_index [B] long     noise stream index of the entry (0 for deterministic trees)
    D, T, top_k, n_cand, n_keep   budget; n_cand = k + k*k*D; n_keep = min(T-1, n_cand)
    tokens [B, n_cand] long   candidate tokens (children in pick order under their beam)
    parents [B, n_cand] long  flat index of the parent candidate, -1 for the root
    beam_cand [B, D, k] long  flat candidate index of the beams of level i+1 (the expanded nodes), in pick order
    child_logp [B, n_cand]    log q(candidate | its parent) (fp32; with gradient when built with grad)
    scores [B, n_cand]        cumulative scores S (fp32; with gradient when built with grad)
    cut [B, n_keep] long      the verified candidates in pick order (index order for the deterministic cut)
    selected [B, n_cand] bool membership of the cut
    gt [B, D+1] long          flat index of the level-k greedy node (token z_{p+k} under the level-(k-1) greedy
                              node), -1 when absent
    K [B] long                K_p = min(D+1, N-1-p)
    accept [B] long           A-hat of (tree, cut); accept_full [B]: with every candidate verified
    logpi_children / logpi_beams / logpi_cut [B]   the three terms of log pi^beta (None unless requested)
    beta                      the beta the log pi terms were computed at (None otherwise)
    """

    roots: torch.Tensor
    sample_index: torch.Tensor
    D: int
    T: int
    top_k: int
    tokens: torch.Tensor
    parents: torch.Tensor
    beam_cand: torch.Tensor
    child_logp: torch.Tensor
    scores: torch.Tensor
    cut: torch.Tensor
    selected: torch.Tensor
    gt: torch.Tensor
    K: torch.Tensor
    accept: torch.Tensor
    accept_full: torch.Tensor
    logpi_children: Optional[torch.Tensor] = None
    logpi_beams: Optional[torch.Tensor] = None
    logpi_cut: Optional[torch.Tensor] = None
    beta: Optional[float] = None
    extras: dict = field(default_factory=dict)

    @property
    def B(self) -> int:
        return int(self.roots.numel())

    @property
    def n_cand(self) -> int:
        return self.top_k + self.top_k * self.top_k * self.D

    @property
    def n_keep(self) -> int:
        return int(self.cut.shape[1])

    @property
    def levels(self) -> torch.Tensor:
        """Level (1..D+1) of every flat slot [n_cand]."""
        return candidate_levels(self.D, self.top_k, self.roots.device)

    def child_start(self) -> torch.Tensor:
        """[B, n_cand] long: flat index of the first child of every expanded candidate, -1 for leaves."""
        return _child_start(self.beam_cand, self.top_k, self.D)

    def parents_1based(self) -> torch.Tensor:
        """The trace / tiny.tree_parents convention: 0 = root, c + 1 = candidate c."""
        return self.parents + 1

    def logpi(self) -> torch.Tensor:
        """log pi^beta(tree) = children + beams + cut terms (those that were computed)."""
        parts = [t for t in (self.logpi_children, self.logpi_beams, self.logpi_cut) if t is not None]
        if not parts:
            raise ValueError("no log pi term was computed (pass beta or a Stochastic spec)")
        out = parts[0]
        for t in parts[1:]:
            out = out + t
        return out

    def slice(self, sl) -> "TreeBatch":
        """Entries sl (a slice or index tensor) as a new batch (views; gradients kept)."""
        keep = {}
        for name in ("roots", "sample_index", "tokens", "parents", "beam_cand", "child_logp", "scores", "cut", "selected", "gt", "K", "accept", "accept_full", "logpi_children", "logpi_beams", "logpi_cut"):
            t = getattr(self, name)
            keep[name] = None if t is None else t[sl]
        return replace(self, extras={}, **keep)

    def capture(self, b: int) -> dict:
        """Trace-format capture of entry b: {root, tokens [C], scores [C], parents [C] (1-based, 0 = root)}."""
        return {
            "root": int(self.roots[b]),
            "tokens": self.tokens[b].detach().cpu(),
            "scores": self.scores[b].detach().float().cpu(),
            "parents": self.parents_1based()[b].detach().cpu(),
        }

    def selected_tree(self, b: int):
        """The deployed tree of entry b: (draft tokens [n_keep] in index order, node parents [n_keep] with
        0 = root and i + 1 = the i-th selected node), as topK_genrate returns them (draft_tokens[0, 1:],
        tiny.tree_parents)."""
        sel = torch.sort(self.cut[b]).values.cpu()
        tokens = self.tokens[b].detach().cpu()[sel]
        par = self.parents[b].detach().cpu()[sel]
        node = torch.searchsorted(sel, par.clamp(min=0)) + 1
        node[par < 0] = 0
        return tokens, node


def candidate_levels(D: int, k: int, device=None) -> torch.Tensor:
    lv = [torch.full((k,), 1, dtype=torch.long, device=device)]
    for i in range(D):
        lv.append(torch.full((k * k,), i + 2, dtype=torch.long, device=device))
    return torch.cat(lv)


def _child_start(beam_cand: torch.Tensor, k: int, D: int) -> torch.Tensor:
    B = beam_cand.shape[0]
    n_cand = k + k * k * D
    cs = torch.full((B, n_cand), -1, dtype=torch.long, device=beam_cand.device)
    rows = torch.arange(B, device=beam_cand.device)[:, None].expand(B, k)
    for i in range(D):
        starts = k + k * k * i + k * torch.arange(k, device=beam_cand.device)
        cs[rows, beam_cand[:, i]] = starts[None].expand(B, k)
    return cs


def tree_cat(parts: Sequence[TreeBatch]) -> TreeBatch:
    if len(parts) == 1:
        return parts[0]
    first = parts[0]
    out = {}
    for name in ("roots", "sample_index", "tokens", "parents", "beam_cand", "child_logp", "scores", "cut", "selected", "gt", "K", "accept", "accept_full", "logpi_children", "logpi_beams", "logpi_cut"):
        ts = [getattr(p, name) for p in parts]
        out[name] = None if ts[0] is None else torch.cat(ts, 0)
    return replace(first, extras={}, **out)


# --------------------------------------------------------------------------- head helpers
def _compute_dtype(W: torch.Tensor, compute_dtype):
    return compute_dtype if compute_dtype is not None else W.dtype


def _logits(f: torch.Tensor, w: torch.Tensor, cd) -> torch.Tensor:
    """f [r, H] @ w.T in ``cd`` (w already detached and cast), upcast to fp32; autocast off."""
    with torch.autocast(device_type=f.device.type, enabled=False):
        return F.linear(f.to(cd), w).float()


@torch.no_grad()
def _choose_children(feat, W, k, *, noise=None, beta=1.0, chunk=1024, compute_dtype=None, score_dtype=None, pl_beta=None):
    """(tokens [R, k], log q at them [R, k] fp32[, PL term [R]]), no gradient. Deterministic: torch.topk of the
    log-softmax (as topK_genrate); with ``noise`` [R, V]: Gumbel-top-k of log q / beta + noise, in pick order.
    With ``pl_beta`` the Plackett-Luce log-probability of the ordered picks at that beta is returned as well."""
    R = int(feat.shape[0])
    cd = _compute_dtype(W, compute_dtype)
    w = W.detach().to(cd)
    toks = torch.empty((R, k), dtype=torch.long, device=feat.device)
    vals = torch.empty((R, k), dtype=torch.float32, device=feat.device)
    pl = torch.empty((R,), dtype=torch.float32, device=feat.device) if pl_beta is not None else None
    for s in range(0, R, max(1, int(chunk))):
        logp = torch.log_softmax(_logits(feat[s : s + chunk], w, cd), dim=-1)
        if score_dtype is not None:
            logp = logp.to(score_dtype).float()
        if noise is None:
            top = torch.topk(logp, k, dim=-1)
            idx, v = top.indices, top.values
        else:
            pert = logp / float(beta) + noise[s : s + chunk].float()
            idx = torch.topk(pert, k, dim=-1).indices
            v = logp.gather(1, idx)
        toks[s : s + chunk] = idx
        vals[s : s + chunk] = v
        if pl is not None:
            pl[s : s + chunk] = _pl_term(logp / float(pl_beta), idx)
    if pl is not None:
        return toks, vals, pl
    return toks, vals


def _head_terms_chunk(f_c, w, picks_c, excl_c, beta, kth, cd):
    with torch.autocast(device_type=f_c.device.type, enabled=False):
        logp = torch.log_softmax(_logits(f_c, w, cd), dim=-1)
        picked = logp.gather(1, picks_c)
        outs = [picked]
        if beta is not None:
            a = logp / float(beta)
            lse = []
            for m in range(int(picks_c.shape[1])):
                lse.append(torch.logsumexp(a, dim=-1))
                if m + 1 < picks_c.shape[1]:
                    a = a.scatter(1, picks_c[:, m : m + 1], NEG_INF)
            outs.append(torch.stack(lse, 1))
        if kth is not None:
            masked = logp.scatter(1, excl_c, NEG_INF) if excl_c is not None else logp
            idx = torch.topk(masked.detach(), int(kth), dim=-1).indices[:, -1:]
            outs.append(masked.gather(1, idx)[:, 0])
        return tuple(outs)


def head_terms(f, W, picks, *, beta=None, kth_excluding=None, exclude=None, chunk=1024, compute_dtype=None, checkpoint=True) -> Dict[str, torch.Tensor]:
    """Per row of f [R, H] (W [V, H], picks [R, G] long): 'logp' = log softmax(f W^T) at picks [R, G];
    with beta: 'pl_lse' [R, G], pl_lse[:, m] = log sum_{x not in picks[:, :m]} exp(logp_x / beta) (the
    Plackett-Luce denominators of Gumbel-top-k, computed by masking, stable for any beta); with
    kth_excluding = k: 'kth' [R] = the k-th largest logp over x outside exclude [R, E]. Row-chunked;
    every chunk runs under activation checkpointing (its V-wide logits are recomputed in backward)."""
    R = int(f.shape[0])
    cd = _compute_dtype(W, compute_dtype)
    w = W.detach().to(cd)
    picks = picks.long()
    if exclude is not None:
        exclude = exclude.long()
    keys = ["logp"] + (["pl_lse"] if beta is not None else []) + (["kth"] if kth_excluding is not None else [])
    parts = {k: [] for k in keys}
    if R == 0:
        G = int(picks.shape[1])
        return {"logp": f.new_zeros((0, G)), "pl_lse": f.new_zeros((0, G)), "kth": f.new_zeros((0,))}
    for s in range(0, R, max(1, int(chunk))):
        f_c = f[s : s + chunk]
        p_c = picks[s : s + chunk]
        e_c = None if exclude is None else exclude[s : s + chunk]
        if checkpoint and torch.is_grad_enabled() and f_c.requires_grad:
            outs = torch.utils.checkpoint.checkpoint(_head_terms_chunk, f_c, w, p_c, e_c, beta, kth_excluding, cd, use_reentrant=False)
        else:
            outs = _head_terms_chunk(f_c, w, p_c, e_c, beta, kth_excluding, cd)
        for k_, o in zip(keys, outs):
            parts[k_].append(o)
    return {k_: torch.cat(v, 0) for k_, v in parts.items()}


# --------------------------------------------------------------------------- masks and the layer
def _expansion_mask(pos0, roots, k, anc, block_lengths) -> torch.Tensor:
    """Additive fp32 mask [1, 1, B*k, C + sum(block_lengths) + B*k] for the beams of one expansion:
    prefix keys with pos0 <= p-1, the ancestor beam of every earlier level (anc [B, k, i] slots), itself."""
    B = int(roots.numel())
    Q = B * k
    device = roots.device
    allow = [(pos0.to(device)[None, :] <= (roots - 1)[:, None]).repeat_interleave(k, 0)]
    rows = torch.arange(Q, device=device)
    base = (torch.arange(B, device=device) * k).repeat_interleave(k)
    for l, length in enumerate(block_lengths):
        blk = torch.zeros(Q, int(length), dtype=torch.bool, device=device)
        blk[rows, base + anc[:, :, l].reshape(-1)] = True
        allow.append(blk)
    allow.append(torch.eye(Q, dtype=torch.bool, device=device))
    allow = torch.cat(allow, dim=1)
    mask = torch.zeros(allow.shape, dtype=torch.float32, device=device)
    mask.masked_fill_(~allow, MASK_MIN)
    return mask[None, None]


def _expand_fn(model, mask, pos, parent_feat, tok, g, *kv):
    half = len(kv) // 2
    keys, vals = kv[:half], kv[half:]
    e = model.embed_tokens.weight[tok]
    hidden = model.img_fc(torch.cat((parent_feat, g.expand(parent_feat.shape[0], -1).to(parent_feat.dtype)), dim=-1))
    x = model.fc(torch.cat((e.to(hidden.dtype), hidden), dim=-1))
    past = (torch.cat(keys, dim=2), torch.cat(vals, dim=2))
    out = model.layers[0](x[None], attention_mask=mask, position_ids=pos[None], past_key_value=past, use_cache=True)
    Q = int(tok.numel())
    return out[0][0], out[1][0][:, :, -Q:], out[1][1][:, :, -Q:]


def _expand(model, mask, pos, parent_feat, tok, g, keys, vals, checkpoint):
    args = (model, mask, pos, parent_feat, tok, g, *keys, *vals)
    if checkpoint and torch.is_grad_enabled():
        return torch.utils.checkpoint.checkpoint(_expand_fn, *args, use_reentrant=False)
    return _expand_fn(*args)


# --------------------------------------------------------------------------- the build
def _pl_term(a: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """sum_m [a[idx_m] - log sum_{c not in idx_<m} exp a_c] for ordered picks idx [B, m] over a [B, n]."""
    out = a.gather(1, idx[:, :1])[:, 0] - torch.logsumexp(a, dim=-1)
    cur = a
    for m in range(1, int(idx.shape[1])):
        cur = cur.scatter(1, idx[:, m - 1 : m], NEG_INF)
        out = out + a.gather(1, idx[:, m : m + 1])[:, 0] - torch.logsumexp(cur, dim=-1)
    return out


def _greedy_path(tokens, beam_cand, ids, roots, D, k):
    """gt [B, D+1] (flat index of the level-l greedy node, -1 if absent) and K [B]."""
    B = int(roots.numel())
    N = int(ids.numel())
    device = roots.device
    ids = ids.to(device)
    gt = torch.full((B, D + 1), -1, dtype=torch.long, device=device)
    K = (N - 1 - roots).clamp(min=0, max=D + 1)
    rows = torch.arange(B, device=device)
    for l in range(1, D + 2):
        has = roots + l <= N - 1
        tgt = ids[(roots + l).clamp(max=N - 1)]
        if l == 1:
            start = torch.zeros(B, dtype=torch.long, device=device)
            ok = has.clone()
        else:
            parent = gt[:, l - 2]
            ok = has & (parent >= 0)
            # the parent must be a beam of level l-1 (expansion i = l-2)
            if l - 2 < D:
                slot_hit = beam_cand[:, l - 2] == parent[:, None]
                ok = ok & slot_hit.any(dim=1)
                slot = slot_hit.long().argmax(dim=1)
                start = k + k * k * (l - 2) + k * slot
            else:
                ok = torch.zeros_like(ok)
                start = torch.zeros(B, dtype=torch.long, device=device)
        cols = start[:, None] + torch.arange(k, device=device)[None]
        cols = cols.clamp(max=tokens.shape[1] - 1)
        hit = tokens[rows[:, None], cols] == tgt[:, None]
        found = ok & hit.any(dim=1)
        j = hit.long().argmax(dim=1)
        gt[:, l - 1] = torch.where(found, start + j, torch.full_like(start, -1))
    return gt, K


def accept_length(gt: torch.Tensor, selected: torch.Tensor) -> torch.Tensor:
    """A-hat [B]: number of consecutive levels from 1 whose greedy node exists and is selected (= the largest k
    with the level-k greedy node verified, since a verified node's ancestors are verified)."""
    B = int(gt.shape[0])
    rows = torch.arange(B, device=gt.device)
    alive = torch.ones(B, dtype=torch.bool, device=gt.device)
    acc = torch.zeros(B, dtype=torch.long, device=gt.device)
    for l in range(int(gt.shape[1])):
        g = gt[:, l]
        ok = (g >= 0) & selected[rows, g.clamp(min=0)]
        alive = alive & ok
        acc = acc + alive.long()
    return acc


def _frontier_pick(scores_over_beta, child_start, n_keep, k, noise=None):
    """Sequential frontier picks: argmax over the frontier of scores_over_beta (+ noise[:, i]) at every step.
    Returns (cut [B, n_keep], frontier masks [B, n_keep, C] before each pick)."""
    B, C = scores_over_beta.shape
    device = scores_over_beta.device
    rows = torch.arange(B, device=device)
    frontier = torch.zeros(B, C, dtype=torch.bool, device=device)
    frontier[:, :k] = True
    cut = torch.empty((B, n_keep), dtype=torch.long, device=device)
    masks = torch.empty((B, n_keep, C), dtype=torch.bool, device=device)
    ar = torch.arange(k, device=device)
    for i in range(n_keep):
        masks[:, i] = frontier
        val = scores_over_beta if noise is None else scores_over_beta + noise[:, i]
        val = torch.where(frontier, val, torch.full_like(val, NEG_INF))
        pick = val.argmax(dim=1)
        cut[:, i] = pick
        frontier[rows, pick] = False
        cs = child_start[rows, pick]
        has = cs >= 0
        if bool(has.any()):
            cols = cs[has][:, None] + ar[None]
            frontier[rows[has][:, None].expand_as(cols), cols] = True
    return cut, masks


def frontier_masks(cut: torch.Tensor, child_start: torch.Tensor, k: int) -> torch.Tensor:
    """[B, n_keep, C] bool: the frontier before every pick of ``cut`` (level-1 nodes first; a picked
    expanded node's k children join)."""
    B, n_keep = cut.shape
    C = child_start.shape[1]
    device = cut.device
    rows = torch.arange(B, device=device)
    ar = torch.arange(k, device=device)
    frontier = torch.zeros(B, C, dtype=torch.bool, device=device)
    frontier[:, :k] = True
    masks = torch.empty((B, n_keep, C), dtype=torch.bool, device=device)
    for i in range(n_keep):
        masks[:, i] = frontier
        pick = cut[:, i]
        frontier[rows, pick] = False
        cs = child_start[rows, pick]
        has = cs >= 0
        if bool(has.any()):
            cols = cs[has][:, None] + ar[None]
            frontier[rows[has][:, None].expand_as(cols), cols] = True
    return masks


def _cut_logprob_from_masks(scores, cut, masks, beta):
    a = scores / float(beta)
    lse = torch.logsumexp(torch.where(masks, a[:, None, :], torch.full_like(a[:, None, :].expand_as(masks), NEG_INF)), dim=-1)
    picked = a.gather(1, cut)
    return (picked - lse).sum(dim=1)


def cut_logprob(tree: TreeBatch, cuts: torch.Tensor, beta: float) -> torch.Tensor:
    """log pi(cut | child/beam set) [B, n_cuts] for cuts [B, n_cuts, n_keep] (pick order): the frontier
    Plackett-Luce term sum_i [S(v_i)/beta - log sum_{w in F_{i-1}} exp(S(w)/beta)], differentiable through
    tree.scores."""
    cs = tree.child_start()
    out = []
    for m in range(int(cuts.shape[1])):
        c = cuts[:, m]
        masks = frontier_masks(c, cs, tree.top_k)
        out.append(_cut_logprob_from_masks(tree.scores, c, masks, beta))
    return torch.stack(out, 1)


@torch.no_grad()
def sample_cuts(tree: TreeBatch, n_cuts: int, seed: int, beta: float, first_stream: int = 1):
    """n_cuts frontier-PL cuts per entry of a fixed child/beam set, with the entry's noise streams
    STREAM_CUT + first_stream + m. Returns (cuts [B, n_cuts, n_keep], selected [B, n_cuts, C], accept [B, n_cuts])."""
    B, C = tree.scores.shape
    n_keep = tree.n_keep
    cs = tree.child_start()
    a = tree.scores.detach().float() / float(beta)
    cuts, sels, accs = [], [], []
    for m in range(int(n_cuts)):
        noise = _entry_gumbels((n_keep, C), seed, tree.roots, tree.sample_index, STREAM_CUT + first_stream + m)
        cut, _ = _frontier_pick(a, cs, n_keep, tree.top_k, noise)
        sel = torch.zeros(B, C, dtype=torch.bool, device=a.device)
        sel.scatter_(1, cut, True)
        cuts.append(cut)
        sels.append(sel)
        accs.append(accept_length(tree.gt, sel))
    return torch.stack(cuts, 1), torch.stack(sels, 1), torch.stack(accs, 1)


def _build_chunk(model, prefix, W, ids, roots, sidx, D, T, k, stochastic, fixed, grad, beta, cd, score_dtype, chunk, ckpt):
    device = prefix.f0.device
    B = int(roots.numel())
    n_cand = k + k * k * D
    n_keep = min(T - 1, n_cand)
    g = prefix.g.reshape(1, -1)
    want_pl = beta is not None
    sto_children = stochastic is not None and stochastic.children and fixed is None
    sto_beams = stochastic is not None and stochastic.beams and fixed is None
    sto_cut = stochastic is not None and stochastic.cut and fixed is None
    seed = stochastic.seed if stochastic is not None else 0
    s_beta = stochastic.beta if stochastic is not None else (beta if beta is not None else 1.0)
    rows = torch.arange(B, device=device)

    def round_sum(x, y):
        if score_dtype is not None:
            return (x.to(score_dtype) + y.to(score_dtype)).float()
        return x + y

    f_root = prefix.f0[0, roots - 1]  # [B, H]
    # ---- level 1: the root's children
    pl_nograd = s_beta if (want_pl and not grad and fixed is None) else None  # children PL term of a no-grad build
    if fixed is not None:
        tok1 = fixed.tokens[:, :k]
    elif sto_children:
        noise = _entry_gumbels((W.shape[0],), seed, roots, sidx, STREAM_CHILD + 0)  # [B, V]
        tok1, logp1, *pl1 = _choose_children(f_root, W, k, noise=noise, beta=s_beta, chunk=chunk, compute_dtype=cd, score_dtype=score_dtype, pl_beta=pl_nograd)
    else:
        tok1, logp1, *pl1 = _choose_children(f_root, W, k, chunk=chunk, compute_dtype=cd, score_dtype=score_dtype, pl_beta=pl_nograd)
    logpi_children = pl1[0] if pl_nograd is not None else None
    if grad or fixed is not None:
        # V-wide head terms are always checkpointed under grad (their logits are recomputed in backward)
        terms = head_terms(f_root, W, tok1, beta=(s_beta if want_pl else None), chunk=chunk, compute_dtype=cd, checkpoint=True)
        logp1 = terms["logp"]
        if want_pl:
            logpi_children = (logp1 / float(s_beta) - terms["pl_lse"]).sum(dim=1)
    tokens_parts = [tok1]
    logp_parts = [logp1]
    S_parts = [logp1]
    beam_S = logp1
    beam_tok = tok1
    beam_cand = torch.arange(k, device=device)[None].expand(B, k)
    parent_feat = f_root.repeat_interleave(k, 0)
    anc = torch.zeros((B, k, 0), dtype=torch.long, device=device)
    keys, vals, blocks = [prefix.k0], [prefix.v0], []
    beam_cand_all = []
    logpi_beams = None
    H = f_root.shape[1]
    for i in range(D):
        beam_cand_all.append(beam_cand)
        mask = _expansion_mask(prefix.pos0, roots, k, anc, blocks)
        pos = roots.repeat_interleave(k) + i
        feat, K_new, V_new = _expand(model, mask, pos, parent_feat, beam_tok.reshape(-1), g, keys, vals, ckpt)
        lo = k + k * k * i
        if fixed is not None:
            ctok = fixed.tokens[:, lo : lo + k * k].reshape(B * k, k)
        elif sto_children:
            noise = _entry_gumbels((k, W.shape[0]), seed, roots, sidx, STREAM_CHILD + i + 1).reshape(B * k, W.shape[0])
            ctok, clogp, *cpl = _choose_children(feat, W, k, noise=noise, beta=s_beta, chunk=chunk, compute_dtype=cd, score_dtype=score_dtype, pl_beta=pl_nograd)
        else:
            ctok, clogp, *cpl = _choose_children(feat, W, k, chunk=chunk, compute_dtype=cd, score_dtype=score_dtype, pl_beta=pl_nograd)
        if pl_nograd is not None:
            logpi_children = logpi_children + cpl[0].view(B, k).sum(dim=1)
        if grad or fixed is not None:
            terms = head_terms(feat, W, ctok, beta=(s_beta if want_pl else None), chunk=chunk, compute_dtype=cd, checkpoint=True)
            clogp = terms["logp"]
            if want_pl:
                t = (clogp / float(s_beta) - terms["pl_lse"]).sum(dim=1).view(B, k).sum(dim=1)
                logpi_children = t if logpi_children is None else logpi_children + t
        cu = round_sum(beam_S.reshape(B * k, 1), clogp).view(B, k * k)
        tokens_parts.append(ctok.view(B, k * k))
        logp_parts.append(clogp.view(B, k * k))
        S_parts.append(cu)
        if i < D - 1:
            if fixed is not None:
                idx = fixed.beam_cand[:, i + 1] - lo
            elif sto_beams:
                noise = _entry_gumbels((k * k,), seed, roots, sidx, STREAM_BEAM + i + 2)
                idx = torch.topk(cu.detach() / float(s_beta) + noise, k, dim=1).indices
            else:
                idx = torch.topk(cu.detach(), k, dim=1).indices
            if want_pl:
                t = _pl_term(cu / float(s_beta), idx)
                logpi_beams = t if logpi_beams is None else logpi_beams + t
            ps = idx // k
            beam_tok = ctok.view(B, k * k).gather(1, idx)
            beam_S = cu.gather(1, idx)
            beam_cand = lo + idx
            parent_feat = feat.view(B, k, H)[rows[:, None], ps].reshape(B * k, H)
            anc = torch.cat((anc[rows[:, None], ps], ps[:, :, None]), dim=2)
            keys.append(K_new)
            vals.append(V_new)
            blocks.append(B * k)
    tokens = torch.cat(tokens_parts, 1)
    child_logp = torch.cat(logp_parts, 1)
    scores = torch.cat(S_parts, 1)
    beam_cand_t = torch.stack(beam_cand_all, 1) if D > 0 else torch.zeros((B, 0, k), dtype=torch.long, device=device)
    parents = [torch.full((B, k), -1, dtype=torch.long, device=device)]
    for i in range(D):
        parents.append(beam_cand_all[i].repeat_interleave(k, 1))
    parents = torch.cat(parents, 1)
    # ---- the final cut
    cs = _child_start(beam_cand_t, k, D)
    logpi_cut = None
    if fixed is not None:
        cut = fixed.cut
        if want_pl:
            masks = frontier_masks(cut, cs, k)
            logpi_cut = _cut_logprob_from_masks(scores, cut, masks, s_beta)
    elif sto_cut:
        noise = _entry_gumbels((n_keep, n_cand), seed, roots, sidx, STREAM_CUT + 0)
        cut, masks = _frontier_pick(scores.detach() / float(s_beta), cs, n_keep, k, noise)
        if want_pl:
            logpi_cut = _cut_logprob_from_masks(scores, cut, masks, s_beta)
    else:
        top = torch.topk(scores.detach(), n_keep, dim=1).indices
        cut = torch.sort(top, dim=1).values
        if want_pl:
            masks = frontier_masks(cut, cs, k)
            logpi_cut = _cut_logprob_from_masks(scores, cut, masks, s_beta)
    selected = torch.zeros(B, n_cand, dtype=torch.bool, device=device)
    selected.scatter_(1, cut, True)
    gt, K = _greedy_path(tokens, beam_cand_t, ids, roots, D, k)
    accept = accept_length(gt, selected)
    accept_full = accept_length(gt, torch.ones_like(selected))
    return TreeBatch(
        roots=roots, sample_index=sidx, D=D, T=T, top_k=k, tokens=tokens, parents=parents, beam_cand=beam_cand_t,
        child_logp=child_logp, scores=scores, cut=cut, selected=selected, gt=gt, K=K, accept=accept, accept_full=accept_full,
        logpi_children=logpi_children, logpi_beams=logpi_beams, logpi_cut=logpi_cut, beta=(s_beta if want_pl else None),
    )


def build_trees(model, prefix: Prefix, head_weight: torch.Tensor, ids: torch.Tensor, roots, D: int, T: int, *, top_k: int = 8,
                sample_index=None, stochastic: Optional[Stochastic] = None, fixed: Optional[TreeBatch] = None, grad: bool = False,
                beta: Optional[float] = None, construct_fp32: bool = False, compute_dtype=None, score_dtype=None, chunk: int = 1024,
                entry_chunk: Optional[int] = None, checkpoint_levels: bool = False) -> TreeBatch:
    """Build the D x T trees of ``roots`` (positions p, 1 <= p <= N-1) on the step-0 ``prefix``.

    grad=False builds without gradient (under torch.no_grad). grad=True keeps the autograd graph: the
    discrete choices (children, beams, cut) are made on detached values, or copied from ``fixed`` (a
    batch with the same roots) so that a realised tree is re-scored with gradient. ``stochastic``
    samples the choices from pi^beta (Gumbel noise seeded per entry by (seed, root, sample_index,
    stream)); ``beta`` (default stochastic.beta) requests the log pi terms. construct_fp32 runs the
    build with autocast disabled in fp32 (TF32 on the GPU) for the G0.13 fallback. compute_dtype is
    the head matmul dtype (default head_weight.dtype); score_dtype rounds the construction's
    log-probs and cumulative sums (fp16 = as deployed). entry_chunk bounds the entries per forward;
    checkpoint_levels recomputes every expansion's layer forward in backward.
    """
    device = prefix.f0.device
    roots = torch.as_tensor(roots, dtype=torch.long, device=device).reshape(-1)
    B = int(roots.numel())
    sidx = torch.zeros(B, dtype=torch.long, device=device) if sample_index is None else torch.as_tensor(sample_index, dtype=torch.long, device=device).reshape(-1)
    if sidx.numel() != B:
        raise ValueError("sample_index must have one entry per root")
    ids = torch.as_tensor(ids).reshape(-1).long().to(device)
    N = int(ids.numel())
    if B and (int(roots.min()) < 1 or int(roots.max()) > N - 1):
        raise ValueError(f"roots must lie in [1, N-1] = [1, {N - 1}]")
    if B and int(roots.max()) + D >= int(model.layers[0].self_attn.rotary_emb.cos_cached.shape[2]):
        raise ValueError("a root's deepest level exceeds the drafter's RoPE cache")
    if fixed is not None:
        if fixed.B != B or not torch.equal(fixed.roots.to(device), roots):
            raise ValueError("fixed must hold the same roots in the same order")
        if fixed.D != D or fixed.T != T or fixed.top_k != top_k:
            raise ValueError("fixed was built at another budget")
    if beta is None and stochastic is not None:
        beta = stochastic.beta
    if B == 0:
        raise ValueError("no roots")
    cd = torch.float32 if construct_fp32 else _compute_dtype(head_weight, compute_dtype)
    step = B if entry_chunk is None else max(1, int(entry_chunk))
    parts = []
    ctx_grad = torch.enable_grad() if grad else torch.no_grad()
    ctx_ac = torch.autocast(device_type=device.type, enabled=False) if construct_fp32 else _nullcontext()
    with ctx_grad, ctx_ac:
        pfx = prefix
        if construct_fp32:
            pfx = Prefix(f0=prefix.f0.float(), k0=prefix.k0.float(), v0=prefix.v0.float(), pos0=prefix.pos0, g=prefix.g.float(), L=prefix.L)
        for s in range(0, B, step):
            sl = slice(s, s + step)
            fx = None if fixed is None else fixed.slice(sl)
            parts.append(_build_chunk(model, pfx, head_weight, ids, roots[sl], sidx[sl], int(D), int(T), int(top_k), stochastic, fx, grad, beta, cd, score_dtype, chunk, checkpoint_levels))
    return tree_cat(parts)


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


# --------------------------------------------------------------------------- S4 margins
def _kth_largest_excluding(values: torch.Tensor, exclude_mask: torch.Tensor, kth: torch.Tensor):
    """Per row: the kth[b]-th largest of values[b] over columns where exclude_mask is False (gather with
    gradient; the rank is taken on detached values). Rows whose kth exceeds the count get +inf (never a
    binding competitor) and ok = False."""
    masked = values.detach().masked_fill(exclude_mask, NEG_INF)
    count = (~exclude_mask).sum(dim=1)
    ok = (kth >= 1) & (kth <= count)
    order = torch.argsort(masked, dim=1, descending=True)
    idx = order.gather(1, (kth.clamp(min=1) - 1).clamp(max=values.shape[1] - 1)[:, None])[:, 0]
    val = values.gather(1, idx[:, None])[:, 0]
    val = torch.where(ok, val, torch.full_like(val, float("inf")))
    return val, ok


def soft_margins(tree: TreeBatch, un: Unroll, head_weight: torch.Tensor, ids: torch.Tensor, beta: float, *, chunk: int = 1024, compute_dtype=None, checkpoint: bool = True):
    """S4's margins and soft acceptance (v2 section 4.3) for the deterministic trees of ``tree`` (built with
    grad, or fixed-recomputed with grad, at the training budget D x T).

    For every entry (root p) and level k = 1..K_p: l_{p,k} and S_{p,k} come from the TTT unroll ``un``
    (row p-n of step k-1), the child-reach margin u_{p,k} = l_{p,k} - (8th-largest log q^{k-1}_{p+k-2}(x), x != z_{p+k}),
    the beam-survival margin b_{p,k} = S_{p,k} - (8th-largest S_c over the level-k candidates other than the greedy
    node) for k = 2..D, and the final-cut margin r_{p,k} = S_{p,k} - ((T-k)-th largest S_c over C_p, the candidates
    minus the greedy-path nodes). Competitors are not detached. Returns (A_tilde [B], dict(u, b, r, l, S [B, D+1]
    with NaN where undefined, K)). A_tilde_p = sum_k prod_{l<=k} sigma(u_l/beta) prod_{l=2}^{k-1} sigma(b_l/beta) sigma(r_k/beta).
    """
    device = tree.scores.device
    B, D, k, T = tree.B, tree.D, tree.top_k, tree.T
    n = un.n
    ids = torch.as_tensor(ids).reshape(-1).long().to(device)
    roots = tree.roots
    K = tree.K
    need_steps = int(K.max()) if B else 0
    if un.steps < need_steps:
        raise ValueError(f"the unroll has {un.steps} steps but the deepest root needs {need_steps} levels: unroll with J >= D")
    if int(un.n + un.m) != int(ids.numel()):
        raise ValueError("ids and the unroll describe sequences of different length")
    nan = torch.full((B, D + 1), float("nan"), dtype=torch.float32, device=device)
    u = nan.clone()
    bm = nan.clone()
    r = nan.clone()
    lpk = nan.clone()
    for lvl in range(1, D + 2):
        has = K >= lvl
        if not bool(has.any()):
            continue
        rows_b = torch.nonzero(has).reshape(-1)
        f = un.feats[lvl - 1][roots[rows_b] - n]
        tgt = ids[roots[rows_b] + lvl]
        terms = head_terms(f, head_weight, tgt[:, None], kth_excluding=k, exclude=tgt[:, None], chunk=chunk, compute_dtype=compute_dtype, checkpoint=checkpoint)
        lpk[rows_b, lvl - 1] = terms["logp"][:, 0]
        u[rows_b, lvl - 1] = terms["logp"][:, 0] - terms["kth"]
    valid = ~torch.isnan(lpk.detach())
    S = torch.where(valid, lpk, torch.zeros_like(lpk)).cumsum(dim=1)
    S = torch.where(valid, S, nan)
    rows = torch.arange(B, device=device)
    greedy_mask = torch.zeros((B, tree.n_cand), dtype=torch.bool, device=device)
    gt_ok = tree.gt >= 0
    greedy_mask[rows[:, None].expand_as(tree.gt)[gt_ok], tree.gt[gt_ok]] = True
    for lvl in range(2, D + 1):
        lo = k + k * k * (lvl - 2)
        cand = tree.scores[:, lo : lo + k * k]
        excl = greedy_mask[:, lo : lo + k * k]
        kth = torch.full((B,), k, dtype=torch.long, device=device)
        comp, _ = _kth_largest_excluding(cand, excl, kth)
        has = K >= lvl
        bm[:, lvl - 1] = torch.where(has, S[:, lvl - 1] - comp, nan[:, lvl - 1])
    for lvl in range(1, D + 2):
        has = K >= lvl
        kth = torch.full((B,), T - lvl, dtype=torch.long, device=device)
        comp, _ = _kth_largest_excluding(tree.scores, greedy_mask, kth)
        r[:, lvl - 1] = torch.where(has, S[:, lvl - 1] - comp, nan[:, lvl - 1])
    # soft acceptance
    sig = lambda x: torch.sigmoid(x / float(beta))  # noqa: E731
    one = torch.ones(B, dtype=torch.float32, device=device)
    A = torch.zeros(B, dtype=torch.float32, device=device)
    prod_u = one
    for lvl in range(1, D + 2):
        has = K >= lvl
        prod_u = prod_u * torch.where(has, sig(torch.where(has, u[:, lvl - 1], one)), one)
        prod_b = one
        for l2 in range(2, lvl):
            prod_b = prod_b * sig(torch.where(has, bm[:, l2 - 1], one))
        term = prod_u * prod_b * sig(torch.where(has, r[:, lvl - 1], one))
        A = A + torch.where(has, term, torch.zeros_like(term))
    return A, {"u": u, "b": bm, "r": r, "l": lpk, "S": S, "K": K}


# --------------------------------------------------------------------------- replay contract, root sampling
@dataclass
class CaptureArrays:
    """replay.py's Capture fields (numpy): roots int32 [m] (the root tokens z_n..z_{N-1}), node_tokens int32
    [m, C], node_scores float32 [m, C], node_parent int16 [m, C] (0 = root, c + 1 = candidate c), gv float32 [H]."""

    roots: np.ndarray
    node_tokens: np.ndarray
    node_scores: np.ndarray
    node_parent: np.ndarray
    gv: np.ndarray

    @property
    def n_trees(self) -> int:
        return int(self.node_tokens.shape[0])


def deployed_capture(drafter, head, sample, dmax: int, *, entry_chunk: int = 64, score_dtype="auto") -> CaptureArrays:
    """The batched drafter-only replay of one trajectory (replay.py ``--batched``): the deployed tree with
    ``dmax`` expansions and every candidate kept at every root p = n..N-1 of ``sample`` (a
    ``features.FeatureSample``), in topK_genrate's flat candidate order. ``drafter`` is a ``cnets_ours.Model``
    (its own dtype: fp16 as deployed on a GPU, fp32 in the CPU tests); ``head`` an nn.Linear (or its weight)
    in that dtype. One prefix pass replaces the sequential catch-up; the per-root prefix is selected by the
    mask over ``pos0``. score_dtype "auto" rounds log-probs and cumulative sums to the drafter's dtype when
    it is not fp32 (as the deployed fp16 topK_genrate does), None keeps fp32, or pass a dtype."""
    weight = drafter.embed_tokens.weight
    device, dtype = weight.device, weight.dtype
    W = head.weight if isinstance(head, torch.nn.Module) else head
    n, N = int(sample.n), int(sample.N)
    if sample.m < 1:
        raise ValueError("empty response")
    k = int(drafter.top_k)
    C = k + int(dmax) * k * k
    if score_dtype == "auto":
        sd = None if dtype == torch.float32 else dtype
    else:
        sd = score_dtype
    with torch.no_grad():
        h, emb, mask = sample.pair_frame(weight, dtype=dtype, device=device)
        prefix = prefix_pass(drafter, h, emb, mask if bool(mask.any()) else None)
        ids = sample.ids.long().to(device)
        roots = torch.arange(n, N, device=device)
        tb = build_trees(drafter, prefix, W, ids, roots, int(dmax), C + 1, top_k=k, entry_chunk=entry_chunk,
                         score_dtype=sd, compute_dtype=W.dtype)
        gv = prefix.g.detach().float().reshape(-1).cpu().numpy()
    drafter.reset()
    return CaptureArrays(
        roots=ids[n:N].cpu().numpy().astype(np.int32),
        node_tokens=tb.tokens.cpu().numpy().astype(np.int32),
        node_scores=tb.scores.float().cpu().numpy().astype(np.float32),
        node_parent=tb.parents_1based().cpu().numpy().astype(np.int16),
        gv=gv.astype(np.float32),
    )


def hash64(text) -> int:
    """blake2b 64-bit hash of the utf-8 text, little endian (v2 section 4.2's hash64(prompt_id))."""
    return int.from_bytes(hashlib.blake2b(str(text).encode("utf-8"), digest_size=8).digest(), "little")


def eligible_roots(sample) -> torch.Tensor:
    """P^e of a FeatureSample: roots p = n..N-2 whose position is before n + loop_start (``~loop_mask[p]``)."""
    n, N = int(sample.n), int(sample.N)
    P = torch.arange(n, max(N - 1, n))
    keep = ~sample.loop_mask.reshape(-1).bool().cpu()[n : N - 1]
    return P[keep]


def sample_roots(eligible, sample_id, seed: int = 0, epoch: int = 0, max_roots: int = 64, block: int = 8) -> List[int]:
    """P_s (v2 section 4.2): all eligible roots when there are at most ``max_roots``; otherwise the eligible
    roots (in order) are cut into consecutive blocks of ``block`` (the last block may be shorter) and
    ``max_roots // block`` blocks are drawn without replacement with
    ``numpy.random.default_rng(hash64(sample_id) ^ (1000 * seed + epoch))``; the chosen roots in position order."""
    el = [int(p) for p in (eligible.tolist() if torch.is_tensor(eligible) else eligible)]
    if len(el) <= int(max_roots):
        return el
    blocks = [el[i : i + int(block)] for i in range(0, len(el), int(block))]
    n_pick = int(max_roots) // int(block)
    rng = np.random.default_rng(hash64(sample_id) ^ (1000 * int(seed) + int(epoch)))
    pick = sorted(rng.choice(len(blocks), n_pick, replace=False).tolist())
    return [p for b in pick for p in blocks[b]]


# --------------------------------------------------------------------------- readouts
@torch.no_grad()
def stop_causes(tree: TreeBatch):
    """Why the greedy walk stops in every tree (design_b_selection_headroom.walk): cause [B] long
    (0 full: all D+1 levels verified; 1 miss: the greedy token is not a child of the greedy node;
    2 beam: the greedy node of the previous level was not expanded; 3 cut: the greedy node is a
    candidate but not verified; 4 end: no greedy token left) and the margin gap [B] (nats below the
    binding cutoff for beam / cut stops, NaN otherwise)."""
    B, D, k = tree.B, tree.D, tree.top_k
    device = tree.scores.device
    acc = tree.accept
    cause = torch.full((B,), 4, dtype=torch.long, device=device)
    gap = torch.full((B,), float("nan"), dtype=torch.float32, device=device)
    S = tree.scores.detach().float()
    rows = torch.arange(B, device=device)
    for b in range(B):
        a = int(acc[b])
        if a == D + 1:
            cause[b] = 0
            continue
        lvl = a + 1  # the failing level
        if lvl > int(tree.K[b]):
            cause[b] = 4
            continue
        g = int(tree.gt[b, lvl - 1])
        if g >= 0:
            cause[b] = 3
            cutoff = torch.sort(S[b], descending=True).values[tree.n_keep - 1]
            gap[b] = float(cutoff - S[b, g])
            continue
        if lvl >= 2:
            parent = int(tree.gt[b, lvl - 2])
            if parent >= 0 and lvl - 2 < D and not bool((tree.beam_cand[b, lvl - 2] == parent).any()):
                cause[b] = 2
                lo = k + k * k * (lvl - 3)
                level = S[b, lo : lo + k * k]
                cutoff = torch.sort(level, descending=True).values[k - 1]
                gap[b] = float(cutoff - S[b, parent])
                continue
        cause[b] = 1
    return cause, gap
