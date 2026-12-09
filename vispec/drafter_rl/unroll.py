"""Inference-exact own-feature (TTT) unroll of the ViSpec drafter, and a chunked LM head.

Frames and notation (code_map.md section 4, PREREG v2 section 2.2). One sequence z_0..z_{N-1} is the
prompt (n tokens, image tokens included) followed by the response (m tokens, EOS included). The
drafter's pair t is the input (h_t, e(z_{t+1})), t = 0..L-1 with L = N-1; its step-0 output f^0_t
drafts z_{t+2}. TTT step j >= 1 at position t takes (f^{j-1}_{t-1}, e(z_{t+1})) at RoPE position t
and attends to: the step-0 keys whose original position is <= t-j (the target-feature prefix of the
root, adaptor token of the compressed image included), the step-k key at position t-j+k for
k = 1..j-1 (its ancestors), and itself. f^j_t drafts z_{t+2} as the level-(j+1) greedy node of the
tree rooted at p = t-j+1. Rows: R = {n-1, ..., N-3}; Q_j = {n-1+j, ..., N-3}, |Q_j| = m-1-j. The root
p corresponds to row p-n of every step, so cumulative scores are plain cumulative sums over steps.

Public API
  compressed_positions(image_mask, L=None, num_q=2)   -> LongTensor [C]: original positions of the
                                                         compressed step-0 sequence (code_map 1.2)
  prefix_pass(model, h, emb, image_mask=None)         -> Prefix(f0 [1, L, H], k0 / v0 [1, kv, C, d],
                                                         pos0 [C], g [1, H], L)
  ttt_unroll(model, prefix, emb, n, J)                -> Unroll(feats [f^j: (|Q_j|, H)], t_lo, n, L, m)
  ttt_mask(pos0, t, j, block_lengths)                 -> additive fp32 mask [1, 1, Q, C + sum + Q]
  path_logprobs(unroll, head_weight, ids, chunk=1024, compute_dtype=None)
                                                      -> (logp [S, m-1] fp32, valid bool [S, m-1]);
                                                         logp[k-1, p-n] = l_{p,k} = log q^{k-1}_{p+k-2}(z_{p+k})
  cumulative_scores(logp, valid)                      -> S [S, m-1] with S[k-1, p-n] = S_{p,k} (NaN where invalid)
  ChunkedHead                                         autograd.Function: (f, W, index, chunk, compute_dtype)
                                                         -> (lse [R], picked [R, G]); logits are never stored
  head_lse_gather(f, W, index, chunk=1024, compute_dtype=None) -> (lse, picked)
  head_logprobs(f, W, index, chunk=1024, compute_dtype=None)   -> log-softmax at index, [R, G], with gradient
  head_topk(f, W, k, chunk=1024, compute_dtype=None)           -> (values [R, k] fp32, indices [R, k]) no gradient
  checkpointed_rows(fn, f, *extras, chunk=1024)                -> sum of fn over row chunks under activation
                                                                  checkpointing (for V-wide per-row losses)
Dtypes: the unroll computes in the dtype of h / emb (fp32 on the CPU tests; the training agent
passes fp32 master inputs under bf16 autocast). Masks are fp32 with finfo(float32).min, as the model's
own masks are. Head helpers return fp32 (fp64 when the inputs are fp64, for gradcheck).
"""

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
import torch.utils.checkpoint

MASK_MIN = torch.finfo(torch.float32).min


# --------------------------------------------------------------------------- compressed prefix
def compressed_positions(image_mask: Optional[torch.Tensor], L: Optional[int] = None, num_q: int = 2) -> torch.Tensor:
    """Original positions of the step-0 keys after ``Model.forward``'s image compression.

    ``image_mask`` is the unshifted mask over the pair positions ([1, L] or [L] bool; mask[t] = z_t is
    an image token), exactly what ``Model.forward(..., image_mask=...)`` receives. It mirrors
    cnets_ours.py:882-887 and 918-952: for every image run the text pairs of the chunk keep their
    positions, the run's pairs are replaced by ``num_q - 1`` adaptor tokens at the last positions of
    the run, and the rest follows. Without an image (None or all False) this is arange(L).
    """
    if image_mask is None:
        if L is None:
            raise ValueError("L is required when image_mask is None")
        return torch.arange(int(L))
    mask = image_mask.reshape(-1).bool().cpu()
    L = int(mask.numel()) if L is None else int(L)
    if mask.numel() != L:
        raise ValueError(f"image_mask has {mask.numel()} entries, L = {L}")
    pos = torch.arange(L)
    if L < 2 or not bool(mask.any()):
        return pos
    shifted = mask[1:]  # next token is an image token (pairs 0..L-2)
    ends = torch.cat([shifted[:-1] & ~shifted[1:], shifted[-1:]])
    last_ids = torch.where(ends)[0]
    out = []
    start = 0
    for last in last_ids.tolist():
        end = last + 1
        cur = shifted[start:end]
        out.append(pos[start:end][~cur])
        out.append(pos[end - num_q + 1 : end])
        start = end
    out.append(pos[start:])
    return torch.cat(out)


@dataclass
class Prefix:
    f0: torch.Tensor  # [1, L, H] step-0 outputs, uncompressed pair frame (zeros at dropped image pairs)
    k0: torch.Tensor  # [1, kv_heads, C, head_dim] rotated keys of the compressed step-0 sequence
    v0: torch.Tensor  # [1, kv_heads, C, head_dim]
    pos0: torch.Tensor  # [C] long, original position of every compressed key (monotone)
    g: torch.Tensor  # [1, H] global image feature (model.last_img_hidden; zeros without an image)
    L: int


def prefix_pass(model, h: torch.Tensor, emb: torch.Tensor, image_mask: Optional[torch.Tensor] = None) -> Prefix:
    """Step 0: one causal ``Model.forward(h, inputs_embeds=emb, image_mask, use_cache=True)`` over all pairs.

    h, emb: [1, L, H] in the pair frame (emb[t] = embedding of z_{t+1}: the merged image feature at
    image positions). image_mask: [1, L] bool (unshifted) or None. Gradients flow into f0, k0, v0
    and g. The forward always takes ``Model.forward``'s image branch (an all-False mask without an
    image): it is numerically identical to the text branch and, unlike it, has no in-place dummy
    update of ``inputs_embeds`` that breaks autograd. ``emb`` is cloned anyway.
    """
    if h.dim() != 3 or h.shape[0] != 1 or emb.shape != h.shape:
        raise ValueError(f"h and emb must be [1, L, H]; got {tuple(h.shape)} and {tuple(emb.shape)}")
    L = int(h.shape[1])
    if image_mask is None:
        mask_arg = torch.zeros(1, L, dtype=torch.bool, device=h.device)
    else:
        if image_mask.reshape(-1).numel() != L:
            raise ValueError("image_mask must have one entry per pair position")
        mask_arg = image_mask.reshape(1, L).bool().to(h.device)
    model.reset()  # drop a tree mask left by topK_genrate: Model.forward would apply it (code_map 9C)
    f0, cache = model(h, inputs_embeds=emb.clone(), image_mask=mask_arg, use_cache=True)
    k0, v0 = cache[0][0], cache[0][1]
    pos0 = compressed_positions(mask_arg, L=L, num_q=int(model.imadpt.num_q)).to(h.device)
    if k0.shape[2] != pos0.numel():
        raise RuntimeError(f"compressed key count {k0.shape[2]} != {pos0.numel()} positions")
    g = model.last_img_hidden
    if g is None:
        raise RuntimeError("model.last_img_hidden is unset after the prefix pass")
    return Prefix(f0=f0, k0=k0, v0=v0, pos0=pos0, g=g, L=L)


# --------------------------------------------------------------------------- TTT unroll
@dataclass
class Unroll:
    feats: List[torch.Tensor]  # feats[j] = f^j at the rows Q_j, shape [|Q_j|, H]; feats[0] = f^0 at R
    t_lo: List[int]  # first position of Q_j (= n-1+j)
    n: int  # prompt length
    L: int  # number of pairs = N-1
    m: int  # response length (EOS included)
    keys: List[torch.Tensor] = field(default_factory=list)  # keys[j-1] = rotated keys of step j, [1, kv, |Q_j|, d]
    vals: List[torch.Tensor] = field(default_factory=list)  # vals[j-1] = values of step j, [1, kv, |Q_j|, d]

    @property
    def steps(self) -> int:
        """Number of steps computed (J+1 at most; fewer when the response is short)."""
        return len(self.feats)

    @property
    def roots(self) -> int:
        """Number of roots |P| = |R| = m-1 (row r <-> root p = n + r)."""
        return max(self.m - 1, 0)


def ttt_mask(pos0: torch.Tensor, t: torch.Tensor, j: int, block_lengths: Sequence[int]) -> torch.Tensor:
    """Additive mask [1, 1, Q, C + sum(block_lengths) + Q] for step j queries at positions t [Q].

    Key order: the C step-0 keys (positions pos0), then the blocks of steps 1..j-1 (lengths given,
    each starting at position n-1+k so that the ancestor of query i is key i of every block), then
    the step's own Q keys. Allowed: pos0 <= t-j; the diagonal of every earlier block; the diagonal
    of the own block. Everything else is finfo(float32).min.
    """
    Q = int(t.numel())
    device = t.device
    allow = [pos0.to(device)[None, :] <= (t[:, None] - int(j))]
    eye = torch.eye(Q, dtype=torch.bool, device=device)
    for length in block_lengths:
        if int(length) < Q:
            raise ValueError("an earlier step has fewer rows than the current step")
        blk = torch.zeros(Q, int(length), dtype=torch.bool, device=device)
        blk[:, :Q] = eye
        allow.append(blk)
    allow.append(eye)
    allow = torch.cat(allow, dim=1)
    mask = torch.zeros(allow.shape, dtype=torch.float32, device=device)
    mask.masked_fill_(~allow, MASK_MIN)
    return mask[None, None]


def ttt_unroll(model, prefix: Prefix, emb: torch.Tensor, n: int, J: int) -> Unroll:
    """Steps 1..J of the inference-exact unroll through ``model.layers[0]`` (fc, img_fc reused).

    emb: the same [1, L, H] tensor given to ``prefix_pass``. n: prompt length. Returns the features
    of every step at its rows (step 0 restricted to R). Steps stop early when |Q_j| would be 0.
    The step-0 keys / values and the earlier steps' keys are concatenated for the layer's
    ``past_key_value``; the layer returns the new keys as the last Q entries of its cache.
    """
    L = int(prefix.L)
    N = L + 1
    n = int(n)
    m = N - n
    if m < 1:
        raise ValueError("the sequence has no response token")
    nR = m - 1
    lo0, hi0 = n - 1, N - 3  # R inclusive
    if nR <= 0:
        return Unroll(feats=[], t_lo=[], n=n, L=L, m=m)
    layer = model.layers[0]
    f0 = prefix.f0[0, lo0 : hi0 + 1]  # [nR, H]
    feats = [f0]
    t_lo = [lo0]
    keys = [prefix.k0]
    vals = [prefix.v0]
    block_lengths: List[int] = []
    g = prefix.g.reshape(1, -1)
    device = emb.device
    for j in range(1, int(J) + 1):
        Q = nR - j
        if Q <= 0:
            break
        lo = n - 1 + j
        t = torch.arange(lo, lo + Q, device=device)
        f_prev = feats[j - 1][:-1]  # f^{j-1}_{t-1} for t in Q_j
        e = emb[0, lo : lo + Q].to(f_prev.dtype)  # e(z_{t+1})
        hidden = model.img_fc(torch.cat((f_prev, g.expand(Q, -1).to(f_prev.dtype)), dim=-1))
        x = model.fc(torch.cat((e, hidden), dim=-1))
        mask = ttt_mask(prefix.pos0, t, j, block_lengths)
        past = (torch.cat(keys, dim=2), torch.cat(vals, dim=2))
        out = layer(x[None], attention_mask=mask, position_ids=t[None], past_key_value=past, use_cache=True)
        hid, present = out[0], out[1]
        feats.append(hid[0])
        t_lo.append(lo)
        keys.append(present[0][:, :, -Q:])
        vals.append(present[1][:, :, -Q:])
        block_lengths.append(Q)
    return Unroll(feats=feats, t_lo=t_lo, n=n, L=L, m=m, keys=keys[1:], vals=vals[1:])


def path_logprobs(unroll: Unroll, head_weight: torch.Tensor, ids: torch.Tensor, chunk: int = 1024, compute_dtype=None):
    """log q^j_t(z_{t+2}) for every step j and row, as a [steps, m-1] table aligned by root.

    ids: the full token sequence [N] (long). logp[j, r] is the log-probability of the level-(j+1)
    greedy node of root p = n + r, i.e. l_{p, j+1} of PREREG v2 section 2.2; valid[j, r] marks the
    rows that exist (r < m-1-j). Gradients flow through the chunked head into the features.
    """
    ids = ids.reshape(-1).long()
    S, nR = unroll.steps, unroll.roots
    if S == 0:
        empty = torch.zeros(0, nR, device=head_weight.device)
        return empty, empty.bool()
    ref = unroll.feats[0]
    logp = torch.full((S, nR), float("nan"), dtype=torch.float64 if ref.dtype == torch.float64 else torch.float32, device=ref.device)
    valid = torch.zeros(S, nR, dtype=torch.bool, device=ref.device)
    rows = []
    for j, (f, lo) in enumerate(zip(unroll.feats, unroll.t_lo)):
        Q = int(f.shape[0])
        tgt = ids[lo + 2 : lo + 2 + Q].to(f.device)
        if tgt.numel() != Q:
            raise ValueError("ids is shorter than the unroll expects")
        lp = head_logprobs(f, head_weight, tgt[:, None], chunk=chunk, compute_dtype=compute_dtype)[:, 0]
        rows.append((j, Q, lp))
        valid[j, :Q] = True
    # one scatter per step keeps the autograd graph small
    out = logp
    for j, Q, lp in rows:
        out = out.index_put((torch.full((Q,), j, dtype=torch.long, device=out.device), torch.arange(Q, device=out.device)), lp.to(out.dtype))
    return out, valid


def cumulative_scores(logp: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """S[k-1, r] = sum_{i<=k} logp[i-1, r] (the deployed cumulative score S_{p,k} of root p = n + r);
    NaN where ``valid`` is False. Validity is triangular, so the running sum never crosses a hole."""
    filled = torch.where(valid, logp, torch.zeros_like(logp))
    S = filled.cumsum(dim=0)
    return torch.where(valid, S, torch.full_like(S, float("nan")))


# --------------------------------------------------------------------------- chunked head
def _out_dtype(f: torch.Tensor):
    return torch.float64 if f.dtype == torch.float64 else torch.float32


def _chunk_logits(f_chunk: torch.Tensor, w: torch.Tensor, out_dtype) -> torch.Tensor:
    """f_chunk [r, H] @ w.T in w's dtype, upcast to ``out_dtype`` (fp32 or fp64)."""
    return F.linear(f_chunk.to(w.dtype), w).to(out_dtype)


class ChunkedHead(torch.autograd.Function):
    """(lse [R], picked [R, G]) of the logits f @ W.T over the vocabulary, computed in row chunks.

    forward(f [R, H], W [V, H], index [R, G] long, chunk int, compute_dtype or None). The logits are
    never kept: backward recomputes them chunk by chunk and forms grad_logits = softmax * g_lse +
    scatter(g_picked). Gradients for f and W (if it requires grad). Autocast is disabled inside;
    the matmul runs in ``compute_dtype`` (default: W's dtype) and the reductions in fp32 (fp64 for
    fp64 inputs).
    """

    @staticmethod
    def forward(ctx, f, W, index, chunk, compute_dtype):
        if f.dim() != 2 or W.dim() != 2 or f.shape[1] != W.shape[1]:
            raise ValueError(f"f [R, H] and W [V, H] expected; got {tuple(f.shape)} and {tuple(W.shape)}")
        if index.dim() != 2 or index.shape[0] != f.shape[0]:
            raise ValueError(f"index must be [R, G]; got {tuple(index.shape)} for R = {f.shape[0]}")
        R = int(f.shape[0])
        chunk = max(1, int(chunk))
        out_dtype = _out_dtype(f)
        cd = compute_dtype if compute_dtype is not None else W.dtype
        index = index.long()
        lse = f.new_empty(R, dtype=out_dtype)
        picked = f.new_empty((R, int(index.shape[1])), dtype=out_dtype)
        with torch.no_grad(), torch.autocast(device_type=f.device.type, enabled=False):
            w = W.detach().to(cd)
            for s in range(0, R, chunk):
                logits = _chunk_logits(f[s : s + chunk].detach(), w, out_dtype)
                lse[s : s + chunk] = torch.logsumexp(logits, dim=-1)
                picked[s : s + chunk] = logits.gather(1, index[s : s + chunk])
        ctx.save_for_backward(f, W, index)
        ctx.chunk = chunk
        ctx.compute_dtype = cd
        ctx.out_dtype = out_dtype
        return lse, picked

    @staticmethod
    def backward(ctx, g_lse, g_picked):
        f, W, index = ctx.saved_tensors
        chunk, cd, out_dtype = ctx.chunk, ctx.compute_dtype, ctx.out_dtype
        need_f, need_W = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        R = int(f.shape[0])
        grad_f = torch.zeros_like(f) if need_f else None
        grad_W = torch.zeros(W.shape, dtype=out_dtype, device=W.device) if need_W else None
        if g_lse is None:
            g_lse = torch.zeros(R, dtype=out_dtype, device=f.device)
        if g_picked is None:
            g_picked = torch.zeros(index.shape, dtype=out_dtype, device=f.device)
        with torch.no_grad(), torch.autocast(device_type=f.device.type, enabled=False):
            w = W.detach().to(cd)
            for s in range(0, R, chunk):
                f_c = f[s : s + chunk].detach()
                logits = _chunk_logits(f_c, w, out_dtype)
                gl = torch.softmax(logits, dim=-1) * g_lse[s : s + chunk].to(out_dtype)[:, None]
                gl.scatter_add_(1, index[s : s + chunk], g_picked[s : s + chunk].to(out_dtype))
                if need_f:
                    grad_f[s : s + chunk] = F.linear(gl.to(cd), w.t()).to(f.dtype)
                if need_W:
                    grad_W += gl.t() @ f_c.to(out_dtype)
        if need_W:
            grad_W = grad_W.to(W.dtype)
        return grad_f, grad_W, None, None, None


def head_lse_gather(f: torch.Tensor, W: torch.Tensor, index: torch.Tensor, chunk: int = 1024, compute_dtype=None):
    """(logsumexp over the vocabulary [R], logits at index [R, G]), with gradients, logits never stored."""
    return ChunkedHead.apply(f, W, index, chunk, compute_dtype)


def head_logprobs(f: torch.Tensor, W: torch.Tensor, index: torch.Tensor, chunk: int = 1024, compute_dtype=None) -> torch.Tensor:
    """log softmax(f @ W.T)[index] as [R, G] (fp32; fp64 for fp64 inputs), with gradients."""
    lse, picked = head_lse_gather(f, W, index, chunk, compute_dtype)
    return picked - lse[:, None]


@torch.no_grad()
def head_topk(f: torch.Tensor, W: torch.Tensor, k: int, chunk: int = 1024, compute_dtype=None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Top-k logits per row: (values [R, k] fp32, indices [R, k] long). No gradient; use
    ``head_logprobs(f, W, indices)`` for differentiable log-probabilities at these tokens."""
    R = int(f.shape[0])
    out_dtype = _out_dtype(f)
    cd = compute_dtype if compute_dtype is not None else W.dtype
    values = f.new_empty((R, int(k)), dtype=out_dtype)
    indices = torch.empty((R, int(k)), dtype=torch.long, device=f.device)
    with torch.autocast(device_type=f.device.type, enabled=False):
        w = W.detach().to(cd)
        for s in range(0, R, max(1, int(chunk))):
            logits = _chunk_logits(f[s : s + chunk].detach(), w, out_dtype)
            top = torch.topk(logits, int(k), dim=-1)
            values[s : s + chunk] = top.values
            indices[s : s + chunk] = top.indices
    return values, indices


def checkpointed_rows(fn, f: torch.Tensor, *extras: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
    """sum_c fn(f[c], *[x[c] for x in extras]) over row chunks c, each under activation checkpointing
    (``torch.utils.checkpoint``, non-reentrant). ``fn`` returns a scalar per chunk and may build
    V-wide logits inside; they are recomputed in backward instead of being kept."""
    R = int(f.shape[0])
    chunk = max(1, int(chunk))
    total = None
    for s in range(0, R, chunk):
        args = (f[s : s + chunk],) + tuple(x[s : s + chunk] for x in extras)
        part = torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False)
        total = part if total is None else total + part
    if total is None:
        return f.new_zeros(())
    return total
