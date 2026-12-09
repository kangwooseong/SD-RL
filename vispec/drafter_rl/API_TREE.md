# `vispec.drafter_rl` TREE API: `tree`, `probe`, `mechanism`

Written 2026-12-02 for the agents that build `objectives.py` / `train.py` (S4, R2, S4d, R2d) and `gate.py`
on top of the tree part. Verified on the CPU with the tiny model (tests T3, T4, T7 and
`test_probe_mechanism_tiny.py` in `tests/drafter_rl/`). Nothing was run on a GPU. The CORE conventions of
`API.md` section 0 apply (pair frame, rows, roots, dtypes, state hazards).

## 1. `tree` (batched multi-root EAGLE-2 builder, pi^beta, acceptance, S4 margins)

### 1.1 Flat candidate order (= `topK_genrate`'s)
`n_cand = k + k*k*D` (200 / 328 / 456 at 3x30 / 5x40 / 7x50, k = 8). Slots `0..k-1` are the level-1 nodes
(root children in pick order); slot `k + k*k*i + k*s + j` is child `j` (pick order) of the level-(i+1) beam `s`
(beam pick order, `i = 0..D-1`). `parents` holds the parent's flat index (-1 for the root); `parents_1based()`
is the trace convention (0 = root, `c+1` = candidate `c`). `beam_cand[b, i]` = the flat indices of the 8
beams of expansion `i` (the level-(i+1) nodes that were expanded). The deterministic cut is the top-(T-1)
candidates by cumulative score in index order; `selected` is its membership. T3: all of this equals the
deployed `topK_genrate` at every root (tokens and parents identical, max |dS| 5.7e-6 over 3x30 / 5x40 / 7x50,
text and image-compressed prefixes).

### 1.2 `build_trees(model, prefix, head_weight, ids, roots, D, T, *, top_k=8, sample_index=None, stochastic=None, fixed=None, grad=False, beta=None, construct_fp32=False, compute_dtype=None, score_dtype=None, chunk=1024, entry_chunk=None, checkpoint_levels=False) -> TreeBatch`
- `prefix = unroll.prefix_pass(model, h, emb, image_mask)` over the sequence's pairs; `ids` = `z` [N] long;
  `roots` = positions `p` with `1 <= p <= N-1` (a list, array or tensor; several entries may share a root).
  Level 1 is drawn from `prefix.f0[0, p-1]`; expansion `i` forwards the 8 beams at RoPE position `p+i`
  through `model.layers[0]` with a per-query mask: compressed prefix keys with `pos0 <= p-1`, the beam's
  ancestors in the earlier expansion blocks, itself.
- `grad=False` (default) runs under `no_grad`. `grad=True` keeps the graph (discrete choices on detached
  values); `fixed=<TreeBatch of the same roots and budget>` copies its tokens, beams and cut and re-scores
  them with gradient (the "teacher-forced recompute" of a realised tree). `checkpoint_levels=True`
  recomputes each expansion's layer forward in backward; the V-wide head terms are always checkpointed
  under grad. `entry_chunk` bounds the entries per forward (root chunks); trees do not depend on it
  (scores within 1e-5).
- `stochastic=Stochastic(beta, seed, children=True, beams=True, cut=True)` samples pi^beta: Gumbel-top-8
  children of `log q / beta`, Gumbel-top-8 beams of `S / beta` per level, frontier Plackett-Luce cut
  (T-1 sequential picks, `P(v) ∝ exp(S_v / beta)` over the frontier; a picked node's children join it).
  The Gumbel noise of an entry is a function of `(seed, root, sample_index, stream)` only (`entry_seed`,
  blake2b): the same seed gives common random numbers across checkpoints. T4: at beta = 1e-4 the sampled
  tree is the deterministic tree (same trie, scores, verified set, A-hat; pick-order swaps only at
  near-ties within 20 beta); PL and frontier-PL log-probabilities match Monte-Carlo frequencies within 2 SE.
- `beta` (default `stochastic.beta`) requests the three log pi terms of v2 section 4.3: `logpi_children`
  (sum over expanded nodes of the ordered PL term over the vocabulary, denominators by masking),
  `logpi_beams` (levels 2..D over the 64 level candidates), `logpi_cut` (frontier PL), each `[B]`;
  `logpi()` is their sum. With `grad=True` or `fixed` they carry gradients (through `head_terms` and the
  scores); in a no-grad stochastic build they are plain values (R2's logging).
- `construct_fp32=True`: the G0.13 fallback; the build runs with autocast disabled on an fp32 copy of the
  prefix (fp32 / TF32 logits and sums). `score_dtype=torch.float16` rounds every log q and cumulative sum to
  fp16 (the deployed numerics; `deployed_capture` does this for an fp16 drafter). `compute_dtype` is the
  head matmul dtype (default `head_weight.dtype`; pass `torch.bfloat16` under bf16 training).
- RoPE guard: raises if `max(roots) + D` reaches the drafter's `cos_cached` length.

### 1.3 `TreeBatch` fields and helpers
`roots, sample_index [B]`, `D, T, top_k`, `tokens, parents, child_logp, scores [B, n_cand]`,
`beam_cand [B, D, k]`, `cut [B, n_keep]` (pick order; index order for the deterministic cut),
`selected [B, n_cand]` bool, `gt [B, D+1]` (flat index of the level-k greedy node, -1 if absent),
`K [B]` (= `K_p = min(D+1, N-1-p)`), `accept [B]` (A-hat of (tree, cut)), `accept_full [B]` (every candidate
verified), `logpi_children / logpi_beams / logpi_cut`, `beta`. Helpers: `.slice(sl)`, `.capture(b)`
(trace dict), `.selected_tree(b)` (draft tokens and node parents as `topK_genrate` returns them),
`.child_start()`, `.levels`, `tree_cat(parts)`.

### 1.4 Acceptance, cuts, readouts
- `accept_length(gt, selected) -> [B]`: A-hat = the number of consecutive levels from 1 whose greedy node is
  verified; equal to "the largest k with the level-k greedy node among the verified nodes" because every
  verified set here is ancestor-closed (T3 checks it against the trie match of `tiny.derive_tree` paths).
- `sample_cuts(tree, n_cuts, seed, beta, first_stream=1) -> (cuts [B, n_cuts, n_keep], selected [B, n_cuts, n_cand], accept [B, n_cuts])`:
  R2's K' nested cuts of a fixed child/beam set (noise streams `STREAM_CUT + first_stream + m`);
  `cut_logprob(tree, cuts, beta) -> [B, n_cuts]` is `log pi(cut | set)`, differentiable through `tree.scores`.
  So for R2: `B_i = build_trees(..., stochastic=Stochastic(beta, seed), sample_index=i, grad=True)`;
  `log pi(B_i) = B_i.logpi_children + B_i.logpi_beams`; `c_{i,0}` = the deterministic cut of `B_i`'s scores
  (`topk`), `c_{i,m}` from `sample_cuts(B_i, 32, seed, beta)`; `log pi(c | B_i)` from `cut_logprob`.
- `stop_causes(tree) -> (cause [B] long, gap [B])`: `CAUSES = ("full", "miss", "beam", "cut", "end")`
  (0..4) with the near-miss gap in nats for beam / cut stops; equal to `eval_tau.walk` (T3).

### 1.5 S4: `soft_margins(tree, un, head_weight, ids, beta, *, chunk=1024, compute_dtype=None, checkpoint=True) -> (A_tilde [B], margins)`
`tree` = the deterministic trees of the roots (built with `grad=True`, or `fixed`-recomputed with grad,
so that the competitor scores carry the graph); `un = unroll.ttt_unroll(model, prefix, emb, n, J)` with
`J >= D` (raises otherwise). Per entry and level `k <= K_p`: `l_{p,k}`, `S_{p,k}` from the unroll
(row `p-n` of step `k-1`), `u_{p,k} = l_{p,k} - (8th largest log q over x != z_{p+k})`,
`b_{p,k} = S_{p,k} - (8th largest S_c over the level-k candidates other than the greedy node)` for
`k = 2..D`, `r_{p,k} = S_{p,k} - ((T-k)-th largest S_c over C_p)`; competitors not detached;
`A_tilde_p = sum_k prod_{l<=k} sigma(u_l/beta) prod_{l=2}^{k-1} sigma(b_l/beta) sigma(r_k/beta)`.
`margins = {"u", "b", "r", "l", "S": [B, D+1] (NaN beyond K_p), "K"}`. T7: every margin sign reproduces the
builder's decision; A_tilde equals A_p at beta = 1e-3 on every root whose margins exceed 10 beta and on
every root at beta = 1e-5; the gradient through the competitors is a 37 % relative change of grad A_tilde
on the tiny model (cosine 0.93 with the detached-competitor gradient).

### 1.6 Replay contract and root sampling
- `deployed_capture(drafter, head, sample, dmax, *, entry_chunk=64, score_dtype="auto") -> CaptureArrays`
  (`roots` = root tokens int32 [m], `node_tokens` int32 [m, C], `node_scores` float32, `node_parent` int16
  (0 = root), `gv` [H]): replay.py's `--batched --builder vispec.drafter_rl.tree:deployed_capture`. One prefix
  pass per sequence instead of the sequential catch-up; equal to the sequential FullTreeHooks capture on
  the tiny model (T3). On a GPU the fp16 drafter's log q and sums are rounded to fp16 (`"auto"`); G0.5
  (>= 99 % equal accepts vs the sequential replay) is the gate for using it.
- `eligible_roots(sample) -> LongTensor` (`P^e`), `sample_roots(eligible, sample_id, seed=0, epoch=0, max_roots=64, block=8) -> list[int]`
  (`P_s`), `hash64(text)` (blake2b-64, little endian). `train.py` must use these so that the probe's roots
  (seed 0, epoch 0) are the training roots of epoch 0.

### 1.7 Costs on the real model (estimates, not measured)
Per sequence with 64 roots at 3x30: deterministic build = 4 layer forwards over 512 queries plus a 32064-wide
head on 512 + 3 x 4096 rows; a stochastic build adds 8 masked logsumexps per expanded node (V-wide, chunked,
no extra memory under grad since the head terms are checkpointed). `entry_chunk` bounds the mask
`[B*k, C + i*B*k + B*k]` fp32 and the head chunks; `checkpoint_levels` drops the layer activations.

## 2. `probe` (tree-pair mechanics probe, v2 section 8.3)
- `probe_sequence(model, head_weight, sample, roots, *, D, T, beta, n_trees, seed, chunk, entry_chunk) -> dict`:
  `A_det` (deterministic accept), `J_beta` (mean A-hat of `n_trees` full stochastic trees, sample indices
  `0..n_trees-1`, common random numbers through `seed`), `A_tilde` (soft acceptance, no grad), stop causes,
  per root; `run_probe(model, head_weight, samples, *, D, T, beta, n_trees, seed, root_seed=0, epoch=0, max_roots=64, log, meta) -> dict`
  with `per_sequence` and a pooled `summary`. Computed in the drafter's dtype (fp16 as deployed on a GPU).
- `mechanics(a0, arms, *, n_boot=2000, seed=20261130, advantage_share=None) -> dict`: rises
  `r_X(Q) = Q(X)/Q(A0) - 1` in points, pooled over roots; paired sequence-cluster bootstrap SE of
  `r_X - r_Y`; verdicts `M-R2` (`J_beta`, R2 - S2 >= 1.0 point and >= 2 SE, plus the >= 15 % advantage
  share from the training log when passed) and `M-S4` (`A_tilde`, S4 - S2). Seed variance is not estimated.
- CLI: `python -m vispec.drafter_rl.probe run ...` (one JSON per checkpoint: A0 once, then S2 / S4 / R2 at
  steps 1,000 and 2,000) and `python -m vispec.drafter_rl.probe compare --a0 ... --arm S2=... --arm S4=... --arm R2=...`.
  `--tiny` runs the CPU smoke.

## 3. `mechanism` (M2 diagnostic, v2 section 12.3)
`run_m2(model, head_weight, samples, *, D, T, beta, K=256, group=8, seed, root_seed=0, epoch=0, max_roots=64, groups=None, compute_dtype=None) -> dict`:
`cos_raw` = cosine (parameter space, trainable parameters in named order) between grad of
`mean_p A_tilde_p` (beta, competitors with graph) and the K-tree REINFORCE estimate of grad `E_pi[A-hat]`
(halves with leave-one-out baselines inside each half, `g = (g_1 + g_2)/2`); `rho_half = cos(g_1, g_2)`;
`cos_disatt = cos_raw / sqrt(2 rho / (1 + rho))` (clipped to [-1, 1]); `snr8_batch` = ||mean of the K/8
group estimates (LOO inside each group of 8)|| / their RMS deviation, measured on the diagnostic batch and
`snr8_scaled_to_sequences["6"]` = that value times sqrt(6 / n_sequences) for a 6-sequence step; the
stats block has A_det, A_sampled, the exploration cost and the K = 8 advantage share. Memory: one CPU
fp32 vector per group plus three (about 45 GB of host memory for A0 at K = 256; `--groups` keeps fewer).
CLI: `python -m vispec.drafter_rl.mechanism --checkpoint ... --features <V> --n-sequences 32 --out m2.json [--compute-dtype bfloat16]`;
`--tiny` for the CPU smoke.
