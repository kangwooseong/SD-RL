# `vispec.drafter_rl` CORE API: `drafter_io`, `features`, `unroll`

Written 2026-12-01 for the agents that build `objectives.py`, `tree.py`, `train.py`, `replay.py`,
`probe.py` and `mechanism.py` on top of these three modules. Everything here was verified on the CPU
with the tiny model (tests T1, T8, T9, T12, T14 in `tests/drafter_rl/`) and, for `drafter_io`, with
the released A0 checkpoint read from the local Hugging Face cache. Nothing was run on a GPU.

## 0. Conventions

- **Sequence.** `z_0..z_{N-1}` = prompt (`n` tokens, image tokens 32000 included) + response (`m`
  tokens, cut at the first EOS, EOS kept). `N = n + m`.
- **Pair frame.** The drafter's pair `t` is `(h_t, e(z_{t+1}))`, `t = 0..L-1`, `L = N-1`. `f^0_t`
  (step 0) drafts `z_{t+2}`. TTT step `j >= 1` at position `t` takes `(f^{j-1}_{t-1}, e(z_{t+1}))`
  at RoPE position `t` and drafts `z_{t+2}` as the level-`(j+1)` greedy node of the tree rooted at
  `p = t-j+1` (code_map.md section 4; PREREG v2 section 2.2).
- **Rows and roots.** `R = {n-1..N-3}` (`|R| = m-1`), `Q_j = {n-1+j..N-3}` (`|Q_j| = m-1-j`),
  roots `P = {n..N-2}`. **Root `p` is row `r = p-n` of every step** (`t = p+j-1` at step `j`), so
  per-root quantities are plain cumulative sums over steps of one column.
- **Image compression** (`Model.forward`, cnets_ours.py:882-978). For an image run of tokens at
  positions `a..b-1`, the pairs whose next token is an image token (`t = a-1..b-2`) are dropped and
  replaced by `num_q-1 = 1` adaptor token at position `b-2`; the pair of the last image token
  (`t = b-1`, hidden `h_{b-1}`) stays. `C = L - n_img + 1` compressed step-0 keys.
- **Dtypes.** Caches are fp16. `unroll` computes in the dtype of the `h`/`emb` you pass (fp32 in the
  tests; pass fp32 master inputs under bf16 autocast in training). Masks are fp32 with
  `finfo(float32).min`, as the model's own masks. Head helpers return fp32 (fp64 for fp64 inputs).
- **Devices.** Every function works on the device of its inputs; `device=` arguments say where
  loaders put tensors. Nothing here initialises CUDA on import.
- **State hazards handled for you.** `prefix_pass`, `teacher_forced` and `drafter_canary` reset the
  drafter's `tree_mask` / the target's tree mode before a plain forward (a mask left by
  `topK_genrate` / `specgenerate` corrupts the last ~30 positions, code_map 9C). `Model.forward`
  overwrites the module state `last_img_hidden`; never interleave a prefix pass with a live
  `topK_genrate` sequence of the same drafter instance.

## 1. Getting the tiny model (CPU tests)

```python
from tests.drafter_rl import common          # hides GPUs, HF offline, never imports setproctitle
model = common.tiny_model(seed=0)            # fp32 SpecModel, budget 3x30, vocab 24, hidden 32, top_k 8
drafter, head = model.spec_layer, model.base_model.lm_head
seq = common.make_sequence(model, prompt_seed=0, prompt_len=24, n_new=41, image_span=(6, 16))
#   seq.ids [1, N] long; seq.n; seq.merged [1, N, H]; seq.image_mask [1, N] bool; seq.h [1, N, H];
#   seq.response list; seq.sample = features.FeatureSample (fp32 store)
caps = common.replay_trees(model, seq, dmax=7)     # deployed topK_genrate at every root, all candidates kept
nodes = common.greedy_path_scores(caps[0], seq.ids, drafter.top_k)   # [(level, cumulative score)]
```
`common.TinyPrompts(name, n, seed)` is a token-only prompt-set stand-in (`sample_id`, `task`, `meta`,
`build_inputs(i)`), shared with the data agent's tests. `common.run_tests([(name, fn)] | globals(), argv)`
prints `PASS name` / `FAIL name` and returns the exit code. The tiny model's EOS row is zeroed, so
greedy outputs never contain EOS unless you point `model.tokenizer.eos_token_id` at an output token.

## 2. `drafter_io` (strict checkpoint I/O, frozen tensors, canaries)

| function | signature -> returns | notes |
|---|---|---|
| `DRAFTER_KEYS` | tuple of 17 keys, fixed order | `embed_tokens.weight`, `fc.{weight,bias}`, `img_fc.{weight,bias}`, `imadpt.{q,k_proj.weight,v_proj.weight,o_proj.weight}`, `layers.0.self_attn.{q,k,v,o}_proj.weight`, `layers.0.mlp.{gate,up,down}_proj.weight`, `layers.0.post_attention_layernorm.weight` |
| `expected_shapes(config, num_q=2)` | `{key: torch.Size}` | needs `num_hidden_layers == 1`; A0: `imadpt.q` [2, 32, 128] |
| `resolve_checkpoint(path_or_hub)` | `(model.safetensors, config.json)` | local dir or `namespace/name` Hub id (offline cache first). **Raises** `RuntimeError` if a `pytorch_model.bin` sits next to the safetensors file, `FileNotFoundError` for missing files / paths |
| `read_config(path)` | `(EConfig, raw dict)` | `EConfig.from_dict` |
| `read_state_dict(path)` | `{key: CPU tensor}` | as stored, unfiltered |
| `check_state_dict(sd, shapes)` | - | `ValueError` on wrapper-prefixed (`module.`, `_orig_mod.`), missing, unexpected, mis-shaped or non-float keys |
| `strip_wrapper_prefixes(sd)` | new dict | used by `save_drafter` / `fingerprint` only; loaders never strip |
| `load_state_dict_strict(model, sd)` | - | checks against the model's own 17 shapes, then `strict=True` |
| `load_drafter(path_or_hub, total_token=30, depth=3, top_k=8, num_q=2, device="cpu", dtype=torch.float32, finite=True)` | `(cnets_ours.Model, raw config dict)` | eval mode, `init_tree()` done, embedding frozen; `finite` rejects NaN/Inf. A0 from the Hub cache: 7.7 s on CPU, 451,170,304 params (319,836,160 trainable) |
| `save_drafter(model_or_sd, out_dir, config_dict, num_q=2, overwrite=False)` | `{"model", "config", "fingerprint"}` | fp32 safetensors (metadata `format: pt`) + `config.json`; strips wrapper prefixes; exactly 17 keys; never writes a `.bin` and refuses a dir holding one; re-reads and compares bitwise. Pass the raw dict returned by `load_drafter` (A0's `config.json`) |
| `load_frozen_head(base_model_path, device="cpu")` | `nn.Linear(4096, 32064, bias=False)` fp32, frozen | key `language_model.lm_head.weight` of the LLaVA-NeXT shards (or `lm_head.weight`); reads one slice, not the 7B |
| `load_frozen_embedding(base_model_path, device="cpu")` | fp32 `[32064, 4096]` | `language_model.model.embed_tokens.weight` |
| `frozen_head_from(spec_model, device=None)` | `nn.Linear` fp32 frozen | copy of a loaded SpecModel's `lm_head` (tiny model / loaded target) |
| `embedding_matches_base(model, base_model_path)` | `(bool, max_abs_diff)` | A0: `True, 0.0` |
| `tensor_sha256(t)` | hex | hashes dtype, shape and bytes |
| `frozen_checksums(model, head=None)` / `assert_frozen_unchanged(model, reference, head=None)` | dict / raises `RuntimeError` | G0.7: call at every save |
| `fingerprint(model_or_sd, dtype=None)` / `checkpoint_fingerprint(path_or_hub, dtype=None)` | hex | sha256 over the 17 tensors in key order; `dtype=torch.float16` to compare a live fp16 drafter with its fp32 file |
| `canary_input(config, seed=20261130, length=32, device, dtype)` | `(h [1, L, H], ids [1, L])` | seeded `randn` / `randint` |
| `drafter_canary(model, head, seed=20261130, length=32, dtype=torch.float16)` | hex of the fp16 logits | G0.12 for drafter jobs: deep-copies + casts when the model is not already in `dtype`; restores `last_img_hidden`, `stable_kv`, `tree_mask`. The value is kernel-dependent: record it on the GPU at stage 0 and compare on the same hardware |

Invariants: a drafter built by `load_drafter` has `state_dict().keys() == set(DRAFTER_KEYS)` (the RoPE
and tree buffers are non-persistent). `Model.forward` needs `init_tree()` only for `topK_genrate`;
`load_drafter` always calls it.

## 3. `features` (teacher-forced target pass, cache, labels)

### 3.1 `teacher_forced(spec_model, prompt_inputs, response_ids, *, loop_start=None, prompt_embeds=None, image_mask=None, sample_id=None, store_dtype=torch.float16, max_positions=None) -> FeatureSample`
- `prompt_inputs`: what `PromptSet.build_inputs(i, model_path, device)` returns (`input_ids [1, n]`,
  plus `pixel_values`, `image_sizes` for LLaVA-NeXT). `response_ids`: the gen_greedy trajectory, cut
  at the first EOS (a token after an EOS raises). `loop_start`: gen_greedy's value (response index of
  the earliest 8-gram occurring 3 times) or `None`.
- Does: `merge_inputs` (copy of `specgenerate`'s image merge) -> `reset_tree_mode` -> one
  `SpecModel.forward(inputs_embeds=..., past_key_values=None, output_orig=True)` -> clones -> the
  mismatch log `argmax p_t != z_{t+1}` for `t = n-1..N-2` -> cache. Asserts `n + m + 9 < rope_limit`
  (4096 for A0; override with `max_positions`).
- Returns tensors on the model's device (`.cpu()` to move). Target distributions are **not** stored.

### 3.2 `FeatureSample` (safetensors file per sample, ~18-28 MB at fp16)
| field | dtype / shape | meaning |
|---|---|---|
| `ids` | int32 `[N]` | `z` |
| `n` | int | prompt length |
| `image_mask` | bool `[N]` | `z_t` is an image token (unshifted) |
| `h_mask` | bool `[N]` | `h_t` is stored: `t <= N-2` and `z_{t+1}` is not an image token (`N-1-n_img` rows) |
| `h` | `store_dtype` `[n_h, H]` | the stored rows of `h` (after the final norm), in position order |
| `img_embeds` | `store_dtype` `[n_img, H]` | merged `inputs_embeds` at the image positions, in order |
| `loop_mask` | bool `[N]` | positions `>= n + loop_start` (all False without a loop) |
| `mismatch` | int32 `[k]` | positions `t` with `argmax p_t != z_{t+1}` (G0.6 counts `k / m`) |
| `meta` | dict | `sample_id, m, n_img, loop_start, eos_cut, mismatch_rate, hidden, store_dtype, image_token_id` |

Properties `N, m, L (= N-1), n_img, mismatch_rate`; `save(path)` / `FeatureSample.load(path, device="cpu")`.

`pair_frame(embed_weight, dtype=None, device=None) -> (h [1, L, H], emb [1, L, H], image_mask [1, L])`
builds exactly what `prefix_pass` and `topK_genrate` take: `h` with zeros at the dropped image pairs
(never read), `emb[t] = embed_weight[z_{t+1}]` for text and the cached image feature for image tokens,
and the unshifted mask over pair positions (`Model.forward` shifts it itself). `embed_weight` is the
drafter's frozen `embed_tokens.weight` (= the target table). `full_h()` gives `[1, N, H]` with zeros
where nothing is stored.

**Labels.** For a row `t in R` the soft label is `p_{t+1} = softmax(H h_{t+1})`; `h_{t+1}` is stored
for every `t in R` (`z_{t+2}` is a response token). Compute it per row chunk from
`full_h()[0, t+1]` or `h[h_mask-index]` with `unroll.checkpointed_rows` or the chunked head; do not
materialise `[|R|, 32064]` in one piece.

**Eligible roots.** `P^e = {p in P : p < n + loop_start}` is `~loop_mask[p]`; loop rows stay in the
per-token losses (PREREG v2 section 3.2).

### 3.3 Other functions
- `merge_inputs(spec_model, input_ids, pixel_values=None, image_sizes=None) -> [1, N, H]` (no grad):
  copy of spec_model_ours.py:351-391; text-only targets get the embedding lookup. **The LLaVA-NeXT
  branch has not been executed in this step (no GPU)**; stage 0's first run exercises it.
- `target_canary(spec_model, prompt_inputs, response_ids=()) -> hex` of the fp16 target logits (G0.12,
  target jobs). `image_token_id`, `model_device`, `rope_limit`, `cut_at_eos`, `find_loop_start`
  (same definition as `gen_greedy.loop_start`), `safe_name`.
- `extract(spec_model, items, out_dir, store_dtype, overwrite=False, log=print)`: items are dicts
  `{sample_id, inputs | inputs_fn, tokens, loop_start}`; writes `<out_dir>/<safe_name>.safetensors`
  and `index.jsonl` (`sample_id, file, n, m, n_img, mismatch, mismatch_rate, eos_cut, loop_start`);
  resume-safe; returns the pooled mismatch summary.
- Entrypoint (GPU, later): `python -m vispec.drafter_rl.features --loader drafter_rl --prompt-set
  <name> --trajectories <records.jsonl> --out-dir <dir> [--device cuda:0] [--shard i --num-shards k]
  [--canary-out canary.json]`. `--loader drafter_rl` calls `vispec.drafter_rl.prompts.load(name)`
  (data agent) and needs `sample_id(i)`, `build_inputs(i, model_path, device)`, `__len__`. Trajectory
  rows: `{"sample_id", "tokens" (EOS-cut), "loop_start"}` = gen_greedy's `records.jsonl`.

## 4. `unroll` (prefix pass, TTT unroll, chunked head)

### 4.1 `prefix_pass(model, h, emb, image_mask=None) -> Prefix`
`h, emb: [1, L, H]` from `pair_frame`; `image_mask: [1, L]` bool or None. One causal
`Model.forward(..., use_cache=True)` through the image branch (an all-False mask without an image:
identical numbers, and no in-place dummy update that would break autograd). Resets `tree_mask` first.
`Prefix.f0 [1, L, H]` (uncompressed frame, zeros at dropped pairs), `k0 / v0 [1, kv_heads, C, head_dim]`
(rotated keys / values of the compressed sequence), `pos0 [C]` long (original positions, strictly
increasing; `compressed_positions(image_mask, L, num_q)` computes it), `g [1, H]` (global image
feature, `model.last_img_hidden`), `L`. Gradients flow into all of them.

### 4.2 `ttt_unroll(model, prefix, emb, n, J) -> Unroll`
Steps `1..J` through `model.layers[0]` with the code_map section 4.3 mask (`ttt_mask`): step-0 keys with
`pos0 <= t-j`, the diagonal of every earlier step's block (its ancestor at `t-j+k`), itself.
- `Unroll.feats[j]`: `f^j` at rows `Q_j`, shape `[|Q_j|, H]`; `feats[0] = f0[0, n-1:N-2]`.
- `Unroll.t_lo[j] = n-1+j`; `steps` (`<= J+1`, fewer for short responses: a step with no row stops the
  unroll); `roots = m-1`; `keys[j-1] / vals[j-1]`: the rotated keys / values of step `j`,
  `[1, kv_heads, |Q_j|, head_dim]`, for a tree builder that wants the greedy ancestors' keys.
- Row `r` of `feats[j]` is position `t = t_lo[j] + r`, i.e. the level-`(j+1)` greedy node of root
  `p = n + r`, drafting `z_{t+2} = z_{p+j+1}`.
- `J = 8` covers 7x50 (8 levels). Memory per step: `|Q_j| x H` activations plus the layer's; keys are
  concatenated per step (`C + sum_k |Q_k| + |Q_j|` columns of mask, fp32).

### 4.3 Scores along the greedy path
- `path_logprobs(unroll, head_weight, ids, chunk=1024, compute_dtype=None) -> (logp, valid)`, both
  `[steps, m-1]`: `logp[k-1, p-n] = l_{p,k} = log q^{k-1}_{p+k-2}(z_{p+k})` (NaN where `valid` is
  False, i.e. `r >= m-1-j`). Differentiable through the chunked head.
- `cumulative_scores(logp, valid) -> S` with `S[k-1, p-n] = S_{p,k}` (the deployed cumulative score;
  T1: equal to `topK_genrate`'s within 2.4e-6 on the tiny model, image-compressed prefix included).
- `K_p(D) = min(D+1, N-1-p)` is the number of valid levels of row `p-n` (`valid[:, p-n].sum()` capped at `D+1`).

### 4.4 Chunked head (never materialises `[R, 32064]`)
- `ChunkedHead.apply(f [R, H], W [V, H], index [R, G] long, chunk, compute_dtype) -> (lse [R], picked [R, G])`:
  custom `autograd.Function`; forward and backward recompute the logits chunk by chunk
  (`grad_logits = softmax * g_lse + scatter(g_picked)`); gradients for `f` and, if it requires grad, `W`.
  `compute_dtype` (default `W.dtype`) is the matmul dtype; reductions run in fp32. Autocast is
  disabled inside, so pass `compute_dtype=torch.bfloat16` yourself when you want the bf16 head.
- `head_lse_gather(f, W, index, chunk=1024, compute_dtype=None)`; `head_logprobs(...) -> log q at index [R, G]`;
  `head_topk(f, W, k, chunk=1024, compute_dtype=None) -> (values [R, k], indices [R, k])` without
  gradient (children of a node = `head_topk(f_u, W, 8)`; then `head_logprobs(f_u, W, indices)` for
  differentiable `log q(c | u)` and `head_lse_gather` for the Gumbel-top-k denominators).
- `checkpointed_rows(fn, f, *extras, chunk=1024)`: sum of `fn(f[c], extras[c])` over row chunks under
  non-reentrant activation checkpointing, for V-wide per-row losses such as `l_V` (TVD + top-10
  Plackett-Luce): write `fn` for a chunk with plain autograd and let it recompute in backward.
- T14: values equal the naive head to 1e-12 (fp64); `torch.autograd.gradcheck` passes for `f` and `W`
  at chunk sizes 2 and 7 (R = 7); fp32 outputs for fp32 inputs; `compute_dtype=torch.float16` within 5e-2.

### 4.5 Building blocks for `tree.py`
For a node whose ancestors are the greedy nodes up to level `k` of root `p`, the attention context is:
`prefix.k0/v0` at columns `pos0 <= p-1`, then `unroll.keys[j-1][:, :, p-n]` for `j = 1..k-1` (the
ancestors at positions `p..p+k-2`), then the node itself at RoPE position `p+k-1` with input
`fc(cat(e(token), img_fc(cat(f_parent, g))))`, through `model.layers[0](x[None], attention_mask,
position_ids, past_key_value=(K, V), use_cache=True)`. `ttt_mask(pos0, t, j, block_lengths)` shows the
mask layout. Off-path beams need their own keys; everything is batchable along the query axis as long
as every query carries its own row of the mask.

## 5. What is not here
`objectives.py` (losses), `tree.py` (deterministic / stochastic builders), `train.py`, `replay.py`,
`eval_tau.py`, `eval_live.py`, `gate.py`, `probe.py`, `mechanism.py`, and the data modules
(`prompts.py`, `gen_greedy.py`, written by the data agent). Open issues are listed in
`vispec_data/drafter_rl/IMPLEMENTATION_NOTES.md`.
