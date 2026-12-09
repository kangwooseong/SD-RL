# `vispec.drafter_rl` OBJECTIVES + TRAIN API: `objectives`, `train`

Written 2026-12-02 (reduced scope of 2026-12-01). Verified on the CPU with the tiny model and a stub policy
(tests T6, T11 and the smoke `tests/drafter_rl/smoke_train_tiny.py`); nothing ran on a GPU and no real feature
file exists yet (stage 0 has not run). The CORE / TREE / EVAL maps are `API.md`, `API_TREE.md`, `EVAL_API.md`;
each module's docstring is the authoritative public API.

## 1. `objectives` (lib)

| function | notes |
|---|---|
| `ARMS` | `S2 / S4 / R2` at 3x30 (`kind` s2 / soft / pg), `S4d / R2d` at 5x40 |
| `step_weights(decay, n_steps=8)` | `w_j = decay ** j`, j = 0..7 (0.8 registered; 1.0 uniform) |
| `vispec_token_loss(f, h_next, W, *, student_W=None, compute_dtype=None, topk=10) -> [R]` | ℓ_V of main_mtp.py:383-407 per row: `10 * L1(softmax(student), softmax(label)) + 0.1 * (-Σ_{m=1}^{10} [s_m - log Σ_{m'>=m} exp s_{m'}])` over the label's top-10 tokens (reversed `logcumsumexp`). Student logits `f @ student_W.T` in `compute_dtype` (bf16 under training), label logits `h_next @ W.T` in fp32; autocast disabled inside |
| `vispec_loss_sum(f, h_next, W, *, chunk=1024, ...)` | sum over rows, row-chunked under `unroll.checkpointed_rows` (the [r, V] logits are recomputed in backward) |
| `s2_loss(un, full_h, W, weights, *, student_W, compute_dtype, chunk) -> (L_S2, info)` | `Σ_j w_j mean_{t∈R_j} ℓ_V(H f^j_t; p_{t+1}) / Σ_j w_j` over `j < min(len(weights), un.steps)`; row t of step j takes the label `full_h[0, t+1]`; a sequence without rows (m = 1) gives 0 (no graph) |
| `sequence_roots(sample, sample_id, seed, epoch, max_roots=64)` | P_s = `tree.sample_roots(tree.eligible_roots(sample), ...)` |
| `soft_tree_term(model, prefix, un, W, ids, roots, D, T, beta, *, top_k, chunk, entry_chunk, compute_dtype, construct_fp32, checkpoint_levels) -> (mean Ã, info)` | S4: `build_trees(grad=True)` (discrete choices on detached values, competitor scores on the graph) then `tree.soft_margins`; `construct_fp32=True` builds without gradient in fp32 / TF32 and recomputes the realised trees with `fixed=` (G0.13 fallback). info: n_roots, A_det, A_tilde, stop causes |
| `nested_cut_advantages(A_det [R], rewards [R, K, 1 + K']) -> (A_set [R, K], A_cut [R, K, K'], Rbar [R, K])` | column 0 of `rewards` = the deterministic cut of the set; `A_{i,m} = r_{i,m} - mean_{m' != m} r_{i,m'}` (over the 1 + K' cuts), `R̄_i = mean_{m>=1} r_{i,m}`, `A_i = R̄_i - (A_det + Σ_{l != i} R̄_l) / K`; no gradient |
| `tree_pg_term(model, prefix, W, ids, roots, D, T, beta, *, K=8, n_cuts=32, seed, top_k, chunk, entry_chunk, compute_dtype, construct_fp32, checkpoint_levels) -> (PG_tree, info)` | R2: T_0 = `build_trees(grad=False)`; K sets per root in one `build_trees(stochastic=Stochastic(beta, seed, cut=False), sample_index=0..K-1, grad=True, beta=beta)` (children and beams sampled, the set's own cut deterministic = c_{i,0}); `sample_cuts(tb, K', seed, beta)` + `cut_logprob`; `PG = mean_p [(1/K) Σ_i sg(A_i) (logpi_children + logpi_beams)_i + (1/(K K')) Σ_{i,m} sg(A_{i,m}) log pi(c_{i,m} | B_i)]`. info: A_det, A_sampled (m >= 1), A_sampled_with_det_cuts, exploration_cost = 1 - A_sampled / A_det, advantage_share (roots with any non-zero advantage), roots_with_advantage, mean |A|, pg |

T6 (`tests/drafter_rl/test_t06_tree_estimator.py`): on `common_train.StubDrafter` (features = a logit table θ [V, H],
root feature θ_r, `W = eye(V, H)`) the mean surrogate gradient over 20,000 sampled sets (50 calls × 50 roots × K = 8,
K' = 32) matches the autograd gradient of the exact enumeration `common_train.exact_J` (every tree in the support:
PL children, PL level-2 beams, frontier-PL cut, A-hat): D = 1 / V = 6 and D = 2 / V = 3 toys, relative error 0.023,
cosine 0.9998 (registered < 5 %, > 0.98); the enumeration's gradient equals central finite differences to 1e-9.

## 2. `train` (entry: `python -m vispec.drafter_rl.train`)

### 2.1 Command line (one run per device)
```
--arm {S2,S4,R2,S4d,R2d} --lr PEAK [--lam L] [--beta 0.5] [--w-decay-j 0.8] [--seed 0] [--steps 2000] [--warmup 100] [--screening]
--device cpu|cuda:N --out DIR --checkpoint DIR|hub --base-model-path DIR|hub --features TRAIN_FEATURES --manifest train.json
[--v-features V_FEATURES --v-manifest v.json --probe-manifest probe.json --a0-v-replay DIR --a0-probe A0_PROBE.json]
[--v-steps 1000,1500,2000] [--probe-steps 0,1000,2000] [--save-steps ...] [--v-dmax 8] [--v-max-new-tokens 512] [--eos-id 2] [--eval-dtype float16]
[--accum 6] [--unroll-steps 8] [--max-roots 64] [--probe-max-roots 64] [--K 8] [--n-cuts 32] [--chunk 1024] [--entry-chunk 128] [--construct-fp32] [--no-checkpoint-levels]
[--compute-dtype auto|bfloat16|float32] [--no-autocast] [--grad-clip 0.5] [--ratio-every 500] [--log-every 10] [--last-every 100]
[--workers 2 --prefetch 2] [--workers-cpu 0] [--limit-train N] [--no-resume] [--stop-at-step N] [--trial LABEL]
```
`--screening`: half-Train (the first half of every task's manifest list), 500 steps, warmup 25, V at 500 with dmax 3, no
probe. Main runs: 2,000 steps, warmup 100, V at 1,000 / 1,500 / 2,000 with dmax 8 (3x30 and 5x40 tau; the rollout
cap is 512 as registered, the V trajectories hold 521 tokens), probe at 0 / 1,000 / 2,000 for S2 / S4 / R2 only (the
step-0 probe is copied from `--a0-probe` when given, after checking its settings and fp16 fingerprint), saves
`step_2000` + `final` (+ `--save-steps`). The probe's P_s is `--probe-max-roots` (64) roots, independent of
`--max-roots` (the memory fallback changes the training roots only). Resume is automatic from `<out>/ckpt/last`.
Review fixes of 2026-12-02: defaults `--v-max-new-tokens` 521 -> 512, main `--v-dmax` 5 -> 8, probe roots decoupled
from `--max-roots`, `--a0-probe`, no probe for S4d / R2d, no intermediate checkpoints.

### 2.2 What a step does (`Trainer.train_step`, `Trainer.sequence_loss`)
Per sequence: `pair_frame` (fp32) → `prefix_pass` → `ttt_unroll(J = unroll_steps - 1)` → `s2_loss` (labels from
`full_h`) → for S4 / R2: `sequence_roots` (seed, epoch) and the tree term (R2's noise seed `hash64("train|seed|attempt|step|micro")`)
→ `(L_S2 - λ term) / 6` backward → `clear_module_state` (tree_mask, last_img_hidden, stable_kv). Per step: lr from
`lr_at` (linear warmup, cosine to 0.1×), global grad norm (before and after `clip_grad_value_(0.5)`), AdamW step,
`train_log.jsonl` row (loss, l_s2, term, grad norms, lr, seconds, data wait, rows, n_roots, A_det / A_tilde /
A_sampled, advantage_share, exploration_cost, ratio). At step 0 and every `--ratio-every` steps the S2 gradient is
accumulated separately (a second backward per sequence) and `ratio = ||λ grad term|| / ||grad L_S2||` over the 6
sequences is logged. R2 / R2d: `advantage_share_first_100` (roots with a non-zero advantage over steps 0..99) in
the log at step 100 and in `summary.json` (the β-fallback input of v3 §5).

### 2.3 Hooks (`Hooks` interface; `DefaultHooks`)
- `v_replay(trainer, step)`: `replay.replay_set(eval copy in --eval-dtype, batched builder, dmax --v-dmax)` into
  `<out>/v/step_<N>/`, `tau_by_task` at 3x30 (and 5x40 when dmax ≥ 5), V-score = geometric mean over tasks of
  tau(arm) / tau(A0) with the reference from `--a0-v-replay` or the initial checkpoint replayed once into `<out>/v_a0`
  (written to `<out>/v/step_<N>.json`; `state.v_scores[step]`). A 3x30 V-score below 0.95 triggers the rescue.
- `probe(trainer, step)`: `probe.run_probe` on the probe ids (features from `--features`) at the arm's budget and β,
  16 trees, seed 20261130, roots at (`--seed`, epoch 0) = the training roots of epoch 0; `<out>/probe/step_<N>.json`
  (probe.py's own schema with `meta.label = <arm>@<step>`).
- Tests pass a stub (`Hooks` subclass) to the `Trainer(args, hooks=...)` constructor.

### 2.4 Files written under `--out`
`run.log`, `train_log.jsonl`, `summary.json` (config, V-scores, probe summaries, fingerprints, frozen checksums,
seconds/step, data-wait share, the run line, `advantage_share_first_100`, rescue log, "seed variance not estimated"),
`ckpt/step_<N>/`, `ckpt/final/`, `ckpt/last/` (each: `model.safetensors` + `config.json` through `drafter_io.save_drafter`
with the strict reload and a fingerprint check, `train_state.pt` = counters + optimizer + RNG, `state.json`), `v/`, `v_a0/`,
`probe/`. The run line: `[run] device=... per_device_batch=1 effective_batch=6 precision=[...] s/step=... data_wait_share=...`.

### 2.5 Rescue and resume
NaN / Inf loss or gradient, or a 3x30 V-score < 0.95 at a V step: the first attempt's `ckpt/` and `train_log.jsonl`
are moved to `attempt1_diverged_*`, the initial checkpoint is reloaded, the optimizer rebuilt at half the peak LR,
counters reset (`attempt = 2`, logged in `summary.rescue_log`); a second divergence raises. `ckpt/last` is written
every `--last-every` steps and at every save / hook step; a new process with the same `--out` resumes from it
(same arm required) and reproduces the uninterrupted run exactly on the CPU (T11).

## 3. Tests and fixtures
| file | what |
|---|---|
| `tests/drafter_rl/common_train.py` | `StubDrafter`, `stub_prefix`, `stub_ids`, `exact_J` (vectorised enumeration), `make_tiny_checkpoint` (tiny drafter as a `drafter_io` checkpoint + a one-file base dir with `lm_head.weight`), `make_tiny_dataset` (Train / V / probe FeatureSample files, index.jsonl, manifests), FD helpers |
| `test_t06_tree_estimator.py` | T6 (above) + the advantage formula on a hand table + the sampled trees' conventions |
| `test_t11_lr0.py` | T11-LR0: LR = 0 steps of S2 / S4 / R2 leave the 17 tensors bitwise unchanged (checkpoint fingerprint = initial); a run stopped at step 2 (`--stop-at-step`) and resumed reproduces the 4-step loss sequence exactly and the final fingerprint; a stub V-score of 0.5 triggers one rescue at half LR |
| `smoke_train_tiny.py` | `python tests/drafter_rl/smoke_train_tiny.py [--arms S2,S4,R2,S4d,R2d] [--steps 4] [--extra "--compute-dtype bfloat16"]`: the command line with V and probe hooks on tiny data; prints losses, s/step, V tau / V-score, probe summaries, ratio, advantage share |

## 4. Not executed here (GPU stage)
Fused AdamW, TF32, bf16 autocast on CUDA (the CPU bf16-autocast smoke passed for all arms), pinned 2-worker loading,
the real A0 / 7B head, `--a0-v-replay`, memory at 64 roots × K = 8 (use `--entry-chunk` / `--max-roots 32`, the v2 §4.2
fallback), `--construct-fp32` on real trees. The gate's mechanics input (E10) is assembled from the per-run
`probe/step_<N>.json` files and `summary.json` by `python -m vispec.drafter_rl.assemble_gate_inputs mechanics`
(`selection` writes `selection.json`, `cost` the cost-overrun projection); see HANDOFF.md.
