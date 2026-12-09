# G1: T = 1 traces for ViSpec tree control. Build, smoke and launch (2026-12-08)

Question (G1). At T = 1 the acceptance is much more dispersed than at T = 0: 11.7 / 14.6 / 21.3 % zero-accept cycles
vs 2.1 / 3.4 / 4.2 %. Does that create headroom where RL beats a rule tuned at T = 1?

Status. Code built and smoke-tested. The GPU chain (T = 1 trace of 400 prompts, then the T = 1 / T = 0 profile) was
launched at 14:05 UTC and is running. No full-data result exists yet. The CPU analyses below have only been run on the
smoke data (2 prompts per dataset), where their numbers mean nothing.

## 1. Coupling: does one sampled trace replay every budget exactly at T = 1?

**It holds, in distribution.** It does not hold pathwise. Code read: `vispec/model/utils.py` 415-493 (`evaluate_posterior`), 496-593
(`update_inference_inputs`), 265-327 (`initialize_tree`), 39-55 (`prepare_logits_processor`),
`vispec/model/cnets_ours.py` 1048-1290 (`topK_genrate`), `vispec/model/spec_model_ours.py` 258-600 (`specgenerate`).

What ViSpec does at T > 0:

- **Target distribution.** `specgenerate` calls `prepare_logits_processor(temperature, top_p=0.0, top_k=0.0)`. At T = 1 the
  processor list is empty: no temperature warper (T == 1), no top-p (0 < 1e-8), no top-k. So p = softmax(logits) in
  float16.
- **Draft tree.** `topK_genrate` is a deterministic function of the committed prefix: top-k of the draft log-softmax,
  with no sampling. `logits_processor` changes only the row order of `retrieve_indices`, which are sorted by node index
  (cnets_ours.py:1257-1269). Siblings are distinct, being the top-k of one distribution. A smaller budget's tree is a
  subset of the dmax tree.
- **Verification.** For depth i = 1, 2, ..., the verifier takes the children of the accepted node in row order and
  draws r ~ U(0,1) (`uni_dist`). It accepts child x iff r <= p'(x) (utils.py:477-480, `acp = px`). The draft
  probability q is never read. On rejection it sets p'(x) = 0 and renormalises (486-487). If every child is rejected,
  the next token is drawn from that residual (`sample_p = gtp`, 489-490, then `multinomial` at 551). If a leaf or full
  depth is reached, the next token comes from p at that node (492).
- **Telescoping.** P(accept c_k) = p(c_k), and the residual is p restricted to the non-children. This is exactly "draw
  y ~ p and descend to the child equal to y; otherwise y becomes the next root".

Hence:

- The output is a sample from the target, whatever budget is used.
- A cycle's accepted length is the longest prefix of the sampled continuation that is a root-to-node path in that
  budget's tree.

This is SpecRouter Prop. 2 / App. D.1. The local copy (review scratchpad `arx/txt/2612.00644.txt` ~lines 1985-1992)
states it explicitly for trees with distinct siblings, not only chains.

Consequences:

- A trace recorded along a target-sampled trajectory replays any (depth, size) budget, and any causal policy, with the
  same joint law of (output, cycle boundaries, accepted lengths) as live decoding.
- Within a trace, all budgets and policies share one trajectory. This gives common random numbers, so paired comparisons
  have low variance.
- The requirement on the policy: its decision at a cycle may use only the committed prefix and past observations, not
  the future sampled tokens. The rule, the PPO and the supervised policy satisfy this.

Where the claim fails or needs care:

1. **Not pathwise.**
   - A live run with a given seed consumes random numbers differently for every budget: one `uni_dist` cell per
     (path, depth), plus `multinomial`. Live and simulated trajectories therefore differ, and only distributions can be
     compared (consistency_t1.py does this).
   - For the same reason, `sweep.py`'s reseed-0 A/A replays one sample while other budgets draw new ones (review C4).
2. **float16 uniforms: the live verifier is slightly more accepting than p(x).**
   - Measured on GPU 4 (`fp16_rand_check.py`, torch 2.7.0, 5.4e8 draws): P(r = 0) = 2.44e-4 (= 2^-12).
   - P(r <= p) - p = +2.4e-4 for p <= 0.01, and +4.6 to 4.9e-4 for p in 0.5-0.999. fp16(0.9999) = 1.0 is always accepted.
   - Each tried child is therefore accepted with probability about p(x) + 3e-4, and children with p(x) = 0 in float16
     with 2.4e-4. This is a tiny losslessness violation of live ViSpec.
   - Expected effect on the mean accepted length: below 0.5 %, unmeasured.
   - With top-p or top-k enabled, the r = 0 case would accept tokens outside the nucleus.
3. **Renormalisation.**
   - `gtp = gtp / gtp.sum()` runs in float16 (relative error about 1e-3).
   - The first `gtp[xi] = 0` writes into a view of `logits_p`. That is harmless: the row is reused only as the residual.
4. **Residual after all siblings are rejected.** This case is handled correctly (`adjustflag` path). The reset of
   `adjustflag` at every depth is also correct for the "accepted after rejections, then leaf" case.
5. **top-p / top-k / other temperatures.**
   - These are not used by ViSpec's T = 1 default. If enabled, the coupling still holds with p replaced by the warped p,
     provided the trace uses the same processor. It does: the same `logits_processor` reaches the root-only
     verification.
   - `RepetitionPenaltyLogitsProcessor` cannot be used at all: it is called with `input_ids=None`.
6. **Numerical differences.**
   - Live computes p at tree nodes, and the hidden states fed to the draft, in a tree-attention forward. The trace
     computes them in root-only forwards along the committed path. The two agree up to fp16 kernel differences.
   - At T = 0 such differences flip near-tie argmaxes. At T = 1 they only perturb probabilities.
7. **One trajectory per prompt is one sample.**
   - Absolute per-prompt numbers carry sampling noise in output length and acceptance; paired differences on a trace do
     not.
   - The hindsight rungs (myopic clairvoyant, DP oracle) know the realised sample. They are therefore looser bounds at
     T = 1 than at T = 0.
   - The bound relevant to a predictor would be an expected-label oracle, sum over nodes of the product of p_T along the
     path. That needs p_T at every tree node, i.e. a full-tree target forward per position. This was not recorded; the
     trace stores p_T only for the first level (`tgt_child_p`).
8. **ViSpec's T > 0 branch cannot verify a root-only tree.**
   - `adjustflag` is assigned only inside the depth loop, so a [1, 1] candidate matrix raises `UnboundLocalError`. The
     first smoke run hit this.
   - `trace_t1.posterior_hook` returns, for that case only, what the branch would compute: (0, 0, softmax(logits)[0, 0]).
     It is an in-process monkeypatch; no file under `vispec/` was changed. Real trees still go through the original.

## 2. What was built (all in this directory; nothing under `vispec/` modified)

| file | role |
|---|---|
| `trace_t1.py` | Copy of `vispec/motivation/trace.py` with these changes: `temperature`; `torch.manual_seed(seed)` before every prompt, seed = sha256("base:dataset:sample_id:seed_index") mod 2^31, stored in every npz and index row with base_seed, seed_index and temperature; a cheap p_T summary after every root (`tgt_child_p` [P, 8], `tgt_entropy`, `tgt_top1_p`, `tgt_next_p`); the root-only fix; multi-dataset item lists; `--stop-at` guard. |
| `profile_t1.py` | `CycleProfiler` plus the number of leaves and the depth of every verified tree. Passes per prompt: T1 default 3x30, T1 random x2, T0 random (same budget sequence as T1 random 1), T0 default. Budgets: depth 1-6 x total_token 10-60. |
| `run_t1.py` | GPU entry point (`--stage trace|profile`). Prompts are the 400 bench prompts that have T = 0 traces in `vispec_data/motivation/main`, labelled with `results/2026-11-25_oracle_rl/splits.json` (train 230 / val 53 / test 71). The 46 TextVQA prompts with a T = 0 trace but no split are labelled `unused`. Trace order: val, test, unused, train, datasets round-robin. |
| `sim_t1.py` | CPU library. Cost matrix C[p, b] = tree_part(d, m, L) + verify(m, ctx, a+1, L) + draft_fixed(a+1). L is the number of leaves of each budget's tree, computed from the stored scores and parents. With the base cost form it reproduces `simulate.rollout_time` exactly (max abs difference 0). Also: T = 1 cost fits (base / ntok / ext / ext2 / auto), DP oracle, myopic clairvoyant, rule, and a stratified bootstrap. |
| `cost_t1.py` | Cost-model report: fits, per-size T1 - T0 verify overhead, drift of the 11-23 model. |
| `consistency_t1.py` | (c) Simulated 3x30 vs live T = 1 logs, with the T = 0 reference and the Prop. 2 first-level coupling test. |
| `ladder_t1.py` | (a) The ladder (36 budgets): default, best fixed (val and CV), rule re-tuned at T = 1 (val and CV), myopic clairvoyant, DP oracle, and planning share (full request and decode per token) with 95 % CIs. `--t0` adds the same ladder on the T = 0 traces of the same prompts and applies the T = 0-tuned rule at T = 1. |
| `rl_t1.py` | (b) Rule re-selected at T = 1 on val. The T = 0 threshold (0.1) applied at T = 1. Trace-PPO through `oracle_train.train_one` (oracle reward): warm start from the T = 1 rule (`initial_threshold` path), and cold start from random init; 300 updates each, seeds 0,1,2, validation selection. A one-cycle supervised stopper fitted by backward regression on exact labels (Longstaff-Schwartz; same 5 features and depth 1-6 at total_token 20 as the PPO; basis and margin selected on val). Also fixed20, default, myopic and DP clairvoyant. Evaluated on test + unused (117 prompts) with a dataset-stratified paired bootstrap vs the T = 1 rule (95 % and 90 % CI, TOST at +-1 %), per-dataset numbers, decision agreement and depth-only planning share. |
| `smoke_checks.py` | npz fields and seeds, same-seed reproducibility, leaves vs ViSpec's selection code. |
| `fp16_rand_check.py` | The float16 uniform measurement in §1.2. |
| `launch.sh` | The GPU chain. |

Data:
- `vispec_data/review_20261208/g1_t1/main/<dataset>/trace/*.npz` plus `index.jsonl`
- `vispec_data/review_20261208/g1_t1/main/<dataset>/cycles_t1.jsonl`
- smoke: `.../g1_t1/smoke`, `.../g1_t1/smoke_rep`

## 3. Smoke results (GPU 4, 13:53-14:05 UTC)

**Trace**: 8 prompts (val + test per dataset), T = 1, dmax 6, 392 candidates per position.
- 2,047 positions in 2.4 min. GPU part about 44-56 ms per position, plus about 3-4 s per prompt (image, prefill, npz).
- Peak reserved 21.0 GiB; nvidia-smi showed about 21.1-21.8 GB.
- In-script checks passed: no cycle accepted a draft token; roots[:-1] == output; one verification per token.
- `smoke_checks.py`: ALL CHECKS PASSED.
  - Fields and seed hashes are correct.
  - Outputs diverge from the greedy T = 0 output at token 0-7, so sampling is active.
  - Mean p_T of the sampled token is 0.45-0.78.
  - Leaves agree with ViSpec's own selection code in 2,785 of 2,808 (position, budget) cases. All 23 disagreements are
    trees with tied scores (torch.topk tie order).
- Same base seed in a separate process (`smoke_rep`): identical trajectories, 246/246 and 7/7 tokens. The main run
  reproduced them again (coco 9686 → 246 tokens, sqa 517 → 7, textvqa 37120 → 264).

**Simulated 3x30 vs live T = 1** (`smoke_out/consistency_smoke.md`; only 2 prompts per dataset, so indicative only):

| dataset | zero-accept: sim (2 prompts) | zero-accept: live (all 100) | mean accepted: sim (2 prompts) | mean accepted: live (all 100) |
|---|---:|---:|---:|---:|
| COCO | 9.3 % | 11.7 % | 2.43 | 2.39 |
| TextVQA | 17.0 % | 21.3 % | 1.91 | 1.79 |
| SQA | 20 % (5 cycles) | 14.6 % | — | — |
| DocVQA | 19.5 % | no live log | — | — |

- Coupling test, realised vs Prop. 2 expected first-level acceptance on the same trajectories: COCO 0.883 / 0.880,
  TextVQA 0.840 / 0.819, DocVQA 0.821 / 0.832, SQA 0.943 / 0.965 (35 positions). These are within about 1.3 binomial SE;
  the bootstrap CIs from 2 prompts are not meaningful.
- T = 0 reference, same code, 100 prompts:
  - sim vs live zero-accept 2.7 / 2.1, 4.7 / 3.4, 4.4 / 4.2 %;
  - mean accepted 3.29 / 3.33, 2.78 / 2.82, 2.94 / 2.94.
  - So at T = 0 the simulator reads 0.2-1.3 pp more zero-accept cycles and up to about 1.3 % fewer accepted tokens than
    live.
- Decode time per cycle, sim with the smoke T = 1 cost vs live (11-28, other GPUs): +2.9 / +3.9 / +2.2 % (COCO / SQA / TextVQA).

**Profile** (exclusive): 4 prompts × 5 passes in 2.0 min, peak reserved 23.6 GiB.
- Default 3x30 verify time, T1 vs T0 on GPU 4: 31.8 vs 31.3, 30.0 vs 29.2, 32.9 vs 32.3, 33.1 vs 32.4 ms. The T = 1
  overhead is +0.5 to +0.9 ms per cycle.
- Median T1 - T0 verify by size grows from about +0.3 ms (10 tokens) to +1.3-1.7 ms (50-60 tokens).
- The 11-23 T = 0 model predicts today's GPU-4 T = 0 verify within ±0.6 % and draft within -1.3 to -3.4 %.
- With 1 prompt per dataset the leaves coefficient is not identifiable (about 0, sometimes negative). The `auto` form
  therefore uses `ext` only if its leaves weights are >= 0, and otherwise `ntok` (verify = v0 + v1 size + v2 ctx + v3
  committed tokens).

**CPU analyses on smoke / stand-in data**:
- `ladder_t1.py`, `consistency_t1.py` and `cost_t1.py` ran on the smoke run.
- `rl_t1.py` ran on the smoke traces with a throwaway split, and on the T = 0 traces as a stand-in (400 prompts, 20
  updates: 61 s in total).
- On the T = 0 stand-in (first 40 SQA traces), the ladder gives an SQA planning share of 2.36 / 4.38 %, close to the
  review's 2.41 / 4.39 % on all 100.

## 4. Launched

```
cd /ceph_data/jsh030809/SD-RL
nohup setsid bash results/2026-12-08_vispec_rl_review/g1_t1/launch.sh \
    > results/2026-12-08_vispec_rl_review/g1_t1/logs/launch.log 2>&1 < /dev/null &
```

- Started 2026-12-08 14:05:48 UTC. PGID **2689940** (in `launch.pgid` and `logs/launch.pgid`).
- Step 1, trace:
  - `gpu4_run.sh shared ... run_t1.py --stage trace --out-root vispec_data/review_20261208/g1_t1/main --stop-at 2026-12-09T00:30`
  - 400 prompts, one process, about 21 GiB peak (leaves about 26 GB of GPU 4 free).
  - Log: `logs/trace_main.log`.
  - About 112k positions at about 46 ms each plus about 4 s per prompt. **Expected end about 16:10-16:20 UTC**; the
    first in-run ETAs were 119-129 min.
- Step 2, profile:
  - `gpu4_run.sh exclusive ... run_t1.py --stage profile --profile-prompts 10 --profile-passes 5 --stop-at 2026-12-09T02:40`
  - 10 train prompts per dataset. Peak about 24 GiB. Log: `logs/profile_main.log`.
  - About 20-25 min once it holds the exclusive lock. **Expected end about 16:40 UTC** if no other GPU-4 job holds the
    lock. An exclusive G2 job could run before it, since both wait on the same lock.
- Completion marker: `logs/FINISHED` (`trace_rc=… profile_rc=…`).
- `--stop-at` guarantees no new prompt starts after 00:30 (trace) or 02:40 (profile) UTC. Because of the trace order, a
  cut only shortens the train split.
- G2's exclusive live runs cannot start while this shared trace holds GPU 4 (about 2 h).

Progress:
```
grep '^\[trace-t1\]' results/2026-12-08_vispec_rl_review/g1_t1/logs/trace_main.log | tail -2
grep '^\[profile-t1\]' results/2026-12-08_vispec_rl_review/g1_t1/logs/profile_main.log | tail -2
cat results/2026-12-08_vispec_rl_review/g1_t1/logs/launch.log; ls results/2026-12-08_vispec_rl_review/g1_t1/logs/FINISHED
```
- Stop: `kill -- -2689940`.
- Resume: rerun the same `nohup setsid bash .../launch.sh ...` line. Finished prompts and passes are skipped (index /
  cycles files). A killed prompt is simply redone.
- More data if GPU time remains: a second sampled trajectory per prompt can be added with `--seed-index 1` (same
  command as step 1, about 2 h). The analysis scripts read seed_index 0 only, so using it needs a loader change.

## 5. Analysis commands (CPU, after `logs/FINISHED`)

```
cd /ceph_data/jsh030809/SD-RL
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
G=results/2026-12-08_vispec_rl_review/g1_t1
nice -n 10 .venv/bin/python $G/cost_t1.py --out $G/out/cost.json                              # ~10 s; check auto_choice / leaves weights
nice -n 10 .venv/bin/python $G/consistency_t1.py --cost-source gpu4_t1 --out $G/out/consistency.json   # (c) ~1-2 min
nice -n 10 .venv/bin/python $G/ladder_t1.py --cost-source gpu4_t1 --t0 --out $G/out/ladder.json        # (a) ~3-6 min
nice -n 10 .venv/bin/python $G/rl_t1.py --cost-source gpu4_t1 --updates 300 --seeds 0,1,2 --out $G/out/rl   # (b) ~10-20 min
# sensitivity / references
nice -n 10 .venv/bin/python $G/ladder_t1.py --cost-source motivation_t0 --out $G/out/ladder_t0cost.json   # T=1 traces, T=0 cost
nice -n 10 .venv/bin/python $G/rl_t1.py --t1-run vispec_data/motivation/main --cost-source motivation_t0 \
    --updates 300 --seeds 0,1,2 --out $G/out/rl_t0_reference                                               # identical code at T=0
```

- Each writes `.json` plus `.md` (rl: `summary.json`, `summary.md`, `curves.json`).
- Partial data works: the scripts use whatever traces exist.
- Before the profile exists, use `--cost-source motivation_t0`, or the smoke cost:
  `--cost-source vispec_data/review_20261208/g1_t1/smoke/<ds>/cycles_t1.jsonl`, one dataset at a time.

**Reading the result.**
- RL is justified at T = 1 only if PPO (warm or cold) beats the T = 1 rule by >= 2 % with a 95 % CI above 0 on the 117
  held-out prompts, and also beats the supervised stopper. This is the bar of review C4.
- A planning share well below 10 % again means the oracle's edge is information about the sample, not planning.
- Compare with the T = 0 reference run of `rl_t1.py`.

## 6. Not verified / caveats

- **Cost model.**
  - The full-run cost model comes from 10 train prompts per dataset on GPU 4 today. The leaves term is only kept if
    physically plausible.
  - The profile's per-cycle CUDA syncs make simulated cycles about 2-4 % slower than live (smoke).
  - Prefix times (vision + prefill) come from the 11-23 T = 0 profile on other A6000s: per prompt, temperature
    independent.
- **Live T = 1 reference.** Only the 11-28 upstream logs exist: 3x30, seed 0, 100 prompts for COCO / SQA / TextVQA, no
  DocVQA. They are a different sample from the traces.
- **fp16 bias.** Its effect on live acceptance (§1.2) was not measured directly.
- **Clairvoyant rungs.** At T = 1 they include sampling luck, so their gap to the rule overstates what any causal or
  expected-label policy could reach.
- **Supervised stopper.** It is not `value_train`'s 16-preset policy; it uses the PPO's own observation and action
  space, which makes it the matched supervised rival.
- **Prompt sets.** Only one sampled trajectory per prompt. Train / val / test are the 11-25 splits (image-hash groups).
  The 46 unused TextVQA prompts were already scored at T = 0 by the review, but never at T = 1.
