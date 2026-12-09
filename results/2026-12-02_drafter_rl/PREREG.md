# Drafter-RL gate: pre-registration v3 (reduced scope)

Written 2026-12-01. **Status: draft v3, not frozen.** It replaces `PREREG_draft_v2.md` (left unchanged) under the
user's decision of 2026-12-01 (§15, entry 1): remove the repeated controls, keep a smaller scope, and show with
experimental results that RL was applied, why it was applied, what the evidence is, and what came out. Every v2
definition that still applies is kept; the reductions, the new §1.5 ("Why RL") and the change log are the only
additions. Facts come from `design/code_map.md`, `design/data_plan.md`, `design/literature.md`,
`design/critique_checks.json` and the design A/B JSON files, all in `vispec_data/drafter_rl/design/`. No GPU was used
to write it and no repository file was changed. Paths are relative to `/ceph_data/jsh030809/SD-RL`.

**Freezing (§12.4).**
1. Review this draft.
2. Copy it to `vispec_data/drafter_rl/PREREG.md`, together with `gate_config.json`, which holds every number in §4–§8.
3. Hash both with the code before the first screening trial.

After that, log every change in §15 with its UTC time and reason.

---------------------------------------------------------------------------------------------------

## 0. Summary

**Question.** Train the ViSpec drafter of LLaVA-1.6-Vicuna-7B with a policy gradient through the deployed EAGLE-2
tree, with accepted length as the reward and decoding kept lossless. Hold prompts, response tokens, optimizer steps
and the supervised anchor equal. Then ask: does the RL arm R2 beat its supervised twin S4 (the same selection events,
relaxed instead of sampled) in held-out acceptance length τ by ≥ +5 % on ≥ 2 of the 4 bench sets at 3x30, T=0? The
depth pair S4d/R2d asks the same at 5x40.

**Arms.** One training seed each (seed 0). Every trained arm starts from the released head A0 and trains for 2,000
optimizer steps × 6 sequences (12,000 sequence passes) on 6,000 in-domain, bench-template prompts with about 1.31M
T=0 response tokens.

| arm | what it is | role |
|---|---|---|
| A0 | released head, no training | reference |
| S2 | inference-exact own-feature TTT unroll, J = 8 | supervised anchor of every other arm |
| S4 | S2 + soft deployed-tree acceptance Ã, β = 0.5 | the supervised relaxation of tree selection |
| R2 | S2 + policy gradient through the stochastic EAGLE-2 tree, K = 8, K′ = 32, β = 0.5 | the RL protagonist |
| S4d / R2d | S4 / R2 with the tree terms at 5x40 | depth route |

**Tuning.** 2 screening trials per arm: S2 an LR grid of 2; S4 and R2 the same λ grid of 2 at S2's selected LR and
w_j. Half-Train, 500 steps, selection by V-score on the 200-prompt split V. S4d and R2d copy S4's and R2's settings.
6 trials in all.

**Endpoint.** τ at 3x30 (and 5x40), T=0, bench 4 × 100 prompts: bonus excluded, cut at EOS by the registered
root-token rule (§2.3), pooled over prompts.
- **Source.** An fp16 replay of the deployed tree on fixed target trajectories, used only if it matches EOS-cut live
  τ within 1.0 % (G0.8); otherwise live τ is the endpoint.
- **Interval.** Paired prompt-cluster bootstrap, 10,000 replicates. **Seed variance is not estimated** (one training
  seed per arm). Every report states this.
- **Sensitivity.** Every gating Δ is also computed with each prompt's final cycle removed.

**Gates.**
- **G0 validity subset** (tests; G0.3; G0.5; G0.6; G0.8; G0.13). A failure is INCONCLUSIVE, never KILL.
- **G1.** The best trained arm reaches A0 + 2 % pooled.
- **G2.** GO-candidate: R2 ≥ S4 + 5 % with a paired-bootstrap LB > 0 on ≥ 2 sets, no set below −1 %. KILL: R2 below
  +2 % on every set, and the mechanics check passed (R2's own objective J_β rose on the probe). GRAY: anything else;
  GRAY is terminal in this gate.
- **Depth route.** The same at 5x40 for R2d vs S4d.
- No G3, no extension, no sealed set, no seed repeats.

**Prior.** Δ_pool(R2, S4) = +0.5 % (80 % interval −1 to +2 %). P(NO-HEADROOM) ≈ 0.20, P(KILL) ≈ 0.40,
P(GRAY) ≈ 0.35, P(GO-candidate) ≈ 0.05.

**Cost.** 47.5 GPU-h (≈ 54 with 20 % contingency on stages 2–3); ≈ 21 h of wall time at full packing on GPUs 0–2
(≈ 24 h realistic), after about 5 engineering days (4–6). The long pole is R2d: 12.0 GPU-h on one GPU.

---------------------------------------------------------------------------------------------------

## 1. Question, scope and outcomes

### 1.1 Question
Direction 3 (the user's decision of 2026-11-30) is to train the drafter with RL using accepted length as the reward.
The 2026-12-01 decision narrows the gate to one matched pair and the evidence around it:

- **G1.** Does continued training at gate scale improve the released head at all? (In-domain continued training on
  bench templates; not an objective comparison.)
- **G2 (the decision).** Does RL through the deployed tree (R2) beat the supervised relaxation of the same tree
  selection (S4), trained on the same prompts, tokens, steps and anchor?
- **Depth route.** The same at 5x40 (R2d vs S4d).
- **Readouts.** The mechanism (M_sel, stop causes, probe curves, M2), the speed frontier, live tok/s and losslessness.

### 1.2 Why the arms look like this
- **Each root is a contextual bandit.** Lossless decoding fixes the target trajectory, so each root is a separate
  bandit. "RL" here means a gradient estimator for a per-root reward that cannot be differentiated. It does not mean
  sequential credit assignment.
- **T=0 tree selection cannot be differentiated.** Three steps select nodes: the top-8 children of each expanded node,
  the top-8 beams per level, and the final top-(T−1) cut. S4 relaxes these decisions with soft margins; R2 samples
  them and uses a score-function estimator. S4↔R2 is the decisive pair: the same selection events, β, sampled roots
  and λ grid, and objectives in the same units (tokens per root). §1.5 gives the numbers.
- **The T=0 chain part is differentiable.** E[A] along the greedy path is a product of own-feature probabilities, so
  a chain RL arm would only estimate a gradient that a supervised loss computes exactly. v2's chain arms (S3, R1) were
  dropped for that reason and for scope (§15).
- **Disclosure.** β = 0.5, K, the 15 % advantage threshold, and every number in §1.5 and §10 were computed on A0's
  **B** traces. No trained arm has been evaluated on B, but B informed the design.

### 1.3 Scope
| in the gate | outside the gate |
|---|---|
| LLaVA-1.6-Vicuna-7B + ViSpec head, lossless, T=0 | other targets; T=1 evaluation or training |
| continued training from A0 at pilot scale: 6,000 prompts, 12,000 sequence passes | full retraining; longer runs; extensions |
| tree terms at 3x30, and at 5x40 for the depth pair; β fixed at 0.5 (or the registered fallback); K = 8, K′ = 32 | 7x50-trained arms (7x50 is only an evaluation budget); tuned β or K |
| RL instead of the supervised tree term (R2 vs S4) | RL on top of the supervised tree term (v2's H); chain (S3, R1), GTO-style (R3) and TreeSpark-style (S5) recipes |
| one training seed per arm; prompt-only intervals | seed replication; A/A runs; a sealed set; compute, placebo and KL controls (v2's G3) |
| bench templates, in-domain T=0 greedy data | long-response data; template-shift probes (v2's O) |

### 1.4 Outcomes
| outcome | meaning |
|---|---|
| INCONCLUSIVE | a G0 check failed |
| NO-HEADROOM | G1 failed: continued training at gate scale does not improve A0 by 2 % at 3x30 |
| KILL | G2 KILL, with the scope of §9 |
| GRAY | neither GO-candidate nor KILL; terminal in this gate (new runs need a new decision) |
| GO-candidate | G2 passed; confirmation (seeds, sealed set, controls) is a new decision |

### 1.5 Why RL: claim, evidence, and what the result will show

**The claim in plain terms.** The ViSpec drafter is trained by imitation: per-token losses that match the target's
next-token distribution at every position. But what gets verified at decode time is chosen by the EAGLE-2 tree
builder in three steps that are not differentiable: the top-8 children of each expanded node, the top-8 beams of each
level, and the final top-(T−1) cut over all candidates (`code_map.md` §3.1). Imitation training never sees these
decisions. It spreads its gradient over every position, and nothing in it pushes the greedy token above the cutoff at
exactly the roots where the cutoff drops it. RL fixes this directly: make the builder stochastic, sample trees, score
each tree by how many greedy tokens it would have had accepted, and move the weights by the policy gradient. That
gradient is an unbiased estimate of the gradient of the stochastic tree's expected accepted length (R2, §4.3), and it
does not need the selection to be differentiable.

**Evidence that the lever exists** (A0 on the bench traces, CPU, 100 prompts per set; ranges are over COCO /
ScienceQA / TextVQA / DocVQA).
1. **Selection ends a quarter of all cycles at 3x30.** The share of visited cycles that end at a beam or final-cut
   decision is 23.5 / 30.8 / 28.3 / 28.4 % (`design_b_selection_headroom.json` → `selection_stop_share`, 3x30).
   Top-8 misses end 13.5 / 25.3 / 23.2 / 28.4 %; the depth cap ends 61.5 / 39.6 / 47.7 / 42.8 % (`stop_share`).
2. **It costs 0.37–0.53 accepted tokens per root.** Lost tokens per root from the final cut plus the beam cut are
   0.375 / 0.533 / 0.467 / 0.460 (`design_a_headroom.json` → `loss_split_tokens_per_position`, `rerank` + `beam_est`),
   which is 57 / 47 / 49 / 43 % of the gap to a perfect drafter (`design_a_minimal.md` §2 table; the same JSON gives
   the token-and-exposure part 0.283 / 0.596 / 0.493 / 0.612).
3. **An oracle cut alone is worth +6.8 to +10.5 % τ** (6.77 / 10.46 / 8.74 / 9.22 %, `gain_nocut_pct`); removing
   every selection loss is worth +11 to +19 % (11.3 / 19.1 / 15.4 / 15.8 %, `design_a_headroom.json` →
   `gain_vs_deployed_per_position.no_selection_est`).
4. **The misses are near misses.** Final-cut stops sit a median 0.78–0.86 nats below the cutoff, 56–60 % within
   1 nat; beam stops a median 0.18–0.25 nats below, ≥ 98 % within 1 nat (`design_b_selection_headroom.json` →
   `gaps`). Rescoring the stock scores per depth recovers at most 1 % (3x30: 0.54 / 0.0 / 0.0 / 0.0 %; the largest
   value anywhere is 1.0 % at COCO 7x50; `design_b_selection_recalibration.json` → `crossfit_gain_pct`). So the
   headroom cannot be reached by re-ranking what the drafter already outputs: the drafter has to rank better near the
   cutoff.
5. **The lever grows with the budget.** The selection-stop share is 48.5 / 48.7 / 47.3 / 44.3 % at 5x40 and
   61.0 / 54.0 / 54.1 / 50.3 % at 7x50; the oracle cut is worth +11.8 to +15.1 % at 5x40 and +12.4 to +17.7 % at 7x50
   (`design_b_selection_headroom.json`). A method that handles selection should gain more at 5x40 than at 3x30. That
   is why the depth pair is kept.

**Evidence that the supervised fix is not the same thing as RL.**
6. **The relaxation points only partly where the exact objective points.** S4's soft acceptance Ã relaxes each
   selection decision to a logistic margin against one cutoff competitor. The exact gradient of the smoothed
   objective, which R2 estimates, spreads the push over every near-cutoff competitor and includes the interactions of
   the frontier. On A0's trees, final cut only, with beams and children fixed, using design B's relaxation (κ = the
   (T−1)-th competitor, not S4's Ã), the two gradients agree at a disattenuated cosine of 0.58–0.70 in score space and
   0.59–0.73 in edge space, i.e. 0.58–0.73 overall, flat from 3x30 to 7x50 (`design_b_selection_gradient_check.json`
   → `cos_soft_disatt`, `cos_soft_edge_disatt`; 80 visited roots per set, 2,000 samples per root). A chain objective
   with no selection awareness reaches only 0.02–0.20 / 0.32–0.54 (`cos_eal_disatt`, `cos_eal_edge_disatt`). The
   parameter-space value for S4's actual Ã is measured by the M2 diagnostic (§12.3) before any training run.
7. **R2 has signal.** Under the stochastic cut, 30–50 % of visited roots carry a non-zero advantage at β = 0.25–0.5
   (`informative_share`, 3x30), so the estimator is informative on about half the roots. The estimator is unbiased for
   ∇E_π[Â] (test T6), uses a leave-one-out baseline and nested cuts (K = 8, K′ = 32), and one on-policy update per
   batch (§4.3).
8. **Nobody has run this comparison.** The only matched literature test (2609.24150, "3 SFT + 3 GRPO" vs "6 SFT") used
   deterministic argmax rollouts, not sampled trees, and gained +0.03 to +1.07 % (median +0.3 %) over the best
   supervised loss (`literature.md` §0–§1). No tree-RL vs tree-supervised head-to-head exists. The prior (§10) is
   therefore a small effect, and this gate is designed to be able to say KILL as clearly as GO.

**What "RL was applied" will be shown by** (all logged, all in the memo).
- Per step: the share of roots with a non-zero advantage, the exploration cost 1 − mean Â(sampled)/mean Â(𝒯_0),
  and the gradient-norm ratio ‖λ·∇PG_tree‖ / ‖∇L_S2‖ at step 0 and every 500 steps (§4.2).
- Before training: the M2 diagnostic (cosine between ∇Ã and a K = 256 REINFORCE estimate of ∇E_π[Â] at A0; R2's
  gradient SNR at K = 8).
- During training: the probe (§8.3) at steps 0, 1,000 and 2,000 for S2, S4 and R2: A_det, J_β (R2's own objective)
  and Ã (S4's own objective). RL was applied and worked as an optimiser if J_β rises under R2 by more than under the
  anchor alone.

**What the result will show.**
- The primary numbers: Δ_s(R2, S4) on the four bench sets at 3x30, with paired prompt-bootstrap intervals, and the
  same at 5x40 for R2d vs S4d.
- The mechanism signature that is expected if RL is the reason for a win:
  1. M_sel − N_sel ≥ +10 points (§6.4): the gain is concentrated on the roots where S4 stopped at a beam or final cut.
     A0's own null share N_sel at 3x30 is 0.63 / 0.55 / 0.55 / 0.50 (`critique_checks.json` → `m_null`,
     `share_cut_or_beam_only`).
  2. Fewer beam and final-cut stops under R2 than under S4, at an equal or higher top-8-miss share.
  3. A margin that grows from 3x30 to 5x40 (R2d vs S4d, and R2 vs S4 replayed at 5x40 and 7x50).
  4. J_β rising on the probe under R2 more than under S2.
- What each outcome means in plain words. GO-candidate with the signature: RL handles the selection; confirming it
  (seeds, a sealed set, compute and placebo controls) is a new decision. GO-candidate without the signature: an
  optimisation or regularisation effect that this gate cannot explain. KILL: at this scale the relaxation captures
  what RL captures, and the "RL handles selection" claim should not be made for this drafter. GRAY: undecided; the
  single seed and the prompt-only interval are the first suspects, and new runs are needed.
- Honest limits, stated in every report: one training seed per arm; intervals cover prompt sampling only; 12,000
  sequence passes of continued training; in-domain bench-template data; B informed β, K and the numbers above.

---------------------------------------------------------------------------------------------------

## 2. Fixed system, notation, metrics

### 2.1 System
| item | value |
|---|---|
| target | `llava-hf/llava-v1.6-vicuna-7b-hf`, fp16, ViSpec KV path (`spec_model_ours`); HF snapshot hash recorded in stage 0 |
| A0 | `JLKang/ViSpec-llava-v1.6-vicuna-7b-hf` (snapshot hash recorded): 17 keys, 451.2M parameters, num_q 2 |
| trainable | `fc`, `img_fc`, `imadpt`, `layers.0` (319.8M) |
| frozen | `embed_tokens` (= the target table) and the target `lm_head` (passed at call time); checksummed at every save |
| tree | EAGLE-2 dynamic tree with top_k 8 everywhere. Budgets D×T: 3x30 (primary: 4 levels, 200 candidates, 29 verified nodes), 5x40 (6 / 328 / 39), 7x50 (8 / 456 / 49; evaluation only) |
| decoding | lossless, T=0 only. `max_new_tokens` 512, outputs cut at the first EOS. The V trajectories are generated to 521 tokens (`trace.trace_cap(512, 8)`), as the B traces were, so their last cycles are not truncated by the trajectory end; the rollout still stops at 512. `VISPEC_RL_POLICY` unset |

### 2.2 Notation (as in `code_map.md` §4)
- **Sequence.** z = the prompt (n tokens, image tokens included) followed by the response o_0..o_{m−1}, with
  z_{n+k} = o_k, cut at the first EOS, m ≤ 512 (521 for V).
- **Target side.**
  - h_t: the target's state after the final norm.
  - H: the frozen `lm_head`.
  - p_t = softmax(H h_t): the target distribution of z_{t+1}.
- **Drafter pairs.** Pair t is the input (h_t, e(z_{t+1})), and step 0 at t outputs f^0_t.
- **TTT step j ≥ 1 at position t.**
  - Input: (f^{j−1}_{t−1}, e(z_{t+1})) at RoPE position t.
  - Mask: `code_map.md` §4.3, i.e. step-0 keys at positions ≤ t−j, the ancestors, and itself.
  - Output: q^j_t = softmax(H f^j_t), which drafts z_{t+2}.
- **Rows.** R = {t : n−1 ≤ t ≤ n+m−3}; R_j = {t ∈ R : t−j ≥ n−1}.
- **Roots.** P = {n, …, n+m−2}. K_p(D) = min(D+1, n+m−1−p) is the number of levels available at root p.
- **Eligible roots.** ℓ = `loop_start` (response index of the first 8-gram seen 3 times; ∞ if none).
  P^e = {p ∈ P : p < n + ℓ}. Every per-root term uses only eligible roots (§3.2).
- **Greedy-path node at level k of root p.**
  - Its token is z_{p+k}.
  - l_{p,k} = log q^{k−1}_{p+k−2}(z_{p+k}).
  - S_{p,k} = Σ_{i≤k} l_{p,i}. This equals the deployed score (checked to 1.7e-6, `code_map.md` §9B).
- **Deployed acceptance.** A_p = the T=0 accepted length of the deployed tree at root p.
- **ViSpec per-row loss** (copy of `main_mtp.compute_loss`):
  ℓ_V(y; p) = 10·Σ_x |softmax(y)_x − p_x| + 0.1·(−Σ_{i=1}^{10} [y_{π_i} − log Σ_{i'≥i} exp y_{π_{i'}}]),
  where π is the order of the target's top 10. σ is the logistic function and sg is stop-gradient.

### 2.3 Registered metric definitions
- **τ (primary).** Accepted draft tokens per cycle, bonus excluded, as a pooled ratio of sums over the prompts of a
  set: τ_s = Σ_i Σ_c a_{i,c} / Σ_i C_i.
  - Cycles and a come from `simulate.rollout` on the arm's accept table at that budget.
  - The first root is response index 0 (o_0, emitted by prefill). After a cycle that accepts a draft tokens, the next
    root is p + a + 1: the bonus token is the root of the next cycle.
  - The rollout stops after the cycle whose root plus accepted path reaches the first EOS (p + a ≥ e, e = index of
    the first EOS), or after the cycle whose next root would pass the cap (p + a + 1 > 512).
  - **If EOS is the bonus token, one more cycle rooted at EOS is counted with 0 accepted tokens**, as in live ViSpec
    and `simulate.rollout`. Live ViSpec appends a cycle's bonus token only in the next cycle (`update_inference_inputs`
    appends `candidates[best, :a+1]`, root plus accepted drafts), so its EOS check fires one cycle later. Removing
    this cycle lowers the prompts whose cycle count matches live from 74 / 89 / 72 / 69 to 59 / 67 / 53 / 51
    (`critique_checks.json` → `eos_live`).
  - Tokens after the first EOS never count.
- **Live τ (root-token rule).** Given a live accept list a_1, a_2, … and output tokens with first EOS at index e (no
  EOS: no cut):
  1. r_1 = 0.
  2. In cycle c, count the cycle. If r_c ≥ e, count 0 accepted tokens and stop. If r_c + a_c ≥ e, count e − r_c and
     stop. Otherwise count a_c and set r_{c+1} = r_c + a_c + 1.

  A cut that treats the bonus as appended in the same cycle is wrong: it gives ScienceQA live τ 2.812, a fake −1.0 %
  replay bias. Test T13 guards against it. On A0's motivation sweep this rule reproduces the rollout's (accepted,
  cycles) exactly on 71/77, 89/92, 71/75 and 63/67 of the prompts whose live output equals the trace trajectory; the
  rest is fp16 drafter numerics.
- **End-of-text sensitivity τ^{−last}.** The same pooled ratio with each prompt's final cycle removed:
  Σ_i (Σ_c a_{i,c} − a_{i,C_i}) / Σ_i (C_i − 1). Computed for every gating comparison; not gating.
- **Speed.** n_out = generated tokens as `simulate.rollout` (or the live run) counts them: up to and including the
  first EOS, or through the last cycle at the cap.
  - Live decode tok/s = Σ n_out / Σ decode seconds, where decode seconds are measured after vision, prefill and the
    first tree.
  - End-to-end tok/s = Σ n_out / Σ wall.
  - Both are ratios of sums. The mean of per-prompt tok/s (the README and checklist convention) is reported next to
    them and labelled.
  - Simulated decode tok/s uses the per-set cost model in `results/2026-11-23_motivation/results.json`
    (`simulate.rollout_time`, prefix excluded). The **speed frontier** of an arm is its simulated decode tok/s at each
    of {3x30, 4x30, 5x40, 6x40, 7x50}; its "best budget" is chosen on V.
- **Effects.** Δ_s(X, Y) = τ_s(X)/τ_s(Y) − 1. Pooled over sets: Δ_pool = (Π_s (1+Δ_s))^{1/4} − 1, with equal weights.
- **Headroom-normalised gain (readout).** G_s(X, Y) = (τ_s(X) − τ_s(Y)) / (D+1 − τ_s(Y)). At 3x30, COCO has only
  +21.6 % τ headroom over A0 (`design_c_power.json` → `max_rel_headroom_pct`).
- **What +5 % means.** At 3x30, +5 % τ is about +0.14 to +0.17 accepted tokens per cycle, about +3.7 % tokens per cycle
  (= decode speed at equal cycle cost), and about +2.2 to +3.1 % end-to-end (`design_c_power.json` →
  `tau_to_speed_at_3x30`).

### 2.4 Reference values of A0
Columns:
- **trace replay τ**: `simulate.rollout` on the existing traces `vispec_data/motivation/main/<set>/trace` (dmax 8);
- **live τ, EOS-cut**: the motivation sweep, cut by the root-token rule (`critique_checks.json` → `eos_live`);
- **zero cycle**: prompts whose rollout ends with the zero-accept cycle rooted at EOS, 3x30;
- **tok/s**: ViSpec 3x30 tok/s as a ratio of sums / as the mean of per-prompt tok/s (README).

| set | trace replay τ 3x30 / 5x40 / 7x50 | live τ T=0, EOS-cut, 3x30 / 5x40 | replay / live, 3x30; 5x40 | zero cycle (of 100) | cycles per prompt (3x30) | response tokens | tok/s |
|---|---|---|---|---|---|---|---|
| COCO caption | 3.288 / 3.978 / 4.297 | 3.297 / 3.987 | 0.997; 0.998 | 21 | 55.4 | 237.5 | 84.4 / 84.0 |
| ScienceQA | 2.783 / 3.136 / 3.254 | 2.783 / 3.151 | 1.000; 0.995 | 28 | 19.3 | 73.1 | 62.3 / 52.9 |
| TextVQA | 2.944 / 3.455 / 3.703 | 2.925 / 3.426 | 1.006; 1.009 | 24 | 93.1 | 366.7 | 84.2 / 79.2 |
| DocVQA | 2.780 / 3.215 / 3.434 | 2.779 / 3.202 | 1.000; 1.004 | 20 | 96.9 | 365.6 | 80.4 / 70.6 |

Notes:
- With the correct cut, replay is within 0.0–0.9 % of live. Upstream ViSpec numbers (post-EOS acceptance counted) are
  not comparable with replay τ and are not used.
- No live 7x50 reference exists; G0.8 reports 7x50 without gating it.
- A0's live 3x30 output differs from the fixed trace trajectory on 23 / 8 / 25 / 33 % of prompts.
- **End of text.** Dropping the zero cycle would raise A0's τ by +0.38 / +1.47 / +0.26 / +0.21 %; drafting EOS instead
  would raise it by +0.50 / +2.00 / +0.35 / +0.28 %. A0 never trained on EOS-terminated answers, and every gate arm sees
  2,500 short ScienceQA answers ending in EOS. So up to about 2 points of a ScienceQA gain over A0 can come from
  drafting the final EOS, and a difference of about 10 prompts in EOS drafting between two arms moves Δ_SQA by about
  0.7 points. This is why τ^{−last} is reported with every gating Δ.

---------------------------------------------------------------------------------------------------

## 3. Data and parity

### 3.1 Prompt sets
| set | content | n | role | when read |
|---|---|---|---|---|
| Train | `data_plan.md` §5 mix | 6,000 | training | – |
| V | 50 per task, image-group disjoint from Train | 200 | tuning, selection, learning curves | always |
| probe | 16 Train sequences per task (in-sample) | 64 | tree-pair mechanics (§8.3) | stage 3 |
| B | bench 4 × 100 (`vispec_data/bench_data`) | 400 | primary test (G1, G2, depth route) | only after `selection.json` is frozen |

No sealed set C, no template-shift probes O, no T=1 trajectories (dropped, §15).

**Train** (`data_plan.md` §2, §5–6). Long-response prompts are not used.

| task | prompts | pool | template / pipeline |
|---|---|---|---|
| COCO | 1,500 | Karpathy `train` (train2014 files; **never train2017**, which holds 91 of the 100 bench images) | `CAPTION_INSTRUCTION`, `datasets_path` |
| ScienceQA | 2,500 | strict pool (3,065 problems in 2,702 visual groups at tolerance 64), at most 2 per group | QCM-ALE zero-shot, `datasets_bytes` |
| TextVQA | 1,000 | `train`, one question per `image_id` | question + `OCR_INSTRUCTION`, `datasets_from_list` (JPEG q75) |
| DocVQA | 1,000 | `train` of HuggingFaceM4/DocumentVQA@a44195f8 (all 38 shards); any group sharing a docId, UCSF id or image SHA-256 with any of the 5,349 validation rows is dropped; one question per UCSF group | OCR template, `datasets_bytes` |

- **Order.** Groups are visited in `random.Random("drl-20261130:<task>")` order. V (50 per task) is filled first, then
  Train. The remainder is listed as the sealed reserve (not used in this gate).
- **Probe.** For each task, 16 Train ids drawn with `numpy.random.default_rng(20261130)` over that task's sorted Train
  ids; fixed in stage 0.
- **Expected size.** About 1.31M response tokens, about 1.18M of them outside repetition loops.
- **Shortfall rule.** If DocVQA has fewer than 1,000 disjoint UCSF groups:
  1. take up to 2 questions per group;
  2. if that is still short, fill the gap with TextVQA-train prompts (one per image), so that Train stays at 6,000;
  3. record the change.
- **DocVQA download fallback.** If the train parquet download fails, the DocVQA pool is the never-used part of the
  local validation split (3,033 questions on 759 pages in 622 UCSF documents, `data_plan.md` §1), grouped by UCSF
  document, visited in the same seeded order, V first. This pool is disjoint from B and from every lossy, RL-fresh-eval
  and calibration prompt by construction (those are the "used" pages). The shortfall rule then applies, and the
  fallback is logged in the manifest and in the memo. It spends the last clean DocVQA-validation reserve.
- **Disjointness asserts** (`data_plan.md` §6.3): no Train or V image SHA-256 equals any image in `bench_data`,
  `lossy_sets` or the RL `bench_data` folders; TextVQA train `image_id`s do not meet val ids; DocVQA train groups share
  no docId, UCSF id or hash with validation; COCO pool ids do not meet bench, val2017 or Karpathy test/val ids.

**B.** The bench sets in `vispec_data/bench_data`: COCO Karpathy test (caption), ScienceQA test (QCM-ALE), TextVQA val
(OCR), DocVQA validation (OCR). Trajectories: the `out_tokens` of the motivation traces (generated to `trace_cap` =
521): target greedy decoding in trace mode, independent of the drafter.

### 3.2 Trajectories, labels, features
- **Responses.** Train responses come from `gen_greedy`: T=0, lossless A0 3x30, `max_new_tokens` 512, cut at the first
  EOS. V uses the same procedure at 521 tokens (25 % of TextVQA and 45 % of DocVQA prompts reach the cap). It records
  n, accept, wall, the cap flag and `loop_start` (the first 8-gram seen 3 times).
- **Labels.**
  - The hard label x\* is the trajectory token.
  - The soft labels p_t come from one teacher-forced KV-path forward over prompt + response. `reset_tree_mode` runs
    first, and the outputs are cloned.
  - The same forward produces the cached features and a mismatch log of positions where argmax p_t ≠ z_{t+1} (gated by
    G0.6).
- **Cache.** A minimal fp16 format per sample: token ids, the image mask, merged `inputs_embeds` at image positions,
  h_t at non-image positions, and `loop_mask`. About 18–28 MB per sample, about 132 GB in total on `/ceph_data`:
  Train+V 124, B 8. Every training sequence satisfies n + m + 9 < 4096 (the drafter's RoPE cache); this is asserted.
- **Loop tokens.** They stay in the per-token rows of every loss. Per-root terms use only eligible roots P^e (before
  `loop_start`): loop roots carry zero RL advantage and near-zero loss, and they are 13–18 % of OCR tokens. τ counts
  every cycle and is also reported without loop cycles.

### 3.3 Parity rules (every trained arm, every run)
| item | rule |
|---|---|
| init and trainable set | A0, strict load; the same 319.8M trainable parameters; frozen tensors checksummed at every save |
| prompts, responses, labels, features | identical: the same Train set, trajectories and cached features |
| data order | identical for a given run seed: in epoch e, the permutation from `numpy.random.default_rng(10000·seed + e)` over the sorted Train ids |
| steps, batch, optimizer, schedule, precision | identical (§4.2) |
| anchor | S2's selected LR and the registered w_j for every arm anchored on L_S2 (S4, R2, S4d, R2d) |
| roots for per-root terms | eligible roots only; identical sampled roots for S4 and R2 (and for S4d and R2d) |
| evaluation | the same replay code, trajectories and fp16 drafter |
| tuning | §5: 2 trials per arm, identical λ grid within S4↔R2, the same screening schedule, selection on V only |
| compute | not equalised; GPU-seconds logged per run. A KILL needs no compute parity, because more supervised compute can only help S4 |

---------------------------------------------------------------------------------------------------

## 4. Arms

### 4.1 Arm list
The design-file ids are in the order design A / design B / design C.

| id | design-file ids | loss (minimised) | tree terms at |
|---|---|---|---|
| A0 | C0 / A0 / A0 | released head, no training | – |
| S2 | S1 / A2 / A2 | L_S2 | – |
| S4 | S3 / A4 / A4 | L_S2 − λ·mean Ã | 3x30 |
| R2 | R1 / A6 / – | L_S2 − λ·PG_tree | 3x30 |
| S4d / R2d | – / T0-5x40 cell / A4@7x50, A6@7x50 | S4 / R2 with the tree terms at 5x40; LR, λ and β copied from S4 / R2 | 5x40 |

**Pairs** (same selection events, same β, same sampled roots, identical grids, λ in the same objective units):
S4↔R2 (tree) and S4d↔R2d (depth). S4 uses a mean-field relaxation of J_β; R2 an unbiased score-function estimate of
it. There are no other pairs.

### 4.2 Shared training setup
| item | value |
|---|---|
| batch | 1 sequence per micro-step (the image branch requires it, `cnets_ours.py:904-905`) × 6 accumulated = 6 sequences per optimizer step |
| steps | 2,000 = 2 epochs of 6,000 |
| optimizer | AdamW β = (0.9, 0.95), ε = 1e-8, weight decay 0.01, fused; fp32 master weights |
| schedule | linear warmup over 100 steps, then cosine decay to 0.1 × peak at step 2,000 |
| clipping | `clip_grad_value_(0.5)`, as in `main_mtp`; the global gradient norm is logged |
| precision | bf16 autocast, TF32 on. Training trees are built under bf16 autocast unless G0.13 fails (then the no-gradient construction pass uses fp32/TF32 head logits and cumulative scores, §8.1). Every evaluation uses fp16, as deployed |
| unroll depth | J = 8 for every TTT-based arm (S2, S4, R2, S4d, R2d); this covers 7x50 |
| per-token rows | all of R (or R_j), loops included |
| roots for S4, R2, S4d, R2d (P_s) | at most 64 eligible roots per sequence: eligible response roots are cut into consecutive blocks of 8, and 8 blocks are drawn without replacement with `numpy.random.default_rng(hash64(prompt_id) ^ (1000·seed + epoch))`. All eligible roots are used when there are 64 or fewer. A sequence with no eligible root contributes 0 to the per-root terms |
| loss reduction | mean over rows or roots within a sequence, then mean over the 6 sequences of a step |
| checkpoint | the final one (step 2,000). V is replayed at steps 1,000, 1,500 and 2,000 for curves; the probe (§8.3) runs at steps 0, 1,000 and 2,000 for S2, S4 and R2 |
| logging | per step: losses, global gradient norm. For S4, R2, S4d and R2d at step 0 and every 500 steps: ‖λ·∇(tree term)‖ / ‖∇L_S2‖. For R2 and R2d per step: the share of roots with a non-zero advantage, the exploration cost 1 − mean Â(sampled)/mean Â(𝒯_0) |
| saving | `drafter_io`: exactly the 17 keys + `config.json`, never a `pytorch_model.bin`; strict reload after every save |
| placement | one run per GPU (`CUDA_VISIBLE_DEVICES` ∈ {0, 1, 2}), up to 3 runs at once. See note (1) |
| data loading | 2 workers, pinned memory, prefetch 2, persistent workers |
| memory | root and tree chunks sized to ≤ 80 % of 48 GB. Fallback: see note (2) |
| `torch.compile` | off. See note (3) |
| seeds | seed 0 for every screening trial and main run. No other seed is trained |
| divergence rescue | if a run hits NaN/Inf or a V-score < 0.95 at a checkpoint, it restarts once at half the LR. Any arm may use this; it is logged |

Notes:
1. **Placement.** Arms are independent, so three single-GPU runs at a time use all three GPUs with no communication.
   DDP per arm would need the whole unroll inside one DDP `forward` (`code_map.md` §8.7) and saves no GPU-hours.
2. **Memory fallback.** If a tree arm runs out of memory at chunk size 8 roots, R = 32 is used for **every** tree arm at
   that budget (`train.py --max-roots 32`: the training roots only; the probe of §8.3 keeps its 64 roots per sequence,
   `--probe-max-roots`, so that every arm and checkpoint is probed on the same P_s).
3. **`torch.compile`.** It stays off unless the smoke run shows both of: ≥ 1.3× speed-up, and losses identical to 1e-3
   over 20 steps for all arms. It is then on for every arm.

### 4.3 Exact objectives
**S2 (on-policy features, inference-exact TTT).**
- L_S2 = Σ_{j=0}^{7} w_j · mean_{t∈R_j} ℓ_V(H f^j_t; p_{t+1}) / Σ_j w_j.
- w_j = 0.8^j, fixed (§5, §15 entry 2). There is no input noise.

**S4 (soft deployed-tree acceptance), for each p ∈ P_s:**
1. **Build.** Build the deployed 3x30 tree of the current drafter without gradient (`tree.py`). It has 200 candidates.
   C_p is the candidate set minus the greedy-path nodes.
2. **Recompute with gradient.**
   - l_{p,k} and S_{p,k}, from the TTT unroll.
   - The competitors' scores S_c and children's log-probs, from a forward of the realised beams.
   - The competitor terms are not detached.
3. **Margins** (in nats).
   - Child reach: u_{p,k} = l_{p,k} − (8th-largest log q^{k−1}_{p+k−2}(x) over x ≠ z_{p+k}), for k = 1..K_p.
   - Beam survival: b_{p,k} = S_{p,k} − (8th-largest S_c over the level-k candidates other than the greedy node), for
     k = 2..D.
   - Final cut: r_{p,k} = S_{p,k} − ((T−k)-th largest S_c over C_p).
4. **Soft acceptance.**
   Ã_p = Σ_{k=1}^{K_p} [Π_{l=1}^{k} σ(u_{p,l}/β)] · [Π_{l=2}^{k−1} σ(b_{p,l}/β)] · σ(r_{p,k}/β), with β = 0.5.
   - Each margin is positive exactly when the deployed builder keeps the node at that step.
   - With the competitors fixed, Ã_p → A_p as β → 0 (test T7).
5. **Loss.** L_S4 = L_S2 − λ · mean_{p∈P_s} Ã_p.

**R2 (policy gradient through a stochastic EAGLE-2 tree), for each p ∈ P_s:**
- **Policy π^β_θ.** The 3x30 builder with every top-k replaced by ordered sampling without replacement (Gumbel-top-k),
  β = 0.5:
  - (a) the children of each expanded node u, as the Gumbel-top-8 of log q(·|u)/β;
  - (b) the beams of levels 2..D, as the Gumbel-top-8 of S/β over the 64 level candidates;
  - (c) the final cut, as 29 sequential picks from the frontier F, with P(v) ∝ exp(S_v/β). F starts as the 8 level-1
    nodes, and a picked node's generated children join it.

  As β → 0 this is exactly `topK_genrate`, because S is monotone along paths (test T4).
- **Log-probability.**
  log π_θ(𝒯) = Σ_{u expanded} Σ_{m=1}^{8} [ℓ_u(c_m)/β − log Σ_{x∉c_{<m}} e^{ℓ_u(x)/β}]
  + Σ_{j=2}^{D} Σ_{m=1}^{8} [S(b_m)/β − log Σ_{c∈C_j∖b_{<m}} e^{S(c)/β}]
  + Σ_{i=1}^{T−1} [S(v_i)/β − log Σ_{w∈F_{i−1}} e^{S(w)/β}],
  where ℓ_u = log q(·|u) over the vocabulary and C_j are the level-j candidates.
- **Reward.** Â(𝒯) = the largest k for which the level-k greedy node is among the verified nodes; 0 if none.
- **Estimator.**
  - Samples: the deterministic tree 𝒯_0, and K = 8 sampled child/beam sets B_i. Each B_i gets K′ = 32 sampled cuts
    c_{i,m}, plus its deterministic cut c_{i,0}.
  - Cut advantage: A_{i,m} = Â(B_i, c_{i,m}) − mean_{m′∈{0..32}∖{m}} Â(B_i, c_{i,m′}).
  - Set advantage: A_i = R̄_i − (Â(𝒯_0) + Σ_{l≠i} R̄_l)/8, where R̄_i = mean_{m=1..32} Â(B_i, c_{i,m}).
  - PG_tree = mean_{p∈P_s} [(1/8) Σ_i sg(A_i) log π_θ(B_i) + (1/256) Σ_{i,m} sg(A_{i,m}) log π_θ(c_{i,m} | B_i)].
- **Loss.** L_R2 = L_S2 − λ·PG_tree.
  - No KL, no std scaling, and one on-policy update per batch.
  - E[∇PG_tree] = ∇E_{π^β_θ}[Â] (unbiased, test T6). This is the objective whose mean-field relaxation S4 uses, in the
    same units (tokens per root). So S4 and R2 share β and the λ grid. Equal objective units are not an equal
    effective step under Adam with a noisy estimator; the gradient-norm ratios of §4.2 are logged for both.
- **Logged.** The share of roots with any non-zero advantage; the exploration cost; the probe quantities of §8.3
  (A_det, J_β, Ã), also logged for S2 and S4.

**S4d / R2d.** S4 and R2 with D = 5, T = 40: 328 candidates, 39 verified nodes, K_p ≤ 6, beams at levels 2..5.

### 4.4 Not implemented (dropped with the 2026-12-01 decision)
Chain objectives (exact EAL, chain GRPO with KL), the GTO-style reward-weighted likelihood, the TreeSpark-style loss,
the hybrid H, the placebo permutation, T=1 replay and live, the G3 controls (C-compute, C-placebo, C-KL). None of
these is coded, so none can be run "for comparison" later without a new registration.

---------------------------------------------------------------------------------------------------

## 5. Tuning and selection (2 trials per arm)

**Screening schedule, identical for every trial.**
- **Data.** Half of Train: the first half of each task's Train list (750 COCO, 1,250 ScienceQA, 500 TextVQA, 500 DocVQA).
- **Length.** 1 epoch = 500 steps × 6 sequences = 3,000 sequence passes, warmup 25, cosine to 0.1 ×, seed 0.
- **Score.** The **V-score** at the end of the trial, from a batched replay with dmax 3 at 3x30, T=0:
  V-score(arm) = (Π_{tasks} τ^V_t(arm)/τ^V_t(A0))^{1/4}.

| arm | trials | grid (everything else fixed by §4) |
|---|---|---|
| S2 | 2 | LR ∈ {3e-6, 1e-5}; w_j = 0.8^j fixed; screened first |
| S4 | 2 | λ ∈ {0.5, 2} at S2's selected LR and w_j; β = 0.5; starts only after the β-fallback check |
| R2 | 2 | λ ∈ {0.5, 2} at S2's selected LR and w_j; β = 0.5 |
| S4d, R2d | 0 | S4's and R2's selected λ, S2's LR, the common β |

That is 6 trials. The following stay fixed and are not tuned: J = 8; w_j = 0.8^j; K = 8 and K′ = 32; β = 0.5 (or the
fallback); at most 64 eligible roots in blocks of 8; batch, steps and optimizer.

**Why w_j is fixed at 0.8^j.** v2 screened w_j ∈ {1, 0.8^j} inside S2's 4-trial grid. With 2 trials the grid is LR only
(user decision). The deployed tree uses TTT step j only at roots that survive j levels, and the greedy path's survival
falls with depth (top-8 child rate 0.96–0.99 at level 1 down to 0.89–0.94 at level 4, `design_b_selection_headroom.json`
→ `child_rate_given_expanded`), so a geometric down-weighting matches deployed usage better than uniform weights,
which would give half the anchor's weight to steps 4–7 that 3x30 never uses. Every kept arm shares the anchor, so the
choice cannot favour S4 or R2.

**Order within stage 2.**
1. S2's two trials (in parallel). S2's LR is selected (rule 1 below).
2. The first R2 trial (λ = 0.5) runs its first 100 steps, and the β-fallback rule is decided.
3. R2's second trial and S4's two trials start after step 2.

**Selection (V only).**
1. **Configuration per arm.** Take the argmax V-score over the arm's trials. Within 0.3 %, prefer the smaller LR
   (S2) or the smaller λ (S4, R2).
2. **After the main runs** (seed 0, final checkpoints): X\* = argmax V-score over {S2, S4, R2} at 3x30 (for G1).
   XD\* = argmax of the 5x40 V-score over {S2, S4, R2, S4d, R2d} (for G1-D).
3. **Freeze.** `selection.json` (the selected configurations, X\*, XD\*, V-scores, checkpoint hashes) is written once
   the five main runs are done. No trained checkpoint is replayed on B before it exists.

**Tuning rules applied before B is opened.**
- **β fallback.** Over the first 100 steps of the first R2 screening trial, fewer than 15 % of roots may have a non-zero
  advantage. In that case β becomes 1.0 for R2, S4, R2d and S4d in every trial and run, and the first R2 trial restarts
  at β = 1.0. This applies once and adds no trial.
- **No weak-λ rule, no V5 retune** (dropped: both add trials beyond the 2 per arm). Instead the step-0 ratio
  ‖λ·∇(tree term)‖ / ‖∇L_S2‖ of every S4 and R2 trial is reported, and a selected trial that ends within ±0.3 % of the
  selected S2 trial's V-score is flagged "tree term flat at this λ" in `selection.json` and in the memo.

---------------------------------------------------------------------------------------------------

## 6. Evaluation

### 6.1 Offline replay, and when it may be the endpoint
- **B.** `replay.py` runs the deployed `Model.topK_genrate` sequentially in fp16 at every root of the fixed trajectory
  (dmax 8, all candidates kept) and writes `.npz` files in the `trace.py` format. `simulate.accept_table` and
  `simulate.rollout` then give τ at 3x30, 4x30, 5x40, 6x40 and 7x50. Cost: about 0.4 GPU-h per checkpoint.
- **V.** `replay.py --batched` uses the `tree.py` builder in fp16 without gradient: dmax 3 for screening, dmax 8 for
  main-run checkpoints.
- **Use condition.** Replay τ is the G1/G2 endpoint only if G0.3 (or its trace-mode fallback) and G0.8 at 3x30 pass.
  Otherwise live τ at 3x30 (§6.2) is the endpoint for **every** arm in that comparison (S2 then gets a live run too,
  about 0.36 GPU-h). The depth route's 5x40 τ follows G0.8(a) at 5x40 in the same way. G0.5 only governs the
  V-scores.
- **Why replay is preferred.** A0's live 3x30 output already differs from the fixed trace trajectory on 23 / 8 / 25 /
  33 % of prompts. A live endpoint therefore compares arms on partly different trajectories. That is the noise
  G0.8(b)/(c) must tolerate.

### 6.2 Live decoding (T=0 only)
- **Runs.** A0, S4 and R2 on B at 3x30 and 5x40, on `CUDA_VISIBLE_DEVICES` ∈ {0, 1, 2}:
  `.venv/bin/python -m vispec.motivation.run --dataset <set> --stages sweep --run-name drl_<arm> --spec-model-path <ckpt> --depths 3 --sizes 30 --extra-configs 5x40 --aa-repeats 0 --no-baseline --temperature 0`.
  `eval_live.py` adds decode-only timing with the same runtime, as `lossy.run` records it. Live τ is EOS-cut by the
  root-token rule (§2.3). S4d and R2d are not run live unless G0.8(a) or (b) fails at 5x40 (then both are, ≤ 0.8 GPU-h).
- **Uses.** G0.8; live tok/s (decode and end-to-end, both conventions); losslessness.
- **Losslessness reference.** Target-only greedy, cut at EOS: the existing `sweep.jsonl` baseline plus **one** new
  target-only process on B (stage 0). A prompt counts for the losslessness check only where the two references agree;
  prompts where they disagree are excluded and their number is reported.
- **Losslessness readout.** For each live arm and budget: the number of prompts whose EOS-cut output differs from the
  reference, and for each first divergence the fp32 top-2 logit gap of the target at that position. A divergence is
  "at a near-tie" if the gap is ≤ δ, where δ = the largest gap among A0's own divergences, clipped to [0.05, 0.10]
  logit. A divergence not at a near-tie is a bug: the arm's live numbers are INCONCLUSIVE until it is explained, and
  if live τ is the endpoint (G0.8 failed) this check is promoted to a G0 gate for that comparison.
- **Timing guards.** Each prompt gets 3 warm-ups. Before each live job, `nvidia-smi` must show the GPU idle and the
  1-minute load must be ≤ 0.75 × cores. tok/s is a readout, never gating.

### 6.3 T=1
Not evaluated (dropped, §15). WTV is not used.

### 6.4 Readouts (not gating; reported for A0 and every final checkpoint unless stated)
- **τ variants.** τ at 3x30, 4x30, 5x40, 6x40 and 7x50; per-prompt mean τ; τ on cycles rooted before `loop_start`;
  tokens per cycle; τ^{−last}; the number of prompts whose rollout ends with the zero cycle rooted at EOS.
- **Speed frontier.** Simulated decode tok/s at each of the five budgets and at the arm's V-chosen best budget (cost
  model); live decode and end-to-end tok/s for A0, S4 and R2 at 3x30 and 5x40, both conventions, labelled.
- **Headroom-normalised gain** G_s for G1, G2 and the depth pair.
- **Stop causes.** Shares of depth cap, final cut, beam cut, top-8 miss and EOS or trajectory end, plus near-miss gaps
  (the logic of `design_b_selection_headroom.py`). Reported for A0, S2, S4, R2, S4d and R2d at 3 budgets.
- **Own-feature accuracy.** Top-1 and top-8 accuracy by level (`draft_decay` style).
- **Pairs, with CIs.** R2/S4, R2d/S4d, S4/S2, R2/S2, S2/A0, S4/A0, R2/A0.
- **Mechanism share M_sel.** On B at 3x30, T=0, over the cycles visited by S4's rollout:
  - M_sel = Σ_{visited p where S4 stopped at a final or beam cut} [A_p(R2) − A_p(S4)] / Σ_{all visited p}
    [A_p(R2) − A_p(S4)]; computed when the denominator is positive.
  - Null share N_sel = #(visited p stopped at a final or beam cut) / #(visited p stopped at a final cut, beam cut or
    top-8 miss): the value M_sel takes if R2 improves every failing root equally. A0's own value at 3x30 is
    0.63 / 0.55 / 0.55 / 0.50.
  - Statistic: M_sel − N_sel, with a paired prompt-cluster bootstrap CI (both recomputed in each replicate).
  - The same for R2d vs S4d at 5x40.
  - **Stop-cause shift.** On each arm's own rollout: the share of cycles that end at a final or beam cut and the share
    that end at a top-8 miss. Differences R2 − S4 (and R2d − S4d) with paired bootstrap CIs.
- **Health.** fp16 tie rate, orphans, ‖f‖, logit range, label mismatches, GPU-seconds per run, gradient-norm ratios,
  advantage share and exploration cost per step (R2, R2d).
- **Other.** ScienceQA τ by subject; τ on the training set (overfit check); the M2 diagnostic (§12.3); the probe
  curves (§8.3); the losslessness readout (§6.2).

---------------------------------------------------------------------------------------------------

## 7. Statistics
- **Estimand.** Per set: d_s = log τ_s(X) − log τ_s(Y) = log(1 + Δ_s). Pooled: d_pool = mean_s d_s = log(1 + Δ_pool).
- **Paired prompt-cluster bootstrap (the only interval).**
  - B_boot = 10,000 replicates, `numpy.random.default_rng(20261130)`.
  - Clusters are prompts. Prompts within a set that share an image SHA-256 form one cluster.
  - Each replicate draws clusters with replacement within each set, using the **same** draw for both arms, and
    recomputes each arm's τ as its ratio of sums over the drawn prompts.
  - Interval: the percentile interval of d (or d_pool), back-transformed to Δ = exp(·) − 1. LB and UB in §8 are its
    2.5 % and 97.5 % points. BCa is reported as a sensitivity.
  - Live comparisons are paired by prompt; trajectories may differ.
- **Seed variance: not estimated.** Every arm has one training seed. The interval above covers prompt sampling only.
  A training-seed effect of the size v2 planned for (σ_m ≈ 0.5–1.0 % of τ per arm, i.e. about 0.7–1.4 % on a
  difference of two single-seed arms) is **not** in any interval, and GRAY/KILL/GO error rates are correspondingly
  worse than the prompt-only operating characteristics below. **Every table, figure and memo line that carries an
  interval says: "95 % paired prompt-bootstrap interval; one training seed per arm; seed variance not estimated."**
- **Multiplicity.** GO needs 2 of 4 sets. Holm-adjusted one-sided p-values for H0: Δ_s ≤ +2 % are reported but do not
  gate. Every readout in §6.4 is descriptive.
- **Selection bias (winner's curse).** The S4↔R2 pair is symmetric (2 trials each, selected on seed-0 V-scores). X\* is
  the maximum over 3 arms, so Δ(X\*, A0) is biased up by seed and trial luck that partly transfers from V to B; this is
  stated with G1 and not corrected.
- **Power and operating characteristics** (planning; `critique_checks.json` → `oc`, `design_c_power.json`).
  - Paired prompt SE per set: 0.42 / 0.71 / 0.50 / 0.50 % (with trajectory churn 0.55 / 1.05 / 0.55 / 0.55 %). Pooled
    SE about 0.3 %.
  - Minimum detectable effect (80 % power, two-sided 5 %): 1.2–1.6 % (ScienceQA 2.0–2.9 %).
  - With per-set SEs ≤ 1.2 %, Δ_s ≥ +5 % nearly always implies LB > 0, so GO (a) is in practice a point-estimate
    rule. It is kept because it is the scout's rule.
  - Simulated outcome rates with prompt noise only (σ_m = 0; true effect uniform over sets; 40,000 draws per cell):
    KILL at true 0: 99.5 %; at +1.0 %: 81 %; at +1.5 %: 40 %; at +2.0 %: 6 %. GO-candidate at +4 %: 1.5 %; at +5 %:
    69 %; at +6 %: ≈ 100 %. These rows were simulated for v2's rule with 2 seeds per arm; with one seed the unmodelled
    seed effect enters with SD √2·σ_m, so v2's σ_m = 1.0 % row (false KILL 15 % at true +2.5 %, 6.5 % at +3 %; GO 55 %
    at +5 %) is the closest guide for σ_m ≈ 0.7 %.

---------------------------------------------------------------------------------------------------

## 8. Gates

### 8.1 G0: validity (the kept subset)
A failure makes the affected part INCONCLUSIVE: it is fixed and rerun. A G0 failure is never a KILL.

| id | check | threshold | if it fails |
|---|---|---|---|
| G0.1 | CPU tests T1–T4, T6–T9, T11-LR0, T12–T19 and TP (§12.2; the list of `gate_config.json`) | all pass before stage 1; stage 0 (data only) needs T8, T9 and T12 | fix; nothing (else) runs |
| G0.3 | A0 drafter-only replay of B (fp16, dmax 8) vs the recorded motivation traces | accept values identical at ≥ 99 % of roots at 3x30, 5x40 and 7x50; τ within ±0.3 % per set and budget | B replays switch to `trace.py --stages trace --dmax 8 --spec-model-path <ckpt>` (target in the loop, ≈ 1 GPU-h per checkpoint), which must itself pass for A0; otherwise replay is INCONCLUSIVE |
| G0.5 | batched builder vs sequential replay on V roots, for A0 and every selected final checkpoint | accept values equal on ≥ 99 % of roots | that checkpoint's V-score is recomputed with the sequential replay |
| G0.6 | labels: argmax p_t ≠ z_{t+1} | ≤ 0.5 % of response positions in Train, V and B | INCONCLUSIVE; investigate the numerics |
| G0.8 | **simulator vs live** (A0, S4, R2 on B, T=0; live τ EOS-cut by the root-token rule, §2.3). Reference: A0's motivation-sweep ratios are 0.997–1.006 at 3x30 and 0.995–1.009 at 5x40 | (a) A0: \|τ_replay/τ_live − 1\| ≤ 1.0 % per set at 3x30 and at 5x40 (7x50 reported only); (b) S4 and R2 at 3x30 and 5x40: per set, their τ_replay/τ_live ratio is within ±1.0 % of A0's ratio (the replay bias does not depend on the arm); (c) \|Δ_pool,live(R2, S4) − Δ_pool,replay(R2, S4)\| ≤ 1.0 point at 3x30 | at 3x30: the G1/G2 endpoint becomes live τ at 3x30 for every arm compared (§6.1). At 5x40 only: the depth route uses live 5x40 τ (live runs of S4d and R2d added). Not INCONCLUSIVE |
| G0.13 | bf16 training trees vs fp16 deployed trees (stage 1): on all eligible V roots at A0, the training builder (`tree.py`, bf16 autocast, no gradient) vs the fp16 deployed builder, at 3x30 and 5x40. Reason: bf16 logits are spaced 0.125 for \|logit\| in [16, 32) (fp16: 0.0156), about 0.1 nat over 4 levels, while beam stops sit a median 0.18–0.25 nats from the boundary | accept values equal on ≥ 98 % of roots per budget | the no-gradient construction pass of every tree arm (S4, R2, S4d, R2d; R2's 𝒯_0) uses fp32/TF32 head logits and cumulative scores (`train.py --construct-fp32`), and the check is repeated (`g013.py --construction fp32_tf32`). If it still fails, the construction pass runs in fp16 as deployed; gradient recomputation stays in bf16 (this third fallback is not implemented in `train.py`: the run stops for a new decision, §15 entry 6) |

**Hygiene checks, required but not gating** (each is run, logged and reported; a failure is fixed before the next
stage, and an unexplained failure makes the affected checkpoint's numbers INCONCLUSIVE):
- data integrity: the disjointness asserts of §3.1; manifest `ids_digest` recorded;
- checkpoint integrity: frozen tensors unchanged, exactly 17 keys, strict reload after every save, no NaN/Inf in the
  fp16 replay, the live harness's weight fingerprint equals the checkpoint's;
- the LR = 0 pipeline property is tested on the tiny model (T11-LR0) instead of a 20-step GPU run;
- canary at the start of every GPU job: a stored hash of teacher-forced target logits (target jobs) or of A0's fp16
  drafter logits on a fixed stored input (drafter jobs); on a mismatch the process is restarted and the event logged
  (rare cross-process perturbations were seen on 11-28);
- tree well-formedness in B replays: orphans ≤ 0.1 % of roots, exact fp16 cumulative-score ties at the final cut
  ≤ 1 % of trees; above that, the arm's τ comes from live runs;
- losslessness (§6.2).

### 8.2 G1: training headroom (best arm vs released head)
- **Statistic.** X\* is the V-selected best of {S2, S4, R2} (§5). G1-B = Δ_pool(X\*, A0) on B at 3x30, T=0.
- **PASS:** G1-B ≥ +2.0 %. The prompt-bootstrap LB, τ^{−last} and the zero-cycle counts of X\* and A0 are reported
  with it.
- **What it measures.** In-domain continued training: template and domain adaptation, end-of-text learning (up to
  about 2 points on ScienceQA, §2.4) and the objective, mixed. No arm isolates the data effect (v2's S1 was dropped).
- **If it fails:** NO-HEADROOM. There is no rescue. G2 statistics are still computed and reported; the only G2 result
  that is acted on is a GO-candidate (an RL arm that beats S4 by ≥ 5 % is a result in itself). KILL and GRAY are not
  declared.
- **Depth.** G1-D = Δ_pool(XD\*, A0) on B at 5x40 ≥ +2.0 %, with XD\* from §5. It is the precondition of KILL-D.

### 8.3 G2: RL vs the supervised relaxation (decides direction 3)
**Comparison.** R2 vs S4, seed 0, on B at 3x30, T=0. The endpoint follows §6.1; the interval follows §7. G2 outcomes
other than GO-candidate are declared only if G1 passes.

| outcome | rule |
|---|---|
| **GO-candidate** | both: (a) Δ_s(R2, S4) ≥ +5.0 % with 95 % LB > 0 on ≥ 2 of 4 sets; (b) no set with Δ_s < −1.0 % |
| **KILL** | all: (a) Δ_s(R2, S4) < +2.0 % on all four sets (point estimates); (b) G1 PASS; (c) the mechanics check passed |
| **GRAY** | anything else. Terminal: no extension is registered; resolving GRAY needs new runs under a new decision |

**Mechanics check** (checked on the probe before B is opened; it decides whether a KILL may be declared).
- **Probe.** The 64 probe sequences (§3.1); their eligible roots, with P_s drawn at seed 0, epoch 0 and kept fixed
  (64 roots per sequence whatever the memory fallback of §4.2 does to the training roots). Checkpoints of S2, S4 and
  R2 at steps 0 (= A0, computed once in stage 1 by `probe.py run` and copied into each run as its step-0 probe through
  `train.py --a0-probe`, after a check of its settings and fingerprint), 1,000 and 2,000. S4d / R2d run no probe.
- **Quantities.**
  - A_det: the mean accepted length of the deterministic deployed fp16 tree;
  - J_β: the mean reward Â of the stochastic tree at the run's β, from 16 sampled trees per root with common random
    numbers (the same Gumbel draws for every checkpoint);
  - Ã: the mean soft acceptance at the run's β.
- **Rise.** r_X(Q) = Q(X, step 2,000)/Q(A0) − 1. The SE of a difference of two arms' rises comes from a
  sequence-cluster bootstrap over the 64 probe sequences (2,000 replicates).
- **PASS (M-R2, "R2's own objective rose").** r_R2(J_β) − r_S2(J_β) ≥ 1.0 point and ≥ 2 SE, **and** ≥ 15 % of R2's
  roots had a non-zero advantage over its first 100 steps. The comparison with S2 separates what the tree term did
  from what the anchor did.
- **M-S4** (reported, does not block KILL): r_S4(Ã) − r_S2(Ã) ≥ 1.0 point and ≥ 2 SE. If it fails, the S4↔R2 pair is
  flagged as uninformative about the relaxation.
- **If M-R2 fails:** KILL cannot be declared; the outcome is GRAY with the label **"tree PG not effective"**: the
  sampled-tree estimator did not optimise its own objective at gate scale, so the selection hypothesis is untested.
  There is no rerun round (v2's doubled-β / 4×-λ reruns were dropped).
- **J_β rises under R2 but deployed τ does not improve:** a genuine negative; KILL is allowed.
- A_det is logged for all three arms. The step-0 values of all quantities equal A0's by construction (A_det is the
  deterministic tree with the deployed fp16 rounding of log q and the cumulative sums).
- **Input and a missing input.** `assemble_gate_inputs.py mechanics` writes the mechanics file (A0 and every
  `<arm>@<step>`: per-sequence sums over the probe roots and root counts, R2's advantage share) from the runs' probe
  files before B is opened; it refuses probes whose roots differ. If the file is absent or unreadable when `gate.py`
  runs, the outcome is **INCONCLUSIVE** (not GRAY, which is terminal): an absent M-R2 is not a failed M-R2.

**Labels.**
- **KILL-strong:** the 95 % prompt-bootstrap UB of Δ_pool(R2, S4) is below +2.0 %.
- **STRONG-GO** (the 11-27 bar): a GO-candidate with Δ_s ≥ +8 % on ≥ 2 sets.
- **Supervised flag:** if S2 has a higher pooled B τ than S4, Δ_pool(R2, S2) is reported next to Δ_pool(R2, S4) and the
  memo says which supervised arm was bench-best. It does not change the outcome.

**End-of-text sensitivity.** Every G1, G2 and depth statistic is also computed with τ^{−last} (§2.3). Any set whose
class changes (Δ_s ≥ +5 % with LB > 0; Δ_s < +2 %; Δ_s < −1 %), and any change of the G2 outcome, is flagged in
`gate.md` and in the memo. The registered outcome stands.

### 8.4 Depth route (computed together with G2)
- **Comparison.** R2d vs S4d, seed 0, on B at 5x40, T=0. The 5x40 τ follows G0.8(a) at 5x40.
- **Rules.** GO-D: (a) and (b) of §8.3 at 5x40. KILL-D: Δ_s(R2d, S4d) < +2.0 % on all four sets, G1-D PASS, and the
  3x30 mechanics check passed (the same estimator; no separate depth probe is run). GRAY-D: anything else.
- **Speed qualifier** (reported, not gating). A GO-D is labelled "speed-relevant" if R2d's simulated decode tok/s at
  its V-chosen best budget exceeds S4d's at S4d's best budget by ≥ +3.5 % pooled with LB > 0. Lossless 7x50 was 3–10 %
  slower than 3x30 for A0, so a 5x40 or 7x50 τ win without speed is only a τ win.
- **Also reported.** Δ(R2, S4) replayed at 5x40 and 7x50 (the 3x30-trained pair at deeper budgets), next to
  Δ(R2d, S4d) at 5x40: the margin should grow with the selection-stop share if selection is the mechanism (§1.5).

### 8.5 Mechanism signature (framing rule; does not change the outcome)
The claim "RL handles the non-differentiable tree selection" is allowed only if all hold:
1. the margin is carried by R2 or R2d (there is no other RL arm);
2. M_sel − N_sel ≥ +10 points with 95 % LB > 0 (§6.4);
3. the stop-cause shift: R2's share of cycles that end at a final or beam cut is lower than S4's (95 % UB of the
   difference < 0), while its top-8-miss share is not lower (95 % UB of that difference ≥ 0);
4. the margin at 5x40 (R2d vs S4d) is not smaller than at 3x30 (point estimates).

Otherwise a gain is presented as an optimisation or regularisation effect without a mechanism, and the memo says that
the controls which could separate those (compute, placebo) were not run.

### 8.6 Contingency rules (the kept ones)
- **Divergence rescue** (§4.2): one restart at half the LR; logged.
- **Memory fallback** (§4.2): R = 32 roots for every tree arm at that budget.
- **Cost overrun.** If the smoke-measured per-sequence costs project stages 2–4 above 50 GPU-h (the plan projects 38.4,
  §11), every run (screening and main) runs 1.5 epochs: 1,500 steps for main runs and 375 for screening, with parity
  kept.
- **Shared-code fix.** A fix in shared code (`unroll.py`, `tree.py`, `objectives.py`) reruns both members of every
  affected pair.
- Dropped: the curve rule, the G1 rescue, the extension, the mechanics rerun round, the seed rule, weak-λ, V5.

### 8.7 Order of operations
1. **Stage 0 (data).** Manifests (Train, V, probe); generation (Train at 512 tokens; V at 521); teacher-forced
   features for Train, V and B; one target-only reference process on B. Run the data asserts, G0.6 and the canary
   hashes. Tests T8, T9 and T12 must pass first.
2. **Stage 1 (smoke).** G0.1 (all kept tests pass). G0.3 and G0.5 for A0 (the A0 batched V replay is also the V-score
   reference of every run, `--a0-v-replay`); G0.13 (`g013.py`, with its fallback if needed); A0's probe, computed once.
   Measure costs for S2, S4, R2, S4d and R2d (`assemble_gate_inputs.py cost`, cost-overrun rule), and run the M2
   diagnostic. **Freeze** (§12.4). Launcher: `vispec/drafter_rl/scripts/stage1.sh`, then `freeze.sh`.
3. **Stage 2 (screening).** In the order of §5: S2's trials; S2's LR fixed; the first R2 trial and the β check; then
   R2's second trial and S4's trials. Choose configurations.
4. **Stage 3 (training).** Seed-0 main runs of S2, S4, R2, S4d and R2d. V at steps 1,000, 1,500 and 2,000 (dmax 8);
   the probe at steps 0 (copied from A0's), 1,000 and 2,000 for S2, S4 and R2. The mechanics check
   (`assemble_gate_inputs.py mechanics` → `mechanics.json`). Write `selection.json` (`assemble_gate_inputs.py
   selection`). Launcher: `scripts/stage3.sh` (stage 2: `scripts/stage2.sh`).
5. **Stage 4 (evaluation; B opens only after `selection.json` exists).** B T=0 replays of A0, S2, S4, R2, S4d and R2d
   with G0.5 and the hygiene checks; live A0, S4 and R2 at 3x30 and 5x40 with G0.8 and the losslessness readout; G1,
   then G2, then the depth route, the mechanism signature and the end-of-text sensitivity. `gate.py` writes
   `g2_decision.json`, `gate.json` and `gate.md`.
6. **Then** stop. Whatever the outcome, further runs need a new decision (§9).

---------------------------------------------------------------------------------------------------

## 9. Outcomes and what each means for the project

| outcome | meaning | next action |
|---|---|---|
| INCONCLUSIVE | no claim | fix the failing part, rerun it, decide afterwards |
| NO-HEADROOM | Within the tested scope (continued training from A0 on 6k in-domain bench-template prompts with T=0 greedy responses; 12,000 sequence passes; tree terms at 3x30), no kept objective improves the released head by 2 % at 3x30. Full retraining is untested. | Direction 3 stops at gate scale. A larger retraining study is a separate user decision. |
| KILL | Within the tested scope — continued training from A0 for 12,000 sequence passes; bench-template, in-domain T=0 greedy data; tree terms at 3x30 (5x40 for the depth pair); one estimator at fixed β (0.5 or the fallback), K = 8, K′ = 32; one training seed per arm — policy-gradient RL through the deployed tree, used **instead of** the supervised relaxation of the same selection, does not beat it at T=0: below +2 % on every set, while R2 did optimise its own objective on the probe. It says nothing about RL on top of the supervised tree loss, about other estimators, about T=1, or about full-scale training; and with one seed it does not rule out a true effect of +1 to +2 %. | Stop RL drafter training on ViSpec/LLaVA-7B in this form. RL becomes a negative ablation row with exactly this scope. S2 → S4 is the usable supervised by-product (single seed; no sealed set). |
| GRAY | The margin is unclear: between +2 % on some set and the GO bar, or R2 failed its own mechanics check ("tree PG not effective"). | No registered follow-up. The memo lists what would resolve it (a second seed of R2 and S4 ≈ 10 GPU-h; a doubled-β or 4×-λ rerun of R2 and S4 ≈ 10 GPU-h; a 4,000-step pair ≈ 20 GPU-h) for a new decision. |
| GO-candidate | An RL margin of ≥ 5 % over the supervised relaxation may exist at 3x30. With the §8.5 signature it is a selection effect; without it, an unexplained optimisation effect. | Confirmation is a new decision: seeds 1–2 of R2 and S4 (≈ 20 GPU-h), a sealed set, a compute-matched S4 and a placebo-advantage R2 (v2 §4.4, §8.5; about 42 GPU-h in all), then live speed. Nothing is claimed before that. |
| GO-D (depth) | RL helps with deeper trees; it moves the speed frontier only if the speed qualifier holds. | The same confirmation at 5x40. A 5x40 τ win without speed is only reported. |

---------------------------------------------------------------------------------------------------

## 10. Prior expectation (registered before any GPU result; R2 vs S4 only)

**Evidence.**
1. **Literature** (`literature.md` §0–§2, §7).
   - The only matched test (2609.24150): GRPO over the best acceptance-aware supervised loss gains +0.03 to +1.07 % τ,
     median +0.3 %, over 14 settings; tree cells at most +0.67 %. Where GRPO sat on a weaker loss, it lost 1.8–9.6 %.
   - That "GRPO" is deterministic: argmax rollouts under teacher forcing, nothing sampled. **Sampled policy-gradient
     tree RL (R2) has no matched result at all.**
   - FReDraft: the pure score-function estimator does worse than plain SFT; marginalising the immediate term
     analytically wins. R2 keeps the analytic per-token anchor (L_S2) and samples only the selection.
   - RL gains of ≥ 5 % appear only against weak or unmatched controls (GTO +8.9 / +6.0 % vs continued CE; PPOW +7.1 %
     on one set and −4 to −5 % on WMT14; VSD +5.9 / +5.0 % vs the ViSpec checkpoint; TIGER +0.3 to +4.7 % vs ViSpec on
     LLaVA-1.6-7B). Supervised tree- and acceptance-aware losses earn the same margins against the same kinds of
     control (ExitTrain +5.9 / +7.9 %, TreeSpark +6.4 %, HASS +7.7 %, VAT up to +11.4 %).
   - No tree-RL vs tree-supervised head-to-head comparison exists.
2. **Structure.** Only the selection steps cannot be differentiated; S4 relaxes them, R2 samples them.
3. **Headroom at 3x30** (§1.5, items 1–5). Selection loses 0.37–0.53 accepted tokens per root (43–57 % of the gap to
   a perfect drafter); oracle cut +6.8 to +10.5 %; selection-free +11 to +19 %; 40–62 % of cycles already accept all
   4 levels. For R2 to beat S4 by +5 %, RL must capture ≥ 5 points more of an 11–19 % lever than the relaxation does.
4. **Gradient direction** (§1.5, item 6). cos(RL, SoftTree) is 0.58–0.73 (final cut only, design B's relaxation,
   disattenuated), flat across budgets; chain EAL only 0.02–0.54. The relaxation is biased, so the comparison is open.
   The selection-stop share grows from 23–31 % (3x30) to 44–49 % (5x40) and 50–61 % (7x50); any RL edge should grow
   with it.
5. **Disclosure.** Every number in items 3–4, and β, K and the 15 % threshold, were computed on A0's B traces (§1.2).

**Registered predictions.** They are not gating; the memo checks their calibration.

| quantity | prediction (point, 80 % interval) |
|---|---|
| G1: Δ_pool(X\*, A0), 3x30 | +4 % (+1, +7); P(PASS) ≈ 0.80 |
| **G2: Δ_pool(R2, S4), 3x30, T=0** | **+0.5 % (−1.0, +2.0)** |
| G2 outcome | P(NO-HEADROOM) ≈ 0.20, P(KILL) ≈ 0.40, P(GRAY) ≈ 0.35 (about half of it "tree PG not effective"), P(GO-candidate) ≈ 0.05 |
| depth route: Δ_pool(R2d, S4d) at 5x40 | +1.0 % (−1, +3); P(GO-D) ≈ 0.07 |
| S4 − S2, 3x30 | +1 to +4 % |
| S2 − A0, 3x30 | +2 % (0, +5) |
| R2 share of roots with a non-zero advantage (β = 0.5) | 30–50 % |
| M-R2 passes | P ≈ 0.6 |
| M2 cosine (parameter space, disattenuated) | 0.75 (0.55, 0.90) |

**What would change this view.** A GO-candidate that also shows the §8.5 signature: carried by R2, M_sel − N_sel ≥ +10
points with LB > 0, fewer beam and cut stops at an equal or higher miss share, and a margin that grows from 3x30 to
5x40. A win without that signature points to tuning, regularisation or chance, and this gate has no control that can
tell those apart.

---------------------------------------------------------------------------------------------------

## 11. Compute plan and timeline (GPUs 0–2 only)

**Cost basis** (v2 §11; the stage-1 smoke replaces these estimates with measurements).
- Per-sequence costs on an A6000, in seconds per sequence: S2 0.35, S4 0.70, R2 2.30, S4d 0.90, R2d 3.61. R2 and R2d
  are FLOP counts converted at the throughput implied by S2's estimate (about 14 TFLOP/s; `critique_checks.json` →
  `cost`): 0.80 GFLOP per drafter node forward, ×3 with backward, 57 tree roots per sequence, 8 sampled trees with
  gradient per root.
- A main run is 12,000 sequence passes; a screening trial is 3,000. Features are cached.
- Replays: 0.4 GPU-h per checkpoint on B (sequential, dmax 8); about 0.08 GPU-h per batched V replay; live T=0 about
  0.36 GPU-h per arm and budget on B.

| stage | content | GPU-h | wall on 3 GPUs |
|---|---|---|---|
| 0 data | Train+V greedy generation 4.7; teacher-forced features 2.0 (6,600 sequences × 0.8 s ≈ 1.5, budgeted at v2's 2.0); one target-only reference process on B 0.9 | 7.6 | ≈ 3 h |
| 1 smoke | G0.3, G0.5, G0.13, 50-sequence cost and memory probe for S2 / S4 / R2 / S4d / R2d, M2 diagnostic | 1.5 | ≈ 1 h |
| 2 screening | 6 trials: S2 2 × 0.29 = 0.58; S4 2 × 0.58 = 1.17; R2 2 × 1.92 = 3.83; V replays 6 × 0.08 = 0.5 | 6.1 | ≈ 3 h (S2 first, then the β check, then S4 and R2's second trial) |
| 3 training | main runs: S2 1.17, S4 2.33, R2 7.67, S4d 3.0, R2d 12.03 (= 26.2); V curves 15 × 0.07 ≈ 1.0 and the probe (3 arms × 3 checkpoints) ≈ 0.5 | 27.7 | ≈ 12.5 h (R2d bound; the 3x30 arms end by ≈ 10 h) |
| 4 evaluation | B T=0 replays of 6 checkpoints 2.4; live T=0 for A0, S4, R2 at 3x30 and 5x40 (6 runs) 2.2 | 4.6 | ≈ 1.6 h (the 3x30 part overlaps R2d) |
| **total** | | **47.5** (**54.3** with 20 % contingency on stages 2–3) | **≈ 21 h at full packing, ≈ 24 h realistic** |

**Stage-3 packing.** GPU a: R2d (12.0 h). GPU b: R2 (7.7 h), then S4 (2.3 h). GPU c: S2 (1.2 h), S4d (3.0 h), then
the V curves and the probe. The 3x30 decision (G1, G2) can be reached at about 19 h from the start of stage 0; the
depth route at about 21 h.

**Contingent items** (run only when their rule fires):

| item | trigger | GPU-h |
|---|---|---|
| trace-mode replay with the target in the loop | G0.3 fails | ≤ 6 (6 checkpoints × 1.0) |
| live τ as the endpoint at 3x30 (S2 added live) | G0.8 fails at 3x30 | ≤ 0.5 |
| live 5x40 runs of S4d and R2d | G0.8(a) or (b) fails at 5x40 | ≤ 0.8 |
| fp32/TF32 tree construction | G0.13 fails | ≤ 3 |
| β fallback restart of the first R2 trial | §5 | ≤ 0.4 |
| divergence rescue | §4.2 | up to the cost of the restarted run (≤ 12 for R2d) |
| cost overrun → 1.5 epochs | §8.6 | reduces stages 2–3 by 25 % |

**Timeline** (working days from approval). About 3.7k lines plus 12 tests; plan 5 days (4–6).

| days | work |
|---|---|
| D1–D2 | `prompts.py`, `gen_greedy.py`, `features.py`, `drafter_io.py`, `unroll.py`, `objectives.py` (ttt loss), `train.py`, `replay.py`, `eval_tau.py`, `eval_live.py`, `gate.py`; tests T1, T2, T8, T9, T11-LR0, T12, T13, T14. In parallel (data agent): downloads (COCO 0.27 GB, TextVQA 0.31 GB + 21.6 MB, DocVQA 7.40 GB) and the `prompts.py` asserts |
| D3 | stage 0 on GPUs 0–2 (≈ 3 h, data only); `tree.py` (deterministic, stochastic, fp32 construction option), tree objectives (S4, R2), `probe.py`, `mechanism.py`; tests T3, T4, T6, T7 |
| D4 | stage 1 (G0.1, G0.3, G0.5, G0.13, cost probe, M2); freeze; stage 2 (≈ 3 h) |
| D4–D5 | stage 3 (≈ 12.5 h, overnight) |
| D5–D6 | stage 4 (≈ 1.6 h), `gate.py`, decision memo (`results/<date>_drafter_rl/summary.md`) |

**GPU occupancy and run rules (AGENTS.md).** When v2 was written (2026-11-30), GPUs 0–2 were running this user's CAP
jobs and GPUs 3–6 another user's jobs. GPU stages start only when `nvidia-smi` shows GPUs 0–2 idle; the gate never
shares a GPU with a running job. `CUDA_VISIBLE_DEVICES` ⊆ {0, 1, 2}, one process per GPU; never GPUs 3–6. Analysis jobs
set `OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4`. Timed runs wait while the 1-minute load exceeds
0.75 × cores. Every run logs its GPU, per-device batch (1 sequence × roots × trees), effective batch (6 sequences per
step), precision (bf16 autocast + fp32 master + TF32; fp32/TF32 tree construction if G0.13 fired; fp16 replay) and the
measured bottleneck (the 32,064-wide head over tree nodes is expected for S4/R2; ceph feature reads of about 20 MB per
sequence for S2). Every entrypoint is titled `JSH`.

---------------------------------------------------------------------------------------------------

## 12. Implementation plan

### 12.1 Modules (new package `vispec/drafter_rl/`; no existing file is edited)
| module | kind | content | ≈ lines |
|---|---|---|---|
| `prompts.py` | lib + entry | manifests for Train, V and probe (`data_plan.md` §6); seeded group order; disjointness asserts; sealed reserve listed; DocVQA fallback and shortfall rule | 300 |
| `gen_greedy.py` | entry | lossless ViSpec T=0 decoding of a prompt set; 512 or 521 tokens; cut at EOS; records; sharded over GPUs 0–2 by expected wall time; one target-only reference mode for B | 150 |
| `features.py` | lib + entry | teacher-forced KV pass (`reset_tree_mode`, clone); minimal cache; mismatch log; target canary hash | 250 |
| `drafter_io.py` | lib | strict load and save (17 keys + `config.json`, no `.bin`); frozen head loader; checksums and fingerprints; drafter canary (fp16 logits hash) | 140 |
| `unroll.py` | lib | `prefix_pass`; `ttt_unroll(J)` with the `code_map.md` §4.3 mask through `model.layers[0]`; chunked head (logsumexp + gather + top-k, recomputed in backward) | 280 |
| `objectives.py` | lib | `vispec_loss`, `ttt_loss` (S2), `soft_tree` (S4), `tree_pg` (R2); eligible-root sampling | 330 |
| `train.py` | entry | one run per GPU; `--arm {S2,S4,R2,S4d,R2d} --lr --lam --beta --seed --steps --screening --max-roots --probe-max-roots --a0-v-replay --a0-probe --construct-fp32` (the budget follows the arm); logging, gradient-norm ratios, advantage share, exploration cost; V and probe hooks; saving through `drafter_io` | 300 |
| `replay.py` | entry | sequential fp16 deployed replay (`TraceRecorder` `.npz`, dmax 8) for B at T=0; `--batched` for V | 220 |
| `eval_tau.py` | entry (CPU) | τ tables through `simulate.*`; live root-token rule; τ^{−last}; paired prompt-cluster bootstrap (percentile, BCa); stop causes, M_sel and N_sel, stop-cause shift; headroom-normalised gain; speed frontier from the cost model | 400 |
| `eval_live.py` | entry | live T=0 at 3x30 and 5x40; decode timing; losslessness vs the two references; idle-GPU and load guards | 220 |
| `gate.py` | entry (CPU) | reads `gate_config.json`; computes G0, G1, G2, the depth route, the signature and the sensitivity mechanically; refuses to read B before `selection.json` exists; writes `gate.json` and `gate.md` | 300 |
| `tree.py` | lib | batched multi-root EAGLE-2 builder with gradient and exact `topK_genrate` semantics; fp32/TF32 construction option (G0.13); stochastic variant (Gumbel children and beams, frontier-PL cut) with log π; acceptance against z | 540 |
| `probe.py` | lib + entry | tree-pair mechanics probe: A_det, J_β with common random numbers, Ã; sequence-cluster bootstrap | 150 |
| `mechanism.py` | entry | the M2 diagnostic (32 V sequences, 8 per task) | 120 |
| `g013.py` | lib + entry | G0.13: the training construction (bf16 autocast; fp32/TF32; fp16) vs the deployed fp16 trees on the eligible V roots, one check appended per construction | 250 |
| `assemble_gate_inputs.py` | lib + entry (CPU) | `mechanics.json` from the runs' probe files, `selection.json` (tie rule, flat flag, β readout, X\*, XD\*), the cost-overrun projection | 300 |
| `scripts/stage1-4.sh`, `scripts/freeze.sh` | launchers | the stages of §8.7 on GPUs 0–2 with the registered settings; `vispec_data/drafter_rl/stage0.sh` for stage 0 | 350 |

Libraries never import `setproctitle`. Entrypoints set it only inside their `__main__` guard:
`import setproctitle; setproctitle.setproctitle("JSH")`. Every module has a docstring stating its public API. Where v2
is ambiguous or contradicts the code facts, the implementer takes the most literal reading and appends an entry
(section, issue, what was done, why) to `vispec_data/drafter_rl/IMPLEMENTATION_NOTES.md`.

### 12.2 CPU tests (the kept set)
They live in `tests/drafter_rl/`, use the tiny model `tests/motivation/tiny.py` in fp32 through the shared fixture
`tests/drafter_rl/common.py`, print PASS/FAIL lines, exit non-zero on failure, run on CPU (`CUDA_VISIBLE_DEVICES=""`),
and set the title in their `__main__` guard.

| id | test |
|---|---|
| T1 | `ttt_unroll` equals the `topK_genrate` greedy-path scores within 1e-5, including an image-compressed prefix |
| T2 | the drafter-only replay equals live trace mode: tokens and parents equal, \|Δscore\| ≤ 1e-5 |
| T3 | the batched builder equals `topK_genrate` at every root for 3x30, 5x40 and 7x50: tokens and parents equal, scores within 1e-5 |
| T4 | the stochastic tree at β = 1e-4 equals the deterministic tree; PL and frontier-PL log-probs match Monte-Carlo frequencies on a 12-candidate toy within 3 SE |
| T6 | the nested-cut LOO tree estimator (2·10^4 samples) matches the finite-difference ∇J_β on a toy: relative error < 5 %, cosine > 0.98 |
| T7 | Ã at β = 1e-3 equals the deployed A_p at every root (competitors fixed) |
| T8 | strict save/load round trip; missing or prefixed keys raise |
| T9 | after a live `specgenerate`, features equal fresh ones only with `reset_tree_mode` |
| T11-LR0 | an LR = 0 optimizer step (S2, S4 and R2 losses) leaves the weights bitwise unchanged (v2's placebo-permutation half is dropped) |
| T12 | importing `vispec.drafter_rl.*` neither imports `setproctitle` nor changes the process title |
| T13 | EOS bookkeeping: on live T=0 runs of the tiny model whose output contains EOS, including a case where EOS is the bonus token and a case where it is an accepted draft token (forced by choosing `eos_id`), the root-token-rule (accepted, cycles) equals `simulate.rollout` on the replayed trace exactly; the same-cycle-bonus cut must differ on the bonus case |
| T14 | gradcheck of the chunked head's custom backward against a naive head (fp64, random inputs, `torch.autograd.gradcheck`) |
| T15 | `eval_tau`: the paired prompt-cluster bootstrap (pairing shrinks the SE, coverage), `analyse` on tiny replays, the live driver on the CPU, live-vs-replay equality on cap-limited prompts |
| T16 | `gate.py` on synthetic inputs: every outcome and label, the G0 readers and endpoint switches, the mechanics bootstrap, INCONCLUSIVE on a missing mechanics input, the code hash and the test runner |
| TP | `probe.py` / `mechanism.py` on the tiny model: common random numbers, rises / SE, root sampling, the M2 outputs, both command lines |
| T17 | `g013.py` on the tiny model: a construction with the deployed numerics agrees on 100 % of the eligible roots at 3x30 and 5x40 (the per-root comparison is wired right), the bf16 / fp32 constructions report shares, the replay-directory path equals the inline one, the file schema |
| T18 | `assemble_gate_inputs.py` on synthetic run directories: the mechanics schema (read by `gate.mechanics_check`), refusal of differing roots / step-0 probes, the selection rules (tie, flat flag, β readout, X\*, XD\*, G0.5 override), the cost projection (38.4 GPU-h; 1,500 / 375 above 50) |
| T19 | `train.py` defaults and hook contracts on the tiny model: V cap 512, main V dmax 8, probe arms, probe roots independent of `--max-roots`, `--a0-probe`, the V-hook npz cap, `eval_live` budgets, the M2 stratification |

Dropped: T5 (chain REINFORCE vs exact EAL) and T10 (T=1 replay), with their arms.

### 12.3 GPU checks in stage 1
- G0.3 and G0.5 for A0.
- G0.13: bf16 training trees vs fp16 deployed trees on V roots at A0 (≈ 0.2 GPU-h), with its fallback.
- Canary hashes on GPUs 0–2.
- A 50-sequence smoke per arm variant (S2, S4, R2, S4d, R2d): seconds per sequence, peak memory, and the share of time
  spent waiting on the data loader. This feeds the cost-overrun rule and the report of the measured bottleneck.
- **M2 diagnostic** (not gating; about 40 GPU-min by the §11 cost model — 32 sequences × 256 trees with gradient at
  R2's 2.3 s per 8 trees — and up to 45 GB of host memory at K = 256, `--groups` bounds it). On 32 V sequences at A0
  (8 per task, in manifest order: V lists its 50 COCO prompts first), compute:
  - the cosine between ∇Ã (S4, β = 0.5) and a K = 256 REINFORCE estimate of ∇E_π[Â] (R2), in parameter space,
    disattenuated by split halves;
  - R2's gradient SNR at K = 8 (‖mean of 8 single-tree estimates‖ / its bootstrap SD).

  Registered reading: a cosine ≥ 0.9 with low SNR predicts KILL; a cosine ≤ 0.75 means the relaxation is biased, which
  is the only way R2 can win. The value is recorded in the memo before any training run starts.

### 12.4 Freeze procedure
1. Review this draft and resolve the comments in place.
2. Copy it to `vispec_data/drafter_rl/PREREG.md` and write `gate_config.json` with every threshold and grid of §4–§8,
   including: the LR and λ grids and the tie rule (0.3 %); β = 0.5 and the fallback (15 %, 100 steps); G0.3 (99 %,
   ±0.3 %); G0.5 (99 %); G0.6 (0.5 %); G0.8 (1.0 %, ±1.0 %, 1.0 point); G0.13 (98 %); G1 (+2.0 %); G2 (+5.0 %, LB > 0,
   2 sets, −1.0 %; +2.0 %); the mechanics margins (1.0 point, 2 SE, 15 %, 16 sampled trees, 2,000 replicates); the
   signature (+10 points); the speed qualifier (+3.5 %); the losslessness δ clip [0.05, 0.10]; the cost-overrun
   threshold (50 GPU-h).
3. Before the first screening trial, the launcher writes `CODE_HASH.txt`, holding the sha256 of `vispec/drafter_rl/**`
   and `tests/drafter_rl/**`, `PREREG.md` and `gate_config.json`, and the manifest `ids_digest`s.
4. Any later change is appended to §15 with its UTC time and reason. `gate.py` refuses to run if a hash differs from
   `CODE_HASH.txt` without a logged change.

---------------------------------------------------------------------------------------------------

## 13. Risks
| risk | effect | mitigation |
|---|---|---|
| **Single training seed per arm** | a seed effect of about 0.7–1.4 % on Δ(R2, S4) is invisible; a GRAY or a narrow KILL may be seed luck; GO (a) can be reached by luck on 2 sets | stated in every report; the KILL text says "does not rule out +1 to +2 %"; GO-candidate licenses nothing before seeds are run; prompt SE and MDE reported next to every Δ |
| **No sealed set** | B informed β, K and the headroom numbers; a GO on B alone is not a confirmation | B is never used for training or selection; the B-derived choices are disclosed (§1.2); the memo names the sealed set as the first confirmation step |
| **GRAY cannot be resolved without new runs** | an outcome between +2 % and the GO bar, or a failed mechanics check, ends the gate undecided | the memo lists the cheapest resolving runs with GPU-h (§9); no claim is made from GRAY |
| A predictable null: the literature median is +0.3 % and the 3x30 headroom is bounded | GPU time spent on a KILL | the KILL path is 47.5 GPU-h; S2 → S4 is a usable by-product; the depth pair is in the same budget |
| Under-training: 2,000 steps against 10k–90k in GTO and PPOW | false KILL | G1 precondition; the mechanics check on the probe (J_β and Ã against S2); V curves at 3 checkpoints; the residual risk is stated in the memo. No curve rule or extension exists |
| 2-trial grids; no weak-λ or V5 retune | a flat tree term or an under-tuned LR cannot be rescued; a mis-selected trial (V-score SE of a pair difference about 0.3–0.4 %, the size of the tie rule) | step-0 gradient-norm ratios reported; "tree term flat" flag in `selection.json`; identical grids within the pair, so a flat λ hits S4 and R2 alike |
| Weak supervised comparator (one relaxation, 2 trials) | false GO | the same λ grid and anchor for both; S2 reported as a second supervised reference (supervised flag, §8.3) |
| End-of-text bookkeeping (ScienceQA has 19 cycles per prompt) | a fake replay bias or an EOS-only gain | root-token rule; T13; G0.8 at 1 %; τ^{−last} sensitivity; zero-cycle counts |
| RL variance | false KILL for R2 | K = 8 plus the deterministic baseline; nested cuts (K′ = 32); advantage share logged; β fallback; M2 SNR. No rerun round exists |
| A bug in shared code (`tree.py`) | biases S4 and R2 alike | T3, T4, T6, T7, T14, G0.3, G0.5, G0.13; a shared fix reruns both members of each affected pair |
| fp16 ties and orphans as drafters sharpen | wrong trees; replay ≠ live | orphan and tie counters with live fallback; evaluation only in fp16 |
| bf16 training trees vs fp16 deployed trees | training on the wrong selection events | G0.13 (≥ 98 % agreement) with the fp32/TF32 and fp16 construction fallbacks; the gate metric is fp16 replay or live only |
| Label noise at near-ties | small reward errors | x\* = the trajectory token; G0.6 ≤ 0.5 % |
| Cross-process T=0 perturbation (4 of about 120 processes, 11-28) | false lossless failures | canary per job; two references for token comparisons; δ clipped |
| DocVQA download failure | the fallback spends the last clean DocVQA-validation reserve and has fewer distinct pages | the fallback is logged; the shortfall rule keeps Train at 6,000; disjointness from B is by construction |
| Budget specificity | a deep-tree edge is missed | the depth pair; 5x40 and 7x50 reported for every arm |
| Memory of the tree unroll (5x40: 64 roots × 9 trees × 40 nodes) | OOM | chunking and per-level activation checkpointing; R = 32 fallback for every tree arm at that budget |
| Ceph bandwidth (3 runs × about 20 MB per sequence) | idle GPUs | prefetching and 2 workers; measured in the smoke |
| Scale: 6k prompts is about 9 % of ViSpec's stage-2 prompts and about 2 % of its tokens | the result describes continued training only | §9 scopes KILL and NO-HEADROOM; a GO must be retested at scale |
| ScienceQA subject skew (train 80 % natural science vs bench 58 %) | per-subject shift | report ScienceQA τ by subject |
| Timing on a shared node | noisy tok/s | load guard, warm-ups; tok/s never gates |
| GPUs 0–2 busy with other jobs | delayed start | idle check; never share a GPU; never GPUs 3–6 |

---------------------------------------------------------------------------------------------------

## 14. Items decided later, each with its rule
| item | rule in |
|---|---|
| S2's LR; S4's and R2's λ | §5 (V-score, tie rule) |
| X\*, XD\* | §5 |
| β = 1.0 instead of 0.5 | §5 β fallback |
| "tree term flat" flag | §5 |
| restart at half LR | §4.2 divergence rescue |
| R = 32 roots | §4.2 memory fallback |
| `torch.compile` | §4.2 |
| fp32/TF32 or fp16 tree construction | G0.13 |
| 1.5 epochs instead of 2 | §8.6 cost overrun |
| drafter-only replay vs trace-mode replay | G0.3 |
| replay vs live as the endpoint (3x30; 5x40 for the depth route) | §6.1 and G0.8 |
| live τ for an arm with ties or orphans | §8.1 hygiene checks |
| the "tree PG not effective" label | §8.3 |
| the best budget per arm for speed | §2.3 (chosen on V) |
| DocVQA pool shortfall and download fallback | §3.1 |
| promotion of the losslessness check to a gate | §6.2 (only if live τ is the endpoint) |

---------------------------------------------------------------------------------------------------

## 15. Changes after registration (and the v3 change log)

Entries are "N. UTC time, what was known at the time, change, reason".

1. **2026-12-01 (v3 drafted; nothing run yet).** User decision, in the user's words: "remove the repeated controls;
   even with a smaller scope, prove with experimental results that RL was applied, why, the evidence, and what came
   out." Applied as follows.
   - **Kept:** A0, S2, S4, R2, S4d, R2d; one seed (0) per arm; 2 screening trials per arm; the mechanics probe
     (J_β, Ã at steps 0 / 1,000 / 2,000 for S2, S4, R2); the M2 diagnostic; stop causes; M_sel / N_sel; the
     headroom-normalised gain; the speed frontier from the cost model; live tok/s and losslessness for A0, S4, R2 at
     3x30 and 5x40; G0 subset (tests, G0.3, G0.5, G0.6, G0.8, G0.13); G1; G2 (GO-candidate / KILL with the mechanics
     precondition / GRAY); the depth route; the paired prompt-cluster bootstrap; the τ definitions and the EOS rules;
     the data plan (Train 6,000 + V 200 + probe 64; COCO train2014 never train2017; ScienceQA strict pool; TextVQA
     train; DocVQA train @a44195f8 with the disjointness and shortfall rules, and the local-validation fallback if the
     download fails).
   - **Dropped, and why:** S1 (the data-effect control; a repeated control), S3 and R1 (the chain pair: at T=0 the
     chain gradient is exact, so the pair cannot show what RL adds), S5 and R3 (published recipes with no selection
     estimator; R3 samples nothing), H (RL on top of S4; a second question), seed repeats and the S2 A/A (replication,
     not the question), the sealed set C and the O probes (confirmation and shift, after a GO), T=1 trajectories and
     evaluation (ViSpec's T>0 test never reads q, so T=1 adds no opening), G3 and its controls (C-compute, C-placebo,
     C-KL), the extension, the curve rule, the G1 rescue, the mechanics rerun round, the seed rule, weak-λ and V5
     (every one adds runs), the seed-variance term of the interval (no multi-seed run exists to estimate it). Code for
     chain objectives, GTO, TreeSpark, the placebo permutation and T=1 replay/live is not written.
   - **Consequences registered:** GRAY is terminal; the G2 outcome is decided with one seed and prompt-only intervals,
     stated in every report; a GO-candidate licenses a confirmation decision, not a claim; losslessness and the other
     v2 G0 items outside the kept subset are hygiene checks (§8.1) that flag INCONCLUSIVE but do not gate; the G1
     rule is the pooled point estimate ≥ +2.0 % on B (no V-side rescue).
2. **2026-12-01.** w_j fixed at 0.8^j for S2 (and so for every anchor). Reason: the user decision makes S2's grid an
   LR grid of 2, so w_j can no longer be screened; 0.8^j matches deployed usage of the TTT steps (§5). Shared by all
   arms, so it cannot favour S4 or R2.
3. **2026-12-01.** The cost-overrun threshold is 50 GPU-h for stages 2–4 (plan 38.4) in place of v2's 120 (plan 91.8),
   keeping about the same 1.3× margin.
4. **2026-12-01.** The losslessness reference is two target-only processes (the existing baseline plus one new) instead
   of three; prompts where the two disagree are excluded from the check and counted. Reason: the user decision
   budgets one new reference process (0.9 GPU-h).
5. **2026-12-01.** Added §1.5 "Why RL: claim, evidence, and what the result will show" with the numbers of
   `design_a_headroom.json`, `design_b_selection_headroom.json`, `design_b_selection_gradient_check.json`,
   `design_b_selection_recalibration.json` and `critique_checks.json`, re-read on 2026-12-01 to confirm them.
   Numbers that appear only in design text are marked as such (the 43–57 % share is from the `design_a_minimal.md`
   §2 table, computable from `design_a_headroom.json`).

6. **2026-12-02 (review fixes; nothing run on a GPU yet).** The adversarial review of the implementation
   (`review_reduced/review.md`, 15 items) was applied before the freeze. Code (new files only): **D1** `gate.py`: an
   absent or unreadable mechanics input makes the gate INCONCLUSIVE instead of silently turning a KILL-shaped result
   into the terminal GRAY (§8.3 bullet added); `probe.py compare` emits the `quantities` schema the gate reads and
   `assemble_gate_inputs.py mechanics` writes it from the runs' probe files. **D2** G0.13 implemented (`g013.py`,
   T17). **D3** the V replay's rollout cap is 512 (was 521 in `train.py`), as §2.1 registers. **D4** main-run V
   replays use dmax 8 (was 5), as §6.1 registers. **D5** `stage0.sh` runs on GPUs 0–2 only, 4 threads, `nice -n 10`,
   and `features.py` checks GPU idleness itself. **D6** the probe's roots are fixed at 64 (`--probe-max-roots`),
   independent of the memory fallback (§4.2 note 2, §8.3). **D7** `assemble_gate_inputs.py selection` / `cost` and
   the stage launchers replace the hand-written inputs (`selection.json`, the tie rule, the flat flag, the β readout,
   the cost-overrun rule). **D8** the probe's deterministic tree rounds its scores to fp16 as deployed. **D9** the M2
   diagnostic takes 8 V sequences per task. **D10** no separate 521-token probe decode (the probe is in-sample Train,
   §3.1; `gen_greedy --set probe` remains available but unused). **D11** the launchers pass the stage-1 A0 V replay
   to every run (`--a0-v-replay`; a run without it warns). **D12** `eval_live` runs 3x30 and 5x40 by default (7x50 is
   reported only and must be requested). **D13** the step-0 probe is computed once (`--a0-probe`) and S4d / R2d run
   no probe. **D15** no intermediate checkpoints. Found while fixing: the fp32/TF32 construction fallback of
   `train.py` handed the bf16 head copy to the construction (bf16-rounded "fp32 logits"); it now hands the fp32 head
   weight (the bf16 recompute is unchanged). Not a defect, recorded: **D14** ℓ_V is evaluated in fp32 (student bf16,
   labels fp32), identical to `main_mtp.compute_loss` to fp32 precision. Text: §8.1 G0.1 and §12.2 now list T15, T16,
   TP, T17–T19 (as `gate_config`); §12.1 `train.py` CLI corrected and `g013.py` / `assemble_gate_inputs.py` /
   launchers added; §12.3 M2 cost corrected from "about 10 GPU-min" to about 40 (the §11 cost model) and the 8-per-task
   draw stated; §8.7 stages 1 and 3 name their inputs. Open: the third G0.13 fallback (fp16 construction pass inside
   training) is not implemented; if the fp32/TF32 check also fails, stage 2 does not start and a new decision is
   needed. Seed variance remains unestimated (one seed per arm).
7. **2026-12-02 01:30–04:00 UTC (stage 0 run; nothing trained yet).** (a) **GPU set.** §11's "GPUs 0–2 only, never
   3–6" and entry 6's D5 were written while GPUs 3–6 ran another user's jobs. On 2026-12-02 01:24 UTC all seven GPUs
   were idle, so the rule is replaced by: any GPU of the node that is idle at launch (no process, ≤ 1 GiB used), with
   the launcher's idle check and every entrypoint's own guard kept, one process per GPU, and never a GPU that another
   process uses. Stage 0 ran on GPUs 3–6 (`stage0.sh`, `stage0b.sh`); `scripts/common.sh` accepts ids 0–6. No
   scientific setting changes. (b) **OOM fix in `gen_greedy --mode target`** (IMPLEMENTATION_NOTES D11): the
   target-only reference decode ran `run_baseline` without `torch.inference_mode()`; fixed before any reference record
   was written (the four bench reference sets were then decoded in one pass). (c) **Stage 0 actuals** (A0, 3x30, T=0):
   Train 6,000 records in 78 min on 4 GPUs (τ_raw COCO 3.312 / SQA 2.857 / TextVQA 2.971 / DocVQA 2.734; cap share
   0.1 / 0 / 17.8 / 35.6 %; loop share 1.3 / 8.9 / 21.1 / 26.6 %); V 200 (τ_raw 3.307 / 2.853 / 2.932 / 2.779); the
   unused 521-token probe decode was run before D10 removed it and is ignored. The §3.2 feature cache is about 23 MB per
   Train sequence (≈ 96 GB for Train, within the registered 132 GB total).
8. **2026-12-02 03:52–05:35 UTC (stage 1; before the freeze; nothing trained beyond the 10-step cost probes).**
   (a) **Fix D12** (IMPLEMENTATION_NOTES): `replay.py --a0-identity` compared the fp16-loaded drafter's frozen
   tensor with the fp32 checksum of `a0_identity.json` and always failed; the reference is now A0's stored tensor cast
   to the loaded dtype (the fp32 identity of the file is checked as well). No setting changes. (b) **Stage-1 readouts
   as they fell** (the rules of §8.1 applied mechanically by `stage1.sh`): G0.3 and G0.5 passed; G0.13 bf16 failed
   (< 98 %) and its registered fp32/TF32 fallback passed (3x30 0.9944, 5x40 0.9911), so every tree arm runs with
   `--construct-fp32`; measured costs per step of 6 sequences: S2 1.30 s, S4 2.15, R2 13.58, S4d 2.82, R2d 21.36
   (projection for stages 2–4: 34.2 GPU-h < 50, so 2,000 / 500 steps stand); peak memory ≤ 16.4 GB (no memory
   fallback); M2 at A0: raw cosine 0.745, split-half reliability 0.527, disattenuated cosine 0.896, K = 8 SNR 0.462
   (the §12.3 reading: between the "≥ 0.9 predicts KILL" and "≤ 0.75 relaxation biased" marks; recorded here before
   any training run). (c) GPUs used: 3–6 (entry 7a).
9. **2026-12-02 18:55 UTC (after the freeze; stage 3 finished, B not yet read).** `scripts/stage4.sh` passed A0's fp16
   canary (`canary_a0.json`) as `--canary-ref` to the replays and live runs of the *trained* checkpoints, whose
   logits differ from A0's by construction, so every B replay of S2/S4/R2/S4d/R2d exited with "canary mismatch" before
   replaying anything (18:51 UTC; no B number was produced or seen). Change: the trained checkpoints' replays run
   without a reference, and G0.12 for them is a consistency check that the five replay processes of an arm (4 bench
   sets + V) recorded the same fp16 canary and fingerprint; that common value is the `--canary-ref` of the arm's live
   run. A0's own canary check is unchanged. Launcher-only change (`.sh`, not in `CODE_HASH.txt`); no threshold or
   analysis code changed.
10. **2026-12-02 22:02 UTC (first gate run, after B was read; registered contingencies applied, no rule changed).**
   `gate.py run` (with `--allow-hash-mismatch`, entry 9) returned INCONCLUSIVE for three mechanical reasons, each
   with a registered remedy that is now applied: (a) **hygiene tie rule.** Exact fp16 cumulative-score ties at the
   final cut occur in 8.7–9.4 % of A0's trees and 11–14 % of the trained arms' trees (§8.1 threshold 1 %), so by the
   registered rule every arm's τ comes from live runs. Live runs existed for A0, S4, R2 (§6.2); the registered
   contingencies "S2 added live (≤ 0.5 GPU-h)" and "live 5x40 runs of S4d and R2d (≤ 0.8 GPU-h)" are run now (S2,
   S4d, R2d at 3x30 and 5x40, so that every pair sits on one endpoint). Note for the memo: the tie share is a property
   of fp16 scores among 200 candidates, and G0.3 (99.3–99.8 % root agreement, τ within 0.1 %) and G0.8(a) (A0
   replay/live within 0.8 %) show the replay is faithful despite the ties; the rule is followed as registered.
   (b) **G0.8(b) failed at 5x40** (S4's replay/live ratio on TextVQA 0.9954 vs A0's 1.0081, a 1.27-point gap; the
   3x30 budget passed), so the depth route uses live 5x40 τ (the same S4d/R2d live runs). (c) **G0.5 for A0 was
   reported FAIL because the A0 V replay traces no longer existed:** the clean-up command run before the stage-4
   relaunch (entry 9, 18:53 UTC) was meant to delete the unfinished replay directories of the trained checkpoints and
   also matched `replay/A0_v_seq/trace` and `replay/A0_v_batched/trace` (a wrong glob pattern), so stage 4's
   `eval_tau` found the `g05:A0` label with no data. Stage 1 had computed it (shares 0.9957–0.9978, PASS, logged in
   `eval_tau_stage1/`); the two A0 V replays are recomputed now (deterministic) and re-supplied to the final `eval_tau`
   run. The deletion happened after every V-score that used `A0_v_batched` had been computed (stage 3 ended 18:48
   UTC). The G2 statistics seen at this point
   (replay: R2 − S4 = −0.47 % pooled [−0.76, −0.19]; live: −0.42 % [−0.77, −0.07]; all four sets < +2 % on both
   endpoints) are recorded here so that the final gate run cannot be read as a second look: the 3x30 verdict shape
   was KILL on both endpoints before the contingency runs started.

(Append later entries below.)
