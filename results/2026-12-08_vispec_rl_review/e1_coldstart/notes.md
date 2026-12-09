# E1: cold-start trace PPO for the ViSpec draft-depth controller, trained to convergence (CPU, simulation)

Date: 2026-12-08 (UTC 13:26-13:45). Everything ran on CPU; no GPU was used.

The protocol was pre-registered in [PROTOCOL.md](PROTOCOL.md) at 13:27 UTC, before any training. Its
Addendum A was written at 13:32 UTC, after the primary results were known, and is post hoc and
exploratory. All numbers are in [results.json](results.json).

## Answer

**The 11-25 trace-PPO cold-start "failure" was under-training. The 11-24 live PPO is a different setup
and was not retested. Trained longer, cold-start PPO reliably
learns to the confidence rule's level. On held-out traces it matches the rule within ±1% but does not
beat it.**

- **Learning.** All 16 runs (2 reward variants x 8 seeds) leave the always-depth-6 plateau
  (0.968 x fixed-20 on validation).
  - Escape (first evaluated update with validation > 1.0) comes at update 40-110. The median is 60 for
    the oracle reward and 70 for the gain reward, which is 13.5k-36.2k simulated cycles.
  - The 11-25 run stopped at update 20, after 6.3k-8.7k cycles. This rerun reproduces that run's first
    20 updates exactly (identical cycle counts).
- **Validation.** The validation-selected checkpoints peak at 1.0330-1.0367 x fixed-20. The rule
  scores 1.0338, so 15/16 runs peak at or above it (mean +0.18%). Both arms are selected on the same 53
  prompts, so this comparison is optimistic.
- **Primary endpoint** (246 unused traces, selected checkpoint vs rule):
  - 16/16 runs pass TOST at ±1%.
  - Point estimates run from -0.38% to -0.10%. The seed mean is **-0.20%, 90% CI [-0.41, +0.00]**.
  - 0/16 runs have a CI lower bound above 0, and 4/16 are significantly (but negligibly) below the rule.
  - The pre-registered "beats the rule" criterion was not met by either deployment checkpoint:
    oracle -0.24% [-0.47, +0.00], gain -0.15% [-0.37, +0.07].
  - The pre-registered "reaches the rule" criterion (16/16 TOST) was met.
- **Post hoc, 1000 updates.**
  - Validation keeps creeping up to 1.0364-1.0396.
  - Held-out for the selected checkpoints closes to a seed mean of -0.03% [-0.23, +0.18], range -0.25%
    to +0.07%. 16/16 pass TOST and 0/16 are above 0.
  - Longer training removes the small deficit but does not produce a gain.
- **Headroom.** On the same held-out traces, the non-causal clairvoyant policies are far above the rule:
  DP +9.36% and one-cycle (myopic) +8.38%. That headroom needs acceptance lengths known in advance. The
  causal linear PPO policy and the causal confidence rule saturate at the same level, about 26% of the
  DP-clairvoyant gain over fixed depth 3 on validation.

## Protocol as run (details in PROTOCOL.md)

- **Task.** Per-cycle draft depth for ViSpec (LLaVA-1.6-Vicuna-7B target with the ViSpec draft) at
  T=0, batch 1, candidate budget 20, max depth 6. After each expansion the policy decides whether to
  continue or stop.
- **Simulation.** A trace replay of vispec_data/motivation/main, with each dataset's cost model fit on
  the train split of results/2026-11-25_oracle_rl/splits.json: 230 train, 53 validation and 71 test
  prompts.
- **Policy.** The linear `LinearDepth` from vispec/rl/oracle_train.py. It has 5 causal features: depth,
  best cumulative log-prob, top-2 margin, drop from the previous level, and context length.
- **Training.** PPO from vispec/rl/ppo.py: clip 0.2, 4 epochs, minibatch 256, Adam lr 0.005, ent 0.01,
  vf 0.5, grad-norm 0.5. Returns use gamma 1, GAE lambda 0.9, and each update uses 1024 depth decisions.
- **Initialisation.** PyTorch default nn.Linear init. This is random, not zero, and no
  `--init-confidence` was used.
- **Rewards.** Both variants that oracle_train.py supports:
  - `oracle`: telescoping oracle cost-to-go, x100.
  - `gain`: tokens minus reference rate x cycle time, x0.25, with an EMA reference.
- **Runs.** Seeds 0-7 for each variant, 300 updates each, with validation at updates 1, 10, ..., 300
  (31 checkpoints).
- **Code.** `train_one` was copied verbatim into code/train_cold.py, adding only checkpoint export. The
  determinism check passed: oracle seed 0 reproduces the review probe's validation curve, and its
  update-90 weights are bit-identical.
- **Selection.** The highest validation/fixed20 checkpoint, with ties going to the earliest. The rule
  threshold was also chosen on validation (tau = 0.1, asserted in code). Nothing was selected on the 246
  traces or on the test split.
- **Held-out set.** 246 traces defined exactly as in evidence/c2_coldstart/sealed_probe.py:
  - the 46 motivation-TextVQA traces outside the 11-25 splits;
  - the 200 A0 V-set replays.
  - The strata are COCO 50, ScienceQA 50, TextVQA 96 and DocVQA 50.
  - No controller was trained or selected on them. However, **they are not blind**: the review probe
    scored the rule and several policies on them, including the exact oracle/seed-0/update-90
    checkpoint that is this experiment's oracle_s0 primary row.
- **Statistic.** R = mean over datasets of [mean prompt tok/s(policy) / mean prompt tok/s(rule)].
  - CIs come from a paired, prompt-level percentile bootstrap, stratified by dataset, with B = 10000 and
    seed 20261208. Every arm uses the same resamples.
  - TOST(±1%) passes iff the 90% CI lies inside (0.99, 1.01).
- **Compute.** CPU only (`CUDA_VISIBLE_DEVICES=`), nice 10, OMP/MKL/OPENBLAS = 2 threads, torch 1
  thread, at most 8 concurrent processes.
  - A 300-update run takes 8-15 s at 8 in parallel. The 16-run batch took 49 s and the post hoc
    1000-update batch 121 s.
  - Evaluation took 24 s, plus 11 s for the addendum.

## Deviations and additions

- **No deviation from the registered design.** Seeds, updates, reward variants, hyperparameters,
  selection rule, held-out definition, statistic and decision rules ran as written.
- **Post hoc Addendum A** (exploratory; registered in PROTOCOL.md after the primary results):
  - A1 reran all 16 runs to 1000 updates, because 7/8 gain runs peaked at update 260-300. The first 300
    updates of every long run are identical to the main runs: same checkpoints, same validation, same
    cycle counts.
  - A2 split the primary held-out result by trace source.
- **Extra figures** beyond the requested one:
  - fig_heldout_forest.png: the primary endpoint plus the A1 points.
  - fig_coldstart_curve_u1000.png: A1.
- **Escape-update resolution.** Validation is only evaluated every 10 updates (plus update 1), so the
  escape update is resolved to 10 updates. This was registered.

## Main table: per seed (primary = selected checkpoint on 246 held-out traces)

Validation is tok/s relative to fixed depth 3 / budget 20 on the 53 validation prompts, where the rule
scores 1.0338. Held-out R-1 is relative to the validation-selected confidence rule. "u300" is the last
checkpoint (secondary S1). The test71 column is exploratory (X2): that split was already used in the
11-25 reports.

| run | escape update | stays > 1.0 from | peak val (update) | peak - rule (val) | final val u300 | held-out R-1, selected [90% CI] | TOST | held-out R-1, u300 [90% CI] | TOST | mean depth (rule 3.75) | test71 R-1, selected (exploratory) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle_s0 | 60 | 200 | 1.0346 (90) | +0.07% | 1.0286 | -0.34% [-0.60, -0.08] | pass | -0.77% [-1.09, -0.44] | FAIL | 3.05 | +0.13% [-0.25, +0.51] |
| oracle_s1 | 50 | 50 | 1.0361 (230) | +0.22% | 1.0337 | -0.19% [-0.43, +0.05] | pass | -0.26% [-0.46, -0.05] | pass | 3.12 | +0.36% [+0.01, +0.73] |
| oracle_s2 | 60 | 60 | 1.0357 (180) | +0.18% | 1.0341 | -0.13% [-0.33, +0.08] | pass | -0.18% [-0.41, +0.06] | pass | 3.46 | +0.11% [-0.17, +0.40] |
| oracle_s3 | 70 | 70 | 1.0367 (90) | +0.28% | 1.0297 | -0.10% [-0.34, +0.13] | pass | -0.57% [-0.75, -0.39] | pass | 3.28 | +0.28% [-0.04, +0.61] |
| oracle_s4 | 60 | 60 | 1.0349 (270) | +0.10% | 1.0332 | -0.16% [-0.40, +0.07] | pass | -0.22% [-0.46, +0.02] | pass | 3.18 | +0.54% [+0.18, +0.91] |
| oracle_s5 | 40 | 40 | 1.0354 (250) | +0.16% | 1.0267 | -0.38% [-0.64, -0.11] | pass | -0.80% [-1.11, -0.48] | FAIL | 2.98 | +0.16% [-0.21, +0.54] |
| oracle_s6 | 80 | 80 | 1.0356 (300) | +0.18% | 1.0356 | -0.15% [-0.39, +0.09] | pass | -0.15% [-0.39, +0.09] | pass | 3.22 | +0.44% [+0.09, +0.81] |
| oracle_s7 | 70 | 120 | 1.0367 (190) | +0.28% | 1.0344 | -0.24% [-0.47, +0.00] | pass | -0.23% [-0.45, -0.01] | pass | 3.16 | +0.43% [+0.10, +0.77] |
| gain_s0 | 40 | 100 | 1.0330 (180) | -0.08% | 1.0294 | -0.36% [-0.56, -0.14] | pass | -0.55% [-0.73, -0.36] | pass | 3.50 | -0.20% [-0.51, +0.12] |
| gain_s1 | 70 | 70 | 1.0359 (300) | +0.20% | 1.0359 | -0.16% [-0.40, +0.07] | pass | -0.16% [-0.40, +0.07] | pass | 3.40 | +0.15% [-0.19, +0.48] |
| gain_s2 | 110 | 110 | 1.0350 (300) | +0.12% | 1.0350 | -0.27% [-0.52, -0.02] | pass | -0.27% [-0.52, -0.02] | pass | 3.06 | +0.24% [-0.11, +0.61] |
| gain_s3 | 70 | 70 | 1.0366 (300) | +0.26% | 1.0366 | -0.15% [-0.37, +0.07] | pass | -0.15% [-0.37, +0.07] | pass | 3.42 | +0.22% [-0.07, +0.52] |
| gain_s4 | 90 | 90 | 1.0363 (290) | +0.23% | 1.0355 | -0.15% [-0.37, +0.07] | pass | -0.13% [-0.33, +0.08] | pass | 3.42 | +0.20% [-0.10, +0.50] |
| gain_s5 | 50 | 110 | 1.0357 (260) | +0.19% | 1.0345 | -0.16% [-0.37, +0.05] | pass | -0.11% [-0.32, +0.11] | pass | 3.46 | +0.12% [-0.16, +0.40] |
| gain_s6 | 70 | 70 | 1.0355 (290) | +0.17% | 1.0353 | -0.13% [-0.34, +0.08] | pass | -0.20% [-0.42, +0.01] | pass | 3.46 | +0.11% [-0.18, +0.39] |
| gain_s7 | 100 | 100 | 1.0363 (280) | +0.24% | 1.0293 | -0.20% [-0.43, +0.04] | pass | -0.56% [-0.75, -0.36] | pass | 3.19 | +0.50% [+0.14, +0.88] |

"Stays > 1.0 from" is the first evaluated update after which validation never drops back to <= 1.0.
The oracle reward drifts more after its peak.

The oracle_s0 primary row (update 90) is the same checkpoint the review probe had already scored
(-0.34% [-0.59, -0.08] with its 2000-resample bootstrap). That row was known in advance.

## Pooled summary (246 held-out traces)

| pooled (held-out 246) | mean R-1 over seeds | SD | range | TOST pass | CI lo > 0 | CI hi < 0 | seed-averaged R-1 [90% CI] |
|---|---|---|---|---|---|---|---|
| oracle_selected | -0.21% | 0.10 | [-0.38, -0.10] | 8/8 | 0 | 2 | -0.21% [-0.43, +0.01] |
| oracle_last (u300) | -0.40% | 0.27 | [-0.80, -0.15] | 6/8 | 0 | 5 | -0.40% [-0.60, -0.19] |
| gain_selected | -0.20% | 0.08 | [-0.36, -0.13] | 8/8 | 0 | 2 | -0.20% [-0.40, +0.01] |
| gain_last (u300) | -0.27% | 0.18 | [-0.56, -0.11] | 8/8 | 0 | 3 | -0.27% [-0.46, -0.07] |
| **all16_selected** | **-0.20%** | 0.09 | [-0.38, -0.10] | **16/16** | **0** | 4 | **-0.20% [-0.41, +0.00]** |
| all16_last (u300) | -0.33% | 0.23 | [-0.80, -0.11] | 14/16 | 0 | 8 | -0.33% [-0.52, -0.13] |

The seed-averaged CI resamples prompts only, with the 8 or 16 policies held fixed. Seed-to-seed spread
is the SD column.

The deployment checkpoint is the across-seed validation-best, as oracle_train.main picks it:

| deployment checkpoint | run | update | validation | held-out R-1 [90% CI] | TOST | test71 R-1 [90% CI] (exploratory) |
|---|---|---|---|---|---|---|
| oracle | oracle_s7 | 190 | 1.0367 | -0.24% [-0.47, +0.00] | pass | +0.43% [+0.10, +0.77] |
| gain | gain_s3 | 300 | 1.0366 | -0.15% [-0.37, +0.07] | pass | +0.22% [-0.07, +0.52] |
| both | oracle_s7 | 190 | 1.0367 | -0.24% [-0.47, +0.00] | pass | +0.43% [+0.10, +0.77] |

**Pre-registered interpretation.**
- "Reaches the rule" (16/16 TOST): **yes**.
- "Beats the rule" (deployment R-1 > +1% with CI lower bound > 0): **no**, for oracle, gain and both.
- "Fails for a seed" (CI upper bound < -1%): **none**.

## Secondary and exploratory results

### S2 and X3: reference arms on the same traces

| reference arm | held-out R-1 [90% CI] | mean depth | decision agreement with rule | test71 R-1 [90% CI] |
|---|---|---|---|---|
| fixed20_depth3 | -2.44% [-2.80, -2.06] | 3.00 | 0.236 | -2.61% [-3.45, -1.76] |
| always_depth6 | -6.14% [-6.37, -5.91] | 6.00 | 0.201 | -6.09% [-6.52, -5.63] |
| dp_clairvoyant | +9.36% [+9.04, +9.68] | 2.35 | 0.109 | +9.40% [+8.68, +10.10] |
| myopic_clairvoyant | +8.38% [+8.05, +8.69] | 2.42 | 0.222 | +8.50% [+7.75, +9.23] |
| warm1125_oracle (S2) | +0.17% [+0.07, +0.26] | 3.62 | 0.882 | +0.27% [+0.08, +0.47] |
| warm1125_gain (S2) | +0.14% [+0.05, +0.23] | 3.62 | 0.879 | +0.26% [+0.07, +0.47] |
| cold1125_oracle (20 updates) | -6.14% [-6.37, -5.91] | 6.00 | 0.201 | -6.09% [-6.52, -5.63] |
| cold1125_gain (20 updates) | -5.98% [-6.19, -5.75] | 5.95 | 0.202 | -5.93% [-6.34, -5.48] |

- These reproduce the review probe's point estimates exactly: warm +0.17/+0.14%, cold1125 -6.14%,
  fixed20 -2.44%, DP +9.36% and myopic +8.38%.
- **S2.** The 11-25 warm-start PPO pass TOST and are +0.14-0.17% above the rule on held-out, with CIs
  above 0. However, they never left their rule initialisation: 88% of their decisions agree with the
  rule and the weights barely moved from the init. That tiny gain is a perturbation of the rule, not a
  learned policy, and it is far below the pre-registered +1% bar.
- **Planning share.** Validation levels on the same 53 prompts:
  - DP clairvoyant 1.1326, myopic clairvoyant 1.1214, rule 1.0338, always-depth-6 0.968.
  - Default 3x30 is 0.9891.
  - The DP-myopic gap (planning) is small next to the myopic-rule gap (information).

### X2: the 71-prompt test split (already used in 11-25 reports)

- All 16 selected checkpoints pass TOST.
- The seed mean is **+0.24% [-0.06, +0.54]**. 5/16 runs have a CI lower bound above 0, and the
  maximum is +0.54%.
- On held-out the same policies are at -0.20%. The sign of the PPO-rule difference therefore changes
  between trace sets at the ±0.3% level. Only the equivalence (|difference| < 1%) is robust, not the
  sign.

### X1: held-out R at every evaluated checkpoint (point estimates; never used for selection)

- Across all 496 checkpoints of the 300-update runs, none is above the rule on held-out. The best is
  -0.05% (oracle_s3, update 80).
- Validation and held-out R correlate at r = 0.985 across the 379 post-escape checkpoints
  (validation > 1.0). Validation selection is therefore a good ranking proxy. Its level is
  optimistic, though: the validation peaks are +0.18% above the rule on average.

### X4: decisions

- The selected PPO policies use shallower trees than the rule: mean depth 2.98-3.50 against 3.75.
- They choose the same final depth as the rule at only 51-66% of root positions, yet reach the same
  throughput. The optimum is flat: many different depth schedules are within 0.4% of each other.
- Per dataset, PPO is below the rule on COCO in every run (-0.43 to -1.44%) and near zero on ScienceQA
  (-0.10 to +0.40%).

### Reproducibility checks (registered)

- oracle_s0 at update 90 is bit-identical to the review probe's update-90 policy, with validation
  1.0346 and 33658 cycles.
- Update-20 cycle counts for oracle seeds 0-2 are 7386/6949/6296 and for gain seeds 0-2 are
  8282/8668/6882. Both match the 11-25 console log.

## Post hoc Addendum A (exploratory)

### A1: training to 1000 updates

Selection is now over 101 checkpoints.

| run | selected update | selected val | final val u1000 | held-out R-1 selected [90% CI] | TOST | held-out R-1 u1000 [90% CI] | TOST |
|---|---|---|---|---|---|---|---|
| oracle_s0 | 860 | 1.0373 | 1.0349 | -0.05% [-0.27, +0.17] | pass | -0.07% [-0.29, +0.14] | pass |
| oracle_s1 | 640 | 1.0378 | 1.0337 | +0.04% [-0.16, +0.24] | pass | -0.15% [-0.34, +0.04] | pass |
| oracle_s2 | 1000 | 1.0386 | 1.0386 | +0.02% [-0.20, +0.24] | pass | +0.02% [-0.20, +0.24] | pass |
| oracle_s3 | 850 | 1.0385 | 1.0379 | +0.05% [-0.16, +0.25] | pass | +0.05% [-0.17, +0.27] | pass |
| oracle_s4 | 1000 | 1.0389 | 1.0389 | +0.07% [-0.14, +0.28] | pass | +0.07% [-0.14, +0.28] | pass |
| oracle_s5 | 1000 | 1.0364 | 1.0364 | -0.25% [-0.48, -0.00] | pass | -0.25% [-0.48, -0.00] | pass |
| oracle_s6 | 910 | 1.0371 | 1.0223 | -0.09% [-0.30, +0.13] | pass | -1.12% [-1.26, -0.97] | FAIL |
| oracle_s7 | 860 | 1.0396 | 1.0254 | +0.01% [-0.20, +0.23] | pass | -0.85% [-0.99, -0.70] | pass |
| gain_s0 | 900 | 1.0375 | 1.0367 | -0.05% [-0.26, +0.16] | pass | -0.08% [-0.29, +0.12] | pass |
| gain_s1 | 990 | 1.0383 | 1.0378 | -0.03% [-0.24, +0.18] | pass | +0.00% [-0.19, +0.20] | pass |
| gain_s2 | 910 | 1.0365 | 1.0364 | -0.08% [-0.31, +0.14] | pass | -0.09% [-0.31, +0.13] | pass |
| gain_s3 | 1000 | 1.0383 | 1.0383 | +0.03% [-0.18, +0.24] | pass | +0.03% [-0.18, +0.24] | pass |
| gain_s4 | 1000 | 1.0379 | 1.0379 | +0.02% [-0.19, +0.23] | pass | +0.02% [-0.19, +0.23] | pass |
| gain_s5 | 810 | 1.0395 | 1.0354 | -0.01% [-0.23, +0.20] | pass | -0.12% [-0.32, +0.08] | pass |
| gain_s6 | 930 | 1.0390 | 1.0317 | -0.03% [-0.24, +0.18] | pass | -0.27% [-0.43, -0.10] | pass |
| gain_s7 | 990 | 1.0372 | 1.0366 | -0.13% [-0.36, +0.11] | pass | -0.05% [-0.25, +0.15] | pass |

Pooled:
- **Selected checkpoints.** Seed mean -0.03% [-0.23, +0.18], range [-0.25, +0.07], SD 0.08. 16/16
  pass TOST and 0/16 have a CI lower bound above 0.
- **Last checkpoints (u1000).** Mean -0.18%. 15/16 pass TOST; oracle_s6 fails at -1.12% after a late
  collapse.

The gain reward is the more stable of the two late in training: last-checkpoint SD 0.10 against 0.45
for oracle. All 16 selected validations exceed the rule (1.0364-1.0396), yet none is above the rule on
held-out. The validation advantage of +0.25-0.56% did not transfer. The 1000-update selection is post
hoc and looks at the 246 traces again, so treat it as descriptive.

### A2: per source (primary selected checkpoints)

- 46 motivation-TextVQA traces: seed mean -0.39% [-0.71, -0.08].
- 200 V-set replays: seed mean -0.18% [-0.39, +0.03].
- The 11-25 warm PPO is about +0.2% on both sources.

The deficit appears in both sources. It is larger on the motivation traces, which come from the same
source as the training data. So it is not explained by the V-set replays being a different source.

## What this supports (and what it does not)

- **RL was applied.**
  - Formulation: an episodic MDP over draft-and-verify cycles. The state is causal draft-tree
    statistics, the action is continue or stop after each expansion, and the reward is negative
    simulated cycle time, either as oracle cost-to-go differences or as tokens minus a reference rate
    times time.
  - Training: PPO with GAE, from random initialisation.
- **Evidence.** fig_coldstart_curve.png shows all 16 runs leaving the degenerate always-depth-6 policy
  and levelling off at the hand-designed confidence rule. fig_heldout_forest.png shows the held-out
  equivalence.
- **Result.** RL reaches the rule but does not beat it.
  - Held-out: -0.20% [-0.41, +0.00] at 300 updates, and -0.03% [-0.23, +0.18] post hoc at 1000
    updates; 16/16 within ±1%.
  - Correction to the earlier memo: the earlier "random-init PPO fails (0.968x)" was under-training,
    with 20 updates against an escape at 40-110.
- **Does not support** any claim that RL beats the rule, or any live (GPU) claim. A large headroom
  remains (+8-9%), but only clairvoyant policies that see future acceptance can reach it.

## Caveats

1. **Simulation only.** The simulator flatters adaptive policies: the rule scored +4.29% simulated
   against +1.67% live on the same 71 prompts. Equivalence here does not establish live equivalence,
   although the 11-25 live result (warm-start oracle PPO vs rule +0.23%, 95% CI [-0.40, +0.87], n=71)
   is consistent with it.
2. **The held-out traces are unused but not blind.** The review probe had already scored the rule, the
   11-25 policies and the oracle_s0 update-90 checkpoint, which is one of the 16 primary rows. Addendum
   A1 is an additional, post hoc look.
3. **Both arms are validation-selected on the same 53 prompts:** the rule over 7 thresholds and PPO
   over 31 (or 101) checkpoints. Validation "wins" over the rule (15/16 at 300 updates, 16/16 at 1000)
   did not survive on held-out (0/16 above the rule).
4. **The sign of the small PPO-rule difference depends on the trace set:** -0.20% on held-out and
   +0.24% on test71. Only the |difference| < 1% equivalence is robust.
5. **Scope.** The ceiling applies to the linear 5-feature policy class at budget 20, depth-only control.
   A richer policy or action space (budget) was not tested here.
6. **Cold start means PyTorch's default random linear init, not zero init.** The CI is over prompts
   with policies held fixed; seed variability is reported separately as SD across seeds.

## Files

- PROTOCOL.md: the pre-registration, with post hoc Addendum A appended.
- results.json: all numbers, including per-run rows, pooled results, deployment checkpoints,
  references, validation levels and curves, the test71 exploratory results, A1, A2, the reproducibility
  checks and compute.
- eval_raw.json and eval_addendum.json: intermediate outputs, fully contained in results.json.
- Figures:
  - fig_coldstart_curve.png: the requested figure. Validation/fixed20 against update; top row full
    range with reference lines for DP clairvoyant, myopic clairvoyant, the rule and always-depth-6;
    bottom row a zoom with the selected checkpoints marked.
  - fig_heldout_forest.png: primary endpoint forest plot with the A1 points.
  - fig_coldstart_curve_u1000.png: A1 curves.
- runs/*.json and runs_u1000/*.json: per-run logs, every validated checkpoint's policy, and the
  selected checkpoint.
- logs/ and logs_u1000/: console output.
- smoke/: a 120-update smoke run that reproduces the review probe.
- code/:
  - train_cold.py: training (a verbatim copy of train_one plus checkpoint export).
  - eval_heldout.py: primary, secondary and exploratory scoring; the 246-trace loader is verbatim from
    sealed_probe.py.
  - eval_addendum.py: A1 and A2.
  - make_figures.py, finalize.py.
  - run_all.sh, run_u1000.sh.
  - orig_cold_probe.py and orig_sealed_probe.py: copies of the review probes.

## Reproduce

Run from /ceph_data/jsh030809/SD-RL (CPU only):

```
results/2026-12-08_vispec_rl_review/e1_coldstart/code/run_all.sh        # 16 x 300 updates, 8 parallel
results/2026-12-08_vispec_rl_review/e1_coldstart/code/run_u1000.sh      # post hoc A1
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -B results/2026-12-08_vispec_rl_review/e1_coldstart/code/eval_heldout.py
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -B results/2026-12-08_vispec_rl_review/e1_coldstart/code/eval_addendum.py
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -B results/2026-12-08_vispec_rl_review/e1_coldstart/code/make_figures.py
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -B results/2026-12-08_vispec_rl_review/e1_coldstart/code/finalize.py
```
