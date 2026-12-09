# E1 protocol: cold-start trace PPO trained to convergence (pre-registered)

Written 2026-12-08 13:27 UTC, before any E1 training or evaluation was run.
Changes made after this point are listed in notes.md under "Deviations".

## Question

The 11-25 random-init ("cold-start") trace PPO for the per-cycle draft-depth controller stopped at
0.968x of fixed-20 on validation. It had only 20 updates (vispec_data/oracle_rl/20261125/train/console.log).
A review probe (evidence/c2_coldstart/cold_probe.py, cold_oracle_s0.txt) ran one seed longer. It
left the always-depth-6 plateau at update 50-60 and peaked at 1.0346 validation/fixed20 at update 90.
The validation-selected confidence rule scores 1.0338. The validation score then drifted to 1.021 by
update 120.

E1 asks three things:
1. With 8 seeds, 300 updates and both reward variants, does cold-start PPO reliably learn?
2. Where does it plateau relative to the confidence rule?
3. Is its validation-selected checkpoint equivalent to the rule (within +-1%) on traces never used for
   training or selection?

## Fixed design

- Code: vispec/rl/oracle_train.py (sha256 e95c6035...bf5b) and vispec/rl/ppo.py (eaf8afe2...423f), imported
  unchanged. A copy of `train_one` adds only checkpoint export at each validation step. It consumes no
  extra randomness.
- Data: run root vispec_data/motivation/main. Splits are results/2026-11-25_oracle_rl/splits.json
  (sha256 7a01be8f...4fda): train 230 / validation 53 / test 71 prompts. The cost model is fit on the
  train-split profiles of each dataset, as in oracle_train.load_episodes.
- Policy: linear depth policy LinearDepth with 5 causal features and a continue/stop decision after each
  expansion. Max depth is 6, candidate budget 20, T=0 lossless.
- Cold start: PyTorch default nn.Linear initialisation (Kaiming-uniform), exactly as oracle_train.py does
  without `--init-confidence`. This is random initialisation, not zero initialisation.
- Reward variants: both kinds that oracle_train.py supports for cold start.
  - `oracle`: oracle cost-to-go difference, x100. This was the main 11-25 variant.
  - `gain`: tokens minus reference rate x cycle time, x0.25, with an EMA reference.
- Seeds: 0, 1, 2, 3, 4, 5, 6, 7 for each variant, so 16 runs.
- Hyperparameters are the oracle_train.py defaults except where the task fixes them:
  - Set by the task: 300 updates, and validation every 10 updates (plus updates 1 and 300).
  - Defaults: rollout 1024 depth decisions per update, Adam lr 0.005.
  - PPO: 4 epochs, minibatch 256, clip 0.2, vf_coef 0.5, ent_coef 0.01, max_grad_norm 0.5.
  - Returns: gamma 1.0, GAE lambda 0.9.
  - torch.set_num_threads(1).
- Validation metric: `ot.relative_speed(validation, policy)`. It is the mean over the 4 datasets of the
  mean prompt tok/s under the policy, divided by the same mean under fixed (depth 3, budget 20).
  Checkpoints are evaluated at updates 1, 10, 20, ..., 300, which gives 31 per run.
- Checkpoint selection: highest validation/fixed20 only. Ties go to the earliest checkpoint, as in
  train_one's strict ">". Nothing is selected on the 246 traces or on the test split.
- Rule: confidence threshold chosen on the validation split from ot.CONFIDENCE_THRESHOLDS. It is expected
  to be 0.1, at 1.0338 validation/fixed20. The code asserts the selection rather than hard-coding it.

## Held-out set: the 246 unused traces

These are defined exactly as in evidence/c2_coldstart/sealed_probe.py:
- The 46 motivation TextVQA traces whose sample ids are in none of the 11-25 train/val/test lists.
- The 200 A0 V-set replay traces in vispec_data/drafter_rl/runs/replay/A0_v_seq/trace: 50 each for COCO,
  ScienceQA, TextVQA and DocVQA.

The resulting strata are COCO 50, ScienceQA 50, TextVQA 96 and DocVQA 50. Each dataset's cost model and
prefix model are fit on its own 11-25 train-split profile.

**These traces are unused but not blind.** No controller was trained or selected on them. However, the
review probe (evidence/c2_coldstart/sealed_probe.txt) has already scored the rule and several policies on
them:
- the 11-25 warm PPO: +0.17% and +0.14%;
- the 11-25 cold PPO: -6.14%;
- the probe's seed-0 oracle checkpoint at update 90: -0.34% [-0.59, -0.08];
- fixed20, DP clairvoyant and myopic clairvoyant.

Training is deterministic given (variant, seed), so the oracle/seed-0 run below reproduces the probe's
trajectory. If its selected checkpoint is again update 90, that seed's primary result is already known.
The review also reran oracle seeds 1-2 on validation (peaks 1.0351 and 1.0350), so parts of those
validation curves are also already known.

## Endpoints

Statistic used throughout: for an arm A against the rule, on any trace set,
R = mean over datasets d of [mean_{prompts in d} tok/s(A) / mean_{prompts in d} tok/s(rule)].
This is the same pooled ratio as in sealed_probe.py and relative_speed. CIs come from a paired
percentile bootstrap at the prompt level, stratified by dataset, with B = 10000 and generator seed
20261208. Every arm uses the same resample indices.

**Primary.** For each of the 16 runs, R of the validation-selected checkpoint against the rule on the
246 traces, with its 90% CI.
- TOST equivalence with a +-1% margin passes iff the 90% CI lies inside (0.99, 1.01). This is two
  one-sided tests at alpha = 0.05.

**Secondary**
- S1: R, 90% CI and TOST for the last checkpoint (update 300) of every run.
- S2: R, 90% CI and TOST for the 11-25 warm-start PPO checkpoints, `oracle` and `gain`, from
  vispec_data/oracle_rl/20261125/train_warm/policies.json, on the same traces.
- S3, pooled across seeds, per variant and over all 16 runs:
  - mean and SD over seeds of (R - 1);
  - the seed-averaged R with a prompt-bootstrap 90% CI (policies held fixed);
  - the number of runs that pass TOST;
  - the "deployment" checkpoint, meaning the across-seed validation-best checkpoint as in
    oracle_train.main, per variant and over both variants, with R, 90% CI and TOST.
- S4, learning-curve descriptors per run:
  - escape update: the first evaluated update with validation > 1.0, so its resolution is 10 updates;
  - peak validation and the update where it occurs;
  - final (update 300) validation;
  - the number of runs whose peak validation is >= the rule's validation, and >= 0.99x the rule's.

**Exploratory (not used for any selection or decision)**
- X1: held-out R for every evaluated checkpoint, 31 per run. Point estimates only.
- X2: the same comparisons on the 71-prompt 11-25 test split in simulation. That split was already used
  to report the 11-25 results.
- X3: reference arms on the 246 traces and on validation:
  - fixed depth 3, always depth 6;
  - DP clairvoyant (ep.optimal_actions) and myopic clairvoyant (argmax (accepted+1)/cycle_time);
  - the 11-25 20-update cold-start policies.
- X4: per-decision agreement with the rule's actions, and mean simulated depth.
- Reproducibility checks:
  - oracle/seed-0 reproduces the probe: validation 1.0346 and cycles 33658 at update 90;
  - the update-20 cumulative cycles of oracle seeds 0-2 (7386/6949/6296) and gain seeds 0-2
    (8282/8668/6882) match the 11-25 run.

## Interpretation rules (fixed now)

- "Cold-start PPO reaches the rule": all 16 selected checkpoints pass TOST. This is an
  intersection-union claim, so no multiplicity adjustment is needed.
- "Cold-start PPO beats the rule": the deployment checkpoint of a variant has R - 1 > +1% with a 90% CI
  lower bound > 0. That would justify a live check, which is not part of E1 because it needs GPUs and
  user approval.
- "Fails for that seed": a selected checkpoint whose 90% CI upper bound is < 0.99.
- Anything else is reported as mixed, per seed.

## Compute rules

- CPU only (`CUDA_VISIBLE_DEVICES=`), `nice -n 10`, and OMP/MKL/OPENBLAS threads set to 2 per process.
- At most 8 concurrent processes.
- Writes go only to results/2026-12-08_vispec_rl_review/e1_coldstart.

## Known limitations, stated in advance

- Everything is simulated, using a trace replay with a fitted cost model. The simulator flatters adaptive
  rules: the rule scored +4.29% simulated but +1.67% live on the same 71 prompts
  (evidence/sim_vs_live). Equivalence in simulation does not show live equivalence.
- Both arms are validation-selected on the same 53 prompts: the rule over 7 thresholds, PPO over 31
  checkpoints. Only held-out numbers are unbiased.
- The planning share in this depth-only action space is small (0.89% on these 246 traces, per the review
  probe). The DP-clairvoyant ceiling (+9.4%) is mostly myopic, not planning.

## Addendum A (post hoc, written 2026-12-08 13:32 UTC, after the primary results were seen)

This addendum does not change the primary or secondary endpoints above. Everything it adds is
exploratory, and notes.md labels it that way.

- A1, convergence check. In the 300-update gain runs, the validation peak fell at update 260-300 in 7 of
  8 seeds, so 300 updates may not be fully converged. Both variants are therefore rerun to 1000 updates
  for seeds 0-7, with the same code, validation every 10 updates and the same selection rule (best
  validation, now over 101 checkpoints). Training is deterministic, so the first 300 updates must
  reproduce the main runs exactly, and this is checked. For each run we report the held-out R of the
  selected and the last (u1000) checkpoints, with 90% CIs and TOST. These are extra looks at the 246
  traces, made after the primary result was known.
- A2, per-source breakdown. The held-out R of the primary selected checkpoints is split into the
  46 motivation-TextVQA traces and the 200 V-set replays. This uses point estimates plus the same
  stratified bootstrap within each source.
