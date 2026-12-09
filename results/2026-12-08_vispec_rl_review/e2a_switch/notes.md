# E2a: a per-switch overhead as a positive control for planning (ViSpec trace simulator, CPU only)

2026-12-08. Every number here is **simulated** (recorded T=0 traces + the fitted linear cost model). None is
measured on a GPU. The simulator is known to flatter adaptive rules: the review measured the confidence rule at
+4.29% in simulation but +1.67% live on the same 71 prompts.

## Question

The 11-25 / 11-27 trace RL on ViSpec tied the confidence rule. The review then measured why: planning is only a
small share of the clairvoyant's gain (0.89% on the 246 sealed traces for the depth-only space). E2a asks the
converse question inside the same simulator. Can we create a condition in which planning matters, and does a
sequential RL policy then beat the best causal myopic policy? The mechanism is a cost **sigma** charged every
time a cycle's budget differs from the previous cycle's (for example re-capturing CUDA graphs or re-allocating
tree buffers).

## Bottom line

1. **Planning share S(sigma) = 1 - T_DP / T_myopic** (request time, depth-only space, sealed traces):
   0.85% at sigma = 0, 1.81% at 1.75 ms, 2.94% at 4 ms, 5.41% at 12 ms, and a maximum of **11.63% at 52 ms**
   (1.8 verify passes; one verify is about 29 ms). After the peak it falls back to 9.78% at 128 ms.
   **S = 20% is not reachable**, in either the depth-only space or the depth x size space (36 budgets, maximum
   12.3%). On the train split S first reaches 10% at 52 ms, which is also its maximum there (11.25%).
2. **RL does not beat the hysteresis rule at any sigma.** The validation-selected PPO vs the hysteresis rule on
   the 246 sealed traces: -0.01%, +0.08%, -0.21%, -0.09%, -0.02%, +0.07% at sigma = 0, 1.75, 4, 12, 52, 128 ms.
   Every 95% CI includes 0 (widest: [-0.52, +0.11] at 4 ms). The hysteresis rule is the best non-RL rival chosen
   on validation for every sigma >= 4 ms.
3. **PPO beats the best causal myopic policy only where S is about 10%, and only by +0.4%.** The best myopic
   policy is the one-cycle supervised policy, which knows the switch cost. PPO beats it by
   **+0.43% [+0.00, +0.90] at 52 ms and +0.44% [+0.01, +0.90] at 128 ms** on sealed. This is not replicated on the
   71-prompt 11-25 test split (-0.09% [-0.70, +0.61] and -0.15% [-0.75, +0.54]). The best fixed depth alone gets
   the same margin over the myopic policy (+0.41% [-0.02, +0.87]). The PPO selected there was warm-started from
   that fixed depth and barely moved: it switches in 0.0% of cycles.
4. **PPO from scratch or from the confidence rule fails when switching is costly.** At sigma >= 12 ms all 66
   cold-start or rule-start runs (both reward kinds, both recipes) peaked at or below the "always depth 6" level
   on validation (0.968 vs fixed depth 3). Always depth 6 never switches, but it is worse than fixed depth 4.
5. **Direct search over the same linear policy class (CEM, a diagnostic) does only slightly better than PPO.**
   CEM vs hysteresis: +0.35% [+0.12, +0.56] at sigma = 0 (test-71: +0.50% [+0.22, +0.78]). At the other sigmas
   it is between -0.06% and +0.27%, with every CI touching or crossing 0. Against the selected PPO, CEM is
   +0.35% [+0.13, +0.57] at sigma = 0 and +0.48% [+0.19, +0.76] at 4 ms (not significant at the other sigmas).
   PPO's optimisation therefore leaves up to about 0.5% on the table. That is real, but small next to the
   clairvoyant headroom.
6. **Why S rises without creating room for RL.** The clairvoyant DP's lead over the best causal rival *shrinks*
   as sigma grows: +9.00% at sigma = 0, +5.36% at 12 ms, +1.83% at 52 ms, +1.49% at 128 ms. S rises because the
   *myopic* clairvoyant gets worse, falling from +11.1% to -7.8% vs fixed depth 3. Once a switch costs more than
   the per-cycle cost spread between depths (about 8 ms), a myopic policy rarely switches to a shallower depth.
   That saves at most about 8 ms in the cycle, so it pays only if the shallower tree also accepts more tokens.
   The myopic policy therefore mostly ratchets deeper, or commits to whatever suited the first cycle. The
   planning this calls for is "commit and switch rarely". A hand-written hysteresis rule, or simply the best
   fixed depth, already does that: at sigma >= 12 ms the hysteresis rule switches in 0.1% of cycles and the
   fixed depth never does. What the DP still has over them is mostly
   hindsight about which fixed depth suits each prompt. The best fixed depth per prompt is +1.32% over the global
   best fixed depth, and within-request switching adds only +0.56% at 52 ms. No causal policy has that hindsight.
7. **Side result: the sim-to-live loss and an implied switch cost** (`implied_sigma.json`). The rule
   (tau 0.1) switches depth in 73% of cycles. A per-switch overhead of about **1.75 ms** (6% of a verify pass)
   would by itself turn its simulated +4.25% into the live +1.67% on the 71 test prompts. That is an upper
   bound for this mechanism, not a measurement. At that sigma S is only 1.8%. In simulation the hysteresis rule
   would recover +1.06% [+0.76, +1.37] over the plain rule, which is a cheap, testable live prediction. PPO ties
   the hysteresis rule there (+0.08% [-0.12, +0.28]).

**For the report:** S >= 10% is necessary but not sufficient for RL to win. Switch costs create planning value,
but it is the kind a one-line domain heuristic (persistence or commitment) already captures. The rest of the
clairvoyant's edge is information about future acceptance, which no causal policy has. In the real regime
(sigma about 0-2 ms) S is below 2%, so there is nothing for sequential RL to exploit. That explains the 11-25
tie with the rule.

## Protocol

**Environment.** The same depth-only trace simulator as `vispec/rl/oracle_train.py`:

- Final draft depth 1..6 at total_token 20. Decisions are per level (continue or stop after expansions 1..5).
- Per dataset, the cost model and prefix are fitted on the train-split profiles only.
- Common token cap per prompt, so all policies of a prompt generate the same tokens. The unused final tree is
  included.
- New here: a cycle whose final depth differs from the previous cycle's pays an extra sigma. The first cycle
  of a request is free.
- Consistency checks at sigma = 0 (`e2a_check.out.txt`): the DP equals `oracle_values[0]` exactly; the lockstep
  simulator reproduces `oracle_train.relative_speed` for all rule thresholds (difference 1e-16) and for the
  probe-u90 PPO policy (1.03457).

**Splits.**

- 11-25 train (230 prompts): tuning and training.
- 11-25 validation (53 prompts): selection.
- 246 sealed traces: evaluation (46 unused TextVQA motivation traces + 200 A0 V-set replays, loaded as in
  `evidence/c2_coldstart/sealed_probe.py`). Nothing was selected on them.
- 11-25 test split (71 prompts): secondary simulated check.
- The sigma values were chosen on the train split.

**Metric.** Mean over the four datasets of (mean prompt tok/s of A / mean prompt tok/s of B), as in
oracle_train. CIs come from a paired prompt-level bootstrap stratified by dataset: 5000 resamples, percentile
95%.

**Step 2 (planning share).**

- DP clairvoyant: backward DP whose state is (position, previous budget).
- Myopic clairvoyant: knows the true acceptance of the current cycle only. Given the previous budget it
  maximises credited tokens / (cycle time + switch cost).
- S is reported on full request time and on decode-only time, with bootstrap CIs (2000 resamples).
- Grid: 35 sigma values from 0 to 10 s.
- Sigma selection on train: first sigma with S >= 10% gives 52 ms (S = 11.25%, also the maximum); first sigma
  with S >= 5% gives 12 ms (S = 5.19%).
- Evaluated sigma values: **0, 1.75, 4, 12, 52, 128 ms**. 52 ms is both the S = 10% point and the largest S;
  20% is unreachable. 12 ms is S = 5%. 4 ms adds a point on the curve. 128 ms is the no-switch regime. 1.75 ms
  is the implied sim-to-live switch cost.

**Step 3 policies.** Every rule and policy is tuned on train and selected on validation. Rules use a two-stage
selection: the 10 best on train, then the best of those on validation.

- **Best fixed depth** (1..6). Depth 4 wins at every sigma.
- **(i) Confidence rule** with tau tuned under sigma (14 values, 0.01-0.7). This is
  `oracle_train.confidence_actions`.
- **(ii) Hysteresis rule**: the rule's preference plus three switch controls, applied level by level and
  causally.
  - Persistence h: switch only after h consecutive same-direction disagreements.
  - Log-confidence margins dd (for switching down) and du (for switching up).
  - Choice of the first-cycle depth (the rule's, or a fixed depth).
  - Grid: 14,784 combinations (tau x h in {1,2,3,5,8} x dd, du in {0,0.5,1,2,4,never} x first depth).
  - The h = 1 subset ("Schmitt trigger") is exactly representable by the linear PPO policy.
- **(iii) One-cycle supervised policy** (value_train-style, all-action labels from the train traces).
  - For each decision level, an MLP (64-64) regresses the cycle time and credited tokens of all 6 final depths
    from the causal features seen so far.
  - At each level the policy compares stopping now with going deeper, using the one-cycle objective plus
    (sigma + margin) for a switch.
  - Criterion (rate or linear with 6 rate multipliers) and margin (0-128 ms) are tuned per sigma.
  - It is myopic by construction: it pays attention to the current switch only.
- **(iv) PPO**, trained like oracle_train (same PPOTrainer and DraftController GAE, gamma = 1 per request,
  lambda 0.9, linear actor-critic over continue/stop).
  - Rewards: "oracle" (a telescoping DP-shaped reward whose DP includes sigma and the previous budget) and
    "gain".
  - State: the five oracle_train features plus the previous budget (has_prev, prev_depth/6, [level < prev],
    [level == prev]).
  - Base recipe = oracle_train's (lr 0.005, 1024 decisions per update, minibatch 256), with 500 updates and
    4 seeds.
  - Starts: cold; the confidence rule (oracle_train `--init-confidence`); the Schmitt rule; the best fixed
    depth.
  - Tuned recipe: lr 0.001, 4096 decisions, minibatch 512, 1000 updates, oracle reward, 3 seeds, starts cold /
    rule / Schmitt.
  - 246 runs in total. Validation is scored every 10 updates. The PPO arm is the best checkpoint over all runs
    by validation.
- **Diagnostic, CEM**: cross-entropy search over the same 10 linear parameters, maximising exact train
  throughput (population 400, 25 iterations; starts Schmitt / fixed / zero, 2 seeds; same two-stage selection).
  36 runs.

## Main results (sealed traces, n = 246)

Throughput gain vs fixed depth 3 (total_token 20) at the same sigma; fixed depths never switch. S is the depth-only planning share on request time.

| sigma ms (x verify) | S full train | S full sealed [95% CI] | S decode sealed | conf. rule | hysteresis | one-cycle sup. | best fixed (d4) | PPO | CEM (diag.) | myopic clairv. | DP clairv. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 (0.00) | 0.83% | 0.85% [0.77, 0.94] | 1.10% | +2.74% | +2.71% | +2.84% | +0.07% | +2.70% | +3.06% | +11.12% | +12.10% |
| 1.75 (0.06) | 1.78% | 1.81% [1.72, 1.91] | 2.33% | +0.08% | +1.14% | +1.19% | +0.07% | +1.22% | +1.32% | +8.31% | +10.25% |
| 4 (0.14) | 2.87% | 2.94% [2.83, 3.05] | 3.75% | -3.13% | +0.26% | +0.41% | +0.07% | +0.05% | +0.53% | +5.65% | +8.68% |
| 12 (0.41) | 5.19% | 5.41% [5.18, 5.64] | 6.80% | -8.61% | +0.18% | -0.06% | +0.07% | +0.08% | +0.12% | +0.04% | +5.54% |
| 52 (1.77) | 11.25% | 11.63% [10.67, 12.56] | 14.25% | -22.56% | +0.12% | -0.34% | +0.07% | +0.09% | +0.20% | -7.81% | +1.95% |
| 128 (4.37) | 9.28% | 9.78% [8.76, 10.84] | 12.02% | -38.40% | +0.03% | -0.34% | +0.07% | +0.10% | +0.23% | -6.29% | +1.51% |

Paired comparisons (sealed; 95% CI). The best rival and the best myopic policy were chosen on validation.

| sigma ms | best rival | PPO vs best rival | PPO vs hysteresis | PPO vs best myopic (one-cycle sup.) | PPO vs conf. rule | CEM vs hysteresis | DP vs best rival | test-71: PPO vs hysteresis | test-71: PPO vs best myopic |
|---|---|---|---|---|---|---|---|---|---|
| 0 | one-cycle sup. | -0.14% [-0.39, +0.12] | -0.01% [-0.11, +0.10] | -0.14% [-0.39, +0.12] | -0.04% [-0.12, +0.04] | +0.35% [+0.12, +0.56] | +9.00% [+8.66, +9.35] | +0.02% [-0.16, +0.20] | -0.15% [-0.47, +0.17] |
| 1.75 | one-cycle sup. | +0.03% [-0.21, +0.28] | +0.08% [-0.12, +0.28] | +0.03% [-0.21, +0.28] | +1.14% [+0.84, +1.45] | +0.18% [-0.04, +0.39] | +8.96% [+8.59, +9.34] | +0.24% [-0.07, +0.57] | +0.16% [-0.20, +0.53] |
| 4 | hysteresis | -0.21% [-0.52, +0.11] | -0.21% [-0.52, +0.11] | -0.36% [-0.63, -0.08] | +3.29% [+2.89, +3.69] | +0.27% [-0.01, +0.54] | +8.41% [+8.04, +8.76] | -0.21% [-0.66, +0.23] | -0.31% [-0.72, +0.14] |
| 12 | hysteresis | -0.09% [-0.26, +0.08] | -0.09% [-0.26, +0.08] | +0.14% [-0.17, +0.46] | +9.59% [+8.95, +10.20] | -0.06% [-0.30, +0.19] | +5.36% [+5.05, +5.67] | +0.03% [-0.28, +0.34] | -0.12% [-0.73, +0.54] |
| 52 | hysteresis | -0.02% [-0.15, +0.10] | -0.02% [-0.15, +0.10] | +0.43% [+0.00, +0.90] | +30.18% [+28.28, +32.02] | +0.08% [-0.12, +0.30] | +1.83% [+1.59, +2.09] | -0.15% [-0.55, +0.23] | -0.09% [-0.70, +0.61] |
| 128 | hysteresis | +0.07% [-0.04, +0.19] | +0.07% [-0.04, +0.19] | +0.44% [+0.01, +0.90] | +66.57% [+62.18, +71.02] | +0.20% [-0.00, +0.41] | +1.49% [+1.26, +1.73] | -0.05% [-0.39, +0.31] | -0.15% [-0.75, +0.54] |

### Selected policies

**PPO checkpoint per sigma:**

| sigma | run (recipe, start, reward) | seed | update | validation | switches per cycle (sealed) |
|---|---|---|---|---|---|
| 0 | tuned, rule start, oracle | 1 | 70 | 1.0423 | 0.78 |
| 1.75 | base, Schmitt start, oracle | 3 | 30 | 1.0207 | 0.41 |
| 4 | base, Schmitt start, oracle | 2 | 40 | 1.0133 | 0.23 |
| 12 | base, fixed-depth start, gain | 0 | 440 | 1.0054 | 0.000 |
| 52 | base, fixed-depth start, oracle | 0 | 140 | 1.0052 | 0.000 |
| 128 | base, fixed-depth start, gain | 1 | 290 | 1.0053 | 0.000 |

**Hysteresis rule per sigma** (dd, du in nats; switches per cycle on sealed):

| sigma | tau | h | dd | du | first depth | switches per cycle |
|---|---|---|---|---|---|---|
| 0 | 0.16 | 1 | 0 | 0 | 3 | 0.75 |
| 1.75 | 0.20 | 1 | 1 | 0.5 | 3 | 0.34 |
| 4 | 0.25 | 3 | 2 | 0 | 3 | 0.014 |
| 12 | 0.13 | 5 | 2 | 0.5 | 4 | 0.001 |
| 52 | 0.02 | 8 | 1 | 2 | 4 | 0.001 |
| 128 | 0.02 | 8 | 1 | 2 | 4 | 0.001 |

The tuned confidence rule cannot avoid switching: from 12 ms on, tau falls to 0.01 and it still switches in 32%
of cycles.

### PPO training behaviour (`fig_ppo_curves.png`, validation, base recipe, mean over 4 seeds)

- **sigma = 0.** The cold start reaches 1.034 (rule 1.041), matching the review's cold-start probe. Warm starts
  stay at the rule's level, or drift below it with longer training.
- **Schmitt start, sigma >= 4 ms.** PPO stays within about 0.5% of its starting value and does not improve it
  reliably. At 4 ms the best checkpoints are 1.0095-1.0133 vs a start of 1.0115, reached at updates 30-70, then
  it drifts down. At 52 ms they are 0.984-0.987 vs a start of 0.989.
- **sigma >= 12 ms.** Cold and rule starts converge to always depth 6 within about 10-50 updates. Entropy
  collapses, so the policy never explores committing to depth 4 (which it can represent).
- **Fixed-depth start.** At sigma = 0, PPO moves from depth 4 (1.004) toward the rule (best 1.0205). At
  sigma >= 4 ms it holds depth 4 and adds +0.1-0.3% on validation. On sealed that becomes only +0.01-0.03
  points over the fixed depth.
- **Gain reward.** It is less stable than the oracle reward over long runs: its best checkpoints often come at
  update 10-20. The 11-25 runs trained for only 20 updates.
- **Tuned recipe.** It changes none of this.
- At sigma = 0 the Schmitt start and the rule start are the same policy (dd = du = 0 selected), so those runs
  are duplicates.

## Figures

- `fig_switch.png`
  - (a) S(sigma) on train and sealed (depth-only) and sealed (depth x size).
  - (b) Every policy and the two clairvoyants vs fixed depth 3 on sealed, with 95% CIs.
  - (c) Every causal policy vs the validation-selected best non-RL rival.
  - The confidence rule's collapse is off scale and printed as text.
- `fig_ppo_curves.png`: PPO validation curves per sigma, start and reward, with the rules' validation levels.

## Deviations from the requested protocol

1. **Sigma values.** S never reaches 20%. The "S about 10%" and "largest S" points coincide at 52 ms, so I added
   4, 12, 128 ms and the implied 1.75 ms to make a curve. Sigma was chosen on full-request S on the train split.
   Decode-only S is larger (14.25% at 52 ms, sealed).
2. **Joint space only for S.** The depth x size space (36 budgets) is used only for the S curve. All policies
   use oracle_train's depth-only space, as PPO "trained like oracle_train" implies. A switch therefore means a
   change of final depth.
3. **First cycle.** It pays no switch cost because it has no previous budget.
4. **Myopic clairvoyant.** It maximises rate (credited tokens / time incl. switch). A linearised variant
   (Dinkelbach, using the DP's own rate) gave similar S on train in exploration (for example 9.6% vs 11.1% at
   64 ms), but it is not in results.json.
5. **More PPO than requested.**
   - Two extra warm starts, both exactly representable: the Schmitt rule and the best fixed depth.
   - A second, tuned recipe.
   - 500 / 1000 updates instead of >= 300.
   - 4 or 3 seeds instead of >= 3.
   - Selecting over more variants on validation favours PPO there, but the sealed evaluation is unbiased.
6. **Rule selection is two-stage** (top-10 on train, then validation), to reduce the winner's curse on the
   53-prompt validation set.
7. **One-cycle supervised policy design.**
   - It regresses per-depth cycle time and credited tokens per decision level, instead of value_train's 16
     threshold x budget actions.
   - The switch cost is added analytically (it is known), so one regression serves all sigmas.
   - It was refit in the last run with identical settings; the saved model is the one evaluated.
8. **Added diagnostics.** CEM and the implied-sigma analysis were not requested. Both are labelled as
   diagnostics.

## Caveats

- **Simulated only.** The simulator overstated the rule's live gain by 2.6 points.
- **Synthetic mechanism.** No per-switch overhead has been measured in ViSpec. The 1.75 ms is an upper bound
  that assumes the whole sim-to-live loss comes from switching. Other causes (host syncs per level, cost-model
  error) are not excluded.
- **Linear policies, no memory.** PPO and CEM use linear policies without a switch counter, so they cannot
  express the persistence h that the selected hysteresis uses at sigma >= 4 ms. A recurrent or history-feature
  policy might add a little. CEM's small margin (<= 0.35%) and the small DP-over-rival headroom at large sigma
  (1.5-1.8%) bound what is left.
- **Selection noise.** The 53-prompt validation set is small. The sealed CIs are prompt-level and do not include
  the variance of the selection itself.
- **Borderline wins.** The "PPO beats the best myopic" result at 52 / 128 ms has CI lower bounds of +0.00 /
  +0.01, does not replicate on test-71, and equals the fixed-depth margin. Treat it as "no better than
  committing to the best fixed depth".
- **Compute.** All runs were CPU only, at nice 10 with 2 threads, using at most 6 concurrent processes. No GPU
  was used.

## Files (all in this folder)

| file | role |
|---|---|
| `e2a_lib.py` | Library: data loading (reuses `vispec.rl.oracle_train.load_episode`), padded lockstep simulator for many policies, sigma-aware DP / myopic clairvoyants, rule / hysteresis / supervised / linear decisions, bootstrap |
| `e2a_check.py`, `e2a_check.out.txt` | Consistency with oracle_train at sigma = 0 |
| `e2a_planning_share.py`, `planning_share.json`, `planning_share.log` | Step 2: S(sigma) curves (depth and joint, train / val / sealed, CIs), sigma selection |
| `e2a_rules.py`, `rules_s<sigma>.json`, `rules.log`, `rules_175.log` | Fixed / confidence / hysteresis / Schmitt selection per sigma |
| `e2a_supervised.py`, `supervised.json`, `supervised_model.pt` | One-cycle supervised policy |
| `e2a_ppo.py`, `ppo_runs/*.json` (246), `ppo_logs/` | PPO runs (best checkpoint, validation log every 10 updates) |
| `e2a_cem.py`, `cem_runs/*.json` (36) | CEM diagnostic |
| `e2a_implied_sigma.py`, `implied_sigma.json` | Switch cost implied by the sim-to-live loss |
| `e2a_evaluate.py`, `results.json`, `main_table.md`, `fig_switch.png`, `fig_ppo_curves.png`, `evaluate.log` | Sealed / test evaluation, CIs, figures |
| `e2a_finalize.py` | Adds the `summary` block to results.json |

Reproduce (from `/ceph_data/jsh030809/SD-RL`, prefix every command with
`CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 nice -n 10 .venv/bin/python results/2026-12-08_vispec_rl_review/e2a_switch/`):

1. `e2a_check.py`
2. `e2a_planning_share.py`
3. `e2a_rules.py 0 1.75 4 12 52 128`
4. `e2a_supervised.py 0 1.75 4 12 52 128`
5. `e2a_ppo.py <sigma>:<oracle|gain>:<cold|warm|warmhys|warmfix>:<seed>:500` for the base recipe, and
   `...:1000:0.001:4096:512` for the tuned one
6. `e2a_cem.py <sigma>:<schmitt|fixed|zero>:<seed>`
7. `e2a_implied_sigma.py`
8. `e2a_evaluate.py`
9. `e2a_finalize.py`
