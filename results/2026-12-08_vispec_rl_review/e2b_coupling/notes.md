# E2b: inter-cycle cost coupling as a positive control for planning (ViSpec, trace simulator, CPU only)

Date 2026-12-08. Everything here is simulated from the stored T=0 traces and the linear cost model; nothing was
measured on a GPU. Outputs: `results.json` (all numbers), `fig_coupling.png`, per-step JSONs (`s_sweep_*.json`,
`eval_*.json`, `search*_*.json`, `long_*.json`, `ppo/*.json`), logs in `logs/`.

## Question

The review measured a small planning share on ViSpec (S = 0.89% of request time for depth-only control on the 246
unused traces). If today's depth choice changed tomorrow's cost, S would be larger. Two questions:
1. Can the ViSpec cost model's own inter-cycle coupling, scaled by kappa, make S about 10% or 20%?
2. When planning does matter, does PPO (gamma = 1, carry-over in its state) beat rules that are tuned on validation?

## Summary

1. **The real coupling cannot create planning value at any kappa.** The only inter-cycle term in the fitted model
   is the draft catching up on the previous cycle's accepted tokens: w3 * (acc + 1), with w3 = 0.005 to 0.008 ms
   per token. Every committed token is caught up exactly once, so this term adds about kappa * w3 * n_out to every
   policy. The only exception is the final cycle's overshoot past EOS. Scaling the term only dilutes S. On the 246
   traces S was 0.89% [0.81, 0.97] at kappa = 1, which reproduces the review's 0.89%. At kappa = 10^4, where
   catch-up is 87% of the time, S fell to 0.23%. The task's literal example behaves the same way: clean-up
   proportional to the rejected verified tree tokens, 19 - acc per cycle, is only a per-cycle overhead. S stayed at
   or below 1.1% for every lambda up to 50, whether the cost was paid in the next cycle or hidden behind it.
2. **S of about 10% and 20% is reachable with a depth-dependent synthetic carry-over, but only in a degenerate
   regime.** The carry-over is the draft-tree KV garbage, 8 * depth - acc entries, paid in the next cycle
   ("additive") or partly hidden behind the next draft ("hidden"). S of about 10% needs lambda = 15.0 (additive)
   or 10.7 (hidden). S of about 20% needs 27.3 or 18.8. That means 2.1 to 5.5 ms of clean-up per garbage entry, more
   than a whole cycle for a depth-3 tree. At that strength, always drafting at depth 1 is the best causal policy
   (tau = 1). The large S then only measures how badly a one-cycle (gamma = 0) clairvoyant ignores a deferred cost:
   it is 6.6% to 17.7% *slower* than the plain causal rule. The DP clairvoyant is only +2.0% to +3.6% above the
   plain rule, compared with +9.1% at kappa = 1. The following all equal the plain rule within 0.06%: PPO (12 runs
   per setting, all selecting or converging to always depth 1), the carry-over-aware rule, and supervised imitation
   of the DP. There was nothing for RL to learn beyond "always depth 1".
3. **An accumulating carry-over is a working positive control, but a slightly richer rule wins.** In the "backlog"
   variant (not requested, added because of point 2), tree garbage enters a backlog that drains by 16 entries per
   cycle, and every backlog entry slows every cycle until it is drained. S of about 10% / 20% on train+val is reached
   at lambda = 6.17 / 12.17 (7.8% / 15.6% on the 246). S_fold is about equal to S, so the effect is genuinely
   multi-step, and the DP keeps a mean depth of about 2.1 to 2.2 (no collapse). On the 246 unused traces:
   - PPO (gamma = 1, backlog in its state, chosen on validation) beats the plain rule by +3.46% [2.95, 4.01] at S10
     and +4.52% [3.66, 5.50] at S20.
   - It also beats the backlog-aware threshold rule (tau, beta) by +1.31% [1.02, 1.59] and +1.95% [1.64, 2.26].
   - But a 3-parameter rule that adds a per-level threshold slope (tau, beta, delta, tuned on validation) does
     better: +3.85% and +5.29% over the plain rule. PPO vs that rule: -0.37% [-0.61, -0.15] and
     -0.73% [-0.97, -0.50].
   - CEM direct search in PPO's own 7-feature linear class (no RL) reaches +3.68% and +4.96%. PPO vs CEM:
     -0.21% [-0.42, -0.00] and -0.42% [-0.67, -0.17].
   - With 2.5 times more training (1000 cold-start updates), PPO reaches +3.65% and +4.67%. That ties CEM and the
     slope rule at S10 (-0.03% and -0.19%) and stays below both at S20 (-0.28% and -0.59%).
4. **At kappa = 1 (the real model) PPO ties the rule again.** The PPO chosen on validation (warm start, oracle reward)
   is -0.04% [-0.15, +0.07] against the validation-tuned plain rule (tau = 0.15 on a 16-value grid). Cold-start PPO
   is -0.45% [-0.70, -0.20]. Two non-RL rivals do slightly better than both: the depth-slope rule at
   +0.27% [0.07, 0.48] and CEM at +0.34% [0.13, 0.55].
5. **A supervised one-cycle policy fails whenever a carry-over exists.** Logistic imitation of the one-cycle
   clairvoyant ranges from -11% to -39% against the plain rule: one-cycle labels cannot see deferred costs. PPO with
   gamma = 1 does learn deferred costs. In every degenerate setting, cold-start runs from bad random initial
   policies (0.61 to 0.70 times fixed depth 3 on validation) converged to the always-depth-1 optimum within 10 to
   20 updates.

**Implication for the report.** The RL pipeline works: PPO learns delayed and accumulating costs, and in a setting
with real multi-step planning value it beats the plain rule by 3.5% to 4.7% and a simple state-aware rule by 1.3% to
2.1%. But in every setting tested, a validation-tuned rule with one or two more parameters, or a non-RL search over
the same policy class, matched or beat PPO. The real ViSpec cost model has no carry-over state that could make
planning matter: S is at most 0.9% for depth-only control, and its one coupling term is policy-invariant. So "RL is
not needed here" is a property of the problem's cost structure, not a failure of the RL training. Do not read the
synthetic gains as achievable ViSpec speed-ups: they come from invented costs whose magnitudes were chosen to hit S
targets.

## Protocol

- **Data.** Splits are from `results/2026-11-25_oracle_rl/splits.json` (image-group split: train 230, validation 53,
  test 71 prompts). The cost model is fitted per dataset on train-split profile cycles, and the per-prompt prefix
  follows `prefix_base`, as in the 11-25 work. The 246 unused traces follow `evidence/c2_coldstart/sealed_probe.py`:
  46 unused TextVQA motivation traces plus 200 A0 V-set replays (`vispec_data/drafter_rl/runs/replay/A0_v_seq`). By
  dataset: coco 50, sqa 50, textvqa 96, docvqa 50. They were only scored, never used for selection.
- **Actions and episodes.** Depth 1..6 at total_token 20 (19 verified nodes) per cycle: the depth-only space of the
  11-25 oracle PPO. Episodes come from `vispec.rl.oracle_train.load_episode`, with acceptance from the trace and
  cycle time from the cost model. `coupling.py` splits the cycle time into base + real catch-up and adds the
  carry-over. At kappa = 1 the DP reproduces the `oracle_train` cost-to-go to 1e-6 s on the 8 prompts checked.
- **Couplings.** State g is carried from the previous cycle, and X is the time it costs.

  | variant | carried quantity | cost paid | notes |
  | --- | --- | --- | --- |
  | real (kappa) | acc + 1 tokens | kappa * w3 * (acc + 1) at the next draft | kappa = 1 is the fitted model |
  | additive (lambda), synthetic | draft-tree KV garbage 8 * depth - acc | lambda * 0.2 ms per entry, in full, next cycle | |
  | hidden (lambda), synthetic | same | max(0, X - D(depth_next)), D(d) = w0 + w1 d + w2 * 19 | clean-up overlaps the next draft |
  | additive_ver / hidden_ver, synthetic | rejected verified tokens 19 - acc | as above | literal "rejected tree tokens" example |
  | backlog (lambda), synthetic | backlog B' = clip(B + garbage - 16, 0, 511) | lambda * 0.02 ms per entry, every cycle | accumulating; leftover backlog at the end is free |

  The carry-over created by the final cycle is paid in full at the end of the request, except for backlog.
- **Planning share.** S = (sum T_myopic - sum T_DP) / sum T_myopic over prompts, for full request time (headline)
  and decode-only time.
  - The DP clairvoyant is an exact DP over (position, carried state).
  - The myopic clairvoyant, each cycle, maximises (acc + 1) / (time paid in this cycle, including the inherited
    carry-over). It is gamma = 0 with perfect knowledge of the current cycle's acceptance.
  - S_fold uses a myopic clairvoyant that is also charged the one-step value of the carry-over it creates. S_fold
    much smaller than S means the gap is one-step delayed credit. S_fold about equal to S means genuine multi-step
    planning.
- **Strength selection.** Lambda for S of about 10% and 20% (full request) was found by grid search plus 10 bisection
  steps on train+val (283 prompts). Strengths were never selected on the 246.
- **Arms (all tuned or selected on validation).**
  - fixed depth 3.
  - Plain confidence rule: tau from a 16-value grid. The 11-25 7-value grid is also reported.
  - Carry-over-aware rule: continue after expansion k iff conf_k >= log tau + beta * x, or D(k+1) <= phi * X.
    Here x = X / 10 ms, or B / 32 for backlog, with a grid over tau x beta x phi.
  - Depth-slope aware rule: adds + delta * (k - 1) to the threshold. The grid was widened to beta <= 8 and
    delta <= 3 for backlog after the first grid hit its edge. The final values are interior.
  - Supervised one-cycle policy: logistic stop/continue model on the same 7 features as PPO, imitating the one-cycle
    clairvoyant's depth at states visited by the tuned plain rule with exploration 0 / 0.25 / 0.5 (train split).
    Supervised DP imitation is the same model with DP labels.
  - PPO uses the 11-25 machinery (`DraftController` GAE, `PPOTrainer`, linear stop/continue actor-critic,
    1024 decisions per update, lr 0.005, GAE lambda 0.9, gamma = 1 between cycles).
    - Observation: the 5 causal trace features plus 2 carry-over features (x and hideable time; backlog / 32 and its
      per-cycle cost for backlog).
    - Two rewards: "oracle" (DP-potential shaping that telescopes to minus request time, using the coupled DP value
      V(p, g)) and "gain" (0.25 * (tokens - ref_rate * time)).
    - Warm start at the validation-tuned plain rule (200 updates) and cold start from random init (400 updates),
      3 seeds each.
    - Checkpoints every 10 updates. "PPO" is the best (reward, init, seed, update) on validation.
  - CEM: population 32, 8 elites, 30 generations, 3 seeds. Fitness is the train-split metric. The generation mean is
    scored on validation and the best is kept.
- **Metric and CIs.** The 11-25 metric is the mean over the 4 datasets of the ratio of mean per-prompt tok/s. Paired
  percentile bootstrap resamples prompts within dataset strata: 4000 resamples for arm comparisons, 2000 for S in the
  sweeps.

## Main table (246 unused traces; % change in tok/s vs the validation-tuned plain rule [95% CI])

| setting (strength) | S full / decode | DP clairvoyant | myopic clairvoyant | PPO (val-selected) | aware rule (tau, beta[, phi]) | depth-slope rule | CEM (PPO class) | PPO vs aware | supervised one-cycle | plain tau |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| real, kappa = 1 | 0.89 / 1.15 [0.81, 0.97] | +9.06 [8.68, 9.43] | +8.08 | -0.04 [-0.15, 0.07] | +0.00 [-0.04, 0.05] | +0.27 [0.07, 0.48] | +0.34 [0.13, 0.55] | -0.04 [-0.16, 0.08] | -0.41 [-0.61, -0.21] | 0.15 |
| hidden, lambda = 5 (extra) | 6.15 / 7.49 [5.92, 6.38] | +10.64 | +4.62 | +0.00 (= rule) | +0.00 (= rule) | +0.00 | +0.49 [0.30, 0.67] | +0.00 | -11.13 | 0.5 |
| additive S10, lambda = 15.05 | 9.68 / 10.90 [9.44, 9.91] | +2.90 [2.71, 3.09] | -6.68 | +0.00 (= rule) | -0.06 [-0.17, 0.06] | n/r | n/r | +0.06 [-0.06, 0.17] | -25.15 | 1.0 (depth 1) |
| hidden S10, lambda = 10.67 | 10.78 / 12.41 [10.42, 11.15] | +3.62 [3.41, 3.84] | -6.56 | +0.00 (= rule) | -0.03 [-0.12, 0.08] | n/r | n/r | +0.03 [-0.08, 0.12] | -27.37 | 1.0 (depth 1) |
| additive S20, lambda = 27.32 | 19.14 / 20.78 [18.66, 19.59] | +2.02 [1.86, 2.18] | -16.63 | +0.00 (= rule) | -0.02 [-0.08, 0.00] | n/r | n/r | +0.02 [0.00, 0.08] | -35.53 | 1.0 (depth 1) |
| hidden S20, lambda = 18.80 | 21.35 / 23.60 [20.98, 21.71] | +2.39 [2.22, 2.57] | -17.65 | +0.00 (= rule) | -0.02 [-0.06, 0.00] | n/r | n/r | +0.02 [0.00, 0.06] | -39.44 | 1.0 (depth 1) |
| backlog S10, lambda = 6.17 (extra) | 7.78 / 9.76 [6.92, 8.65] | +13.60 [13.02, 14.24] | +5.99 | +3.46 [2.95, 4.01] | +2.12 [1.65, 2.64] | +3.85 [3.30, 4.45] | +3.68 [3.16, 4.26] | +1.31 [1.02, 1.59] | -22.34 | 0.5 |
| backlog S20, lambda = 12.17 (extra) | 15.63 / 19.15 [13.96, 17.29] | +14.19 [13.23, 15.34] | -0.62 | +4.52 [3.66, 5.50] | +2.52 [1.72, 3.45] | +5.29 [4.35, 6.39] | +4.96 [4.07, 6.00] | +1.95 [1.64, 2.26] | -36.41 | 0.5 |

S is from the 246; lambda was chosen so that S on train+val is 10% or 20%. "n/r" means not run: in those settings the
optimum is the trivial always-depth-1 policy. PPO with 1000 cold-start updates (backlog only) reached
+3.65% [3.16, 4.17] and +4.67% [3.81, 5.66]. Against the depth-slope rule that is -0.19% [-0.46, 0.07] and
-0.59% [-0.83, -0.37]. Against CEM it is -0.03% [-0.26, 0.20] and -0.28% [-0.50, -0.06].

S sweep, full request, train+val; the 246 value is in brackets:

| variant | lambda or kappa giving S ~ 10% | lambda or kappa giving S ~ 20% | S_fold at those strengths | maximum S seen | carry-over share of DP time at S10 / S20 |
| --- | --- | --- | --- | --- | --- |
| real (kappa) | not reachable | not reachable | = S | 0.90% at kappa <= 3; 0.28% at 10^4 | 0.1% at kappa = 1 |
| additive_ver / hidden_ver | not reachable | not reachable | = S | 0.90% / 1.10% (lambda <= 50) | - |
| additive | 15.05 (9.68%) | 27.32 (19.14%) | 9.6% / 1.8% (ratio-greedy artefact at S10) | 28.8% at 50 | 33% / 46% |
| hidden | 10.67 (10.78%) | 18.80 (21.35%) | 3.7% / 4.4% | 35.6% at 50 | 21% / 35% |
| backlog | 6.17 (7.78%) | 12.17 (15.63%) | 10.0% / 20.0% | 53.4% at 50 | 1.8% / 2.0% (plain rule 2.7% / 5.2%, fixed depth 3 40% / 57%) |

## Reading the results

- *Why large S does not imply RL headroom.* S compares two clairvoyants. Once a deferred cost exists, the gamma = 0
  clairvoyant can fall below a causal rule tuned on the true objective (additive and hidden S10/S20: -6.6% to
  -17.7%). The useful quantity for RL is causal headroom above the best tuned rule, and that shrank in those
  settings.
- *What made the positive control work.* The optimal decision has to depend on a carried state that persists for
  several cycles (backlog), and a plain threshold must not already capture it. Even then, the policy PPO found is a
  state- and depth-dependent threshold that a 3-parameter rule expresses directly. PPO's learned weights at backlog
  S10 were -3.8 on depth/6, +3.7 on best/4, -5.8 on drop, and -3.0 on backlog/32: a deeper level and more backlog
  make it stop earlier.
- *Hidden lambda = 5 (non-degenerate).* The state-aware rule picks beta = 0 and phi = 0, so the hiding interaction
  is not causally exploitable. PPO with the oracle reward drifted to always depth 1 (-4% on validation). Both warm
  starts lost 1% to 4% during training. The checkpoint chosen on validation is therefore the update-0 rule.

## Deviations from the requested protocol

1. Kappa scales only the real catch-up term. S of about 10% / 20% needed a synthetic carry-over, as the task allowed.
   The literal "rejected tree tokens" example could not reach it (S <= 1.1%), so the S10/S20 settings use draft-tree
   garbage (8 * depth - acc), which depends on the previous depth.
2. Both requested S10/S20 couplings turned out degenerate (always depth 1 is optimal). I therefore added a
   non-degenerate hidden lambda = 5 setting and the accumulating backlog variant at its own S10/S20. Both are clearly
   synthetic and were not in the brief. The decision to add the backlog variant came after seeing the S10/S20 results
   on the 246, but its parameters (R = 16, unit 0.02 ms) and strengths were set without the 246, and its strengths
   were chosen on train+val.
3. Added after the main runs, as a fairness check on PPO's edge: the depth-slope rule, CEM, and 1000-update
   cold-start PPO. The backlog slope-rule grid was widened once after the first grid hit its edge. Its values
   selected on validation are reported, and its 246 numbers moved from +4.03 / +5.06 (first grid) to +3.85 / +5.29.
   With either grid, PPO is below the slope rule.
4. The one-cycle supervised policy is a classification imitation of the one-cycle clairvoyant, not the 11-27 value
   regression.
5. The plain rule uses a 16-value tau grid. With the 11-25 7-value grid, the rule is -0.28% [-0.51, -0.03] at
   kappa = 1 and identical at hidden lambda = 5 and backlog (tau = 0.5 in both grids). In the four degenerate
   settings the 7-value grid has no tau = 1, and the rule is 1.5% to 8.3% worse.
6. Process cap: one launch accidentally ran twice. For under a minute 12 of my processes ran, until I killed the
   duplicates. Their outputs were overwritten by the surviving copies.

## Caveats

- Simulator only. The review found the simulator flatters adaptive rules (rule +4.29% simulated vs +1.67% live on
  the same 71 prompts). Synthetic-coupling gains are not ViSpec speed-ups, and their magnitudes were chosen to reach S
  targets. They are not calibrated: S10 with additive or hidden garbage needs 2.1 to 3.0 ms per KV entry.
- Linear policies only, on 5 trace features plus 2 state features. A richer PPO policy could do better, but so could
  richer rules. Within the same class, CEM matched or beat PPO.
- PPO hyper-parameters follow 11-25 and were not tuned per setting. The gain-reward warm starts sometimes degraded
  (hidden lambda = 5), and the oracle-reward cold starts collapsed to always depth 1 there. I did not investigate
  the cause.
- The myopic clairvoyant maximises a per-cycle ratio, so sunk carry-over in the denominator changes its choices.
  S_fold is a heuristic split of S, not an exact one (for example additive S10: S_fold 9.6%).
- Bootstrap CIs resample prompts only. They do not include simulator or cost-model error.

## Files

- `coupling.py`: coupled episodes, DP, myopic, rules, replay and metrics (module; imports `vispec`, modifies nothing).
- `sweep_s.py`: S(kappa / lambda) and the S10/S20 strengths.
- `train_ppo.py`: PPO runs (`ppo/*.json`).
- `evaluate.py`: rules, supervised and PPO selection, and 246/71 scoring (`eval_*.json`).
- `policy_search.py`: depth-slope rule and CEM (`search_*.json`, wider grid in `search_ext_*.json`).
- `eval_long.py`: 1000-update PPO (`long_*.json`).
- `make_report.py`: `results.json`, `fig_coupling.png`.
- Launch scripts: `run_*.sh` and `jobs*.txt`. Scratch checks and backups of earlier code versions are in `scratch/`.
