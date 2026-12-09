# E3 notes: consolidated ViSpec tables (2026-12-08)

Experiment E3 of the 12-08 ViSpec RL review: re-run the review's CPU evidence scripts, then consolidate the tree-budget results (simulated ladder, learned policies, live measurements, planning share, simulator bias, T=1 bound) into citable tables, and check whether the 11-27 value policy and the 11-30 bypass policy are RL. Tables with every number's `file:line` source: `tables.md` / `tables.json`; all numbers: `results.json`; figure: `fig_ladder.png`.

## Protocol

- CPU only: every process ran with `CUDA_VISIBLE_DEVICES=`, `nice -n 10`, `OMP/MKL/OPENBLAS_NUM_THREADS=2`, `python -B` (no bytecode written into `vispec/` or `evidence/`), at most 2 concurrent processes. No GPU was used. Nothing outside this folder was written.
- Data: recorded T=0 traces `vispec_data/motivation/main/<ds>/trace` (100 prompts per dataset), the 11-25 splits `results/2026-11-25_oracle_rl/splits.json` (train 230 / val 53 / test 71; TextVQA 35/8/11), stored policies (`vispec_data/oracle_rl/20261125/{train,train_warm}/policies.json`, `vispec_data/value_rl/20261127/train/policies.json`), stored live runs (`vispec_data/oracle_rl/20261125/eval`, result JSONs of 11-24/11-25/11-27, `vispec_data/bypass_rl/20261130/eval/results.json`) and the checklist logs for T=1.
- Two simulators, kept apart: (a1) the motivation simulator of `vispec/motivation/headroom.py` (cost model fit on each dataset's profiled prompts, 100 prompts per dataset; identical call to `ladder_by_draft.py`); (a2) the RL-episode simulator of `vispec/rl/oracle_train.py` / `value_train.py` (cost model fit on the train split, common token cap, 71 test prompts). Learned policies exist only in (a2).
- No selection here: every threshold, checkpoint and margin is the one selected on the 11-25 validation split (rule tau 0.1, warm PPO seed 1 update 20, value margins), or on that validation split inside the re-run cold-start probe (update 90). The 246 sealed traces are only used to report the depth-only planning share.
- Intervals: 95% percentile bootstrap, prompt-level paired resampling, 10,000 resamples (seeded) for numbers computed here; the stored live comparisons use their own 2,000-resample intervals. "Mean over datasets" = unweighted mean of per-dataset gains, datasets resampled independently. "Pooled" = ratio of mean prompt tok/s over all prompts (the memo definition).
- Scripts: `e3_compute.py` (numbers -> `computed.json`, log `e3_compute.stdout.txt`, 52 s), `e3_build.py` (tables, figure, `results.json`), `e3_notes.py` (this file). Reruns of the evidence scripts are in `reruns/`.

## Reproduction of the evidence scripts

| Script | Status | Detail |
|---|---|---|
| `sim_vs_live/sim_vs_live_rule.py` | exactly | byte-identical stdout |
| `sim_vs_live/ladder_by_draft.py (sources motivation,A0,S2,S4,R2)` | exactly | 520/520 numeric fields bit-identical (timing fields `seconds` excluded) |
| `c2_coldstart/sealed_probe.py` | exactly | identical except wall-clock timing |
| `c2_coldstart/cold_probe.py oracle 0 120 (extra)` | exactly | identical except wall-clock timing |
| `planning_share/planning_share_v2.py` | within rounding | rerun gives the quoted string verbatim: 'S = 3.40/2.41/3.44/3.55% of request time and 4.75/4.39/4.13/4.15% of decode time per token (CIs within [3.81, 5.05])' |
| `c4_t1/t1_bound.py` | within rounding | rerun gives the quoted strings verbatim: '5.0 / 5.8 / 6.4% of decode-cycle time at T=1, vs 2.4 / 4.1 / 3.6% at T=0'; saturated '33.0 / 22.6 / 17.4% at T=1, vs 62.9 / 40.2 / 47.4% at T=0' |

All six reproduce: four exactly, and the two scripts that had no saved output give the numbers quoted in `review_workflow_result.json` verbatim.

## Main table

Throughput gain vs default ViSpec (depth 3, 30 candidates) and vs the confidence rule, %, [95% CI].

| Rung | Setting | vs default | vs rule | Source |
|---|---|---|---|---|
| Best fixed budget, cross-validated | Sim (a1), 100 prompts x 4 datasets, mean over datasets | +1.92 [+1.58, +2.25] | | computed.json:834 |
| Confidence rule, cross-validated | Sim (a1), 100 prompts x 4 datasets, mean over datasets | +5.08 [+4.56, +5.63] | | computed.json:848 |
| One-cycle clairvoyant, 36 budgets | Sim (a1), 100 prompts x 4 datasets, mean over datasets | +19.32 [+18.79, +19.83] | | computed.json:869 |
| DP hindsight oracle, 36 budgets | Sim (a1), 100 prompts x 4 datasets, mean over datasets | +23.15 [+22.62, +23.64] | | computed.json:862 |
| DP hindsight oracle, 64 budgets | Sim (a1), 100 prompts x 4 datasets, mean over datasets | +24.68 [+24.03, +25.31] | | computed.json:890 |
| Confidence rule (tau 0.1, budget 20) | Sim (a2), 71 test prompts, pooled | +4.25 [+3.08, +5.54] | +0.00 [+0.00, +0.00] | computed.json:1957; computed.json:2029 |
| PPO warm-started at the rule, oracle-cost reward | Sim (a2), 71 test prompts, pooled | +4.48 [+3.33, +5.76] | +0.22 [-0.02, +0.48] | computed.json:1964; computed.json:2036 |
| PPO warm-started at the rule, token-time reward | Sim (a2), 71 test prompts, pooled | +4.48 [+3.33, +5.75] | +0.22 [-0.02, +0.48] | computed.json:1971; computed.json:2043 |
| PPO random init, 11-25 run (update 4) | Sim (a2), 71 test prompts, pooled | -2.02 [-3.28, -0.65] | -6.02 [-6.55, -5.50] | computed.json:1978; computed.json:2050 |
| PPO random init, re-run to update 90 | Sim (a2), 71 test prompts, pooled | +4.20 [+3.25, +5.27] | -0.05 [-0.59, +0.49] | computed.json:1992; computed.json:2064 |
| One-cycle value policy (regression, not RL) | Sim (a2), 71 test prompts, pooled | +4.79 [+3.66, +6.05] | +0.52 [+0.12, +0.92] | computed.json:2101; computed.json:2138 |
| Sequential value policy (regression, not RL) | Sim (a2), 71 test prompts, pooled | +4.56 [+3.42, +5.87] | +0.30 [-0.16, +0.73] | computed.json:2108; computed.json:2145 |
| DP clairvoyant, depth at budget 20 | Sim (a2), 71 test prompts, pooled | +14.01 [+12.97, +15.06] | +9.36 [+8.55, +10.12] | computed.json:1999; computed.json:2071 |
| Best fixed budget, cross-validated | Live sweep (11-23), 4 x 100 prompts, mean over datasets | +1.01 (per dataset +2.37 / -0.45 / +2.03 / +0.09, no CI stored) | | results/2026-11-23_motivation/results.json:521; results/2026-11-23_motivation/results.json:1112; results/2026-11-23_motivation/results.json:1703; results/2026-11-23_motivation/results.json:2293 |
| Confidence rule | Live, 71 prompts, pooled | +1.61 [+0.50, +2.88] | | results/2026-11-25_oracle_rl/results.json:40 |
| PPO warm-start, oracle reward | Live, 71 prompts, pooled | | +0.23 [-0.40, +0.87] | results/2026-11-25_oracle_rl/results.json:96 |
| PPO warm-start, token-time reward | Live, 71 prompts, pooled | | +0.54 [+0.06, +1.13] | results/2026-11-25_oracle_rl/results.json:124 |
| PPO random init (11-24) | Live, 400 prompts, pooled | -2.62 [-3.29, -1.92] | | results/2026-11-24_ppo/results.json:1458 |
| Sequential PPO / one-cycle PPO (gamma 1 vs 0) | Live, 60 prompts, pooled | | -0.23 [-0.83, +0.43] (vs one-cycle PPO) | results/2026-11-25_history_rl/results.json:197 |
| One-cycle value policy (regression) | Live, 90 prompts, pooled | | +0.54 [-0.51, +1.79] | results/2026-11-27_value_rl/results.json:170 |
| Sequential value policy (regression) | Live, 90 prompts, pooled | | +0.46 [-0.57, +1.72] | results/2026-11-27_value_rl/results.json:146 |
| Draft-bypass regression (never bypassed) | Live, 60 prompts, pooled | | -0.09 [-0.14, -0.05] | vispec_data/bypass_rl/20261130/eval/results.json:773 |

Planning share (DP oracle vs one-cycle clairvoyant, same action space; mean over datasets [range over datasets]):

- 36 budgets: 3.20 [3.08, 3.33] % of request time (per dataset 2.41-3.55), 4.35 [4.19, 4.52] % of decode time per token (4.13-4.75) [computed.json:907, computed.json:921].
- Depth only, size 30: 0.67 [0.60, 0.74] % of request time (0.60-0.82) [computed.json:930].
- Depth only, budget 20 (the trained PPO's action space), 354 split traces: 0.88 [0.79, 0.96] % of request time (0.85-0.89), 1.23 [1.10, 1.37] % of decode time (1.04-1.57); 246 sealed traces pooled 0.89 % / 1.15 % [computed.json:2500, computed.json:2636].
- The one-cycle clairvoyant already reaches 78.8 [77.9, 79.6] % of the gap between the CV rule and the DP oracle (per dataset 76.7-79.7 %) [computed.json:976]. The LLaDA-V gate used a 10 % planning bar (results/README.md:49).

Simulator vs live, rule / default on the same 71 prompts: live +1.67 [+0.54, +2.94] (n_out definition; official +1.61 [+0.50, +2.87]), motivation simulator +4.29 [+3.10, +5.62], difference +2.62 [+2.05, +3.23] pp [computed.json:3754, computed.json:3761]. Warm-start PPO / rule: live +0.23 [-0.42, +0.93], RL-episode simulator +0.22 [-0.02, +0.48], difference -0.01 [-0.65, +0.59] pp [computed.json:3835]. Fixed (3, 20) / default: live +0.03 [-0.68, +0.73], simulated +1.36 [+0.90, +1.80] [computed.json:3798]. Verification cycles of the rule: live 4291, simulated 4300 [computed.json:3968].

T=1 clairvoyant depth-shrink saving, % of decode-cycle time (COCO / ScienceQA / TextVQA): T=0 2.40 / 4.08 / 3.63, T=1 4.96 / 5.79 / 6.41, difference +2.55 [+2.40, +2.70] / +1.71 [+1.46, +1.94] / +2.78 [+2.48, +3.06] pp [computed.json:4009 ff.]. The bound assumes a shallower tree would still accept `min(a, levels)` tokens; that is exact only at T=0, so the T=1 figure is an approximation.

## Part 3: RL or regression?

- 11-27 value policy: **not RL.** It is an MSE regression (`vispec/rl/value_train.py:192-193`) on exact per-action costs computed from the trace by the simulator, for all 16 actions at every visited root (`:112-119`). The one-cycle target is the one-cycle saving vs the rule; the sequential target is V_rule(s) - Q_rule(s, a), where V_rule is the rule's exact cost-to-go from a backward pass (`:35-40`, `:94-101`). No sampled rewards, no bootstrapping from the learned network, no policy-gradient update. In RL terms it is one policy-improvement step over the rule with full-information labels.
- 11-30 draft-bypass policy: **not RL.** Same construction: exact cost differences of bypass vs draft, each followed by the rule (`bypass_train.py:165-170`, `:296-307`), and an MSE fit (`:321-322`). Validation picked the never-switch margin, 1e6 ms, for both arms (`vispec_data/bypass_rl/20261130/train/policies.json:529`, `:1050`; `logs/training.log:7-8`). Live, it bypassed 0 cycles, gave the same outputs as the rule on 60/60 prompts, and ran 0.09 % slower (`eval/results.json:773`). No memo exists for this run.
- Genuinely RL-trained: 11-24 PPO, 11-25 PPO (random init and warm start; `oracle_train.py:204-218, 273`), 11-25 history PPO (gamma 0 and 1; `history_train.py:24, 208, 221-237`), and the 12-02 drafter policy gradient R2. Code quotes are in `tables.md`, Part 3.

## Deviations from the requested protocol

- `ladder_by_draft.py` defaults to the sources `motivation,A0,S2,S4`, while the saved `ladder_all.json` also has `R2`. I re-ran it with `motivation,A0,S2,S4,R2` for the comparison. The 4-source rerun is kept as `reruns/ladder_all_4src.json`.
- `planning_share_v2.py` and `t1_bound.py` have no saved stdout in `evidence/`. Their reruns were checked against the numbers the review quotes in `review_workflow_result.json`.
- Extra, not requested: I re-ran `evidence/c2_coldstart/cold_probe.py oracle 0 120`. It reproduces exactly, and its validation-selected update-90 policy is evaluated on the test split in (a2). I also computed the depth-only planning share per dataset on the 246 sealed traces. That is a measurement only; nothing was selected on them.
- Learned policies have simulated numbers only in the RL-episode simulator on the 71 test prompts. They are reported as a separate block (a2) and not merged into the 100-prompt ladder (a1), because the prompts and the cost-model fit differ.
- CIs of the cross-validated rows hold the held-out picks fixed, so selection variability is not included. The picks are stable: the fixed budget is a single configuration in 3 of 4 datasets (ScienceQA d3_n20 61% / d3_n30 39%), and the rule is a single configuration in 3 of 4 (TextVQA tau 0.1 59% / 0.2 41%) (computed.json `meta`). The cross-fitted values equal `headroom._cross_fit` exactly.
- The palette validator of the dataviz guide could not run (no `node`). The figure uses the guide's first two reference categorical slots (blue, orange), which the guide documents as a validated adjacent pair. It adds hatching and hollow markers so that simulation vs live never depends on color alone, and labels every bar.

## Caveats

- Simulated numbers come from a linear cost model. On the same 71 prompts the simulator overstated the rule's gain over default by about 2.6 pp and the fixed (3, 20) gain by about 1.3 pp. It did not overstate the PPO-vs-rule difference (about 0.0 pp). [inference] Simulated and live cycle counts agree within 0.2%, so the bias sits in the time per cycle, not in the acceptance replay. Part of it is the cost model's size term, since the non-adaptive fixed (3, 20) budget is overstated too.
- Oracle and clairvoyant rows use future acceptances and are not reachable by any causal policy. The planning share compares two clairvoyant policies. It shows that look-ahead adds little once the current cycle's outcome is known. It is not an upper bound on what a causal RL policy could gain by planning under uncertainty.
- Live rows come from different prompt sets and days: 71 test prompts (11-25), 60 new prompts (11-25 history), 90 (11-27), 60 (11-30) and 400 (11-24). Compare within a row group, not across groups. The 11-25 test set has only 11 TextVQA prompts.
- The warm-start token-time PPO's live +0.54% [+0.06, +1.13] vs the rule excludes 0, but it was the secondary arm. No multiplicity correction was applied, its simulated advantage is +0.22%, and the memo's primary arm (oracle reward) is +0.23% [-0.40, +0.87].
- The re-run random-init PPO matches the rule on the test split (pooled -0.05% [-0.59, +0.49]). The 11-25 run had stopped at 20 updates, with its best validation score at update 4. This is one seed; the review's extra seeds are not in `evidence/`.
- The T=1 bound uses a fixed 3x30 cycle time at context 2400 and the 11-23 cost model. DocVQA is not in the checklist logs. Under T=1 the `min(a, levels)` assumption is only approximate.
- In the motivation simulator the DP and one-cycle rollouts can stop at different lengths (identical n_out on 99%, 100%, 78% and 62% of prompts for COCO, ScienceQA, TextVQA and DocVQA). Hence the separate `per token` column.

## Files

- `results/2026-12-08_vispec_rl_review/e3_tables/tables.md`: all tables with file:line sources, code quotes for part 3, reproduction table
- `results/2026-12-08_vispec_rl_review/e3_tables/tables.json`: every table cell: value, ci95, source
- `results/2026-12-08_vispec_rl_review/e3_tables/results.json`: computed.json + tables.json
- `results/2026-12-08_vispec_rl_review/e3_tables/computed.json`: numbers computed here (with CIs)
- `results/2026-12-08_vispec_rl_review/e3_tables/fig_ladder.png`: ladder figure
- `results/2026-12-08_vispec_rl_review/e3_tables/e3_compute.py / e3_build.py / e3_notes.py`: scripts
- `results/2026-12-08_vispec_rl_review/e3_tables/e3_compute.stdout.txt`: compute log
- `results/2026-12-08_vispec_rl_review/e3_tables/reruns/`: stdout / outputs of the evidence-script reruns
