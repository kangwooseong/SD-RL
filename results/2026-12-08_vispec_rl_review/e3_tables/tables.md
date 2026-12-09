# E3 tables: ViSpec tree-budget control and the RL attempts (appendix material)

All gains are throughput changes in tokens/s relative to the stated reference, in %, with 95% prompt-level paired percentile bootstrap intervals (10,000 resamples for numbers computed here; the stored live comparisons used 2,000). "Mean over datasets" is the unweighted mean of the per-dataset gains with datasets resampled independently. LLaVA-v1.6-Vicuna-7B target + ViSpec draft, T=0, batch 1. Every number cites `file:line`; `computed.json` lines refer to `results/2026-12-08_vispec_rl_review/e3_tables/computed.json`, produced by `e3_compute.py` (stdout `e3_compute.stdout.txt`).

## (a) Headroom ladder

### (a1) Simulation, motivation simulator, 100 prompts per dataset (gain vs default (3, 30), %)

Action space: depth 1-6 x candidates 10-60 (36 budgets); extended space depth 1-8 x 10-80 (64). Fixed budget and rule are scored on held-out folds (same folds as `vispec/motivation/headroom.py` `_cross_fit`); the interval treats the held-out picks as fixed. Oracles know every cycle's acceptance in advance and are not achievable by a causal policy.

| Rung | COCO caption | ScienceQA | TextVQA | DocVQA | Mean over datasets | Source |
|---|---|---|---|---|---|---|
| Best fixed budget, cross-validated (5-fold x 20) | +3.41 [+2.89, +3.91] | -0.18 [-0.53, +0.17] | +2.36 [+1.54, +3.23] | +2.08 [+1.27, +2.93] | +1.92 [+1.58, +2.25] | computed.json:41, 245, 449, 653, 834 |
| Confidence-threshold depth rule, cross-validated | +5.09 [+4.50, +5.66] | +2.43 [+1.72, +3.12] | +6.58 [+5.25, +8.15] | +6.24 [+4.98, +7.54] | +5.08 [+4.56, +5.63] | computed.json:55, 259, 463, 667, 848 |
| One-cycle (myopic) clairvoyant, 36 budgets | +18.86 [+18.21, +19.50] | +14.58 [+13.47, +15.62] | +21.84 [+20.71, +23.06] | +21.98 [+20.79, +23.14] | +19.32 [+18.79, +19.83] | computed.json:76, 280, 484, 688, 869 |
| DP hindsight oracle, 36 budgets | +23.03 [+22.42, +23.65] | +17.67 [+16.39, +18.83] | +25.87 [+24.86, +26.94] | +26.02 [+24.83, +27.12] | +23.15 [+22.62, +23.64] | computed.json:69, 273, 477, 681, 862 |
| DP hindsight oracle, extended 64 budgets | +24.57 [+23.89, +25.26] | +18.56 [+17.18, +19.82] | +27.79 [+26.39, +29.35] | +27.81 [+26.33, +29.24] | +24.68 [+24.03, +25.31] | computed.json:97, 301, 505, 709, 890 |

Supplementary rungs (same simulator and prompts):

| Rung | COCO caption | ScienceQA | TextVQA | DocVQA | Mean over datasets | Source |
|---|---|---|---|---|---|---|
| Best fixed budget, in-sample pick | +3.41 [+2.89, +3.91] | +0.05 [-0.51, +0.60] | +2.36 [+1.54, +3.23] | +2.10 [+1.27, +2.95] | +1.98 [+1.62, +2.32] | computed.json:34, 238, 442, 646, 827 |
| Confidence rule, in-sample pick | +5.09 [+4.50, +5.66] | +2.43 [+1.72, +3.12] | +6.70 [+5.36, +8.28] | +6.24 [+4.98, +7.54] | +5.12 [+4.59, +5.65] | computed.json:48, 252, 456, 660, 841 |
| Best fixed budget per prompt (hindsight) | +4.79 [+4.33, +5.25] | +2.61 [+2.09, +3.17] | +4.41 [+3.06, +6.07] | +4.32 [+3.25, +5.46] | +4.03 [+3.55, +4.56] | computed.json:62, 266, 470, 674, 855 |
| One-cycle clairvoyant, depth only (size 30) | +12.55 [+11.97, +13.11] | +8.87 [+7.98, +9.72] | +13.93 [+12.96, +15.02] | +13.35 [+12.33, +14.37] | +12.18 [+11.73, +12.62] | computed.json:90, 294, 498, 702, 883 |
| DP hindsight oracle, depth only (size 30) | +13.20 [+12.64, +13.76] | +9.60 [+8.70, +10.47] | +14.44 [+13.51, +15.48] | +13.93 [+12.95, +14.90] | +12.80 [+12.36, +13.22] | computed.json:83, 287, 491, 695, 876 |
| One-cycle clairvoyant, extended 64 budgets | +19.99 [+19.30, +20.68] | +14.98 [+13.85, +16.03] | +23.25 [+21.71, +24.97] | +23.26 [+21.77, +24.76] | +20.37 [+19.72, +21.01] | computed.json:104, 308, 512, 716, 897 |
| Share of (DP oracle - CV rule) gap reached by the one-cycle clairvoyant, % | 76.7 [75.3, 78.1] | 79.7 [77.2, 82.1] | 79.1 [77.7, 80.5] | 79.6 [78.3, 80.9] | 78.8 [77.9, 79.6] | computed.json:112, 316, 520, 724, 976 |

Selected configurations: COCO caption: fixed in-sample `d4_n20`, rule in-sample n20 tau 0.1 (computed.json:11); ScienceQA: fixed in-sample `d3_n20`, rule in-sample n20 tau 0.2 (computed.json:214); TextVQA: fixed in-sample `d4_n20`, rule in-sample n20 tau 0.1 (computed.json:418); DocVQA: fixed in-sample `d4_n20`, rule in-sample n20 tau 0.2 (computed.json:622).

Cross-check: the CV fixed, CV rule, per-prompt best fixed, depth-only DP, 36-budget DP and extended DP rows equal the 11-23 memo to its printed precision (results/2026-11-23_motivation/summary.md:94, results/2026-11-23_motivation/summary.md:95, results/2026-11-23_motivation/summary.md:96, results/2026-11-23_motivation/summary.md:98, results/2026-11-23_motivation/summary.md:99, results/2026-11-23_motivation/summary.md:101); the memo prints the cross-fitted value for the fixed and rule rows.

### (a2) Simulation, learned policies on the 71-prompt test split (RL-episode simulator)

Different prompts and cost fit from (a1): cost model fit on the 230 training prompts only, every arm credited the same token cap. PPO acts on depth 1-6 at budget 20; the value policies pick one of 16 (threshold, budget) pairs per cycle. Reference rows of (a1) on these 71 prompts: rule vs default +4.29 in the motivation simulator (computed.json:3754).

| Policy | COCO caption | ScienceQA | TextVQA | DocVQA | Mean over datasets | Pooled 71 prompts vs default | Pooled 71 prompts vs rule | Source |
|---|---|---|---|---|---|---|---|---|
| Fixed (depth 3, 20 candidates) | +1.39 [+0.85, +1.95] | -0.08 [-1.02, +0.88] | +2.22 [+1.45, +2.89] | +1.86 [+0.88, +2.75] | +1.35 [+0.94, +1.75] | +1.36 [+0.91, +1.79] | -2.78 [-3.82, -1.81] | computed.json:997, 1235, 1473, 1711, 2170, 1950, 2022 |
| Confidence rule (tau 0.1, budget 20; val-selected) | +5.11 [+3.61, +6.56] | -0.02 [-1.17, +1.15] | +5.82 [+2.62, +9.94] | +5.49 [+3.57, +8.06] | +4.10 [+2.98, +5.38] | +4.25 [+3.08, +5.54] | +0.00 [+0.00, +0.00] | computed.json:1004, 1242, 1480, 1718, 2177, 1957, 2029 |
| PPO warm-started at the rule, oracle-cost reward (11-25) | +5.17 [+3.63, +6.69] | +0.78 [-0.64, +2.19] | +6.07 [+2.92, +10.13] | +5.48 [+3.66, +8.03] | +4.37 [+3.25, +5.65] | +4.48 [+3.33, +5.76] | +0.22 [-0.02, +0.48] | computed.json:1011, 1249, 1487, 1725, 2184, 1964, 2036 |
| PPO warm-started at the rule, token-time reward (11-25) | +5.18 [+3.65, +6.70] | +0.76 [-0.65, +2.18] | +6.07 [+2.92, +10.12] | +5.46 [+3.66, +8.02] | +4.37 [+3.25, +5.65] | +4.48 [+3.33, +5.75] | +0.22 [-0.02, +0.48] | computed.json:1018, 1256, 1494, 1732, 2191, 1971, 2043 |
| PPO random init, oracle-cost reward, 11-25 run (best val at update 4) | -0.15 [-1.48, +1.20] | -5.62 [-7.48, -3.35] | -0.99 [-4.27, +3.49] | -2.22 [-4.30, +0.55] | -2.25 [-3.47, -0.78] | -2.02 [-3.28, -0.65] | -6.02 [-6.55, -5.50] | computed.json:1025, 1263, 1501, 1739, 2198, 1978, 2050 |
| PPO random init, token-time reward, 11-25 run | -0.12 [-1.45, +1.22] | -5.31 [-7.01, -3.17] | -0.86 [-4.19, +3.76] | -2.03 [-4.09, +0.75] | -2.08 [-3.31, -0.59] | -1.87 [-3.12, -0.50] | -5.88 [-6.38, -5.37] | computed.json:1032, 1270, 1508, 1746, 2205, 1985, 2057 |
| PPO random init, oracle-cost reward, re-run 120 updates (best val at update 90) | +3.70 [+2.44, +5.01] | +1.53 [+0.39, +2.66] | +5.81 [+3.13, +9.20] | +5.82 [+4.28, +7.89] | +4.22 [+3.27, +5.28] | +4.20 [+3.25, +5.27] | -0.05 [-0.59, +0.49] | computed.json:1039, 1277, 1515, 1753, 2212, 1992, 2064 |
| One-cycle value policy (11-27; regression, see part 3) | +5.40 [+4.11, +6.77] | +0.64 [-0.58, +2.06] | +6.38 [+3.29, +10.43] | +6.24 [+4.39, +8.57] | +4.66 [+3.58, +5.92] | +4.79 [+3.66, +6.05] | +0.52 [+0.12, +0.92] | computed.json:1148, 1386, 1624, 1862, 2321, 2101, 2138 |
| Sequential value policy (11-27; regression, see part 3) | +4.87 [+3.35, +6.46] | +0.95 [-0.08, +2.02] | +6.25 [+2.62, +10.71] | +5.88 [+4.06, +8.33] | +4.49 [+3.32, +5.82] | +4.56 [+3.42, +5.87] | +0.30 [-0.16, +0.73] | computed.json:1155, 1393, 1631, 1869, 2328, 2108, 2145 |
| One-cycle clairvoyant, depth at budget 20 | +13.38 [+12.05, +14.62] | +8.37 [+6.36, +10.25] | +14.99 [+12.79, +17.43] | +15.08 [+13.42, +16.79] | +12.95 [+12.02, +13.89] | +13.07 [+12.01, +14.12] | +8.45 [+7.61, +9.26] | computed.json:1053, 1291, 1529, 1767, 2226, 2006, 2078 |
| DP clairvoyant, depth at budget 20 | +14.43 [+13.08, +15.76] | +9.32 [+7.50, +11.11] | +15.84 [+13.63, +18.28] | +15.94 [+14.38, +17.57] | +13.89 [+12.97, +14.82] | +14.01 [+12.97, +15.06] | +9.36 [+8.55, +10.12] | computed.json:1046, 1284, 1522, 1760, 2219, 1999, 2071 |
| DP clairvoyant over the value policy's 16 (tau, budget) actions | +20.16 [+18.83, +21.41] | +12.78 [+10.89, +14.38] | +21.27 [+18.31, +24.37] | +21.76 [+20.01, +23.44] | +18.99 [+17.95, +20.02] | +19.22 [+18.01, +20.40] | +14.36 [+13.51, +15.14] | computed.json:1162, 1400, 1638, 1876, 2335, 2115, 2152 |

Cross-check: the default, fixed, rule, both warm-start PPO and the depth clairvoyant arms reproduce the stored test-split simulation to machine precision (results/2026-11-25_oracle_rl/results.json:1278; memo results/2026-11-25_oracle_rl/summary.md:51-54), and the value arms reproduce results/2026-11-27_value_rl/results.json:6254 exactly. The re-run probe policy is the validation-selected update-90 checkpoint of `reruns/cold_probe_oracle_s0.stdout.txt` (validation/fixed20 1.0346, rule 1.0338 on the same validation split, results/2026-12-08_vispec_rl_review/e3_tables/reruns/cold_probe_oracle_s0.stdout.txt:5).

### (a3) Live GPU measurements (RTX A6000, batch 1, T=0; stored results)

| Comparison | Prompts | COCO caption | ScienceQA | TextVQA | DocVQA | Pooled over prompts [95% CI] | Source |
|---|---|---|---|---|---|---|---|
| PPO random init, throughput reward (11-24) / default | 400 | -5.35 | -3.79 | -0.83 | -0.52 | -2.62 [-3.29, -1.92] | results/2026-11-24_ppo/results.json:295, 585, 873, 1165, 1458 |
| Rule / default (11-25 test set) | 71 | +1.84 | -2.17 | +4.11 | +2.57 | +1.61 [+0.50, +2.88] | results/2026-11-25_oracle_rl/results.json:194, 473, 717, 970, 40 |
| Fixed (3, 20) / default (11-25) | 71 | +0.10 | -1.73 | +2.35 | -0.28 | +0.03 [-0.65, +0.74] | results/2026-11-25_oracle_rl/results.json:180, 459, 703, 956, 26 |
| Warm-start PPO, oracle reward / default (11-25) | 71 | +2.52 | -1.44 | +4.27 | +1.91 | +1.85 [+0.70, +3.18] | results/2026-11-25_oracle_rl/results.json:222, 501, 745, 998, 68 |
| Warm-start PPO, oracle reward / rule (11-25) | 71 | +0.67 | +0.75 | +0.15 | -0.64 | +0.23 [-0.40, +0.87] | results/2026-11-25_oracle_rl/results.json:250, 529, 773, 1026, 96 |
| Warm-start PPO, token-time reward / rule (11-25) | 71 | +0.63 | +0.84 | +0.58 | +0.17 | +0.54 [+0.06, +1.13] | results/2026-11-25_oracle_rl/results.json:278, 557, 801, 1054, 124 |
| Rule / default (11-25 history set) | 60 | - | -0.78 | - | +3.58 | +1.90 [+0.18, +3.85] | results/2026-11-25_history_rl/results.json:270, 768, 29 |
| One-cycle PPO (gamma 0) / rule (11-25 history) | 60 | - | +0.08 | - | +0.25 | +0.18 [-0.46, +0.78] | results/2026-11-25_history_rl/results.json:340, 838, 99 |
| Sequential PPO (gamma 1) / one-cycle PPO (11-25 history) | 60 | - | -0.17 | - | -0.26 | -0.23 [-0.83, +0.43] | results/2026-11-25_history_rl/results.json:438, 936, 197 |
| Rule / default (11-27 value set) | 90 | - | -0.70 | - | +2.88 | +1.57 [-0.02, +3.41] | results/2026-11-27_value_rl/results.json:318, 855, 50 |
| One-cycle value policy / rule (11-27) | 90 | - | +0.25 | - | +0.70 | +0.54 [-0.51, +1.79] | results/2026-11-27_value_rl/results.json:438, 951, 170 |
| Sequential value policy / rule (11-27) | 90 | - | -0.20 | - | +0.82 | +0.46 [-0.57, +1.72] | results/2026-11-27_value_rl/results.json:414, 903, 146 |
| Sequential value / one-cycle value (11-27) | 90 | - | -0.44 | - | +0.12 | -0.09 [-0.58, +0.37] | results/2026-11-27_value_rl/results.json:462, 975, 194 |
| Sequential value policy / default (11-27) | 90 | - | -0.89 | - | +3.73 | +2.03 [+0.38, +3.91] | results/2026-11-27_value_rl/results.json:342, 807, 74 |
| Rule / default (11-30 bypass set) | 60 | - | -0.48 | - | +2.70 | +1.34 [-0.67, +3.55] | vispec_data/bypass_rl/20261130/eval/results.json:376, 583, 791 |
| Sequential bypass regression / rule (11-30) | 60 | - | -0.07 | - | -0.11 | -0.09 [-0.14, -0.05] | vispec_data/bypass_rl/20261130/eval/results.json:358, 565, 773 |
| One-cycle bypass regression / rule (11-30) | 60 | - | -0.12 | - | -0.11 | -0.11 [-0.16, -0.07] | vispec_data/bypass_rl/20261130/eval/results.json:340, 547, 755 |
| Best fixed budget, cross-validated (11-23 live sweep, 36 configs) | 4 x 100 | +2.37 | -0.45 | +2.03 | +0.09 | - (mean over datasets +1.01) | results/2026-11-23_motivation/results.json:521, 1112, 1703, 2293 |
| Best fixed budget, in-sample pick (11-23 live sweep, optimistic) | 4 x 100 | +2.57 [+1.91, +3.21] | +0.00 [+0.00, +0.00] | +2.03 [+0.97, +3.23] | +1.25 [+0.41, +2.14] | - (mean over datasets +1.46) | results/2026-11-23_motivation/results.json:515, 1106, 1697, 2287 |

Sweep rows: the memo prints the same values (results/2026-11-23_motivation/summary.md:11-14); configurations were picked per dataset, so there is no pooled ratio.

Memo lines for the same live numbers: results/README.md:11-14, results/2026-11-24_ppo/summary.md:19, results/2026-11-25_oracle_rl/summary.md:13, results/2026-11-25_history_rl/summary.md:20, results/2026-11-27_value_rl/summary.md:19-22. Bypass arms: bypassed cycles sqa 0/487, docvqa 0/2773 for the sequential arm (vispec_data/bypass_rl/20261130/eval/results.json:504, vispec_data/bypass_rl/20261130/eval/results.json:711); the bypass memo does not exist (the run is only in `vispec_data/bypass_rl/20261130`).

## (b) Planning share

S = how much shorter the DP hindsight oracle's simulated time is than the one-cycle clairvoyant's (same action space, same traces): `full` = request time, `decode` = request time minus the per-prompt prefix (image encoding + prefill + first tree), `per token` = decode time per output token (the two rollouts can stop at different lengths in the motivation simulator). Both arms know the future, so S is the part of the hindsight headroom that needs look-ahead (planning) rather than knowledge of the current cycle. It is not a bound on what a causal RL policy can gain from planning.

| Dataset | 36 budgets: full | 36: decode | 36: per token | Depth only, size 30 (motivation sim): full | decode | per token | Source |
|---|---|---|---|---|---|---|---|
| COCO caption | 3.40 [3.20, 3.62] | 4.76 [4.47, 5.06] | 4.75 [4.46, 5.06] | 0.60 [0.46, 0.76] | 0.82 [0.63, 1.04] | 0.82 [0.62, 1.03] | computed.json:121, 128, 135, 151, 158, 165 |
| ScienceQA | 2.41 [2.09, 2.73] | 4.39 [3.95, 4.85] | 4.39 [3.95, 4.85] | 0.63 [0.46, 0.81] | 1.10 [0.83, 1.40] | 1.10 [0.83, 1.40] | computed.json:325, 332, 339, 355, 362, 369 |
| TextVQA | 3.44 [3.19, 3.69] | 4.30 [4.00, 4.59] | 4.13 [3.81, 4.44] | 0.63 [0.54, 0.74] | 0.78 [0.66, 0.91] | 0.58 [0.43, 0.73] | computed.json:529, 536, 543, 559, 566, 573 |
| DocVQA | 3.55 [3.34, 3.77] | 4.43 [4.19, 4.68] | 4.15 [3.89, 4.41] | 0.82 [0.70, 0.94] | 1.00 [0.86, 1.15] | 0.70 [0.53, 0.87] | computed.json:733, 740, 747, 763, 770, 777 |
| Mean over datasets | 3.20 [3.08, 3.33] | 4.47 [4.31, 4.63] | 4.35 [4.19, 4.52] | 0.67 [0.60, 0.74] | 0.93 [0.83, 1.03] | 0.80 [0.70, 0.91] | computed.json:907, 914, 921, 930, 937, 944 |

Depth only at budget 20 (the action space of the trained PPO policies; RL-episode simulator, train-split cost model, common token cap so `decode` = `per token`):

| Dataset | Split traces: n | full | decode | Sealed traces: n | full | decode | Source |
|---|---|---|---|---|---|---|---|
| COCO caption | 100 | 0.88 [0.73, 1.04] | 1.21 [1.00, 1.43] | 50 | 0.78 [0.58, 1.00] | 1.10 [0.82, 1.39] | computed.json:2399, 2406, 2520, 2527 |
| ScienceQA | 100 | 0.89 [0.69, 1.12] | 1.57 [1.19, 2.02] | 50 | 1.12 [0.79, 1.47] | 1.76 [1.24, 2.34] | computed.json:2424, 2431, 2549, 2556 |
| TextVQA | 54 | 0.85 [0.70, 1.01] | 1.04 [0.86, 1.24] | 96 | 0.89 [0.77, 1.00] | 1.10 [0.96, 1.25] | computed.json:2449, 2456, 2578, 2585 |
| DocVQA | 100 | 0.88 [0.76, 1.01] | 1.09 [0.94, 1.25] | 50 | 0.89 [0.75, 1.03] | 1.12 [0.96, 1.29] | computed.json:2474, 2481, 2607, 2614 |
| Mean over datasets | 354 | 0.88 [0.79, 0.96] | 1.23 [1.10, 1.37] | 246 | pooled sums 0.89 | 1.15 | computed.json:2500, 2507, 2636; results/2026-12-08_vispec_rl_review/e3_tables/reruns/sealed_probe.stdout.txt:11 |

Split traces = the 230 + 53 + 71 traces of the 11-25 splits (TextVQA 54). Sealed traces = the 246 traces no 11-25 policy was trained, selected or tested on (46 unused motivation TextVQA + 200 A0 V-set replays, as in `evidence/c2_coldstart/sealed_probe.py`); nothing is selected on them here. The LLaDA-V gate used a 10% planning bar (results/README.md:49).

## (c) Simulator vs live on the same 71 test prompts

Live = stored GPU runs `vispec_data/oracle_rl/20261125/eval/<ds>/prompts.jsonl`. `live (n_out)` credits `n_out / wall` (the definition of `evidence/sim_vs_live/sim_vs_live_rule.py`); `live (official)` credits the tokens up to the common cap, `len(tokens) / wall` (the definition of the 11-25 memo). Motivation simulator: cost model fit on all profiled prompts (as in `sim_vs_live_rule.py`); RL-episode simulator: train-split cost model, common token cap.

| Set | n | Rule / default, live (n_out) | live (official) | motivation sim | sim - live (pp) | RL-episode sim | Cycles rule live / sim | Source |
|---|---|---|---|---|---|---|---|---|
| COCO caption | 20 | +1.84 [+0.53, +3.17] | +1.84 [+0.53, +3.17] | +5.15 [+3.67, +6.60] | +3.31 [+2.19, +4.76] | +5.11 [+3.63, +6.57] | 1049 / 1055 | computed.json:2651, 2644, 2665, 2672, 2658, 2879 |
| ScienceQA | 20 | -2.17 [-3.63, -0.49] | -2.17 [-3.63, -0.49] | +0.01 [-1.12, +1.15] | +2.18 [+1.22, +3.16] | -0.02 [-1.16, +1.12] | 378 / 383 | computed.json:2923, 2916, 2937, 2944, 2930, 3151 |
| TextVQA | 11 | +4.25 [+1.64, +7.79] | +4.11 [+1.45, +7.74] | +5.82 [+2.58, +9.87] | +1.56 [-0.07, +2.72] | +5.82 [+2.57, +9.90] | 1010 / 987 | computed.json:3195, 3188, 3209, 3216, 3202, 3423 |
| DocVQA | 20 | +2.68 [+0.83, +5.38] | +2.57 [+0.74, +5.16] | +5.56 [+3.64, +8.25] | +2.88 [+2.47, +3.26] | +5.49 [+3.61, +8.08] | 1854 / 1875 | computed.json:3467, 3460, 3481, 3488, 3474, 3695 |
| Pooled (71 prompts) | 71 | +1.67 [+0.54, +2.94] | +1.61 [+0.50, +2.87] | +4.29 [+3.10, +5.62] | +2.62 [+2.05, +3.23] | +4.25 [+3.06, +5.56] | 4291 / 4300 | computed.json:3740, 3733, 3754, 3761, 3747, 3968 |

Other comparisons on the same 71 prompts (pooled over prompts; RL-episode simulator vs live official):

| Comparison | live (official) | RL-episode sim | sim - live (pp) | Source |
|---|---|---|---|---|
| Fixed (3, 20) / default | +0.03 [-0.68, +0.73] | +1.36 [+0.90, +1.80] | +1.33 [+0.82, +1.84] | computed.json:3784, 3798, 3805 |
| Warm-start PPO (oracle reward) / default | +1.85 [+0.64, +3.18] | +4.48 [+3.31, +5.77] | +2.64 [+2.03, +3.30] | computed.json:3895, 3909, 3916 |
| Warm-start PPO (oracle reward) / rule | +0.23 [-0.42, +0.93] | +0.22 [-0.02, +0.48] | -0.01 [-0.65, +0.59] | computed.json:3821, 3835, 3842 |
| Warm-start PPO (token-time reward) / rule | +0.54 [+0.07, +1.14] | +0.22 [-0.03, +0.47] | -0.32 [-0.87, +0.05] | computed.json:3858, 3872, 3879 |

The motivation-simulator and `live (n_out)` columns reproduce `results/2026-12-08_vispec_rl_review/evidence/sim_vs_live/sim_vs_live_rule.out.txt` (results/2026-12-08_vispec_rl_review/evidence/sim_vs_live/sim_vs_live_rule.out.txt:5); the `live (official)` column reproduces results/2026-11-25_oracle_rl/results.json:40 (point estimates identical; intervals differ slightly because of the bootstrap seed and 10,000 vs 2,000 resamples).

## (d) Clairvoyant depth-shrink bound at T=0 and T=1

Logs: `vispec_data/checklist/main/<ds>/s0_vispec_r1` (T=0) and `s1_vispec_t1` (T=1), ViSpec 3x30, the same 100 prompts per dataset (DocVQA was not run in the checklist). A cycle that accepted `a` draft tokens (0-4) is assumed to have needed depth `max(a - 1, 1)`; the bound saves `w1 x (3 - needed depth)` per cycle (w1 = per-level draft cost of the 11-23 cost model) relative to a 3x30 cycle at context 2400.

**Assumption, stated explicitly:** the bound assumes that a shallower tree would still have accepted `min(a, levels)` tokens in that cycle and that the rest of the generation is unchanged. This holds exactly only at T=0, where the target continuation is fixed and a smaller tree's candidates are a subset of the larger tree's. At T=1 acceptance is a random draw that depends on the tree, so the T=1 column is an approximation, not a bound. The bound also ignores the size axis, the deeper-tree side (only proxied by the share of saturated cycles, a = 4) and needs clairvoyance of `a`.

| Dataset | T | Cycles | Mean accepted | Zero-accept % | Saturated (a = 4) % | Shrink saving, % of decode-cycle time [95% CI] | Wall tok/s | Source |
|---|---|---|---|---|---|---|---|---|
| COCO caption | 0 | 5448 | 3.33 | 2.1 | 62.9 | 2.40 [2.28, 2.53] | 84.8 | computed.json:4009 |
| COCO caption | 1 | 7127 | 2.39 | 11.7 | 33.0 | 4.96 [4.83, 5.08] | 69.9 | computed.json:4023 |
| COCO caption | T1 - T0 (pp) | | | | | +2.55 [+2.40, +2.70] | | computed.json:4037 |
| ScienceQA | 0 | 1970 | 2.82 | 3.4 | 40.2 | 4.08 [3.89, 4.27] | 62.7 | computed.json:4049 |
| ScienceQA | 1 | 2629 | 2.08 | 14.6 | 22.6 | 5.79 [5.57, 5.99] | 55.8 | computed.json:4063 |
| ScienceQA | T1 - T0 (pp) | | | | | +1.71 [+1.46, +1.94] | | computed.json:4077 |
| TextVQA | 0 | 9312 | 2.94 | 4.2 | 47.4 | 3.63 [3.39, 3.89] | 85.1 | computed.json:4089 |
| TextVQA | 1 | 14309 | 1.79 | 21.3 | 17.4 | 6.41 [6.25, 6.56] | 62.8 | computed.json:4103 |
| TextVQA | T1 - T0 (pp) | | | | | +2.78 [+2.48, +3.06] | | computed.json:4117 |

Reproduces `evidence/c4_t1/t1_bound.py` (rerun `results/2026-12-08_vispec_rl_review/e3_tables/reruns/t1_bound.stdout.txt`).

## Part 3. Are the 11-27 value policy and the 11-30 bypass policy RL?

**Verdict: neither is RL.** Both are supervised regressions (MSE) of exact, trace-computed per-action cost differences, with every action labelled at every visited root. The "sequential" targets are the exact cost of taking an action once and then following the fixed confidence rule, computed by a backward pass over the recorded trace. That is Q of the fixed rule, not a value bootstrapped from the learned network. Nothing is learned from sampled rewards, and there is no policy-gradient or TD update. In RL terms each fit is a single policy-improvement step over the rule with full-information labels (a contextual-bandit fit with counterfactual labels). The trained RL in this line of work is the PPO in `oracle_train.py`, `history_train.py` and `train_ppo.py`, plus the drafter policy gradient (R2).

### 11-27 value policy (`vispec/rl/value_train.py`)

`vispec/rl/value_train.py:1`

```python
"""Fit matched one-step and sequential action values from causal trace observations."""
```

`vispec/rl/value_train.py:35-40`

```python
def anchor_values(next_roots, cycle_times):
    """Cost under the same causal confidence rule from any trace root."""
    values = np.zeros(len(next_roots) + 1, dtype=np.float64)
    for pos in range(len(next_roots) - 1, -1, -1):
        values[pos] = cycle_times[pos, ANCHOR] + values[next_roots[pos, ANCHOR]]
    return values
```

`vispec/rl/value_train.py:94-101`

```python
def action_advantages(episode, reference):
    """Action value relative to a fixed confidence rule in milliseconds."""
    pos = np.arange(episode.n_out)[:, None]
    credited = episode.next_roots - pos  # Capped on the final verification.
    local_cost = episode.cycle_times - credited / reference
    follow_cost = episode.cycle_times + episode.anchor_value[episode.next_roots]
    return {"myopic": 1000 * (local_cost[:, ANCHOR:ANCHOR + 1] - local_cost),
            "sequential": 1000 * (episode.anchor_value[:-1, None] - follow_cost)}
```

`vispec/rl/value_train.py:112-119`

```python
        for exploration in (0.0, 0.25, 0.5, 1.0):
            def choose(_):
                return int(rng.integers(len(ACTIONS))) if exploration and rng.random() < exploration else ANCHOR

            for state, pos, _ in observations(episode, choose):
                states.append(state)
                for arm, costs in values.items():
                    targets[arm].append(costs[pos])
```

`vispec/rl/value_train.py:192-193`

```python
            for batch in torch.randperm(len(features)).split(BATCH_SIZE):
                fit_loss = nn.functional.mse_loss(net(features[batch]), labels[batch])
```

`vispec/rl/value_train.py:281`

```python
               "training_setup": {"method": "all-action fitted advantage over the causal confidence anchor",
```

Targets: `myopic` = exact one-cycle cost saving vs the rule's action; `sequential` = `anchor_value[pos] - (cycle_times[pos, a] + anchor_value[next_roots[pos, a]])`, i.e. V_rule(s) - Q_rule(s, a), both read off the trace. Exploration (lines 112-114) only chooses which roots are visited, and all 16 actions are labelled there. Checkpoint, epoch and switching margin are picked on the validation split (lines 198-209).

### 11-30 draft-bypass policy (`vispec/rl/bypass_train.py`, `bypass_policy.py`, `vispec_data/bypass_rl/20261130`)

`vispec/rl/bypass_train.py:1`

```python
"""Fit matched draft-bypass policies from measured costs and exact trace replay."""
```

`vispec/rl/bypass_train.py:165-170`

```python
    continuation = np.zeros(n_out + 1)
    for pos in range(n_out - 1, -1, -1):
        after = next_root[pos]
        continuation[pos] = (
            active_verify[pos] + timing.draft(depths[after], 0, committed[pos]) + continuation[after]
        )
```

`vispec/rl/bypass_train.py:296-307`

```python
                draft = draft_time(episode, pos, pending, previous, timing) + episode.active_verify[pos]
                bypass = timing.skip_draft + episode.bypass_verify[pos]
                myopic = draft - bypass - (next_active - next_skip) / reference
                # Both interventions are followed by the same anchor. A bypass
                # changes the next context and defers hidden state to the next tree.
                future_active = (draft_time(episode, next_active, 0, episode.committed[pos], timing)
                                 + episode.continuation[next_active])
                future_bypass = (draft_time(episode, next_skip, pending + previous, 1, timing)
                                 + episode.continuation[next_skip])
                sequential = draft + future_active - bypass - future_bypass
                samples.append(state(episode, pos, hist, pending, streak, previous))
                targets.append((myopic, sequential))
```

`vispec/rl/bypass_train.py:321-322`

```python
            prediction = net(data[indices]).squeeze(1)
            loss = nn.functional.mse_loss(prediction, labels[indices])
```

`vispec/rl/bypass_train.py:413-414`

```python
        score, margin = max(scores)
        policies[arm] = dict(checkpoint, margin=margin)
```

`vispec/rl/bypass_policy.py:46-47`

```python
            # The learned value is the savings of bypass relative to drafting.
            self.weights = (w1, b1, w2[1] - w2[0], float(b2[1] - b2[0]), margin)
```

Outcome: validation selected the never-switch margin for both arms: `margin` = 1000000 ms (vispec_data/bypass_rl/20261130/train/policies.json:529) and 1000000 ms (vispec_data/bypass_rl/20261130/train/policies.json:1050); `vispec_data/bypass_rl/20261130/logs/training.log` lines 7-8 log `validation 1.0000x anchor, margin 1e+06 ms` (vispec_data/bypass_rl/20261130/logs/training.log:7, vispec_data/bypass_rl/20261130/logs/training.log:8). Live, the learned arms bypassed 0 cycles (vispec_data/bypass_rl/20261130/eval/results.json:504, vispec_data/bypass_rl/20261130/eval/results.json:711), produced the same outputs as the rule on 60/60 prompts (vispec_data/bypass_rl/20261130/eval/results.json:784) and were 0.09% slower (vispec_data/bypass_rl/20261130/eval/results.json:773). [inference] The slowdown is the per-cycle CPU feature and MLP evaluation in `bypass_policy.py:65-74`; the policy itself always returned "draft".

### For contrast: the genuinely RL-trained controllers

`vispec/rl/oracle_train.py:204-206`

```python
            prob = _probability(float(logits[pos, depth]))
            action = int(rng.random() < prob)
            logp = math.log(prob if action else 1 - prob)
```

`vispec/rl/oracle_train.py:214-218`

```python
        if reward_kind == "oracle":
            # Positive unit scaling converts seconds to units of 10 ms.
            reward = 100 * (episode.oracle_values[pos] - cycle_time - episode.oracle_values[next_pos])
        else:
            reward = 0.25 * (generated - reference_rate * cycle_time)
```

`vispec/rl/oracle_train.py:273`

```python
        stats = trainer.update()
```

`vispec/rl/history_train.py:208`

```python
                      use_visual=False, hist_len=0, vis_dim=1, pi_hidden=[], gamma=ARM_DISCOUNTS[arm], gae_lambda=.9)
```

`vispec/rl/history_train.py:221-227`

```python
        def sample(state, _):
            observation = np.asarray(state, dtype=np.float32)
            logits = weights @ observation + bias
            probs = np.exp(logits - logits.max(), dtype=np.float64)
            probs /= probs.sum()
            action = int(rng.choice(len(ACTIONS), p=probs))
            value = float(value_weights @ observation + value_bias)
```

Sampled actions, per-step rewards and clipped PPO updates (`vispec/rl/ppo.py:68-71`). The 11-25 history "one-cycle" arm is PPO with gamma 0 (`history_train.py:24`), so it is RL in the contextual-bandit form.

## Part 1. Reproduction of the evidence scripts (CPU, `CUDA_VISIBLE_DEVICES=`)

| Script (`evidence/...`) | Saved output | Rerun output | Reproduces | Detail |
|---|---|---|---|---|
| `sim_vs_live/sim_vs_live_rule.py` | `results/2026-12-08_vispec_rl_review/evidence/sim_vs_live/sim_vs_live_rule.out.txt` | `results/2026-12-08_vispec_rl_review/e3_tables/reruns/sim_vs_live_rule.stdout.txt` | exactly | byte-identical stdout |
| `sim_vs_live/ladder_by_draft.py (sources motivation,A0,S2,S4,R2)` | `results/2026-12-08_vispec_rl_review/evidence/sim_vs_live/ladder_all.json` | `results/2026-12-08_vispec_rl_review/e3_tables/reruns/ladder_all.json` | exactly | 520/520 numeric fields bit-identical (timing fields `seconds` excluded) |
| `c2_coldstart/sealed_probe.py` | `results/2026-12-08_vispec_rl_review/evidence/c2_coldstart/sealed_probe.txt` | `results/2026-12-08_vispec_rl_review/e3_tables/reruns/sealed_probe.stdout.txt` | exactly | identical except wall-clock timing |
| `c2_coldstart/cold_probe.py oracle 0 120 (extra)` | `results/2026-12-08_vispec_rl_review/evidence/c2_coldstart/cold_oracle_s0.txt` | `results/2026-12-08_vispec_rl_review/e3_tables/reruns/cold_probe_oracle_s0.stdout.txt` | exactly | identical except wall-clock timing |
| `planning_share/planning_share_v2.py` | `no saved stdout; numbers quoted in review_workflow_result.json` | `results/2026-12-08_vispec_rl_review/e3_tables/reruns/planning_share_v2.stdout.txt` | within rounding | rerun gives the quoted string verbatim: 'S = 3.40/2.41/3.44/3.55% of request time and 4.75/4.39/4.13/4.15% of decode time per token (CIs within [3.81, 5.05])' |
| `c4_t1/t1_bound.py` | `no saved stdout; numbers quoted in review_workflow_result.json` | `results/2026-12-08_vispec_rl_review/e3_tables/reruns/t1_bound.stdout.txt` | within rounding | rerun gives the quoted strings verbatim: '5.0 / 5.8 / 6.4% of decode-cycle time at T=1, vs 2.4 / 4.1 / 3.6% at T=0'; saturated '33.0 / 22.6 / 17.4% at T=1, vs 62.9 / 40.2 / 47.4% at T=0' |

![ladder](fig_ladder.png)

`fig_ladder.png`: one bar per rung = unweighted mean over the datasets that have the rung; markers = single datasets. Blue solid bars = simulation (two simulators, see group labels); orange hatched bars = live GPU. Numbers are in the tables above.

