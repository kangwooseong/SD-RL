# Raptor simulator screen (T = 0, traces + cost model; screen only)

Prompts (validation + unused traces): coco_caption 15, sqa 15, textvqa 54, docvqa 15; pooled 99.
Ratios of mean per-prompt simulated tok/s, paired bootstrap 95% CI over prompts (10,000 resamples).
Best fixed budget chosen on the train split per dataset: {'coco_caption': 'd4_n20', 'sqa': 'd3_n20', 'textvqa': 'd4_n20', 'docvqa': 'd4_n20'}.

| comparison | coco_caption | sqa | textvqa | docvqa | pooled |
|---|---|---|---|---|---|
| raptor_live / default | -0.17% [-1.47, +1.05] | -1.58% [-2.85, -0.29] | -0.89% [-1.53, -0.20] | +1.73% [-1.67, +5.06] | -0.45% [-1.14, +0.31] |
| raptor_live / rule | -4.02% [-5.03, -2.96] | -1.89% [-2.59, -1.04] | -5.99% [-6.60, -5.41] | -6.12% [-7.67, -4.43] | -5.25% [-5.79, -4.71] |
| rule / default | +4.01% [+2.50, +5.33] | +0.31% [-1.45, +2.06] | +5.42% [+4.65, +6.32] | +8.36% [+4.10, +12.61] | +5.07% [+4.14, +6.08] |
| best_fixed_train / default | +2.54% [+0.91, +3.88] | +0.11% [-1.71, +1.75] | +1.42% [+0.75, +2.14] | +3.56% [+0.54, +6.62] | +1.79% [+1.09, +2.54] |
| best_fixed_crossfit / default | +2.04% [+0.38, +3.43] | -0.85% [-2.22, +0.26] | +1.24% [+0.78, +1.70] | +3.22% [+0.34, +6.13] | +1.45% [+0.83, +2.12] |
| raptor_live / best_fixed_train | -2.65% [-3.65, -1.63] | -1.68% [-2.96, -0.35] | -2.28% [-2.91, -1.66] | -1.76% [-3.25, -0.51] | -2.20% [-2.66, -1.72] |
| raptor_live_overhead_0.25ms / rule | -4.49% [-5.49, -3.43] | -2.32% [-3.03, -1.44] | -6.50% [-7.11, -5.92] | -6.60% [-8.15, -4.90] | -5.75% [-6.28, -5.19] |
| raptor_uncalibrated / default | -5.38% [-6.94, -3.82] | -7.09% [-9.10, -5.08] | -7.73% [-8.83, -6.41] | -1.97% [-7.37, +3.84] | -6.39% [-7.56, -5.08] |
| raptor_live_no_exec_control / default | +0.86% [-0.63, +2.32] | -0.89% [-2.58, +0.60] | -0.94% [-1.52, -0.23] | +2.08% [-1.74, +5.80] | -0.17% [-0.92, +0.66] |
| raptor_stage2_best / default | -0.13% [-1.54, +1.19] | -1.61% [-2.95, -0.25] | -0.59% [-1.18, +0.03] | +1.12% [-2.08, +4.10] | -0.37% [-1.01, +0.30] |
| raptor_random_search_best / default | +0.30% [-1.37, +1.85] | -2.03% [-3.77, -0.09] | -1.06% [-1.83, -0.21] | +2.51% [-0.50, +5.84] | -0.40% [-1.16, +0.45] |
| raptor_random_search_best / rule | -3.56% [-4.61, -2.48] | -2.34% [-3.81, -1.02] | -6.15% [-6.77, -5.54] | -5.40% [-7.09, -3.77] | -5.20% [-5.78, -4.63] |

Raptor (live config) behaviour in the simulator:

- coco_caption: mean W 6.58, expansions 3.71, verified nodes 24.3, accepted/cycle 3.21 (default 3.20, rule 3.36); cycles possibly truncated by the width-8 trace 0/843
- sqa: mean W 5.95, expansions 4.02, verified nodes 26.8, accepted/cycle 2.79 (default 2.83, rule 2.81); cycles possibly truncated by the width-8 trace 0/297
- textvqa: mean W 6.75, expansions 3.24, verified nodes 23.5, accepted/cycle 2.65 (default 2.79, rule 2.92); cycles possibly truncated by the width-8 trace 0/5160
- docvqa: mean W 6.56, expansions 3.23, verified nodes 26.0, accepted/cycle 2.72 (default 2.75, rule 2.92); cycles possibly truncated by the width-8 trace 0/1419
