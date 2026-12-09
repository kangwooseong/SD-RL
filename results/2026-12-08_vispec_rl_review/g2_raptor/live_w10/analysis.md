# G2 live result: Raptor vs confidence rule vs ViSpec default (T = 0, one A6000)

Prompts: coco_caption 50, sqa 50, textvqa 50, docvqa 50 (total 200; 76 not in the 11-25 train split).
Ratios of mean per-prompt tok/s with paired bootstrap 95% CI over prompts.

## All prompts

| comparison | coco_caption | sqa | textvqa | docvqa | pooled |
|---|---|---|---|---|---|
| raptor/rule decode | -3.11% [-4.27, -1.93] | -3.20% [-5.99, -0.12] | -4.66% [-5.79, -3.53] | -3.54% [-5.90, -1.26] | -3.62% [-4.60, -2.59] |
| raptor/default decode | -0.35% [-1.47, +0.72] | -4.73% [-7.58, -1.81] | -0.07% [-2.56, +3.09] | -1.46% [-3.56, +1.00] | -1.65% [-2.84, -0.38] |
| rule/default decode | +2.84% [+1.80, +3.87] | -1.58% [-4.39, +0.96] | +4.82% [+2.55, +7.57] | +2.16% [-0.13, +4.68] | +2.04% [+0.88, +3.20] |
| raptor/rule request | -2.54% [-3.43, -1.65] | -3.76% [-7.57, -1.35] | -4.02% [-4.93, -3.10] | -3.53% [-5.32, -1.91] | -3.42% [-4.30, -2.66] |
| raptor/default request | -0.42% [-1.22, +0.34] | -4.94% [-8.71, -2.65] | -0.38% [-2.32, +2.11] | -1.22% [-1.98, -0.35] | -1.45% [-2.45, -0.49] |
| rule/default request | +2.17% [+1.34, +2.99] | -1.22% [-2.37, -0.15] | +3.79% [+2.06, +5.96] | +2.40% [+0.68, +4.42] | +2.04% [+1.26, +2.90] |

## Prompts outside the 11-25 train split (Raptor constants were calibrated on train traces)

| comparison | coco_caption | sqa | textvqa | docvqa | pooled |
|---|---|---|---|---|---|
| raptor/rule decode | -4.30% [-6.44, -2.20] | -2.52% [-4.80, +0.03] | -5.36% [-6.50, -4.20] | -4.13% [-8.36, -0.28] | -4.42% [-5.70, -3.23] |
| raptor/default decode | -0.72% [-2.80, +1.22] | -4.31% [-10.86, +2.06] | -2.46% [-3.50, -1.03] | -1.37% [-3.85, +1.29] | -2.12% [-3.49, -0.75] |
| rule/default decode | +3.74% [+1.08, +6.30] | -1.84% [-9.32, +6.15] | +3.07% [+1.59, +4.81] | +2.87% [-1.93, +8.05] | +2.41% [+0.51, +4.36] |
| raptor/rule request | -3.29% [-4.95, -1.55] | -1.23% [-2.75, +0.59] | -4.51% [-5.44, -3.58] | -3.87% [-8.08, -0.04] | -3.79% [-4.95, -2.75] |
| raptor/default request | -0.66% [-2.16, +0.73] | -2.40% [-4.25, -0.95] | -2.45% [-3.16, -1.73] | -0.53% [-1.89, +1.21] | -1.62% [-2.24, -0.97] |
| rule/default request | +2.72% [+0.64, +4.66] | -1.18% [-3.20, +0.66] | +2.16% [+1.23, +3.03] | +3.47% [-0.29, +8.11] | +2.25% [+1.15, +3.54] |

## Prompts whose three outputs are identical (148)

| comparison | coco_caption | sqa | textvqa | docvqa | pooled |
|---|---|---|---|---|---|
| raptor/rule decode | -3.27% [-4.60, -1.95] | -2.87% [-6.04, +0.55] | -4.41% [-5.83, -2.96] | -2.56% [-5.28, +0.12] | -3.28% [-4.47, -2.04] |
| raptor/default decode | -0.12% [-1.40, +1.14] | -4.34% [-7.54, -0.93] | +1.47% [-1.92, +6.00] | -0.63% [-3.79, +2.86] | -1.09% [-2.62, +0.56] |
| rule/default decode | +3.26% [+2.01, +4.48] | -1.51% [-4.74, +1.45] | +6.15% [+3.03, +9.98] | +1.97% [-0.83, +4.69] | +2.27% [+0.79, +3.74] |
| raptor/rule request | -2.54% [-3.52, -1.56] | -2.57% [-3.72, -1.33] | -3.73% [-4.86, -2.58] | -3.17% [-4.27, -2.01] | -3.01% [-3.58, -2.45] |
| raptor/default request | -0.26% [-1.19, +0.66] | -3.05% [-4.02, -2.09] | +0.76% [-1.92, +4.40] | -0.79% [-1.67, +0.26] | -0.68% [-1.57, +0.41] |
| rule/default request | +2.35% [+1.39, +3.26] | -0.49% [-1.52, +0.49] | +4.67% [+2.25, +7.73] | +2.45% [+0.75, +4.29] | +2.41% [+1.49, +3.42] |

## Output identity vs default (tokens cut at the first EOS)

- rule: 38/200 prompts differ; tie checks {'flip': 38}; flips where both tokens are the target's top-2: 38; top-2 logit gap median 0.015625, max 0.015625
- raptor: 35/200 prompts differ; tie checks {'flip': 35}; flips where both tokens are the target's top-2: 35; top-2 logit gap median 0.0078125, max 0.015625

## Behaviour

- default: accepted/cycle 2.946, cycles/prompt 65.4, request 3.232 s, decode 2.565 s, tokens 256.5
- rule: accepted/cycle 3.091, cycles/prompt 63.3, request 3.168 s, decode 2.499 s, tokens 257.4
- raptor: accepted/cycle 2.854, cycles/prompt 67.1, request 3.283 s, decode 2.610 s, tokens 257.2
- raptor config: width 7.66, expansions 3.19, verified nodes 23.5, gap 0.320, waste 0.290, exhausted 0.618, distinct configs/prompt 32.7, hook 0.179 ms/cycle

## Simulator vs live on the same prompts (request level, pooled)

- raptor/rule: simulated -4.71% [-5.17, -4.23], live -3.42% [-4.30, -2.66]
- raptor/default: simulated -0.07% [-0.79, +0.80], live -1.45% [-2.45, -0.49]
- rule/default: simulated +4.87% [+4.12, +5.70], live +2.04% [+1.26, +2.90]

Order effect (speed / prompt mean by arm@position): {'default@0': 0.9987470202335547, 'default@1': 0.9936892601093985, 'default@2': 1.011620290998971, 'raptor@0': 0.9778404831974353, 'raptor@1': 0.9876566479618272, 'raptor@2': 0.9855868786655826, 'rule@0': 1.0131481406852818, 'rule@1': 1.018517023932851, 'rule@2': 1.0131577042861064}
Load average (1 min) per prompt: {'min': 10.69, 'median': 12.085, 'max': 13.03}
Sessions: [{'started_utc': '2026-12-08T15:37:49', 'ended_utc': '2026-12-08T16:14:04', 'loadavg_start': [13.04, 13.86, 14.27], 'loadavg_end': [10.78, 11.28, 11.92], 'gpu_start': '5, 75, 1800 MHz, 98.53 W, 14796 MiB', 'gpu_end': '5, 88, 1545 MHz, 280.99 W, 37376 MiB', 'canary_start': {'positions': 235, 'mismatch_vs_reference': 1, 'mismatch_gap_gt_0.05': 0, 'mismatch_gaps': [0.0], 'argmax_sha256': '55bedc09ae672534'}, 'canary_end': {'positions': 235, 'mismatch_vs_reference': 1, 'mismatch_gap_gt_0.05': 0, 'mismatch_gaps': [0.0], 'argmax_sha256': '55bedc09ae672534'}, 'previous_rows': 0}]
