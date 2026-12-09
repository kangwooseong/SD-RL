# G2 live result: Raptor vs confidence rule vs ViSpec default (T = 0, one A6000)

Prompts: coco_caption 100, sqa 100, textvqa 100, docvqa 100 (total 400; 170 not in the 11-25 train split).
Ratios of mean per-prompt tok/s with paired bootstrap 95% CI over prompts.

## All prompts

| comparison | coco_caption | sqa | textvqa | docvqa | pooled |
|---|---|---|---|---|---|
| raptor/rule decode | -3.09% [-3.84, -2.35] | -2.45% [-4.46, -0.33] | -5.03% [-5.89, -4.17] | -4.81% [-6.41, -3.17] | -3.82% [-4.49, -3.11] |
| raptor/default decode | -0.29% [-1.03, +0.44] | -3.70% [-5.82, -1.52] | -0.46% [-2.19, +1.64] | -1.61% [-3.26, +0.11] | -1.50% [-2.34, -0.65] |
| rule/default decode | +2.89% [+2.10, +3.66] | -1.28% [-3.72, +1.16] | +4.81% [+3.25, +6.61] | +3.36% [+1.60, +5.08] | +2.40% [+1.52, +3.32] |
| raptor/rule request | -2.49% [-3.06, -1.92] | -2.17% [-4.29, -0.69] | -4.42% [-5.20, -3.67] | -5.35% [-8.17, -3.03] | -3.69% [-4.52, -2.96] |
| raptor/default request | -0.44% [-1.07, +0.20] | -3.31% [-5.44, -1.86] | -0.39% [-2.07, +1.62] | -1.51% [-3.75, +0.21] | -1.22% [-2.04, -0.41] |
| rule/default request | +2.10% [+1.38, +2.80] | -1.16% [-2.06, -0.24] | +4.21% [+2.78, +5.91] | +4.05% [+1.96, +6.72] | +2.57% [+1.82, +3.42] |

## Prompts outside the 11-25 train split (Raptor constants were calibrated on train traces)

| comparison | coco_caption | sqa | textvqa | docvqa | pooled |
|---|---|---|---|---|---|
| raptor/rule decode | -2.99% [-4.17, -1.82] | -0.99% [-4.12, +2.54] | -5.81% [-6.83, -4.86] | -4.89% [-7.50, -2.34] | -4.01% [-4.98, -3.01] |
| raptor/default decode | -0.94% [-1.96, +0.01] | -0.53% [-4.09, +3.32] | -2.37% [-3.53, -1.09] | -0.52% [-2.76, +1.94] | -1.31% [-2.33, -0.23] |
| rule/default decode | +2.11% [+0.72, +3.50] | +0.46% [-4.64, +6.01] | +3.65% [+2.35, +5.07] | +4.60% [+1.25, +8.08] | +2.82% [+1.43, +4.22] |
| raptor/rule request | -2.34% [-3.25, -1.42] | +0.13% [-0.96, +1.28] | -4.74% [-5.42, -4.08] | -3.99% [-6.57, -1.42] | -3.32% [-4.04, -2.63] |
| raptor/default request | -1.09% [-2.07, -0.22] | -2.13% [-3.02, -1.13] | -2.12% [-2.92, -1.10] | +0.11% [-1.85, +2.31] | -1.43% [-2.05, -0.76] |
| rule/default request | +1.28% [-0.01, +2.50] | -2.25% [-3.33, -1.12] | +2.76% [+1.89, +3.79] | +4.28% [+1.57, +7.33] | +1.96% [+1.13, +2.83] |

## Prompts whose three outputs are identical (305)

| comparison | coco_caption | sqa | textvqa | docvqa | pooled |
|---|---|---|---|---|---|
| raptor/rule decode | -3.33% [-4.12, -2.52] | -2.20% [-4.33, +0.13] | -4.98% [-6.00, -3.96] | -4.31% [-5.93, -2.64] | -3.62% [-4.40, -2.81] |
| raptor/default decode | -0.26% [-1.12, +0.60] | -3.49% [-5.85, -1.08] | +0.47% [-1.73, +3.19] | -0.46% [-2.74, +1.95] | -1.07% [-2.12, +0.03] |
| rule/default decode | +3.18% [+2.36, +3.98] | -1.31% [-4.13, +1.46] | +5.74% [+3.76, +8.08] | +4.02% [+1.82, +6.24] | +2.64% [+1.50, +3.77] |
| raptor/rule request | -2.56% [-3.14, -1.96] | -1.26% [-2.14, -0.34] | -4.05% [-4.78, -3.29] | -4.01% [-4.93, -3.08] | -3.03% [-3.45, -2.63] |
| raptor/default request | -0.37% [-1.00, +0.28] | -2.48% [-3.16, -1.79] | +0.37% [-1.46, +2.66] | +0.03% [-1.45, +1.65] | -0.52% [-1.20, +0.25] |
| rule/default request | +2.26% [+1.65, +2.87] | -1.23% [-2.03, -0.46] | +4.60% [+2.99, +6.56] | +4.21% [+2.45, +6.07] | +2.60% [+1.88, +3.35] |

## Output identity vs default (tokens cut at the first EOS)

- rule: 73/400 prompts differ; tie checks {'flip': 73}; flips where both tokens are the target's top-2: 73; top-2 logit gap median 0.0078125, max 0.015625
- raptor: 60/400 prompts differ; tie checks {'flip': 60}; flips where both tokens are the target's top-2: 60; top-2 logit gap median 0.0078125, max 0.015625

## Behaviour

- default: accepted/cycle 2.956, cycles/prompt 66.0, request 3.255 s, decode 2.589 s, tokens 259.6
- rule: accepted/cycle 3.108, cycles/prompt 64.0, request 3.196 s, decode 2.528 s, tokens 261.2
- raptor: accepted/cycle 2.870, cycles/prompt 67.3, request 3.290 s, decode 2.618 s, tokens 258.8
- raptor config: width 6.59, expansions 3.18, verified nodes 23.6, gap 0.322, waste 0.289, exhausted 0.618, distinct configs/prompt 30.9, hook 0.184 ms/cycle

## Simulator vs live on the same prompts (request level, pooled)

- raptor/rule: simulated -4.55% [-4.87, -4.21], live -3.69% [-4.52, -2.96]
- raptor/default: simulated +0.24% [-0.31, +0.83], live -1.22% [-2.04, -0.41]
- rule/default: simulated +5.01% [+4.42, +5.64], live +2.57% [+1.82, +3.42]

Order effect (speed / prompt mean by arm@position): {'default@0': 1.0018291383147253, 'default@1': 0.9925016954560063, 'default@2': 1.0009125008301158, 'raptor@0': 0.9797103584644515, 'raptor@1': 0.9829239237204129, 'raptor@2': 0.9848949638191228, 'rule@0': 1.0150060895688366, 'rule@1': 1.02600732394018, 'rule@2': 1.0161768347811961}
Load average (1 min) per prompt: {'min': 8.93, 'median': 14.46, 'max': 35.24}
Sessions: [{'started_utc': '2026-12-08T14:24:32', 'ended_utc': '2026-12-08T15:37:31', 'loadavg_start': [9.44, 9.15, 11.0], 'loadavg_end': [13.13, 13.94, 14.31], 'gpu_start': '5, 50, 1800 MHz, 80.29 W, 14796 MiB', 'gpu_end': '5, 87, 1545 MHz, 268.98 W, 37378 MiB', 'canary_start': {'positions': 235, 'mismatch_vs_reference': 1, 'mismatch_gap_gt_0.05': 0, 'mismatch_gaps': [0.0], 'argmax_sha256': '55bedc09ae672534'}, 'canary_end': {'positions': 235, 'mismatch_vs_reference': 1, 'mismatch_gap_gt_0.05': 0, 'mismatch_gaps': [0.0], 'argmax_sha256': '55bedc09ae672534'}, 'previous_rows': 0}]
