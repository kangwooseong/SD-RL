T = 1 trace-PPO vs rule (threshold 0.2), eval = test + unused (13 prompts), cost vispec_data/review_20261208/g1_t1/smoke/coco_caption/cycles_t1.jsonl/auto

| arm | vs T=1 rule [95% CI] | 90% CI | TOST +-1% | vs default 3x30 | per dataset vs rule | val/fixed20 |
|---|---|---|---|---|---|---|
| default | -2.15% [-3.24, -0.84] | [-3.08, -1.07] | fail | +0.00% | coco_c -2.15 | nan |
| fixed20 | -1.46% [-2.63, -0.19] | [-2.46, -0.41] | fail | +0.71% | coco_c -1.46 | 1.0000 |
| rule_t0tau | -1.72% [-2.80, -0.44] | [-2.66, -0.68] | fail | +0.44% | coco_c -1.72 | 1.0078 |
| supervised | +0.46% [-0.47, +1.43] | [-0.32, +1.25] | fail | +2.67% | coco_c +0.46 | 1.0275 |
| myopic_clairvoyant | +8.92% [+7.68, +10.26] | [+7.86, +10.04] | fail | +11.31% | coco_c +8.92 | 1.1273 |
| dp_clairvoyant | +9.73% [+8.53, +11.00] | [+8.71, +10.79] | fail | +12.14% | coco_c +9.73 | 1.1359 |
| ppo_warm | -0.71% [-1.89, +0.44] | [-1.70, +0.27] | fail | +1.47% | coco_c -0.71 | 1.0180 |
| ppo_cold | -8.41% [-9.36, -7.41] | [-9.22, -7.56] | fail | -6.40% | coco_c -8.41 | 0.9322 |
| rule | - | - | - | +2.20% | - | 1.0111 |

Depth-only planning share (DP vs myopic clairvoyant, eval): full 0.73%, decode 0.95%.
Decision agreement with the rule: supervised 0.625, ppo_warm 0.538, ppo_cold 0.063
PPO selected: ppo_warm update 10 (seed 0, val 1.0180), ppo_cold update 10 (seed 0, val 0.9322)
Supervised: basis linear, margin 0.0, val 1.0275; rho 85.64 tok/s
Total 4s
