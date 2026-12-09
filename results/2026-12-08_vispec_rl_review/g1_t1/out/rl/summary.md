T = 1 trace-PPO vs rule (threshold 0.3), eval = test + unused (117 prompts), cost gpu4_t1/auto

| arm | vs T=1 rule [95% CI] | 90% CI | TOST +-1% | vs default 3x30 | per dataset vs rule | val/fixed20 |
|---|---|---|---|---|---|---|
| default | -3.59% [-4.04, -3.14] | [-3.97, -3.21] | fail | +0.00% | coco_c -2.11, sqa -1.53, textvq -4.44, docvqa -4.65 | nan |
| fixed20 | -2.68% [-3.10, -2.27] | [-3.03, -2.34] | fail | +0.95% | coco_c -1.57, sqa -0.97, textvq -3.30, docvqa -3.65 | 1.0000 |
| rule_t0tau | -2.03% [-2.45, -1.61] | [-2.39, -1.68] | fail | +1.62% | coco_c -1.58, sqa -1.68, textvq -2.13, docvqa -2.57 | 1.0034 |
| supervised | -0.15% [-0.41, +0.11] | [-0.37, +0.06] | pass | +3.57% | coco_c -0.44, sqa +1.07, textvq -0.29, docvqa -0.48 | 1.0326 |
| myopic_clairvoyant | +8.54% [+8.05, +9.01] | [+8.13, +8.94] | fail | +12.59% | coco_c +9.50, sqa +7.20, textvq +8.70, docvqa +8.14 | 1.1232 |
| dp_clairvoyant | +9.26% [+8.76, +9.74] | [+8.85, +9.66] | fail | +13.33% | coco_c +10.31, sqa +7.93, textvq +9.38, docvqa +8.84 | 1.1315 |
| ppo_warm | +0.05% [-0.11, +0.21] | [-0.09, +0.18] | pass | +3.77% | coco_c -0.14, sqa +0.67, textvq -0.09, docvqa +0.09 | 1.0335 |
| ppo_cold | -0.57% [-0.86, -0.29] | [-0.81, -0.33] | pass | +3.13% | coco_c -0.77, sqa -0.57, textvq -0.37, docvqa -0.92 | 1.0263 |
| rule | - | - | - | +3.73% | - | 1.0301 |

Depth-only planning share (DP vs myopic clairvoyant, eval): full 0.63%, decode 0.74%.
Decision agreement with the rule: supervised 0.821, ppo_warm 0.916, ppo_cold 0.760
PPO selected: ppo_warm update 300 (seed 2, val 1.0335), ppo_cold update 50 (seed 1, val 1.0263)
Supervised: basis quadratic, margin 0.2, val 1.0326; rho 74.53 tok/s
Total 126s
