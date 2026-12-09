### T = 1 (cost: vispec_data/review_20261208/g1_t1/smoke/coco_caption/cycles_t1.jsonl/auto)

| dataset | n eval | default tok/s | best fixed (val) | rule re-tuned (val) | myopic clairvoyant | DP oracle | planning share full / decode-per-token [95% CI] | zero-accept @3x30 |
|---|---|---|---|---|---|---|---|---|
| coco_caption | 6 | 66.49 | +0.52% (d3_n20) | +2.18% [-0.58, +4.44] (n=20, tau=0.2) | +18.92% | +23.79% | 4.01% [2.86, 5.61] / 5.44% [3.95, 7.60] | 11.9% |

| dataset | n all | best fixed CV | rule CV | rule in-sample | myopic | DP | planning share full / per token |
|---|---|---|---|---|---|---|---|
| coco_caption | 21 | +0.50% | +2.09% | +2.19% (n=20, tau=0.2) | +19.82% | +23.58% | 3.08% / 4.10% |

### T = 0, same prompts (T = 0 traces, 11-23 cost model)

| dataset | n eval | default tok/s | best fixed (val) | rule re-tuned (val) | myopic clairvoyant | DP oracle | planning share full / decode-per-token [95% CI] | zero-accept @3x30 |
|---|---|---|---|---|---|---|---|---|
| coco_caption | 6 | 87.78 | +2.46% (d4_n30) | +5.76% [+3.33, +8.47] (n=20, tau=0.2) | +19.03% | +22.76% | 3.08% [2.60, 3.55] / 4.33% [3.74, 4.87] | 2.4% |

| dataset | n all | best fixed CV | rule CV | rule in-sample | myopic | DP | planning share full / per token |
|---|---|---|---|---|---|---|---|
| coco_caption | 21 | +2.92% | +4.94% | +5.10% (n=20, tau=0.1) | +18.29% | +22.45% | 3.37% / 4.71% |
