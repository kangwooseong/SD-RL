### T = 1 (cost: motivation_t0/ext)

| dataset | n eval | default tok/s | best fixed (val) | rule re-tuned (val) | myopic clairvoyant | DP oracle | planning share full / decode-per-token [95% CI] | zero-accept @3x30 |
|---|---|---|---|---|---|---|---|---|
| coco_caption | 1 | 63.51 | +0.18% (d3_n20) | -6.15% [-6.15, -6.15] (n=10, tau=0.3) | +13.54% | +16.90% | 2.87% [2.87, 2.87] / 4.61% [4.61, 4.61] | 9.3% |
| sqa | 1 | 35.63 | -4.31% (d2_n40) | -2.67% [-2.67, -2.67] (n=30, tau=0.7) | +3.48% | +4.02% | 0.52% [0.52, 0.52] / 1.75% [1.75, 1.75] | 20.0% |
| textvqa | 1 | 69.63 | +0.27% (d2_n20) | +3.65% [+3.65, +3.65] (n=20, tau=0.3) | +19.68% | +23.60% | 3.17% [3.17, 3.17] / 3.79% [3.79, 3.79] | 17.0% |
| docvqa | 1 | 63.15 | +3.23% (d3_n20) | +5.97% [+5.97, +5.97] (n=20, tau=0.3) | +24.77% | +28.53% | 3.11% [3.11, 3.11] / 3.33% [3.33, 3.33] | 19.5% |

| dataset | n all | best fixed CV | rule CV | rule in-sample | myopic | DP | planning share full / per token |
|---|---|---|---|---|---|---|---|
| coco_caption | 2 | +0.94% | -1.12% | +2.04% (n=20, tau=0.1) | +17.66% | +21.66% | 3.34% / 4.66% |
| sqa | 2 | -2.77% | -1.04% | +3.84% (n=10, tau=0.7) | +3.52% | +5.23% | 2.31% / 9.57% |
| textvqa | 2 | +1.46% | +4.86% | +4.86% (n=20, tau=0.3) | +22.41% | +26.32% | 3.10% / 3.74% |
| docvqa | 2 | +2.40% | +4.88% | +4.88% (n=20, tau=0.3) | +24.13% | +27.49% | 2.85% / 3.05% |

### T = 0, same prompts (T = 0 traces, 11-23 cost model)

| dataset | n eval | default tok/s | best fixed (val) | rule re-tuned (val) | myopic clairvoyant | DP oracle | planning share full / decode-per-token [95% CI] | zero-accept @3x30 |
|---|---|---|---|---|---|---|---|---|
| coco_caption | 1 | 87.12 | +3.14% (d3_n20) | +10.76% [+10.76, +10.76] (n=20, tau=0.1) | +19.25% | +22.87% | 2.95% [2.95, 2.95] / 4.14% [4.14, 4.14] | 2.6% |

| dataset | n all | best fixed CV | rule CV | rule in-sample | myopic | DP | planning share full / per token |
|---|---|---|---|---|---|---|---|
| coco_caption | 2 | +3.06% | +9.23% | +9.23% (n=20, tau=0.1) | +19.94% | +23.94% | 3.25% / 4.45% |
| sqa | 2 | -1.80% | -6.80% | +3.41% (n=20, tau=0.1) | +13.05% | +17.94% | 3.30% / 5.84% |
| textvqa | 2 | +1.67% | +6.51% | +7.34% (n=30, tau=0.1) | +22.67% | +28.32% | 4.39% / 5.41% |
| docvqa | 1 | -14.71% | +12.46% | +20.16% (n=20, tau=0.1) | +32.59% | +34.41% | 2.30% / 1.87% |
