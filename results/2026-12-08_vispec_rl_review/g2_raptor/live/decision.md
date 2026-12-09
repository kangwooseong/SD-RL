# G2 decision (pre-registered rule in HANDOFF.md, "Update by the main session", written 14:35 UTC before any live result was read)

Run: T=0, 4 x 100 bench prompts, arms default 3x30 / confidence rule / Raptor, interleaved with rotating order.
- Hardware: GPU 5 alone. gpu5_monitor.log shows only the evaluation's own process in all 74 one-minute samples, so no prompts were dropped.
- Time: 14:24-15:37 UTC.
- Canary at start and end: identical (1 known near-tie mismatch, gap 0.0).

Primary: request-level pooled ratio of mean per-prompt tok/s, paired prompt bootstrap 95 % CI.

| scope | Raptor / rule | Raptor / default | rule / default |
|---|---|---|---|
| all 400 prompts | -3.69 % [-4.52, -2.96] | -1.22 % [-2.04, -0.41] | +2.57 % [+1.82, +3.42] |
| 117 test+unused prompts (outside train and val) | -3.40 % [-4.10, -2.67] | -1.48 % [-2.15, -0.72] | +1.99 % [+1.21, +2.85] |
| 117, decode-only (secondary) | -4.27 % [-5.47, -3.00] | -0.86 % [-2.00, +0.37] | +3.57 % [+2.05, +5.11] |

Decision: "Raptor beats the rule" required the 95 % CI lower bound above 1.00. **It is not met.** Raptor, re-implemented from the paper with constants calibrated on our train traces, is slower than our confidence rule and also slower than ViSpec's default on one A6000.
- Output flips vs default: 73/400 prompts for the rule and 60/400 for Raptor. All occur at target top-2 near-ties (logit gap at most 0.0156), so no losslessness flag.
- The w_max=10 arm (4 x 50 prompts) follows in live_t0_w10.

Computation of the 117-prompt rows: inline script in the main session (same bootstrap definition as analyze_live.py, 10,000 resamples, seed 0). The all-400 rows come from live/analysis.md.
