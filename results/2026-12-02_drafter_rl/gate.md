# Drafter-RL gate (2026-12-02T23:17:18Z)

> 95 % paired prompt-cluster bootstrap interval (10,000 replicates); one training seed per arm; seed variance not estimated.

**Outcome: KILL** — labels: KILL-strong

Scope: G2 KILL (scope: continued training from A0, 12,000 sequence passes, bench-template T=0 data, tree terms at 3x30 / 5x40, one estimator at fixed beta, K=8, K'=32, one seed; does not rule out a true effect of +1 to +2 %)

## G0 (kept subset)

| check | status | detail |
|---|---|---|
| g0_1 | PASS |  |
| g0_3 | PASS |  |
| g0_5 | PASS |  |
| g0_6 | PASS |  |
| g0_8 | FAIL |  |
| g0_13 | PASS (fallback) |  |
| hygiene | FAIL | tau of ['A0', 'S2', 'S4', 'R2', 'S4d', 'R2d'] comes from live runs (hygiene failure) |
| lossless | PASS |  |

G0.8 per budget (A0 replay/live ratio per set; S4 and R2 ratios vs A0's; (c) at 3x30):

| budget | status | (a) A0 | (b) arms | (c) |diff| points |
|---|---|---|---|---|
| 3x30 | PASS | coco_caption 0.9973, sqa 1.0000, textvqa 1.0059, docvqa 1.0001 | S4: coco_caption 1.0013, sqa 1.0013, textvqa 0.9961, docvqa 1.0043; R2: coco_caption 1.0025, sqa 0.9960, textvqa 0.9979, docvqa 1.0046 | 0.05 |
| 5x40 | FAIL | coco_caption 0.9976, sqa 0.9959, textvqa 1.0081, docvqa 1.0032 | S4: coco_caption 0.9981, sqa 1.0019, textvqa 0.9954, docvqa 1.0071; R2: coco_caption 1.0001, sqa 0.9980, textvqa 0.9995, docvqa 0.9960 | – |

Endpoints: {'3x30': 'replay', '5x40': 'live'}

## Mechanics check (tree-pair probe)

M-R2: PASS (); M-S4: PASS

| quantity | pair | rise diff (points) | SE (points) | LB | UB |
|---|---|---|---|---|---|
| J_beta | R2@2000 - S2@2000 | 2.24 | 0.26 | 1.76 | 2.75 |
| A_tilde | S4@2000 - S2@2000 | 3.67 | 0.28 | 3.11 | 4.23 |

- A_det: S2@1000 3.2705 (rise +12.73 %), S2@2000 3.3689 (rise +16.13 %), S4@1000 3.3644 (rise +15.97 %), S4@2000 3.4676 (rise +19.53 %), R2@1000 3.3274 (rise +14.70 %), R2@2000 3.4266 (rise +18.12 %), A0 2.9011 (rise +0.00 %)
- J_beta: S2@1000 3.2298 (rise +13.57 %), S2@2000 3.3321 (rise +17.17 %), S4@1000 3.3338 (rise +17.23 %), S4@2000 3.4309 (rise +20.64 %), R2@1000 3.2945 (rise +15.85 %), R2@2000 3.3958 (rise +19.41 %), A0 2.8439 (rise +0.00 %)
- A_tilde: S2@1000 3.1695 (rise +13.82 %), S2@2000 3.2724 (rise +17.51 %), S4@1000 3.2751 (rise +17.61 %), S4@2000 3.3747 (rise +21.19 %), R2@1000 3.2342 (rise +16.14 %), R2@2000 3.3357 (rise +19.78 %), A0 2.7848 (rise +0.00 %)

## G1: Delta_pool(S4, A0) at 3x30 — PASS

pooled +11.73 % [+10.54 %, +13.00 %] (endpoint live); tau^-last pooled –

| set | Delta | LB | UB | G | zero-cycle X*/A0 |
|---|---|---|---|---|---|
| coco_caption | +2.91 % | +2.04 % | +3.79 % | 0.153 | 21 / 21 |
| sqa | +16.15 % | +12.70 % | +19.98 % | 0.373 | 13 / 30 |
| textvqa | +18.09 % | +15.72 % | +20.37 % | 0.471 | 16 / 23 |
| docvqa | +10.40 % | +8.28 % | +12.61 % | 0.247 | 6 / 20 |

## G1-D: Delta_pool(S4d, A0) at 5x40 — PASS

pooled +22.70 % [+20.79 %, +24.71 %] (endpoint live); tau^-last pooled –

| set | Delta | LB | UB | G | zero-cycle X*/A0 |
|---|---|---|---|---|---|
| coco_caption | +8.72 % | +7.12 % | +10.33 % | 0.181 | 7 / 16 |
| sqa | +31.03 % | +25.68 % | +37.13 % | 0.337 | 18 / 23 |
| textvqa | +32.75 % | +28.42 % | +36.92 % | 0.429 | 12 / 17 |
| docvqa | +19.87 % | +16.72 % | +23.37 % | 0.223 | 6 / 17 |

## G2: R2 vs S4 at 3x30 — KILL (endpoint live)

pooled -0.42 % [-0.77 %, -0.07 %]; tau^-last pooled –

| set | Delta | LB | UB | G | GO class | < -1 % | < +2 % | Delta^-last |
|---|---|---|---|---|---|---|---|---|
| coco_caption | -0.75 % | -1.27 % | -0.22 % | -0.035 | False | False | True | – |
| sqa | +0.15 % | -0.75 % | +1.07 % | -0.016 | False | False | True | – |
| textvqa | -0.56 % | -1.15 % | -0.01 % | -0.023 | False | False | True | – |
| docvqa | -0.53 % | -1.42 % | +0.38 % | -0.017 | False | False | True | – |

labels: {"kill_strong": true, "strong_go": false, "tree_pg_not_effective": false, "supervised_flag": false, "delta_pool_S2_vs_S4": -0.00656581808933665}

## Depth route: R2d vs S4d at 5x40 — KILL-D (endpoint live)

pooled -2.09 % [-2.58 %, -1.60 %]; tau^-last pooled –

| set | Delta | LB | UB | G | GO class | < -1 % | < +2 % | Delta^-last |
|---|---|---|---|---|---|---|---|---|
| coco_caption | -2.49 % | -3.50 % | -1.44 % | -0.072 | False | True | True | – |
| sqa | -2.11 % | -3.35 % | -0.89 % | -0.033 | False | True | True | – |
| textvqa | -1.62 % | -2.42 % | -0.79 % | -0.065 | False | True | True | – |
| docvqa | -2.15 % | -2.98 % | -1.36 % | -0.036 | False | True | True | – |

speed qualifier: FAIL (pooled -1.88 % [-2.24 %, -1.54 %] at budgets {'R2d': '6x40', 'S4d': '6x40'})

- R2 vs S4 replayed at 5x40: pooled -0.59 %
- R2 vs S4 replayed at 7x50: pooled -0.76 %

## Mechanism signature (framing rule, does not change the outcome): MISSING

- margin_by_rl_arm: PASS {"note": "R2 / R2d are the only RL arms in the reduced scope"}
- msel_minus_nsel: MISSING {"detail": "no pooled mechanism block (denominator not positive, or eval_tau run without --g2-pair)"}
- stop_cause_shift: FAIL {}
- depth_margin: FAIL {"delta_pool_3x30": -0.004233295934323311, "delta_pool_5x40": -0.020918301868507072}

## End-of-text sensitivity (tau^-last)

- no class change

## warnings

- code hash mismatch overridden: PREREG.md section 15 entries 9-10 appended after the freeze (launcher fix; registered contingency runs); PREREG.md is the only hashed file changed since CODE_HASH.txt
