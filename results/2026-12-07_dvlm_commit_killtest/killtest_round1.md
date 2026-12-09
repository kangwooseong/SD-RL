# dVLM kill test — gates (PREREG_draft.md section 6)

- config: `/ceph_data/jsh030809/SD-RL/vispec_data/dvlm/gate_config.json`; GRAY-1 extension: False; GRAY-3 round: False
- **decision: GRAY-3**
- next: one more DAgger round with +hidden (killtest train --round 2 --hidden; run.py --stage clf --round 2), then killtest gates --gray3

## G0 validity

pass: True; failed: none

| set | (a) repeats identical | (b) O1 replay = y* | (c) anti4 non-inferior | (c) random2 NI & < H_q | (d) O1 forced tokens (steps) | O3 uses O1 | B0 = released loop |
|---|---|---|---|---|---|---|---|
| coco_caption | 100.0% (n 10) | 100.0% | False | False | 1.8% (19.3%) | True | True |
| sqa | 100.0% (n 10) | 100.0% | False | False | 1.0% (11.8%) | True | n/a |
| docvqa | 100.0% (n 10) | 100.0% | False | False | 0.7% (5.3%) | True | n/a |
| textvqa | 100.0% (n 10) | 100.0% | False | False | 0.9% (5.4%) | True | n/a |

(e) R8: cached f = 1 refresh 32, 20 coco prompts: 1.213 committed tokens/step (band 0.527-2.508; published 1.055-1.254), word Jaccard vs y* 0.382; pass True; r8_bf16 repeat 1.216 tok/step, Jaccard 0.373

## G1 headroom and G2 rule capture (exact-mode NFE, group-bootstrap 95 % CI)

| set | n | NFE_B0 | NFE_Hq | NFE_O3 | Delta_1 | Delta_1 (O3-matched) | H_q choice (half0/half1) | H_q non-harmless |
|---|---|---|---|---|---|---|---|---|
| coco_caption | 100 | 128.0 [128.0, 128.0] | 101.5 [99.8, 102.9] | 11.8 [11.2, 12.4] | 88.4% [87.7%, 89.0%] | 88.4% [87.7%, 89.0%] | x_factor1 / x_factor1 | 4.0% |
| sqa | 100 | 96.0 [96.0, 96.0] | 50.7 [48.8, 52.8] | 7.8 [7.3, 8.4] | 84.5% [83.4%, 85.5%] | 84.5% [83.4%, 85.5%] | x_margin0.5 / x_margin0.5 | 1.0% |
| docvqa | 100 | 31.7 [31.1, 32.0] | 31.7 [31.1, 32.0] | 4.3 [4.0, 4.7] | 86.3% [85.1%, 87.4%] | 86.3% [85.1%, 87.4%] | b0 / b0 | 0.0% |
| textvqa | 100 | 32.0 [32.0, 32.0] | 32.0 [32.0, 32.0] | 5.2 [4.9, 5.5] | 83.8% [82.8%, 84.7%] | 83.8% [82.8%, 84.7%] | b0 / b0 | 0.0% |

G1: PASS (passing sets ['coco_caption', 'sqa', 'docvqa', 'textvqa']); G2: capture_H 0.3 [0.3, 0.3] -> kill False

## G3 supervised capture and planning share; G4 action space

round 1: capture_clf -0.4 [-0.4, -0.4] -> GRAY (readout, fixed theta without the cross-fit choice: a 0.059, b 0.059)

| long set | NFE_O1 | NFE_O1+ | S |
|---|---|---|---|
| coco_caption | 11.8 | 11.2 | 5.1% [3.1%, 7.3%] |
| sqa | 8.2 | 7.5 | 8.2% [4.2%, 12.1%] |

| set | NFE_clf | choice (half0/half1) |
|---|---|---|
| coco_caption | 128.0 [128.0, 128.0] | b0 / b0 |
| sqa | 96.0 [96.0, 96.0] | b0 / b0 |
| docvqa | 31.7 [31.1, 32.0] | b0 / b0 |
| textvqa | 32.0 [32.0, 32.0] | b0 / b0 |

G4 branch: monotone (decided by the registered arms ['o4_c_after'])

| arm | NFE_O4/NFE_O1+ | convergence | non-converged in a cycle | remask/prompt | context value | forwards/prompt | registered |
|---|---|---|---|---|---|---|---|
| coco_caption/o4_all_same | 11.4 [10.6, 12.2] | 0.0% | 100.0% | 14069.3 | 0.0% | 7.7 | False |
| coco_caption/o4_all_after | 10.1 [9.2, 11.1] | 13.3% | 100.0% | 712.9 | 0.0% | 17.5 | False |
| coco_caption/o4_c_after | 3.4 [3.2, 3.7] | 100.0% | - | 243.8 | 38.4% | 38.6 | True |
| sqa/o4_all_same | 12.8 [11.7, 13.9] | 0.0% | 100.0% | 7295.4 | 0.2% | 7.1 | False |
| sqa/o4_all_after | 6.8 [5.6, 8.1] | 53.3% | 100.0% | 400.8 | 0.0% | 12.7 | False |
| sqa/o4_c_after | 4.5 [4.1, 4.9] | 100.0% | - | 206.7 | 23.5% | 33.9 | True |
