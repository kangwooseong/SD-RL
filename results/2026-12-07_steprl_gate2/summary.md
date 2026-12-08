# StepRL Gate 0L과 7B 기준선

Gate 0L에서 32B 단독 생성과 단계별 재작성의 최종 답이 ChartQA 50/50, ScienceQA 50/50문항에서 일치했다. 동일한 검증 문항 600개에서 새로 측정한 7B 단독 지연은 ChartQA 2.59초, ScienceQA 3.33초였다. 32B 단독 지연은 각각 25.03초와 29.36초였다. 두 데이터셋에서 7B와 32B의 정답률 차이 95% 구간에 0이 포함됐다.

[실험 설계](../../2026-12-07_gate2_design.md)와 커밋 `3b81b26`의 Gate 2 코드를 사용했다. ChartQA와 ScienceQA의 공식 검증 분할에서 시드 42로 각각 300문항을 선택했다. Gate 0L에는 각 분할의 첫 50문항을 사용했다. 모델은 Qwen2.5-VL-Instruct 3B, 7B, 32B이며 BF16, 작업자당 배치 1, 탐욕적 디코딩, 문항당 512토큰 한도를 사용했다. 단계별 재작성의 단계당 한도는 96토큰이다.

7B 기준선은 GPU 한 장당 한 작업자, 32B 단계별 재작성은 GPU 두 장당 한 작업자로 실행했다. 3B·32B 단독 결과는 앞선 측정을 재사용하고 LaTeX 박스 답을 인정하는 새 규칙으로 재채점했다. 따라서 지연은 각 배치에서 측정한 값이다. `rewrite_all`의 정답률 비교는 같은 50문항을 짝지은 Gate 0L 섹션을 기준으로 해석한다. 이 보고서의 범위는 7B 기준선과 Gate 0L까지다. [결과 JSON](results.json)

# Step-acceptance report: all datasets

## gate0: pass

- n: 600
- same_answer: 1.000
- same_text: 1.000
- stepwise_overhead: 0.005
- note: step-wise generation with the KV cache must reproduce plain generation

## gate0l: pass

- n: 100
- same_answer: 1.000
- same_text: 0.950
- acc_l_only: 0.830
- acc_rewrite_all: 0.830
- acc_diff_ci: [+0.000, +0.000]
- time_ratio_rewrite_all_over_l_only: 1.245
- mean_l_steps: 14.030
- mean_tokens_per_l_step: 17.502
- l_steps_cut_by_token_limit: 0.000
- note: if this fails, L's lines are longer than the per-step token limit or L does not write one step per line; fix that before the threshold sweep

## gate1: pass

- n: 600
- acc_s: 0.610
- acc_l: 0.845
- acc_gap: 0.235
- acc_gap_ci: [+0.193, +0.275]
- time_s: 2.212
- time_l: 27.196
- time_ratio_l_over_s: 12.295
- format_fail_s: 0.168
- format_fail_l: 0.695
- mean_steps: 7.938
- mean_tokens_per_step: 15.058

## main table

| method | n | acc | acc_minus_l | acc_minus_l_ci | time | speedup_vs_l | speedup_ci | time_vs_ref | time_vs_ref_ci | l_tokens | no_answer | keeps_accuracy | dominated_by |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| accept_all | 600 | 0.610 | -0.235 | [-0.275, -0.193] | 2.223 | 12.235 | [+11.705, +12.800] |  |  | 0.000 | 0.168 | False | s_only |
| l_only | 600 | 0.845 |  |  | 27.196 |  |  |  |  | 250.332 | 0.028 | True |  |
| m_only | 600 | 0.855 | 0.010 | [-0.017, +0.037] | 2.961 | 9.183 | [+8.882, +9.479] |  |  | 99.538 | 0.000 | True |  |
| rewrite_all | 100 | 0.830 | 0.000 | [+0.000, +0.000] | 33.362 | 0.803 | [+0.798, +0.808] |  |  | 245.550 | 0.010 | False | l_only,m_only |
| s_only | 600 | 0.610 | -0.235 | [-0.275, -0.193] | 2.212 | 12.295 | [+11.745, +12.870] |  |  | 0.000 | 0.168 | False |  |

Fastest method within 0.010 of L-only accuracy: m_only


# Step-acceptance report: chartqa

## gate0: pass

- n: 300
- same_answer: 1.000
- same_text: 1.000
- stepwise_overhead: 0.003
- note: step-wise generation with the KV cache must reproduce plain generation

## gate0l: pass

- n: 50
- same_answer: 1.000
- same_text: 1.000
- acc_l_only: 0.740
- acc_rewrite_all: 0.740
- acc_diff_ci: [+0.000, +0.000]
- time_ratio_rewrite_all_over_l_only: 1.239
- mean_l_steps: 11.360
- mean_tokens_per_l_step: 19.252
- l_steps_cut_by_token_limit: 0.000
- note: if this fails, L's lines are longer than the per-step token limit or L does not write one step per line; fix that before the threshold sweep

## gate1: pass

- n: 300
- acc_s: 0.507
- acc_l: 0.783
- acc_gap: 0.277
- acc_gap_ci: [+0.210, +0.340]
- time_s: 2.023
- time_l: 25.033
- time_ratio_l_over_s: 12.372
- format_fail_s: 0.243
- format_fail_l: 0.630
- mean_steps: 6.170
- mean_tokens_per_step: 17.077

## main table

| method | n | acc | acc_minus_l | acc_minus_l_ci | time | speedup_vs_l | speedup_ci | time_vs_ref | time_vs_ref_ci | l_tokens | no_answer | keeps_accuracy | dominated_by |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| accept_all | 300 | 0.507 | -0.277 | [-0.340, -0.210] | 2.030 | 12.331 | [+11.447, +13.283] |  |  | 0.000 | 0.243 | False | s_only |
| l_only | 300 | 0.783 |  |  | 25.033 |  |  |  |  | 226.827 | 0.020 | True |  |
| m_only | 300 | 0.800 | 0.017 | [-0.020, +0.057] | 2.591 | 9.663 | [+9.144, +10.201] |  |  | 81.877 | 0.000 | True |  |
| rewrite_all | 50 | 0.740 | 0.000 | [+0.000, +0.000] | 30.070 | 0.807 | [+0.799, +0.814] |  |  | 218.700 | 0.020 | False | l_only,m_only |
| s_only | 300 | 0.507 | -0.277 | [-0.340, -0.210] | 2.023 | 12.372 | [+11.474, +13.365] |  |  | 0.000 | 0.243 | False |  |

Fastest method within 0.010 of L-only accuracy: m_only


# Step-acceptance report: scienceqa

## gate0: pass

- n: 300
- same_answer: 1.000
- same_text: 1.000
- stepwise_overhead: 0.006
- note: step-wise generation with the KV cache must reproduce plain generation

## gate0l: pass

- n: 50
- same_answer: 1.000
- same_text: 0.900
- acc_l_only: 0.920
- acc_rewrite_all: 0.920
- acc_diff_ci: [+0.000, +0.000]
- time_ratio_rewrite_all_over_l_only: 1.251
- mean_l_steps: 16.700
- mean_tokens_per_l_step: 16.311
- l_steps_cut_by_token_limit: 0.000
- note: if this fails, L's lines are longer than the per-step token limit or L does not write one step per line; fix that before the threshold sweep

## gate1: pass

- n: 300
- acc_s: 0.713
- acc_l: 0.907
- acc_gap: 0.193
- acc_gap_ci: [+0.140, +0.247]
- time_s: 2.401
- time_l: 29.358
- time_ratio_l_over_s: 12.229
- format_fail_s: 0.093
- format_fail_l: 0.760
- mean_steps: 9.707
- mean_tokens_per_step: 13.774

## main table

| method | n | acc | acc_minus_l | acc_minus_l_ci | time | speedup_vs_l | speedup_ci | time_vs_ref | time_vs_ref_ci | l_tokens | no_answer | keeps_accuracy | dominated_by |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| accept_all | 300 | 0.713 | -0.193 | [-0.247, -0.140] | 2.415 | 12.154 | [+11.511, +12.833] |  |  | 0.000 | 0.093 | False | s_only |
| l_only | 300 | 0.907 |  |  | 29.358 |  |  |  |  | 273.837 | 0.037 | True |  |
| m_only | 300 | 0.910 | 0.003 | [-0.030, +0.037] | 3.332 | 8.810 | [+8.468, +9.178] |  |  | 117.200 | 0.000 | True |  |
| rewrite_all | 50 | 0.920 | 0.000 | [+0.000, +0.000] | 36.655 | 0.799 | [+0.793, +0.805] |  |  | 272.400 | 0.000 | True | - |
| s_only | 300 | 0.713 | -0.193 | [-0.247, -0.140] | 2.401 | 12.229 | [+11.577, +12.911] |  |  | 0.000 | 0.093 | False |  |

Fastest method within 0.010 of L-only accuracy: m_only
