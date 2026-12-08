# Step-acceptance report

## gate1: fail

- n: 150
- acc_s: 0.580
- acc_l: 0.613
- acc_gap: 0.033
- acc_gap_ci: [-0.040, +0.113]
- time_s: 2.957
- time_l: 25.461
- time_ratio_l_over_s: 8.611
- no_answer_s: 0.000
- no_answer_l: 0.007
- format_fail_s: 0.000
- format_fail_l: 0.360
- interim_stop: False
- note: pass: gap >= 0.08, interval above 0, L at least 3x slower, L unanswered <= 0.05. interim_stop: gap below 0.03, drop the task.

## main table

| method | n | acc | acc_minus_l | acc_minus_l_ci | time | speedup_vs_l | speedup_ci | time_vs_ref | time_vs_ref_ci | l_tokens | no_answer | keeps_accuracy | dominated_by |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| l_only | 150 | 0.613 |  |  | 25.461 |  |  |  |  | 234.633 | 0.007 | True |  |
| s_only | 300 | 0.610 | -0.033 | [-0.113, +0.040] | 3.163 | 8.611 | [+7.951, +9.334] |  |  | 0.000 | 0.000 | True |  |
| x3b_only | 300 | 0.433 | -0.140 | [-0.227, -0.060] | 3.285 | 7.464 | [+6.167, +8.812] |  |  | 0.000 | 0.133 | False |  |

Fastest method within 0.010 of L-only accuracy: s_only
