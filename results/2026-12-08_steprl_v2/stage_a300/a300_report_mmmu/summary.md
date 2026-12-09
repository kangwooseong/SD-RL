# Step-acceptance report

## gate1: fail

- n: 300
- acc_s: 0.557
- acc_l: 0.633
- acc_gap: 0.077
- acc_gap_ci: [+0.013, +0.137]
- time_s: 5.135
- time_l: 64.997
- time_ratio_l_over_s: 12.657
- no_answer_s: 0.003
- no_answer_l: 0.007
- format_fail_s: 0.007
- format_fail_l: 0.907
- interim_stop: False
- note: pass: gap >= 0.08, interval above 0, L at least 3x slower, L unanswered <= 0.05. interim_stop: gap below 0.03, drop the task.

## main table

| method | n | acc | acc_minus_l | acc_minus_l_ci | time | speedup_vs_l | speedup_ci | time_vs_ref | time_vs_ref_ci | l_tokens | no_answer | keeps_accuracy | dominated_by |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| l_only | 300 | 0.633 |  |  | 64.997 |  |  |  |  | 593.607 | 0.007 | True |  |
| s_only | 300 | 0.557 | -0.077 | [-0.137, -0.013] | 5.135 | 12.657 | [+11.749, +13.617] |  |  | 0.000 | 0.003 | False |  |
| x3b_only | 300 | 0.403 | -0.230 | [-0.297, -0.167] | 5.855 | 11.102 | [+10.091, +12.205] |  |  | 0.000 | 0.203 | False |  |

Fastest method within 0.010 of L-only accuracy: None
