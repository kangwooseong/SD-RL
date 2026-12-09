# Step-acceptance report

## gate1: fail

- n: 300
- acc_s: 0.673
- acc_l: 0.737
- acc_gap: 0.063
- acc_gap_ci: [+0.010, +0.117]
- time_s: 4.722
- time_l: 35.032
- time_ratio_l_over_s: 7.419
- no_answer_s: 0.013
- no_answer_l: 0.000
- format_fail_s: 0.013
- format_fail_l: 0.660
- interim_stop: False
- note: pass: gap >= 0.08, interval above 0, L at least 3x slower, L unanswered <= 0.05. interim_stop: gap below 0.03, drop the task.

## main table

| method | n | acc | acc_minus_l | acc_minus_l_ci | time | speedup_vs_l | speedup_ci | time_vs_ref | time_vs_ref_ci | l_tokens | no_answer | keeps_accuracy | dominated_by |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| l_only | 300 | 0.737 |  |  | 35.032 |  |  |  |  | 322.093 | 0.000 | True |  |
| s_only | 300 | 0.673 | -0.063 | [-0.117, -0.010] | 4.722 | 7.419 | [+5.974, +9.151] |  |  | 0.000 | 0.013 | False |  |
| x3b_only | 300 | 0.447 | -0.290 | [-0.350, -0.227] | 3.874 | 9.043 | [+7.829, +10.403] |  |  | 0.000 | 0.197 | False |  |

Fastest method within 0.010 of L-only accuracy: None
