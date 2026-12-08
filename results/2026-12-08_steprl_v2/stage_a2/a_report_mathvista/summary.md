# Step-acceptance report

## gate1: fail

- n: 150
- acc_s: 0.700
- acc_l: 0.753
- acc_gap: 0.053
- acc_gap_ci: [-0.020, +0.127]
- time_s: 4.310
- time_l: 33.659
- time_ratio_l_over_s: 7.809
- no_answer_s: 0.013
- no_answer_l: 0.007
- format_fail_s: 0.013
- format_fail_l: 0.647
- interim_stop: False
- note: pass: gap >= 0.08, interval above 0, L at least 3x slower, L unanswered <= 0.05. interim_stop: gap below 0.03, drop the task.

## main table

| method | n | acc | acc_minus_l | acc_minus_l_ci | time | speedup_vs_l | speedup_ci | time_vs_ref | time_vs_ref_ci | l_tokens | no_answer | keeps_accuracy | dominated_by |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| l_only | 150 | 0.753 |  |  | 33.659 |  |  |  |  | 308.793 | 0.007 | True |  |
| s_only | 300 | 0.673 | -0.053 | [-0.127, +0.020] | 4.087 | 7.809 | [+6.761, +8.816] |  |  | 0.000 | 0.013 | False |  |
| x3b_only | 300 | 0.447 | -0.287 | [-0.367, -0.200] | 3.874 | 9.998 | [+8.469, +11.708] |  |  | 0.000 | 0.197 | False |  |

Fastest method within 0.010 of L-only accuracy: None
