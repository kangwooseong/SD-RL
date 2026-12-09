# Step-acceptance report: all datasets

## gate1: fail

- n: 600
- acc_s: 0.615
- acc_l: 0.685
- acc_gap: 0.070
- acc_gap_ci: [+0.032, +0.108]
- time_s: 4.929
- time_l: 50.015
- time_ratio_l_over_s: 10.148
- no_answer_s: 0.008
- no_answer_l: 0.003
- format_fail_s: 0.010
- format_fail_l: 0.783
- interim_stop: False
- note: pass: gap >= 0.08, interval above 0, L at least 3x slower, L unanswered <= 0.05. interim_stop: gap below 0.03, drop the task.

## main table

| method | n | acc | acc_minus_l | acc_minus_l_ci | time | speedup_vs_l | speedup_ci | time_vs_ref | time_vs_ref_ci | l_tokens | no_answer | keeps_accuracy | dominated_by |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| l_only | 600 | 0.685 |  |  | 50.015 |  |  |  |  | 457.850 | 0.003 | True |  |
| s_only | 600 | 0.615 | -0.070 | [-0.108, -0.032] | 4.929 | 10.148 | [+8.930, +11.315] |  |  | 0.000 | 0.008 | False |  |
| x3b_only | 600 | 0.425 | -0.260 | [-0.303, -0.215] | 4.864 | 10.282 | [+9.418, +11.120] |  |  | 0.000 | 0.200 | False |  |

Fastest method within 0.010 of L-only accuracy: None


# Step-acceptance report: mathvista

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


# Step-acceptance report: mmmu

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
