# Step-acceptance report

## gate1: fail

- n: 150
- acc_s: 0.533
- acc_l: 0.593
- acc_gap: 0.060
- acc_gap_ci: [-0.027, +0.147]
- time_s: 5.246
- time_l: 59.035
- time_ratio_l_over_s: 11.253
- no_answer_s: 0.000
- no_answer_l: 0.133
- format_fail_s: 0.007
- format_fail_l: 0.907
- interim_stop: False
- note: pass: gap >= 0.08, interval above 0, L at least 3x slower, L unanswered <= 0.05. interim_stop: gap below 0.03, drop the task.

## main table

| method | n | acc | acc_minus_l | acc_minus_l_ci | time | speedup_vs_l | speedup_ci | time_vs_ref | time_vs_ref_ci | l_tokens | no_answer | keeps_accuracy | dominated_by |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| l_only | 150 | 0.593 |  |  | 59.035 |  |  |  |  | 540.593 | 0.133 | True |  |
| s_only | 300 | 0.557 | -0.060 | [-0.147, +0.027] | 5.135 | 11.253 | [+10.295, +12.338] |  |  | 0.000 | 0.003 | False |  |
| x3b_only | 300 | 0.403 | -0.180 | [-0.280, -0.073] | 5.855 | 10.058 | [+8.916, +11.481] |  |  | 0.000 | 0.203 | False |  |

Fastest method within 0.010 of L-only accuracy: None
