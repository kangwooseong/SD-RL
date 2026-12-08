# Diagnosis: mmmu

## single-model runs

| | l_only | s_only | x3b_only |
|---|---|---|---|
| n | 150 | 300 | 300 |
| acc | 0.593 | 0.557 | 0.403 |
| no_answer | 0.133 | 0.003 | 0.203 |
| time | 59.035 | 5.135 | 5.855 |
| tokens_mean | 540.593 | 181.930 | 230.653 |
| tokens_median | 483.000 | 132.500 | 167.500 |
| tokens_p90 | 1024.000 | 366.700 | 376.000 |
| hit_limit | 0.133 | 0.000 | 0.047 |
| acc_when_hit_limit | 0.000 | - | 0.000 |
| acc_when_finished | 0.685 | 0.557 | 0.423 |
| prompt_tokens_mean | 614.340 | 626.033 | 626.033 |
| generation_tokens_per_s | 9.123 | 36.830 | 40.775 |
| prompt_read_s | -0.222 | 0.195 | 0.197 |
| fit_r2 | 1.000 | 0.999 | 0.957 |

## time ratio

- time_ratio: 11.496
- generated_tokens_ratio: 2.971
- per_token_time_ratio: 4.037
- note: if generated_tokens_ratio is large, most of the time ratio comes from L writing longer answers, not from L being slower per token

## best case

- s_stepwise_time: 5.135
- l_only_time: 59.035
- speedup_if_s_writes_everything: 11.496
- l_reads_question_once_s: -0.222
- time_floor_with_l_check: 5.135
- max_speedup_with_l_check: 11.496
