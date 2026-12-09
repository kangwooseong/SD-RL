# Diagnosis: mmmu

## single-model runs

| | l_only | s_only | x3b_only |
|---|---|---|---|
| n | 300 | 300 | 300 |
| acc | 0.633 | 0.557 | 0.403 |
| no_answer | 0.007 | 0.003 | 0.203 |
| time | 64.997 | 5.135 | 5.855 |
| tokens_mean | 593.607 | 181.930 | 230.653 |
| tokens_median | 477.500 | 132.500 | 167.500 |
| tokens_p90 | 1144.300 | 366.700 | 376.000 |
| hit_limit | 0.007 | 0.000 | 0.047 |
| acc_when_hit_limit | 0.000 | - | 0.000 |
| acc_when_finished | 0.638 | 0.557 | 0.423 |
| prompt_tokens_mean | 626.033 | 626.033 | 626.033 |
| generation_tokens_per_s | 8.993 | 36.830 | 40.775 |
| prompt_read_s | -1.016 | 0.195 | 0.197 |
| fit_r2 | 1.000 | 0.999 | 0.957 |

## time ratio

- time_ratio: 12.657
- generated_tokens_ratio: 3.263
- per_token_time_ratio: 4.096
- note: if generated_tokens_ratio is large, most of the time ratio comes from L writing longer answers, not from L being slower per token

## best case

- s_stepwise_time: 5.135
- l_only_time: 64.997
- speedup_if_s_writes_everything: 12.657
- l_reads_question_once_s: -1.016
- time_floor_with_l_check: 5.135
- max_speedup_with_l_check: 12.657
