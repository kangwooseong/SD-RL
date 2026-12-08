# Diagnosis: mmstar

## single-model runs

| | l_only | s_only | x3b_only |
|---|---|---|---|
| n | 150 | 300 | 300 |
| acc | 0.613 | 0.610 | 0.433 |
| no_answer | 0.007 | 0.000 | 0.133 |
| time | 25.461 | 3.163 | 3.285 |
| tokens_mean | 234.633 | 97.207 | 115.337 |
| tokens_median | 210.500 | 86.000 | 90.000 |
| tokens_p90 | 376.200 | 144.200 | 170.000 |
| hit_limit | 0.000 | 0.000 | 0.013 |
| acc_when_hit_limit | - | - | 0.000 |
| acc_when_finished | 0.613 | 0.610 | 0.439 |
| prompt_tokens_mean | 378.227 | 375.217 | 375.217 |
| generation_tokens_per_s | 9.049 | 30.458 | 34.591 |
| prompt_read_s | -0.471 | -0.029 | -0.050 |
| fit_r2 | 0.998 | 0.919 | 0.916 |

## time ratio

- time_ratio: 8.049
- generated_tokens_ratio: 2.414
- per_token_time_ratio: 3.366
- note: if generated_tokens_ratio is large, most of the time ratio comes from L writing longer answers, not from L being slower per token

## best case

- s_stepwise_time: 3.163
- l_only_time: 25.461
- speedup_if_s_writes_everything: 8.049
- l_reads_question_once_s: -0.471
- time_floor_with_l_check: 3.163
- max_speedup_with_l_check: 8.049
