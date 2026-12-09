# Diagnosis: mathvista

## single-model runs

| | l_only | s_only | x3b_only |
|---|---|---|---|
| n | 300 | 300 | 300 |
| acc | 0.737 | 0.673 | 0.447 |
| no_answer | 0.000 | 0.013 | 0.197 |
| time | 35.032 | 4.722 | 3.874 |
| tokens_mean | 322.093 | 148.953 | 140.877 |
| tokens_median | 251.000 | 99.500 | 91.000 |
| tokens_p90 | 581.100 | 259.400 | 228.300 |
| hit_limit | 0.000 | 0.010 | 0.030 |
| acc_when_hit_limit | - | 0.000 | 0.000 |
| acc_when_finished | 0.737 | 0.680 | 0.460 |
| prompt_tokens_mean | 457.357 | 457.357 | 457.357 |
| generation_tokens_per_s | 9.085 | 22.253 | 35.825 |
| prompt_read_s | -0.422 | -1.973 | -0.059 |
| fit_r2 | 0.999 | 0.953 | 0.937 |

## time ratio

- time_ratio: 7.419
- generated_tokens_ratio: 2.162
- per_token_time_ratio: 2.449
- note: if generated_tokens_ratio is large, most of the time ratio comes from L writing longer answers, not from L being slower per token

## best case

- s_stepwise_time: 4.722
- l_only_time: 35.032
- speedup_if_s_writes_everything: 7.419
- l_reads_question_once_s: -0.422
- time_floor_with_l_check: 4.722
- max_speedup_with_l_check: 7.419
