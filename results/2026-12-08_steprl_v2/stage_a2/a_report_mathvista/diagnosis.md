# Diagnosis: mathvista

## single-model runs

| | l_only | s_only | x3b_only |
|---|---|---|---|
| n | 150 | 300 | 300 |
| acc | 0.753 | 0.673 | 0.447 |
| no_answer | 0.007 | 0.013 | 0.197 |
| time | 33.659 | 4.087 | 3.874 |
| tokens_mean | 308.793 | 138.713 | 140.877 |
| tokens_median | 257.500 | 99.500 | 91.000 |
| tokens_p90 | 527.800 | 259.400 | 228.300 |
| hit_limit | 0.007 | 0.010 | 0.030 |
| acc_when_hit_limit | 0.000 | 0.000 | 0.000 |
| acc_when_finished | 0.758 | 0.680 | 0.460 |
| prompt_tokens_mean | 442.907 | 457.357 | 457.357 |
| generation_tokens_per_s | 9.123 | 32.716 | 35.825 |
| prompt_read_s | -0.190 | -0.153 | -0.059 |
| fit_r2 | 0.998 | 0.956 | 0.937 |

## time ratio

- time_ratio: 8.235
- generated_tokens_ratio: 2.226
- per_token_time_ratio: 3.586
- note: if generated_tokens_ratio is large, most of the time ratio comes from L writing longer answers, not from L being slower per token

## best case

- s_stepwise_time: 4.087
- l_only_time: 33.659
- speedup_if_s_writes_everything: 8.235
- l_reads_question_once_s: -0.190
- time_floor_with_l_check: 4.087
- max_speedup_with_l_check: 8.235
