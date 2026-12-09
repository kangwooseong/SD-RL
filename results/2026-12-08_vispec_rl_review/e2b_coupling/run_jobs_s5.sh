#!/bin/bash
# Intermediate (non-degenerate) hidden setting lam = 5: 12 PPO jobs at most 6 concurrent, then its evaluation
# and the additive_ver S sweep (2 processes). CPU only, nice 10, 2 threads per process.
cd /ceph_data/jsh030809/SD-RL
OUT=results/2026-12-08_vispec_rl_review/e2b_coupling
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
cat $OUT/jobs_s5.txt | xargs -P 6 -L 1 bash -c 'nice -n 10 .venv/bin/python '$OUT'/train_ppo.py $0 $1 $2 $3 $4 $5 $6 '$OUT'/$7 > '$OUT'/logs/$(basename $7 .json).log 2>&1'
nice -n 10 .venv/bin/python $OUT/evaluate.py hidden_S5 hidden 1 5 $OUT/eval_hidden_S5.json > $OUT/logs/eval_hidden_S5.log 2>&1 &
nice -n 10 .venv/bin/python $OUT/sweep_s.py additive_ver $OUT/s_sweep_additive_ver.json > $OUT/logs/sweep_additive_ver.log 2>&1 &
wait
echo S5_DONE
