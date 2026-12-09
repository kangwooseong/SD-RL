#!/bin/bash
# Backlog variant: 24 PPO jobs (at most 6 concurrent), then the two evaluations. CPU only, nice 10, 2 threads.
cd /ceph_data/jsh030809/SD-RL
OUT=results/2026-12-08_vispec_rl_review/e2b_coupling
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
cat $OUT/jobs_backlog.txt | xargs -P 6 -L 1 bash -c 'nice -n 10 .venv/bin/python '$OUT'/train_ppo.py $0 $1 $2 $3 $4 $5 $6 '$OUT'/$7 > '$OUT'/logs/$(basename $7 .json).log 2>&1'
nice -n 10 .venv/bin/python $OUT/evaluate.py backlog_S10 backlog 1 6.1743 $OUT/eval_backlog_S10.json > $OUT/logs/eval_backlog_S10.log 2>&1 &
nice -n 10 .venv/bin/python $OUT/evaluate.py backlog_S20 backlog 1 12.168 $OUT/eval_backlog_S20.json > $OUT/logs/eval_backlog_S20.log 2>&1 &
wait
echo BACKLOG_DONE
