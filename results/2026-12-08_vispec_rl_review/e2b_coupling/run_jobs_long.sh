#!/bin/bash
# Longer cold-start PPO (1000 updates) on the backlog settings: 12 jobs, at most 4 concurrent here
# (2 other E2b processes may be running; total stays <= 6). CPU only, nice 10, 2 threads.
cd /ceph_data/jsh030809/SD-RL
OUT=results/2026-12-08_vispec_rl_review/e2b_coupling
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
cat $OUT/jobs_long.txt | xargs -P 4 -L 1 bash -c 'nice -n 10 .venv/bin/python '$OUT'/train_ppo.py $0 $1 $2 $3 $4 $5 $6 '$OUT'/$7 > '$OUT'/logs/$(basename $7 .json).log 2>&1'
echo LONG_DONE
