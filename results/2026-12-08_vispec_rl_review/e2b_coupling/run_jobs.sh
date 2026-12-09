#!/bin/bash
# Runs PPO jobs from jobs.txt, at most 6 concurrent CPU processes (nice 10, 2 threads each, no GPU).
cd /ceph_data/jsh030809/SD-RL
OUT=results/2026-12-08_vispec_rl_review/e2b_coupling
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
cat $OUT/jobs.txt | xargs -P 6 -L 1 bash -c 'nice -n 10 .venv/bin/python '$OUT'/train_ppo.py $0 $1 $2 $3 $4 $5 $6 '$OUT'/$7 > '$OUT'/logs/$(basename $7 .json).log 2>&1'
echo ALL_DONE
