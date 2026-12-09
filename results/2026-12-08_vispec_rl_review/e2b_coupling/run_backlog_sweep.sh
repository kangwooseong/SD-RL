#!/bin/bash
# S sweep for the accumulating backlog variant (1 CPU process, nice 10, 2 threads, no GPU).
cd /ceph_data/jsh030809/SD-RL
OUT=results/2026-12-08_vispec_rl_review/e2b_coupling
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
nice -n 10 .venv/bin/python $OUT/sweep_s.py backlog $OUT/s_sweep_backlog.json > $OUT/logs/sweep_backlog.log 2>&1
echo BACKLOG_SWEEP_DONE
