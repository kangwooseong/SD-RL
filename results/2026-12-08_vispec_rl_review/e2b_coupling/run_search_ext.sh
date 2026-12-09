#!/bin/bash
# Wider depth-slope rule grid for the backlog settings (2 CPU processes, nice 10, 2 threads, no GPU).
cd /ceph_data/jsh030809/SD-RL
OUT=results/2026-12-08_vispec_rl_review/e2b_coupling
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
nice -n 10 .venv/bin/python $OUT/policy_search.py backlog_S10 backlog 1 6.1743 $OUT/search_ext_backlog_S10.json ext > $OUT/logs/search_ext_backlog_S10.log 2>&1 &
nice -n 10 .venv/bin/python $OUT/policy_search.py backlog_S20 backlog 1 12.168 $OUT/search_ext_backlog_S20.json ext > $OUT/logs/search_ext_backlog_S20.log 2>&1 &
wait
echo SEARCH_EXT_DONE
