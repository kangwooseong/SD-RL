#!/bin/bash
# Evaluations (5 settings) + one extra S sweep: 6 concurrent CPU processes (nice 10, 2 threads each, no GPU).
cd /ceph_data/jsh030809/SD-RL
OUT=results/2026-12-08_vispec_rl_review/e2b_coupling
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
nice -n 10 .venv/bin/python $OUT/evaluate.py real real 1 0 $OUT/eval_real.json > $OUT/logs/eval_real.log 2>&1 &
nice -n 10 .venv/bin/python $OUT/evaluate.py additive_S10 additive 1 15.0488 $OUT/eval_additive_S10.json > $OUT/logs/eval_additive_S10.log 2>&1 &
nice -n 10 .venv/bin/python $OUT/evaluate.py additive_S20 additive 1 27.3242 $OUT/eval_additive_S20.json > $OUT/logs/eval_additive_S20.log 2>&1 &
nice -n 10 .venv/bin/python $OUT/evaluate.py hidden_S10 hidden 1 10.6738 $OUT/eval_hidden_S10.json > $OUT/logs/eval_hidden_S10.log 2>&1 &
nice -n 10 .venv/bin/python $OUT/evaluate.py hidden_S20 hidden 1 18.7988 $OUT/eval_hidden_S20.json > $OUT/logs/eval_hidden_S20.log 2>&1 &
nice -n 10 .venv/bin/python $OUT/sweep_s.py hidden_ver $OUT/s_sweep_hidden_ver.json > $OUT/logs/sweep_hidden_ver.log 2>&1 &
wait
echo EVAL_DONE
