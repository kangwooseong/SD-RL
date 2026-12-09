#!/usr/bin/env bash
# Addendum A1 launcher: 2 reward variants x 8 seeds x 1000 updates, CPU only, <= 8 concurrent processes.
set -euo pipefail
ROOT=/ceph_data/jsh030809/SD-RL
OUT=$ROOT/results/2026-12-08_vispec_rl_review/e1_coldstart
cd "$ROOT"
mkdir -p "$OUT/runs_u1000" "$OUT/logs_u1000"
jobs=()
for kind in oracle gain; do
  for seed in 0 1 2 3 4 5 6 7; do
    jobs+=("$kind $seed")
  done
done
printf '%s\n' "${jobs[@]}" | xargs -P 8 -L 1 bash -c '
  kind=$0; seed=$1
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 nice -n 10 \
    '"$ROOT"'/.venv/bin/python -B '"$OUT"'/code/train_cold.py --kind $kind --seed $seed --updates 1000 --val-every 10 \
    --out '"$OUT"'/runs_u1000/${kind}_s${seed}.json > '"$OUT"'/logs_u1000/${kind}_s${seed}.log 2>&1
  echo "done $kind $seed rc=$?"
'
