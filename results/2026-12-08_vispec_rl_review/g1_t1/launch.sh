#!/bin/bash
# G1 (T = 1) GPU chain on GPU 4: full T = 1 trace (shared) -> T = 1 / T = 0 cycle profile (exclusive).
#
#   nohup setsid bash results/2026-12-08_vispec_rl_review/g1_t1/launch.sh > results/2026-12-08_vispec_rl_review/g1_t1/logs/launch.log 2>&1 &
#
# Both stages resume from their output files (rerun the same command after a kill).
# Stop: kill -- -$(cat results/2026-12-08_vispec_rl_review/g1_t1/logs/launch.pgid)
set -u
cd /ceph_data/jsh030809/SD-RL || exit 1
R=results/2026-12-08_vispec_rl_review
G=$R/g1_t1
OUT=vispec_data/review_20261208/g1_t1/main
LOG=$G/logs
TRACE_STOP=${TRACE_STOP:-2026-12-09T00:30}     # no new trace prompt after this (UTC)
PROFILE_STOP=${PROFILE_STOP:-2026-12-09T02:40} # no new profile prompt after this (UTC)
mkdir -p "$LOG"
echo $$ > "$LOG/launch.pgid"   # setsid: the shell is the process-group leader
ENVV=(env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false)

echo "[launch] $(date -u +%FT%TZ) trace start (stop-at $TRACE_STOP)"
"$R/gpu4_run.sh" shared "${ENVV[@]}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  .venv/bin/python "$G/run_t1.py" --stage trace --out-root "$OUT" --stop-at "$TRACE_STOP" \
  >> "$LOG/trace_main.log" 2>&1
rc=$?
echo "[launch] $(date -u +%FT%TZ) trace rc=$rc"

echo "[launch] $(date -u +%FT%TZ) profile start (exclusive; stop-at $PROFILE_STOP)"
"$R/gpu4_run.sh" exclusive "${ENVV[@]}" \
  .venv/bin/python "$G/run_t1.py" --stage profile --out-root "$OUT" --profile-prompts 10 --profile-passes 5 \
  --stop-at "$PROFILE_STOP" >> "$LOG/profile_main.log" 2>&1
rc2=$?
echo "[launch] $(date -u +%FT%TZ) profile rc=$rc2"
echo "trace_rc=$rc profile_rc=$rc2 $(date -u +%FT%TZ)" > "$LOG/FINISHED"
