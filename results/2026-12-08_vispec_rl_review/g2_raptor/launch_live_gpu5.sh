#!/bin/bash
# G2 live evaluation (T = 0) moved from GPU 4 to GPU 5 on 2026-12-08 ~14:30 UTC, because GPUs 5-6 became
# idle while GPU 4 is busy with the G1 T=1 chain. Same evaluator, arguments and output directory as
# launch_live.sh (eval_live.py resumes from rows.jsonl).
# GPU 5 must be used by this job alone: a monitor logs every compute process on GPU 5 once a minute
# to logs/gpu5_monitor.log so any contamination of the timing can be detected afterwards.
#
#   nohup setsid bash results/2026-12-08_vispec_rl_review/g2_raptor/launch_live_gpu5.sh \
#       > results/2026-12-08_vispec_rl_review/g2_raptor/logs/live_t0_gpu5.log 2>&1 &
# Stop: kill -- -$(cat results/2026-12-08_vispec_rl_review/g2_raptor/live_t0_gpu5.pgid)
set -u
cd /ceph_data/jsh030809/SD-RL || exit 1
R=results/2026-12-08_vispec_rl_review
G=$R/g2_raptor
OUT=vispec_data/review_20261208/g2_raptor/live_t0
DEADLINE=${DEADLINE:-2026-12-09T02:45:00}
UUID5=GPU-aa48e106-0d76-3cd8-3756-05279c0833c4   # physical GPU 5
log() { echo "[launch_live_gpu5] $(date -u +%FT%TZ) $*"; }
gpu5_pids() { nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | awk -F', ' -v u="$UUID5" '$2==u{print $1}'; }

echo $$ > "$G/live_t0_gpu5.pgid"
if [ -n "$(gpu5_pids)" ]; then
  log "GPU 5 is not idle ($(gpu5_pids | tr '\n' ' ')); refusing to start a timed run"
  exit 3
fi

( while true; do
    echo "$(date -u +%FT%TZ) load=$(cut -d' ' -f1 /proc/loadavg) gpu5_procs=[$(nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader | awk -F', ' -v u="$UUID5" '$2==u{printf "%s:%s ", $1, $3}')]"
    sleep 60
  done ) >> "$G/logs/gpu5_monitor.log" 2>&1 &
MON=$!
trap 'kill $MON 2>/dev/null' EXIT

log "start on GPU 5 (load $(cut -d' ' -f1-3 /proc/loadavg))"
CUDA_VISIBLE_DEVICES=5 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  .venv/bin/python "$G/code/eval_live.py" --out-dir "$OUT" --raptor-config "$G/raptor_config_live.json" \
  --per-dataset 100 --warmup 2 --cpu-threads 4 --deadline-utc "$DEADLINE"
rc=$?
log "eval rc=$rc (load $(cut -d' ' -f1-3 /proc/loadavg))"
echo "rc=$rc gpu=5 $(date -u +%FT%TZ)" > "$G/logs/live_t0.FINISHED"
