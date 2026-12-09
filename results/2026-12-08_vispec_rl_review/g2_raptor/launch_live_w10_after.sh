#!/bin/bash
# Follow-up arm suggested by the G2 verifier: Raptor with w_max=10 (the paper allows wider trees than
# the width-8 traces), same constants, paired with default and rule on 4 x 50 prompts, GPU 5 alone.
# Waits until the main GPU-5 run has written logs/live_t0.FINISHED, then runs.
# Stop: kill -- -$(cat results/2026-12-08_vispec_rl_review/g2_raptor/live_t0_w10.pgid)
set -u
cd /ceph_data/jsh030809/SD-RL || exit 1
G=results/2026-12-08_vispec_rl_review/g2_raptor
OUT=vispec_data/review_20261208/g2_raptor/live_t0_w10
DEADLINE=${DEADLINE:-2026-12-09T02:45:00}
UUID5=GPU-aa48e106-0d76-3cd8-3756-05279c0833c4
log() { echo "[launch_w10] $(date -u +%FT%TZ) $*"; }
gpu5_pids() { nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | awk -F', ' -v u="$UUID5" '$2==u{print $1}'; }
echo $$ > "$G/live_t0_w10.pgid"
log "waiting for the main GPU-5 run (logs/live_t0.FINISHED)"
until [ -e "$G/logs/live_t0.FINISHED" ]; do sleep 30; done
for _ in $(seq 1 60); do [ -z "$(gpu5_pids)" ] && break; sleep 10; done
if [ -n "$(gpu5_pids)" ]; then log "GPU 5 not idle ($(gpu5_pids | tr '\n' ' ')); not starting"; exit 3; fi
( while true; do
    echo "$(date -u +%FT%TZ) load=$(cut -d' ' -f1 /proc/loadavg) gpu5_procs=[$(nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader | awk -F', ' -v u="$UUID5" '$2==u{printf "%s:%s ", $1, $3}')]"
    sleep 60
  done ) >> "$G/logs/gpu5_monitor_w10.log" 2>&1 &
MON=$!; trap 'kill $MON 2>/dev/null' EXIT
log "start (load $(cut -d' ' -f1-3 /proc/loadavg))"
CUDA_VISIBLE_DEVICES=5 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  .venv/bin/python "$G/code/eval_live.py" --out-dir "$OUT" --raptor-config "$G/raptor_config_live_w10.json" \
  --per-dataset 50 --warmup 2 --cpu-threads 4 --deadline-utc "$DEADLINE"
rc=$?
log "eval rc=$rc"
echo "rc=$rc gpu=5 $(date -u +%FT%TZ)" > "$G/logs/live_t0_w10.FINISHED"
