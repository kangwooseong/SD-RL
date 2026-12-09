#!/bin/bash
# G2 live evaluation (T = 0): ViSpec default 3x30 vs 11-25 confidence rule vs Raptor, 4 x 100 bench prompts.
#
#   nohup setsid bash results/2026-12-08_vispec_rl_review/g2_raptor/launch_live.sh \
#       > results/2026-12-08_vispec_rl_review/g2_raptor/logs/live_t0.log 2>&1 &
#
# Why the waiting logic: gpu4_run.sh decides "started by gpu4_run" from GPU4_REVIEW=1 in
# /proc/<pid>/environ, but every Python entrypoint here calls setproctitle("JSH"), which overwrites
# that memory. So any running review job looks foreign and a new gpu4_run.sh call is refused
# (rc 3) instead of waiting, in shared and exclusive mode alike. To avoid both failing and knocking
# out the G1 chain (trace -> profile, launched 14:05 UTC, no retries), this launcher:
#   1. waits until the G1 chain is over (g1_t1/logs/FINISHED, or its process group is gone; if the
#      chain was never launched, until $NO_G1_FALLBACK; never beyond $G1_WAIT_LIMIT);
#   2. waits until GPU 4 has no compute process, then calls gpu4_run.sh exclusive;
#   3. on a wrapper refusal (rc 3 / 4) goes back to 2; other failures are retried twice
#      (eval_live.py resumes from rows.jsonl).
# eval_live.py starts no new prompt after $DEADLINE, so GPU work ends before 03:00 UTC.
# Stop: kill -- -$(cat results/2026-12-08_vispec_rl_review/g2_raptor/live_t0.pgid)
set -u
cd /ceph_data/jsh030809/SD-RL || exit 1
R=results/2026-12-08_vispec_rl_review
G=$R/g2_raptor
G1L=$R/g1_t1/logs
OUT=vispec_data/review_20261208/g2_raptor/live_t0
NO_G1_FALLBACK=${NO_G1_FALLBACK:-2026-12-08T17:00:00}
G1_WAIT_LIMIT=${G1_WAIT_LIMIT:-2026-12-09T00:45:00}
DEADLINE=${DEADLINE:-2026-12-09T02:45:00}
UUID=GPU-579763b3-9861-dc85-5826-a3cead259151   # physical GPU 4 (as in gpu4_run.sh)

ts() { date -u +%s; }
t_of() { date -u -d "$1" +%s; }
log() { echo "[launch_live] $(date -u +%FT%TZ) $*"; }
gpu4_busy() {
  nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | awk -F', ' -v u="$UUID" '$2==u' | grep -q .
}
g1_done() {
  [ -e "$G1L/FINISHED" ] && return 0
  if [ -e "$G1L/launch.pgid" ]; then
    kill -0 -- "-$(cat "$G1L/launch.pgid")" 2>/dev/null || return 0   # chain no longer running
    return 1
  fi
  [ "$(ts)" -ge "$(t_of "$NO_G1_FALLBACK")" ]                        # never launched
}

echo $$ > "$G/live_t0.pgid"   # setsid: this shell leads the process group
log "pgid $$; waiting for the G1 chain (FINISHED or pgid gone; never-launched fallback $NO_G1_FALLBACK; limit $G1_WAIT_LIMIT)"
while ! g1_done && [ "$(ts)" -lt "$(t_of "$G1_WAIT_LIMIT")" ]; do sleep 30; done
log "stopped waiting for G1: FINISHED=[$( [ -e "$G1L/FINISHED" ] && cat "$G1L/FINISHED")]"

rc=1
other_failures=0
while [ "$(ts)" -lt "$(t_of "$DEADLINE")" ]; do
  while gpu4_busy && [ "$(ts)" -lt "$(t_of "$DEADLINE")" ]; do sleep 15; done
  [ "$(ts)" -ge "$(t_of "$DEADLINE")" ] && break
  log "GPU 4 idle; requesting exclusive mode (load $(cut -d' ' -f1-3 /proc/loadavg))"
  "$R/gpu4_run.sh" exclusive env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
    .venv/bin/python "$G/code/eval_live.py" --out-dir "$OUT" --raptor-config "$G/raptor_config_live.json" \
    --per-dataset 100 --warmup 2 --cpu-threads 4 --deadline-utc "$DEADLINE"
  rc=$?
  log "eval rc=$rc (load $(cut -d' ' -f1-3 /proc/loadavg))"
  case "$rc" in
    0) break ;;
    3|4) sleep 60 ;;
    *) other_failures=$((other_failures + 1)); [ "$other_failures" -gt 2 ] && break; sleep 60 ;;
  esac
done
echo "rc=$rc $(date -u +%FT%TZ)" > "$G/logs/live_t0.FINISHED"
log "finished rc=$rc"
