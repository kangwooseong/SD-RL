#!/bin/bash
# Run one command on GPU 4 only, for the 2026-12-08 ViSpec review experiments.
#
#   gpu4_run.sh shared    <command> [args...]   # no timing (traces, smoke tests): may overlap other shared jobs
#   gpu4_run.sh exclusive <command> [args...]   # timing runs: waits until every other job is done, then runs alone
#
# Refuses to start if GPU 4 holds a process that was not started through this wrapper
# (another user's job, or the user's own step-RL job spilling onto GPU 4).
set -u
MODE=${1:?usage: gpu4_run.sh shared|exclusive <command> [args...]}; shift
case "$MODE" in shared|exclusive) ;; *) echo "[gpu4_run] mode must be shared or exclusive" >&2; exit 2;; esac
DIR=/ceph_data/jsh030809/SD-RL/results/2026-12-08_vispec_rl_review
LOCK=$DIR/.gpu4.lock
UUID=GPU-579763b3-9861-dc85-5826-a3cead259151   # physical GPU index 4 on this node

gpu4_pids() {
  nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | awk -F', ' -v u="$UUID" '$2==u{print $1}'
}
started_by_wrapper() {  # true if the process or one of its ancestors is a gpu4_run.sh invocation
  local p=$1 i
  for i in $(seq 1 30); do
    [ -r "/proc/$p/cmdline" ] || return 1
    tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | grep -q 'gpu4_run\.sh' && return 0
    p=$(awk '{print $4}' "/proc/$p/stat" 2>/dev/null)
    [ -z "$p" ] || [ "$p" -le 1 ] && return 1
  done
  return 1
}
not_ours() {
  # setproctitle("JSH") overwrites /proc/<pid>/environ, so the GPU4_REVIEW marker alone is not
  # reliable; a process also counts as ours when a gpu4_run.sh invocation is among its ancestors.
  local p
  for p in $(gpu4_pids); do
    if tr '\0' '\n' < "/proc/$p/environ" 2>/dev/null | grep -qx 'GPU4_REVIEW=1'; then continue; fi
    started_by_wrapper "$p" && continue
    echo "$p"
  done
}

bad=$(not_ours)
if [ -n "$bad" ]; then
  echo "[gpu4_run] GPU 4 has processes not started by gpu4_run ($bad); refusing to start" >&2
  exit 3
fi

export CUDA_VISIBLE_DEVICES=4 GPU4_REVIEW=1 SPT_NOENV=1
exec 9>>"$LOCK"
if [ "$MODE" = exclusive ]; then
  flock -x 9
  for _ in $(seq 1 120); do [ -z "$(gpu4_pids)" ] && break; sleep 10; done
  if [ -n "$(gpu4_pids)" ]; then
    echo "[gpu4_run] GPU 4 still busy after 20 min under the exclusive lock: $(gpu4_pids | tr '\n' ' ')" >&2
    exit 4
  fi
else
  flock -s 9
fi
bad=$(not_ours)
if [ -n "$bad" ]; then
  echo "[gpu4_run] GPU 4 has processes not started by gpu4_run ($bad); refusing to start" >&2
  exit 3
fi

echo "[gpu4_run] $(date -u +%FT%TZ) mode=$MODE load=$(cut -d' ' -f1 /proc/loadavg) start: $*" >&2
"$@"
rc=$?
echo "[gpu4_run] $(date -u +%FT%TZ) mode=$MODE load=$(cut -d' ' -f1 /proc/loadavg) end rc=$rc: $*" >&2
exit $rc
