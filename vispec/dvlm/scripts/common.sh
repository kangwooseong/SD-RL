#!/usr/bin/env bash
# Shared helpers of the dVLM kill-test launchers (PREREG_draft.md section 9). Sourced, never executed.
#   parse_gpus "4,5,6"     -> GPUS array; refuses GPUs 0-3 (another user's) and any GPU that is not idle
#                            (a compute process or > 1024 MiB used); default 4,5,6
#   plan GPU JOB            append a job to that GPU's list; a JOB is an argument string for
#                            `python -m vispec.dvlm.run` ("--stage b0 --set sqa")
#   spread "ARGS" SET...    plan every set sharded over all GPUs (shard k/n on the k-th GPU)
#   launch                  one background queue per GPU running its planned jobs one after another (so never
#                            two processes on one GPU), then clears the plan
#   wait_queues             waits for every queue; non-zero if any job failed
#   cpu CMD...              a CPU step (nice 10, 4 threads)
#   require_frozen          stage 1-3: PREREG.md, gate_config.json, CODE_HASH.txt exist and the code hash matches
# Environment: CUDA_VISIBLE_DEVICES is set per job to its GPU (CUDA_DEVICE_ORDER=PCI_BUS_ID); OMP/MKL/OPENBLAS threads 4; nice -n 10;
# HF offline. Logs: vispec_data/dvlm/logs/<stage>/<gpu>.log ; the launcher's process group id in
# vispec_data/dvlm/logs/<stage>.pgid (stop everything: kill -- -$(cat vispec_data/dvlm/logs/<stage>.pgid)).
set -euo pipefail
SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPTS/../../.." && pwd)"
DVLM="$REPO/vispec_data/dvlm"
PY="$DVLM/venv/bin/python"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID  # CUDA numbers GPUs as nvidia-smi does (the idle guard's numbering)
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
cd "$REPO"
STAGE="${STAGE:-adhoc}"
LOGDIR="$DVLM/logs/$STAGE"
mkdir -p "$LOGDIR"
QPIDS=()

say() { echo "[$(date -u +%H:%M:%S) $STAGE] $*" | tee -a "$LOGDIR/launcher.log"; }

gpu_idle() {  # 0 when GPU $1 has no compute process and <= 1024 MiB used
  local g="$1" mem uuid n
  mem=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ') || return 1
  uuid=$(nvidia-smi -i "$g" --query-gpu=uuid --format=csv,noheader | tr -d ' ') || return 1
  n=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | tr -d ' ' | grep -c "^${uuid}$" || true)
  [[ "$n" == "0" && "$mem" -le 1024 ]]
}

parse_gpus() {
  local spec="${1:-4,5,6}" g
  IFS=',' read -r -a GPUS <<< "$spec"
  for g in "${GPUS[@]}"; do
    [[ "$g" =~ ^[0-9]+$ ]] || { say "bad GPU id '$g'"; exit 2; }
    if (( g <= 3 )); then say "GPU $g refused: GPUs 0-3 belong to another user"; exit 2; fi
    gpu_idle "$g" || { say "GPU $g is not idle (process or > 1 GB used); refusing"; exit 2; }
  done
  ps -o pgid= $$ | tr -d ' ' > "$DVLM/logs/$STAGE.pgid"
  say "GPUs ${GPUS[*]} idle; launcher pgid $(cat "$DVLM/logs/$STAGE.pgid")"
}

cpu() { say "cpu: $*"; nice -n 10 "$PY" "$@" >> "$LOGDIR/cpu.log" 2>&1; }

declare -A PLAN=()
plan() { PLAN[$1]+="|$2"; }
spread() {  # spread "ARGS" SET...: each set sharded over every GPU (shard k/n on the k-th GPU), sets in the given
            # order (balances the queues; rows are per prompt and resume reads every shard file, so results do not
            # depend on the sharding; orchestrator change before the freeze, IMPLEMENTATION_NOTES S10)
  local args="$1" n=${#GPUS[@]} k s; shift
  for s in "$@"; do
    for k in "${!GPUS[@]}"; do plan "${GPUS[$k]}" "$args --set $s --shard $k/$n"; done
  done
}
launch() {
  local g jobs
  for g in "${!PLAN[@]}"; do
    IFS='|' read -r -a jobs <<< "${PLAN[$g]#|}"
    queue "$g" "${jobs[@]}"
  done
  PLAN=()
}

queue() {  # queue GPU JOB... (use plan/launch: one queue per GPU)
  local g="$1"; shift
  (
    for job in "$@"; do
      say "GPU $g: $job"
      # shellcheck disable=SC2086
      CUDA_VISIBLE_DEVICES="$g" nice -n 10 "$PY" -m vispec.dvlm.run --gpu "$g" $job >> "$LOGDIR/gpu$g.log" 2>&1 \
        || { say "GPU $g FAILED: $job (see $LOGDIR/gpu$g.log)"; exit 1; }
    done
    say "GPU $g queue done"
  ) &
  QPIDS+=("$!")
}

wait_queues() {
  local rc=0 p
  for p in "${QPIDS[@]}"; do wait "$p" || rc=1; done
  QPIDS=()
  return $rc
}

code_hash() {  # sha256 over the kill-test code (sorted file list)
  (cd "$REPO" && find vispec/dvlm tests/dvlm -name '*.py' -o -name '*.sh' | grep -v __pycache__ | sort | xargs sha256sum) \
    | sha256sum | cut -d' ' -f1
}

require_frozen() {
  for f in "$DVLM/PREREG.md" "$DVLM/gate_config.json" "$DVLM/CODE_HASH.txt"; do
    [[ -f "$f" ]] || { say "$f missing: run vispec/dvlm/scripts/freeze.sh first"; exit 2; }
  done
  local want have
  want=$(grep '^combined ' "$DVLM/CODE_HASH.txt" | cut -d' ' -f2)
  have=$(code_hash)
  if [[ "$want" != "$have" && "${ALLOW_CODE_CHANGE:-0}" != "1" ]]; then
    say "code changed since the freeze (CODE_HASH.txt $want, now $have); refusing (ALLOW_CODE_CHANGE=1 to override, log it in PREREG.md section 12)"
    exit 2
  fi
}
