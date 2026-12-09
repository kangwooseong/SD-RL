#!/bin/bash
# Run lossy-acceptance jobs (direction B kill test) one after another on one GPU.
#
#   bash lossy.sh <run-name> <gpu> <job> [<job> ...]
#
# job:  sweep:<set>[:<k>of<n>][:<num_samples>]    timed configs (vispec.lossy.run --stage sweep); configs
#                                                 from vispec_data/lossy/<run>/sweep_configs.<set>.txt, else
#                                                 sweep_configs.txt; run.py waits before every prompt until
#                                                 no other process uses the GPU
#       census:<set>[:<k>of<n>][:<num>][:B<d>x<t>]  forced single swaps at budget d x t (default 3x30)
#       oracle:<set>[:<k>of<n>][:<num>][:B<d>x<t>]  cumulative oracle at budget d x t
#                                               (census/oracle: add :polite to wait before every prompt
#                                               until no other process uses the GPU)
#       extract:<set>                           DocVQA/TextVQA short-answer cache (vispec.lossy.extract)
#       waitidle                                wait until nothing else uses the GPU
# A failed job is logged and the next one starts. Logs: vispec_data/lossy/<run>/logs/.
# Every job resumes where it stopped, so re-running the same command is safe.
#
# Example (detached):
#   setsid nohup bash lossy.sh kt 0 sweep:sqa_lea_dev:0of2 oracle:sqa_lea_dev:0of2:200:B7x50 > /dev/null 2>&1 &
# The body is one function, so editing this file cannot affect a running queue.
set -u
main() {
  local RUN=$1 GPU=$2
  shift 2
  cd "$(dirname "$0")" || exit 1
  local ROOT=vispec_data/lossy/$RUN
  local LOGS=$ROOT/logs
  mkdir -p "$LOGS"
  local PY=.venv/bin/python
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 CUDA_VISIBLE_DEVICES=$GPU
  log() { echo "[$(date -u '+%F %T')] [gpu$GPU] $*" >> "$LOGS/queue_gpu$GPU.log"; }
  gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU"; }

  local job stage set f3 f4 f5 f shard n budget name cmd configs
  for job in "$@"; do
    IFS=: read -r stage set f3 f4 f5 <<< "$job"
    shard=(); n=(); budget=()
    for f in "${f3:-}" "${f4:-}" "${f5:-}"; do
      if [[ $f =~ ^([0-9]+)of([0-9]+)$ ]]; then shard=(--num-shards "${BASH_REMATCH[2]}" --shard "${BASH_REMATCH[1]}")
      elif [[ $f =~ ^B([0-9]+)x([0-9]+)$ ]]; then budget=(--depth "${BASH_REMATCH[1]}" --total-token "${BASH_REMATCH[2]}")
      elif [[ $f =~ ^[0-9]+$ ]]; then n=(--num-samples "$f")
      elif [[ $f == polite ]]; then budget+=(--polite); fi
    done
    name=$(echo "$job" | tr ':' '_')
    case $stage in
      waitidle) log "waiting for an idle GPU"; until [ "$(gpu_used)" -lt 1500 ]; do sleep 60; done; continue ;;
      sweep)
        configs=$ROOT/sweep_configs.$set.txt
        [ -f "$configs" ] || configs=$ROOT/sweep_configs.txt
        [ -f "$configs" ] || { log "$job: no sweep_configs file, skipped"; continue; }
        until [ "$(gpu_used)" -lt 1500 ]; do sleep 60; done
        cmd=($PY -m vispec.lossy.run --set "$set" --stage sweep --run-name "$RUN" "${n[@]}" "${shard[@]}" --configs "$(cat "$configs")") ;;
      census|oracle)
        cmd=($PY -m vispec.lossy.run --set "$set" --stage "$stage" --run-name "$RUN" "${n[@]}" "${shard[@]}" "${budget[@]}" --allow-busy-gpu) ;;
      extract) cmd=($PY -m vispec.lossy.extract --run-name "$RUN" --set "$set" --allow-busy-gpu) ;;
      *) log "$job: unknown stage, skipped"; continue ;;
    esac
    log "start $job"
    if "${cmd[@]}" > "$LOGS/$name.log" 2>&1 < /dev/null; then log "done $job"; else log "FAILED $job (exit $?, see $LOGS/$name.log)"; fi
  done
  log "queue finished"
}
main "$@"
exit $?
