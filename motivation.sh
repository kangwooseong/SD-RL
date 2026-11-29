#!/bin/bash
# Motivation experiments with plain ViSpec (no RL policy): one dataset per GPU.
#
#   bash motivation.sh                                  # GPUs 6,7,8,9 <- coco_caption,sqa,textvqa,docvqa
#   bash motivation.sh --gpus 6,7 --datasets coco_caption,docvqa
#   bash motivation.sh --run-name smoke --num-samples 3 --depths 1,3,5 --sizes 20,40 --profile-passes 2
#   bash motivation.sh --stages trace                   # only one stage (sweep | profile | trace)
#
# Options not listed below are passed on to `python -m vispec.motivation.run`
# (see its --help: --num-samples, --depths, --sizes, --aa-repeats, --dmax, ...).
#
# Per GPU and dataset: sweep and profile run first, in one process that has the GPU to
# itself (they measure time). The trace stage measures nothing, so it then runs as
# --trace-shards processes sharing that GPU. Data must exist already:
#   python -m vispec.motivation.prepare_data --models
# Every stage resumes from its output files, so a killed run can simply be started again.
set -uo pipefail
cd "$(dirname "$0")"

gpus="6,7,8,9"
datasets="coco_caption,sqa,textvqa,docvqa"
run_name="main"
stages="sweep,profile,trace"
trace_shards=2
extra=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpus) gpus="$2"; shift 2 ;;
    --datasets) datasets="$2"; shift 2 ;;
    --run-name) run_name="$2"; shift 2 ;;
    --stages) stages="$2"; shift 2 ;;
    --trace-shards) trace_shards="$2"; shift 2 ;;
    -h|--help) sed -n '2,17p' "$0"; exit 0 ;;
    *) extra+=("$1"); shift ;;
  esac
done

PY="${PYTHON:-.venv/bin/python}"
if ! "$PY" -c "import torch, setproctitle" 2>/dev/null; then
  echo "error: $PY cannot import torch/setproctitle (pip install -r requirements.txt, or set PYTHON=...)" >&2
  exit 1
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export TOKENIZERS_PARALLELISM=false
unset VISPEC_RL_POLICY VISPEC_RL_PROFILE VISPEC_RL_DEPTH_MODE VISPEC_RL_SIZE_MODE

IFS=',' read -r -a gpu_list <<< "$gpus"
IFS=',' read -r -a ds_list <<< "$datasets"
out="vispec_data/motivation/${run_name}"
mkdir -p "$out/logs"

# never start on a GPU that somebody is using
for gpu in "${gpu_list[@]}"; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$gpu" | tr -d ' ')
  procs=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$gpu" | grep -c . || true)
  if [[ -z "$used" ]]; then
    echo "error: GPU $gpu not found" >&2; exit 1
  fi
  if [[ "$procs" -gt 0 || "$used" -gt 1000 ]]; then
    echo "error: GPU $gpu is in use (${used} MiB, ${procs} process(es)); choose other --gpus" >&2
    exit 1
  fi
done

timed=""
for s in ${stages//,/ }; do
  [[ "$s" == "trace" ]] || timed="${timed:+$timed,}$s"
done
has_trace=0
[[ ",$stages," == *",trace,"* ]] && has_trace=1

run_gpu() {  # run_gpu <gpu> <dataset>...   datasets of one GPU run one after another
  local gpu="$1"; shift
  local ds s status=0
  for ds in "$@"; do
    if [[ -n "$timed" ]]; then
      CUDA_VISIBLE_DEVICES="$gpu" "$PY" -m vispec.motivation.run --dataset "$ds" --run-name "$run_name" \
        --stages "$timed" ${extra[@]+"${extra[@]}"} >> "$out/logs/${ds}.gpu${gpu}.log" 2>&1
      if [[ $? -ne 0 ]]; then
        echo "[motivation] FAILED: $ds ($timed) on GPU $gpu, see $out/logs/${ds}.gpu${gpu}.log" >&2
        status=1
        continue
      fi
    fi
    if [[ "$has_trace" -eq 1 ]]; then
      local pids=()
      for ((s = 0; s < trace_shards; s++)); do
        CUDA_VISIBLE_DEVICES="$gpu" "$PY" -m vispec.motivation.run --dataset "$ds" --run-name "$run_name" \
          --stages trace --num-shards "$trace_shards" --shard "$s" --allow-busy-gpu ${extra[@]+"${extra[@]}"} \
          >> "$out/logs/${ds}.gpu${gpu}.trace${s}.log" 2>&1 &
        pids+=($!)
      done
      for s in "${pids[@]}"; do
        wait "$s" || { echo "[motivation] FAILED: $ds (trace) on GPU $gpu, see $out/logs/" >&2; status=1; }
      done
    fi
    echo "[motivation] done: $ds on GPU $gpu"
  done
  return $status
}

echo "[motivation] run=$run_name stages=$stages gpus=${gpu_list[*]} datasets=${ds_list[*]}"
echo "[motivation] logs: $out/logs/   (process title: JSH)"
jobs_pids=()
for i in "${!gpu_list[@]}"; do
  mine=()
  for j in "${!ds_list[@]}"; do
    (( j % ${#gpu_list[@]} == i )) && mine+=("${ds_list[$j]}")
  done
  [[ ${#mine[@]} -eq 0 ]] && continue
  echo "[motivation] GPU ${gpu_list[$i]} <- ${mine[*]}"
  run_gpu "${gpu_list[$i]}" "${mine[@]}" &
  jobs_pids+=($!)
done

status=0
for pid in "${jobs_pids[@]}"; do
  wait "$pid" || status=1
done
echo "[motivation] finished (status $status). Next:"
echo "  $PY -m vispec.motivation.report --run-root $out"
exit $status
