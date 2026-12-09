#!/bin/bash
# 깊이 정책의 상태에 target 의 hidden state 를 넣는 실험 (2026-12-09). 저장소 루트에 두고 실행합니다.
#
#   bash hidden_rl.sh smoke --gpus 4            [GPU 한 장, 약 5분] 문항 3개로 trace 가 hidden state 를 남기는지 확인
#   bash hidden_rl.sh trace --gpus 4,5,6,7      [GPU] hidden state 를 담은 trace 를 새로 뜸 (데이터셋 넷을 GPU 에 나눠 실행)
#   bash hidden_rl.sh train                     [CPU, 몇 분] 신호 점검 + PPO 학습 + 시뮬레이션 비교 -> RESULT.md
#
# 옵션 (기본값)
#   --gpus 4,5,6,7          trace 에 쓸 GPU. 다른 실험이 쓰는 GPU 는 넣지 않습니다 (사용 중이면 시작하지 않음)
#   --datasets coco_caption,sqa,textvqa,docvqa
#   --run-name hidden       trace 가 저장되는 곳: vispec_data/motivation/<run-name>
#   --trace-shards 2        GPU 한 장을 나눠 쓰는 trace 프로세스 수
#   --dmax 6                기록할 트리 깊이 (정책이 쓰는 최대 깊이가 6)
#   --profile-root vispec_data/motivation/main    비용 모델을 맞출 cycles.jsonl 이 있는 기존 실행
#   --splits results/2026-11-25_oracle_rl/splits.json   이전 실험과 같은 학습/검증/테스트 문항
#   --out vispec_data/rl/hidden_ppo
#   --pca 64                hidden state 를 줄일 차원
#   그 밖의 옵션은 trace 에서는 vispec.rl.hidden_trace 로, train 에서는 vispec.rl.hidden_ppo 로 넘어갑니다.
#
# trace 는 끊겨도 다시 실행하면 이어서 돕니다. 기존 trace(vispec_data/motivation/main)는 건드리지 않습니다.
# 결과의 속도는 모두 trace 와 비용 모델로 계산한 시뮬레이션 값입니다.
set -uo pipefail
cd "$(dirname "$0")"

cmd="${1:-help}"; [[ $# -gt 0 ]] && shift
gpus="4,5,6,7"
datasets="coco_caption,sqa,textvqa,docvqa"
run_name="hidden"
trace_shards=2
dmax=6
profile_root="vispec_data/motivation/main"
splits="results/2026-11-25_oracle_rl/splits.json"
out="vispec_data/rl/hidden_ppo"
pca=64
extra=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpus) gpus="$2"; shift 2 ;;
    --datasets) datasets="$2"; shift 2 ;;
    --run-name) run_name="$2"; shift 2 ;;
    --trace-shards) trace_shards="$2"; shift 2 ;;
    --dmax) dmax="$2"; shift 2 ;;
    --profile-root) profile_root="$2"; shift 2 ;;
    --splits) splits="$2"; shift 2 ;;
    --out) out="$2"; shift 2 ;;
    --pca) pca="$2"; shift 2 ;;
    *) extra+=("$1"); shift ;;
  esac
done

PY="${PYTHON:-.venv/bin/python}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export TOKENIZERS_PARALLELISM=false
unset VISPEC_RL_POLICY VISPEC_RL_PROFILE VISPEC_RL_DEPTH_MODE VISPEC_RL_SIZE_MODE
IFS=',' read -r -a gpu_list <<< "$gpus"
IFS=',' read -r -a ds_list <<< "$datasets"

need_torch() {
  if ! "$PY" -c "import torch, setproctitle" 2>/dev/null; then
    echo "[hidden] 오류: $PY 에서 torch/setproctitle 을 불러올 수 없습니다 (PYTHON=... 으로 지정)." >&2; exit 1
  fi
}

need_free_gpus() {  # 누가 쓰고 있는 GPU 에서는 시작하지 않습니다
  local gpu used procs
  for gpu in "${gpu_list[@]}"; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$gpu" | tr -d ' ')
    procs=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$gpu" | grep -c . || true)
    if [[ -z "$used" ]]; then echo "[hidden] 오류: GPU $gpu 를 찾을 수 없습니다." >&2; exit 1; fi
    if [[ "$procs" -gt 0 || "$used" -gt 1000 ]]; then
      echo "[hidden] 오류: GPU $gpu 는 사용 중입니다 (${used} MiB, 프로세스 ${procs}개). --gpus 로 다른 GPU 를 고르세요." >&2
      exit 1
    fi
  done
}

trace_gpu() {  # trace_gpu <gpu> <run-name> <dataset>...   한 GPU 의 데이터셋을 차례로
  local gpu="$1" name="$2"; shift 2
  local ds s pid status=0 logs="vispec_data/motivation/${name}/logs"
  mkdir -p "$logs"
  for ds in "$@"; do
    local pids=()
    for ((s = 0; s < trace_shards; s++)); do
      CUDA_VISIBLE_DEVICES="$gpu" "$PY" -m vispec.rl.hidden_trace --dataset "$ds" --run-name "$name" \
        --stages trace --dmax "$dmax" --num-shards "$trace_shards" --shard "$s" --allow-busy-gpu \
        ${extra[@]+"${extra[@]}"} >> "$logs/${ds}.gpu${gpu}.trace${s}.log" 2>&1 &
      pids+=($!)
    done
    for pid in "${pids[@]}"; do
      wait "$pid" || { echo "[hidden] 실패: $ds (trace, GPU $gpu). 로그: $logs/${ds}.gpu${gpu}.trace*.log" >&2; status=1; }
    done
    [[ $status -eq 0 ]] && echo "[hidden] 완료: $ds (GPU $gpu)"
  done
  return $status
}

run_trace() {  # run_trace <run-name>
  local name="$1" i j status=0 jobs=() mine pid
  echo "[hidden] trace: run=$name gpus=${gpu_list[*]} datasets=${ds_list[*]} dmax=$dmax (GPU 당 프로세스 $trace_shards 개)"
  echo "[hidden] 로그: vispec_data/motivation/${name}/logs/"
  for i in "${!gpu_list[@]}"; do
    mine=()
    for j in "${!ds_list[@]}"; do
      (( j % ${#gpu_list[@]} == i )) && mine+=("${ds_list[$j]}")
    done
    [[ ${#mine[@]} -eq 0 ]] && continue
    echo "[hidden] GPU ${gpu_list[$i]} <- ${mine[*]}"
    trace_gpu "${gpu_list[$i]}" "$name" "${mine[@]}" &
    jobs+=($!)
  done
  for pid in "${jobs[@]}"; do wait "$pid" || status=1; done
  return $status
}

check_traces() {  # check_traces <run-name>: 모든 trace 파일에 hidden 이 있고 트리 수와 맞는지
  "$PY" - "vispec_data/motivation/$1" "$datasets" <<'PYEOF'
import glob, os, sys
import numpy as np
root, datasets = sys.argv[1], sys.argv[2].split(",")
bad = total = 0
for ds in datasets:
    files = sorted(f for f in glob.glob(os.path.join(root, ds, "trace", "*.npz")) if not f.endswith(".tmp.npz"))
    dims, positions = set(), 0
    for path in files:
        with np.load(path) as z:
            ok = "hidden" in z.files and z["hidden"].ndim == 2 and z["hidden"].shape[0] == z["roots"].shape[0] \
                and bool(np.isfinite(z["hidden"].astype(np.float32)).all())
            if ok:
                dims.add(int(z["hidden"].shape[1])); positions += int(z["hidden"].shape[0])
        bad += not ok
    total += len(files)
    print("[hidden] %-14s trace 파일 %d개, 위치 %d개, hidden state 차원 %s" % (ds, len(files), positions, sorted(dims) or "-"))
if total == 0 or bad:
    sys.exit("[hidden] 오류: trace 파일이 없거나 hidden state 가 잘못된 파일이 %d개 있습니다." % bad)
print("[hidden] 확인: 모든 trace 파일에 hidden state 가 트리 수만큼 들어 있습니다.")
PYEOF
}

case "$cmd" in
smoke)
  need_torch; gpu_list=("${gpu_list[0]}"); ds_list=("${ds_list[0]}"); datasets="${ds_list[0]}"; trace_shards=1
  need_free_gpus
  extra+=(--num-samples 3)
  run_trace "${run_name}_smoke" || { echo "[hidden] smoke 실패. 로그를 확인하세요." >&2; exit 1; }
  check_traces "${run_name}_smoke" || exit 1
  echo "[hidden] smoke 통과. 다음: bash hidden_rl.sh trace --gpus <GPU 목록>"
  ;;
trace)
  need_torch; need_free_gpus
  run_trace "$run_name"; status=$?
  [[ $status -eq 0 ]] || { echo "[hidden] trace 가 일부 실패했습니다. 같은 명령을 다시 주면 이어서 돕니다." >&2; exit 1; }
  check_traces "$run_name" || exit 1
  echo "[hidden] trace 완료. 다음: bash hidden_rl.sh train"
  ;;
train)
  [[ -e "$splits" ]] || { echo "[hidden] 오류: 분할 파일이 없습니다: $splits" >&2
    echo "         결과 브랜치에 있습니다: git show origin/steprl-v2-results-2026-12-08:results/2026-11-25_oracle_rl/splits.json > splits.json  (그리고 --splits splits.json)" >&2; exit 1; }
  for ds in "${ds_list[@]}"; do
    [[ -e "$profile_root/$ds/cycles.jsonl" ]] || { echo "[hidden] 오류: $profile_root/$ds/cycles.jsonl 이 없습니다 (--profile-root 로 profile 단계를 돌린 실행을 지정)." >&2; exit 1; }
  done
  check_traces "$run_name" || exit 1
  mkdir -p "$out"
  "$PY" -m vispec.rl.hidden_ppo --run-root "vispec_data/motivation/$run_name" --profile-root "$profile_root" \
    --splits "$splits" --out "$out" --pca "$pca" ${extra[@]+"${extra[@]}"} 2>&1 | tee "$out/train.log"
  status=${PIPESTATUS[0]}
  [[ $status -eq 0 ]] || { echo "[hidden] train 실패 (종료 코드 $status). 로그: $out/train.log" >&2; exit "$status"; }
  echo "[hidden] 결과: $out/RESULT.md"
  ;;
*)
  sed -n '2,20p' "$0"
  ;;
esac
