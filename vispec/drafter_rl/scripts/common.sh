#!/usr/bin/env bash
# Shared settings of the drafter-RL gate launchers (PREREG_v3_reduced.md section 8.7 / section 11; HANDOFF.md).
# Sourced by stage1.sh .. stage4.sh and freeze.sh. GPUs: only the ids given on the command line (default 0,1,2;
# never 3-6); every python GPU entrypoint refuses a GPU that another process uses. CPU: 4 threads, nice -n 10.
set -euo pipefail
ROOT=/ceph_data/jsh030809/SD-RL
cd "$ROOT"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
PY=.venv/bin/python
NICE="nice -n 10"
A0=JLKang/ViSpec-llava-v1.6-vicuna-7b-hf
BASE=llava-hf/llava-v1.6-vicuna-7b-hf
DRL=vispec_data/drafter_rl
DATA=$DRL/data
FEAT=$DATA/features
MAN=$DATA/manifests
GEN=$DATA/gen
RUNS=${RUNS:-$DRL/runs}
LOGDIR=$RUNS/logs
SETS=(coco_caption sqa textvqa docvqa)
TRACES=vispec_data/motivation/main          # A0's recorded motivation traces (B trajectories, G0.3 reference)
CONFIG_DRAFT=$DRL/gate_config.draft.json
CONFIG=$DRL/gate_config.json                 # written by freeze.sh
PREREG=$DRL/PREREG.md                        # written by freeze.sh
CODE_HASH=$DRL/CODE_HASH.txt                 # written by freeze.sh
mkdir -p "$RUNS" "$LOGDIR"

log() { echo "[$(basename "${BASH_SOURCE[1]}" .sh) $(date -u +%FT%TZ)] $*" | tee -a "$LOGDIR/launcher.log"; }

parse_gpus() {  # parse_gpus "0,1,2" -> GPU_ARR, NG
  IFS=',' read -r -a GPU_ARR <<< "${1:-0,1,2}"
  NG=${#GPU_ARR[@]}
  # 2026-12-02: any GPU of this node may be used when it is idle at launch (check_idle + the entrypoints' own
  # guards). PREREG v3 section 11's "GPUs 0-2 only" dates from 11-30, when GPUs 3-6 ran another user's jobs;
  # the change is logged in PREREG section 15 at the freeze. Stage 0 ran on GPUs 3-6.
  for g in "${GPU_ARR[@]}"; do
    case "$g" in 0|1|2|3|4|5|6) ;; *) log "GPU $g is not a GPU of this node: refused"; exit 2;; esac
  done
}

check_idle() {  # every GPU of GPU_ARR must be idle (no process, <= 1 GiB used)
  for g in "${GPU_ARR[@]}"; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g")
    procs=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$g" | wc -l)
    if [ "$used" -gt 1024 ] || [ "$procs" -gt 0 ]; then log "GPU $g busy (used ${used} MiB, ${procs} procs): abort"; exit 2; fi
  done
}

on_gpu() {  # on_gpu <gpu id> <log name> <command...>   (one process per GPU; the entrypoint re-checks idleness)
  local g=$1 name=$2; shift 2
  log "GPU $g: $name"
  CUDA_VISIBLE_DEVICES=$g $NICE "$@" >> "$LOGDIR/$name.log" 2>&1
}

jq_py() {  # jq_py <json file> <python expression over d>
  $PY -I -c "import json,sys; d=json.load(open(sys.argv[1])); print($2)" "$1"
}

need() { for f in "$@"; do [ -e "$f" ] || { log "missing: $f"; exit 2; }; done; }
