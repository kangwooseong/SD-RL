#!/bin/bash
# README.md "실험 시작 전 체크리스트" steps 0-3 with the upstream benchmark scripts.
#
#   bash checklist.sh --gpus 0,1,2 --run-name main                  # stages 0,1,2,3
#   bash checklist.sh --gpus 0,1,2 --run-name main --stages 2,3     # resume from a stage
#   bash checklist.sh --gpus 0 --datasets coco_caption --run-name smoke --limit 2
#
# One dataset per GPU, and every run of a dataset stays on that GPU (step 0: same GPU,
# nothing else on it). A stage starts only after the gate of the previous stage passed
# (checklist/report.py; pass and warn continue, fail stops). Finished runs are kept and an
# interrupted run is redone from scratch, so the same command resumes a stopped checklist.
#
#   stage 0  ViSpec default and Target alone, T=0, three repeats each (noise)
#   stage 1  the same two at T=1, once; T=0 numbers come from stage 0 (reproduction)
#   stage 2  (a) import commit, (b) current tree, (c) VISPEC_RL_POLICY=fixed, three
#            repeats each in rotating order (hooks)
#   stage 3  VISPEC_RL_POLICY=fixed + VISPEC_RL_PROFILE (time breakdown)
#
# The Target-only runs stop after MAX_NEW + 1 tokens like ViSpec does (upstream decodes up
# to 2048 tokens without EOS, past the 4096-position KV cache for long TextVQA prompts).
#
# Results: vispec_data/checklist/<run-name>/{summary.md,gate_stage*.json,<dataset>/<run>/,logs/}
# The whole script is one function so that editing this file cannot change a running checklist.

main() {
  set -u
  cd "$(dirname "$(readlink -f "$0")")" || exit 70
  local ROOT=$PWD
  local PY=$ROOT/.venv/bin/python

  local GPUS="0,1,2" DATASETS="coco_caption,sqa,textvqa" STAGES="0,1,2,3" RUN_NAME="main" LIMIT=0
  local BASE="llava-hf/llava-v1.6-vicuna-7b-hf" SPEC="JLKang/ViSpec-llava-v1.6-vicuna-7b-hf"
  local DATA="$ROOT/vispec_data/bench_data"
  local ORIG_COMMIT="5ca6ad3a48daac544f1e4781951717fd20dfab8c"  # Import ViSpec (KangJialiang/ViSpec@49a33ff)
  local MAX_NEW=512  # specgenerate's default max_new_tokens in the upstream scripts
  local ARGV="$*"

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --gpus) GPUS="$2"; shift 2 ;;
      --datasets) DATASETS="$2"; shift 2 ;;
      --stages) STAGES="$2"; shift 2 ;;
      --run-name) RUN_NAME="$2"; shift 2 ;;
      --limit) LIMIT="$2"; shift 2 ;;
      --base-model-path) BASE="$2"; shift 2 ;;
      --spec-model-path) SPEC="$2"; shift 2 ;;
      --data-root) DATA="$(readlink -f "$2")"; shift 2 ;;
      *) echo "Unknown option: $1"; return 64 ;;
    esac
  done

  RUN=$ROOT/vispec_data/checklist/$RUN_NAME
  local ORIG=$RUN/src_orig
  mkdir -p "$RUN/logs" "$RUN/code"
  local GPU_LIST DS_LIST STAGE_LIST
  IFS=, read -ra GPU_LIST <<< "$GPUS"
  IFS=, read -ra DS_LIST <<< "$DATASETS"
  IFS=, read -ra STAGE_LIST <<< "$STAGES"
  if (( ${#GPU_LIST[@]} < ${#DS_LIST[@]} )); then
    echo "need one GPU per dataset: ${#DS_LIST[@]} datasets, ${#GPU_LIST[@]} GPUs"; return 64
  fi
  EXPECTED=100
  local SMOKE=""
  if (( LIMIT > 0 )); then EXPECTED=$LIMIT; SMOKE="--smoke"; fi

  # never time on, or contend for, a GPU that already runs something
  local i used
  for i in "${!DS_LIST[@]}"; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${GPU_LIST[$i]}")
    if (( used > 1500 )); then echo "GPU ${GPU_LIST[$i]} has ${used} MiB in use; pick an idle GPU"; return 65; fi
  done
  nvidia-smi --query-gpu=index,name,driver_version,memory.total,ecc.mode.current --format=csv > "$RUN/gpu.csv"

  # provenance of this invocation
  local stamp
  stamp=$(date -u +%Y%m%dT%H%M%SZ)
  mkdir -p "$RUN/code/$stamp"
  cp "$ROOT/checklist.sh" "$ROOT/checklist/run_upstream.py" "$ROOT/checklist/report.py" "$RUN/code/$stamp/"
  git -C "$ROOT" rev-parse HEAD > "$RUN/code/$stamp/git_head.txt"
  git -C "$ROOT" status --short > "$RUN/code/$stamp/git_status.txt"
  git -C "$ROOT" diff > "$RUN/code/$stamp/git_diff.patch"
  echo "$0 $ARGV" > "$RUN/code/$stamp/args.txt"

  if [[ ! -f $ORIG/vispec/model/spec_model_ours.py ]]; then
    mkdir -p "$ORIG"
    git -C "$ROOT" archive "$ORIG_COMMIT" | tar -x -C "$ORIG" || { echo "cannot export $ORIG_COMMIT"; return 66; }
  fi

  log() { echo "[$(date -u +%H:%M:%S)] $*"; }

  extra_args() {  # dataset-specific arguments of the upstream scripts (exp.sh / baseline.sh)
    case "$1" in
      sqa) echo "--test_split=test --test_number=-1 --shot_number=0 --prompt_format=QCM-ALE" ;;
      textvqa) echo "--data-folder=$DATA/textvqa/" ;;
    esac
  }

  # run_one <gpu> <dataset> <label> <spec|baseline> <temperature> <orig|branch> <none|fixed|profile>
  run_one() {
    local gpu=$1 ds=$2 label=$3 script=$4 temp=$5 code=$6 policy=$7
    local out=$RUN/$ds/$label logf=$RUN/logs/$ds.$label.log code_root=$ROOT code_label="working tree"
    if [[ $code == orig ]]; then code_root=$ORIG; code_label=$ORIG_COMMIT; fi
    if [[ -f $out/run_meta.json ]] && (( $(cat "$out"/*.jsonl 2>/dev/null | wc -l) == EXPECTED )); then
      log "$ds $label: already complete"; return 0
    fi
    rm -rf "$out"; mkdir -p "$out"
    local env_policy=(env -u VISPEC_RL_POLICY -u VISPEC_RL_PROFILE -u VISPEC_RL_DEPTH_MODE -u VISPEC_RL_SIZE_MODE)
    [[ $policy == fixed ]] && env_policy+=(VISPEC_RL_POLICY=fixed)
    [[ $policy == profile ]] && env_policy+=(VISPEC_RL_POLICY=fixed "VISPEC_RL_PROFILE=$out/profile_vispec.json")
    local args=(--base-model-path "$BASE" --spec-model-path "$SPEC" --model-id test --bench-name "$out/" --temperature "$temp")
    [[ $script == spec ]] && args+=(--num-q 2 --top-k 8 --use-ours=True --depth 3 --total-token 30)
    # shellcheck disable=SC2046
    args+=($(extra_args "$ds"))
    local opts=()
    (( LIMIT > 0 )) && opts+=(--limit "$LIMIT")
    [[ $script == baseline ]] && opts+=(--baseline-max-steps $((MAX_NEW + 1)))
    log "$ds $label: start (gpu $gpu)"
    CUDA_VISIBLE_DEVICES=$gpu HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
      "${env_policy[@]}" "$PY" "$ROOT/checklist/run_upstream.py" --code-root "$code_root" --code-label "$code_label" \
      --data-root "$DATA" --dataset "$ds" --script "$script" "${opts[@]}" -- "${args[@]}" > "$logf" 2>&1
    local rc=$?
    if (( rc != 0 )); then log "$ds $label: FAILED (exit $rc, see $logf)"; return $rc; fi
    log "$ds $label: done"
  }

  # all runs of one stage for one dataset, sequentially on its GPU
  stage_runs() {
    local stage=$1 ds=$2 gpu=$3 i c
    case "$stage" in
      0) for i in 1 2 3; do
           run_one "$gpu" "$ds" "s0_vispec_r$i" spec 0 branch none || return 1
           run_one "$gpu" "$ds" "s0_baseline_r$i" baseline 0 branch none || return 1
         done ;;
      1) run_one "$gpu" "$ds" s1_vispec_t1 spec 1 branch none || return 1
         run_one "$gpu" "$ds" s1_baseline_t1 baseline 1 branch none || return 1 ;;
      2) local order=("orig branch fixed" "branch fixed orig" "fixed orig branch")
         for i in 1 2 3; do
           for c in ${order[$((i - 1))]}; do
             case "$c" in
               orig) run_one "$gpu" "$ds" "s2_orig_r$i" spec 0 orig none || return 1 ;;
               branch) run_one "$gpu" "$ds" "s2_branch_r$i" spec 0 branch none || return 1 ;;
               fixed) run_one "$gpu" "$ds" "s2_fixed_r$i" spec 0 branch fixed || return 1 ;;
             esac
           done
         done ;;
      3) run_one "$gpu" "$ds" s3_profile spec 0 branch profile || return 1 ;;
      *) echo "unknown stage $stage"; return 64 ;;
    esac
  }

  local stage pids pid failed rc
  for stage in "${STAGE_LIST[@]}"; do
    log "stage $stage: start"
    pids=()
    for i in "${!DS_LIST[@]}"; do
      stage_runs "$stage" "${DS_LIST[$i]}" "${GPU_LIST[$i]}" &
      pids+=($!)
    done
    failed=0
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    if (( failed )); then log "stage $stage: a run failed; stopping"; echo "run_failed" > "$RUN/STOPPED_stage$stage"; return 2; fi
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$PY" "$ROOT/checklist/report.py" --run-root "$RUN" --gate "$stage" \
      --datasets "$DATASETS" --expected "$EXPECTED" $SMOKE
    rc=$?
    if (( rc != 0 )); then
      log "stage $stage: gate did not pass (exit $rc); stopping. See $RUN/summary.md"
      echo "gate_exit_$rc" > "$RUN/STOPPED_stage$stage"
      return 1
    fi
    rm -f "$RUN/STOPPED_stage$stage"
    log "stage $stage: gate passed"
  done
  log "all requested stages finished: $RUN/summary.md"
  touch "$RUN/FINISHED"
}

main "$@"; exit $?
