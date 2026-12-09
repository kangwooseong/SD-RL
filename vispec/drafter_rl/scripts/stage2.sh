#!/usr/bin/env bash
# Stage 2 (PREREG v3 section 5): screening, 6 trials in the registered order. About 6.1 GPU-h, 3 h on 3 GPUs.
#   1. S2 at LR 3e-6 and 1e-5 (parallel) -> S2's LR (tie rule 0.3 %, smaller LR).
#   2. The first R2 trial (lambda 0.5) runs 100 steps -> beta fallback decided (advantage share < 15 % -> beta 1.0
#      for every tree arm; the trial restarts at beta 1.0); then it resumes to 500 steps.
#   3. R2's second trial (lambda 2) and S4's two trials (lambda 0.5, 2) in parallel.
#   4. selection of the configurations -> $RUNS/screen/selection.json (also the flat flags and the beta readout).
# Usage: bash vispec/drafter_rl/scripts/stage2.sh [0,1,2]     Resume-safe (train.py resumes from ckpt/last).
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
parse_gpus "${1:-0,1,2}"
check_idle
need "$CODE_HASH" "$RUNS/replay/A0_v_batched/trace/index.jsonl" "$RUNS/cost_projection.json"
CONSTRUCT_FLAG=$(cat "$RUNS/construct_flag.txt" 2>/dev/null || true)
MAX_ROOTS_FLAG=$(cat "$RUNS/max_roots_flag.txt" 2>/dev/null || true)   # "--max-roots 32 --entry-chunk 64" under the memory fallback (every tree arm; HANDOFF section 2)
STEPS=$(jq_py "$RUNS/cost_projection.json" "d['steps_to_use']['screening']")
WARMUP=25; [ "$STEPS" = 375 ] && WARMUP=19
g0=${GPU_ARR[0]}; g1=${GPU_ARR[1 % NG]}; g2=${GPU_ARR[2 % NG]}
SCR=$RUNS/screen
COMMON=(--seed 0 --screening --steps "$STEPS" --warmup "$WARMUP" --checkpoint "$A0" --base-model-path "$BASE" --features "$FEAT/train" --manifest "$MAN/train.json"
        --v-features "$FEAT/v" --v-manifest "$MAN/v.json" --a0-v-replay "$RUNS/replay/A0_v_batched" --device cuda:0 $CONSTRUCT_FLAG $MAX_ROOTS_FLAG)
trial() {  # trial <gpu> <arm> <label> <extra args...>
  local g=$1 arm=$2 label=$3; shift 3
  [ -f "$SCR/${arm}_$label/summary.json" ] && return 0
  on_gpu "$g" "screen_${arm}_$label" $PY -m vispec.drafter_rl.train --arm "$arm" --trial "$label" --out "$SCR/${arm}_$label" "${COMMON[@]}" "$@"
}
# ---- 1. S2
trial "$g0" S2 lr3e-6 --lr 3e-6 & p1=$!
trial "$g1" S2 lr1e-5 --lr 1e-5 & p2=$!
wait $p1 $p2
$NICE $PY -m vispec.drafter_rl.assemble_gate_inputs selection --screening "S2:lr3e-6=$SCR/S2_lr3e-6" --screening "S2:lr1e-5=$SCR/S2_lr1e-5" --out "$SCR/selection_s2.json"
LR=$(jq_py "$SCR/selection_s2.json" "d['screening']['S2']['selected_lr']")
log "S2 LR selected: $LR ($(jq_py "$SCR/selection_s2.json" "d['screening']['S2']['rule']"))"
# ---- 2. the first R2 trial: 100 steps, the beta check
BETA=0.5
if [ ! -f "$SCR/beta.json" ]; then
  [ -f "$SCR/R2_lam0.5/ckpt/last/state.json" ] || on_gpu "$g0" "screen_R2_lam0.5" $PY -m vispec.drafter_rl.train --arm R2 --trial lam0.5 --lr "$LR" --lam 0.5 --beta 0.5 \
      --out "$SCR/R2_lam0.5" "${COMMON[@]}" --stop-at-step 100
  SHARE=$(jq_py "$SCR/R2_lam0.5/ckpt/last/state.json" "d['advantage_share_first_100']")
  TRIG=$($PY -I -c "import sys; s=sys.argv[1]; print(1 if s!='None' and float(s)<0.15 else 0)" "$SHARE")
  if [ "$TRIG" = 1 ]; then BETA=1.0; mv "$SCR/R2_lam0.5" "$SCR/R2_lam0.5_beta0.5_abandoned"; fi
  echo "{\"advantage_share_first_100\": $([ "$SHARE" = None ] && echo null || echo "$SHARE"), \"triggered\": $TRIG, \"beta\": $BETA, \"rule\": \"v3 section 5: < 15 % over the first 100 steps of the first R2 trial -> beta 1.0 for R2, S4, R2d, S4d\"}" > "$SCR/beta.json"
fi
BETA=$(jq_py "$SCR/beta.json" "d['beta']")
log "beta = $BETA ($(cat "$SCR/beta.json"))"
# ---- 3. R2 (resumes to 500 steps) and S4
trial "$g0" R2 lam0.5 --lr "$LR" --lam 0.5 --beta "$BETA" & p1=$!
trial "$g1" R2 lam2 --lr "$LR" --lam 2.0 --beta "$BETA" & p2=$!
trial "$g2" S4 lam0.5 --lr "$LR" --lam 0.5 --beta "$BETA" & p3=$!
wait $p1 $p2 $p3
trial "$g0" S4 lam2 --lr "$LR" --lam 2.0 --beta "$BETA"
# ---- 4. selection
$NICE $PY -m vispec.drafter_rl.assemble_gate_inputs selection --beta "$BETA" \
    --screening "S2:lr3e-6=$SCR/S2_lr3e-6" --screening "S2:lr1e-5=$SCR/S2_lr1e-5" \
    --screening "S4:lam0.5=$SCR/S4_lam0.5" --screening "S4:lam2=$SCR/S4_lam2" \
    --screening "R2:lam0.5=$SCR/R2_lam0.5" --screening "R2:lam2=$SCR/R2_lam2" --out "$SCR/selection.json" | tee -a "$LOGDIR/launcher.log"
log "stage 2 finished: $(jq_py "$SCR/selection.json" "{a: (v['selected'], v['selected_lr'], v['selected_lam'], v.get('flat_flag')) for a,v in d['screening'].items()}")"
