#!/usr/bin/env bash
# Stage 3 (PREREG v3 section 8.7 step 4): the seed-0 main runs of S2, S4, R2, S4d, R2d at the selected
# configurations, V at 1000/1500/2000 (dmax 8), the probe at 0/1000/2000 for S2/S4/R2 (step 0 copied from A0's),
# then mechanics.json and selection.json. About 27.7 GPU-h; packing: GPU a: R2d; GPU b: R2 then S4; GPU c: S2 then S4d.
# Usage: bash vispec/drafter_rl/scripts/stage3.sh [0,1,2]     Resume-safe.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
parse_gpus "${1:-0,1,2}"
check_idle
SCR=$RUNS/screen
need "$CODE_HASH" "$SCR/selection.json" "$RUNS/probe_a0.json" "$RUNS/replay/A0_v_batched/trace/index.jsonl" "$RUNS/cost_projection.json"
CONSTRUCT_FLAG=$(cat "$RUNS/construct_flag.txt" 2>/dev/null || true)
MAX_ROOTS_FLAG=$(cat "$RUNS/max_roots_flag.txt" 2>/dev/null || true)   # "--max-roots 32 --entry-chunk 64" under the memory fallback (every tree arm; HANDOFF section 2)
STEPS=$(jq_py "$RUNS/cost_projection.json" "d['steps_to_use']['main']")
WARMUP=100; [ "$STEPS" = 1500 ] && WARMUP=75
LR=$(jq_py "$SCR/selection.json" "d['screening']['S2']['selected_lr']")
LAM_S4=$(jq_py "$SCR/selection.json" "d['screening']['S4']['selected_lam']")
LAM_R2=$(jq_py "$SCR/selection.json" "d['screening']['R2']['selected_lam']")
BETA=$(jq_py "$SCR/selection.json" "d['beta']")
log "main runs: LR $LR, lambda S4 $LAM_S4, R2 $LAM_R2, beta $BETA, steps $STEPS, construction '${CONSTRUCT_FLAG}'"
MAIN=$RUNS/main
VS="1000,1500,2000"; PS="0,1000,2000"
if [ "$STEPS" = 1500 ]; then VS="750,1125,1500"; PS="0,750,1500"; fi
COMMON=(--lr "$LR" --beta "$BETA" --seed 0 --steps "$STEPS" --warmup "$WARMUP" --v-steps "$VS" --checkpoint "$A0" --base-model-path "$BASE"
        --features "$FEAT/train" --manifest "$MAN/train.json" --v-features "$FEAT/v" --v-manifest "$MAN/v.json" --a0-v-replay "$RUNS/replay/A0_v_batched"
        --device cuda:0 $CONSTRUCT_FLAG $MAX_ROOTS_FLAG)
PROBE=(--probe-manifest "$MAN/probe.json" --a0-probe "$RUNS/probe_a0.json" --probe-steps "$PS")
run() {  # run <gpu> <arm> <extra...>
  local g=$1 arm=$2; shift 2
  [ -f "$MAIN/$arm/summary.json" ] && return 0
  on_gpu "$g" "main_$arm" $PY -m vispec.drafter_rl.train --arm "$arm" --out "$MAIN/$arm" "${COMMON[@]}" "$@"
}
ga=${GPU_ARR[0]}; gb=${GPU_ARR[1 % NG]}; gc=${GPU_ARR[2 % NG]}
( run "$ga" R2d --lam "$LAM_R2" --probe-steps "" ) & pa=$!
( run "$gb" R2 --lam "$LAM_R2" "${PROBE[@]}"; run "$gb" S4 --lam "$LAM_S4" "${PROBE[@]}" ) & pb=$!
( run "$gc" S2 "${PROBE[@]}"; run "$gc" S4d --lam "$LAM_S4" --probe-steps "" ) & pc=$!
wait $pa $pb $pc
# ---- the mechanics check input and selection.json (section 8.3, section 5 rule 2-3)
$NICE $PY -m vispec.drafter_rl.assemble_gate_inputs mechanics --run "S2=$MAIN/S2" --run "S4=$MAIN/S4" --run "R2=$MAIN/R2" --a0 "$RUNS/probe_a0.json" \
    --out "$RUNS/mechanics.json" | tee -a "$LOGDIR/launcher.log"
$NICE $PY -m vispec.drafter_rl.assemble_gate_inputs selection --beta "$BETA" \
    --screening "S2:lr3e-6=$SCR/S2_lr3e-6" --screening "S2:lr1e-5=$SCR/S2_lr1e-5" --screening "S4:lam0.5=$SCR/S4_lam0.5" --screening "S4:lam2=$SCR/S4_lam2" \
    --screening "R2:lam0.5=$SCR/R2_lam0.5" --screening "R2:lam2=$SCR/R2_lam2" \
    --main "S2=$MAIN/S2" --main "S4=$MAIN/S4" --main "R2=$MAIN/R2" --main "S4d=$MAIN/S4d" --main "R2d=$MAIN/R2d" --out "$RUNS/selection.json" | tee -a "$LOGDIR/launcher.log"
log "stage 3 finished: X* $(jq_py "$RUNS/selection.json" "d['x_star']"), XD* $(jq_py "$RUNS/selection.json" "d['xd_star']"); B may be opened (stage4.sh)"
