#!/usr/bin/env bash
# Stage 4 (PREREG v3 section 8.7 step 5): B replays of the five final checkpoints (sequential fp16, dmax 8), G0.5
# for every final checkpoint (sequential V replay vs the run's batched one), live A0 / S4 / R2 at 3x30 and 5x40,
# eval_tau, gate. About 4.6 GPU-h + 0.4 for the G0.5 replays. Opens B only when selection.json exists.
# Usage: bash vispec/drafter_rl/scripts/stage4.sh [0,1,2]     Resume-safe.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
parse_gpus "${1:-0,1,2}"
check_idle
MAIN=$RUNS/main
need "$CODE_HASH" "$RUNS/selection.json" "$RUNS/mechanics.json" "$RUNS/g013.json" "$RUNS/tests.json" "$RUNS/canary_a0.json"
for arm in S2 S4 R2 S4d R2d; do need "$MAIN/$arm/ckpt/final/model.safetensors"; done
ARMS=(S2 S4 R2 S4d R2d)
# ---- B replays (sequential fp16, dmax 8): 20 (arm, set) jobs over the GPUs, and the sequential V replay per arm (G0.5)
jobs_list=()
for arm in "${ARMS[@]}"; do
  for s in "${SETS[@]}"; do jobs_list+=("$arm:$s"); done
  jobs_list+=("$arm:v")
done
i=0
for job in "${jobs_list[@]}"; do
  arm=${job%%:*}; s=${job##*:}; g=${GPU_ARR[$((i % NG))]}; i=$((i + 1))
  if [ "$s" = v ]; then out=$RUNS/replay/${arm}_v_seq; feat=$FEAT/v; else out=$RUNS/replay/$arm/$s; feat=$FEAT/bench_$s; fi
  [ -f "$out/trace/index.jsonl" ] && [ "$(jq_py "$out/meta.0of1.json" "'finished' in d")" = True ] && continue
  # No --canary-ref here: canary_a0.json is A0's fp16 logits hash, a trained checkpoint has its own. G0.12 for the
  # trained checkpoints is the consistency check below (every job of an arm must record the same canary).
  on_gpu "$g" "replay_${arm}_$s" $PY -m vispec.drafter_rl.replay run --checkpoint "$MAIN/$arm/ckpt/final" --base-model-path "$BASE" --features "$feat" \
      --out-dir "$out" --device cuda:0 --dmax 8 --max-new-tokens 512 &
  if [ $((i % NG)) -eq 0 ]; then wait; fi
done
wait
log "B replays and G0.5 V replays done"
# ---- G0.12 for the trained checkpoints: the five replay jobs of an arm (4 sets + V) ran in separate processes and
# must agree on the fp16 drafter canary; the common value is stored for the live runs (--canary-ref).
for arm in "${ARMS[@]}"; do
  $PY -I - "$arm" "$RUNS" "${SETS[@]}" <<'PYEOF'
import json, sys
arm, runs, sets = sys.argv[1], sys.argv[2], sys.argv[3:]
metas = [f"{runs}/replay/{arm}/{s}/meta.0of1.json" for s in sets] + [f"{runs}/replay/{arm}_v_seq/meta.0of1.json"]
vals = {}
for p in metas:
    m = json.load(open(p))
    if "finished" not in m:
        raise SystemExit(f"{p}: replay not finished")
    vals[p] = (m["canary"], m["fingerprint"])
canaries = {v[0] for v in vals.values()}; fps = {v[1] for v in vals.values()}
if len(canaries) != 1 or len(fps) != 1:
    raise SystemExit(f"G0.12/{arm}: canaries {canaries} fingerprints {fps} differ across jobs: {vals}")
json.dump({"arm": arm, "drafter_canary_fp16": canaries.pop(), "fingerprint_fp16": fps.pop(), "jobs": list(vals)}, open(f"{runs}/canary_{arm}.json", "w"), indent=1)
print(f"G0.12 {arm}: 5 jobs agree")
PYEOF
done | tee -a "$LOGDIR/launcher.log"
# ---- live T=0 (A0, S4, R2 at 3x30 and 5x40; 7x50 reported only is NOT run by default): one process per GPU
i=0
for arm in A0 S4 R2; do
  g=${GPU_ARR[$((i % NG))]}; i=$((i + 1))
  ck=$A0; cref=$RUNS/canary_a0.json
  if [ "$arm" != A0 ]; then ck=$MAIN/$arm/ckpt/final; cref=$RUNS/canary_$arm.json; fi
  [ -f "$RUNS/live/$arm/summary.json" ] && continue
  on_gpu "$g" "live_$arm" $PY -m vispec.drafter_rl.eval_live --checkpoint "$ck" --out-dir "$RUNS/live/$arm" --budgets 3x30,5x40 --base-model-path "$BASE" \
      --canary-ref "$cref" --cpu-threads 4 &
done
wait
log "live runs done"
# ---- eval_tau (CPU): replays, live, V replays (best budgets of the depth pair), G0.3 / G0.5 compares
EV=(--replay "A0=$RUNS/replay/A0")
for arm in "${ARMS[@]}"; do EV+=(--replay "$arm=$RUNS/replay/$arm"); done
EV+=(--live "A0=$RUNS/live/A0" --live "S4=$RUNS/live/S4" --live "R2=$RUNS/live/R2")
VSTEP=$(ls -d "$MAIN"/R2d/v/step_* 2>/dev/null | grep -v json | sort -t_ -k2 -n | tail -1 | xargs -n1 basename)
EV+=(--v-replay "R2d=$MAIN/R2d/v/$VSTEP" --v-replay "S4d=$MAIN/S4d/v/$VSTEP" --v-replay "R2=$MAIN/R2/v/$VSTEP" --v-replay "S4=$MAIN/S4/v/$VSTEP")
for s in "${SETS[@]}"; do EV+=(--compare "g03:$s=$RUNS/replay/A0/$s,$TRACES/$s/trace"); done
EV+=(--compare "g05:A0=$RUNS/replay/A0_v_batched,$RUNS/replay/A0_v_seq")
for arm in "${ARMS[@]}"; do EV+=(--compare "g05:$arm=$MAIN/$arm/v/$VSTEP,$RUNS/replay/${arm}_v_seq"); done
$NICE $PY -m vispec.drafter_rl.eval_tau "${EV[@]}" --out-dir "$RUNS/eval_tau" >> "$LOGDIR/eval_tau.log" 2>&1
# ---- gate (CPU)
B06=$(IFS=,; echo "${SETS[*]/#/$FEAT/bench_}")
$NICE $PY -m vispec.drafter_rl.gate run --config "$CONFIG" --eval-tau "$RUNS/eval_tau/eval_tau.json" --selection "$RUNS/selection.json" \
    --mechanics "$RUNS/mechanics.json" --tests "$RUNS/tests.json" --g06 "train=$FEAT/train" --g06 "v=$FEAT/v" --g06 "b=$B06" --g013 "$RUNS/g013.json" \
    --live-summary "A0=$RUNS/live/A0/summary.json" --live-summary "S4=$RUNS/live/S4/summary.json" --live-summary "R2=$RUNS/live/R2/summary.json" \
    --code-hash "$CODE_HASH" --prereg "$PREREG" --manifest-dir "$MAN" --out-dir "$RUNS/gate" | tee -a "$LOGDIR/launcher.log"
log "stage 4 finished: $(cat "$RUNS/gate/g2_decision.json")"
