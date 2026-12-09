#!/usr/bin/env bash
# Stage 1 (PREREG v3 section 8.7 step 2, section 12.3): G0.1 tests, G0.3, G0.5, G0.13, A0's probe (once), the
# 50-sequence cost probe per arm, the cost-overrun projection, the M2 diagnostic. About 2.5 GPU-h.
# Usage: bash vispec/drafter_rl/scripts/stage1.sh [0,1,2]
# Resume-safe: steps whose output exists are skipped. Prerequisite: stage 0 (features of train, v, bench_<set>).
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
parse_gpus "${1:-0,1,2}"
check_idle
need "$FEAT/train/index.jsonl" "$FEAT/v/index.jsonl" "$MAN/probe.json" "$MAN/v.json" "$MAN/train.json"
for s in "${SETS[@]}"; do need "$FEAT/bench_$s/index.jsonl" "$TRACES/$s/trace"; done
g0=${GPU_ARR[0]}; g1=${GPU_ARR[1 % NG]}; g2=${GPU_ARR[2 % NG]}

# ---- G0.1: every required CPU test (CPU only)
if [ ! -f "$RUNS/tests.json" ]; then
  log "G0.1 tests (CPU)"
  $NICE $PY -m vispec.drafter_rl.gate run-tests --config "$CONFIG_DRAFT" --out "$RUNS/tests.json" >> "$LOGDIR/tests.log" 2>&1
fi
$PY -I -c "import json,sys; r=json.load(open(sys.argv[1]))['results']; bad=[k for k,v in r.items() if v['status']!='PASS']; print('tests failed/missing:', bad); sys.exit(1 if bad else 0)" "$RUNS/tests.json"

# ---- canary (G0.12): the first drafter job records A0's fp16 canary; every later drafter job checks it
CANARY=$RUNS/canary_a0.json
canary_arg() { [ -f "$CANARY" ] && echo "--canary-ref $CANARY" || true; }

# ---- G0.3: A0 sequential fp16 replay of B (dmax 8), one set per GPU (about 0.4 GPU-h in all)
pids=()
for i in "${!SETS[@]}"; do
  s=${SETS[$i]}; g=${GPU_ARR[$((i % NG))]}
  if [ -f "$RUNS/replay/A0/$s/trace/index.jsonl" ] && [ "$(jq_py "$RUNS/replay/A0/$s/meta.0of1.json" "d.get('replayed',0)+d.get('skipped',0)")" -ge 100 ]; then continue; fi
  on_gpu "$g" "replay_A0_$s" $PY -m vispec.drafter_rl.replay run --checkpoint "$A0" --base-model-path "$BASE" --features "$FEAT/bench_$s" \
      --out-dir "$RUNS/replay/A0/$s" --device cuda:0 --dmax 8 --max-new-tokens 512 --a0-identity "$DRL/a0_identity.json" $(canary_arg) &
  pids+=($!)
  if [ ! -f "$CANARY" ]; then wait "${pids[0]}"; $PY -I -c "import json,sys; m=json.load(open(sys.argv[1])); json.dump({'drafter_canary_fp16': m['canary'], 'source': sys.argv[1]}, open(sys.argv[2],'w'), indent=1)" "$RUNS/replay/A0/$s/meta.0of1.json" "$CANARY"; fi
done
for p in "${pids[@]}"; do wait "$p"; done
log "G0.3 replays done"

# ---- G0.5: A0 on V, sequential (dmax 8) and batched (dmax 8; also the --a0-v-replay reference of every run)
[ -f "$RUNS/replay/A0_v_seq/trace/index.jsonl" ] || on_gpu "$g0" "replay_A0_v_seq" $PY -m vispec.drafter_rl.replay run --checkpoint "$A0" --base-model-path "$BASE" \
    --features "$FEAT/v" --out-dir "$RUNS/replay/A0_v_seq" --device cuda:0 --dmax 8 --max-new-tokens 512 $(canary_arg) &
p_seq=$!
[ -f "$RUNS/replay/A0_v_batched/trace/index.jsonl" ] || on_gpu "$g1" "replay_A0_v_batched" $PY -m vispec.drafter_rl.replay run --checkpoint "$A0" --base-model-path "$BASE" \
    --features "$FEAT/v" --out-dir "$RUNS/replay/A0_v_batched" --device cuda:0 --dmax 8 --max-new-tokens 512 --batched $(canary_arg) &
p_bat=$!
# ---- A0's probe, computed once (section 8.3): copied into every S2 / S4 / R2 run through --a0-probe
[ -f "$RUNS/probe_a0.json" ] || on_gpu "$g2" "probe_A0" $PY -m vispec.drafter_rl.probe run --checkpoint "$A0" --base-model-path "$BASE" --features "$FEAT/train" \
    --manifest "$MAN/probe.json" --out "$RUNS/probe_a0.json" --label A0 --device cuda:0 --dtype float16 --budget 3x30 --beta 0.5 --n-trees 16 \
    --seed 20261130 --root-seed 0 --epoch 0 --max-roots 64 &
p_probe=$!
wait $p_seq $p_bat $p_probe
log "A0 V replays and probe done"

# ---- G0.3 / G0.5 statistics (CPU): eval_tau compare labels
COMPARE=(--compare "g05:A0=$RUNS/replay/A0_v_batched,$RUNS/replay/A0_v_seq")
for s in "${SETS[@]}"; do COMPARE+=(--compare "g03:$s=$RUNS/replay/A0/$s,$TRACES/$s/trace"); done
$NICE $PY -m vispec.drafter_rl.eval_tau --replay "A0=$RUNS/replay/A0" "${COMPARE[@]}" --pairs "" --out-dir "$RUNS/eval_tau_stage1" >> "$LOGDIR/eval_tau_stage1.log" 2>&1
$PY -I -c "
import json,sys; c=json.load(open(sys.argv[1]))['compare']
for k,v in sorted(c.items()):
    print(k, {b: (round(x['share'],4), round(x['ratio_a_over_b'],4)) for b,x in v['budgets'].items()})" "$RUNS/eval_tau_stage1/eval_tau.json" | tee -a "$LOGDIR/launcher.log"

# ---- G0.13: bf16 training trees vs the fp16 deployed trees on the eligible V roots (about 0.2 GPU-h)
if [ ! -f "$RUNS/g013.json" ]; then
  on_gpu "$g0" "g013_bf16" $PY -m vispec.drafter_rl.g013 --checkpoint "$A0" --base-model-path "$BASE" --features "$FEAT/v" --manifest "$MAN/v.json" \
      --deployed-replay "$RUNS/replay/A0_v_seq" --out "$RUNS/g013.json" --construction bf16 --budgets 3x30,5x40 --device cuda:0
fi
G013_OK=$(jq_py "$RUNS/g013.json" "int(all(b['share']>=0.98 for b in d['checks'][-1]['budgets'].values()))")
CONSTRUCT_FLAG=""
if [ "$G013_OK" != "1" ] && [ "$(jq_py "$RUNS/g013.json" "len(d['checks'])")" = "1" ]; then
  log "G0.13 bf16 below 98 %: the fp32/TF32 construction fallback is checked (section 8.1)"
  on_gpu "$g0" "g013_fp32" $PY -m vispec.drafter_rl.g013 --checkpoint "$A0" --base-model-path "$BASE" --features "$FEAT/v" --manifest "$MAN/v.json" \
      --deployed-replay "$RUNS/replay/A0_v_seq" --out "$RUNS/g013.json" --construction fp32_tf32 --budgets 3x30,5x40 --device cuda:0
fi
LAST=$(jq_py "$RUNS/g013.json" "d['checks'][-1]['construction']")
if [ "$LAST" = "fp32_tf32" ]; then CONSTRUCT_FLAG="--construct-fp32"; fi
echo "$CONSTRUCT_FLAG" > "$RUNS/construct_flag.txt"
log "G0.13: last construction $LAST, shares $(jq_py "$RUNS/g013.json" "{k: round(v['share'],4) for k,v in d['checks'][-1]['budgets'].items()}"); training flag '${CONSTRUCT_FLAG}'"

# ---- cost probe: 10 steps x 6 sequences per arm on 50 Train sequences (section 12.3), then the cost-overrun rule
i=0
for arm in S2 S4 R2 S4d R2d; do
  g=${GPU_ARR[$((i % NG))]}; i=$((i + 1))
  lam=(); [ "$arm" != S2 ] && lam=(--lam 0.5)
  [ -f "$RUNS/smoke/$arm/summary.json" ] || on_gpu "$g" "smoke_$arm" $PY -m vispec.drafter_rl.train --arm "$arm" --lr 1e-5 "${lam[@]}" --beta 0.5 --seed 0 --device cuda:0 \
      --out "$RUNS/smoke/$arm" --checkpoint "$A0" --base-model-path "$BASE" --features "$FEAT/train" --manifest "$MAN/train.json" \
      --steps 10 --warmup 2 --limit-train 50 --v-steps "" --probe-steps "" --save-steps "" --no-resume $CONSTRUCT_FLAG &
  if [ $((i % NG)) -eq 0 ]; then wait; fi
done
wait
$NICE $PY -m vispec.drafter_rl.assemble_gate_inputs cost $(for arm in S2 S4 R2 S4d R2d; do echo "--smoke=$arm=$RUNS/smoke/$arm"; done) --max-gpu-h 50 --out "$RUNS/cost_projection.json" | tee -a "$LOGDIR/launcher.log"
for arm in S2 S4 R2 S4d R2d; do log "smoke $arm: $(jq_py "$RUNS/smoke/$arm/summary.json" "d['run_line']")"; done

# ---- M2 diagnostic (not gating; about 40 GPU-min and up to 45 GB host memory at K = 256; --groups 8 bounds the memory)
[ -f "$RUNS/m2.json" ] || on_gpu "$g0" "m2" $PY -m vispec.drafter_rl.mechanism --checkpoint "$A0" --base-model-path "$BASE" --features "$FEAT/v" --manifest "$MAN/v.json" \
    --n-sequences 32 --per-task 8 --K 256 --group 8 --groups 8 --budget 3x30 --beta 0.5 --device cuda:0 --dtype float32 --compute-dtype bfloat16 --out "$RUNS/m2.json"
log "M2: $(jq_py "$RUNS/m2.json" "{k: round(d[k],3) for k in ('cos_raw','rho_half','cos_disatt','snr8_batch')}")"
log "stage 1 finished; next: bash vispec/drafter_rl/scripts/freeze.sh, then stage2.sh"
