#!/usr/bin/env bash
# GRAY-3 round of the dVLM kill test (PREREG.md section 6 G3 "otherwise GRAY-3"; section 9 row "GRAY-3 (conditional)").
# Launched because report/killtest.json decided GRAY-3 at 2026-12-08 01:27Z (round-1 capture_clf -0.40: both
# halves chose B0 on every set). This launcher lives OUTSIDE vispec/dvlm and tests/dvlm, so the frozen code
# hash (CODE_HASH.txt) is unchanged; it only sequences frozen CLIs with the helpers of
# vispec/dvlm/scripts/common.sh (same nice / threads / GPU idle guard / logs as stages 1-3):
#   1. wait until the stage 1-3 chain (process group in logs/stage3.pgid) has exited with "exit 0"
#   2. require the decision GRAY-3 in report/killtest.json, the frozen code hash, and idle GPUs
#   3. keep the chain's final round-1 gate report as report/killtest_round1.{json,md}
#   4. CPU: killtest train --round 2 --hidden --cv (--cv adds the prompt-grouped CV AUROC readout only; the
#      deployed weights and thetas are fitted before and independently of it, as in round 1)
#   5. clf_r2a / clf_r2b exact, 100 x 4 sets, every set sharded over the GPUs (as round 1)
#   6. CPU: killtest gates --gray3 (G3 on round 2 -> (iii-a) | RL candidate | (iv))
# Usage: nohup setsid bash vispec_data/dvlm/gray3.sh [4,5,6] > /dev/null 2>&1 &
# Stop:  kill -- -$(cat vispec_data/dvlm/logs/gray3.pgid)
STAGE=gray3
source /ceph_data/jsh030809/SD-RL/vispec/dvlm/scripts/common.sh
GPU_SPEC="${1:-4,5,6}"
ps -o pgid= $$ | tr -d ' ' > "$DVLM/logs/$STAGE.pgid"
CHAIN=$(cat "$DVLM/logs/stage3.pgid")
say "gray3 launcher pgid $(cat "$DVLM/logs/$STAGE.pgid"); waiting for the stage 1-3 chain (pgid $CHAIN) to exit"
while kill -0 -- "-$CHAIN" 2>/dev/null; do sleep 30; done
LAST=$(grep '^\[chain ' "$DVLM/logs/chain.log" | tail -1 || true)
if [[ "$LAST" != *"exit 0" ]]; then say "the stage 1-3 chain did not end with exit 0 ('$LAST'); not starting"; exit 2; fi
OUT=$("$PY" -c "import json;print(json.load(open('$DVLM/report/killtest.json'))['decision']['outcome'])" 2>/dev/null || echo none)
if [[ "$OUT" != "GRAY-3" ]]; then say "killtest decision is '$OUT', not GRAY-3; nothing to run"; exit 2; fi
require_frozen
IFS=',' read -r -a WANT <<< "$GPU_SPEC"
for i in $(seq 1 40); do  # GPU memory release can lag the process exit by a few seconds
  busy=0
  for g in "${WANT[@]}"; do gpu_idle "$g" || busy=1; done
  if (( busy == 0 )); then break; fi
  say "GPUs $GPU_SPEC not all idle yet (check $i/40)"; sleep 15
done
parse_gpus "$GPU_SPEC"
cp "$DVLM/report/killtest.json" "$DVLM/report/killtest_round1.json"
cp "$DVLM/report/killtest.md" "$DVLM/report/killtest_round1.md"
cp "$DVLM/report/clf_choice.json" "$DVLM/report/clf_choice_round1.json"
cpu -m vispec.dvlm.killtest train --round 2 --hidden --cv || { say "round-2 training failed (see $LOGDIR/cpu.log)"; exit 1; }
spread "--stage clf --round 2" coco_caption sqa docvqa textvqa
launch; wait_queues || { say "round-2 deployment failed"; exit 1; }
cpu -m vispec.dvlm.killtest gates --gray3 || { say "gates --gray3 failed (see $LOGDIR/cpu.log)"; exit 1; }
say "GRAY-3 done: read vispec_data/dvlm/report/killtest.md (round 1: killtest_round1.md)"
