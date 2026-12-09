#!/usr/bin/env bash
# Stage 0 (PREREG section 9, ~3 GPU-h): pipeline smoke (5 prompts x 4 sets x every arm, logs under
# vispec_data/dvlm/runs/smoke/), forward timing, D16 check against the released plain loop (coco sample 0),
# and the D6 precision repeat r8_bf16 (20 coco prompts, cached f = 1, refresh 32; main runs dir).
# Usage: nohup setsid bash vispec/dvlm/scripts/stage0.sh [4,5,6] > /dev/null 2>&1 &
STAGE=stage0
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
parse_gpus "${1:-4,5,6}"
A=${GPUS[0]}; B=${GPUS[1]:-$A}; C=${GPUS[2]:-$B}
plan "$A" "--stage smoke --set coco_caption"; plan "$A" "--stage smoke --set docvqa"
plan "$B" "--stage smoke --set sqa"; plan "$B" "--stage smoke --set textvqa"
plan "$C" "--stage smoke --set coco_caption --arm r8_bf16"
launch
wait_queues && say "stage 0 done: inspect $LOGDIR/gpu*.log (forward ms, smoke_plain_loop_equal, repeat identity)" \
  || { say "stage 0 had failures"; exit 1; }
