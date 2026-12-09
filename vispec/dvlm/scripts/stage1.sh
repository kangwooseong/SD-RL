#!/usr/bin/env bash
# Stage 1 (PREREG section 9, ~5.8 GPU-h): B0 exact 100 x 4 (+ G0(a) repeats on the first 10, feature dump),
# then cached B0 100 x 4 and the controls anti4 / random2 exact 50 x 4. Every set is sharded over all GPUs.
# Usage: nohup setsid bash vispec/dvlm/scripts/stage1.sh [4,5,6] > /dev/null 2>&1 &
STAGE=stage1
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
require_frozen
parse_gpus "${1:-4,5,6}"
SETS4="coco_caption sqa docvqa textvqa"
# every set sharded over all GPUs (was: coco over A and B, the three other sets on C -> C ~1 h longer)
spread "--stage b0" $SETS4
spread "--stage controls" $SETS4
launch
wait_queues && say "stage 1 done" || { say "stage 1 had failures"; exit 1; }
