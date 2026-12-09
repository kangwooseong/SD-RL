#!/usr/bin/env bash
# Stage 2 (PREREG section 9, ~16.6 GPU-h): (A) screening, 12 rule configs cached 100 x 4, and O1 exact 100 x 4
# (+ replay, G0(b)); CPU: killtest screen -> report/screen_selection.json; (B) exact re-runs of the 3 selected
# configs per set 100 x 4; CPU: killtest gates (G0-G2; writes report/killtest.{json,md}, hq_choice.json).
# Usage: nohup setsid bash vispec/dvlm/scripts/stage2.sh [4,5,6] > /dev/null 2>&1 &
STAGE=stage2
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
require_frozen
parse_gpus "${1:-4,5,6}"
three() {  # every set sharded over all GPUs (was: coco over A and B, the three other sets on C -> A, B idle ~3-4 h)
  spread "--stage $1" coco_caption sqa docvqa textvqa
}
three screen; three o1; launch
wait_queues || { say "screening / O1 failed"; exit 1; }
cpu -m vispec.dvlm.killtest screen
three exact; launch
wait_queues || { say "exact re-runs failed"; exit 1; }
cpu -m vispec.dvlm.killtest gates
say "stage 2 done: read vispec_data/dvlm/report/killtest.md (G0-G2 decision)"
