#!/usr/bin/env bash
# Stage 3 (PREREG section 9, ~12.4 GPU-h; by D5 only after G1 and G2 pass unless FORCE_STAGE3=1):
# O1+ beam 3 (60 x coco, sqa) -> CPU train DAgger round 0 -> clf_r0 deploy (50 x 4, own half) + O4 (3 arms,
# 60 x coco, sqa) + census (40 x coco, sqa) -> CPU train round 1 -> clf_r1a / clf_r1b (100 x 4, other half)
# -> CPU killtest gates (G3, G4; writes clf_choice.json) -> timing R7 (t_b0, t_hq, t_clf cached, 100 x 4)
# -> CPU killtest gates + report.
# Usage: nohup setsid bash vispec/dvlm/scripts/stage3.sh [4,5,6] > /dev/null 2>&1 &
STAGE=stage3
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
require_frozen
OUT=$("$PY" -c "import json;print(json.load(open('$DVLM/report/killtest.json'))['decision']['outcome'])" 2>/dev/null || echo none)
if [[ "$OUT" != "STAGE-3 PENDING" && "${FORCE_STAGE3:-0}" != "1" ]]; then
  say "killtest decision is '$OUT', not 'STAGE-3 PENDING' (D5 default); FORCE_STAGE3=1 runs stage 3 anyway"; exit 2
fi
parse_gpus "${1:-4,5,6}"
A=${GPUS[0]}; B=${GPUS[1]:-$A}; C=${GPUS[2]:-$B}
plan "$A" "--stage o1plus --set coco_caption --shard 0/2"; plan "$B" "--stage o1plus --set coco_caption --shard 1/2"
plan "$C" "--stage o1plus --set sqa"
launch; wait_queues || { say "O1+ failed"; exit 1; }
cpu -m vispec.dvlm.killtest train --round 0
plan "$A" "--stage clf --round 0 --set coco_caption"; plan "$A" "--stage o4 --set coco_caption --shard 0/2"
plan "$A" "--stage census --set coco_caption --shard 0/2"
plan "$B" "--stage clf --round 0 --set sqa"; plan "$B" "--stage o4 --set coco_caption --shard 1/2"
plan "$B" "--stage census --set coco_caption --shard 1/2"
for j in "--stage clf --round 0 --set docvqa" "--stage clf --round 0 --set textvqa" "--stage o4 --set sqa" "--stage census --set sqa"; do
  plan "$C" "$j"
done
launch; wait_queues || { say "round-0 deployment / O4 / census failed"; exit 1; }
cpu -m vispec.dvlm.killtest train --round 1 --cv
spread "--stage clf --round 1" coco_caption sqa docvqa textvqa  # (was: coco over A and B, three sets on C)
launch; wait_queues || { say "round-1 deployment failed"; exit 1; }
cpu -m vispec.dvlm.killtest gates
plan "$A" "--stage timing --set coco_caption"; plan "$B" "--stage timing --set sqa"
plan "$C" "--stage timing --set docvqa"; plan "$C" "--stage timing --set textvqa"
launch; wait_queues || { say "timing failed"; exit 1; }
cpu -m vispec.dvlm.killtest gates
cpu -m vispec.dvlm.report --r1 --r1-full-hidden
say "stage 3 done: read vispec_data/dvlm/report/killtest.md and readouts.md"
