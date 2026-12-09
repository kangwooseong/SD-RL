#!/usr/bin/env bash
# Freeze (PREREG v3 section 12.4): PREREG.md, gate_config.json and CODE_HASH.txt. Run after stage 1 and before
# the first screening trial. Usage: bash vispec/drafter_rl/scripts/freeze.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
need "$DRL/PREREG_v3_reduced.md" "$CONFIG_DRAFT" "$MAN/train.json" "$MAN/v.json" "$MAN/probe.json"
if [ -f "$CODE_HASH" ]; then log "already frozen ($CODE_HASH exists); append any change to PREREG.md section 15 and re-run with FORCE=1 to re-hash"; [ "${FORCE:-0}" = 1 ] || exit 0; fi
cp "$DRL/PREREG_v3_reduced.md" "$PREREG"
$PY -I -c "
import json,sys,time
d=json.load(open(sys.argv[1])); d['status']='FROZEN '+time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())+' (copy of gate_config.draft.json; PREREG v3 section 12.4)'
json.dump(d, open(sys.argv[2],'w'), indent=2)" "$CONFIG_DRAFT" "$CONFIG"
$PY -m vispec.drafter_rl.gate hash --config "$CONFIG" --prereg "$PREREG" --manifest-dir "$MAN" --write "$CODE_HASH"
log "frozen: $PREREG, $CONFIG, $CODE_HASH = $(cat "$CODE_HASH")"
