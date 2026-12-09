#!/usr/bin/env bash
# Freeze the pre-registration (PREREG_draft.md section 9 day 2) before stage 1:
#   1. every CPU test under tests/dvlm passes (CUDA_VISIBLE_DEVICES="")
#   2. vispec_data/dvlm/PREREG.md = copy of PREREG_draft.md (refused if PREREG.md exists)
#   3. vispec_data/dvlm/gate_config.json = every threshold (python -m vispec.dvlm.killtest config)
#   4. vispec_data/dvlm/CODE_HASH.txt = sha256 per file of vispec/dvlm and tests/dvlm + "combined <hash>";
#      the combined hash and the time are appended to PREREG.md (section 12 entry)
# Usage: bash vispec/dvlm/scripts/freeze.sh
STAGE=freeze
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
[[ -f "$DVLM/PREREG.md" ]] && { say "PREREG.md exists (already frozen); refusing"; exit 2; }
[[ -f "$DVLM/gate_config.json" ]] && { say "gate_config.json exists; refusing"; exit 2; }
for t in tests/dvlm/test_*.py; do
  say "test $t"
  CUDA_VISIBLE_DEVICES="" nice -n 10 "$PY" "$t" >> "$LOGDIR/tests.log" 2>&1 || { say "FAILED $t (see $LOGDIR/tests.log); not freezing"; exit 1; }
done
cp "$DVLM/PREREG_draft.md" "$DVLM/PREREG.md"
"$PY" -m vispec.dvlm.killtest config --out "$DVLM/gate_config.json" >> "$LOGDIR/cpu.log" 2>&1
(cd "$REPO" && find vispec/dvlm tests/dvlm -name '*.py' -o -name '*.sh' | grep -v __pycache__ | sort | xargs sha256sum) > "$DVLM/CODE_HASH.txt"
H=$(code_hash)
echo "combined $H" >> "$DVLM/CODE_HASH.txt"
sha256sum "$DVLM/gate_config.json" | sed "s#$REPO/##" >> "$DVLM/CODE_HASH.txt"
printf '\n%s\n' "Frozen $(date -u +%Y-%m-%dT%H:%MZ): code hash $H (vispec_data/dvlm/CODE_HASH.txt), gate config vispec_data/dvlm/gate_config.json $(sha256sum "$DVLM/gate_config.json" | cut -c1-16)." >> "$DVLM/PREREG.md"
say "frozen: code hash $H"
