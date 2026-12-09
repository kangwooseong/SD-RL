#!/bin/bash
# 단계 A 마무리 (2026-12-08 결정 반영). steprl_code/ 에 두고 실행합니다.
#
#   bash steprl_stageA_finish.sh all       아래 세 단계를 순서대로 (약 6시간)
#   bash steprl_stageA_finish.sh limit     토큰 한도에서 잘린 답만 한도 2048로 다시 실행
#   bash steprl_stageA_finish.sh extend    32B 단독을 과제당 300문항까지 확장 (한도 2048)
#   bash steprl_stageA_finish.sh report    과제별·합친 풀 리포트와 판정 (GPU 없음)
#
# 결정 사항
#   - 대상 과제는 MMMU와 MathVista. MMStar는 제외.
#   - 게이트 1'은 두 과제를 합친 풀에서 판정: 32B - 7B 차이 8%p 이상, 95% 구간 하한 > 0,
#     32B가 3배 이상 느림, 32B 무응답 5% 이하.
#   - 답변 한도는 1024 -> 2048 토큰. 탐욕 디코딩이라 1024 안에 끝난 답은 그대로이므로,
#     잘린 답만 다시 돌리면 처음부터 2048로 돌린 것과 같습니다.
#
# 환경변수
#   MODEL_ARGS   a2 단계에서 쓴 모델 인자 그대로 (32B를 GPU 두 장에 올리는 플래그 포함).
#                비어 있으면 --small $S --large $L --device $GPU 를 씁니다.
#   OUT          a2 단계의 출력 폴더 (기본 vispec_data/steprl/v2)
#   TASKS        기본 "mmmu mathvista". 두 터미널에서 나눠 돌리려면
#                  TASKS=mmmu      MODEL_ARGS="..." bash steprl_stageA_finish.sh limit extend
#                  TASKS=mathvista MODEL_ARGS="..." bash steprl_stageA_finish.sh limit extend
#                둘 다 끝난 뒤 한 번:  bash steprl_stageA_finish.sh report
#
# 중간에 끊겨도 같은 명령을 다시 주면 이어서 돕니다. a2 를 SHARD 로 나눠 돌렸어도(기록이
# records.shard*.jsonl 에 있어도) 이미 돈 문항은 다시 돌지 않습니다. 원본 기록은 건드리지
# 않습니다. 다시 돌린 답은 a_<과제>/records_z_limit2048.jsonl 로 들어가고, 리포트는 같은
# 문항에 대해 이 파일의 기록을 씁니다.
set -Eeuo pipefail
trap 'echo "[stageA] 실패: 줄 $LINENO 의 명령이 오류로 끝났습니다. 위의 메시지를 확인하세요." >&2' ERR

# --- 코드 위치: vispec/steprl 이 보이는 폴더에서 실행해야 합니다
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for d in "${CODE_DIR:-}" "$PWD" "$HERE" "$PWD/steprl_code" "$HERE/steprl_code"; do
    if [ -n "$d" ] && [ -e "$d/vispec/steprl/run_extra.py" ]; then cd "$d"; break; fi
done
[ -e vispec/steprl/run_extra.py ] || { echo "[stageA] vispec/steprl/run_extra.py 를 찾지 못했습니다. steprl_code/ 에서 실행하거나 CODE_DIR 을 지정하세요." >&2; exit 1; }

S=${S:-Qwen/Qwen2.5-VL-7B-Instruct}
L=${L:-Qwen/Qwen2.5-VL-32B-Instruct}
GPU=${GPU:-cuda:0}
OUT=${OUT:-vispec_data/steprl/v2}
TASKS=${TASKS:-"mmmu mathvista"}
LIMIT_HI=${LIMIT_HI:-2048}
N=${N:-300}
MAX_STEPS=${MAX_STEPS:-32}
PY=${PY:-python}
RUN_EXTRA=${RUN_EXTRA:-"$PY -m vispec.steprl.run_extra"}
export STEPRL_POOL=${STEPRL_POOL:-$OUT/pool/split.json}
if [ -z "${MODEL_ARGS:-}" ]; then
    MODEL_ARGS="--small $S --large $L --device $GPU"
    echo "[stageA] MODEL_ARGS 가 비어 있어 기본값을 씁니다: $MODEL_ARGS"
    echo "[stageA] a2 단계에서 다른 인자를 썼다면 중단하고 MODEL_ARGS 를 지정하세요."
fi

# 한 폴더의 기록 파일을 읽는 순서대로: 원본, 조각(shard), 다시 돌린 것. 뒤의 것이 우선합니다.
recs() {
    local f
    for f in "$OUT/$1"/records.jsonl "$OUT/$1"/records.shard*.jsonl "$OUT/$1"/records_z_*.jsonl; do
        [ -e "$f" ] && printf '%s ' "$f"
    done
    return 0
}

check_inputs() {
    [ -e "$STEPRL_POOL" ] || { echo "[stageA] 풀 분할 파일이 없습니다: $STEPRL_POOL (OUT 이 a2 때와 같은지 확인)" >&2; exit 1; }
    for d in $TASKS; do
        [ -n "$(recs a_$d)" ] || { echo "[stageA] $OUT/a_$d 에 기록이 없습니다 (OUT 이 a2 때와 같은지 확인)" >&2; exit 1; }
    done
}

# 한도에 닿은 답의 문항 id: 방법별로 가장 나중 기록을 보고, 그 기록의 한도가 LIMIT_HI 보다 작은 것만
cut_ids() {  # cut_ids <과제> <방법> <출력 파일>
    $PY - "$2" "$LIMIT_HI" "$3" $(recs a_$1) <<'PYEOF'
import json, sys
method, hi, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
last = {}
for path in sys.argv[4:]:
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            if r["method"] == method:
                last[r["id"]] = r
ids = []
for qid, r in last.items():
    calls = r.get("calls") or []
    limit = r.get("max_total_tokens", 512)
    if calls and calls[0]["new"] >= limit and limit < hi:
        ids.append(qid)
open(out, "w", encoding="utf-8").write("".join(i + "\n" for i in ids))
print(len(ids))
PYEOF
}

do_limit() {
    check_inputs
    for d in $TASKS; do
        mkdir -p "$OUT/a_limit_$d"
        for m in l_only s_only; do
            ids="$OUT/a_limit_$d/cut_$m.txt"
            n=$(cut_ids "$d" "$m" "$ids")
            echo "[stageA] $d $m: 한도에서 잘린 답 $n 개"
            [ "$n" -gt 0 ] || continue
            $RUN_EXTRA $MODEL_ARGS --datasets "$d" --split trainval --num "$N" --methods "$m" \
                --ids-file "$ids" --max-total-tokens "$LIMIT_HI" --max-steps "$MAX_STEPS" --out "$OUT/a_limit_$d"
        done
        if [ -e "$OUT/a_limit_$d/records.jsonl" ]; then
            cp "$OUT/a_limit_$d/records.jsonl" "$OUT/a_$d/records_z_limit$LIMIT_HI.jsonl"
            echo "[stageA] $d: 다시 돌린 답 $(wc -l < "$OUT/a_$d/records_z_limit$LIMIT_HI.jsonl") 개를 반영했습니다."
        fi
    done
    echo "[stageA] limit 완료"
}

# 32B 단독이 아직 없는 문항: 7B 단독이 돈 문항 가운데 32B 단독 기록이 없는 것.
# 기록이 어느 파일(records.jsonl, 조각 파일)에 있든 같게 셉니다.
todo_ids() {  # todo_ids <과제> <출력 파일>  ->  "7B 문항 수, 32B 문항 수, 남은 문항 수"
    $PY - "$2" $(recs a_$1) <<'PYEOF'
import json, sys
out, s_ids, l_ids = sys.argv[1], {}, set()
for path in sys.argv[2:]:
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            if r["method"] == "s_only":
                s_ids[r["id"]] = True
            elif r["method"] == "l_only":
                l_ids.add(r["id"])
todo = [q for q in s_ids if q not in l_ids]
open(out, "w", encoding="utf-8").write("".join(q + "\n" for q in todo))
print(len(s_ids), len(l_ids), len(todo))
PYEOF
}

do_extend() {
    check_inputs
    for d in $TASKS; do
        ids="$OUT/a_$d/extend_todo.txt"
        counts=$(todo_ids "$d" "$ids")
        read -r n_s n_l n_todo <<< "$counts"
        echo "[stageA] $d: 지금까지 7B 단독 $n_s 문항, 32B 단독 $n_l 문항"
        if [ "$n_s" -eq "$N" ]; then
            # 7B가 돈 $N 문항이 곧 대상 문항이므로, 32B가 아직 안 돈 문항만 골라 실행합니다.
            if [ "$n_todo" -eq 0 ]; then
                echo "[stageA] $d: 32B 단독이 이미 $N 문항에 모두 있습니다. 건너뜁니다."
                continue
            fi
            echo "[stageA] $d: 32B 단독을 남은 $n_todo 문항에 실행합니다 (한도 $LIMIT_HI)."
            $RUN_EXTRA $MODEL_ARGS --datasets "$d" --split trainval --num "$N" --methods l_only \
                --ids-file "$ids" --max-total-tokens "$LIMIT_HI" --max-steps "$MAX_STEPS" --out "$OUT/a_$d"
        else
            echo "[stageA] $d: 7B 단독 문항 수가 $N 이 아니어서 문항 목록 없이 $N 문항까지 실행합니다."
            echo "[stageA] $d: 이 경우 records.jsonl 에 있는 문항만 건너뜁니다 (조각 파일의 문항은 다시 돕니다)."
            $RUN_EXTRA $MODEL_ARGS --datasets "$d" --split trainval --num "$N" --methods l_only \
                --max-total-tokens "$LIMIT_HI" --max-steps "$MAX_STEPS" --out "$OUT/a_$d"
        fi
    done
    echo "[stageA] extend 완료"
}

do_report() {
    check_inputs
    all=""
    for d in $TASKS; do
        files="$(recs a_$d)$(recs a3b_$d)"
        all="$all$files"
        $PY -m vispec.steprl.report --records $files --out "$OUT/a300_report_$d" > /dev/null
        $PY -m vispec.steprl.diagnose --records $files --out "$OUT/a300_report_$d" --limit 1024 > /dev/null
    done
    $PY -m vispec.steprl.report --records $all --out "$OUT/a300_report_pooled" > /dev/null
    $PY - "$OUT/a300_report_pooled" "$N" "$LIMIT_HI" <<'PYEOF'
import json, os, sys
out, n_target, limit = sys.argv[1], int(sys.argv[2]), sys.argv[3]
res = json.load(open(os.path.join(out, "results.json"), encoding="utf-8"))
rows = [("합친 풀", res.get("gate1"))] + [(k, v.get("gate1")) for k, v in sorted(res.get("by_dataset", {}).items())]
rows = [(k, g) for k, g in rows if g]
if not rows:
    sys.exit("[stageA] 리포트에 gate1 이 없습니다: s_only 와 l_only 기록이 모두 있는지 확인하세요.")
lines = ["| 범위 | 문항 | 7B | 32B | 차이 (95% 구간) | 시간 비 | 32B 무응답 | 판정 |", "|---|---|---|---|---|---|---|---|"]
for name, g in rows:
    ci = g.get("acc_gap_ci", [float("nan")] * 2)
    lines.append("| %s | %d | %.1f%% | %.1f%% | %+.1f%%p (%+.1f ~ %+.1f) | %.1f배 | %.1f%% | %s |" % (
        name, g["n"], 100 * g["acc_s"], 100 * g["acc_l"], 100 * g["acc_gap"], 100 * ci[0], 100 * ci[1],
        g["time_ratio_l_over_s"], 100 * g.get("no_answer_l", float("nan")), g["verdict"]))
pooled = rows[0][1]
short = [name for name, g in rows[1:] if g["n"] < n_target]
verdict = pooled["verdict"]
text = ["# 단계 A 판정 (게이트 1')", "", *lines, ""]
if short:
    text += ["**아직 %d문항에 못 미친 과제가 있습니다: %s. extend 를 마친 뒤 report 를 다시 돌리세요.**" % (n_target, ", ".join(short)), ""]
if verdict == "pass":
    text += ["**통과.** 다음 단계: `DATA=mmmu,mathvista` 로 단계 B (`b_gate0`, `b_ref`, `b_report`). 이후 모든 실행에 한도 %s 토큰을 씁니다 (`LIMITS=\"--max-total-tokens %s --max-steps 32\"`)." % (limit, limit), ""]
else:
    text += ["**통과하지 못했습니다.** 합친 풀에서 차이 8%p 이상, 구간 하한 0 초과, 시간 3배 이상, 32B 무응답 5% 이하를 모두 만족해야 합니다. 단계 B 로 가지 말고 결과를 공유하세요.", ""]
text += [
    "## 기준에 대한 기록",
    "",
    "- 판정 단위를 과제별에서 MMMU 와 MathVista 를 합친 풀로 바꿨다. 이 변경은 과제당 150문항의 중간 결과 "
    "(MMMU +6.0%p, MathVista +5.3%p, MMStar +3.3%p)를 본 뒤에 정했다.",
    "- MMStar 는 사전 중단 기준(3%p 미만)에는 해당하지 않았으나 제외했다.",
    "- 32B 의 답변 한도를 1024 에서 %s 토큰으로 올렸다. 150문항 시점에 MMMU 의 32B 답 13.3%%가 한도에 닿아 오답 처리되고 있었다." % limit,
    "- 3B 단독(x3b_only)의 잘린 답은 다시 돌리지 않았다(기준선으로만 쓰며 판정에 영향이 없다).",
    "",
    "과제별 상세: `a300_report_<과제>/summary.md`, `diagnosis.md` (hit_limit 이 2% 미만인지 확인).",
]
open(os.path.join(out, "DECISION.md"), "w", encoding="utf-8").write("\n".join(text) + "\n")
print("\n".join(text[2:2 + len(lines)]))
print()
print("[stageA] 합친 풀 판정: %s%s" % (verdict, "  (주의: %d문항 미만인 과제 있음)" % n_target if short else ""))
print("[stageA] 판정 문서: %s" % os.path.join(out, "DECISION.md"))
PYEOF
}

[ $# -gt 0 ] || { sed -n '2,7p' "$0"; exit 0; }
for cmd in "$@"; do
    case "$cmd" in
    limit) do_limit ;;
    extend) do_extend ;;
    report) do_report ;;
    all) do_limit; do_extend; do_report ;;
    *) echo "[stageA] 모르는 명령: $cmd (limit, extend, report, all 중 하나)" >&2; exit 1 ;;
    esac
done
