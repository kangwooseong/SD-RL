#!/bin/bash
# 마감용 최단 경로: 게이트 없이 임계값만 정하고 바로 PPO 학습, 이어서 평가 (2026-12-09).
# steprl_code/ 에 두고 실행합니다. 필요한 입력은 단계 A 의 기록(7B, 32B 단독)뿐입니다.
#
#   calib    [GPU, 작업자 하나, 약 20분] 32B 가 7B 의 단계에 점수를 매겨 보고 임계값 하나를 정함
#   smoke    [GPU, 작업자 하나, 약 15분] 아주 작은 학습과 평가를 한 번 돌려 코드가 이 서버에서 도는지 확인
#   train    [GPU, 작업자마다] PPO 학습. TRAIN_HOURS 시간이 지나면 멈추고 그때까지의 정책을 씀
#   eval     [GPU, 작업자마다] 검증 분할에서 자기 정책과 고정 임계값을 실행
#   report   [GPU 없음] 결과 표와 그림
#   status   [GPU 없음] 진행 상황
#
#   순서 (작업자 둘)
#     1) 동시에:  작업자 0  calib            작업자 1  smoke
#     2) 동시에:  작업자 0  WORKER=0/2 train eval     작업자 1  WORKER=1/2 train eval
#     3) 둘 다 끝난 뒤:  report
#
# 환경변수
#   MODEL_ARGS    단계 A 에서 쓴 모델 인자 그대로
#   OUT           단계 A 의 출력 폴더 (기본 vispec_data/steprl/v2)
#   WORKER        I/N. 학습 목록과 평가를 N 개 작업자가 나눠 맡을 때
#   RUNS          학습 목록 "람다:시드 ..." (기본 "1.0:0 0.3:0": 작업자 0 이 람다 1.0, 작업자 1 이 0.3)
#   TRAIN_HOURS   학습 하나에 쓸 시간 (기본 10). 이 시간이 지나면 학습을 멈추고 다음으로 넘어감
#   UPDATES, EPISODES, VAL_NUM, VAL_EVERY   학습 규모의 상한과 중간 점검 (기본 80, 48, 20, 10)
#   TRAIN_ARGS    학습에 더 줄 인자 (기본 "--lr 1e-3 --init-p-check 0.7")
#   TAU           임계값을 직접 줄 때 (calib 을 건너뜀)
#
# 원래 설계와 다른 점 (보고서에 적어야 합니다)
#   - 게이트 0, 1', 2, 3, 4, 5 와 임계값 sweep, 호출 캐시를 쓰지 않습니다.
#   - 임계값은 학습 분할 일부의 점수 분포로 하나만 정합니다 (7B 의 오답률만큼의 문항을 건드리는 값).
#   - 체크포인트를 고르지 않고 마지막 정책을 평가합니다. 평가는 검증 분할에서 하고, 테스트 분할은 쓰지 않습니다.
#   - 학습에 쓰는 문항은 7B 단독 기록이 있는 학습 분할 문항입니다.
#   - 하룻밤 안에 정책이 움직이도록 학습률 1e-3, 시작 시 확인 확률 0.7 로 둡니다 (설계는 3e-4, 0.9). 시드는 하나입니다.
set -Eeuo pipefail
trap 'echo "[fast] 실패: 줄 $LINENO 의 명령이 오류로 끝났습니다. 위의 메시지를 확인하세요." >&2' ERR

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for d in "${CODE_DIR:-}" "$PWD" "$HERE" "$PWD/steprl_code" "$HERE/steprl_code"; do
    if [ -n "$d" ] && [ -e "$d/vispec/steprl/run_extra.py" ]; then cd "$d"; break; fi
done
[ -e vispec/steprl/run_extra.py ] || { echo "[fast] vispec/steprl/run_extra.py 를 찾지 못했습니다. steprl_code/ 에서 실행하거나 CODE_DIR 을 지정하세요." >&2; exit 1; }

S=${S:-Qwen/Qwen2.5-VL-7B-Instruct}
L=${L:-Qwen/Qwen2.5-VL-32B-Instruct}
GPU=${GPU:-cuda:0}
OUT=${OUT:-vispec_data/steprl/v2}
CKPT=${CKPT:-rl_ckpt/steprl_fast}
DATA=${DATA:-mmmu,mathvista}
LIMIT_HI=${LIMIT_HI:-2048}
LIMITS=${LIMITS:-"--max-total-tokens $LIMIT_HI --max-steps 64"}
ALL=100000
N_CALIB=${N_CALIB:-40}
RUNS=${RUNS:-"1.0:0 0.3:0"}
TRAIN_HOURS=${TRAIN_HOURS:-10}
UPDATES=${UPDATES:-80}
EPISODES=${EPISODES:-48}
VAL_NUM=${VAL_NUM:-20}
VAL_EVERY=${VAL_EVERY:-10}
TRAIN_ARGS=${TRAIN_ARGS:-"--lr 1e-3 --init-p-check 0.7"}
PY=${PY:-python}
RUN_EXTRA=${RUN_EXTRA:-"$PY -m vispec.steprl.run_extra"}
TRAIN_CMD=${TRAIN_CMD:-"$PY -m vispec.steprl.train"}
export STEPRL_POOL=${STEPRL_POOL:-$OUT/pool/split.json}
WSFX=${WORKER:+.w${WORKER%/*}of${WORKER#*/}}
if [ -z "${MODEL_ARGS:-}" ]; then
    MODEL_ARGS="--small $S --large $L --device $GPU"
    MODEL_ARGS_DEFAULT=1
fi
A_DIRS=${A_DIRS:-$(for d in ${DATA//,/ }; do printf 'a_%s ' "$d"; done)}
A3B_DIRS=${A3B_DIRS:-$(for d in ${DATA//,/ }; do printf 'a3b_%s ' "$d"; done)}
TAU_FILE="$OUT/fast_tau.json"

# 폴더들의 기록 파일을 읽는 순서대로: 원본, 조각(shard), 다시 돌린 것. 뒤의 것이 우선합니다.
recs() {
    local d f
    for d in "$@"; do
        for f in "$OUT/$d"/records.jsonl "$OUT/$d"/records.shard*.jsonl "$OUT/$d"/records_z_*.jsonl; do
            [ -e "$f" ] && printf '%s ' "$f"
        done
    done
    return 0
}
ref_recs() { recs $A_DIRS b_ref; }   # 단독 모델 기록: 단계 A 것 (+ 있으면 b_ref)

need_inputs() {
    [ -e "$STEPRL_POOL" ] || { echo "[fast] 풀 분할 파일이 없습니다: $STEPRL_POOL (OUT 이 단계 A 때와 같은지 확인)" >&2; exit 1; }
    [ -n "$(recs $A_DIRS)" ] || { echo "[fast] 단계 A 의 기록이 없습니다: $OUT/{$A_DIRS} (OUT, A_DIRS 확인)" >&2; exit 1; }
    if [ -n "${MODEL_ARGS_DEFAULT:-}" ]; then
        echo "[fast] MODEL_ARGS 가 비어 있어 기본값을 씁니다: $MODEL_ARGS"
        echo "[fast] 단계 A 에서 다른 인자를 썼다면 중단하고 MODEL_ARGS 를 지정하세요."
    fi
}

# GPU 명령 하나를 로그와 함께 실행. 넷째 줄의 종료 코드 목록은 실패로 보지 않습니다 (124 = 시간 제한).
run_gpu() {  # run_gpu <이름> <괜찮은 종료 코드들> <명령...>
    local name=$1 ok=$2 code=0; shift 2
    mkdir -p "$OUT/logs"
    local log="$OUT/logs/fast_${name}${WSFX}.log"
    echo "[fast] $name 시작 ($(date '+%m-%d %H:%M')): $*" | tee -a "$log"
    if "$@" 2>&1 | tee -a "$log"; then code=0; else code=${PIPESTATUS[0]}; fi
    if [ "$code" -ne 0 ]; then
        if tail -n 5 "$log" | grep -q "no question left to run"; then
            echo "[fast] $name: 이 작업자 몫의 문항이 없습니다. 넘어갑니다."; return 0
        fi
        case " $ok " in *" $code "*) echo "[fast] $name: 시간 제한으로 멈췄습니다 ($(date '+%m-%d %H:%M'))."; return 0 ;; esac
        echo "[fast] 실패: $name (종료 코드 $code). 로그: $log" >&2
        exit "$code"
    fi
    echo "[fast] $name 완료 ($(date '+%m-%d %H:%M'))"
}

# --- 작은 계산들 (GPU 없음)
HELPER="${TMPDIR:-/tmp}/ppo_fast_helper.$$.py"
trap 'rm -f "$HELPER"' EXIT
cat > "$HELPER" <<'PYEOF'
import glob, json, os, random, sys


def read(paths):
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def usable(r, limit):
    """A single-model answer that was not cut off at a token limit below `limit`."""
    calls, lim = r.get("calls") or [], r.get("max_total_tokens", 0)
    return not (calls and calls[0]["new"] >= lim and lim < limit)


def auroc(pos, neg):
    """Probability that a value from `pos` is larger than one from `neg` (ties count half)."""
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def pick_tau(out, *records):
    rows = [r for r in read(records) if r["method"] == "score_all"]
    rows = list({r["id"]: r for r in rows}.values())
    rows = [r for r in rows if any(s.get("score") is not None for s in r.get("steps", []))]
    if len(rows) < 20:
        sys.exit("[fast] 점수 기록이 20문항 미만입니다 (%d). calib 이 끝났는지 확인하세요." % len(rows))
    lowest = [min(s["score"] for s in r["steps"] if s.get("score") is not None) for r in rows]
    wrong = [not r["correct"] for r in rows]
    scores = sorted(s["score"] for r in rows for s in r["steps"] if s.get("score") is not None)
    err = sum(wrong) / len(rows)
    target = min(max(err, 0.3), 0.7)
    ordered = sorted(lowest)
    tau = round(ordered[min(int(target * len(ordered)), len(ordered) - 1)], 1)
    touched = sum(v < tau for v in lowest) / len(lowest)
    if touched == 0.0:  # every lowest score sits on one value: step just above it
        tau = round(tau + 0.1, 1)
        touched = sum(v < tau for v in lowest) / len(lowest)
    a = auroc([-v for v, w in zip(lowest, wrong) if w], [-v for v, w in zip(lowest, wrong) if not w])
    q = lambda p: scores[min(int(p * len(scores)), len(scores) - 1)]  # noqa: E731
    info = {"tau": tau, "method": "fixed:%s" % tau, "n_questions": len(rows), "n_steps": len(scores),
            "s_error_rate": err, "questions_touched_at_tau": touched, "steps_below_tau": sum(s < tau for s in scores) / len(scores),
            "auroc_lowest_score_tells_s_wrong": a, "score_quantiles": {"10": q(0.1), "50": q(0.5), "90": q(0.9)},
            "source": "calib: 학습 분할 %d문항의 점수에서, 7B 의 오답률(%.0f%%, 30~70%% 로 제한)만큼의 문항을 건드리는 값. sweep 없이 정했다."
                      % (len(rows), 100 * err)}
    with open(out, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    print("[fast] 점수를 매긴 문항 %d, 단계 %d. 점수의 10/50/90%% 지점: %.1f / %.1f / %.1f" % (len(rows), len(scores), q(0.1), q(0.5), q(0.9)))
    print("[fast] 7B 오답률 %.0f%%, 최저 점수가 오답을 가려내는 AUROC %s" % (100 * err, "%.3f" % a if a is not None else "-"))
    print("[fast] 임계값 %s: 문항의 %.0f%%, 단계의 %.0f%% 가 이 값 아래 (%s)" % (tau, 100 * touched, 100 * info["steps_below_tau"], out))
    if a is not None and a < 0.6:
        print("[fast] 주의: 32B 의 점수가 7B 의 오답을 거의 가려내지 못합니다 (AUROC 0.6 미만). 진행하되 보고서에 적으세요.")


def manual_tau(out, tau):
    tau = float(tau)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"tau": tau, "method": "fixed:%s" % tau, "source": "TAU 로 직접 지정"}, f, indent=2, ensure_ascii=False)
    print("[fast] 임계값 %s (직접 지정)" % tau)


def tau_value(path):
    print(json.load(open(path, encoding="utf-8"))["method"].split(":", 1)[1])


def my_runs(runs, worker):
    items = runs.split()
    i, n = (int(x) for x in worker.split("/")) if worker else (0, 1)
    print(" ".join(r for k, r in enumerate(items) if k % n == i))


def train_rows(run_dir):
    rows = []
    for path in sorted(glob.glob(os.path.join(run_dir, "train_log*.jsonl"))):
        rows += list(read([path]))
    return rows


def updates_done(run_dir):
    print(len(train_rows(run_dir)))


def eval_ids(pool, datasets, limit, out, *records):
    """Validation questions that have a usable answer of both 7B alone and 32B alone."""
    items = json.load(open(pool, encoding="utf-8"))["items"]
    ds = set(datasets.split(","))
    have = {"s_only": {}, "l_only": {}}
    for r in read(records):
        if r["method"] in have:
            have[r["method"]][r["id"]] = r
    ids = [q for q, e in items.items() if e["dataset"] in ds and e["split"] == "val"
           and all(q in have[m] and usable(have[m][q], int(limit)) for m in have)]
    with open(out, "w", encoding="utf-8") as f:
        f.write("".join(q + "\n" for q in ids))
    print(len(ids))


def boot(fn, n, reps=2000, seed=0):
    rnd = random.Random(seed)
    vals = sorted(fn([rnd.randrange(n) for _ in range(n)]) for _ in range(reps))
    return vals[int(0.025 * reps)], vals[int(0.975 * reps) - 1]


def result(out_dir, ids_file, tau_file, ckpt, *records):
    """Every method on the same evaluation questions: accuracy, time, differences with 95% intervals."""
    ids = [l.strip() for l in open(ids_file, encoding="utf-8") if l.strip()]
    keep, by = set(ids), {}
    for r in read(records):
        if r["id"] in keep:
            by.setdefault(r["method"], {})[r["id"]] = r
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "eval_records.jsonl"), "w", encoding="utf-8") as f:
        for m in by:
            for r in by[m].values():
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tau = json.load(open(tau_file, encoding="utf-8"))
    fixed = tau["method"]
    order = [m for m in ("x3b_only", "s_only", fixed) if m in by] + sorted(m for m in by if m.startswith("policy:")) + ["l_only"]
    name = {"x3b_only": "3B 단독", "s_only": "7B 단독", "l_only": "32B 단독", fixed: "고정 임계값 %s" % tau["tau"]}
    lines = ["# PPO 평가 결과 (검증 분할)", "",
             "- 평가 문항: 7B 단독과 32B 단독 기록이 모두 있는 검증 분할 %d문항. 학습에는 쓰지 않은 문항이다." % len(ids),
             "- 임계값: %s" % tau.get("source", "-"),
             "- 정책은 고르지 않고 학습이 끝난(또는 시간 제한으로 멈춘) 시점의 마지막 것을 평가했다.",
             "- 구간은 같은 문항을 짝지은 부트스트랩 95% 구간이다. 테스트 분할은 쓰지 않았다.", "",
             "| 방법 | 문항 | 정답률 | 문항당 시간 | 32B 대비 속도 | 32B 와의 정답률 차이 | 고정 임계값과의 정답률 차이 | 고정 임계값 대비 시간 |",
             "|---|---|---|---|---|---|---|---|"]

    def paired(a, b):
        common = [q for q in ids if q in by.get(a, {}) and q in by.get(b, {})]
        return common, [by[a][q] for q in common], [by[b][q] for q in common]

    def acc_diff(a, b):
        common, x, y = paired(a, b)
        if a == b or len(common) < 5:
            return "-"
        d = [float(u["correct"]) - float(v["correct"]) for u, v in zip(x, y)]
        lo, hi = boot(lambda idx: sum(d[i] for i in idx) / len(idx), len(d))
        return "%+.1f%%p (%+.1f ~ %+.1f)" % (100 * sum(d) / len(d), 100 * lo, 100 * hi)

    def time_ratio(a, b):
        common, x, y = paired(a, b)
        if a == b or len(common) < 5:
            return "-"
        tx, ty = [u["wall"] for u in x], [v["wall"] for v in y]
        lo, hi = boot(lambda idx: sum(tx[i] for i in idx) / sum(ty[i] for i in idx), len(tx))
        return "%.2f배 (%.2f ~ %.2f)" % (sum(tx) / sum(ty), lo, hi)

    for m in order:
        rows = [by[m][q] for q in ids if q in by.get(m, {})]
        if not rows:
            continue
        acc, t = sum(r["correct"] for r in rows) / len(rows), sum(r["wall"] for r in rows) / len(rows)
        _, x, y = paired(m, "l_only")
        speed = "%.1f배" % (sum(v["wall"] for v in y) / sum(u["wall"] for u in x)) if x and m != "l_only" else "-"
        lines.append("| %s | %d | %.1f%% | %.1f초 | %s | %s | %s | %s |" % (
            name.get(m, m.replace("policy:", "PPO ")), len(rows), 100 * acc, t, speed, acc_diff(m, "l_only"),
            acc_diff(m, fixed) if m != "l_only" else "-", time_ratio(m, fixed) if fixed in by and m != "l_only" else "-"))
    lines += ["", "## 정책이 한 일", "",
              "풀이 단계마다 고른 행동의 비율이다. 고정 임계값 방식은 모든 단계에서 확인을 고른다.", "",
              "| 방법 | 단계 유형 | 단계 수 | 수락 | 확인 | 재작성 | 32B 가 쓴 단계 |", "|---|---|---|---|---|---|---|"]
    for m in [fixed] + sorted(x for x in by if x.startswith("policy:")):
        steps = [s for r in by.get(m, {}).values() for s in r.get("steps", [])]
        kinds = ["전체"] + sorted({s.get("type", "other") for s in steps})
        for kind in kinds:
            sel = [s for s in steps if kind == "전체" or s.get("type", "other") == kind]
            if not sel:
                continue
            share = lambda key, val: 100 * sum(s.get(key) == val for s in sel) / len(sel)  # noqa: E731
            lines.append("| %s | %s | %d | %.0f%% | %.0f%% | %.0f%% | %.0f%% |" % (
                name.get(m, m.replace("policy:", "PPO ")), kind, len(sel), share("action", "accept"), share("action", "check"),
                share("action", "rewrite"), share("by", "L")))
    lines += ["", "## 학습", "", "| 학습 | 평가한 정책의 업데이트 수 | 마지막 학습 정답률 | 마지막 시간 비 | 마지막 행동 분포 |", "|---|---|---|---|---|"]
    for d in sorted(glob.glob(os.path.join(ckpt, "lam*_s*", ""))):
        rows = train_rows(d)
        info = os.path.join(d, "eval_info.json")
        n_eval = json.load(open(info))["updates"] if os.path.exists(info) else "-"
        if rows:
            dist = ", ".join("%s %.0f%%" % (k, 100 * v) for k, v in rows[-1].get("action_dist", {}).items())
            lines.append("| %s | %s | %.3f | %.3f | %s |" % (os.path.basename(d.rstrip("/")), n_eval, rows[-1]["acc"],
                                                         rows[-1]["time_ratio"], dist))
    text = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "RESULT.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print("[fast] 결과 문서: %s" % os.path.join(out_dir, "RESULT.md"))


def status(out, ckpt, updates):
    print("== 기록 (폴더: 방법별 문항 수)")
    for d in sorted(glob.glob(os.path.join(out, "*", ""))):
        files = sorted(glob.glob(os.path.join(d, "records*.jsonl")))
        if not files:
            continue
        seen = {}
        for r in read(files):
            seen.setdefault(r["method"], set()).add(r["id"])
        print("  %-22s %s" % (os.path.basename(d.rstrip("/")), ", ".join("%s %d" % (m, len(v)) for m, v in sorted(seen.items()))))
    path = os.path.join(out, "fast_tau.json")
    if os.path.exists(path):
        t = json.load(open(path, encoding="utf-8"))
        print("== 임계값: %s (%s)" % (t["tau"], t.get("source", "-")))
    print("== 학습")
    runs = [d for d in sorted(glob.glob(os.path.join(ckpt, "lam*_s*", "")))]
    if not runs:
        print("  아직 없음")
    for d in runs:
        rows = train_rows(d)
        if not rows:
            print("  %-12s 아직 첫 업데이트 전" % os.path.basename(d.rstrip("/")))
            continue
        last, recent = rows[-1], rows[-5:]
        per = sum(r.get("new_gpu_seconds", 0.0) for r in recent) / len(recent)
        dist = ", ".join("%s %.0f%%" % (k, 100 * v) for k, v in last.get("action_dist", {}).items())
        print("  %-12s 업데이트 %d (상한 %s), 학습 정답률 %.3f, 시간 비 %.3f, 행동: %s" % (
            os.path.basename(d.rstrip("/")), len(rows), updates, last["acc"], last["time_ratio"], dist))
        print("               최근 업데이트 하나에 GPU 계산 약 %.0f분" % (per / 60))
        vals = [r for r in rows if "val_objective" in r]
        if vals:
            v = vals[-1]
            print("               마지막 중간 점검: 정답률 %.3f, 시간 비 %.3f" % (v["val_acc"], v["val_time_ratio"]))


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
PYEOF
helper() { $PY "$HELPER" "$@"; }

do_calib() {
    need_inputs
    if [ -n "${TAU:-}" ]; then helper manual_tau "$TAU_FILE" "$TAU"; return 0; fi
    run_gpu calib "" $RUN_EXTRA $MODEL_ARGS $LIMITS --datasets "$DATA" --split train --num "$N_CALIB" \
        --methods score_all --out "$OUT/fast_calib"
    helper pick_tau "$TAU_FILE" $(recs fast_calib)
}

do_smoke() {
    need_inputs
    local dir="$CKPT/_smoke.$(date +%s)" spec
    run_gpu smoke_train "" $TRAIN_CMD $MODEL_ARGS $LIMITS --datasets "$DATA" --lam 0.3 --seed 0 --tau 7 \
        --t-ref-from $(ref_recs) --s-ref $(ref_recs) --updates 1 --episodes 4 --val-num 2 --val-every 1 $TRAIN_ARGS \
        --save-dir "$dir"
    [ -e "$dir/policy_last.pt" ] || { echo "[fast] 작은 학습이 정책 파일을 남기지 않았습니다: $dir" >&2; exit 1; }
    spec="policy:$dir/policy_last.pt"
    run_gpu smoke_eval "" $RUN_EXTRA $MODEL_ARGS $LIMITS --datasets "$DATA" --split val --num 2 \
        --methods "$spec,fixed:7" --alias "$spec=policy:smoke" --out "$dir/eval"
    echo "[fast] smoke 통과: 학습과 평가 코드가 이 서버에서 돕니다."
}

do_train() {
    need_inputs
    [ -e "$TAU_FILE" ] || { echo "[fast] 임계값이 없습니다. 먼저 calib 을 실행하거나 TAU=<값> calib 으로 지정하세요." >&2; exit 1; }
    local run lam seed dir done_n resume left
    for run in $(helper my_runs "$RUNS" "${WORKER:-}"); do
        lam=${run%:*}; seed=${run#*:}; dir="$CKPT/lam${lam}_s${seed}"
        mkdir -p "$dir"
        done_n=$(helper updates_done "$dir"); resume=""; left=$UPDATES
        if [ -e "$dir/eval_info.json" ]; then
            echo "[fast] 학습 lam=$lam seed=$seed: 이미 평가에 넘긴 학습입니다. 건너뜁니다."
            continue
        fi
        if [ "$done_n" -gt 0 ] && [ -e "$dir/policy_last.pt" ]; then
            # 끊긴 학습은 마지막 정책에서 이어 갑니다. 지난 로그는 옆으로 옮깁니다 (업데이트 번호가 다시 1부터 시작하므로).
            left=$((UPDATES - done_n))
            [ "$left" -gt 0 ] || { echo "[fast] 학습 lam=$lam seed=$seed: 업데이트 상한까지 끝났습니다."; continue; }
            if [ -e "$dir/train_log.jsonl" ]; then mv "$dir/train_log.jsonl" "$dir/train_log.part$(date +%s).jsonl"; fi
            resume="--resume $dir/policy_last.pt"
            echo "[fast] 학습 lam=$lam seed=$seed: 업데이트 $done_n 회 뒤에서 이어 갑니다 (남은 상한 $left 회)."
        fi
        run_gpu "train_lam${lam}_s${seed}" "124 137" timeout -k 60 "${TRAIN_HOURS}h" $TRAIN_CMD $MODEL_ARGS $LIMITS \
            --datasets "$DATA" --lam "$lam" --seed "$seed" --tau-from "$TAU_FILE" --t-ref-from $(ref_recs) --s-ref $(ref_recs) \
            --updates "$left" --episodes "$EPISODES" --val-num "$VAL_NUM" --val-every "$VAL_EVERY" $TRAIN_ARGS $resume \
            --save-dir "$dir"
        [ -e "$dir/policy_last.pt" ] || { echo "[fast] 학습 lam=$lam seed=$seed 이 정책 파일을 남기지 못했습니다 (첫 업데이트 전에 멈춤)." >&2; exit 1; }
    done
    echo "[fast] 이 작업자의 학습이 끝났습니다."
}

do_eval() {
    need_inputs
    [ -e "$TAU_FILE" ] || { echo "[fast] 임계값이 없습니다. 먼저 calib 을 실행하세요." >&2; exit 1; }
    local tau ids n run lam seed dir spec
    tau=$(helper tau_value "$TAU_FILE")
    mkdir -p "$OUT/fast_eval_fixed"
    ids="$OUT/fast_eval_fixed/ids$WSFX.txt"
    n=$(helper eval_ids "$STEPRL_POOL" "$DATA" "$LIMIT_HI" "$ids" $(ref_recs))
    echo "[fast] 평가 문항: 7B 와 32B 단독 기록이 모두 있는 검증 분할 $n 문항"
    [ "$n" -ge 20 ] || { echo "[fast] 평가 문항이 20개 미만입니다. 단계 A 의 32B 기록(a_<과제>)이 OUT 에 있는지 확인하세요." >&2; exit 1; }
    for run in $(helper my_runs "$RUNS" "${WORKER:-}"); do
        lam=${run%:*}; seed=${run#*:}; dir="$CKPT/lam${lam}_s${seed}"
        [ -e "$dir/policy_last.pt" ] || { echo "[fast] 평가 lam=$lam seed=$seed: 정책 파일이 없어 건너뜁니다."; continue; }
        if [ ! -e "$dir/policy_eval.pt" ]; then   # 평가할 정책을 이 시점의 것으로 고정
            cp "$dir/policy_last.pt" "$dir/policy_eval.pt"
            echo "{\"updates\": $(helper updates_done "$dir")}" > "$dir/eval_info.json"
        fi
        spec="policy:$dir/policy_eval.pt"
        run_gpu "eval_lam${lam}_s${seed}" "" $RUN_EXTRA $MODEL_ARGS $LIMITS --datasets "$DATA" --split val --num $ALL \
            --ids-file "$ids" --methods "$spec" --alias "$spec=policy:lam${lam}_s${seed}" --out "$OUT/fast_eval_lam${lam}_s${seed}"
    done
    run_gpu eval_fixed "" $RUN_EXTRA $MODEL_ARGS $LIMITS ${WORKER:+--shard $WORKER} --datasets "$DATA" --split val --num $ALL \
        --ids-file "$ids" --methods "fixed:$tau" --out "$OUT/fast_eval_fixed"
    echo "[fast] 이 작업자의 평가가 끝났습니다. 모든 작업자가 끝나면 report 를 실행하세요."
}

do_report() {
    [ -e "$TAU_FILE" ] || { echo "[fast] 임계값이 없습니다." >&2; exit 1; }
    local tau ids evals d out="$OUT/fast_report"
    tau=$(helper tau_value "$TAU_FILE")
    mkdir -p "$out"
    ids="$out/ids.txt"
    helper eval_ids "$STEPRL_POOL" "$DATA" "$LIMIT_HI" "$ids" $(ref_recs) > /dev/null
    evals=""
    for d in "$OUT"/fast_eval_fixed "$OUT"/fast_eval_lam*; do
        if [ -d "$d" ]; then evals="$evals $(basename "$d")"; fi
    done
    [ -n "$(recs $evals)" ] || { echo "[fast] 평가 기록이 없습니다. 먼저 eval 을 실행하세요." >&2; exit 1; }
    helper result "$out" "$ids" "$TAU_FILE" "$CKPT" $(ref_recs) $(recs $A3B_DIRS $evals)
    # 아래 둘은 있으면 좋은 것이라 실패해도 멈추지 않습니다.
    $PY -m vispec.steprl.report --ref "fixed:$tau" --records "$out/eval_records.jsonl" --out "$out/report" > /dev/null 2>&1 \
        || echo "[fast] 참고: 상세 리포트(report.py)는 만들지 못했습니다. RESULT.md 는 그대로 쓸 수 있습니다."
    rm -f "$out/report/tau_star.json"   # 임계값이 하나뿐이라 report.py 가 고른 기준 임계값은 의미가 없습니다
    $PY -m vispec.steprl.plots --records "$out/eval_records.jsonl" --out "$out/figures" > /dev/null 2>&1 \
        || echo "[fast] 참고: 그림(plots.py)은 만들지 못했습니다 (matplotlib 이 없을 수 있습니다)."
}

[ $# -gt 0 ] || { sed -n '2,15p' "$0"; exit 0; }
for cmd in "$@"; do
    case "$cmd" in
    calib) do_calib ;;
    smoke) do_smoke ;;
    train) do_train ;;
    eval) do_eval ;;
    report) do_report ;;
    status) helper status "$OUT" "$CKPT" "$UPDATES" ;;
    *) echo "[fast] 모르는 명령: $cmd (calib, smoke, train, eval, report, status 중 하나)" >&2; exit 1 ;;
    esac
done
