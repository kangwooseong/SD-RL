"""Gates of README.md "실험 시작 전 체크리스트" steps 0-3 from the runs of checklist.sh.

    python checklist/report.py --run-root vispec_data/checklist/main --gate 0

Writes <run-root>/gate_stage<k>.json and rebuilds <run-root>/summary.md from every gate
file that exists. Exit code: 0 = pass or warn (the next stage may start), 1 = fail,
2 = a required run is missing or incomplete.

Throughput and speedup follow vispec/evaluation/speed.py: per-prompt tokens / wall time,
averaged over prompts; ViSpec tokens are the reported new_tokens, baseline tokens are the
re-tokenized answer minus BOS; speedup = ViSpec mean / baseline mean. tau is the mean
accepted draft tokens per cycle (the bonus token is not counted), pooled over cycles.

Thresholds (README: "수치는 권장값이며 팀에서 조정할 수 있습니다"):
  step 0  CV of the repeated-run throughput <= 3 %
  step 1  T=0: tau within 10 % of the paper (hardware independent) or fail;
          speedup >= 85 % of the paper pass, >= 60 % warn (different GPU), below fail.
          T=1 is run once and only reported (warn at most).
  step 2  outputs: every configuration is run 3 times; the text and the acceptance-length
          sequence are compared per prompt. Fail when no run of (b) (or of (c))
          reproduces any run of (a) on a prompt. When the runs overlap but the majorities
          differ, or single runs deviate from their own configuration (process-to-process
          nondeterminism, seen once in the smoke test), the result is only a warning.
          Throughput: sigma is the step-0 ViSpec CV (README: the step-0 SD is the error
          range). The median of the 3 run means of each configuration is compared; a
          largest difference <= min(2 sigma, 3 %) passes, <= 3 % warns, more fails. A
          configuration whose own CV exceeds 3 % fails (noisy repeats: rerun), above
          max(3 sigma, 1 %) warns. The reported 95 % interval is a Student t interval
          over run means (run-level shifts dominate the noise).
  step 3  verification slower than drafting, tokens/cycle within 5 % of tau + 1.

Informational (no gate): at T=0 the ViSpec and Target texts of stage 0 are compared per
prompt; README step 7 uses this count as its reference. Upstream ViSpec appends the whole
accepted path before it checks for EOS, so a ViSpec text can end with tokens the Target
never produced ("Target text is a prefix").
"""

import argparse
import glob
import json
import os
import sys
from collections import Counter

import numpy as np

BASE_MODEL = "llava-hf/llava-v1.6-vicuna-7b-hf"
DATASET_TITLES = {"coco_caption": "COCO Caption", "sqa": "ScienceQA", "textvqa": "TextVQA"}
# ViSpec Table 1, LLaVA-v1.6-Vicuna-7B: (tau, speedup). T=0 is also in README_ViSpec.md.
PAPER = {
    0.0: {"coco_caption": (3.30, 3.22), "sqa": (2.86, 2.37), "textvqa": (2.95, 2.90)},
    1.0: {"coco_caption": (2.36, 3.05), "sqa": (2.06, 2.20), "textvqa": (1.78, 1.93)},
}
CV_LIMIT = 3.0  # %
TAU_TOL = {0.0: 0.10, 1.0: 0.15}
SPEEDUP_PASS, SPEEDUP_WARN = 0.85, 0.60
DIFF_WARN = 3.0  # %
TOKENS_PER_CYCLE_TOL = 0.05
REPEATS = (1, 2, 3)
CONFIGS = ("orig", "branch", "fixed")
PAIRS = {"branch_vs_orig": ("branch", "orig"), "fixed_vs_orig": ("fixed", "orig"), "fixed_vs_branch": ("fixed", "branch")}
T975 = {2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306}  # two-sided 95 % Student t
# every run of the default ViSpec configuration at T=0 (same computation if the hooks are inert)
DEFAULT_T0_RUNS = (
    [f"s0_vispec_r{i}" for i in REPEATS]
    + [f"s2_{c}_r{i}" for c in CONFIGS for i in REPEATS]
    + ["s3_profile"]
)
ORDER = {"pass": 0, "warn": 1, "fail": 2, "missing": 3}

_tokenizer = None


def tokenizer():
    global _tokenizer
    if _tokenizer is None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from transformers import AutoTokenizer

        _tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    return _tokenizer


def worst(statuses):
    return max(statuses, key=ORDER.get) if statuses else "missing"


# --------------------------------------------------------------------------- runs
def load_run(run_root, dataset, label, expected):
    """Per-prompt records of one run, or None when it is missing or incomplete."""
    folder = os.path.join(run_root, dataset, label)
    files = glob.glob(os.path.join(folder, "*.jsonl"))
    if len(files) != 1 or not os.path.exists(os.path.join(folder, "run_meta.json")):
        return None
    with open(os.path.join(folder, "run_meta.json")) as f:
        meta = json.load(f)
    rows = {}
    with open(files[0]) as f:
        for line in f:
            row = json.loads(line)
            rows[str(row["question_id"])] = row["choices"][0]
    if len(rows) != expected:
        return None
    baseline = meta["script"] == "baseline"
    speed, texts, accept, cycles = {}, {}, {}, []
    for qid, choice in rows.items():
        text = choice["turns"][0]
        texts[qid] = text
        seconds = sum(choice["wall_time"])
        if baseline:
            tokens = len(tokenizer()(text).input_ids) - 1
        else:
            tokens = sum(choice["new_tokens"])
            accept[qid] = tuple(choice["acceptance_length"])
            cycles += choice["acceptance_length"]
        speed[qid] = tokens / seconds
    return {
        "label": label,
        "meta": meta,
        "speed": speed,
        "texts": texts,
        "accept": accept,
        "tok_s": float(np.mean(list(speed.values()))),
        "tau": float(np.mean(cycles)) if cycles else None,
    }


def load_runs(run_root, dataset, labels, expected):
    runs = [load_run(run_root, dataset, label, expected) for label in labels]
    missing = [label for label, run in zip(labels, runs) if run is None]
    return runs, missing


def repeat_stats(runs):
    values = np.array([r["tok_s"] for r in runs])
    mean = float(values.mean())
    std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    return {"runs": [round(float(v), 3) for v in values], "mean": mean, "std": std, "cv_pct": 100 * std / mean}


def text_mismatch(reference, run):
    return sum(1 for qid, text in reference["texts"].items() if run["texts"].get(qid) != text)


def majority(runs, field, qid):
    """(most common value of runs[*][field][qid], its count)."""
    return Counter(r[field][qid] for r in runs).most_common(1)[0]


def compare_configs(groups, field):
    """Deviations inside each configuration, and differences of (b), (c) from (a).

    A run deviates on a prompt when its value differs from the majority value of its own
    configuration. (b) or (c) differs systematically on a prompt when none of its runs
    reproduces any run of (a): with inert hooks that needs every run of the configuration
    to deviate. When the values overlap but the majorities differ (or one side has no
    majority) the prompt is inconclusive: two deviating processes on one side suffice.
    """
    qids = sorted(groups["orig"][0][field])
    deviations = {c: [0] * len(runs) for c, runs in groups.items()}
    systematic = {c: [] for c in groups if c != "orig"}
    inconclusive = {c: [] for c in groups if c != "orig"}
    for qid in qids:
        values = {c: [r[field][qid] for r in runs] for c, runs in groups.items()}
        top = {}
        for c, vals in values.items():
            value, count = Counter(vals).most_common(1)[0]
            top[c] = value if count >= 2 else None
            for i, v in enumerate(vals):
                deviations[c][i] += int(v != value)
        reference = set(values["orig"])
        for c in systematic:
            if reference.isdisjoint(values[c]):
                systematic[c].append(qid)
            elif top[c] is None or top["orig"] is None or top[c] != top["orig"]:
                inconclusive[c].append(qid)
    return {"deviations_per_run": deviations, "systematic": systematic, "inconclusive": inconclusive}


def determinism(run_root, dataset, expected):
    """Agreement of every default-configuration T=0 ViSpec run of one dataset."""
    runs = [r for r in (load_run(run_root, dataset, label, expected) for label in DEFAULT_T0_RUNS) if r]
    if len(runs) < 2:
        return None
    out = {"runs": [r["label"] for r in runs], "gpus": sorted({r["meta"]["env"]["cuda_visible_devices"] for r in runs})}
    for field in ("texts", "accept"):
        per_run = [0] * len(runs)
        prompts = 0
        for qid in sorted(runs[0][field]):
            value, _ = majority(runs, field, qid)
            deviating = [r[field][qid] != value for r in runs]
            prompts += int(any(deviating))
            for i, d in enumerate(deviating):
                per_run[i] += int(d)
        out[field] = {
            "deviating_prompt_runs": sum(per_run),
            "prompts_with_deviation": prompts,
            "runs_with_deviation": {runs[i]["label"]: n for i, n in enumerate(per_run) if n},
        }
    return out


def ratio_t_interval(numerator_runs, denominator_runs):
    """Ratio of run-mean throughput with a 95 % Student t interval over run means.

    A whole process tends to be faster or slower on every prompt, so the noise of a
    configuration effect is carried by the run means, not by the prompts. Log scale,
    pooled within-configuration SD, df = n1 + n2 - 2.
    """
    a = np.log([r["tok_s"] for r in numerator_runs])
    b = np.log([r["tok_s"] for r in denominator_runs])
    df = len(a) + len(b) - 2
    d = a.mean() - b.mean()
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / df)
    half = T975[df] * sp * np.sqrt(1.0 / len(a) + 1.0 / len(b))
    return float(np.exp(d)), [float(np.exp(d - half)), float(np.exp(d + half))]


def majority_texts(runs):
    """Per prompt, the most common text over the runs (all different: the earliest run's)."""
    return {qid: Counter(r["texts"][qid] for r in runs).most_common(1)[0][0] for qid in runs[0]["texts"]}


def target_agreement(vispec_runs, baseline_runs):
    """T=0 ViSpec text vs Target text per prompt, each the majority over its stage-0 runs (a
    single Target-only process was seen to flip near-tie prompts on ScienceQA), and the
    speedup on the prompts whose texts are identical."""
    v, b = majority_texts(vispec_runs), majority_texts(baseline_runs)
    same = [q for q in v if v[q] == b[q]]
    prefix = [q for q in v if v[q] != b[q] and v[q].startswith(b[q])]
    other = [q for q in v if v[q] != b[q] and not v[q].startswith(b[q])]
    matched = None
    if same:
        vs = np.mean([[r["speed"][q] for q in same] for r in vispec_runs])
        bs = np.mean([[r["speed"][q] for q in same] for r in baseline_runs])
        matched = float(vs / bs)
    unstable = {name: [q for q in runs[0]["texts"] if len({r["texts"][q] for r in runs}) > 1]
                for name, runs in (("target", baseline_runs), ("vispec", vispec_runs))}
    return {"same": len(same), "target_prefix": len(prefix), "other": len(other),
            "prefix_ids": prefix, "other_ids": other, "speedup_same_texts": matched,
            "target_unstable_ids": unstable["target"], "vispec_unstable_ids": unstable["vispec"]}


# --------------------------------------------------------------------------- gates
def gate0(run_root, datasets, expected):
    out = {}
    for ds in datasets:
        vis, miss_v = load_runs(run_root, ds, [f"s0_vispec_r{i}" for i in REPEATS], expected)
        base, miss_b = load_runs(run_root, ds, [f"s0_baseline_r{i}" for i in REPEATS], expected)
        if miss_v or miss_b:
            out[ds] = {"status": "missing", "missing": miss_v + miss_b}
            continue
        v, b = repeat_stats(vis), repeat_stats(base)
        out[ds] = {
            "status": "pass" if max(v["cv_pct"], b["cv_pct"]) <= CV_LIMIT else "fail",
            "vispec": v,
            "baseline": b,
            "vispec_text_mismatch_vs_r1": [text_mismatch(vis[0], r) for r in vis[1:]],
            "baseline_text_mismatch_vs_r1": [text_mismatch(base[0], r) for r in base[1:]],
            "env": vis[0]["meta"]["env"],
            "gpu": vis[0]["meta"]["gpu"],
        }
    return out


def reproduction(dataset, temperature, vis, base):
    tau = float(np.mean([r["tau"] for r in vis]))
    speedup = float(np.mean([r["tok_s"] for r in vis]) / np.mean([r["tok_s"] for r in base]))
    paper_tau, paper_speedup = PAPER[temperature][dataset]
    tau_ok = abs(tau / paper_tau - 1) <= TAU_TOL[temperature]
    ratio = speedup / paper_speedup
    speed_status = "pass" if ratio >= SPEEDUP_PASS else "warn" if ratio >= SPEEDUP_WARN else "fail"
    status = worst(["pass" if tau_ok else "fail", speed_status])
    if temperature > 0 and status == "fail":
        status = "warn"  # T=1 is run once; reported, not a stop condition
    return {
        "status": status,
        "tau": tau,
        "paper_tau": paper_tau,
        "tau_ratio": tau / paper_tau,
        "vispec_tok_s": float(np.mean([r["tok_s"] for r in vis])),
        "baseline_tok_s": float(np.mean([r["tok_s"] for r in base])),
        "speedup": speedup,
        "paper_speedup": paper_speedup,
        "speedup_ratio": ratio,
    }


def gate1(run_root, datasets, expected):
    out = {}
    for ds in datasets:
        vis0, m1 = load_runs(run_root, ds, [f"s0_vispec_r{i}" for i in REPEATS], expected)
        base0, m2 = load_runs(run_root, ds, [f"s0_baseline_r{i}" for i in REPEATS], expected)
        vis1, m3 = load_runs(run_root, ds, ["s1_vispec_t1"], expected)
        base1, m4 = load_runs(run_root, ds, ["s1_baseline_t1"], expected)
        if m1 or m2 or m3 or m4:
            out[ds] = {"status": "missing", "missing": m1 + m2 + m3 + m4}
            continue
        t0 = reproduction(ds, 0.0, vis0, base0)
        t1 = reproduction(ds, 1.0, vis1, base1)
        out[ds] = {"status": worst([t0["status"], t1["status"]]), "t0": t0, "t1": t1,
                   "t0_target_agreement": target_agreement(vis0, base0)}
    return out


def gate2(run_root, datasets, expected):
    step0 = read_gate(run_root, 0)
    out = {}
    for ds in datasets:
        groups, missing = {}, []
        for config in CONFIGS:
            groups[config], miss = load_runs(run_root, ds, [f"s2_{config}_r{i}" for i in REPEATS], expected)
            missing += miss
        step0_vispec = ((step0 or {}).get("datasets", {}).get(ds) or {}).get("vispec")
        if step0_vispec is None:
            missing.append(gate_path(run_root, 0))
        if missing:
            out[ds] = {"status": "missing", "missing": missing}
            continue
        reference = groups["orig"][0]

        compared = {field: compare_configs(groups, field) for field in ("texts", "accept")}
        systematic = sum(len(v) for c in compared.values() for v in c["systematic"].values())
        inconclusive = sum(len(v) for c in compared.values() for v in c["inconclusive"].values())
        sporadic = sum(sum(v) for c in compared.values() for v in c["deviations_per_run"].values())
        text_status = "fail" if systematic else "warn" if inconclusive or sporadic else "pass"

        sigma = step0_vispec["cv_pct"]  # README step 0: the step-0 SD is the error range
        stats = {}
        for c, runs in groups.items():
            st = repeat_stats(runs)
            values = [r["tok_s"] for r in runs]
            st["median"] = float(np.median(values))
            st["farthest_run"] = runs[int(np.argmax([abs(v - st["median"]) for v in values]))]["label"]
            stats[c] = st
        diffs = {}
        for name, (x, y) in PAIRS.items():
            ratio, ci = ratio_t_interval(groups[x], groups[y])
            diffs[name] = {
                "median_pct": 100 * (stats[x]["median"] / stats[y]["median"] - 1),
                "mean_pct": 100 * (ratio - 1),
                "ci95_pct": [100 * (ci[0] - 1), 100 * (ci[1] - 1)],
            }
        largest = max(abs(d["median_pct"]) for d in diffs.values())
        pass_limit = min(2 * sigma, DIFF_WARN)
        speed_status = "pass" if largest <= pass_limit else "warn" if largest <= DIFF_WARN else "fail"
        noisy = {c: s["farthest_run"] for c, s in stats.items() if s["cv_pct"] > CV_LIMIT}
        erratic = {c: s["farthest_run"] for c, s in stats.items() if s["cv_pct"] > max(3 * sigma, 1.0)}
        if noisy:
            speed_status = "fail"  # unstable measurement: delete the farthest run and resume
        elif erratic and speed_status == "pass":
            speed_status = "warn"
        out[ds] = {
            "status": worst([text_status, speed_status]),
            "text_status": text_status,
            "speed_status": speed_status,
            "outputs": compared,
            "text_mismatch_vs_orig_r1": {c: [text_mismatch(reference, r) for r in runs] for c, runs in groups.items()},
            "throughput": stats,
            "diff": diffs,
            "sigma_pct": sigma,
            "pass_limit_pct": pass_limit,
            "largest_median_diff_pct": largest,
            "noisy_configs": noisy,
            "erratic_configs": erratic,
            "determinism": determinism(run_root, ds, expected),
        }
    return out


def gate3(run_root, datasets, expected):
    out = {}
    for ds in datasets:
        runs, missing = load_runs(run_root, ds, ["s3_profile"], expected)
        vis0, miss0 = load_runs(run_root, ds, [f"s0_vispec_r{i}" for i in REPEATS], expected)
        path = os.path.join(run_root, ds, "s3_profile", "profile_vispec.json")
        if missing or miss0 or not os.path.exists(path):
            out[ds] = {"status": "missing", "missing": missing + miss0 + ([] if os.path.exists(path) else [path])}
            continue
        with open(path) as f:
            prof = json.load(f)
        tau = float(np.mean([r["tau"] for r in vis0]))
        draft, verify = prof["draft_ms_per_cycle"], prof["verify_ms_per_cycle"]
        cycle_ratio = prof["tokens_per_cycle"] / (tau + 1)
        ok = verify > draft and abs(cycle_ratio - 1) <= TOKENS_PER_CYCLE_TOL
        out[ds] = {
            "status": "pass" if ok else "warn",
            "draft_ms": draft,
            "verify_ms": verify,
            "draft_share_pct": 100 * draft / (draft + verify),
            "tokens_per_cycle": prof["tokens_per_cycle"],
            "tau_plus_1": tau + 1,
            "tokens_per_cycle_ratio": cycle_ratio,
            "mean_depth": prof["mean_depth"],
            "mean_size": prof["mean_size"],
            "profile_text_mismatch_vs_s0": text_mismatch(vis0[0], runs[0]),
            "determinism": determinism(run_root, ds, expected),
        }
    return out


GATES = {0: gate0, 1: gate1, 2: gate2, 3: gate3}
TITLES = {
    0: "0. 측정 조건 고정",
    1: "1. ViSpec 재현",
    2: "2. RL 훅이 원본 동작을 바꾸지 않는지",
    3: "3. 시간 분해",
}


# --------------------------------------------------------------------------- output
def gate_path(run_root, stage):
    return os.path.join(run_root, f"gate_stage{stage}.json")


def read_gate(run_root, stage):
    path = gate_path(run_root, stage)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def signed(value, digits=2):
    return f"{value:+.{digits}f}"


def determinism_lines(gate, title):
    rows = [(ds, d["determinism"]) for ds, d in gate["datasets"].items() if d.get("determinism")]
    if not rows:
        return []
    lines = [f"### {title}", "",
             "기본 설정(깊이 3, 후보 30, T=0)으로 돌린 모든 실행을 문항마다 다수결 출력과 비교했습니다. "
             "같은 계산이라면 모두 같아야 합니다.", "",
             "| 데이터셋 | GPU | 실행 수 | 출력이 다른 실행·문항 | 그런 문항 | 수락 길이 열이 다른 실행·문항 | 그런 문항 | 벗어난 실행 (문항 수) |",
             "|---|---|---|---|---|---|---|---|"]
    for ds, d in rows:
        t, a = d["texts"], d["accept"]
        where = ", ".join(f"{k} ({v})" for k, v in a["runs_with_deviation"].items()) or "없음"
        lines.append(
            f"| {DATASET_TITLES[ds]} | {','.join(d['gpus'])} | {len(d['runs'])} | {t['deviating_prompt_runs']} | "
            f"{t['prompts_with_deviation']} | {a['deviating_prompt_runs']} | {a['prompts_with_deviation']} | {where} |"
        )
    lines.append("")
    return lines


def shown_path(path):
    """Path relative to the repository root when it lies inside it (no user paths in reports)."""
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.abspath(path)
    return os.path.relpath(path, repo) if path.startswith(repo + os.sep) else path


def render(run_root):
    lines = ["# 실험 시작 전 체크리스트 0~3 결과", "", f"- 결과 폴더: `{shown_path(run_root)}`"]
    gates = {k: read_gate(run_root, k) for k in GATES}
    g0 = gates[0]
    if g0:
        any_ds = next((d for d in g0["datasets"].values() if "env" in d), None)
        if any_ds:
            env, gpu = any_ds["env"], any_ds["gpu"]
            lines.append(
                f"- 환경: {env['host']}, {gpu['name']}, PyTorch {env['torch']}, transformers "
                f"{env['transformers']}, CUDA {env['cuda']}, Python {env['python']}"
            )
        if g0.get("smoke"):
            lines.append(f"- 스모크 실행(문항 {g0['expected']}개)이라 판정은 참고용입니다.")
    lines.append("")
    lines.append("| 단계 | 판정 |")
    lines.append("|---|---|")
    for k, gate in gates.items():
        lines.append(f"| {TITLES[k]} | {gate['status'] if gate else '아직 없음'} |")
    lines.append("")

    if g0:
        lines += [f"## {TITLES[0]}", "", "같은 설정을 같은 GPU에서 3회 반복한 처리량(tok/s)입니다. 기준은 편차 3% 이내입니다.", "",
                  "| 데이터셋 | GPU | ViSpec 3회 | 평균 | 편차 % | Target 단독 3회 | 평균 | 편차 % | 반복 간 출력 불일치 | 판정 |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for ds, d in g0["datasets"].items():
            if d["status"] == "missing":
                lines.append(f"| {DATASET_TITLES[ds]} | | | | | | | | | 누락: {', '.join(d['missing'])} |")
                continue
            v, b = d["vispec"], d["baseline"]
            lines.append(
                f"| {DATASET_TITLES[ds]} | {d['env']['cuda_visible_devices']} | {', '.join(f'{x:.2f}' for x in v['runs'])} | "
                f"{v['mean']:.2f} | {v['cv_pct']:.2f} | {', '.join(f'{x:.2f}' for x in b['runs'])} | {b['mean']:.2f} | "
                f"{b['cv_pct']:.2f} | ViSpec {max(d['vispec_text_mismatch_vs_r1'])}, Target {max(d['baseline_text_mismatch_vs_r1'])} | {d['status']} |"
            )
        lines.append("")

    g1 = gates[1]
    if g1:
        lines += [f"## {TITLES[1]}", "",
                  "논문 값은 ViSpec Table 1 (LLaVA-v1.6-Vicuna-7B)입니다. 수락 길이는 하드웨어와 무관하고, 배율은 GPU에 따라 달라집니다.", "",
                  "| 데이터셋 | T | 수락 길이 | 논문 | 비 | Target tok/s | ViSpec tok/s | 배율 | 논문 배율 | 비 | 판정 |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for ds, d in g1["datasets"].items():
            if d["status"] == "missing":
                lines.append(f"| {DATASET_TITLES[ds]} | | | | | | | | | | 누락: {', '.join(d['missing'])} |")
                continue
            for temp, key in ((0, "t0"), (1, "t1")):
                r = d[key]
                lines.append(
                    f"| {DATASET_TITLES[ds]} | {temp} | {r['tau']:.2f} | {r['paper_tau']:.2f} | {r['tau_ratio']:.2f} | "
                    f"{r['baseline_tok_s']:.2f} | {r['vispec_tok_s']:.2f} | x{r['speedup']:.2f} | x{r['paper_speedup']:.2f} | "
                    f"{r['speedup_ratio']:.2f} | {r['status']} |"
                )
        lines += ["", "T=0 기준: 수락 길이가 논문의 ±10% 이내여야 하고, 배율은 논문의 85% 이상이면 pass, 60% 이상이면 warn입니다. "
                  "T=1은 한 번만 돌린 참고 수치라 warn까지만 냅니다.", ""]
        agreement = [(ds, d) for ds, d in g1["datasets"].items() if "t0_target_agreement" in d]
        if agreement:
            lines += ["### T=0 ViSpec 출력과 Target 단독 출력 (참고)", "",
                      "0단계 3회씩의 문항별 다수결 텍스트를 비교했습니다(한 Target 단독 프로세스가 동점에 가까운 문항을 뒤집는 일이 있어 한 실행만 쓰지 않습니다). "
                      "README 7단계(무손실 확인)가 이 불일치 건수를 기준으로 씁니다. "
                      "원본 ViSpec은 EOS를 확인하기 전에 받아들인 경로 전체를 붙이므로 ViSpec 텍스트 끝에 Target이 내지 않은 토큰이 붙을 수 있고, "
                      "그 토큰도 처리량 계산의 생성 토큰에 들어갑니다.", "",
                      "| 데이터셋 | 같음 | Target 출력이 ViSpec 출력의 앞부분 | 그 외 다름 | 같은 문항만의 배율 | 전체 배율 | 3회 중 출력이 흔들린 문항: Target, ViSpec |",
                      "|---|---|---|---|---|---|---|"]
            for ds, d in agreement:
                a = d["t0_target_agreement"]
                matched = f"x{a['speedup_same_texts']:.2f}" if a["speedup_same_texts"] else "-"
                shaky = f"{len(a.get('target_unstable_ids', []))}, {len(a.get('vispec_unstable_ids', []))}"
                lines.append(f"| {DATASET_TITLES[ds]} | {a['same']} | {a['target_prefix']} | {a['other']} | {matched} | "
                             f"x{d['t0']['speedup']:.2f} | {shaky} |")
            lines.append("")

    g2 = gates[2]
    if g2:
        lines += [f"## {TITLES[2]}", "",
                  "(a) 원본 커밋, (b) 현재 코드·환경변수 없음, (c) `VISPEC_RL_POLICY=fixed`를 같은 GPU에서 순서를 바꿔 가며 3회씩 돌렸습니다. "
                  "칸의 두 값은 각각 텍스트, 수락 길이 열 기준입니다.", "",
                  "| 데이터셋 | 체계적 차이 (b)/(c) | 판단 보류 (b)/(c) | 산발적 이탈 (a)/(b)/(c) | 출력 판정 | 속도 판정 | 종합 |",
                  "|---|---|---|---|---|---|---|"]
        for ds, d in g2["datasets"].items():
            if d["status"] == "missing":
                lines.append(f"| {DATASET_TITLES[ds]} | | | | | | 누락: {', '.join(d['missing'])} |")
                continue
            out = d["outputs"]

            def pair(key):
                return ", ".join(f"{len(out[f][key]['branch'])}/{len(out[f][key]['fixed'])}" for f in ("texts", "accept"))

            spor = ", ".join("/".join(str(sum(out[f]["deviations_per_run"][c])) for c in CONFIGS) for f in ("texts", "accept"))
            lines.append(f"| {DATASET_TITLES[ds]} | {pair('systematic')} | {pair('inconclusive')} | {spor} | "
                         f"{d['text_status']} | {d['speed_status']} | {d['status']} |")
        lines += ["",
                  "체계적 차이: (b)나 (c)의 어느 실행도 (a)의 어느 실행과 같지 않은 문항 수입니다. 훅이 동작을 바꿨다는 뜻이라 하나라도 있으면 fail입니다. "
                  "판단 보류: 실행이 겹치지만 다수결이 다른 문항 수입니다. 산발적 이탈: 자기 설정의 다수결과 다른 실행·문항 수입니다. "
                  "둘 다 프로세스 간 비결정성으로 생길 수 있어 warn만 냅니다.", "",
                  "| 데이터셋 | 설정 | 3회 tok/s | 중앙값 | 편차 % | 중앙값 차이 % | 평균 차이 % [95% t 구간] |",
                  "|---|---|---|---|---|---|---|"]
        names = {"orig": "(a) 원본", "branch": "(b) 현재 코드", "fixed": "(c) fixed 정책"}
        for ds, d in g2["datasets"].items():
            if d["status"] == "missing":
                continue
            tp, df = d["throughput"], d["diff"]
            for c in CONFIGS:
                key = {"orig": None, "branch": "branch_vs_orig", "fixed": "fixed_vs_orig"}[c]
                med = mean = "기준"
                if key:
                    x = df[key]
                    med = f"{signed(x['median_pct'])} (vs a)"
                    mean = f"{signed(x['mean_pct'])} [{signed(x['ci95_pct'][0])}, {signed(x['ci95_pct'][1])}]"
                lines.append(f"| {DATASET_TITLES[ds]} | {names[c]} | {', '.join(f'{v:.2f}' for v in tp[c]['runs'])} | "
                             f"{tp[c]['median']:.2f} | {tp[c]['cv_pct']:.2f} | {med} | {mean} |")
            x = df["fixed_vs_branch"]
            lines.append(f"| {DATASET_TITLES[ds]} | (c) vs (b) | | | | {signed(x['median_pct'])} | "
                         f"{signed(x['mean_pct'])} [{signed(x['ci95_pct'][0])}, {signed(x['ci95_pct'][1])}] |")
        lines.append("")
        for ds, d in g2["datasets"].items():
            if d["status"] == "missing":
                continue
            note = (f"- {DATASET_TITLES[ds]}: 0단계 σ {d['sigma_pct']:.2f}%, pass 한계 {d['pass_limit_pct']:.2f}%, "
                    f"가장 큰 중앙값 차이 {d['largest_median_diff_pct']:.2f}%")
            if d["noisy_configs"]:
                note += f"; 반복 편차 3% 초과(재측정 필요): {d['noisy_configs']}"
            if d["erratic_configs"]:
                note += f"; 반복 편차가 큰 설정: {d['erratic_configs']}"
            lines.append(note)
        lines += ["",
                  "속도는 설정마다 3회 실행의 중앙값을 비교합니다. 가장 큰 차이가 min(2σ, 3%) 이내면 pass, 3% 이내면 warn, 그 밖은 fail입니다(σ는 0단계 ViSpec 반복 편차). "
                  "구간은 실행 평균 6개로 만든 t 구간(자유도 4)이고 판정에는 쓰지 않습니다.", ""]
        lines += determinism_lines(g2, "실행 간 결정성 (0·2단계 실행)")

    g3 = gates[3]
    if g3:
        lines += [f"## {TITLES[3]}", "",
                  "`VISPEC_RL_POLICY=fixed`와 `VISPEC_RL_PROFILE`로 사이클마다 동기화해 잰 값입니다. 이 실행의 속도는 대표 수치가 아닙니다.", "",
                  "| 데이터셋 | draft ms/사이클 | 검증 ms/사이클 | draft 비중 % | 토큰/사이클 | 수락 길이+1 | 비 | 평균 깊이 | 평균 후보 수 | 판정 |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for ds, d in g3["datasets"].items():
            if d["status"] == "missing":
                lines.append(f"| {DATASET_TITLES[ds]} | | | | | | | | | 누락 |")
                continue
            lines.append(
                f"| {DATASET_TITLES[ds]} | {d['draft_ms']:.2f} | {d['verify_ms']:.2f} | {d['draft_share_pct']:.1f} | "
                f"{d['tokens_per_cycle']:.2f} | {d['tau_plus_1']:.2f} | {d['tokens_per_cycle_ratio']:.3f} | {d['mean_depth']:.2f} | "
                f"{d['mean_size']:.1f} | {d['status']} |"
            )
        lines.append("")
        lines += determinism_lines(g3, "실행 간 결정성 (0·2·3단계 실행)")
    with open(os.path.join(run_root, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--gate", type=int, choices=sorted(GATES), required=True)
    parser.add_argument("--datasets", default="coco_caption,sqa,textvqa")
    parser.add_argument("--expected", type=int, default=100, help="prompts per run (smoke: --limit)")
    parser.add_argument("--smoke", action="store_true", help="always exit 0 unless a run is missing")
    args = parser.parse_args()
    datasets = [d for d in args.datasets.split(",") if d]

    results = GATES[args.gate](args.run_root, datasets, args.expected)
    status = worst([d["status"] for d in results.values()])
    gate = {"stage": args.gate, "status": status, "expected": args.expected, "smoke": args.smoke, "datasets": results}
    with open(gate_path(args.run_root, args.gate), "w") as f:
        json.dump(gate, f, indent=1)
    try:  # the gate decision must not depend on the markdown rendering
        render(args.run_root)
    except Exception as exc:  # pragma: no cover
        print(f"[checklist] summary.md not rebuilt: {exc!r}", file=sys.stderr)
    per_dataset = ", ".join(k + "=" + v["status"] for k, v in results.items())
    print(f"[checklist] stage {args.gate}: {status}  ({per_dataset})")
    if status == "missing":
        sys.exit(2)
    if status == "fail" and not args.smoke:
        sys.exit(1)


if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    main()
