"""CPU entry point: tables, figures and a summary of the motivation experiments.

  python -m vispec.motivation.report --run-root vispec_data/motivation/main

Reads <run-root>/<dataset>/{sweep.jsonl, cycles.jsonl, trace/} (whatever exists) and writes
<run-root>/report/{summary.md, results.json, tables/*.csv, figures/*.png}.

  measured   sweep.jsonl            real wall-clock numbers; the evidence to quote
  profile    cycles.jsonl           time per cycle; cost model
  simulated  trace/ + cost model    oracles and rules; only trustworthy where the
                                    simulator check against the sweep says so
"""

import argparse
import csv
import os

import numpy as np

DISPLAY = {"coco_caption": "COCO caption", "sqa": "ScienceQA", "textvqa": "TextVQA (OCR prompt)",
           "docvqa": "DocVQA", "chartqa": "ChartQA", "mmvet": "MM-Vet"}
DEFAULT = (3, 30)


def _name(ds):
    return DISPLAY.get(ds, ds)


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return x


def _write_csv(path, rows, columns=None):
    if not rows:
        return
    columns = columns or list(rows[0])
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _f(x, digits=1, sign=False):
    if x is None:
        return "–"
    return f"{x:+.{digits}f}" if sign else f"{x:.{digits}f}"


# --------------------------------------------------------------------------- measured
def analyse_measured(sweeps, n_boot):
    from . import measured as M

    out = {}
    for ds, sw in sweeps.items():
        table = M.config_table(sw, n_boot)
        base = sw.speed.get(M.BASELINE)
        best = M.best_config(sw)
        noise = M.aa_noise(sw)
        out[ds] = {
            "prompts": sw.n,
            "baseline_tokens_per_s": None if base is None else float(base.mean()),
            "default_tokens_per_s": float(sw.speed[sw.default].mean()),
            "default_speedup_vs_baseline": None if base is None else M.ratio_of_means(sw.speed[sw.default], base),
            "configs": table,
            "best_config": best,
            "best_gain_in_sample_pct": next(r["gain_vs_default_pct"] for r in table if r["config"] == best),
            "best_gain_ci_pct": next((r["gain_ci_lo_pct"], r["gain_ci_hi_pct"]) for r in table if r["config"] == best),
            "best_cross_fitted": M.cross_fitted_best_gain(sw),
            "aa_noise": noise,
            "noise_floor_pct": None if not noise else max(abs(r["ratio_of_means_pct"]) for r in noise),
            "naive_per_prompt_oracle_pct": M.naive_per_prompt_oracle(sw),
            "accept_share_default": M.accept_histogram(sw, sw.default),
            "waste_and_saturation": M.waste_and_saturation(sw),
            "outputs": M.output_consistency(sw),
        }
    cross = {}
    if len(sweeps) > 1:
        cross["transfer"] = M.transfer_matrix(sweeps)
    if sweeps:
        cross["global_best"] = M.global_best(sweeps)
    return out, cross


# --------------------------------------------------------------------------- profile
def analyse_profile(profiles):
    from .headroom import fit_cost

    out, costs = {}, {}
    for ds, rows in profiles.items():
        fixed = [r for r in rows if r.get("mode") == "fixed"]
        cyc = np.array([c for r in fixed for c in r["cycles"] if not c[7]], dtype=float)
        info = {"profiled_generations": len(rows)}
        if len(cyc):
            info.update(
                draft_ms=float(cyc[:, 5].mean() * 1e3), verify_ms=float(cyc[:, 6].mean() * 1e3),
                tokens_per_cycle=float(cyc[:, 4].mean()),
                draft_share=float(cyc[:, 5].sum() / (cyc[:, 5].sum() + cyc[:, 6].sum())),
            )
            walls = np.array([r["wall"] for r in fixed], dtype=float)
            prefix = np.array([r["prefix"] or 0.0 for r in fixed], dtype=float)
            info.update(prefix_ms=float(prefix.mean() * 1e3), prefix_share_of_wall=float(prefix.sum() / walls.sum()))
        try:
            costs[ds] = fit_cost(rows)
            info["cost_model"] = costs[ds].to_dict()
        except ValueError as e:
            info["cost_model_error"] = str(e)
        out[ds] = info
    return out, costs


# --------------------------------------------------------------------------- simulated
def analyse_simulated(run_root, datasets, profiles, costs, sweeps, args):
    from .headroom import build_sim, fit_cost, validate
    from .probe import run_probes
    from .store import parse_int_list

    pooled_rows = [r for rows in profiles.values() for r in rows]
    pooled_cost = None
    if pooled_rows:
        try:
            pooled_cost = fit_cost(pooled_rows)
        except ValueError:
            pooled_cost = None
    out, sims = {}, {}
    for ds in datasets:
        d = os.path.join(run_root, ds)
        if not os.path.isdir(os.path.join(d, "trace")):
            continue
        cost = costs.get(ds, pooled_cost)
        if cost is None:
            out[ds] = {"error": "no cycle profile available: run the profile stage to simulate time"}
            continue
        rows = profiles.get(ds) or pooled_rows
        sim = build_sim(ds, d, rows, parse_int_list(args.sim_depths), parse_int_list(args.sim_sizes),
                        parse_int_list(args.action_depths), parse_int_list(args.action_sizes), DEFAULT, cost,
                        args.max_prompts)
        if sim is None:
            continue
        sims[ds] = sim
        ladder, rollouts = sim.ladder()
        feats = sim.prompt_features(rollouts)
        gv = {t.sample_id: t.gv for t in sim.traces if t.gv is not None}
        out[ds] = {
            "prompts": len(sim.traces),
            "cost_model_source": "this dataset" if ds in costs else "pooled over the other datasets",
            "fixed": sim.fixed_table(),
            "ladder": ladder,
            "oracle": sim.oracle_behaviour(rollouts),
            "positions": sim.position_stats(),
            "validation": validate(sim, sweeps[ds]) if ds in sweeps else None,
            "probes": run_probes(feats, gv or None, n_perm=args.permutations),
            "prompt_features": feats,
        }
    return out, sims


# --------------------------------------------------------------------------- figures + tables
def write_tables(out_dir, measured, cross, profile, simulated):
    t = os.path.join(out_dir, "tables")
    os.makedirs(t, exist_ok=True)
    for ds, m in measured.items():
        _write_csv(os.path.join(t, f"measured_configs_{ds}.csv"), m["configs"])
        _write_csv(os.path.join(t, f"measured_accept_by_depth_{ds}.csv"), m["waste_and_saturation"])
    for ds, s in simulated.items():
        if "fixed" not in s:
            continue
        _write_csv(os.path.join(t, f"simulated_configs_{ds}.csv"), s["fixed"])
        _write_csv(os.path.join(t, f"simulated_ladder_{ds}.csv"), s["ladder"],
                   ["name", "kind", "tokens_per_s", "gain_vs_default_pct", "cross_fitted_gain_pct",
                    "config", "total_token", "tau"])
        _write_csv(os.path.join(t, f"prompt_features_{ds}.csv"), s["prompt_features"])
        if s.get("validation"):
            _write_csv(os.path.join(t, f"simulator_check_{ds}.csv"), s["validation"]["configs"])
    if cross.get("transfer"):
        names = list(cross["transfer"]["gain_pct"])
        rows = [{"tuned_on": x, **{y: cross["transfer"]["gain_pct"][x][y] for y in names}} for x in names]
        _write_csv(os.path.join(t, "measured_transfer.csv"), rows)


def write_figures(out_dir, measured, sweeps, profile, simulated):
    from . import figures as F
    from .store import config_key, parse_config_key

    fdir = os.path.join(out_dir, "figures")
    os.makedirs(fdir, exist_ok=True)
    made = []

    def grid_panel(ds, table, subtitle):
        depths = sorted({r["depth"] for r in table})
        sizes = sorted({r["total_token"] for r in table})
        gain = np.full((len(depths), len(sizes)), np.nan)
        for r in table:
            gain[depths.index(r["depth"]), sizes.index(r["total_token"])] = r["gain_vs_default_pct"]
        best = max(table, key=lambda r: r["tokens_per_s"])
        return {"name": _name(ds), "subtitle": subtitle, "depths": depths, "sizes": sizes, "gain": gain,
                "default": DEFAULT, "best": (best["depth"], best["total_token"])}

    if measured:
        panels = []
        for ds, m in measured.items():
            sub = f"default {_f(m['default_tokens_per_s'])} tok/s"
            if m["default_speedup_vs_baseline"]:
                sub += f" = x{m['default_speedup_vs_baseline']:.2f} of target-only"
            if m["noise_floor_pct"] is not None:
                sub += f" · A/A noise ±{m['noise_floor_pct']:.1f}%"
            panels.append(grid_panel(ds, m["configs"], sub))
        F.sweep_heatmaps(os.path.join(fdir, "sweep_heatmap.png"), panels,
                         "Measured throughput of fixed budgets, relative to ViSpec's default (3, 30)")
        made.append("sweep_heatmap.png")

        depth_curves, size_curves = {}, {}
        for ds, sw in sweeps.items():
            by = {r["config"]: r["gain_vs_default_pct"] for r in measured[ds]["configs"]}
            ds_ = [d for d in sw.depths() if config_key(d, DEFAULT[1]) in by]
            ns_ = [n for n in sw.sizes() if config_key(DEFAULT[0], n) in by]
            depth_curves[_name(ds)] = (ds_, [by[config_key(d, DEFAULT[1])] for d in ds_])
            size_curves[_name(ds)] = (ns_, [by[config_key(DEFAULT[0], n)] for n in ns_])
        noise = [m["noise_floor_pct"] for m in measured.values() if m["noise_floor_pct"] is not None]
        F.budget_curves(os.path.join(fdir, "budget_curves.png"), depth_curves, size_curves, DEFAULT,
                        max(noise) if noise else None)
        made.append("budget_curves.png")

        names = [_name(ds) for ds in measured]
        shares = [m["accept_share_default"] for m in measured.values()]
        n_class = len(shares[0])
        labels = [f"{k} accepted" for k in range(n_class - 1)] + [f"{n_class - 1} (whole depth)"]
        if n_class <= 5:
            F.stacked_shares(os.path.join(fdir, "accept_distribution.png"), names, shares, labels,
                             "Draft tokens accepted per cycle at the default budget",
                             "share of draft-and-verify cycles (%)")
            made.append("accept_distribution.png")

    prof = {ds: p for ds, p in profile.items() if "draft_ms" in p}
    if prof:
        F.time_breakdown(os.path.join(fdir, "time_breakdown.png"), [_name(ds) for ds in prof],
                         [p["draft_ms"] for p in prof.values()], [p["verify_ms"] for p in prof.values()])
        made.append("time_breakdown.png")

    sims = {ds: s for ds, s in simulated.items() if "ladder" in s}
    if sims:
        panels = [{"name": _name(ds),
                   "rows": [{"label": r["name"], "kind": r["kind"],
                             "gain": r.get("cross_fitted_gain_pct", r["gain_vs_default_pct"])}
                            for r in s["ladder"][1:]]} for ds, s in sims.items()]
        F.headroom_ladder(os.path.join(fdir, "headroom_ladder.png"), panels,
                          "Headroom over ViSpec's default budget (simulated; fixed budgets and the rule "
                          "are scored on held-out prompts)")
        made.append("headroom_ladder.png")
        F.share_columns(os.path.join(fdir, "oracle_depth.png"),
                        [{"name": _name(ds), "x": s["oracle"]["depth_values"], "share": s["oracle"]["depth_share"]}
                         for ds, s in sims.items()],
                        "Depth chosen by the per-cycle oracle", "draft depth")
        made.append("oracle_depth.png")
        F.prompt_strip(os.path.join(fdir, "oracle_depth_per_prompt.png"), [_name(ds) for ds in sims],
                       [s["oracle"]["per_prompt_mean_depth_values"] for s in sims.values()],
                       "mean oracle depth of a prompt", "Oracle depth: spread between prompts")
        made.append("oracle_depth_per_prompt.png")
        F.sweep_heatmaps(os.path.join(fdir, "sim_heatmap.png"),
                         [grid_panel(ds, s["fixed"], f"{s['prompts']} prompts, simulated") for ds, s in sims.items()],
                         "Simulated throughput of fixed budgets, relative to the default (3, 30)")
        made.append("sim_heatmap.png")
        val = []
        for ds, s in sims.items():
            v = s.get("validation")
            if not v:
                continue
            by = {c["config"]: c for c in v["configs"]}
            key = config_key(*DEFAULT)
            if key not in by:
                continue
            sim0, meas0 = by[key]["sim_tokens_per_s"], by[key]["measured_tokens_per_s"]
            val.append({"name": _name(ds),
                        "sim": np.array([100 * (c["sim_tokens_per_s"] / sim0 - 1) for c in v["configs"]]),
                        "measured": np.array([100 * (c["measured_tokens_per_s"] / meas0 - 1) for c in v["configs"]])})
        if val:
            F.sim_vs_measured(os.path.join(fdir, "simulator_check.png"), val)
            made.append("simulator_check.png")
    return made


# --------------------------------------------------------------------------- summary
def write_summary(path, run_root, measured, cross, profile, simulated, figures):
    L = []
    add = L.append
    add("# 동기 실험 요약 (plain ViSpec, RL 정책 없음)\n")
    add(f"- 결과 폴더: `{run_root}`")
    add("- 측정값(sweep)은 실제 wall-clock 수치이고, oracle·규칙 수치는 trace와 비용 모델로 만든 시뮬레이션입니다. "
        "시뮬레이션 수치는 아래 \"시뮬레이터 검증\" 표가 받쳐 주는 범위에서만 인용하세요.")
    add("- 이득(%)은 모두 ViSpec 기본 설정 (깊이 3, 후보 30) 대비입니다.\n")

    if measured:
        add("## 1. 고정 설정 sweep (측정)\n")
        rows = []
        for ds, m in measured.items():
            cf = m["best_cross_fitted"]
            lo, hi = m["best_gain_ci_pct"]
            rows.append([_name(ds), m["prompts"], _f(m["baseline_tokens_per_s"]), _f(m["default_tokens_per_s"]),
                         "–" if not m["default_speedup_vs_baseline"] else f"x{m['default_speedup_vs_baseline']:.2f}",
                         m["best_config"], f"{_f(m['best_gain_in_sample_pct'], sign=True)} [{_f(lo, sign=True)}, {_f(hi, sign=True)}]",
                         _f(cf["gain_vs_default_pct"], sign=True),
                         "–" if m["noise_floor_pct"] is None else f"±{m['noise_floor_pct']:.1f}"])
        add(_md_table(["데이터셋", "문항", "Target 단독 tok/s", "기본값 tok/s", "기본값 배율", "최적 고정값",
                       "최적 이득 % [95% CI]", "교차 검증 이득 %", "A/A 잡음 %"], rows))
        add("\n- 최적 이득 %: 같은 문항에서 고르고 잰 값(낙관적). 교차 검증 이득 %: 일부 문항에서 고른 설정을 나머지 문항에서 잰 값으로, "
            "\"데이터셋별로 고정값을 튜닝하면 얻는 이득\"의 정직한 추정치입니다.")
        add("- A/A 잡음: 같은 설정을 같은 문항에 한 번 더 돌렸을 때의 차이. 이보다 작은 설정 간 차이는 의미가 없습니다.")
        for ds, m in measured.items():
            o = m["outputs"]
            if o["prompts_with_differing_outputs"]:
                add(f"- {_name(ds)}: 설정에 따라 출력이 달라진 문항 {o['prompts_with_differing_outputs']}/{o['prompts']}개 "
                    "(temperature 0에서는 반정밀도 오차로 드물게만 생겨야 합니다).")
        if cross.get("transfer"):
            add("\n### 한 데이터셋에서 튜닝한 고정값을 다른 데이터셋에 쓰면 (측정, 이득 %)\n")
            names = list(cross["transfer"]["gain_pct"])
            rows = [[f"{_name(x)} ({cross['transfer']['best'][x]})"]
                    + [_f(cross["transfer"]["gain_pct"][x][y], sign=True) for y in names] for x in names]
            add(_md_table(["튜닝한 곳 \\ 적용한 곳"] + [_name(y) for y in names], rows))
            add("\n대각선은 교차 검증 이득입니다. 행마다 값이 크게 다르면 하나의 고정값으로는 부족하다는 뜻입니다.")
        g = cross.get("global_best")
        if g:
            add(f"\n- 모든 데이터셋에 공통으로 가장 좋은 고정값: `{g['config']}` → "
                + ", ".join(f"{_name(k)} {_f(v, sign=True)}%" for k, v in g["gain_pct"].items()))
            if "leave_one_dataset_out" in g:
                add("- 나머지 데이터셋에서 고른 고정값을 처음 보는 데이터셋에 적용: "
                    + ", ".join(f"{_name(k)} `{v['config']}` {_f(v['gain_pct'], sign=True)}%"
                                for k, v in g["leave_one_dataset_out"].items()))
        add("\n### 사이클당 수락된 draft 토큰 (측정, 깊이별·후보 30)\n")
        rows = []
        for ds, m in measured.items():
            for r in m["waste_and_saturation"]:
                rows.append([_name(ds), r["depth"], _f(100 * r["share_zero_accepted"]),
                             _f(100 * r["share_full_depth"]), _f(r["mean_accepted"], 2)])
        add(_md_table(["데이터셋", "깊이", "0개 수락 사이클 %", "끝까지 수락 사이클 %", "평균 수락 토큰"], rows))
        add("\n0개 수락은 draft 트리가 통째로 버려진 사이클, 끝까지 수락은 트리가 더 깊었다면 더 받았을 수 있는 사이클입니다. "
            "두 비율이 한 데이터셋 안에서 동시에 크면 고정 깊이 하나로는 양쪽을 다 잡을 수 없습니다.\n")

    if profile:
        add("## 2. 사이클 시간 분해 (profile)\n")
        rows = []
        for ds, p in profile.items():
            cm = p.get("cost_model", {}).get("stats", {})
            rows.append([_name(ds), _f(p.get("draft_ms"), 2), _f(p.get("verify_ms"), 2),
                         "–" if p.get("draft_share") is None else _f(100 * p["draft_share"]),
                         _f(p.get("tokens_per_cycle"), 2),
                         "–" if p.get("prefix_share_of_wall") is None else _f(100 * p["prefix_share_of_wall"]),
                         _f(cm.get("draft", {}).get("r2"), 3), _f(cm.get("verify", {}).get("r2"), 3)])
        add(_md_table(["데이터셋", "draft ms/사이클", "검증 ms/사이클", "draft 비중 %", "토큰/사이클",
                       "첫 사이클 전 시간 비중 %", "비용 모델 R² (draft)", "R² (검증)"], rows))
        add("\n첫 사이클 전 시간(이미지 인코딩 + 프롬프트 prefill + 첫 트리)은 어떤 예산 정책으로도 줄일 수 없는 부분입니다.\n")

    sims = {ds: s for ds, s in simulated.items() if "ladder" in s}
    if sims:
        add("## 3. 시뮬레이터 검증 (trace + 비용 모델 vs 측정)\n")
        rows = []
        for ds, s in sims.items():
            v = s.get("validation")
            if not v:
                rows.append([_name(ds)] + ["–"] * 7)
                continue
            rows.append([_name(ds), f"{v['runs_with_same_output']}/{v['runs_compared']}",
                         _f(100 * v["accept_sequence_match"]), _f(100 * v["cycle_count_match"]),
                         _f(v["time_error_abs_mean_pct"]), _f(v["config_speed_mape_pct"]),
                         _f(v.get("gain_vs_default_abs_error_pct_points"), 2),
                         f"{v.get('best_config_sim')} / {v.get('best_config_measured')}"])
        add(_md_table(["데이터셋", "출력이 같은 실행", "수락 길이 열 일치 %", "사이클 수 일치 %", "실행 시간 오차 %",
                       "설정별 속도 오차 %", "기본값 대비 이득 오차 %p", "최적 설정 (시뮬 / 측정)"], rows))
        add("\n수락 길이 일치율은 100%에 가까워야 합니다(트리 재현이 맞다는 뜻). \"기본값 대비 이득 오차\"가 아래 표의 이득보다 "
            "충분히 작을 때만 시뮬레이션 이득을 믿을 수 있습니다.\n")
        add("## 4. 동적 예산의 여지 (시뮬레이션, 기본값 대비 %)\n")
        names = [r["name"] for r in next(iter(sims.values()))["ladder"][1:]]
        rows = []
        for i, name in enumerate(names):
            row = [name]
            for s in sims.values():
                r = s["ladder"][1:][i] if i < len(s["ladder"]) - 1 else None
                row.append("–" if r is None else _f(r.get("cross_fitted_gain_pct", r["gain_vs_default_pct"]), sign=True))
            rows.append(row)
        add(_md_table(["예산 선택 방식"] + [_name(ds) for ds in sims], rows))
        add("\n- 고정 예산과 확신도 규칙은 고르지 않은 문항에서 채점한 값입니다. oracle은 정답을 미리 아는 상한이고, "
            "실제 정책이 낼 수 있는 값이 아닙니다. 학습된 정책이 노릴 수 있는 구간은 \"확신도 규칙\"과 \"사이클별 oracle\" 사이입니다.")
        add("- 확신도 규칙이 이미 oracle에 가깝다면 RL의 추가 이득은 작고, 고정 예산과 oracle의 차이가 잡음 수준이면 동적 예산의 여지 자체가 작습니다.\n")
        rows = []
        for ds, s in sims.items():
            o, p = s["oracle"], s["positions"]
            rows.append([_name(ds), _f(o["mean_depth"], 2), _f(o["mean_total_token"]),
                         _f(o["per_prompt_mean_depth"]["std"], 2), _f(100 * o["depth_variance_within_prompt_share"]),
                         _f(100 * p["first_token_top1_correct"]), _f(p["mean_path_length_full_tree"], 2),
                         _f(p["auroc_confidence_predicts_top1_correct"], 3)])
        add(_md_table(["데이터셋", "oracle 평균 깊이", "oracle 평균 후보 수", "문항 간 깊이 표준편차",
                       "깊이 분산 중 문항 내부 비중 %", "첫 draft 토큰 top-1 적중 %", "전체 트리의 평균 일치 길이",
                       "draft 확신도 AUROC"], rows))
        add("\n- 문항 내부 비중이 크면 사이클마다 조절해야 하고, 문항 간 표준편차가 크면 문항(이미지)에 따라 조절할 여지가 있습니다.")
        add("- draft 확신도 AUROC: 첫 draft 토큰의 top-1 확률로 그 토큰의 적중을 맞히는 정도(0.5 = 정보 없음). "
            "정책 상태에 넣을 신호가 실제로 정보를 담고 있는지 보여 줍니다.\n")
        add("## 5. 이미지로 예측되는가 (데이터셋 내부 교차 검증 R²)\n")
        for target, label in (("accepted_per_cycle_default", "문항별 사이클당 평균 수락 토큰 (기본 설정)"),
                              ("oracle_mean_depth", "문항별 oracle 평균 깊이")):
            feats = sorted({f for s in sims.values() for f in s["probes"].get(target, {})})
            if not feats:
                continue
            add(f"### 대상: {label}\n")
            rows = []
            for f in feats:
                row = [f]
                for s in sims.values():
                    r = s["probes"].get(target, {}).get(f)
                    row.append("–" if not r else f"{r['cv_r2']:+.3f} (p={r['p_value']:.3f})")
                rows.append(row)
            add(_md_table(["특징"] + [_name(ds) for ds in sims], rows))
            add("")
        add("R²는 학습 폴드 평균으로 예측하는 것 대비이고(0 이하 = 정보 없음), p는 대상을 섞었을 때 이만큼 나올 확률입니다. "
            "문항이 100개 안팎이라 작은 R²는 근거가 되지 못합니다. 데이터셋 간 차이는 프롬프트 종류·답변 길이와 섞여 있으므로 "
            "\"시각 특징이 필요하다\"는 근거는 이 표(데이터셋 내부)에서 찾아야 합니다.\n")

    for ds, s in simulated.items():
        if "error" in s:
            add(f"- {_name(ds)}: {s['error']}")
    if figures:
        add("## 그림\n")
        add("\n".join(f"- `figures/{name}`" for name in figures))
        add("\n표 원본은 `tables/`, 전체 수치는 `results.json`에 있습니다.")
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


def main():
    import setproctitle

    setproctitle.setproctitle("JSH")

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-root", required=True, help="e.g. vispec_data/motivation/main")
    p.add_argument("--datasets", default=None, help="comma separated; default: every sub-folder with results")
    p.add_argument("--out", default=None, help="default: <run-root>/report")
    p.add_argument("--sim-depths", default="1-8", help="budgets simulated from the traces")
    p.add_argument("--sim-sizes", default="10-80:10")
    p.add_argument("--action-depths", default="1-6", help="the planned RL action space")
    p.add_argument("--action-sizes", default="10-60:10")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--permutations", type=int, default=200)
    p.add_argument("--max-prompts", type=int, default=None, help="use only the first traces (quick look)")
    p.add_argument("--no-figures", action="store_true")
    args = p.parse_args()

    from .measured import load_sweep
    from .store import read_jsonl, write_json

    if args.datasets:
        datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    else:
        datasets = sorted(d for d in os.listdir(args.run_root)
                          if any(os.path.exists(os.path.join(args.run_root, d, f))
                                 for f in ("sweep.jsonl", "cycles.jsonl", "trace")))
        order = list(DISPLAY)
        datasets.sort(key=lambda d: order.index(d) if d in order else len(order))
    if not datasets:
        raise SystemExit(f"no results under {args.run_root}")
    out_dir = args.out or os.path.join(args.run_root, "report")
    os.makedirs(out_dir, exist_ok=True)

    sweeps, profiles = {}, {}
    for ds in datasets:
        rows = read_jsonl(os.path.join(args.run_root, ds, "sweep.jsonl"))
        if rows:
            sweeps[ds] = load_sweep(ds, rows, *DEFAULT)
        rows = read_jsonl(os.path.join(args.run_root, ds, "cycles.jsonl"))
        if rows:
            profiles[ds] = rows
    print(f"[report] datasets={datasets} sweeps={list(sweeps)} profiles={list(profiles)}", flush=True)

    measured, cross = analyse_measured(sweeps, args.bootstrap)
    profile, costs = analyse_profile(profiles)
    simulated, _ = analyse_simulated(args.run_root, datasets, profiles, costs, sweeps, args)
    write_json(os.path.join(out_dir, "results.json"),
               _jsonable({"measured": measured, "cross_dataset": cross, "profile": profile, "simulated": simulated}))
    write_tables(out_dir, measured, cross, profile, simulated)
    figs = [] if args.no_figures else write_figures(out_dir, measured, sweeps, profile, simulated)
    write_summary(os.path.join(out_dir, "summary.md"), args.run_root, measured, cross, profile, simulated, figs)
    print(f"[report] wrote {os.path.join(out_dir, 'summary.md')}", flush=True)


if __name__ == "__main__":
    main()
