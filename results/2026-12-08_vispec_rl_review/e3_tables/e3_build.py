"""E3: build tables.md, tables.json, results.json and fig_ladder.png from computed.json and the
stored memos / result files (read-only on the project). Every number carries "file:line".

Usage: python e3_build.py
"""
import json
import os
import re
import sys

ROOT = "/ceph_data/jsh030809/SD-RL"
OUT = f"{ROOT}/results/2026-12-08_vispec_rl_review/e3_tables"
REL = "results/2026-12-08_vispec_rl_review/e3_tables"
DATASETS = ("coco_caption", "sqa", "textvqa", "docvqa")
DSNAME = {"coco_caption": "COCO caption", "sqa": "ScienceQA", "textvqa": "TextVQA", "docvqa": "DocVQA"}

KEY_RE = re.compile(r'^(\s*)"((?:[^"\\]|\\.)*)"\s*:')
_index = {}


def json_line(path, keys):
    """Line of the last key of a dict-only key path in an indented JSON file."""
    if path not in _index:
        unit, stack, idx = None, [], {}
        for no, line in enumerate(open(f"{ROOT}/{path}"), 1):
            m = KEY_RE.match(line)
            if not m:
                continue
            ind = len(m.group(1))
            unit = unit or ind
            depth = ind // unit
            stack = stack[:depth - 1] + [m.group(2)]
            idx.setdefault(tuple(stack), no)
        _index[path] = idx
    return _index[path][tuple(keys)]


def src(path, keys):
    return f"{path}:{json_line(path, keys)}"


def md_line(path, needle, nth=1):
    hits = [no for no, line in enumerate(open(f"{ROOT}/{path}"), 1) if needle in line]
    if len(hits) < nth:
        raise KeyError(f"{needle!r} not in {path}")
    return f"{path}:{hits[nth - 1]}"


def get(d, keys):
    for k in keys:
        d = d[k]
    return d


def fmt(v, ci=None, sign=True, nd=2):
    s = f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"
    if ci is not None:
        s += f" [{ci[0]:+.{nd}f}, {ci[1]:+.{nd}f}]" if sign else f" [{ci[0]:.{nd}f}, {ci[1]:.{nd}f}]"
    return s


def cell_c(keys, nd=2, sign=True):
    """Cell from computed.json: entry with pct and ci95."""
    e = get(C, keys)
    return {"value": e["pct"], "ci95": e.get("ci95"), "source": src(CJ, keys), "text": fmt(e["pct"], e.get("ci95"), sign, nd)}


def cell_ratio(path, keys, sk="speedup", ck="speedup_ci95"):
    """Cell from a stored live comparison (ratio -> % gain)."""
    e = get(J(path), keys)
    v = 100 * (e[sk] - 1)
    ci = [100 * (x - 1) for x in e[ck]] if ck in e else None
    return {"value": v, "ci95": ci, "source": src(path, keys), "text": fmt(v, ci)}


_json = {}


def J(path):
    if path not in _json:
        _json[path] = json.load(open(f"{ROOT}/{path}"))
    return _json[path]


CJ = f"{REL}/computed.json"
C = J(CJ)


def row_md(cells, label, extra=None):
    texts = [c["text"] if c else "n/a" for c in cells]
    sources = "; ".join(c["source"] for c in cells if c)
    return "| " + " | ".join([label] + texts + ([extra] if extra is not None else [])) + f" | {sources} |"


def compact_sources(text):
    """'f:1; f:2; g:3' -> 'f:1, 2; g:3' (consecutive entries of the same file)."""
    out = []
    for part in text.split("; "):
        m = re.fullmatch(r"([\w./\-]+):(\d+(?:-\d+)?)", part.strip())
        if m and out and isinstance(out[-1], list) and out[-1][0] == m.group(1):
            out[-1][1].append(m.group(2))
        elif m:
            out.append([m.group(1), [m.group(2)]])
        else:
            out.append(part)
    return "; ".join(f"{o[0]}:{', '.join(o[1])}" if isinstance(o, list) else o for o in out)


def finalize(line):
    line = line.replace(CJ + ":", "computed.json:")
    if line.startswith("| ") and line.endswith(" |") and not line.startswith("|---"):
        cells = line[2:-2].split(" | ")
        cells[-1] = compact_sources(cells[-1])
        return "| " + " | ".join(cells) + " |"
    return line


def main():
    tables = {}
    md = []
    w = md.append
    w("# E3 tables: ViSpec tree-budget control and the RL attempts (appendix material)")
    w("")
    w("All gains are throughput changes in tokens/s relative to the stated reference, in %, with 95% "
      "prompt-level paired percentile bootstrap intervals (10,000 resamples for numbers computed here; "
      "the stored live comparisons used 2,000). \"Mean over datasets\" is the unweighted mean of the "
      "per-dataset gains with datasets resampled independently. LLaVA-v1.6-Vicuna-7B target + ViSpec "
      "draft, T=0, batch 1. Every number cites `file:line`; `computed.json` lines refer to "
      f"`{CJ}`, produced by `e3_compute.py` (stdout `e3_compute.stdout.txt`).")
    w("")

    # ------------------------------------------------------------------ (a1) ladder, motivation sim
    lad = ("ladder_motivation_sim", "per_dataset")
    lmean = ("ladder_motivation_sim", "mean_over_datasets", "gains_vs_default")
    rungs = [
        ("fixed_cv", "Best fixed budget, cross-validated (5-fold x 20)"),
        ("rule_cv", "Confidence-threshold depth rule, cross-validated"),
        ("one_cycle_clairvoyant_36", "One-cycle (myopic) clairvoyant, 36 budgets"),
        ("dp_oracle_36", "DP hindsight oracle, 36 budgets"),
        ("dp_oracle_extended", "DP hindsight oracle, extended 64 budgets"),
    ]
    supp = [
        ("fixed_best_insample", "Best fixed budget, in-sample pick"),
        ("rule_insample", "Confidence rule, in-sample pick"),
        ("best_fixed_per_prompt_oracle", "Best fixed budget per prompt (hindsight)"),
        ("one_cycle_clairvoyant_depth_only_size30", "One-cycle clairvoyant, depth only (size 30)"),
        ("dp_oracle_depth_only_size30", "DP hindsight oracle, depth only (size 30)"),
        ("one_cycle_clairvoyant_extended", "One-cycle clairvoyant, extended 64 budgets"),
    ]
    t = {"description": "motivation simulator (trace + linear cost model), 100 prompts per dataset, cost model "
                        "fit on each dataset's profiled prompts; gain vs simulated default (3, 30)", "rows": {}}
    w("## (a) Headroom ladder")
    w("")
    w("### (a1) Simulation, motivation simulator, 100 prompts per dataset (gain vs default (3, 30), %)")
    w("")
    w("Action space: depth 1-6 x candidates 10-60 (36 budgets); extended space depth 1-8 x 10-80 (64). "
      "Fixed budget and rule are scored on held-out folds (same folds as `vispec/motivation/headroom.py` "
      "`_cross_fit`); the interval treats the held-out picks as fixed. Oracles know every cycle's "
      "acceptance in advance and are not achievable by a causal policy.")
    w("")
    w("| Rung | COCO caption | ScienceQA | TextVQA | DocVQA | Mean over datasets | Source |")
    w("|---|---|---|---|---|---|---|")
    for key, label in rungs:
        cells = [cell_c(lad + (ds, "gains_vs_default", key)) for ds in DATASETS] + [cell_c(lmean + (key,))]
        t["rows"][key] = {"label": label, **{ds: c for ds, c in zip(DATASETS + ("mean_over_datasets",), cells)}}
        w(row_md(cells, label))
    w("")
    w("Supplementary rungs (same simulator and prompts):")
    w("")
    w("| Rung | COCO caption | ScienceQA | TextVQA | DocVQA | Mean over datasets | Source |")
    w("|---|---|---|---|---|---|---|")
    for key, label in supp:
        cells = [cell_c(lad + (ds, "gains_vs_default", key)) for ds in DATASETS] + [cell_c(lmean + (key,))]
        t["rows"][key] = {"label": label, **{ds: c for ds, c in zip(DATASETS + ("mean_over_datasets",), cells)}}
        w(row_md(cells, label))
    cap = [cell_c(lad + (ds, "one_cycle_share_of_dp_minus_rule_gap"), nd=1, sign=False) for ds in DATASETS]
    cap.append(cell_c(("ladder_motivation_sim", "mean_over_datasets", "one_cycle_share_of_dp_minus_rule_gap"), nd=1, sign=False))
    t["rows"]["one_cycle_share_of_dp_minus_rule_gap_pct"] = {
        "label": "Share of the (DP oracle - CV rule) gap reached by the one-cycle clairvoyant, %",
        **{ds: c for ds, c in zip(DATASETS + ("mean_over_datasets",), cap)}}
    w(row_md(cap, "Share of (DP oracle - CV rule) gap reached by the one-cycle clairvoyant, %"))
    picks = []
    for ds in DATASETS:
        m = get(C, lad + (ds, "meta"))
        picks.append(f"{DSNAME[ds]}: fixed in-sample `{m['fixed_best_insample_config']}`, rule in-sample "
                     f"n{m['rule_insample_config']['total_token']} tau {m['rule_insample_config']['tau']} "
                     f"({src(CJ, lad + (ds, 'meta', 'fixed_best_insample_config'))})")
    w("")
    w("Selected configurations: " + "; ".join(picks) + ".")
    m1123 = "results/2026-11-23_motivation/summary.md"
    w("")
    w(f"Cross-check: the CV fixed, CV rule, per-prompt best fixed, depth-only DP, 36-budget DP and extended DP rows "
      f"equal the 11-23 memo to its printed precision ({md_line(m1123, '| best fixed budget (this dataset) |')}, "
      f"{md_line(m1123, '| confidence-threshold depth rule |')}, {md_line(m1123, '| best fixed budget per prompt (oracle) |')}, "
      f"{md_line(m1123, '| per-cycle oracle, depth only (size 30) |')}, {md_line(m1123, '| per-cycle oracle, depth and size |')}, "
      f"{md_line(m1123, '| per-cycle oracle (extended space) |')}); the memo prints the cross-fitted value for the fixed and rule rows.")
    tables["a1_ladder_motivation_sim"] = t
    w("")

    # ------------------------------------------------------------------ (a2) learned policies, RL-episode sim
    rs = ("rlsim_test_split",)
    arms2 = [
        ("fixed20_d3", "Fixed (depth 3, 20 candidates)", "vs_default", "vs_rule"),
        ("rule_tau0.1_b20", "Confidence rule (tau 0.1, budget 20; val-selected)", "vs_default", "vs_rule"),
        ("warm_oracle_ppo", "PPO warm-started at the rule, oracle-cost reward (11-25)", "vs_default", "vs_rule"),
        ("warm_gain_ppo", "PPO warm-started at the rule, token-time reward (11-25)", "vs_default", "vs_rule"),
        ("cold1125_oracle_ppo", "PPO random init, oracle-cost reward, 11-25 run (best val at update 4)", "vs_default", "vs_rule"),
        ("cold1125_gain_ppo", "PPO random init, token-time reward, 11-25 run", "vs_default", "vs_rule"),
        ("cold_probe_oracle_ppo_u90", "PPO random init, oracle-cost reward, re-run 120 updates (best val at update 90)", "vs_default", "vs_rule"),
        ("value_one_cycle", "One-cycle value policy (11-27; regression, see part 3)", "value_vs_default", "value_vs_rule"),
        ("value_sequential", "Sequential value policy (11-27; regression, see part 3)", "value_vs_default", "value_vs_rule"),
        ("one_cycle_clairvoyant_depth_b20", "One-cycle clairvoyant, depth at budget 20", "vs_default", "vs_rule"),
        ("dp_clairvoyant_depth_b20", "DP clairvoyant, depth at budget 20", "vs_default", "vs_rule"),
        ("value_dp_clairvoyant_16", "DP clairvoyant over the value policy's 16 (tau, budget) actions", "value_vs_default", "value_vs_rule"),
    ]
    t = {"description": "RL-episode simulator of vispec/rl/oracle_train.py and value_train.py (cost model fit on "
                        "the 11-25 train split, common token cap) on the 71-prompt test split (20/20/11/20). "
                        "All policies loaded as selected on the validation split.", "rows": {}}
    w("### (a2) Simulation, learned policies on the 71-prompt test split (RL-episode simulator)")
    w("")
    w("Different prompts and cost fit from (a1): cost model fit on the 230 training prompts only, every arm credited "
      "the same token cap. PPO acts on depth 1-6 at budget 20; the value policies pick one of 16 "
      "(threshold, budget) pairs per cycle. Reference rows of (a1) on these 71 prompts: rule vs default "
      f"{fmt(get(C, ('sim_vs_live_71', 'pooled_over_prompts', 'confidence_vs_default', 'motsim', 'pct')))} in the motivation "
      f"simulator ({src(CJ, ('sim_vs_live_71', 'pooled_over_prompts', 'confidence_vs_default', 'motsim'))}).")
    w("")
    w("| Policy | COCO caption | ScienceQA | TextVQA | DocVQA | Mean over datasets | Pooled 71 prompts vs default | Pooled 71 prompts vs rule | Source |")
    w("|---|---|---|---|---|---|---|---|---|")
    for key, label, gd, gr in arms2:
        cells = [cell_c(rs + ("per_dataset", ds, gd, key)) for ds in DATASETS]
        cells.append(cell_c(rs + ("mean_over_datasets", gd, key)))
        cells.append(cell_c(rs + ("pooled_over_prompts", gd, key)))
        cells.append(cell_c(rs + ("pooled_over_prompts", gr, key)))
        t["rows"][key] = {"label": label, **{n: c for n, c in zip(
            DATASETS + ("mean_over_datasets_vs_default", "pooled_vs_default", "pooled_vs_rule"), cells)}}
        w(row_md(cells, label))
    o25 = "results/2026-11-25_oracle_rl/results.json"
    v27 = "results/2026-11-27_value_rl/results.json"
    w("")
    w(f"Cross-check: the default, fixed, rule, both warm-start PPO and the depth clairvoyant arms reproduce the stored "
      f"test-split simulation to machine precision ({src(o25, ('training', 'test'))}; memo "
      f"{md_line('results/2026-11-25_oracle_rl/summary.md', '| COCO Caption | +5.11%')}-54), and the value arms reproduce "
      f"{src(v27, ('training', 'test'))} exactly. The re-run probe policy is the validation-selected update-90 checkpoint "
      f"of `reruns/cold_probe_oracle_s0.stdout.txt` (validation/fixed20 "
      f"{get(C, rs + ('probe_policy', 'validation_vs_fixed20')):.4f}, rule 1.0338 on the same validation split, "
      f"{md_line(REL + '/reruns/cold_probe_oracle_s0.stdout.txt', 'val rule by tau')}).")
    tables["a2_learned_policies_rlsim_test71"] = t
    w("")

    # ------------------------------------------------------------------ (a3) live
    w("### (a3) Live GPU measurements (RTX A6000, batch 1, T=0; stored results)")
    w("")
    w("| Comparison | Prompts | COCO caption | ScienceQA | TextVQA | DocVQA | Pooled over prompts [95% CI] | Source |")
    w("|---|---|---|---|---|---|---|---|")
    t = {"description": "stored live measurements; gain = 100 * (speedup - 1)", "rows": {}}
    p24 = "results/2026-11-24_ppo/results.json"
    h25 = "results/2026-11-25_history_rl/results.json"
    b30 = "vispec_data/bypass_rl/20261130/eval/results.json"
    live_rows = [
        ("ppo1124_vs_default", "PPO random init, throughput reward (11-24) / default", p24,
         lambda ds: ("datasets", ds, "measurement", "paired_comparisons", "ppo_vs_default"),
         ("pooled", "measurement", "paired_comparisons", "ppo_vs_default"), DATASETS, "400"),
        ("rule_vs_default_71", "Rule / default (11-25 test set)", o25,
         lambda ds: ("datasets", ds, "measurement", "paired_comparisons", "confidence_vs_default"),
         ("pooled", "paired_comparisons", "confidence_vs_default"), DATASETS, "71"),
        ("fixed20_vs_default_71", "Fixed (3, 20) / default (11-25)", o25,
         lambda ds: ("datasets", ds, "measurement", "paired_comparisons", "fixed20_vs_default"),
         ("pooled", "paired_comparisons", "fixed20_vs_default"), DATASETS, "71"),
        ("warm_oracle_ppo_vs_default_71", "Warm-start PPO, oracle reward / default (11-25)", o25,
         lambda ds: ("datasets", ds, "measurement", "paired_comparisons", "oracle_ppo_vs_default"),
         ("pooled", "paired_comparisons", "oracle_ppo_vs_default"), DATASETS, "71"),
        ("warm_oracle_ppo_vs_rule_71", "Warm-start PPO, oracle reward / rule (11-25)", o25,
         lambda ds: ("datasets", ds, "measurement", "paired_comparisons", "oracle_ppo_vs_confidence"),
         ("pooled", "paired_comparisons", "oracle_ppo_vs_confidence"), DATASETS, "71"),
        ("warm_gain_ppo_vs_rule_71", "Warm-start PPO, token-time reward / rule (11-25)", o25,
         lambda ds: ("datasets", ds, "measurement", "paired_comparisons", "gain_ppo_vs_confidence"),
         ("pooled", "paired_comparisons", "gain_ppo_vs_confidence"), DATASETS, "71"),
        ("history_rule_vs_default_60", "Rule / default (11-25 history set)", h25,
         lambda ds: ("datasets", ds, "summary", "paired_comparisons", "confidence_vs_default"),
         ("pooled", "paired_comparisons", "confidence_vs_default"), ("sqa", "docvqa"), "60"),
        ("history_one_cycle_ppo_vs_rule_60", "One-cycle PPO (gamma 0) / rule (11-25 history)", h25,
         lambda ds: ("datasets", ds, "summary", "paired_comparisons", "myopic_vs_confidence"),
         ("pooled", "paired_comparisons", "myopic_vs_confidence"), ("sqa", "docvqa"), "60"),
        ("history_seq_ppo_vs_one_cycle_60", "Sequential PPO (gamma 1) / one-cycle PPO (11-25 history)", h25,
         lambda ds: ("datasets", ds, "summary", "paired_comparisons", "sequential_vs_myopic"),
         ("pooled", "paired_comparisons", "sequential_vs_myopic"), ("sqa", "docvqa"), "60"),
        ("value_rule_vs_default_90", "Rule / default (11-27 value set)", v27,
         lambda ds: ("datasets", ds, "summary", "paired_comparisons", "confidence_vs_default"),
         ("pooled", "paired_comparisons", "confidence_vs_default"), ("sqa", "docvqa"), "90"),
        ("value_one_cycle_vs_rule_90", "One-cycle value policy / rule (11-27)", v27,
         lambda ds: ("datasets", ds, "summary", "paired_comparisons", "myopic_vs_confidence"),
         ("pooled", "paired_comparisons", "myopic_vs_confidence"), ("sqa", "docvqa"), "90"),
        ("value_sequential_vs_rule_90", "Sequential value policy / rule (11-27)", v27,
         lambda ds: ("datasets", ds, "summary", "paired_comparisons", "sequential_vs_confidence"),
         ("pooled", "paired_comparisons", "sequential_vs_confidence"), ("sqa", "docvqa"), "90"),
        ("value_sequential_vs_one_cycle_90", "Sequential value / one-cycle value (11-27)", v27,
         lambda ds: ("datasets", ds, "summary", "paired_comparisons", "sequential_vs_myopic"),
         ("pooled", "paired_comparisons", "sequential_vs_myopic"), ("sqa", "docvqa"), "90"),
        ("value_sequential_vs_default_90", "Sequential value policy / default (11-27)", v27,
         lambda ds: ("datasets", ds, "summary", "paired_comparisons", "sequential_vs_default"),
         ("pooled", "paired_comparisons", "sequential_vs_default"), ("sqa", "docvqa"), "90"),
        ("bypass_rule_vs_default_60", "Rule / default (11-30 bypass set)", b30,
         lambda ds: ("per_dataset", ds, "paired", "confidence_vs_default"),
         ("pooled", "paired", "confidence_vs_default"), ("sqa", "docvqa"), "60"),
        ("bypass_sequential_vs_rule_60", "Sequential bypass regression / rule (11-30)", b30,
         lambda ds: ("per_dataset", ds, "paired", "sequential_vs_confidence"),
         ("pooled", "paired", "sequential_vs_confidence"), ("sqa", "docvqa"), "60"),
        ("bypass_one_cycle_vs_rule_60", "One-cycle bypass regression / rule (11-30)", b30,
         lambda ds: ("per_dataset", ds, "paired", "myopic_vs_confidence"),
         ("pooled", "paired", "myopic_vs_confidence"), ("sqa", "docvqa"), "60"),
    ]
    for key, label, path, dkeys, pkeys, dss, n in live_rows:
        cells = [cell_ratio(path, dkeys(ds)) if ds in dss else None for ds in DATASETS]
        pooled = cell_ratio(path, pkeys)
        t["rows"][key] = {"label": label, "prompts": int(n), **{ds: c for ds, c in zip(DATASETS, cells) if c},
                          "pooled_over_prompts": pooled}
        texts = [c["text"].split(" [")[0] if c else "-" for c in cells]
        sources = "; ".join([c["source"] for c in cells if c] + [pooled["source"]])
        w(f"| {label} | {n} | " + " | ".join(texts) + f" | {pooled['text']} | {sources} |")
    m23 = "results/2026-11-23_motivation/results.json"
    for key, label, vk, ck in (
            ("sweep_fixed_cv_live", "Best fixed budget, cross-validated (11-23 live sweep, 36 configs)",
             ("best_cross_fitted", "gain_vs_default_pct"), None),
            ("sweep_fixed_insample_live", "Best fixed budget, in-sample pick (11-23 live sweep, optimistic)",
             ("best_gain_in_sample_pct",), ("best_gain_ci_pct",))):
        cells = []
        for ds in DATASETS:
            base = ("measured", ds)
            v = get(J(m23), base + vk)
            ci = get(J(m23), base + ck) if ck else None
            cells.append({"value": v, "ci95": ci, "source": src(m23, base + vk), "text": fmt(v, ci)})
        mean = sum(c["value"] for c in cells) / len(cells)
        t["rows"][key] = {"label": label, "prompts": 400, **{ds: c for ds, c in zip(DATASETS, cells)},
                          "mean_over_datasets": {"value": mean, "ci95": None, "source": "mean of the four cells",
                                                 "text": fmt(mean)}}
        w(f"| {label} | 4 x 100 | " + " | ".join(c["text"] for c in cells)
          + f" | - (mean over datasets {mean:+.2f}) | " + "; ".join(c["source"] for c in cells) + " |")
    w("")
    w(f"Sweep rows: the memo prints the same values ({md_line(m1123, '| COCO caption | 100 | 34.2')}-14); configurations "
      f"were picked per dataset, so there is no pooled ratio.")
    tables["a3_live"] = t
    by = J(b30)["per_dataset"]
    w("")
    w(f"Memo lines for the same live numbers: {md_line('results/README.md', '| 처음부터 학습한 PPO')}-14, "
      f"{md_line('results/2026-11-24_ppo/summary.md', '| 전체 | 400 |')}, {md_line('results/2026-11-25_oracle_rl/summary.md', '| 전체 | 71 |')}, "
      f"{md_line('results/2026-11-25_history_rl/summary.md', '| 순차 PPO 대 한 사이클 정책 |')}, "
      f"{md_line('results/2026-11-27_value_rl/summary.md', '| 순차 가치 대 한 사이클 가치 |')}-22. Bypass arms: bypassed cycles "
      f"sqa {by['sqa']['bypassed_cycles']['sequential']}/{by['sqa']['verified_cycles']['sequential']}, docvqa "
      f"{by['docvqa']['bypassed_cycles']['sequential']}/{by['docvqa']['verified_cycles']['sequential']} for the sequential arm "
      f"({src(b30, ('per_dataset', 'sqa', 'bypassed_cycles'))}, {src(b30, ('per_dataset', 'docvqa', 'bypassed_cycles'))}); "
      f"the bypass memo does not exist (the run is only in `vispec_data/bypass_rl/20261130`).")
    w("")

    # ------------------------------------------------------------------ (b) planning share
    w("## (b) Planning share")
    w("")
    w("S = how much shorter the DP hindsight oracle's simulated time is than the one-cycle clairvoyant's (same "
      "action space, same traces): `full` = request time, `decode` = request time minus the per-prompt prefix "
      "(image encoding + prefill + first tree), `per token` = decode time per output token (the two rollouts can "
      "stop at different lengths in the motivation simulator). Both arms know the future, so S is the part of "
      "the hindsight headroom that needs look-ahead (planning) rather than knowledge of the current cycle. It is "
      "not a bound on what a causal RL policy can gain from planning.")
    w("")
    t = {"description": "planning share S in %, per dataset", "rows": {}}
    pl = ("ladder_motivation_sim", "per_dataset")
    w("| Dataset | 36 budgets: full | 36: decode | 36: per token | Depth only, size 30 (motivation sim): full | decode | per token | Source |")
    w("|---|---|---|---|---|---|---|---|")
    for ds in DATASETS + ("mean",):
        if ds == "mean":
            base = ("ladder_motivation_sim", "mean_over_datasets", "planning_share")
            label = "Mean over datasets"
            cells = [cell_c(base + (sp, m), sign=False) for sp in ("36", "depth_only_size30")
                     for m in ("full_request", "decode_only", "decode_per_token")]
        else:
            label = DSNAME[ds]
            cells = [cell_c(pl + (ds, "planning_share", sp, m), sign=False) for sp in ("36", "depth_only_size30")
                     for m in ("full_request", "decode_only", "decode_per_token")]
        t["rows"][f"motivation_{ds}"] = {"label": label, **{f"{sp}_{m}": c for (sp, m), c in zip(
            [(sp, m) for sp in ("36", "depth_only_size30") for m in ("full_request", "decode_only", "decode_per_token")], cells)}}
        w(row_md(cells, label))
    w("")
    w("Depth only at budget 20 (the action space of the trained PPO policies; RL-episode simulator, train-split cost "
      "model, common token cap so `decode` = `per token`):")
    w("")
    w("| Dataset | Split traces: n | full | decode | Sealed traces: n | full | decode | Source |")
    w("|---|---|---|---|---|---|---|---|")
    sp20 = ("rlsim_test_split", "planning_share_depth_b20_split_traces")
    sealed = ("planning_share_depth_b20_sealed246",)
    for ds in DATASETS:
        a = [cell_c(sp20 + ("per_dataset", ds, m), sign=False) for m in ("full_request", "decode_only")]
        b = [cell_c(sealed + ("per_dataset", ds, m), sign=False) for m in ("full_request", "decode_only")]
        na = get(C, sp20 + ("per_dataset", ds, "prompts"))
        nb = get(C, sealed + ("per_dataset", ds, "prompts"))
        t["rows"][f"depth_b20_{ds}"] = {"label": DSNAME[ds], "split_n": na, "split_full": a[0], "split_decode": a[1],
                                        "sealed_n": nb, "sealed_full": b[0], "sealed_decode": b[1]}
        srcs = "; ".join(c["source"] for c in a + b)
        w(f"| {DSNAME[ds]} | {na} | {a[0]['text']} | {a[1]['text']} | {nb} | {b[0]['text']} | {b[1]['text']} | {srcs} |")
    ma = [cell_c(sp20 + ("mean_over_datasets", m), sign=False) for m in ("full_request", "decode_only")]
    w(f"| Mean over datasets | 354 | {ma[0]['text']} | {ma[1]['text']} | 246 | pooled sums "
      f"{get(C, sealed + ('pooled_sum_full_request_pct',)):.2f} | {get(C, sealed + ('pooled_sum_decode_only_pct',)):.2f} | "
      f"{ma[0]['source']}; {ma[1]['source']}; {src(CJ, sealed + ('pooled_sum_full_request_pct',))}; "
      f"{md_line(REL + '/reruns/sealed_probe.stdout.txt', 'planning share [all, n=246]')} |")
    t["rows"]["depth_b20_mean"] = {"split_full": ma[0], "split_decode": ma[1],
                                   "sealed_pooled_full": {"value": get(C, sealed + ("pooled_sum_full_request_pct",)),
                                                          "source": src(CJ, sealed + ("pooled_sum_full_request_pct",))},
                                   "sealed_pooled_decode": {"value": get(C, sealed + ("pooled_sum_decode_only_pct",)),
                                                            "source": src(CJ, sealed + ("pooled_sum_decode_only_pct",))}}
    w("")
    w("Split traces = the 230 + 53 + 71 traces of the 11-25 splits (TextVQA 54). Sealed traces = the 246 traces "
      "no 11-25 policy was trained, selected or tested on (46 unused motivation TextVQA + 200 A0 V-set replays, as in "
      "`evidence/c2_coldstart/sealed_probe.py`); nothing is selected on them here. The LLaDA-V gate used a 10% "
      f"planning bar ({md_line('results/README.md', '오라클에 계획(beam 3)')}).")
    tables["b_planning_share"] = t
    w("")

    # ------------------------------------------------------------------ (c) simulator vs live
    w("## (c) Simulator vs live on the same 71 test prompts")
    w("")
    w("Live = stored GPU runs `vispec_data/oracle_rl/20261125/eval/<ds>/prompts.jsonl`. `live (n_out)` credits "
      "`n_out / wall` (the definition of `evidence/sim_vs_live/sim_vs_live_rule.py`); `live (official)` credits the "
      "tokens up to the common cap, `len(tokens) / wall` (the definition of the 11-25 memo). Motivation simulator: "
      "cost model fit on all profiled prompts (as in `sim_vs_live_rule.py`); RL-episode simulator: train-split cost "
      "model, common token cap.")
    w("")
    w("| Set | n | Rule / default, live (n_out) | live (official) | motivation sim | sim - live (pp) | RL-episode sim | Cycles rule live / sim | Source |")
    w("|---|---|---|---|---|---|---|---|---|")
    t = {"description": "rule vs default, simulated vs live on the same prompts", "rows": {}}
    svl = ("sim_vs_live_71",)
    for ds in DATASETS + ("pooled",):
        base = svl + (("per_dataset", ds) if ds != "pooled" else ("pooled_over_prompts",))
        key = base + ("confidence_vs_default",)
        cells = [cell_c(key + ("live_nout",)), cell_c(key + ("live_official",)), cell_c(key + ("motsim",)),
                 cell_c(key + ("motsim_minus_live_nout_pp",)), cell_c(key + ("rlsim",))]
        cyc = get(C, base + ("cycles_total",))
        n = get(C, base + ("prompts",))
        label = DSNAME.get(ds, "Pooled (71 prompts)")
        t["rows"][ds] = {"label": label, "prompts": n, "live_nout": cells[0], "live_official": cells[1], "motsim": cells[2],
                         "motsim_minus_live_nout_pp": cells[3], "rlsim": cells[4],
                         "cycles": {"value": cyc, "source": src(CJ, base + ("cycles_total",))}}
        w(f"| {label} | {n} | " + " | ".join(c["text"] for c in cells)
          + f" | {cyc['live_confidence']:.0f} / {cyc['motsim_confidence']:.0f} | "
          + "; ".join(c["source"] for c in cells) + f"; {src(CJ, base + ('cycles_total',))} |")
    w("")
    w("Other comparisons on the same 71 prompts (pooled over prompts; RL-episode simulator vs live official):")
    w("")
    w("| Comparison | live (official) | RL-episode sim | sim - live (pp) | Source |")
    w("|---|---|---|---|---|")
    for key, label in (("fixed20_vs_default", "Fixed (3, 20) / default"), ("oracle_ppo_vs_default", "Warm-start PPO (oracle reward) / default"),
                       ("oracle_ppo_vs_confidence", "Warm-start PPO (oracle reward) / rule"),
                       ("gain_ppo_vs_confidence", "Warm-start PPO (token-time reward) / rule")):
        k = svl + ("pooled_over_prompts", key)
        cells = [cell_c(k + ("live_official",)), cell_c(k + ("rlsim",)), cell_c(k + ("rlsim_minus_live_official_pp",))]
        t["rows"][f"pooled_{key}"] = {"label": label, "live_official": cells[0], "rlsim": cells[1], "rlsim_minus_live_official_pp": cells[2]}
        w(row_md(cells, label))
    ev = "results/2026-12-08_vispec_rl_review/evidence/sim_vs_live/sim_vs_live_rule.out.txt"
    w("")
    w(f"The motivation-simulator and `live (n_out)` columns reproduce `{ev}` ({md_line(ev, 'pooled')}); the `live (official)` "
      f"column reproduces {src(o25, ('pooled', 'paired_comparisons', 'confidence_vs_default'))} (point estimates identical; "
      "intervals differ slightly because of the bootstrap seed and 10,000 vs 2,000 resamples).")
    tables["c_sim_vs_live"] = t
    w("")

    # ------------------------------------------------------------------ (d) T=1 bound
    w("## (d) Clairvoyant depth-shrink bound at T=0 and T=1")
    w("")
    w("Logs: `vispec_data/checklist/main/<ds>/s0_vispec_r1` (T=0) and `s1_vispec_t1` (T=1), ViSpec 3x30, the same 100 "
      "prompts per dataset (DocVQA was not run in the checklist). A cycle that accepted `a` draft tokens (0-4) is "
      "assumed to have needed depth `max(a - 1, 1)`; the bound saves `w1 x (3 - needed depth)` per cycle (w1 = per-level "
      "draft cost of the 11-23 cost model) relative to a 3x30 cycle at context 2400.")
    w("")
    w("**Assumption, stated explicitly:** the bound assumes that a shallower tree would still have accepted "
      "`min(a, levels)` tokens in that cycle and that the rest of the generation is unchanged. This holds exactly only at "
      "T=0, where the target continuation is fixed and a smaller tree's candidates are a subset of the larger tree's. At "
      "T=1 acceptance is a random draw that depends on the tree, so the T=1 column is an approximation, not a bound. The "
      "bound also ignores the size axis, the deeper-tree side (only proxied by the share of saturated cycles, a = 4) and "
      "needs clairvoyance of `a`.")
    w("")
    w("| Dataset | T | Cycles | Mean accepted | Zero-accept % | Saturated (a = 4) % | Shrink saving, % of decode-cycle time [95% CI] | Wall tok/s | Source |")
    w("|---|---|---|---|---|---|---|---|---|")
    t = {"description": "clairvoyant depth-shrink bound", "rows": {}}
    for ds in ("coco_caption", "sqa", "textvqa"):
        for tag in ("T0", "T1"):
            base = ("t1_bound", ds, tag)
            e = get(C, base)
            c = cell_c(base + ("shrink_saving_pct_of_cycle",), sign=False)
            t["rows"][f"{ds}_{tag}"] = {"label": f"{DSNAME[ds]} {tag}", "cycles": e["cycles"], "mean_accepted": e["mean_accepted"],
                                        "zero_accept_pct": e["zero_accept_pct"], "saturated_a4_pct": e["saturated_a4_pct"],
                                        "shrink_saving": c, "wall_tok_s": e["wall_tok_s"], "source": src(CJ, base)}
            w(f"| {DSNAME[ds]} | {tag[1]} | {e['cycles']} | {e['mean_accepted']:.2f} | {e['zero_accept_pct']:.1f} | "
              f"{e['saturated_a4_pct']:.1f} | {c['text']} | {e['wall_tok_s']:.1f} | {src(CJ, base)} |")
        d = cell_c(("t1_bound", ds, "T1_minus_T0_pp"))
        t["rows"][f"{ds}_T1_minus_T0_pp"] = d
        w(f"| {DSNAME[ds]} | T1 - T0 (pp) | | | | | {d['text']} | | {d['source']} |")
    w("")
    w(f"Reproduces `evidence/c4_t1/t1_bound.py` (rerun `{REL}/reruns/t1_bound.stdout.txt`).")
    tables["d_t1_bound"] = t
    w("")
    rl = rl_section(w)
    repro = repro_section(w)
    w("![ladder](fig_ladder.png)")
    w("")
    w("`fig_ladder.png`: one bar per rung = unweighted mean over the datasets that have the rung; markers = single "
      "datasets. Blue solid bars = simulation (two simulators, see group labels); orange hatched bars = live GPU. Numbers "
      "are in the tables above.")
    w("")

    with open(f"{OUT}/tables.md", "w") as f:
        f.write("\n".join(finalize(line) for line in md) + "\n")
    with open(f"{OUT}/tables.json", "w") as f:
        json.dump(tables, f, indent=1)
    tables["rl_or_regression"] = rl
    tables["reproduction"] = repro
    with open(f"{OUT}/tables.json", "w") as f:
        json.dump(tables, f, indent=1)
    results = {"about": "E3 consolidated numbers for the ViSpec RL appendix; see notes.md. 'computed' = computed.json "
                        "(numbers derived here, with CIs); 'tables' = every table cell with value, ci95 and file:line source.",
               "computed": C, "tables": tables}
    with open(f"{OUT}/results.json", "w") as f:
        json.dump(results, f, indent=1)
    figure(tables)
    print("wrote tables.md, tables.json, fig_ladder.png")


def quote(path, a, b):
    lines = open(f"{ROOT}/{path}").read().split("\n")[a - 1:b]
    return [f"`{path}:{a}-{b}`" if b > a else f"`{path}:{a}`", "", "```python", *lines, "```", ""]


def rl_section(w):
    """Task part 3: are the 11-27 value policy and the 11-30 bypass policy RL?"""
    vt, bt, bp, ot, ht = ("vispec/rl/value_train.py", "vispec/rl/bypass_train.py", "vispec/rl/bypass_policy.py",
                          "vispec/rl/oracle_train.py", "vispec/rl/history_train.py")
    bpol = "vispec_data/bypass_rl/20261130/train/policies.json"
    blog = "vispec_data/bypass_rl/20261130/logs/training.log"
    b30 = "vispec_data/bypass_rl/20261130/eval/results.json"
    w("## Part 3. Are the 11-27 value policy and the 11-30 bypass policy RL?")
    w("")
    w("**Verdict: neither is RL.** Both are supervised regressions (MSE) of exact, trace-computed per-action cost "
      "differences, with every action labelled at every visited root. The \"sequential\" targets are the exact cost of "
      "taking an action once and then following the fixed confidence rule, computed by a backward pass over the "
      "recorded trace. That is Q of the fixed rule, not a value bootstrapped from the learned network. Nothing is "
      "learned from sampled rewards, and there is no policy-gradient or TD update. In RL terms each fit is a single "
      "policy-improvement step over the rule with full-information labels (a contextual-bandit fit with "
      "counterfactual labels). The trained RL in this line of work is the PPO in `oracle_train.py`, "
      "`history_train.py` and `train_ppo.py`, plus the drafter policy gradient (R2).")
    w("")
    w("### 11-27 value policy (`vispec/rl/value_train.py`)")
    w("")
    for blk in (quote(vt, 1, 1), quote(vt, 35, 40), quote(vt, 94, 101), quote(vt, 112, 119), quote(vt, 192, 193),
                quote(vt, 281, 281)):
        for line in blk:
            w(line)
    w("Targets: `myopic` = exact one-cycle cost saving vs the rule's action; `sequential` = "
      "`anchor_value[pos] - (cycle_times[pos, a] + anchor_value[next_roots[pos, a]])`, i.e. V_rule(s) - Q_rule(s, a), both "
      "read off the trace. Exploration (lines 112-114) only chooses which roots are visited, and all 16 actions are "
      "labelled there. Checkpoint, epoch and switching margin are picked on the validation split (lines 198-209).")
    w("")
    w("### 11-30 draft-bypass policy (`vispec/rl/bypass_train.py`, `bypass_policy.py`, `vispec_data/bypass_rl/20261130`)")
    w("")
    for blk in (quote(bt, 1, 1), quote(bt, 165, 170), quote(bt, 296, 307), quote(bt, 321, 322), quote(bt, 413, 414),
                quote(bp, 46, 47)):
        for line in blk:
            w(line)
    pol = J(bpol)["policies"]
    w(f"Outcome: validation selected the never-switch margin for both arms: `margin` = {pol['myopic']['margin']:.0f} ms "
      f"({src(bpol, ('policies', 'myopic', 'margin'))}) and {pol['sequential']['margin']:.0f} ms "
      f"({src(bpol, ('policies', 'sequential', 'margin'))}); `{blog}` lines 7-8 log `validation 1.0000x anchor, "
      f"margin 1e+06 ms` ({md_line(blog, 'myopic: validation')}, {md_line(blog, 'sequential: validation')}). Live, "
      f"the learned arms bypassed 0 cycles ({src(b30, ('per_dataset', 'sqa', 'bypassed_cycles'))}, "
      f"{src(b30, ('per_dataset', 'docvqa', 'bypassed_cycles'))}), produced the same outputs as the rule on 60/60 prompts "
      f"({src(b30, ('pooled', 'paired', 'sequential_vs_confidence', 'same_output_prompts'))}) and were 0.09% slower "
      f"({src(b30, ('pooled', 'paired', 'sequential_vs_confidence'))}). [inference] The slowdown is the per-cycle CPU "
      "feature and MLP evaluation in `bypass_policy.py:65-74`; the policy itself always returned \"draft\".")
    w("")
    w("### For contrast: the genuinely RL-trained controllers")
    w("")
    for blk in (quote(ot, 204, 206), quote(ot, 214, 218), quote(ot, 273, 273), quote(ht, 208, 208), quote(ht, 221, 227)):
        for line in blk:
            w(line)
    w("Sampled actions, per-step rewards and clipped PPO updates (`vispec/rl/ppo.py:68-71`). The 11-25 history "
      "\"one-cycle\" arm is PPO with gamma 0 (`history_train.py:24`), so it is RL in the contextual-bandit form.")
    w("")
    return {
        "value_policy_1127": {"is_rl": False, "method": "MSE regression of exact trace-computed per-action costs "
                              "(one-cycle saving; V_rule - Q_rule for the sequential arm); all 16 actions labelled per state",
                              "sources": [f"{vt}:1", f"{vt}:35-40", f"{vt}:94-101", f"{vt}:112-119", f"{vt}:192-193", f"{vt}:281"]},
        "bypass_policy_1130": {"is_rl": False, "method": "MSE regression of exact trace-computed cost differences of "
                               "bypass vs draft followed by the rule; validation chose the never-switch margin (1e6 ms); "
                               "0 bypassed cycles live",
                               "sources": [f"{bt}:1", f"{bt}:165-170", f"{bt}:296-307", f"{bt}:321-322", f"{bt}:413-414",
                                           src(bpol, ("policies", "myopic", "margin")), src(bpol, ("policies", "sequential", "margin")),
                                           md_line(blog, "myopic: validation"), src(b30, ("per_dataset", "sqa", "bypassed_cycles"))]},
        "rl_trained": {"is_rl": True, "items": ["11-24 PPO (vispec/rl/train_ppo.py)", "11-25 oracle_rl PPO, random init and "
                       "warm start (vispec/rl/oracle_train.py:204-218, 273)", "11-25 history PPO gamma 0/1 and oracle-reward "
                       "(vispec/rl/history_train.py:24, 208, 221-237)", "12-02 drafter policy gradient R2 (results/README.md:32)"]},
    }


def repro_section(w):
    """Task part 1: did the evidence scripts reproduce their saved outputs?"""
    ev = "results/2026-12-08_vispec_rl_review/evidence"
    rr = f"{REL}/reruns"
    review = open(f"{ROOT}/results/2026-12-08_vispec_rl_review/review_workflow_result.json").read()
    rows = []

    def norm(text):
        text = re.sub(r"load(ed in)? [0-9.]+s", "load Xs", text)
        text = re.sub(r"total [0-9.]+s", "total Xs", text)
        return re.sub(r"train [0-9.]+s for (\d+) updates \([0-9.]+s/update\)", r"train Xs for \1 updates", text)

    # sim_vs_live_rule.py
    a = open(f"{ROOT}/{ev}/sim_vs_live/sim_vs_live_rule.out.txt").read()
    b = open(f"{ROOT}/{rr}/sim_vs_live_rule.stdout.txt").read()
    rows.append(("sim_vs_live/sim_vs_live_rule.py", f"{ev}/sim_vs_live/sim_vs_live_rule.out.txt", f"{rr}/sim_vs_live_rule.stdout.txt",
                 "exactly" if a == b else "differs", "byte-identical stdout" if a == b else "stdout differs"))
    # ladder_by_draft.py
    x, y = J(f"{ev}/sim_vs_live/ladder_all.json"), J(f"{rr}/ladder_all.json")
    stats = {"n": 0, "same": 0, "maxdiff": 0.0, "other": 0}

    def cmp(u, v):
        if isinstance(u, dict):
            if set(u) != set(v):
                stats["other"] += 1
                return
            for k in u:
                if k != "seconds":
                    cmp(u[k], v[k])
        elif isinstance(u, list):
            if len(u) != len(v):
                stats["other"] += 1
                return
            for p, q in zip(u, v):
                cmp(p, q)
        elif isinstance(u, (int, float)) and not isinstance(u, bool):
            stats["n"] += 1
            stats["same"] += int(u == v)
            stats["maxdiff"] = max(stats["maxdiff"], abs(u - v))
        elif u != v:
            stats["other"] += 1
    cmp(x, y)
    ok = stats["same"] == stats["n"] and stats["other"] == 0
    rows.append(("sim_vs_live/ladder_by_draft.py (sources motivation,A0,S2,S4,R2)", f"{ev}/sim_vs_live/ladder_all.json",
                 f"{rr}/ladder_all.json", "exactly" if ok else "differs",
                 f"{stats['same']}/{stats['n']} numeric fields bit-identical (timing fields `seconds` excluded)"))
    # sealed_probe.py and cold_probe.py
    for script, saved, new in (("c2_coldstart/sealed_probe.py", f"{ev}/c2_coldstart/sealed_probe.txt", f"{rr}/sealed_probe.stdout.txt"),
                               ("c2_coldstart/cold_probe.py oracle 0 120 (extra)", f"{ev}/c2_coldstart/cold_oracle_s0.txt",
                                f"{rr}/cold_probe_oracle_s0.stdout.txt")):
        a, b = norm(open(f"{ROOT}/{saved}").read()), norm(open(f"{ROOT}/{new}").read())
        rows.append((script, saved, new, "exactly" if a == b else "differs",
                     "identical except wall-clock timing" if a == b else "stdout differs"))
    # planning_share_v2.py: no saved stdout; compare with the numbers quoted in the review
    out = open(f"{ROOT}/{rr}/planning_share_v2.stdout.txt").read()
    full = re.findall(r"S\(full request\) ([0-9.]+)%", out)
    tok = re.findall(r"S\(decode time per output token\) ([0-9.]+)% \[([0-9.]+), ([0-9.]+)\]", out)
    q_full, q_tok = "/".join(full), "/".join(t[0] for t in tok)
    lo, hi = min(float(t[1]) for t in tok), max(float(t[2]) for t in tok)
    quoted = f"S = {q_full}% of request time and {q_tok}% of decode time per token (CIs within [{lo:.2f}, {hi:.2f}])"
    ok = quoted in review
    rows.append(("planning_share/planning_share_v2.py", "no saved stdout; numbers quoted in review_workflow_result.json",
                 f"{rr}/planning_share_v2.stdout.txt", "within rounding" if ok else "differs",
                 f"rerun gives the quoted string verbatim: '{quoted}'" if ok else "quoted string not found"))
    # t1_bound.py
    out = open(f"{ROOT}/{rr}/t1_bound.stdout.txt").read()
    sav = re.findall(r"(\w+)\s+(T[01]) .*?sat\(a==4\)\s+([0-9.]+)% \| clairvoyant shrink saving\s+([0-9.]+)%", out)
    t1 = " / ".join(s[3] for s in sav if s[1] == "T1")
    t0 = " / ".join(s[3] for s in sav if s[1] == "T0")
    s1 = " / ".join(s[2] for s in sav if s[1] == "T1")
    s0 = " / ".join(s[2] for s in sav if s[1] == "T0")
    q1 = f"{t1}% of decode-cycle time at T=1, vs {t0}% at T=0"
    q2 = f"{s1}% at T=1, vs {s0}% at T=0"
    ok = q1 in review and q2 in review
    rows.append(("c4_t1/t1_bound.py", "no saved stdout; numbers quoted in review_workflow_result.json",
                 f"{rr}/t1_bound.stdout.txt", "within rounding" if ok else "differs",
                 f"rerun gives the quoted strings verbatim: '{q1}'; saturated '{q2}'" if ok else "quoted string not found"))
    w("## Part 1. Reproduction of the evidence scripts (CPU, `CUDA_VISIBLE_DEVICES=`)")
    w("")
    w("| Script (`evidence/...`) | Saved output | Rerun output | Reproduces | Detail |")
    w("|---|---|---|---|---|")
    for r in rows:
        w(f"| `{r[0]}` | `{r[1]}` | `{r[2]}` | {r[3]} | {r[4]} |")
    w("")
    return [dict(zip(("script", "saved", "rerun", "status", "detail"), r)) for r in rows]


def figure(tables):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    blue, orange, ink, ink2, grid = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
    markers = {"coco_caption": "o", "sqa": "s", "textvqa": "^", "docvqa": "D"}
    dodge = {"coco_caption": 0.255, "sqa": 0.085, "textvqa": -0.085, "docvqa": -0.255}  # keep near-equal values visible
    a1 = tables["a1_ladder_motivation_sim"]["rows"]
    a2 = tables["a2_learned_policies_rlsim_test71"]["rows"]
    a3 = tables["a3_live"]["rows"]

    def ds_vals(row):
        return {ds: row[ds]["value"] for ds in DATASETS if ds in row and row[ds]}

    groups = [
        ("Simulation: motivation simulator, 100 prompts per dataset", "sim", [
            ("Best fixed budget (cross-validated)", ds_vals(a1["fixed_cv"])),
            ("Confidence rule (cross-validated)", ds_vals(a1["rule_cv"])),
            ("One-cycle clairvoyant (36 budgets)", ds_vals(a1["one_cycle_clairvoyant_36"])),
            ("DP hindsight oracle (36 budgets)", ds_vals(a1["dp_oracle_36"])),
            ("DP hindsight oracle (extended, 64)", ds_vals(a1["dp_oracle_extended"])),
        ]),
        ("Simulation: RL-episode simulator, 71 test prompts", "sim", [
            ("Confidence rule (tau 0.1, budget 20)", ds_vals(a2["rule_tau0.1_b20"])),
            ("PPO, warm-start at rule (oracle reward)", ds_vals(a2["warm_oracle_ppo"])),
            ("PPO, random init, 11-25 run (update 4)", ds_vals(a2["cold1125_oracle_ppo"])),
            ("PPO, random init, re-run (update 90)", ds_vals(a2["cold_probe_oracle_ppo_u90"])),
            ("Sequential value policy (regression)", ds_vals(a2["value_sequential"])),
            ("DP clairvoyant, depth at budget 20", ds_vals(a2["dp_clairvoyant_depth_b20"])),
        ]),
        ("Live GPU (A6000, T=0)", "live", [
            ("Best fixed budget, cross-validated (sweep)", ds_vals(a3["sweep_fixed_cv_live"])),
            ("Confidence rule (71 test prompts)", ds_vals(a3["rule_vs_default_71"])),
            ("PPO, warm-start at rule (71 test prompts)", ds_vals(a3["warm_oracle_ppo_vs_default_71"])),
            ("PPO, random init, 11-24 (400 prompts)", ds_vals(a3["ppo1124_vs_default"])),
            ("Sequential value policy (90 new prompts)", ds_vals(a3["value_sequential_vs_default_90"])),
        ]),
    ]
    rows = []
    for gname, kind, items in groups:
        rows.append(("header", gname, kind, None))
        for label, vals in items:
            rows.append(("bar", label, kind, vals))
    n = len(rows)
    fig, ax = plt.subplots(figsize=(10.5, 0.42 * n + 1.6), dpi=200)
    ys = list(range(n))[::-1]
    for y, (typ, label, kind, vals) in zip(ys, rows):
        if typ == "header":
            ax.text(-0.575, y, label, transform=ax.get_yaxis_transform(), ha="left", va="center",
                    fontsize=9.5, fontweight="bold", color=ink)
            continue
        mean = sum(vals.values()) / len(vals)
        color = blue if kind == "sim" else orange
        ax.barh(y, mean, height=0.62, color=color if kind == "sim" else "white", edgecolor=color,
                hatch=None if kind == "sim" else "////", linewidth=1.2, zorder=2)
        for ds, v in vals.items():
            ax.scatter(v, y + dodge[ds], marker=markers[ds], s=24, facecolor=ink if kind == "sim" else "white",
                       edgecolor="white" if kind == "sim" else ink, linewidth=1.0, zorder=3)
        xt = max(mean, max(vals.values())) + 0.6 if mean >= 0 else min(mean, min(vals.values())) - 0.6
        ax.text(xt, y, f"{mean:+.1f}", va="center", ha="left" if mean >= 0 else "right", fontsize=8.5, color=ink)
        ax.text(-0.01, y, label + (f"  [{len(vals)} ds]" if len(vals) < 4 else ""), transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=8.5, color=ink2)
    ax.axvline(0, color=ink, linewidth=0.8, zorder=1)
    ax.set_yticks([])
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlim(-8, 32)
    ax.grid(axis="x", color=grid, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(ink2)
    ax.tick_params(axis="x", colors=ink2, labelsize=8.5)
    ax.set_xlabel("Throughput gain vs default ViSpec (depth 3, 30 candidates), %", color=ink, fontsize=9.5)
    fig.text(0.01, 0.985, "ViSpec tree-budget control (LLaVA-1.6-7B, T=0): hindsight headroom vs what causal policies reach",
             fontsize=10.5, color=ink, ha="left", va="top")
    handles = [Patch(facecolor=blue, edgecolor=blue, label="Simulation (mean over datasets)"),
               Patch(facecolor="white", edgecolor=orange, hatch="////", label="Live GPU (mean over datasets)")]
    handles += [Line2D([], [], marker=markers[ds], linestyle="", markerfacecolor=ink, markeredgecolor=ink,
                       markersize=6, label=DSNAME[ds]) for ds in DATASETS]
    ax.legend(handles=handles, loc="lower right", fontsize=8, frameon=False, ncol=1)
    fig.text(0.01, 0.005, "Bars: unweighted mean over the datasets that have the rung ([2 ds] = ScienceQA and DocVQA only); markers: single "
             "datasets, hollow = live.\nSimulation overstates adaptive gains (same 71 prompts: rule +4.3% simulated vs +1.6 to +1.7% live, table c). "
             "Oracles use future acceptances; no causal policy can reach them.",
             fontsize=7.5, color=ink2, ha="left", va="bottom")
    fig.subplots_adjust(left=0.36, right=0.98, top=0.955, bottom=0.095)
    fig.savefig(f"{OUT}/fig_ladder.png")


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    sys.exit(main())
