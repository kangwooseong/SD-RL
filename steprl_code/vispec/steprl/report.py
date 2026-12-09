"""Tables, gate verdicts and confidence intervals from records.jsonl (numpy only, no GPU).

  python -m vispec.steprl.report --records out/gate1/records.jsonl out/gate2/records.jsonl --out results/<date>_steprl_gates

Writes summary.md and results.json. Which sections appear depends on the methods found:
  gate 0  s_only + accept_all        cache check: same answers, step-wise overhead
  gate 1  s_only + l_only            accuracy gap and time ratio of the model pair
  gate 2  fixed:* (+ s_only, l_only) fixed-threshold curve
  gate 3  score_all + l_only + cf:*  where S's first fatal error sits
  gate 4  same files as gate 3       can the features predict that error? (AUROC)
  gate 5  s_only + l_only + fixed:*  oracle router vs best fixed threshold
  main    everything                 accuracy / time table with paired bootstrap intervals

Pass thresholds are the recommended values of the design document; change them with flags.
"""

import argparse
import json
import os

import numpy as np

from .runner import FEAT_NAMES
from .steps import TYPES, format_ok


def load(paths):
    recs = []
    for path in paths:
        with open(path) as f:
            recs += [json.loads(line) for line in f if line.strip()]
    by = {}
    for r in recs:
        by.setdefault(r["method"], {})[r["id"]] = r
    return by


def _paired(by, a, b):
    ids = sorted(set(by[a]) & set(by[b]))
    return ids, [by[a][i] for i in ids], [by[b][i] for i in ids]


def _boot(fn, n, reps=2000, seed=0):
    """95% interval of fn(index array) under resampling of questions."""
    rng = np.random.default_rng(seed)
    vals = [fn(rng.integers(0, n, n)) for _ in range(reps)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def _arr(recs, key):
    return np.array([float(r[key]) for r in recs])


# ----------------------------------------------------------------------------- main table


def main_table(by, ref, tol):
    rows = []
    base = "l_only" if "l_only" in by else None
    for m in sorted(by):
        if m.startswith("cf:"):
            continue
        recs = list(by[m].values())
        row = {
            "method": m,
            "n": len(recs),
            "acc": float(_arr(recs, "correct").mean()),
            "time": float(_arr(recs, "wall").mean()),
            "no_answer": float(_arr(recs, "no_answer").mean()),
            "l_tokens": float(_arr(recs, "l_new").mean()),
        }
        if base and m != base:
            ids, a, b = _paired(by, m, base)
            if ids:
                ta, tb = _arr(a, "wall"), _arr(b, "wall")
                ca, cb = _arr(a, "correct"), _arr(b, "correct")
                row["speedup_vs_l"] = float(tb.mean() / ta.mean())
                row["speedup_ci"] = _boot(lambda i: tb[i].mean() / ta[i].mean(), len(ids))
                row["acc_minus_l"] = float(ca.mean() - cb.mean())
                row["acc_minus_l_ci"] = _boot(lambda i: ca[i].mean() - cb[i].mean(), len(ids))
        if ref and ref in by and m != ref:
            ids, a, b = _paired(by, m, ref)
            if ids:
                ta, tb = _arr(a, "wall"), _arr(b, "wall")
                row["time_vs_ref"] = float(ta.mean() / tb.mean() - 1.0)
                row["time_vs_ref_ci"] = _boot(lambda i: ta[i].mean() / tb[i].mean() - 1.0, len(ids))
        rows.append(row)
    if base:
        floor = by_acc(by, base) - tol
        ok = [r for r in rows if r["acc"] >= floor and r["method"] != base]
        for r in rows:
            r["keeps_accuracy"] = r["acc"] >= floor
        fastest = min(ok, key=lambda r: r["time"])["method"] if ok else None
    else:
        fastest = None
    return {"rows": rows, "fastest_within_tol": fastest, "tol": tol}


def by_acc(by, m):
    return float(_arr(list(by[m].values()), "correct").mean())


def by_time(by, m):
    return float(_arr(list(by[m].values()), "wall").mean())


# ----------------------------------------------------------------------------- gates


def gate0(by, min_agree=0.97):
    ids, a, b = _paired(by, "s_only", "accept_all")
    same_answer = float(np.mean([x["pred"] == y["pred"] for x, y in zip(a, b)]))
    same_text = float(np.mean([x["text"].split() == y["text"].split() for x, y in zip(a, b)]))
    overhead = float(_arr(b, "wall").mean() / _arr(a, "wall").mean() - 1.0)
    return {
        "n": len(ids),
        "same_answer": same_answer,
        "same_text": same_text,
        "stepwise_overhead": overhead,
        "verdict": "pass" if same_answer >= min_agree else "fail",
        "note": "step-wise generation with the KV cache must reproduce plain generation",
    }


def gate1(by, min_gap=0.08, min_ratio=3.0):
    ids, s, l = _paired(by, "s_only", "l_only")
    gap = float(_arr(l, "correct").mean() - _arr(s, "correct").mean())
    ratio = float(_arr(l, "wall").mean() / _arr(s, "wall").mean())
    out = {
        "n": len(ids),
        "acc_s": float(_arr(s, "correct").mean()),
        "acc_l": float(_arr(l, "correct").mean()),
        "acc_gap": gap,
        "acc_gap_ci": _boot(lambda i: _arr(l, "correct")[i].mean() - _arr(s, "correct")[i].mean(), len(ids)),
        "time_s": float(_arr(s, "wall").mean()),
        "time_l": float(_arr(l, "wall").mean()),
        "time_ratio_l_over_s": ratio,
        "format_fail_s": float(np.mean([not format_ok(r["text"]) for r in s])),
        "format_fail_l": float(np.mean([not format_ok(r["text"]) for r in l])),
        "verdict": "pass" if gap >= min_gap and ratio >= min_ratio else "fail",
    }
    if "accept_all" in by:
        steps = [r["steps"] for r in by["accept_all"].values() if r["steps"]]
        out["mean_steps"] = float(np.mean([len(s_) for s_ in steps]))
        out["mean_tokens_per_step"] = float(np.mean([st["feat"][FEAT_NAMES.index("n_tokens")] * 50 for s_ in steps for st in s_]))
    return out


def _fixed_methods(by):
    out = []
    for m in by:
        if m.startswith("fixed:"):
            out.append((float(m.split(":")[1]), m))
    return sorted(out)


def gate2(by, slack=0.03):
    curve = []
    for tau, m in _fixed_methods(by):
        recs = list(by[m].values())
        kept = [st["by"] == "S" for r in recs for st in r["steps"]]
        curve.append({"tau": tau, "acc": by_acc(by, m), "time": by_time(by, m),
                      "s_step_share": float(np.mean(kept)) if kept else 0.0, "n": len(recs)})
    out = {"curve": curve}
    if curve and "s_only" in by and "l_only" in by:
        lo_ok = abs(curve[0]["acc"] - by_acc(by, "s_only")) <= slack
        hi_ok = abs(curve[-1]["acc"] - by_acc(by, "l_only")) <= slack
        out.update(loosest_matches_s=lo_ok, strictest_matches_l=hi_ok,
                   verdict="pass" if lo_ok and hi_ok else "warn")
    return out


def _first_fix(by):
    """question id -> index of the earliest step whose replacement by L fixes the answer (or None)."""
    fix = {}
    for m in by:
        if not m.startswith("cf:"):
            continue
        k = int(m.split(":")[1])
        for qid, r in by[m].items():
            fix.setdefault(qid, None)
            if r["correct"] and (fix[qid] is None or k < fix[qid]):
                fix[qid] = k
    return fix


def gate3(by, min_enrichment=1.5):
    fix = _first_fix(by)
    s = by["score_all"]
    fixed = {q: k for q, k in fix.items() if k is not None and q in s}
    if not fixed:
        return {"n_candidates": len(fix), "n_fixed": 0, "verdict": "fail", "note": "no fixable question"}
    all_steps = [st for r in s.values() for st in r["steps"]]
    base_type = {t: float(np.mean([st["type"] == t for st in all_steps])) for t in TYPES}
    fix_steps = [s[q]["steps"][k] for q, k in fixed.items() if k < len(s[q]["steps"])]
    fix_type = {t: float(np.mean([st["type"] == t for st in fix_steps])) for t in TYPES}
    rel_pos = [k / max(len(s[q]["steps"]) - 1, 1) for q, k in fixed.items()]
    enrich = {t: (fix_type[t] / base_type[t] if base_type[t] > 0 else 0.0) for t in TYPES}
    first_third = float(np.mean([p <= 1 / 3 for p in rel_pos]))
    skewed = max(enrich.values()) >= min_enrichment or first_third >= 0.5
    return {
        "n_candidates": len(fix),
        "n_fixed": len(fixed),
        "never_fixed_share": 1.0 - len(fixed) / max(len(fix), 1),
        "fix_step_index_counts": {str(k): int(v) for k, v in zip(*np.unique(list(fixed.values()), return_counts=True))},
        "fix_in_first_third": first_third,
        "type_share_at_fix": fix_type,
        "type_share_all_steps": base_type,
        "type_enrichment": enrich,
        "verdict": "pass" if skewed else "warn",
    }


def _auroc(y, p):
    y, p = np.asarray(y), np.asarray(p)
    pos, neg = p[y == 1], p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    vals = np.concatenate([pos, neg])[order]
    i = 0
    while i < len(vals):  # average ranks for ties
        j = i
        while j + 1 < len(vals) and vals[j + 1] == vals[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def _logreg(X, y, l2=1.0, iters=500, lr=0.5):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    w, b = np.zeros(Z.shape[1]), 0.0
    wpos = (len(y) - y.sum()) / max(y.sum(), 1.0)  # balance the rare positive class
    sw = np.where(y == 1, wpos, 1.0)
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(Z @ w + b, -30, 30)))
        g = sw * (p - y)
        w -= lr * (Z.T @ g / sw.sum() + l2 * w / len(y))
        b -= lr * g.sum() / sw.sum()
    return {"w": w, "b": b, "mean": mu, "std": sd}


def _predict(m, X):
    return 1.0 / (1.0 + np.exp(-np.clip(((X - m["mean"]) / m["std"]) @ m["w"] + m["b"], -30, 30)))


def gate4(by, splits=5, min_gain=0.03, min_feat_auroc=0.75, clf_out=None):
    """Label 1 = the first step whose replacement by L fixes the answer. Negatives: all steps
    of questions S answered correctly, and the steps before the fatal one. Steps after the
    fatal step are left out (they build on a wrong premise, so neither label fits)."""
    fix = _first_fix(by)
    X, sc, y, grp = [], [], [], []
    for qid, r in by["score_all"].items():
        if r["correct"]:
            upto, pos = len(r["steps"]), None
        elif fix.get(qid) is not None:
            upto, pos = fix[qid] + 1, fix[qid]
        else:
            continue
        for st in r["steps"][:upto]:
            if st["score"] is None:
                continue
            X.append(st["feat"])
            sc.append(st["score"])
            y.append(float(st["i"] == pos))
            grp.append(qid)
    X, sc, y, grp = np.array(X), np.array(sc)[:, None], np.array(y), np.array(grp)
    if len(y) == 0 or y.sum() < 10:
        return {"n_steps": int(len(y)), "n_positive": int(y.sum()) if len(y) else 0, "verdict": "fail",
                "note": "fewer than 10 positive steps; run gate 3 on more questions"}
    inputs = {"a_l_score": -sc, "b_features": X, "c_both": np.hstack([X, -sc])}
    res = {k: [] for k in inputs}
    qs = np.unique(grp)
    rng = np.random.default_rng(0)
    for _ in range(splits):
        test_q = set(rng.choice(qs, size=max(int(0.3 * len(qs)), 1), replace=False))
        te = np.array([g in test_q for g in grp])
        if y[te].sum() == 0 or y[~te].sum() == 0:
            continue
        for k, A in inputs.items():
            res[k].append(_auroc(y[te], _predict(_logreg(A[~te], y[~te]), A[te])))
    auc = {k: float(np.mean(v)) if v else float("nan") for k, v in res.items()}
    sd = {k: float(np.std(v)) if v else float("nan") for k, v in res.items()}
    gain = auc["c_both"] - auc["a_l_score"]
    if clf_out:
        m = _logreg(X, y)
        p = _predict(m, X)
        with open(clf_out, "w") as f:
            json.dump({"w": m["w"].tolist(), "b": float(m["b"]), "mean": m["mean"].tolist(),
                       "std": m["std"].tolist(), "lo": float(np.quantile(p, 0.5)),
                       "hi": float(np.quantile(p, 0.9)), "feat_names": list(FEAT_NAMES)}, f, indent=2)
    return {
        "n_steps": int(len(y)),
        "n_positive": int(y.sum()),
        "auroc": auc,
        "auroc_sd": sd,
        "gain_of_features_over_l_score": gain,
        "verdict": "pass" if gain >= min_gain or auc["b_features"] >= min_feat_auroc else "fail",
    }


def gate5(by, tol=0.01, min_saving=0.15):
    ids, s, l = _paired(by, "s_only", "l_only")
    sc, lc = _arr(s, "correct"), _arr(l, "correct")
    st, lt = _arr(s, "wall"), _arr(l, "wall")
    oracle_time = float(np.where(sc == 1, st, lt).mean())
    oracle_acc = float(np.where(sc == 1, 1.0, lc).mean())
    floor = lc.mean() - tol
    ok = [(by_time(by, m), m) for _, m in _fixed_methods(by) if by_acc(by, m) >= floor]
    out = {"oracle_time": oracle_time, "oracle_acc": oracle_acc, "acc_l": float(lc.mean()), "time_l": float(lt.mean())}
    if not ok:
        out.update(verdict="warn", note="no fixed threshold keeps L-only accuracy within the tolerance")
        return out
    t, m = min(ok)
    saving = 1.0 - oracle_time / t
    out.update(best_fixed=m, best_fixed_time=t, oracle_saving_vs_best_fixed=saving,
               verdict="pass" if saving >= min_saving else "fail")
    return out


# ----------------------------------------------------------------------------- output


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.3f}"
    if isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(x, float) for x in v):
        return f"[{v[0]:+.3f}, {v[1]:+.3f}]"
    return str(v)


def to_markdown(res):
    out = ["# Step-acceptance report", ""]
    for g in ("gate0", "gate1", "gate2", "gate3", "gate4", "gate5"):
        if g not in res:
            continue
        out += [f"## {g}: {res[g].get('verdict', '-')}", ""]
        for k, v in res[g].items():
            if k == "curve":
                out += ["", "| tau | acc | time (s) | S step share | n |", "|---|---|---|---|---|"]
                out += [f"| {c['tau']:g} | {c['acc']:.3f} | {c['time']:.3f} | {c['s_step_share']:.3f} | {c['n']} |" for c in v]
                out.append("")
            elif isinstance(v, dict):
                out.append(f"- {k}: " + ", ".join(f"{a}={_fmt(b)}" for a, b in v.items()))
            elif k != "verdict":
                out.append(f"- {k}: {_fmt(v)}")
        out.append("")
    if "main" in res:
        cols = ["method", "n", "acc", "acc_minus_l", "acc_minus_l_ci", "time", "speedup_vs_l", "speedup_ci",
                "time_vs_ref", "time_vs_ref_ci", "l_tokens", "no_answer", "keeps_accuracy"]
        out += ["## main table", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for r in res["main"]["rows"]:
            out.append("| " + " | ".join(_fmt(r.get(c, "")) for c in cols) + " |")
        out += ["", f"Fastest method within {res['main']['tol']:.3f} of L-only accuracy: "
                    f"{res['main']['fastest_within_tol']}", ""]
    return "\n".join(out)


def build(by, ref=None, tol=0.01, clf_out=None):
    res = {}
    has = lambda *ms: all(m in by for m in ms)  # noqa: E731
    fixed = bool(_fixed_methods(by))
    cf = any(m.startswith("cf:") for m in by)
    if has("s_only", "accept_all"):
        res["gate0"] = gate0(by)
    if has("s_only", "l_only"):
        res["gate1"] = gate1(by)
    if fixed:
        res["gate2"] = gate2(by)
    if has("score_all") and cf:
        res["gate3"] = gate3(by)
        res["gate4"] = gate4(by, clf_out=clf_out)
    if has("s_only", "l_only") and fixed:
        res["gate5"] = gate5(by, tol)
    res["main"] = main_table(by, ref, tol)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--records", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ref", default=None, help="method to compare times against, e.g. fixed:7")
    p.add_argument("--tol", type=float, default=0.01, help="allowed accuracy drop from L-only")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    res = build(load(args.records), args.ref, args.tol, os.path.join(args.out, "clf.json"))
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(res, f, indent=2)
    md = to_markdown(res)
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
