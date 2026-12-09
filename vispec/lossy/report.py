"""CPU analysis of the lossy-acceptance kill test (vispec/lossy/run.py + vlm_judge.py output).

  python -m vispec.lossy.report --run-name pilot

Census (forced single swaps), per dataset:
  * how often one swapped-in rejected token changes the task answer key (sqa letter,
    textvqa/docvqa matched ground-truth answers) or the correctness, overall, by the swapped
    token's target rank, and (sqa) before/after the answer letter
  * VLM-judge harm of the swap (candidate has an extra error / different answer)
  * predictability of harm: AUROC of the target-probability features (what a threshold rule
    sees) vs a logistic probe on the target hidden states (what a learned judge could see),
    nested cross-validation grouped by prompt
Sweep (judges end to end), per dataset and config: tokens per cycle, tokens/s up to EOS,
latency vs the lossless config, task accuracy and answer-key changes vs lossless, VLM harm.

Writes <run>/report/summary.md and summary.json.
"""

import argparse
import glob
import json
import math
import os
import random
from collections import defaultdict

import numpy as np

from . import metrics

DATASETS = ("sqa", "textvqa", "docvqa", "coco_caption")


# --------------------------------------------------------------------------- loading
def read_jsonl(pattern, key="sample_id"):
    """Rows of every file matching pattern; the first row per ``key`` wins (shards may overlap
    after a restart). key=None keeps everything."""
    rows, seen = [], set()
    for path in sorted(glob.glob(pattern)):
        with open(path) as f:
            for line in f:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                k = None if key is None else (row.get(key), row.get("key"))
                if k is not None and k in seen:
                    continue
                seen.add(k)
                rows.append(row)
    return rows


def judge_table(base, source):
    out = {}
    for r in read_jsonl(os.path.join(base, f"judge_{source}*.jsonl")):
        out[(r["sample_id"], r["key"])] = r
    return out


class Texts:
    """Decoding + task scoring with the LLaVA tokenizer (loaded lazily)."""

    def __init__(self, base_model_path, data_root):
        self.base_model_path = base_model_path
        self.data_root = data_root
        self._tok = None
        self._options = {}

    @property
    def tok(self):
        if self._tok is None:
            from transformers import AutoTokenizer

            self._tok = AutoTokenizer.from_pretrained(self.base_model_path)
        return self._tok

    def text(self, tokens):
        from ..motivation.runtime import decode_text

        return decode_text(self.tok, tokens)

    def options(self, dataset, index):
        if dataset != "sqa":
            return None
        if dataset not in self._options:
            from ..motivation import data as md

            ps = md.load_prompt_set(dataset, self.data_root, 100, strict=False)
            self._options[dataset] = {
                i: metrics.sqa_options(ps.examples(i)[1]["content"][0]["text"]) for i in range(len(ps))
            }
        return self._options[dataset].get(int(index))

    def score(self, dataset, tokens, meta, index):
        return metrics.score(dataset, self.text(tokens), meta, self.options(dataset, index))


# --------------------------------------------------------------------------- statistics
def auroc(scores, labels):
    """Mann-Whitney AUROC (ties count 1/2); None if one class is empty."""
    scores, labels = np.asarray(scores, float), np.asarray(labels, int)
    pos, neg = scores[labels == 1], scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    allv = np.concatenate([pos, neg])[order]
    ranks = np.empty(len(allv))
    i = 0
    while i < len(allv):  # average ranks of ties
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        ranks[i : j + 1] = (i + j) / 2 + 1
        i = j + 1
    r = np.empty(len(allv))
    r[order] = ranks
    rpos = r[: len(pos)].sum()
    return float((rpos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def cluster_bootstrap(groups, stat, n=2000, seed=0):
    """95 % interval of stat(list of groups) resampling whole groups (prompts)."""
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        sample = [groups[rng.randrange(len(groups))] for _ in groups]
        v = stat(sample)
        if v is not None and not math.isnan(v):
            vals.append(v)
    if not vals:
        return None
    vals.sort()
    return [vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]]


def _fit_logreg(X, y, lam, steps=300):
    import torch

    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    w = torch.zeros(X.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1, max_iter=steps, line_search_fn="strong_wolfe")
    pos = float(yt.mean())
    weight = torch.where(yt > 0.5, 0.5 / max(pos, 1e-6), 0.5 / max(1 - pos, 1e-6))

    def closure():
        opt.zero_grad()
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(Xt @ w + b, yt, weight=weight)
                + lam * (w * w).sum())
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy(), float(b.detach())


def probe_auroc(X, y, groups, lams=(1e-4, 1e-3, 1e-2, 1e-1), k_outer=5, seed=0):
    """Nested grouped CV of an L2 logistic probe: out-of-fold AUROC (None if too few positives)."""
    y = np.asarray(y, int)
    if y.sum() < 8 or (1 - y).sum() < 8:
        return None
    uniq = sorted(set(groups))
    rng = random.Random(seed)
    rng.shuffle(uniq)
    fold_of = {g: i % k_outer for i, g in enumerate(uniq)}
    folds = np.array([fold_of[g] for g in groups])
    pred = np.zeros(len(y))
    for f in range(k_outer):
        tr, te = folds != f, folds == f
        if y[tr].sum() == 0 or (1 - y[tr]).sum() == 0:
            return None
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
        # inner selection of lambda
        inner = folds[tr]
        best, best_lam = -1, lams[0]
        for lam in lams:
            ps, ls = [], []
            for g in sorted(set(inner)):
                itr, ite = inner != g, inner == g
                if y[tr][itr].sum() == 0 or y[tr][ite].size == 0:
                    continue
                w, b = _fit_logreg(Xtr[itr], y[tr][itr], lam, steps=100)
                ps += list(Xtr[ite] @ w + b)
                ls += list(y[tr][ite])
            a = auroc(ps, ls)
            if a is not None and a > best:
                best, best_lam = a, lam
        w, b = _fit_logreg(Xtr, y[tr], best_lam)
        pred[te] = Xte @ w + b
    return auroc(pred, y)


# --------------------------------------------------------------------------- census
RANK_BUCKETS = ((1, 1, "rank 1"), (2, 3, "rank 2-3"), (4, 10, "rank 4-10"), (11, 10**9, "rank > 10"))


def census_rows(base, dataset, texts):
    lines = read_jsonl(os.path.join(base, "census*.jsonl"))
    judged = judge_table(base, "census")
    rows = []
    for r in lines:
        ref = r["ref"]["tokens"]
        sref = texts.score(dataset, ref, r["meta"], r["index"])
        tref = texts.text(ref)
        for ro in r["rollouts"]:
            f = ro["fired"]
            if f is None or not ro["fired_as_recorded"]:
                continue
            s = texts.score(dataset, ro["tokens"], r["meta"], r["index"])
            j = judged.get((r["sample_id"], f"event{ro['event']}"))
            ev = r["events"][ro["event"]]
            rows.append({
                "sample_id": r["sample_id"], "event": ro["event"], "pos": f["pos"], "rank": f["rank"],
                "dlogp": f["logp"] - f["top_logp"], "entropy": f["entropy"], "logp": f["logp"],
                "top_logp": f["top_logp"], "depth": f["depth"], "gain": f.get("gain"),
                "draft_choice": ev.get("draft_choice"), "n_children": len(ev.get("children", [])),
                "answer_pos": r.get("answer_pos"),
                "key_changed": None if sref["key"] is None and s["key"] is None and dataset == "coco_caption"
                else int(s["key"] != sref["key"]),
                "correct_ref": sref["correct"], "correct_new": s["correct"],
                "same_text": int(texts.text(ro["tokens"]) == tref),
                "len_ref": len(ref), "len_new": len(ro["tokens"]),
                "judge_harm": None if j is None or "harm" not in j else j["harm"],
                "judge_same": None if j is None or "same_answer" not in j else j["same_answer"],
                "n_events_prompt": len(r["events"]), "ref_cycles": r["ref"]["cycles"],
            })
    return lines, rows


def _rate(rows, key, cond=lambda r: True):
    vals = [r[key] for r in rows if cond(r) and r[key] is not None]
    return (sum(vals) / len(vals), len(vals)) if vals else (None, 0)


def census_summary(dataset, lines, rows, base):
    out = {"prompts": len(lines), "events_forced": len(rows)}
    if not rows:
        return out
    out["repeat_same_prompts"] = sum(1 for r in lines if r.get("repeat_same")) / len(lines)
    by_prompt = defaultdict(list)
    for r in rows:
        by_prompt[r["sample_id"]].append(r)
    groups = list(by_prompt.values())

    def rate_of(key, cond=lambda r: True):
        def stat(gs):
            vals = [r[key] for g in gs for r in g if cond(r) and r[key] is not None]
            return sum(vals) / len(vals) if vals else None
        return stat

    for key, name in (("key_changed", "answer_key_changed"), ("same_text", "text_identical")):
        v, n = _rate(rows, key)
        if v is not None:
            out[name] = {"rate": v, "n": n, "ci95": cluster_bootstrap(groups, rate_of(key))}
    # correctness transitions (task datasets)
    task = [r for r in rows if r["correct_ref"] is not None]
    if task:
        lost = sum(1 for r in task if r["correct_ref"] == 1 and r["correct_new"] == 0)
        won = sum(1 for r in task if r["correct_ref"] == 0 and r["correct_new"] == 1)
        out["correct_lost"] = lost / len(task)
        out["correct_won"] = won / len(task)
        out["net_accuracy_change_per_swap"] = (won - lost) / len(task)
    jh = [r for r in rows if r["judge_harm"] is not None]
    if jh:
        out["judge"] = {
            "n": len(jh),
            "harm_pos_rate": sum(1 for r in jh if r["judge_harm"] > 0) / len(jh),
            "mean_harm": sum(r["judge_harm"] for r in jh) / len(jh),
            "different_answer_rate": sum(1 for r in jh if r["judge_same"] < 1) / len(jh),
            "harm_pos_ci95": cluster_bootstrap(
                [[r for r in g if r["judge_harm"] is not None] for g in groups],
                lambda gs: (lambda v: sum(v) / len(v) if v else None)(
                    [int(r["judge_harm"] > 0) for g in gs for r in g])),
        }
    # by rank bucket
    out["by_rank"] = {}
    for lo, hi, name in RANK_BUCKETS:
        sub = [r for r in rows if lo <= r["rank"] <= hi]
        if not sub:
            continue
        d = {"n": len(sub), "share": len(sub) / len(rows)}
        v, _ = _rate(sub, "key_changed")
        d["answer_key_changed"] = v
        sj = [r for r in sub if r["judge_harm"] is not None]
        if sj:
            d["judge_harm_pos"] = sum(1 for r in sj if r["judge_harm"] > 0) / len(sj)
        out["by_rank"][name] = d
    if dataset == "sqa":
        early = [r for r in rows if r["answer_pos"] is not None and r["pos"] <= r["answer_pos"]]
        late = [r for r in rows if r not in early]
        out["sqa_split"] = {
            "before_or_at_letter": {"n": len(early), "answer_key_changed": _rate(early, "key_changed")[0]},
            "after_letter": {"n": len(late), "answer_key_changed": _rate(late, "key_changed")[0]},
        }
    # immediate gain of a swap and how much an ideal single-swap judge could add
    gains = [r["gain"] for r in rows if r["gain"] is not None]
    if gains:
        out["mean_gain_tokens"] = sum(gains) / len(gains)
        ev_per_cycle = sum(len(r["events"]) for r in lines) / max(1, sum(r["ref"]["cycles"] for r in lines))
        out["events_per_cycle"] = ev_per_cycle
        harmless_key = "key_changed" if dataset != "coco_caption" else None
        hl = None
        if harmless_key:
            v, _ = _rate(rows, harmless_key)
            hl = None if v is None else 1 - v
        if jh:
            hl_j = sum(1 for r in jh if r["judge_harm"] <= 0 and r["judge_same"] == 1) / len(jh)
            hl = hl_j if hl is None else min(hl, hl_j)
        if hl is not None:
            out["harmless_rate"] = hl
            # tokens per cycle an ideal judge adds if it took every harmless swap (no compounding)
            out["ideal_extra_tokens_per_cycle"] = hl * ev_per_cycle * out["mean_gain_tokens"]
            out["ref_tokens_per_cycle"] = sum(len(r["ref"]["tokens"]) for r in lines) / max(
                1, sum(r["ref"]["cycles"] for r in lines))
    # predictability of harm
    out["predictability"] = predictability(rows, base)
    return out


def predictability(rows, base):
    """AUROC for 'harmful' from threshold features vs a hidden-state probe."""
    import torch

    res = {}
    labels = {}
    if any(r["key_changed"] is not None for r in rows):
        labels["answer_key_changed"] = [r["key_changed"] for r in rows]
    if any(r["judge_harm"] is not None for r in rows):
        labels["judge_harm"] = [None if r["judge_harm"] is None else int(r["judge_harm"] > 0 or r["judge_same"] < 1)
                                for r in rows]
    hidden = {}
    for sid in {r["sample_id"] for r in rows}:
        path = os.path.join(base, "census_hidden", f"{sid}.pt")
        if os.path.exists(path):
            hidden[sid] = torch.load(path)
    for name, lab in labels.items():
        idx = [i for i, v in enumerate(lab) if v is not None]
        y = [lab[i] for i in idx]
        sub = [rows[i] for i in idx]
        d = {"n": len(y), "positives": int(sum(y))}
        # harmful should be predicted by LOW dlogp / HIGH rank / HIGH entropy
        d["auroc_neg_dlogp"] = auroc([-r["dlogp"] for r in sub], y)
        d["auroc_rank"] = auroc([r["rank"] for r in sub], y)
        d["auroc_entropy"] = auroc([r["entropy"] for r in sub], y)
        d["auroc_neg_logp"] = auroc([-r["logp"] for r in sub], y)
        scal = np.array([[r["dlogp"], r["logp"], r["top_logp"], r["entropy"], math.log1p(r["rank"]), r["depth"],
                          math.log1p(r["pos"])] for r in sub])
        groups = [r["sample_id"] for r in sub]
        d["probe_scalar_features"] = probe_auroc(scal, y, groups)
        ok = [i for i, r in enumerate(sub) if r["sample_id"] in hidden]
        if len(ok) == len(sub):
            H = np.stack([
                np.concatenate([hidden[r["sample_id"]]["child"][r["event"]].float().numpy(),
                                hidden[r["sample_id"]]["parent"][r["event"]].float().numpy()])
                for r in sub
            ])
            # project to 128 principal directions fitted on all events (unsupervised)
            Hc = H - H.mean(0)
            _, _, vt = np.linalg.svd(Hc, full_matrices=False)
            Z = Hc @ vt[:128].T
            d["probe_hidden"] = probe_auroc(Z, y, groups)
            d["probe_hidden_plus_scalar"] = probe_auroc(np.concatenate([Z, scal], 1), y, groups)
        res[name] = d
    return res


# --------------------------------------------------------------------------- sweep
def sweep_summary(dataset, base, texts, ref_config="exact@3x30"):
    lines = read_jsonl(os.path.join(base, "sweep*.jsonl"))
    lines = [r for r in lines if ref_config in r["runs"]]
    if not lines:
        return None
    judged = judge_table(base, "sweep")
    configs = list(lines[0]["runs"].keys())
    per = {c: [] for c in configs}
    for r in lines:
        ref = r["runs"][ref_config]
        sref = texts.score(dataset, ref["tokens"][: ref["n_eos"]], r["meta"], r["index"])
        for c in configs:
            run = r["runs"][c]
            toks = run["tokens"][: run["n_eos"]]
            s = texts.score(dataset, toks, r["meta"], r["index"])
            j = judged.get((r["sample_id"], c))
            eos = texts.tok.eos_token_id
            per[c].append({
                "sid": r["sample_id"], "tpc": run["new_token"] / run["cycles"], "n": run["n_eos"],
                "cycles": run["cycles"], "cycles_ref": ref["cycles"], "truncated": int(eos not in toks),
                "wall": run["wall"], "tps": run["n_eos"] / run["wall"], "wall_ref": ref["wall"],
                "correct": s["correct"], "key_changed": None if s["key"] is None and sref["key"] is None
                and dataset == "coco_caption" else int(s["key"] != sref["key"]),
                "lossy": run.get("n_lossy", 0),
                "harm": None if j is None or "harm" not in j else j["harm"],
                "jsame": None if j is None or "same_answer" not in j else j["same_answer"],
            })
    out = {}
    for c in configs:
        rows = per[c]
        d = {
            "prompts": len(rows),
            "tokens_per_cycle": sum(x["tpc"] for x in rows) / len(rows),
            "tok_s_mean": sum(x["tps"] for x in rows) / len(rows),
            "latency_ratio_median": float(np.median([x["wall"] / x["wall_ref"] for x in rows])),
            "total_time_ratio": sum(x["wall"] for x in rows) / sum(x["wall_ref"] for x in rows),
            "mean_len": sum(x["n"] for x in rows) / len(rows),
            "rounds_ratio": sum(x["cycles"] for x in rows) / sum(x["cycles_ref"] for x in rows),
            "truncated": sum(x["truncated"] for x in rows) / len(rows),
            "lossy_per_100_tokens": 100 * sum(x["lossy"] for x in rows) / max(1, sum(x["n"] for x in rows)),
        }
        cor = [x["correct"] for x in rows if x["correct"] is not None]
        if cor:
            d["accuracy"] = sum(cor) / len(cor)
        kc = [x["key_changed"] for x in rows if x["key_changed"] is not None]
        if kc:
            d["answer_key_changed"] = sum(kc) / len(kc)
        hj = [x for x in rows if x["harm"] is not None]
        if hj:
            d["judge_harm_pos"] = sum(1 for x in hj if x["harm"] > 0) / len(hj)
            d["judge_mean_harm"] = sum(x["harm"] for x in hj) / len(hj)
            d["judge_different_answer"] = sum(1 for x in hj if x["jsame"] < 1) / len(hj)
        out[c] = d
    # paired accuracy difference vs the reference config with a prompt bootstrap
    if "accuracy" in out.get(ref_config, {}):
        for c in configs:
            pairs = [(a["correct"], b["correct"]) for a, b in zip(per[c], per[ref_config])]
            out[c]["accuracy_diff"] = sum(a - b for a, b in pairs) / len(pairs)
            out[c]["accuracy_diff_ci95"] = cluster_bootstrap(
                [[p] for p in pairs], lambda gs: sum(a - b for g in gs for a, b in g) / len(gs))
    return out


# --------------------------------------------------------------------------- render
def fmt(v, pct=False, nd=3):
    if v is None:
        return "-"
    if isinstance(v, list):
        return "[" + ", ".join(fmt(x, pct, nd) for x in v) + "]"
    return f"{100 * v:.1f}%" if pct else f"{v:.{nd}f}"


def render(summary, run_root):
    L = ["# 손실 허용 수락 판가름 실험 (B)", "", f"- 결과 폴더: `{run_root}`", ""]
    L += ["## 1. 강제 교체 센서스 (거절된 draft 토큰 하나를 받아들였을 때)", "",
          "| 데이터셋 | 문항 | 교체 수 | 답 바뀜 [95%] | 문장 동일 | 정답→오답 | 오답→정답 | VLM 해로움 [95%] | 해롭지 않은 비율 | 교체 1회 이득(토큰) | 이상적 판정기 추가 토큰/사이클 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for ds, s in summary.items():
        c = s.get("census") or {}
        if not c.get("events_forced"):
            continue
        ak = c.get("answer_key_changed", {})
        j = c.get("judge", {})
        L.append(
            f"| {ds} | {c['prompts']} | {c['events_forced']} | {fmt(ak.get('rate'), True)} {fmt(ak.get('ci95'), True)} | "
            f"{fmt(c.get('text_identical', {}).get('rate'), True)} | {fmt(c.get('correct_lost'), True)} | "
            f"{fmt(c.get('correct_won'), True)} | {fmt(j.get('harm_pos_rate'), True)} {fmt(j.get('harm_pos_ci95'), True)} | "
            f"{fmt(c.get('harmless_rate'), True)} | {fmt(c.get('mean_gain_tokens'), nd=2)} | "
            f"{fmt(c.get('ideal_extra_tokens_per_cycle'), nd=2)} (기준 {fmt(c.get('ref_tokens_per_cycle'), nd=2)}) |")
    L += ["", "### 순위별 (교체한 토큰의 Target 순위)", "", "| 데이터셋 | 순위 | 비중 | 답 바뀜 | VLM 해로움 |", "|---|---|---|---|---|"]
    for ds, s in summary.items():
        for name, d in ((s.get("census") or {}).get("by_rank") or {}).items():
            L.append(f"| {ds} | {name} | {fmt(d['share'], True)} (n={d['n']}) | {fmt(d.get('answer_key_changed'), True)} | "
                     f"{fmt(d.get('judge_harm_pos'), True)} |")
    sq = (summary.get("sqa", {}).get("census") or {}).get("sqa_split")
    if sq:
        L += ["", f"- ScienceQA 답 글자까지의 교체: n={sq['before_or_at_letter']['n']}, 답 바뀜 "
                  f"{fmt(sq['before_or_at_letter']['answer_key_changed'], True)} / 그 뒤: n={sq['after_letter']['n']}, "
                  f"답 바뀜 {fmt(sq['after_letter']['answer_key_changed'], True)}"]
    L += ["", "### 해로움을 미리 알 수 있는가 (AUROC, 0.5 = 정보 없음)", "",
          "| 데이터셋 | 라벨 | n (해로움) | −log 비율 | 순위 | 엔트로피 | 확률 특징 probe | hidden probe | hidden+확률 probe |",
          "|---|---|---|---|---|---|---|---|---|"]
    for ds, s in summary.items():
        for lab, d in ((s.get("census") or {}).get("predictability") or {}).items():
            L.append(f"| {ds} | {lab} | {d['n']} ({d['positives']}) | {fmt(d.get('auroc_neg_dlogp'))} | {fmt(d.get('auroc_rank'))} | "
                     f"{fmt(d.get('auroc_entropy'))} | {fmt(d.get('probe_scalar_features'))} | {fmt(d.get('probe_hidden'))} | "
                     f"{fmt(d.get('probe_hidden_plus_scalar'))} |")
    have_sweep = any(s.get("sweep") for s in summary.values())
    if have_sweep:
        L += ["", "## 2. 판정 규칙 sweep (끝까지 생성)", "",
              "| 데이터셋 | 설정 | 토큰/사이클 | tok/s | 지연 비율 (중앙값) | 총 시간 비율 | 검증 횟수 비율 | 평균 길이 | 512 도달 | 손실 수락/100토큰 | 정확도 | 정확도 차 [95%] | 답 바뀜 | VLM 해로움 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for ds, s in summary.items():
            for c, d in (s.get("sweep") or {}).items():
                L.append(f"| {ds} | {c} | {fmt(d['tokens_per_cycle'], nd=2)} | {fmt(d['tok_s_mean'], nd=1)} | "
                         f"{fmt(d['latency_ratio_median'])} | {fmt(d['total_time_ratio'])} | {fmt(d['rounds_ratio'])} | "
                         f"{fmt(d['mean_len'], nd=0)} | {fmt(d['truncated'], True)} | "
                         f"{fmt(d['lossy_per_100_tokens'], nd=1)} | {fmt(d.get('accuracy'), True)} | "
                         f"{fmt(d.get('accuracy_diff'), True)} {fmt(d.get('accuracy_diff_ci95'), True)} | "
                         f"{fmt(d.get('answer_key_changed'), True)} | {fmt(d.get('judge_harm_pos'), True)} |")
    return "\n".join(L) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-name", default="main")
    p.add_argument("--out-root", default="vispec_data/lossy")
    p.add_argument("--data-root", default="vispec_data/bench_data")
    p.add_argument("--base-model-path", default="llava-hf/llava-v1.6-vicuna-7b-hf")
    p.add_argument("--datasets", default=",".join(DATASETS))
    p.add_argument("--ref-config", default="exact@3x30")
    args = p.parse_args()
    root = os.path.join(args.out_root, args.run_name)
    texts = Texts(args.base_model_path, args.data_root)
    summary = {}
    for ds in [d for d in args.datasets.split(",") if d]:
        base = os.path.join(root, ds)
        if not os.path.isdir(base):
            continue
        lines, rows = census_rows(base, ds, texts)
        summary[ds] = {"census": census_summary(ds, lines, rows, base) if lines else None,
                       "sweep": sweep_summary(ds, base, texts, args.ref_config)}
    os.makedirs(os.path.join(root, "report"), exist_ok=True)
    with open(os.path.join(root, "report", "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    md_text = render(summary, root)
    with open(os.path.join(root, "report", "summary.md"), "w") as f:
        f.write(md_text)
    print(md_text)


if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    main()
