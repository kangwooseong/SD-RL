"""Kill-test analysis (CPU): the gates G0-G4 and the decision of vispec_data/lossy/<run>/PREREG.md.

  python -m vispec.lossy.killtest --run-name kt --sets sqa_lea_dev,docvqa_dev,coco17_dev \\
      --budget 5x40 --never-budget 7x50 --noninf point

Per set it reads sweep*.jsonl / oracle*.jsonl / census*.jsonl written by vispec/lossy/run.py
(oracle / census lines only at --budget), scores every sweep output (sqa_lea final letter;
docvqa ANLS of the answer cached in <set>/extracted.jsonl by vispec/lossy/extract.py; coco17
CHAIR) and computes
  speed    pooled per-token decode time (decode seconds / truncated tokens) of every config;
           speedup vs exact@3x30 = t_ref / t_config - 1, prompt-bootstrap 95 % interval
  quality  deltas vs exact@<the config's own budget> (the acceptance effect), non-inferiority
           with the pre-registered margins (point estimates or one-sided 97.5 % bounds)
  B*       the registered rule, reported (first 100 prompts per set, ratio configs, pooled)
  G0       validity: never == exact bitwise (never budget), same-process repeats, judge
           overhead per cycle, anti4 harms (vs exact at its own budget), accept-all fails
           non-inferiority, census numerics placebo, random relaxation (diagnostic)
  G1       oracle headroom O: cost model = oracle cycles x median decode-seconds-per-cycle of
           exact@B on the oracle prompts x (1 + judge overhead), vs exact@3x30
  G2       best non-inferior heuristic at B (threshold cross-fitted on image/document group
           halves; a half without a non-inferior threshold decodes lossless exact@3x30;
           H >= 0 because lossless is always available), compared with O, pooled over sets
  G3       out-of-fold AUROC for harmful swaps: hidden-state probe minus the best scalar model
  G4       history features (cumulative direction only, group bootstrap) and cumulative vs
           single-swap harm without outcome selection
and the decision: G0 fail -> INCONCLUSIVE; G1 KILL -> (i); G1 gray -> double the oracle N;
G2 kill or G3 fail -> (ii); only G4 fails -> (iii-a); all pass -> (iii-b).
Writes <run>/report/killtest.json and killtest.md.
"""

import argparse
import glob
import json
import math
import os
import random
from collections import defaultdict

if __name__ == "__main__":
    # small matrices: many BLAS/OpenMP threads only slow this down and starve the GPU workers
    # (their decode loops are CPU bound); set before numpy / torch load their thread pools
    for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(_var, "4")

import numpy as np

from . import metrics

HEURISTICS = ("ratio", "kl", "fly", "visual", "top", "typical", "nucleus", "entropy", "prob")
CONTROLS = ("random", "anti", "never", "exact")
MARGINS = {  # pre-registered non-inferiority margins (points = percentage points)
    "sqa_lea": {"accuracy": -3.0, "fidelity": -3.0},
    "docvqa": {"anls": -4.0},
    "coco17": {"chair_i": 1.0, "chair_s": 3.0, "recall": -2.0},
}
LENGTH_POINT, LENGTH_CI, CAP_PTS = 0.03, 0.05, 2.0
G1_KILL, G1_PASS = 0.12, 0.18
BOOT = 2000
REF = "exact@3x30"


# --------------------------------------------------------------------------- loading / scoring
def read_jsonl(pattern, keep=None):
    """Rows of all files matching pattern, first row per sample_id; ``keep`` filters BEFORE the
    dedup (so a row at another budget can never hide the wanted one). Returns (rows, skipped)."""
    rows, seen, skipped = [], set(), 0
    for path in sorted(glob.glob(pattern)):
        if path.endswith(".meta.json") or path.endswith(".quarantine.jsonl"):
            continue
        with open(path) as f:
            for line in f:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if keep is not None and not keep(row):
                    skipped += 1
                    continue
                if row["sample_id"] in seen:
                    continue
                seen.add(row["sample_id"])
                rows.append(row)
    return rows, skipped


def family_of(set_name):
    from . import prompts

    spec = prompts.get_set(set_name)
    return f"sqa_{spec.format}" if spec.family == "sqa" else spec.family


class Scorer:
    """Scores a decoded text of a set (CHAIR / cached extraction loaded lazily)."""

    def __init__(self, family, base, base_model_path):
        self.family = family
        self.base = base
        self.base_model_path = base_model_path
        self._tok = self._chair = self._cache = None
        self.missing_extractions = 0

    @property
    def tok(self):
        if self._tok is None:
            from transformers import AutoTokenizer

            self._tok = AutoTokenizer.from_pretrained(self.base_model_path)
        return self._tok

    def text(self, tokens):
        from ..motivation.runtime import decode_text

        return decode_text(self.tok, tokens)

    def score(self, sid, tokens, meta):
        text = self.text(tokens)
        extracted = chair = None
        if self.family == "coco17":
            if self._chair is None:
                from .chair import ChairEvaluator

                self._chair = ChairEvaluator()
            chair = self._chair
        if self.family == "docvqa":
            from . import extract

            if self._cache is None:
                self._cache = extract.load_cache(os.path.join(self.base, "extracted.jsonl"))
            extracted = self._cache.get((str(sid), extract.text_sha1(text)))
            if extracted is None:
                self.missing_extractions += 1
                return None
        return metrics.score_family(self.family, text, meta, extracted=extracted, chair=chair)


def quality_fields(family, sc):
    """Numbers whose mean is the quality of a config (percent scale)."""
    if sc is None:
        return {}
    if family in ("sqa_lea", "sqa_ale"):
        return {"accuracy": 100.0 * sc["correct"]}
    if family == "docvqa":
        return {"anls": 100.0 * sc.get("anls", 0.0)}
    if family == "coco17":
        out = {"chair_i": 100.0 * sc["chair_i"], "chair_s": 100.0 * sc["chair_s"]}
        if sc.get("recall") is not None:
            out["recall"] = 100.0 * sc["recall"]
        return out
    return {}


def _key(k):
    return json.dumps(k, sort_keys=True)


def group_key(meta):
    """Image / document group of a prompt (near-copies must stay in one fold or half)."""
    for field in ("image_group", "ucsf_document_id", "docId", "image_id"):
        if meta.get(field) is not None:
            return f"{field}:{meta[field]}"
    return f"sample:{meta.get('sample_id')}"


def group_half(meta):
    import hashlib

    return int(hashlib.sha1(group_key(meta).encode()).hexdigest(), 16) % 2


def budget_of(config):
    return config.split("@", 1)[1].split("#", 1)[0]


def sweep_table(lines, scorer, family):
    """{config: {sid: row}} with speed, length, key and quality of every sweep output."""
    table = defaultdict(dict)
    for line in lines:
        sid = line["sample_id"]
        for name, run in line["runs"].items():
            sc = scorer.score(sid, run["tokens"], line["meta"])
            table[name][sid] = {
                "index": line["index"], "half": group_half(line["meta"]), "n": run["n"], "cap": run["cap"],
                "cycles": run["cycles"], "decode": run["decode"], "wall": run["wall"], "lossy": run.get("n_lossy", 0),
                "tokens": run["tokens"], "key": None if sc is None else _key(sc["key"]), "scored": sc is not None,
                **quality_fields(family, sc),
            }
    return table


# --------------------------------------------------------------------------- statistics
def boot_indices(n, seed=0, reps=BOOT):
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(reps, n))


def ci(values, lo=0.025, hi=0.975):
    v = np.sort(np.asarray([x for x in values if x is not None and not math.isnan(x)]))
    if len(v) == 0:
        return [None, None]
    return [float(v[int(lo * (len(v) - 1))]), float(v[int(hi * (len(v) - 1))])]


def speedup(ref_rows, rows, sids):
    """Pooled per-token decode speedup of rows vs ref_rows on sids, with a bootstrap CI."""
    if not sids:
        return {"point": None, "ci": [None, None], "n_prompts": 0}
    t_ref = np.array([ref_rows[s]["decode"] for s in sids])
    n_ref = np.array([ref_rows[s]["n"] for s in sids])
    t = np.array([rows[s]["decode"] for s in sids])
    n = np.array([rows[s]["n"] for s in sids])

    def stat(idx):
        return (t_ref[idx].sum() / n_ref[idx].sum()) / (t[idx].sum() / n[idx].sum()) - 1.0

    return {"point": float(stat(np.arange(len(sids)))), "ci": ci([stat(b) for b in boot_indices(len(sids))]),
            "n_prompts": len(sids), "sums": {"t_ref": float(t_ref.sum()), "n_ref": float(n_ref.sum()),
                                             "t": float(t.sum()), "n": float(n.sum())}}


def paired_delta(a, b, sids, field):
    """mean(a - b) over sids (percent points) with its bootstrap interval."""
    pairs = [(a[s].get(field), b[s].get(field)) for s in sids]
    pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
    if not pairs:
        return None
    d = np.array([x - y for x, y in pairs])
    reps = [float(d[idx].mean()) for idx in boot_indices(len(d), seed=1)]
    return {"point": float(d.mean()), "ci": ci(reps), "n": len(d)}


def fidelity(rows, ref, sids):
    return [100.0 * (rows[s]["key"] == ref[s]["key"]) for s in sids if rows[s]["scored"] and ref[s]["scored"]]


NONINF_MODE = {"mode": "ci"}  # "ci": one-sided 97.5 % bounds (wave 2); "point": point estimates (wave 1)


def non_inferior(family, rows, base_rows, deploy_ref, sids):
    """Pre-registered non-inferiority of rows vs base_rows (same budget) on sids."""
    point_mode = NONINF_MODE["mode"] == "point"
    out = {"checks": {}, "pass": True, "mode": NONINF_MODE["mode"]}
    if not sids:
        out["pass"] = False
        return out
    for field, margin in MARGINS.get(family, {}).items():
        if field == "fidelity":
            fa, fb = fidelity(rows, deploy_ref, sids), fidelity(base_rows, deploy_ref, sids)
            if not fa or len(fa) != len(fb):
                continue
            d = np.array(fa) - np.array(fb)
            reps = [float(d[idx].mean()) for idx in boot_indices(len(d), seed=2)]
            res = {"point": float(d.mean()), "ci": ci(reps)}
        else:
            res = paired_delta(rows, base_rows, sids, field)
            if res is None:
                continue
        bound = res["point"] if point_mode else (res["ci"][0] if margin < 0 else res["ci"][1])
        ok = bound is not None and (bound >= margin if margin < 0 else bound <= margin)
        out["checks"][field] = dict(res, margin=margin, pass_=ok)
        out["pass"] &= ok
    logs = np.log(np.array([max(rows[s]["n"], 1) / max(base_rows[s]["n"], 1) for s in sids]))
    gm = float(np.exp(logs.mean()))
    lci = ci([float(np.exp(logs[idx].mean())) for idx in boot_indices(len(logs), seed=3)])
    len_ok = abs(gm - 1) <= LENGTH_POINT and (point_mode or (lci[0] >= 1 - LENGTH_CI and lci[1] <= 1 + LENGTH_CI))
    caps = np.array([float(rows[s]["cap"]) - float(base_rows[s]["cap"]) for s in sids])
    cap = 100.0 * float(caps.mean())
    cap_hi = 100.0 * ci([float(caps[idx].mean()) for idx in boot_indices(len(caps), seed=8)])[1]
    cap_ok = (cap if point_mode else cap_hi) <= CAP_PTS
    out["checks"]["length_gm"] = {"point": gm, "ci": lci, "pass_": len_ok}
    out["checks"]["cap_pts"] = {"point": cap, "ci_hi": cap_hi, "pass_": cap_ok}
    out["pass"] &= len_ok and cap_ok
    return out


def auroc(scores, labels):
    scores, labels = np.asarray(scores, float), np.asarray(labels, int)
    pos, neg = scores[labels == 1], scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    sorted_v = allv[order]
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        ranks[order[i: j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


# --------------------------------------------------------------------------- learnability
def _fit_logreg(X, y, lam, steps=200):
    import torch

    Xt = torch.tensor(X, dtype=torch.float64)
    yt = torch.tensor(y, dtype=torch.float64)
    w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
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


def fold_ids(groups, folds=5, seed=0):
    uniq = sorted(set(groups))
    random.Random(seed).shuffle(uniq)
    fold_of = {g: i % folds for i, g in enumerate(uniq)}
    return np.array([fold_of[g] for g in groups])


def oof_predictions(X_scalar, H, y, groups, use_hidden, k_pca=64, lams=(1e-3, 1e-2, 1e-1), folds=5, seed=0):
    """Out-of-fold logits (grouped by image/document); PCA of H fitted on the training folds only."""
    y = np.asarray(y, int)
    fid = fold_ids(groups, folds, seed)
    pred = np.zeros(len(y))

    def features(tr, te):
        A_tr, A_te = X_scalar[tr], X_scalar[te]
        if use_hidden:
            mu = H[tr].mean(0)
            _, _, vt = np.linalg.svd(H[tr] - mu, full_matrices=False)
            P = vt[: min(k_pca, vt.shape[0])].T
            A_tr = np.concatenate([A_tr, (H[tr] - mu) @ P], 1)
            A_te = np.concatenate([A_te, (H[te] - mu) @ P], 1)
        m, s = A_tr.mean(0), A_tr.std(0) + 1e-6
        return (A_tr - m) / s, (A_te - m) / s

    for f in range(folds):
        tr, te = fid != f, fid == f
        if te.sum() == 0 or y[tr].sum() == 0 or (1 - y[tr]).sum() == 0:
            continue
        best, best_lam = -1.0, lams[0]
        inner = fid[tr]
        idx_tr = np.flatnonzero(tr)
        for lam in lams:
            ps, ls = [], []
            for g in sorted(set(inner)):
                itr, ite = idx_tr[inner != g], idx_tr[inner == g]
                if y[itr].sum() == 0 or len(ite) == 0:
                    continue
                Xa, Xb = features(itr, ite)
                w, b = _fit_logreg(Xa, y[itr], lam, steps=80)
                ps += list(Xb @ w + b)
                ls += list(y[ite])
            a = auroc(ps, ls)
            if a is not None and a > best:
                best, best_lam = a, lam
        Xa, Xb = features(tr, te)
        w, b = _fit_logreg(Xa, y[tr], best_lam)
        pred[te] = Xb @ w + b
    return pred


def single_scalar_oof(X, y, groups, folds=5, seed=0):
    """Out-of-fold score of one scalar column, the column and its sign chosen by training-fold AUROC."""
    y = np.asarray(y, int)
    fid = fold_ids(groups, folds, seed)
    pred = np.zeros(len(y))
    for f in range(folds):
        tr, te = fid != f, fid == f
        if te.sum() == 0:
            continue
        best = (-1.0, 0, 1.0)
        for j in range(X.shape[1]):
            if X[tr, j].std() == 0:
                continue
            a = auroc(X[tr, j], y[tr])
            if a is None:
                continue
            cand = (max(a, 1 - a), j, 1.0 if a >= 0.5 else -1.0)
            if cand[0] > best[0]:
                best = cand
        pred[te] = best[2] * X[te, best[1]]
    return pred


SCALAR_NAMES = ("dlogp", "logp", "top_logp", "entropy", "log_rank", "depth", "log_pos", "kl", "kl_missing", "visual",
                "draft_logp", "n_allowed", "tok_alpha", "tok_space", "tok_punct", "tok_len", "top_alpha", "top_space",
                "top_punct")


def token_class(tok, token_id):
    piece = tok.convert_ids_to_tokens(int(token_id)) if token_id is not None and token_id >= 0 else ""
    piece = piece or ""
    core = piece.replace("▁", "")
    return [float(core.isalpha()), float(piece.startswith("▁")), float(bool(core) and not core.isalnum()),
            float(len(core))]


def scalar_matrix(recs, tok):
    rows = []
    for r in recs:
        kl, vis, dlp = r.get("kl"), r.get("visual"), r.get("draft_logp")
        rows.append([
            r["logp"] - r["top_logp"], r["logp"], r["top_logp"], r["entropy"], math.log1p(r["rank"]), r["depth"],
            math.log1p(r["pos"]), 0.0 if kl is None else kl, float(kl is None), 0.0 if vis is None else vis,
            0.0 if dlp is None else dlp, r.get("n_allowed", 1),
            *token_class(tok, r.get("token")), *token_class(tok, r.get("target_token"))[:3],
        ])
    return np.array(rows, dtype=np.float64)


def learnability_rows(base, census, oracle):
    """Labelled swaps (record, label, group, hidden vector or None, source, history).
    oracle: single-decision tests (clean labels given the accepted set); census: single swaps."""
    import torch

    out = []
    for line in oracle:
        hpath = os.path.join(base, "oracle_hidden", f"{line['sample_id']}.pt")
        hid = torch.load(hpath) if os.path.exists(hpath) else None
        accepted = []  # (pos, dlogp) of the swaps of accepted tests
        for t in line["tests"]:
            if len(t["cands"]) == 1 and len(t["fired"]) == 1:
                f = t["fired"][0]
                row = t["hidden_rows"][0]
                h = None
                if hid is not None and row is not None:
                    h = torch.cat([hid["child"][row], hid["parent"][row]]).float().numpy()
                hist = [(p, d) for p, d in accepted if p < f["pos"]]
                out.append({"rec": f, "label": int("key" in t["reasons"]), "group": group_key(line["meta"]),
                            "hidden": h, "source": "oracle",
                            "history": [len(hist), sum(1 for p, _ in hist if p >= f["pos"] - 32), sum(d for _, d in hist)]})
            if t["ok"]:
                accepted += [(sw["pos"], sw["logp"] - sw["top_logp"]) for sw in t["fired"]]
    for line in census:
        hpath = os.path.join(base, "census_hidden", f"{line['sample_id']}.pt")
        hid = torch.load(hpath) if os.path.exists(hpath) else None
        for sw in line["swaps"]:
            if not sw["as_recorded"]:
                continue
            ev = line["events"][sw["event"]]
            h = None
            if hid is not None:
                h = torch.cat([hid["child"][sw["event"]], hid["parent"][sw["event"]]]).float().numpy()
            out.append({"rec": ev, "label": int(not sw.get("harmless", sw["same_key"])), "group": group_key(line["meta"]),
                        "hidden": h, "source": "census", "history": [0, 0, 0.0]})
    return out


def _group_boot(groups, reps, seed):
    by_g = defaultdict(list)
    for i, g in enumerate(groups):
        by_g[g].append(i)
    uniq = sorted(by_g)
    rng = np.random.default_rng(seed)
    for _ in range(reps):
        yield [i for j in rng.integers(0, len(uniq), len(uniq)) for i in by_g[uniq[j]]]


def g3(rows, tok):
    res = {"n": len(rows), "harmful": int(sum(r["label"] for r in rows))}
    if res["harmful"] < 10 or res["n"] - res["harmful"] < 10:
        res["note"] = "too few harmful (or harmless) swaps"
        return res
    y = np.array([r["label"] for r in rows])
    groups = [r["group"] for r in rows]
    X = scalar_matrix([r["rec"] for r in rows], tok)
    cands = {"all_scalars_lr": oof_predictions(X, None, y, groups, use_hidden=False),
             "single_scalar": single_scalar_oof(X, y, groups)}
    res["scalar_aurocs"] = {k: auroc(p, y) for k, p in cands.items()}
    if not all(r["hidden"] is not None for r in rows):
        res["note"] = "hidden states missing"
        return res
    H = np.stack([r["hidden"] for r in rows])
    p_probe = oof_predictions(X, H, y, groups, use_hidden=True)
    res["auroc_probe"] = auroc(p_probe, y)
    res["auroc_best_scalar"] = max(v for v in res["scalar_aurocs"].values() if v is not None)
    res["auroc_diff"] = res["auroc_probe"] - res["auroc_best_scalar"]
    diffs = []
    for idx in _group_boot(groups, BOOT // 2, 4):
        a = auroc(p_probe[idx], y[idx])
        b = [auroc(p[idx], y[idx]) for p in cands.values()]
        b = [x for x in b if x is not None]
        if a is not None and b:
            diffs.append(a - max(b))  # the best scalar model is re-selected in every replicate
    res["auroc_diff_ci"] = ci(diffs)
    res["pass"] = bool(res["auroc_diff"] >= 0.05 and res["auroc_diff_ci"][0] is not None and res["auroc_diff_ci"][0] >= 0.02)
    return res


def g4a(rows, tok):
    """History features on oracle single-decision tests; only the cumulative direction may pass.
    Caveat: the oracle reaches single tests through failed batches and its accepted set depends on
    the prompt, so history is partly a prompt-robustness proxy (reported, see g4b)."""
    orc = [r for r in rows if r["source"] == "oracle"]
    y = np.array([r["label"] for r in orc])
    if len(orc) < 40 or y.sum() < 10:
        return {"note": "too few oracle single tests"}
    groups = [r["group"] for r in orc]
    X0 = scalar_matrix([r["rec"] for r in orc], tok)
    Hh = np.array([r["history"] for r in orc], dtype=np.float64)
    X1 = np.concatenate([X0, Hh], 1)
    p0 = oof_predictions(X0, None, y, groups, use_hidden=False)
    p1 = oof_predictions(X1, None, y, groups, use_hidden=False)

    def logloss(p, t):
        q = np.clip(1 / (1 + np.exp(-p)), 1e-6, 1 - 1e-6)
        return -(t * np.log(q) + (1 - t) * np.log(1 - q))

    l0, l1 = logloss(p0, y), logloss(p1, y)
    reps = [1 - l1[idx].mean() / l0[idx].mean() for idx in _group_boot(groups, BOOT // 2, 5)]
    A = (X1 - X1.mean(0)) / (X1.std(0) + 1e-6)
    w, _ = _fit_logreg(A, y, 1e-2)
    res = {"n": len(orc), "harmful": int(y.sum()), "logloss_reduction": float(1 - l1.mean() / l0.mean()),
           "ci": ci(reps), "coef_lossy_so_far": float(w[-3])}
    res["pass"] = bool(res["logloss_reduction"] >= 0.02 and res["ci"][0] is not None and res["ci"][0] > 0
                       and res["coef_lossy_so_far"] > 0)
    return res


def g4b(oracle, census):
    """Harm of a decision after accepted swaps (oracle: every decision it resolved: a swap fired in
    a passing test counts 0, a rejected single test counts 1 if the answer changed) over single-swap
    harm (census), per output-position stratum, prompts weighted equally on both sides."""
    def st(pos):
        return sum(pos >= b for b in (16, 64, 256))

    o_cells = defaultdict(lambda: [0, 0])
    for line in oracle:
        for t in line["tests"]:
            if t["ok"]:
                for f in t["fired"]:
                    o_cells[(st(f["pos"]), line["sample_id"])][1] += 1
            elif len(t["cands"]) == 1 and len(t["fired"]) == 1:
                c = o_cells[(st(t["fired"][0]["pos"]), line["sample_id"])]
                c[0] += int("key" in t["reasons"])
                c[1] += 1
    c_cells = defaultdict(list)
    for line in census:
        for sw in line["swaps"]:
            if sw["as_recorded"]:
                c_cells[(sw["stratum"], line["sample_id"])].append(int(not sw.get("harmless", sw["same_key"])))
    num = den = 0.0
    out = {}
    for s in range(4):
        o = [h / n for (ss, _), (h, n) in o_cells.items() if ss == s and n]
        c = [np.mean(v) for (ss, _), v in c_cells.items() if ss == s and v]
        if o and c:
            w = len(o)
            num += w * float(np.mean(o))
            den += w * float(np.mean(c))
            out[f"stratum{s}"] = {"oracle": float(np.mean(o)), "census": float(np.mean(c)), "prompts": [len(o), len(c)]}
    out["ratio"] = None if den == 0 else float(num / den)
    out["pass"] = bool(out["ratio"] is not None and out["ratio"] >= 1.5)
    return out


# --------------------------------------------------------------------------- per set
def family_name(config):
    judge = config.split("@", 1)[0].split("#", 1)[0]
    if judge.startswith("top1000"):
        return "acceptall"
    for fam in HEURISTICS + CONTROLS:
        if judge.startswith(fam):
            return fam
    return judge


def cross_fit(table, names, family, ref, scored, osids):
    """Per group-half threshold choice on the other half; a half without a non-inferior
    threshold decodes lossless exact@3x30 (speedup 0)."""
    picks = {}
    for half in (0, 1):
        other = [s for s in scored if table[REF][s]["half"] != half]
        cands = [(0.0, REF)]
        for nm in names:
            own = table.get("exact@" + budget_of(nm))
            if own is None:
                continue
            if non_inferior(family, table[nm], own, ref, other)["pass"]:
                cands.append((speedup(ref, table[nm], other)["point"], nm))
        picks[half] = max(cands)[1]
    mixed = {s: table[picks[ref[s]["half"]]][s] for s in osids if s in scored}
    return picks, speedup(ref, mixed, sorted(mixed))


def analyse_set(run_root, set_name, budget, base_model_path, never_budget="7x50"):
    base = os.path.join(run_root, set_name)
    family = family_of(set_name)
    scorer = Scorer(family, base, base_model_path)
    want = [int(x) for x in budget.split("x")]
    sweep, _ = read_jsonl(os.path.join(base, "sweep*.jsonl"))
    oracle, o_skip = read_jsonl(os.path.join(base, "oracle*.jsonl"), keep=lambda r: r.get("budget") == want)
    census, c_skip = read_jsonl(os.path.join(base, "census*.jsonl"), keep=lambda r: r.get("budget") == want)
    out = {"set": set_name, "family": family, "budget": budget,
           "prompts": {"sweep": len(sweep), "oracle": len(oracle), "census": len(census),
                       "oracle_other_budget_lines": o_skip, "census_other_budget_lines": c_skip}}
    if not sweep:
        return out
    table = sweep_table(sweep, scorer, family)
    out["missing_extractions"] = scorer.missing_extractions
    base_name = f"exact@{budget}"
    never_name, never_base = f"never@{never_budget}", f"exact@{never_budget}"
    ref, base_rows = table[REF], table.get(base_name)
    sids = sorted(set.intersection(*[set(v) for v in table.values()]))
    scored = [s for s in sids if all(table[c][s]["scored"] for c in table)]
    out["n_paired"], out["n_scored"] = len(sids), len(scored)
    # ---- configs
    configs = {}
    for name, rows in table.items():
        d = {"family": family_name(name), "speedup": speedup(ref, rows, sids),
             "lossy_per_100": 100.0 * sum(rows[s]["lossy"] for s in sids) / max(1, sum(rows[s]["n"] for s in sids)),
             "wall_ratio": float(np.median([rows[s]["wall"] / ref[s]["wall"] for s in sids]))}
        for field in ("accuracy", "anls", "chair_i", "chair_s", "recall"):
            vals = [rows[s].get(field) for s in scored if rows[s].get(field) is not None]
            if vals:
                d[field] = float(np.mean(vals))
        d["fidelity_vs_ref"] = float(np.mean(fidelity(rows, ref, scored))) if scored else None
        own = table.get("exact@" + budget_of(name))
        if own is not None and scored:
            d["noninf"] = non_inferior(family, rows, own, ref, scored)
        configs[name] = d
    out["configs"] = configs
    # ---- B* rule (registered): first 100 prompts, ratio configs, non-inferior vs own exact
    first = [s for s in scored if ref[s]["index"] < 100]
    bstar = {}
    for b in ("5x40", "7x50"):
        best = None
        for name in table:
            if family_name(name) == "ratio" and budget_of(name) == b and f"exact@{b}" in table:
                if non_inferior(family, table[name], table[f"exact@{b}"], ref, first)["pass"]:
                    sp = speedup(ref, table[name], first)
                    if best is None or sp["point"] > best[1]["point"]:
                        best = (name, sp)
        bstar[b] = None if best is None else {"config": best[0], "speedup": best[1]["point"], "sums": best[1]["sums"]}
    out["bstar"] = bstar
    # ---- G0
    g0 = {}
    if never_name in table and never_base in table:
        nb = table[never_base]
        g0["never_bitwise"] = float(np.mean([table[never_name][s]["tokens"] == nb[s]["tokens"] for s in sids]))
        pc_never = sum(table[never_name][s]["decode"] for s in sids) / sum(table[never_name][s]["cycles"] for s in sids)
        pc_base = sum(nb[s]["decode"] for s in sids) / sum(nb[s]["cycles"] for s in sids)
        g0["overhead_per_cycle"] = pc_never / pc_base - 1
    reps = [line.get("repeat_same") for line in census if line.get("repeat_same") is not None]
    g0["repeat_same"] = float(np.mean(reps)) if reps else None
    g0["census_placebo_same_key"] = (float(np.mean([line["placebo"]["same_key"] for line in census]))
                                     if census else None)
    anti = [n for n in table if n.startswith("anti")]
    if anti and f"exact@{budget_of(anti[0])}" in table:
        a = anti[0]
        own = table[f"exact@{budget_of(a)}"]
        d = np.array(fidelity(own, ref, scored)) - np.array(fidelity(table[a], ref, scored))
        g0["anti_fidelity_drop_pts"] = {"config": a, "point": float(d.mean()),
                                        "ci": ci([float(d[idx].mean()) for idx in boot_indices(len(d), seed=6)])}
    allin = [n for n in table if n.startswith("top1000")]
    if allin and "noninf" in configs[allin[0]]:
        g0["acceptall_fails_noninf"] = not configs[allin[0]]["noninf"]["pass"]
    g0["random"] = {n: {"speedup": configs[n]["speedup"]["point"], "noninf": configs[n].get("noninf", {}).get("pass")}
                    for n in table if n.startswith("random")}
    checks = {"never_bitwise": g0.get("never_bitwise") == 1.0, "overhead": (g0.get("overhead_per_cycle") or 1) <= 0.02,
              "repeat": g0["repeat_same"] is not None and g0["repeat_same"] >= 0.99,
              "acceptall_fails": g0.get("acceptall_fails_noninf", False),
              "anti_harms": (g0.get("anti_fidelity_drop_pts", {}).get("ci", [None])[0] or 0) > 0}
    g0["checks"] = checks
    g0["pass"] = all(checks.values())
    out["G0"] = g0
    # ---- G1: oracle headroom (cost model) on the oracle prompts
    if oracle and base_rows is not None:
        orc = {line["sample_id"]: line for line in oracle}
        osids = [s for s in orc if s in ref and s in base_rows]
        fac = 1 + max(0.0, g0.get("overhead_per_cycle") or 0.0)
        pcs = np.array([base_rows[s]["decode"] / base_rows[s]["cycles"] for s in osids])  # exact@B s/cycle
        per_cycle = float(np.median(pcs))  # registered: median decode-seconds-per-cycle of exact@B
        t_ref = np.array([ref[s]["decode"] for s in osids])
        n_ref = np.array([ref[s]["n"] for s in osids])
        cyc = np.array([orc[s]["final"]["cycles"] for s in osids])
        n_or = np.array([orc[s]["final"]["n"] for s in osids])
        cyc0 = np.array([orc[s]["ref"]["cycles"] for s in osids])
        n0 = np.array([orc[s]["ref"]["n"] for s in osids])

        def stat(idx):
            return (t_ref[idx].sum() / n_ref[idx].sum()) / (fac * per_cycle * cyc[idx].sum() / n_or[idx].sum()) - 1

        def stat_pp(idx):  # sensitivity: each prompt's own exact@B cost per cycle
            return (t_ref[idx].sum() / n_ref[idx].sum()) / (fac * (cyc[idx] * pcs[idx]).sum() / n_or[idx].sum()) - 1

        def stat_b(idx):  # oracle vs lossless at the same budget, cycles per token only
            return (cyc0[idx].sum() / n0[idx].sum()) / (cyc[idx].sum() / n_or[idx].sum()) - 1

        allidx = np.arange(len(osids))
        out["G1"] = {
            "n_prompts": len(osids), "O": float(stat(allidx)), "O_ci": ci([stat(b) for b in boot_indices(len(osids), 7)]),
            "O_per_prompt_cost": float(stat_pp(allidx)), "O_vs_exactB_cycles": float(stat_b(allidx)),
            "exactB_speedup": speedup(ref, base_rows, osids)["point"],
            "accepted_per_prompt": float(np.mean([len(orc[s]["accepted"]) for s in osids])),
            "tests_per_prompt": float(np.mean([len(orc[s]["tests"]) for s in osids])),
            "capped_prompts": int(sum(1 for s in osids if orc[s]["capped"])),
            "length_ratio_gm": float(np.exp(np.mean(np.log(np.maximum(n_or, 1) / np.maximum(n0, 1))))),
            "sums": {"t_ref": float(t_ref.sum()), "n_ref": float(n_ref.sum()),
                     "t_or": float(fac * per_cycle * cyc.sum()), "n_or": float(n_or.sum())},
        }
        # ---- G2: heuristics at B (registered scope); all-budget variant reported, not gating
        def best_of(scope):
            fams = defaultdict(list)
            for name, d in configs.items():
                if d["family"] in HEURISTICS and scope(budget_of(name)):
                    fams[f"{d['family']}@{budget_of(name)}"].append(name)
            cross, best = {}, None
            for fam, names in fams.items():
                picks, sp = cross_fit(table, names, family, ref, scored, osids)
                cross[fam] = {"picks": picks, "speedup": sp}
                if sp["point"] is not None and (best is None or sp["point"] > best[1]["point"]):
                    best = (fam, sp)
            return cross, best

        cross, best = best_of(lambda b: b == budget)
        cross_all, best_all = best_of(lambda b: True)
        ref_only = speedup(ref, ref, sorted(s for s in osids if s in scored))
        if best is not None and best[1]["point"] > 0:
            H, Hfam, Hsums = best[1]["point"], best[0], best[1]["sums"]
        else:  # lossless exact@3x30 is always available and non-inferior
            H, Hfam, Hsums = 0.0, REF, ref_only["sums"]
        out["G2"] = {"families": cross, "H": H, "H_family": Hfam, "H_raw": None if best is None else best[1]["point"],
                     "sums": Hsums, "H_all_budgets": None if best_all is None else max(0.0, best_all[1]["point"]),
                     "H_all_budgets_family": None if best_all is None else best_all[0],
                     "families_all_budgets": cross_all}
    # ---- G3 / G4 inputs
    out["_rows"] = learnability_rows(base, census, oracle)
    out["_oracle"], out["_census"] = oracle, census
    out["_tok"] = scorer.tok if out["_rows"] else None
    return out


# --------------------------------------------------------------------------- decision
def decide(sets):
    """Registered cross-set rules and the outcome."""
    dec = {}
    g0_fail = [s["set"] for s in sets if not s.get("G0", {}).get("pass")]
    dec["G0"] = {"pass": not g0_fail, "failed_sets": g0_fail}
    o = {s["set"]: s["G1"] for s in sets if "G1" in s}
    if len(o) < 3:
        dec["G1"] = {"verdict": "INCOMPLETE", "sets": list(o)}
    else:
        kill = all(g["O"] < G1_KILL for g in o.values())
        passing = [k for k, g in o.items() if g["O"] >= G1_PASS and (g["O_ci"][0] or -1) >= G1_KILL]
        dec["G1"] = {"verdict": "KILL" if kill else ("PASS" if len(passing) >= 2 else "GRAY"),
                     "O": {k: g["O"] for k, g in o.items()}, "O_ci": {k: g["O_ci"] for k, g in o.items()}}
    # pooled O and H over all oracle prompts of all sets
    g2s = [s for s in sets if "G2" in s and "G1" in s]
    if g2s:
        t_ref = sum(s["G1"]["sums"]["t_ref"] for s in g2s)
        n_ref = sum(s["G1"]["sums"]["n_ref"] for s in g2s)
        t_or = sum(s["G1"]["sums"]["t_or"] for s in g2s)
        n_or = sum(s["G1"]["sums"]["n_or"] for s in g2s)
        O = (t_ref / n_ref) / (t_or / n_or) - 1
        hs = [s["G2"]["sums"] for s in g2s]
        H = max(0.0, (sum(h["t_ref"] for h in hs) / sum(h["n_ref"] for h in hs))
                / (sum(h["t"] for h in hs) / sum(h["n"] for h in hs)) - 1)
        dec["G2"] = {"O_pooled": O, "H_pooled": H, "kill_rl": bool(H >= 0.85 * O or O - H < 0.04),
                     "per_set_H": {s["set"]: s["G2"]["H"] for s in g2s}}
    g3s = {s["set"]: s.get("G3", {}) for s in sets}
    n_pass = sum(1 for g in g3s.values() if g.get("pass"))
    dec["G3"] = {"pass": n_pass >= 2, "sets_passing": n_pass}
    dec["G4"] = {"pass": bool(sets and (sets[0].get("G4pooled", {}).get("a", {}).get("pass")
                                       or sets[0].get("G4pooled", {}).get("b", {}).get("pass")))}
    if not dec["G0"]["pass"]:
        outcome = "INCONCLUSIVE (G0)"
    elif dec["G1"]["verdict"] == "KILL":
        outcome = "(i) stop direction B"
    elif dec["G1"]["verdict"] in ("GRAY", "INCOMPLETE"):
        outcome = f"G1 {dec['G1']['verdict']}: double the oracle N once, then decide on the point estimate"
    elif dec.get("G2", {}).get("kill_rl") or not dec["G3"]["pass"]:
        outcome = "(ii) no RL"
    elif not dec["G4"]["pass"]:
        outcome = "(iii-a) supervised judge"
    else:
        outcome = "(iii-b) RL stage"
    dec["outcome"] = outcome
    return dec


# --------------------------------------------------------------------------- render
def pct(x, nd=1):
    return "-" if x is None else f"{100 * x:+.{nd}f}%"


def render(report):
    dec = report["decision"]
    L = ["# 손실 허용 수락 판가름 (B) — 관문 결과", "",
         f"- 실행: `{report['run']}`, 예산 B = {report['budget']}, 비열등 판정: {report['noninf']}",
         f"- B* 규칙 (변경 6의 해석): {report.get('bstar_pooled')}",
         f"- **결정: {dec['outcome']}**",
         f"- G0 {'pass' if dec['G0']['pass'] else 'fail ' + str(dec['G0']['failed_sets'])} | "
         f"G1 {dec['G1']['verdict']} | G2 kill_rl={dec.get('G2', {}).get('kill_rl')} "
         f"(O 통합 {pct(dec.get('G2', {}).get('O_pooled'))}, H 통합 {pct(dec.get('G2', {}).get('H_pooled'))}) | "
         f"G3 {dec['G3']['sets_passing']}세트 통과 | G4 {dec['G4']['pass']}", ""]
    L += ["## 세트별", "", "| 세트 | G0 | G1 O [95%] (B 무손실 대비 사이클) | G2 H (계열) / 전 예산 H | G3 AUROC 차 [95%] | B* 규칙 5x40 / 7x50 |",
          "|---|---|---|---|---|---|"]
    for s in report["sets"]:
        g0, g1, g2, g3r = s.get("G0", {}), s.get("G1", {}), s.get("G2", {}), s.get("G3", {})
        bs = s.get("bstar", {})
        L.append(f"| {s['set']} | {'pass' if g0.get('pass') else 'fail ' + str([k for k, v in g0.get('checks', {}).items() if not v])} | "
                 f"{pct(g1.get('O'))} {[pct(x) for x in g1.get('O_ci', [])]} ({pct(g1.get('O_vs_exactB_cycles'))}) | "
                 f"{pct(g2.get('H'))} ({g2.get('H_family', '-')}) / {pct(g2.get('H_all_budgets'))} ({g2.get('H_all_budgets_family')}) | "
                 f"{'-' if g3r.get('auroc_diff') is None else format(g3r['auroc_diff'], '+.3f')} {g3r.get('auroc_diff_ci', g3r.get('note', ''))} | "
                 f"{(bs.get('5x40') or {}).get('config', '-')} {pct((bs.get('5x40') or {}).get('speedup'))} / "
                 f"{(bs.get('7x50') or {}).get('config', '-')} {pct((bs.get('7x50') or {}).get('speedup'))} |")
    g4p = report["sets"][0].get("G4pooled", {}) if report["sets"] else {}
    L += ["", f"- G4a (이력, 세트 통합): {g4p.get('a')}", f"- G4b (누적/단일, 세트 통합): {g4p.get('b')}", ""]
    L += ["## 설정별 (속도는 exact@3x30 대비 토큰당 decode 시간, 품질은 같은 예산 무손실 대비 비열등)", ""]
    for s in report["sets"]:
        L += [f"### {s['set']} ({s['family']}, 쌍 {s.get('n_paired')}문항, oracle {s['prompts'].get('oracle')}, "
              f"센서스 {s['prompts'].get('census')})", "",
              "| 설정 | 속도 [95%] | 손실/100토큰 | 지연 중앙값 비 | 정확도/ANLS/CHAIR_i | 답 일치 % | 비열등 |",
              "|---|---|---|---|---|---|---|"]
        for name, d in sorted(s.get("configs", {}).items(), key=lambda kv: -(kv[1]["speedup"]["point"] or -9)):
            q = d.get("accuracy", d.get("anls", d.get("chair_i")))
            q_txt = "-" if q is None else f"{q:.1f}"
            fid = d.get("fidelity_vs_ref")
            fid_txt = "-" if fid is None else f"{fid:.1f}"
            ni = d.get("noninf", {})
            failed = [k for k, v in ni.get("checks", {}).items() if not v.get("pass_")]
            verdict = "pass" if ni.get("pass") else ("fail: " + ",".join(failed) if ni else "-")
            L.append(f"| {name} | {pct(d['speedup']['point'])} {[pct(x) for x in d['speedup']['ci']]} | "
                     f"{d['lossy_per_100']:.1f} | {d['wall_ratio']:.3f} | {q_txt} | {fid_txt} | {verdict} |")
        L.append("")
    return "\n".join(L) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-name", default="kt")
    p.add_argument("--out-root", default="vispec_data/lossy")
    p.add_argument("--sets", default="sqa_lea_dev,docvqa_dev,coco17_dev")
    p.add_argument("--budget", default="5x40", help="B*: the budget of the oracle / census and of exact@B")
    p.add_argument("--never-budget", default="7x50", help="budget of the never@ / exact@ pair for the G0 checks")
    p.add_argument("--base-model-path", default="llava-hf/llava-v1.6-vicuna-7b-hf")
    p.add_argument("--noninf", default="ci", choices=("ci", "point"),
                   help="non-inferiority by one-sided CI bounds (wave 2) or point estimates (wave 1, indicative)")
    args = p.parse_args()
    import torch

    torch.set_num_threads(4)
    NONINF_MODE["mode"] = args.noninf
    run_root = os.path.join(args.out_root, args.run_name)
    sets = [analyse_set(run_root, s, args.budget, args.base_model_path, args.never_budget)
            for s in args.sets.split(",") if s]
    tok = next((s["_tok"] for s in sets if s.get("_tok") is not None), None)
    all_rows = []
    for s in sets:
        rows = s.pop("_rows", [])
        if rows:
            s["G3"] = g3(rows, tok)
            all_rows += rows
    pooled = {"a": g4a(all_rows, tok) if all_rows else None,
              "b": g4b([l for s in sets for l in s.get("_oracle", [])], [l for s in sets for l in s.get("_census", [])])}
    for s in sets:
        s.pop("_oracle", None)
        s.pop("_census", None)
        s.pop("_tok", None)
    if sets:
        sets[0]["G4pooled"] = pooled
    report = {"run": run_root, "budget": args.budget, "noninf": args.noninf, "sets": sets}
    # B* rule as resolved in PREREG change 6: a set votes only if it has a non-inferior ratio config at
    # BOTH budgets; pooled over the voting sets; no voter or a difference < 1 pt keeps 5x40
    voters = [s for s in sets if s.get("bstar", {}).get("5x40") and s.get("bstar", {}).get("7x50")]
    pooled_bstar = {"voters": [s["set"] for s in voters]}
    for b in ("5x40", "7x50"):
        vals = [s["bstar"][b]["sums"] for s in voters]
        pooled_bstar[b] = None if not vals else (sum(v["t_ref"] for v in vals) / sum(v["n_ref"] for v in vals)) / (
            sum(v["t"] for v in vals) / sum(v["n"] for v in vals)) - 1
    if pooled_bstar["5x40"] is None or abs(pooled_bstar["7x50"] - pooled_bstar["5x40"]) < 0.01:
        pooled_bstar["chosen"] = "5x40"
    else:
        pooled_bstar["chosen"] = "7x50" if pooled_bstar["7x50"] > pooled_bstar["5x40"] else "5x40"
    report["bstar_pooled"] = pooled_bstar
    report["decision"] = decide(sets)
    os.makedirs(os.path.join(run_root, "report"), exist_ok=True)
    with open(os.path.join(run_root, "report", "killtest.json"), "w") as f:
        json.dump(report, f, indent=1, default=float)
    md_text = render(report)
    with open(os.path.join(run_root, "report", "killtest.md"), "w") as f:
        f.write(md_text)
    print(md_text)


if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    main()
