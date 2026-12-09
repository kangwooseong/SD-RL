"""Quality criterion of the dVLM kill test (PREREG_draft.md section 3.4), CPU only, no model.

Thin wrappers over vispec/lossy/metrics.py and vispec/lossy/chair.py (neither is modified):
  sqa      answer-first QCM-ALE -> ``sqa_letter`` accuracy, key = letter
  docvqa   short answer passed straight to ANLS (``lossy.metrics.anls``), key = ``normalize(short)``
  textvqa  VQA accuracy min(#matching answers / 3, 1) after the standard (EvalAI) normalisation, key =
           the normalised short answer
  coco     CHAIR_i, CHAIR_s, recall via ``chair.ChairEvaluator``, key = the hallucinated object set
All task fields of a score are in percentage points so that they compare directly with the margins.

Public API
  FAMILY_OF                      {set name: family}; FAMILIES = ("sqa", "docvqa", "textvqa", "coco")
  MARGINS                        {family: {field: margin in points}} (section 3.4; sign = direction)
  LENGTH_GM, WINDOW_FULL_PTS     +-3 % geometric-mean length, +2 pts window-full rate
  HARMLESS_MARGIN                m_h in points: 3 (sqa, docvqa, textvqa), 10 (coco; decision D2)
  BOOT, SEED                     2000 group resamples, seed 0 (section 7)
  short_answer(text)             first non-empty line, whitespace collapsed, one trailing "." removed
  vqa_normalize(text)            EvalAI answer processor (transcribed from the clone's lmms-eval copy)
  vqa_accuracy(pred, answers)    min(#normalised answers equal to the normalised pred / 3, 1), in [0, 1]
  anls(pred, gts)                vispec.lossy.metrics.anls pass-through, in [0, 1]
  sqa_options(meta)              {letter: option text} from meta["choices"] / meta["options"]
  prompt_meta(prompt_set, i)     PromptSet.meta(i) + "choices" (sqa) + "image_sha256" (group field)
  make_chair(ann_dir=None)       chair.ChairEvaluator on vispec_data/lossy_sets/coco17/annotations
  score(family, text, meta, chair=None)      {"key": ..., task fields in points, ...}
  harmless(family, ref_score, new_score)     per-prompt harmless h(p) (section 3.4)
  make_row(family, sample_id, group, text, meta, n_tokens, eos_committed, ref_score=None, chair=None)
                                 one prompt's quality record: {"score", "harmless", "n_tokens", "window_full", "group"}
  group_key(set_name, meta)      resampling / cross-fit group of a prompt (section 3.1)
  group_bootstrap_indices(groups, reps=BOOT, seed=SEED)   list of index arrays (paired group bootstrap)
  ci(values, lo=0.025, hi=0.975) percentile interval [lo, hi] (None, None when empty)
  harmless_rate(rows, boot=None) {"point", "ci", "n"} in points
  non_inferior(family, arm_rows, b0_rows, mode="point", reps=BOOT, seed=SEED)
                                 the aggregate non-inferiority of an arm vs B0 with every section-3.4
                                 check, point estimates (wave 1, default) or bootstrap bounds ("ci")
"""

import os
import re
import sys

import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from vispec.lossy import metrics as lossy  # noqa: E402

FAMILY_OF = {"coco_caption": "coco", "docvqa": "docvqa", "sqa": "sqa", "textvqa": "textvqa"}
FAMILIES = ("sqa", "docvqa", "textvqa", "coco")
# section 3.4: sqa accuracy >= -3; docvqa ANLS >= -4; textvqa accuracy >= -4; coco CHAIR_i <= +1,
# CHAIR_s <= +3, recall >= -2 (points; a negative margin is a floor on the paired difference arm - B0, a
# positive one a ceiling)
MARGINS = {
    "sqa": {"accuracy": -3.0},
    "docvqa": {"anls": -4.0},
    "textvqa": {"accuracy": -4.0},
    "coco": {"chair_i": 1.0, "chair_s": 3.0, "recall": -2.0},
}
LENGTH_GM = 0.03
WINDOW_FULL_PTS = 2.0
HARMLESS_MARGIN = {"sqa": 3.0, "docvqa": 3.0, "textvqa": 3.0, "coco": 10.0}
BOOT = 2000
SEED = 0
DEFAULT_CHAIR_ANN_DIR = os.path.join(_REPO, "vispec_data", "lossy_sets", "coco17", "annotations")
COCO2014_ANN_DIR = os.path.join(_REPO, "vispec_data", "dvlm", "raw", "coco2014_annotations")

anls = lossy.anls
normalize = lossy.normalize


# --------------------------------------------------------------------------- short answers
def short_answer(text):
    """The short answer of a /no_think output: first non-empty line, inner whitespace collapsed, one
    trailing period removed (punctuation is otherwise kept because ANLS compares raw strings)."""
    lines = [line for line in str(text).splitlines() if line.strip()]
    first = " ".join(lines[0].split()) if lines else ""
    if first.endswith("."):
        first = first[:-1].rstrip()
    return first


class _EvalAIAnswerProcessor:
    """Standard VQA answer normalisation, transcribed from the clone's
    eval/lmms-eval/lmms_eval/tasks/_task_utils/vqa_eval_metric.py (itself copied from mmf / the VQA
    evaluation code): lower case, "'s" split, comma / question-mark removal, punctuation handling,
    number words -> digits, articles dropped, contractions restored. Behaviour kept verbatim, including
    the original PERIOD_STRIP pattern."""

    CONTRACTIONS = {
        "aint": "ain't", "arent": "aren't", "cant": "can't", "couldve": "could've", "couldnt": "couldn't",
        "couldn'tve": "couldn't've", "couldnt've": "couldn't've", "didnt": "didn't", "doesnt": "doesn't",
        "dont": "don't", "hadnt": "hadn't", "hadnt've": "hadn't've", "hadn'tve": "hadn't've", "hasnt": "hasn't",
        "havent": "haven't", "hed": "he'd", "hed've": "he'd've", "he'dve": "he'd've", "hes": "he's",
        "howd": "how'd", "howll": "how'll", "hows": "how's", "Id've": "I'd've", "I'dve": "I'd've", "Im": "I'm",
        "Ive": "I've", "isnt": "isn't", "itd": "it'd", "itd've": "it'd've", "it'dve": "it'd've", "itll": "it'll",
        "let's": "let's", "maam": "ma'am", "mightnt": "mightn't", "mightnt've": "mightn't've",
        "mightn'tve": "mightn't've", "mightve": "might've", "mustnt": "mustn't", "mustve": "must've",
        "neednt": "needn't", "notve": "not've", "oclock": "o'clock", "oughtnt": "oughtn't", "ow's'at": "'ow's'at",
        "'ows'at": "'ow's'at", "'ow'sat": "'ow's'at", "shant": "shan't", "shed've": "she'd've", "she'dve": "she'd've",
        "she's": "she's", "shouldve": "should've", "shouldnt": "shouldn't", "shouldnt've": "shouldn't've",
        "shouldn'tve": "shouldn't've", "somebody'd": "somebodyd", "somebodyd've": "somebody'd've",
        "somebody'dve": "somebody'd've", "somebodyll": "somebody'll", "somebodys": "somebody's",
        "someoned": "someone'd", "someoned've": "someone'd've", "someone'dve": "someone'd've",
        "someonell": "someone'll", "someones": "someone's", "somethingd": "something'd",
        "somethingd've": "something'd've", "something'dve": "something'd've", "somethingll": "something'll",
        "thats": "that's", "thered": "there'd", "thered've": "there'd've", "there'dve": "there'd've",
        "therere": "there're", "theres": "there's", "theyd": "they'd", "theyd've": "they'd've",
        "they'dve": "they'd've", "theyll": "they'll", "theyre": "they're", "theyve": "they've", "twas": "'twas",
        "wasnt": "wasn't", "wed've": "we'd've", "we'dve": "we'd've", "weve": "we've", "werent": "weren't",
        "whatll": "what'll", "whatre": "what're", "whats": "what's", "whatve": "what've", "whens": "when's",
        "whered": "where'd", "wheres": "where's", "whereve": "where've", "whod": "who'd", "whod've": "who'd've",
        "who'dve": "who'd've", "wholl": "who'll", "whos": "who's", "whove": "who've", "whyll": "why'll",
        "whyre": "why're", "whys": "why's", "wont": "won't", "wouldve": "would've", "wouldnt": "wouldn't",
        "wouldnt've": "wouldn't've", "wouldn'tve": "wouldn't've", "yall": "y'all", "yall'll": "y'all'll",
        "y'allll": "y'all'll", "yall'd've": "y'all'd've", "y'alld've": "y'all'd've", "y'all'dve": "y'all'd've",
        "youd": "you'd", "youd've": "you'd've", "you'dve": "you'd've", "youll": "you'll", "youre": "you're",
        "youve": "you've",
    }
    NUMBER_MAP = {"none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
                  "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10"}
    ARTICLES = ("a", "an", "the")
    PERIOD_STRIP = re.compile(r"(?!<=\d)(\.)(?!\d)")
    COMMA_STRIP = re.compile(r"(?<=\d)(\,)+(?=\d)")
    PUNCTUATIONS = [";", r"/", "[", "]", '"', "{", "}", "(", ")", "=", "+", "\\", "_", "-", ">", "<", "@", "`",
                    ",", "?", "!"]

    def word_tokenize(self, word):
        word = word.lower()
        word = word.replace(",", "").replace("?", "").replace("'s", " 's")
        return word.strip()

    def process_punctuation(self, in_text):
        out_text = in_text
        for p in self.PUNCTUATIONS:
            if (p + " " in in_text or " " + p in in_text) or (re.search(self.COMMA_STRIP, in_text) is not None):
                out_text = out_text.replace(p, "")
            else:
                out_text = out_text.replace(p, " ")
        out_text = self.PERIOD_STRIP.sub("", out_text, re.UNICODE)
        return out_text

    def process_digit_article(self, in_text):
        out_text = []
        for word in in_text.lower().split():
            word = self.NUMBER_MAP.get(word, word)
            if word not in self.ARTICLES:
                out_text.append(word)
        for k, word in enumerate(out_text):
            if word in self.CONTRACTIONS:
                out_text[k] = self.CONTRACTIONS[word]
        return " ".join(out_text)

    def __call__(self, item):
        item = self.word_tokenize(str(item))
        item = item.replace("\n", " ").replace("\t", " ").strip()
        item = self.process_punctuation(item)
        item = self.process_digit_article(item)
        return item


_EVALAI = _EvalAIAnswerProcessor()


def vqa_normalize(text):
    """Standard VQA (EvalAI) normalisation of one answer string."""
    return _EVALAI(text)


def vqa_accuracy(pred, answers):
    """VQA accuracy of one prediction: min(#ground-truth answers equal to it / 3, 1) after the standard
    normalisation of both sides (section 3.4, literal formula; no leave-one-out averaging)."""
    p = vqa_normalize(pred)
    n = sum(1 for a in answers if vqa_normalize(a) == p)
    return min(n / 3.0, 1.0)


# --------------------------------------------------------------------------- metadata helpers
def sqa_options(meta):
    """{letter: option text} of a ScienceQA prompt (meta["options"] or meta["choices"]), or None."""
    return lossy.meta_options(meta)


def prompt_meta(prompt_set, i):
    """PromptSet.meta(i) extended with the fields the scorer and the grouping need but meta() omits:
    ``choices`` (sqa, from the manifest record's ``problem``) and ``image_sha256``. Reads the manifest
    record through the PromptSet's sample list (no copy of the data)."""
    meta = dict(prompt_set.meta(i))
    sample = prompt_set._samples[i]
    if sample.get("image_sha256") is not None:
        meta.setdefault("image_sha256", sample["image_sha256"])
    problem = sample.get("problem") or {}
    if problem.get("choices") is not None:
        meta.setdefault("choices", list(problem["choices"]))
    return meta


def make_chair(ann_dir=None, split=None):
    """chair.ChairEvaluator over the COCO annotations. Default: the val2014 files of
    vispec_data/dvlm/raw/coco2014_annotations (the coco_caption set holds Karpathy-test val2014 images,
    only 9 of 100 of which are in val2017) when present, else val2017 of
    vispec_data/lossy_sets/coco17/annotations (the PREREG wording; IMPLEMENTATION_NOTES.md)."""
    from vispec.lossy import chair

    if ann_dir is None:
        if split in (None, "val2014") and os.path.exists(os.path.join(COCO2014_ANN_DIR, "instances_val2014.json")):
            ann_dir, split = COCO2014_ANN_DIR, "val2014"
        else:
            ann_dir, split = DEFAULT_CHAIR_ANN_DIR, split or "val2017"
    return chair.ChairEvaluator(ann_dir, split=split or "val2017")


def coco_image_id(meta):
    """COCO image id of a coco_caption prompt (manifest ``cocoid``; ``image_id`` as a fallback)."""
    for field in ("cocoid", "image_id"):
        if meta.get(field) is not None:
            return int(meta[field])
    m = re.search(r"(\d+)\.jpg$", str(meta.get("image_file", "")))
    if m:
        return int(m.group(1))
    raise KeyError("coco prompt without cocoid / image_id / image_file")


# --------------------------------------------------------------------------- scoring
def score(family, text, meta, chair=None):
    """Task score of one output (section 3.4). Task fields are in percentage points.
      sqa      {"key": letter or None, "correct": 0/1, "accuracy": 0/100, "parse_ok": 0/1}
      docvqa   {"key": normalize(short), "short": short, "anls": 0..100, "correct": 0/1 (anls >= 50)}
      textvqa  {"key": vqa_normalize(short), "short": short, "accuracy": 0..100}
      coco     {"key": tuple(hallucinated), "chair_i", "chair_s" (0/100), "recall" (0..100 or None),
                "mentioned", "hallucinated", "gt", "mentions", "hallucinated_mentions"}; ``chair`` required
    """
    if family == "sqa":
        s = lossy.score_family("sqa_ale", text, meta, options=sqa_options(meta))
        return {"key": s["key"], "correct": s["correct"], "accuracy": 100.0 * s["correct"], "parse_ok": s["parse_ok"]}
    if family == "docvqa":
        short = short_answer(text)
        s = lossy.score_family("docvqa", text, meta, extracted=short)
        return {"key": s["key"], "short": short, "anls": 100.0 * s["anls"], "correct": s["correct"]}
    if family == "textvqa":
        short = short_answer(text)
        acc = vqa_accuracy(short, meta.get("answers") or [])
        return {"key": vqa_normalize(short), "short": short, "accuracy": 100.0 * acc}
    if family == "coco":
        if chair is None:
            raise ValueError("coco needs a chair.ChairEvaluator (metrics.make_chair())")
        s = chair.score(coco_image_id(meta), text)
        return {"key": tuple(s["hallucinated"]), "chair_i": 100.0 * s["chair_i"], "chair_s": 100.0 * s["chair_s"],
                "recall": None if s["recall"] is None else 100.0 * s["recall"], "mentioned": list(s["mentioned"]),
                "hallucinated": list(s["hallucinated"]), "gt": list(s["gt"]), "mentions": s["mentions"],
                "hallucinated_mentions": s["hallucinated_mentions"]}
    raise ValueError(f"unknown family {family!r}, choose from {', '.join(FAMILIES)}")


def harmless(family, ref_score, new_score):
    """Per-prompt harmless h(p) of section 3.4: letter / normalised answer unchanged; coco: no new
    hallucinated object and no lost correctly mentioned object (vispec.lossy.metrics.harmless)."""
    if family == "coco":
        return bool(lossy.harmless("coco17", ref_score, new_score))
    return bool(new_score["key"] == ref_score["key"])


def make_row(family, sample_id, group, text, meta, n_tokens, eos_committed, ref_score=None, chair=None):
    """Quality record of one prompt under one arm. ``ref_score`` = score of y* (None for the B0 row
    itself: harmless True by definition). ``n_tokens`` = committed tokens up to and including EOS;
    ``eos_committed`` False = window full."""
    s = score(family, text, meta, chair=chair)
    return {"sample_id": str(sample_id), "group": str(group), "score": s,
            "harmless": True if ref_score is None else harmless(family, ref_score, s),
            "n_tokens": int(n_tokens), "window_full": not bool(eos_committed)}


# --------------------------------------------------------------------------- groups and bootstrap
def group_key(set_name, meta):
    """Resampling / cross-fit group of a prompt (section 3.1): coco image id, docvqa docId, sqa
    image_sha256, textvqa image_id; the sample id when the field is absent."""
    fields = {"coco_caption": ("cocoid", "image_id"), "docvqa": ("docId",), "sqa": ("image_sha256",),
              "textvqa": ("image_id",)}.get(set_name, ())
    for field in fields:
        if meta.get(field) is not None:
            return f"{field}:{meta[field]}"
    return f"sample:{meta.get('sample_id')}"


def group_bootstrap_indices(groups, reps=BOOT, seed=SEED):
    """``reps`` paired group resamples of range(len(groups)): each draws len(unique groups) groups with
    replacement and returns the concatenated member indices (numpy default_rng(seed))."""
    by_g = {}
    for i, g in enumerate(groups):
        by_g.setdefault(g, []).append(i)
    uniq = sorted(by_g)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(int(reps)):
        draw = rng.integers(0, len(uniq), len(uniq))
        out.append(np.array([i for j in draw for i in by_g[uniq[j]]], dtype=np.int64))
    return out


def ci(values, lo=0.025, hi=0.975):
    """Percentile interval of a bootstrap distribution (same convention as vispec/lossy/killtest.py)."""
    v = np.sort(np.asarray([x for x in values if x is not None and not np.isnan(x)], dtype=np.float64))
    if len(v) == 0:
        return [None, None]
    return [float(v[int(lo * (len(v) - 1))]), float(v[int(hi * (len(v) - 1))])]


def _mean_stat(d, boot):
    d = np.asarray(d, dtype=np.float64)
    return {"point": float(d.mean()), "ci": ci([float(d[idx].mean()) for idx in boot]) if boot else [None, None],
            "n": int(len(d))}


def harmless_rate(rows, boot=None, sids=None):
    """Harmless rate (points) of an arm with its group-bootstrap interval."""
    sids = sorted(rows) if sids is None else list(sids)
    h = np.array([100.0 * bool(rows[s]["harmless"]) for s in sids])
    if boot is None:
        boot = group_bootstrap_indices([rows[s]["group"] for s in sids])
    return _mean_stat(h, boot) if len(h) else {"point": None, "ci": [None, None], "n": 0}


def non_inferior(family, arm_rows, b0_rows, mode="point", reps=BOOT, seed=SEED):
    """Aggregate non-inferiority of an arm vs B0 (section 3.4) on the prompts both have.

    Checks (each {"point", "ci", "margin", "pass_"}): every MARGINS[family] field as the paired mean
    difference arm - B0 (points); ``length_gm`` = geometric mean of n_tokens(arm)/n_tokens(B0) within
    1 +- LENGTH_GM; ``window_full_pts`` = rate difference <= WINDOW_FULL_PTS; ``harmless_pts`` = the arm's
    harmless rate >= 100 - HARMLESS_MARGIN[family]. ``mode`` "point" (wave 1) decides on point
    estimates; "ci" on the one-sided 97.5 % bootstrap bound facing the margin (both ends for length).
    One set of ``reps`` group resamples (seed) is shared by every check. Returns {"checks", "pass",
    "mode", "n", "sids"}; ``pass`` False with n = 0 when the arms share no prompt.
    """
    if mode not in ("point", "ci"):
        raise ValueError("mode must be 'point' or 'ci'")
    point_mode = mode == "point"
    sids = sorted(set(arm_rows) & set(b0_rows))
    out = {"checks": {}, "pass": bool(sids), "mode": mode, "n": len(sids), "sids": sids}
    if not sids:
        return out
    boot = group_bootstrap_indices([arm_rows[s]["group"] for s in sids], reps=reps, seed=seed)

    def bound(res, margin):
        if point_mode:
            return res["point"]
        return res["ci"][0] if margin < 0 else res["ci"][1]

    for field, margin in MARGINS[family].items():
        pairs = [(arm_rows[s]["score"].get(field), b0_rows[s]["score"].get(field)) for s in sids]
        keep = np.array([x is not None and y is not None for x, y in pairs])
        if not keep.any():
            continue
        d = np.array([x - y for (x, y), k in zip(pairs, keep) if k], dtype=np.float64)
        sub = [np.array([k for k in idx if keep[k]]) for idx in boot] if not keep.all() else boot
        if not keep.all():  # re-index d onto the kept prompts
            pos = -np.ones(len(sids), dtype=np.int64)
            pos[np.flatnonzero(keep)] = np.arange(int(keep.sum()))
            sub = [pos[idx] for idx in sub]
        res = _mean_stat(d, sub)
        b = bound(res, margin)
        ok = b is not None and (b >= margin if margin < 0 else b <= margin)
        out["checks"][field] = dict(res, margin=margin, pass_=bool(ok))
        out["pass"] &= bool(ok)

    logs = np.log(np.array([max(arm_rows[s]["n_tokens"], 1) / max(b0_rows[s]["n_tokens"], 1) for s in sids]))
    gm = float(np.exp(logs.mean()))
    gm_ci = ci([float(np.exp(logs[idx].mean())) for idx in boot])
    if point_mode:
        len_ok = abs(gm - 1.0) <= LENGTH_GM
    else:
        len_ok = gm_ci[0] is not None and gm_ci[0] >= 1.0 - LENGTH_GM and gm_ci[1] <= 1.0 + LENGTH_GM
    out["checks"]["length_gm"] = {"point": gm, "ci": gm_ci, "margin": LENGTH_GM, "pass_": bool(len_ok)}
    out["pass"] &= bool(len_ok)

    wf = np.array([100.0 * (bool(arm_rows[s]["window_full"]) - bool(b0_rows[s]["window_full"])) for s in sids])
    res = _mean_stat(wf, boot)
    b = bound(res, WINDOW_FULL_PTS)
    wf_ok = b is not None and b <= WINDOW_FULL_PTS
    out["checks"]["window_full_pts"] = dict(res, margin=WINDOW_FULL_PTS, pass_=bool(wf_ok))
    out["pass"] &= bool(wf_ok)

    floor = 100.0 - HARMLESS_MARGIN[family]
    res = harmless_rate(arm_rows, boot=boot, sids=sids)
    b = res["point"] if point_mode else res["ci"][0]
    h_ok = b is not None and b >= floor
    out["checks"]["harmless_pts"] = dict(res, margin=floor, pass_=bool(h_ok))
    out["pass"] &= bool(h_ok)
    return out
