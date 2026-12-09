"""Task scores of one generated answer (CPU only, no model).

  sqa      the option letter after "The answer is" (the QCM-ALE prompt asks the model to
           begin with it); when the letter is missing, the option whose text appears in the
           first line of the response (only if exactly one does); correct = letter == truth
  textvqa  correct = some ground-truth answer occurs in the response as a whole-word
  docvqa   phrase after normalisation (lower case, punctuation -> space, collapsed spaces);
           long OCR explanations make this generous, so it is only compared between
           decoding methods on the same prompts, never against published VQA accuracy
  coco_caption  no task score (judged by the VLM judge)

``key`` is what has to stay fixed for a deviation to count as harmless for the task: the
letter for sqa, the set of matched ground-truth answers for textvqa/docvqa.

score_family() scores the kill-test families (stricter metrics than score()):
  sqa_lea  ScienceQA, answer LAST (lecture/explanation first): the final "answer is (X)"
           statement, sqa_final_letter
  sqa_ale  ScienceQA, answer first: sqa_letter, as score("sqa")
  docvqa   ANLS of the short answer that vispec/lossy/extract.py pulled out of the response
  coco17   CHAIR object hallucination against COCO val2017 (vispec/lossy/chair.py)
"""

import re

# "answer is", then spaces / one ":" / one "(" in this order, then the letter. Written without two
# adjacent quantifiers that can both match the same spaces: "\s*:?\s*\(?\s*" accepts the same
# texts but backtracks cubically (seconds for 800 spaces after "answer is", minutes for a
# degenerate output of 16-space tokens).
_LETTER = re.compile(r"answer is(?:\s*:)?\s*(?:\(\s*)?([A-E])\b")
_OPTION = re.compile(r"\(([A-E])\)\s*")


def normalize(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    return " ".join(text.split())


def sqa_options(instruction):
    """{letter: option text} parsed from the "Options: (A) ... (B) ..." line of the prompt."""
    for line in instruction.splitlines():
        if line.startswith("Options:"):
            parts = _OPTION.split(line[len("Options:"):])
            # parts = ['', 'A', 'text A ', 'B', 'text B ', ...]
            return {parts[k]: parts[k + 1].strip() for k in range(1, len(parts) - 1, 2)}
    return {}


def sqa_letter(text, options=None):
    m = _LETTER.search(text)
    if m:
        return m.group(1)
    if not options:
        return None
    first = f" {normalize(text.strip().splitlines()[0] if text.strip() else '')[:300]} "
    hits = [k for k, v in options.items() if normalize(v) and f" {normalize(v)} " in first]
    if len(hits) > 1:  # keep the longest when one option text contains another
        longest = max(hits, key=lambda k: len(normalize(options[k])))
        hits = [k for k in hits if k == longest or normalize(options[k]) not in normalize(options[longest])]
    return hits[0] if len(hits) == 1 else None


def matched_answers(text, answers):
    padded = f" {normalize(text)} "
    return sorted({normalize(a) for a in answers if normalize(a) and f" {normalize(a)} " in padded})


def score(dataset, text, meta, options=None):
    """{'correct': 0/1/None, 'key': hashable answer key}"""
    if dataset == "sqa":
        letter = sqa_letter(text, options)
        return {"correct": int(letter is not None and letter == meta.get("answer")), "key": letter}
    if dataset in ("textvqa", "docvqa"):
        hits = matched_answers(text, meta.get("answers") or [])
        return {"correct": int(bool(hits)), "key": tuple(hits)}
    return {"correct": None, "key": None}


# --------------------------------------------------------------------------- kill-test families
# A final answer statement: "...answer is (B)", "answer is B.", "answer is: B", "the correct
# answer is option B", "answer would be **(B)**", "the answer to the question is (C)", "the
# correct option is (A)" (the last two seen in real LLaVA outputs, the second only under lossy
# decoding). The letter must not continue a word ("Bread"). Adjacent quantifiers never overlap
# on spaces (see _LETTER), so a long run of spaces costs linear time.
_FINAL_IS = re.compile(
    r"(?i:\b(?:answer(?:\s+(?:to|for)\b[^.\n]{0,60}?)?|correct\s+(?:option|choice))\s+(?:is|would\s+be|should\s+be))"
    r"(?:\s*:)?[(\"'*\s]*(?i:(?:option|choice)(?=[(\"'*\s])[(\"'*\s]*)?([A-E])(?![A-Za-z0-9])"
)
# "Answer: (B)" / "Answer: B)": the letter in parentheses; "Answer: B" / "Answer: B." only at the
# end of a line, so that "Answer: A dog is..." is not read as option A.
_FINAL_COLON = re.compile(r"(?i:\banswer)\s*:\s*(?:\(\s*)?([A-E])(?:\s*\)|(?=\.?[ \t]*$))", re.MULTILINE)


def _option_in(line, options):
    """The one option whose text occurs in ``line`` as a whole-word phrase (after normalize), or
    None. An option text inside a longer matching one (e.g. "sea" in "sea turtle") does not
    count as a second match."""
    padded = f" {normalize(line)} "
    texts = {k: normalize(v) for k, v in options.items()}
    hits = [k for k, t in texts.items() if t and f" {t} " in padded]
    hits = [k for k in hits if not any(o != k and f" {texts[k]} " in f" {texts[o]} " for o in hits)]
    return hits[0] if len(hits) == 1 else None


def sqa_final_letter(text, options=None):
    """Option letter of the LAST answer statement in the response (answer-last ScienceQA, sqa_lea).

    Statements: "answer is (B)", "answer is B.", "answer is: B", "answer is option B" (also after
    "would be" / "should be", "answer to the question is", "correct option / choice is"), and
    "Answer: (B)", "Answer: B)" or "Answer: B" ending a line. Only capital letters A-E count; an
    earlier statement or a bare "(A)" mentioned while reasoning is ignored. Without any
    statement: the option whose text occurs in the last non-empty line, if exactly one does
    (``options`` = {letter: text}); else None.
    """
    hits = [(m.start(1), m.group(1)) for regex in (_FINAL_IS, _FINAL_COLON) for m in regex.finditer(text)]
    if hits:
        return max(hits)[1]
    lines = [line for line in text.splitlines() if line.strip()]
    if not options or not lines:
        return None
    return _option_in(lines[-1], options)


def levenshtein(a, b):
    """Edit distance between two strings (insertion, deletion, substitution cost 1 each)."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def anls(pred, gts, tau=0.5):
    """ANLS of one answer, the DocVQA metric (Biten et al. 2019, ST-VQA): the maximum over the
    ground truths of 1 - NL, where NL = levenshtein / length of the longer string, both strings
    lower-cased and stripped; a ground truth with NL >= tau contributes 0. Two empty strings
    have NL 0; no ground truth gives 0."""
    p = pred.lower().strip()
    best = 0.0
    for gt in gts:
        g = gt.lower().strip()
        nl = levenshtein(p, g) / max(len(p), len(g)) if (p or g) else 0.0
        if nl < tau:
            best = max(best, 1.0 - nl)
    return best


def meta_options(meta):
    """{letter: option text} of a ScienceQA prompt from its meta ("options", else "choices"),
    or None."""
    if meta.get("options"):
        return dict(meta["options"])
    if meta.get("choices"):
        return dict(zip("ABCDE", meta["choices"]))
    return None


FAMILIES = ("sqa_lea", "sqa_ale", "docvqa", "coco17")


def score_family(family, text, meta, extracted=None, chair=None, options=None):
    """Task score of one response for a kill-test family (see the module docstring).

    Always {"key": hashable fidelity key, "correct": 0/1/None}; ``key`` is what must not change
    for a lossy deviation to count as harmless.
      sqa_lea  key = sqa_final_letter (None if unparseable), correct = key == meta["answer"],
               parse_ok = key is not None
      sqa_ale  the same with sqa_letter (the first "answer is" letter)
               options: argument, else meta_options(meta) (for the option-text fallbacks)
      docvqa   ``extracted`` = the short answer from vispec/lossy/extract.py (required);
               key = normalize(extracted), anls = anls(extracted, meta["answers"]),
               correct = anls >= 0.5
      coco17   ``chair`` = chair.ChairEvaluator (required), image = meta["image_id"];
               key = tuple(sorted hallucinated categories), correct = None, plus chair_i,
               chair_s, recall, mentioned, hallucinated, mentions, hallucinated_mentions
    """
    if family in ("sqa_lea", "sqa_ale"):
        if options is None:
            options = meta_options(meta)
        letter = (sqa_final_letter if family == "sqa_lea" else sqa_letter)(text, options)
        return {"key": letter, "correct": int(letter is not None and letter == meta.get("answer")),
                "parse_ok": int(letter is not None)}
    if family == "docvqa":
        if extracted is None:
            raise ValueError("docvqa needs the extracted short answer (vispec/lossy/extract.py)")
        value = anls(extracted, meta.get("answers") or [])
        return {"key": normalize(extracted), "correct": int(value >= 0.5), "anls": value}
    if family == "coco17":
        if chair is None:
            raise ValueError("coco17 needs a chair.ChairEvaluator")
        s = chair.score(meta["image_id"], text)
        out = {"key": tuple(s["hallucinated"]), "correct": None}
        out.update({k: s[k] for k in ("chair_i", "chair_s", "recall", "mentioned", "hallucinated", "mentions",
                                      "hallucinated_mentions")})
        return out
    raise ValueError(f"unknown family {family!r}, choose from {', '.join(FAMILIES)}")


def harmless(family, ref, new):
    """Is ``new`` (a score_family result) no worse than ``ref`` for the kill test?
      coco17   no hallucinated object that ref does not have, and no correctly mentioned
               (ground-truth) object of ref lost: removing a hallucination is fine
      others   the fidelity key is unchanged"""
    if family == "coco17":
        ref_h, new_h = set(ref["hallucinated"]), set(new["hallucinated"])
        ref_ok = set(ref["mentioned"]) - ref_h
        new_ok = set(new["mentioned"]) - new_h
        return new_h <= ref_h and ref_ok <= new_ok
    return new["key"] == ref["key"]
