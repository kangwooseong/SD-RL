"""Question sets and scoring for the step-acceptance experiments.

  name       train         val                test
  chartqa    "train"       "val"              "test"         HuggingFaceM4/ChartQA
  scienceqa  "train"       "validation"       "test"         derek-thomas/ScienceQA (image questions only)

Every split is shuffled with a fixed seed and the first `num` questions are used, so the
same command always selects the same questions. Thresholds, lambda and checkpoints must be
chosen on `val`; `test` is only for the final numbers.
"""

import hashlib
import random
import re

from .steps import build_prompt, extract_answer

NAMES = ("chartqa", "scienceqa")
SCIENCEQA_REVISION = "f18b0a70359ebfb41f658fd564208d0355b013f4"  # same as vispec/rl/data.py
_LETTERS = "ABCDEFGH"


class Item:
    """One question. The image is decoded only when it is needed."""

    def __init__(self, qid, dataset, prompt, answers, ds, idx, meta=None):
        self.id = qid
        self.dataset = dataset
        self.prompt = prompt
        self.answers = answers
        self.meta = meta or {}
        self._ds, self._idx = ds, idx

    @property
    def image(self):
        return self._ds[self._idx]["image"].convert("RGB")

    def image_key(self):
        """Hash of the pixels, used to keep train / val / test images apart."""
        img = self.image
        return hashlib.md5(img.tobytes() + str(img.size).encode()).hexdigest()


def _chartqa(split, num, seed):
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceM4/ChartQA", split={"train": "train", "val": "val", "test": "test"}[split])
    order = list(range(len(ds)))
    random.Random(seed).shuffle(order)
    meta = ds.remove_columns("image")  # reading text columns must not decode images
    items = []
    for i in order[:num]:
        row = meta[i]
        items.append(
            Item(
                f"chartqa-{split}-{i}",
                "chartqa",
                build_prompt(row["query"]),
                [str(x) for x in row["label"]],
                ds,
                i,
                {"human": int(row["human_or_machine"]) == 0},
            )
        )
    return items


def _scienceqa(split, num, seed):
    from datasets import Image, load_dataset

    hf_split = {"train": "train", "val": "validation", "test": "test"}[split]
    ds = load_dataset("derek-thomas/ScienceQA", revision=SCIENCEQA_REVISION, split=hf_split)
    raw = ds.cast_column("image", Image(decode=False))
    has_image = [x is not None for x in raw["image"]]
    meta = ds.remove_columns("image")
    order = [i for i in range(len(ds)) if has_image[i]]
    random.Random(seed).shuffle(order)
    items = []
    for i in order[:num]:
        row = meta[i]
        options = " ".join(f"({_LETTERS[k]}) {c}" for k, c in enumerate(row["choices"]))
        hint = f"Context: {row['hint']}\n" if row.get("hint") else ""
        question = (
            f"{hint}Question: {row['question']}\nOptions: {options}\n"
            "The final answer must be the letter of the correct option."
        )
        items.append(
            Item(
                f"scienceqa-{split}-{i}",
                "scienceqa",
                build_prompt(question),
                [_LETTERS[int(row["answer"])]],
                ds,
                i,
                {"n_options": len(row["choices"]), "choices": list(row["choices"])},
            )
        )
    return items


_LOADERS = {"chartqa": _chartqa, "scienceqa": _scienceqa}


def load_items(names, split, num_per_set, seed=42):
    """names: comma separated subset of NAMES. Returns a list of Item."""
    items = []
    for name in [n.strip() for n in names.split(",") if n.strip()]:
        if name not in _LOADERS:
            raise ValueError(f"unknown dataset '{name}', choose from {NAMES}")
        got = _LOADERS[name](split, num_per_set, seed)
        if not got:
            raise ValueError(f"dataset '{name}' ({split}) is empty")
        items += got
    return items


def drop_overlap(items, held_out):
    """Remove from `items` every question whose image also appears in `held_out`."""
    keys = {it.image_key() for it in held_out}
    return [it for it in items if it.image_key() not in keys]


# ----------------------------------------------------------------------------- scoring

_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def _to_float(text):
    t = text.replace(",", "").replace("$", "").replace("%", "").strip()
    try:
        return float(t)
    except ValueError:
        return None


def _norm(text):
    return re.sub(r"\s+", " ", text.lower().strip().strip(".").strip("\"'")).strip()


def relaxed_match(pred, target, tol=0.05):
    """ChartQA relaxed accuracy: numbers within 5% of the target, otherwise exact match."""
    t = _to_float(target)
    if t is not None:
        p = _to_float(pred)
        if p is None:
            m = _NUM.search(pred.replace(",", ""))
            p = float(m.group()) if m else None
        if p is None:
            return False
        if t == 0:
            return abs(p) < 1e-9
        return abs(p - t) / abs(t) <= tol
    return _norm(pred) == _norm(target)


def _option_letter(pred, choices):
    m = re.match(r"^\(?([A-Ha-h])\)?(?:[\s.:),]|$)", pred.strip())
    if m:
        return m.group(1).upper()
    low = _norm(pred)
    for k, c in enumerate(choices):
        if _norm(c) == low:
            return _LETTERS[k]
    return None


def score(item, output_text):
    """Returns (correct, parsed answer or None)."""
    pred = extract_answer(output_text)
    if pred is None:
        return False, None
    if item.dataset == "scienceqa":
        letter = _option_letter(pred, item.meta.get("choices", []))
        return letter is not None and letter in item.answers, pred
    return any(relaxed_match(pred, a) for a in item.answers), pred
