"""Retrospective routing using explicit label--number pairs printed on a chart."""

import argparse
from collections import defaultdict
from decimal import Decimal
import json
from pathlib import Path
import re
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter
import unicodedata

from .evaluate import measurement, paired_difference, score_row, strict_answer, THRESHOLD


# Restrict checks to explicitly printed units; a bare number can be an axis tick.
UNIT = r"(?:percentage\s+points?|percent\s+points?|%|per\s+cent|percent|dollars?|euros?|votes?|cases?|people|persons?|minutes?|hours?|kg|km)"
AMOUNT = r"(?P<number>[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+))\s*(?P<unit>" + UNIT + r")"
LABEL = r"[a-z][a-z'-]*(?:\s+[a-z][a-z'-]*){0,7}"
PRINTED = re.compile(r"(?P<label>" + LABEL + r")\s*[:=]?\s+" + AMOUNT + r"\s*[.,;]?")
CONNECTOR = r"""["']?\s*(?:(?:is|was|are|were|equals|at|has(?:\s+a\s+value\s+of)?)\s+|[:=]\s*)?"""
GENERIC = set("the a an of in at to chart figure data average total value values percent percentage number numbers label labels bar bars maximum minimum highest lowest red blue green yellow line lines graph axis x y scale share category categories".split())
LEFT_BOUNDARY = re.compile(r"""(?:^|[,;:("'\[]\s*|\b(?:that|and|while|whereas|but|for|of|the|labeled|labelled|shows|reads)\s+)$""")
RELATIVE = re.compile(r"^\s*(?:[-–]|(?:to|greater|less|lower|higher|larger|smaller|more|fewer|of|than)\b)")


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().translate(
        str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "−": "-", "–": "-", "—": "-"})
    ).split())


def unit_name(unit):
    if unit in {"%", "per cent", "percent"}:
        return "%"
    if "point" in unit:
        return "percentage point"
    return "person" if unit in {"people", "persons"} else unit.rstrip("s")


def amount(text):
    return Decimal(text.replace(",", ""))


def decide(lines, draft_text):
    """Use only OCR line text and the unmodified first observation, before scoring."""
    annotations = defaultdict(set)
    for line in lines:
        entry = PRINTED.fullmatch(normalized(line).strip(" •·▪●-*|"))
        if entry:
            label = entry["label"]
            if any(len(word) >= 3 and word not in GENERIC for word in label.split()):
                annotations[label].add((unit_name(entry["unit"]), amount(entry["number"])))

    draft = normalized(draft_text)
    checks = []
    for label, printed in sorted(annotations.items()):
        if len(printed) != 1:
            continue
        printed_unit, printed_value = next(iter(printed))
        pattern = r"(?<![\w'-])" + re.escape(label) + r"(?![\w'-])" + CONNECTOR + AMOUNT + r"(?![\w%])"
        for match in re.finditer(pattern, draft):
            before = draft[:match.start()]
            if not LEFT_BOUNDARY.search(before) or RELATIVE.match(draft[match.end():]):
                continue
            # A conjunction may be joining two labels that share one aggregate.
            if re.search(r"\band\s+$", before) and not re.search(r"\d", re.split(r"[,;.]", before)[-1]):
                continue
            if unit_name(match["unit"]) != printed_unit:
                continue
            claimed = amount(match["number"])
            # A value rounded to the coarser printed precision is compatible.
            precision = max(claimed.as_tuple().exponent, printed_value.as_tuple().exponent)
            rounding = Decimal("0.5").scaleb(precision)
            checks.append({
                "label": label, "unit": printed_unit, "printed": str(printed_value),
                "claimed": str(claimed), "contradiction": abs(printed_value - claimed) > rounding,
            })

    if any(item["contradiction"] for item in checks):
        status = "contradiction"
    elif checks:
        status = "compatible"
    else:
        status = "unchecked"
    return {"action": "rewrite" if status == "contradiction" else "accept",
            "status": status, "comparisons": checks}


def audit(input_dir, ocr_file, expected=None):
    by_id = {}
    for line in ocr_file.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        key = record["id"]
        if key in by_id:
            raise ValueError(f"Duplicate OCR id: {key}")
        if not isinstance(record["lines"], list) or not all(isinstance(x, str) for x in record["lines"]):
            raise ValueError(f"Invalid OCR lines: {key}")
        measurement(record["seconds"], "OCR seconds")
        by_id[key] = record

    details, rows = [], []
    seen = set()
    for path in sorted(input_dir.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        key = record["id"]
        if key in seen:
            raise ValueError(f"Duplicate paired id: {key}")
        seen.add(key)
        ocr = by_id[key]
        start = perf_counter()
        decision = decide(ocr["lines"], record["draft_step"]["text"])
        rule_seconds = perf_counter() - start
        # The routing decision is now fixed. Only this scoring stage sees outcomes.
        row = score_row(record)
        if rows and row["split"] != rows[0]["split"]:
            raise ValueError("Input combines multiple evaluation splits")
        choice = decision["action"]
        row["grounding"] = dict(row[choice], seconds=row[choice]["seconds"] + ocr["seconds"] + rule_seconds)
        row["confidence"] = row[row["threshold_action"]]
        rows.append(row)
        details.append(dict(decision, id=key, ocr_seconds=ocr["seconds"], rule_seconds=rule_seconds,
                            correct=row[choice]["correct"], changed_correctness=int(row[choice]["correct"]) - int(row["accept"]["correct"])))

    if set(by_id) != seen or not rows or (expected is not None and len(rows) != expected):
        raise ValueError(f"Paired/OCR IDs or expected count differ: {len(seen)}, {len(by_id)}, {expected}")

    policy_choices = {
        "always_accept": ["accept"] * len(rows),
        "always_rewrite": ["rewrite"] * len(rows),
        "confidence_threshold": [row["threshold_action"] for row in rows],
        "grounding": [decision["action"] for decision in details],
    }
    policies = {}
    for name, choices in policy_choices.items():
        effects = [int(row[c]["correct"]) - int(row["accept"]["correct"]) for row, c in zip(rows, choices)]
        times = [row["grounding" if name == "grounding" else c]["seconds"] for row, c in zip(rows, choices)]
        policies[name] = {
            "accepted": choices.count("accept"), "rewritten": choices.count("rewrite"),
            "correct": sum(row[c]["correct"] for row, c in zip(rows, choices)),
            "strict_correct": sum(strict_answer(row[c]["answer"], row["gold"]) for row, c in zip(rows, choices)),
            "rescued_vs_accept": effects.count(1), "harmed_vs_accept": effects.count(-1),
            "mean_seconds": mean(times),
        }
    return {
        "n": len(rows), "threshold": THRESHOLD,
        "status_counts": {k: sum(d["status"] == k for d in details) for k in ["unchecked", "compatible", "contradiction"]},
        "fallback": "Accept when there is no verifiable same-label, same-unit pair.",
        "mean_ocr_seconds": mean(d["ocr_seconds"] for d in details),
        "mean_rule_seconds": mean(d["rule_seconds"] for d in details),
        "policies": policies,
        "grounding_minus": {name: paired_difference(rows, ["grounding"] * len(rows), arm)
                           for name, arm in [("always_accept", "accept"), ("always_rewrite", "rewrite"),
                                             ("confidence_threshold", "confidence")]},
        "details": details,
    }


def main():
    import setproctitle
    setproctitle.setproctitle("JSH")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--ocr", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected", type=int)
    args = parser.parse_args()
    if args.output.resolve().parent == args.input_dir.resolve():
        parser.error("Store the output separately from the input records")
    if args.output.resolve() == args.ocr.resolve():
        parser.error("Specify separate OCR and output files")
    result = audit(args.input_dir, args.ocr, args.expected)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        staged = Path(temp) / "report.json"
        staged.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        staged.replace(args.output)
    print(f"Scored {result['n']} pairs; coverage {result['status_counts']}")


if __name__ == "__main__":
    main()
