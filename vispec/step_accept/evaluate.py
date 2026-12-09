"""Score paired ChartQA step-acceptance runs from one split."""

import argparse
import json
import math
import random
import statistics
from pathlib import Path
from tempfile import TemporaryDirectory


THRESHOLD = 0.80
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 20261205


def numeric_answer(text):
    try:
        if text.endswith("%"):
            return float(text.rstrip("%")) / 100
        return float(text)
    except ValueError:
        return None


def correct_answer(prediction, targets):
    """ChartQA relaxed accuracy as used by google-research/pix2struct."""
    predicted = numeric_answer(prediction)
    for target in targets:
        reference = numeric_answer(target)
        # The reference scorer uses string equality for a zero-valued target.
        if predicted is not None and reference not in (None, 0):
            if abs(predicted - reference) / abs(reference) <= 0.05:
                return True
        elif prediction.lower() == target.lower():
            return True
    return False


def strict_answer(prediction, targets):
    predicted = numeric_answer(prediction)
    for target in targets:
        reference = numeric_answer(target)
        if predicted is not None and reference is not None:
            if math.isclose(predicted, reference, rel_tol=1e-12, abs_tol=0):
                return True
        elif prediction.lower() == target.lower():
            return True
    return False


def measurement(value, name, maximum=math.inf):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= maximum:
        raise ValueError(f"Invalid {name}: {value!r}")
    return value


def score_row(record):
    targets = record["gold"]
    if not isinstance(targets, list) or not targets or not all(isinstance(t, str) and t for t in targets):
        raise ValueError("gold must contain at least one answer string")
    for key in ("id", "split"):
        if not isinstance(record[key], str) or not record[key]:
            raise ValueError(f"Missing {key}")
    draft = record["draft_step"]
    target = record["target_step"]
    confidence = measurement(draft["confidence"], "draft confidence", 1)
    draft_seconds = measurement(draft["seconds"], "draft seconds")
    target_seconds = measurement(target["seconds"], "target seconds")
    row = {
        "id": record["id"], "split": record["split"], "gold": targets,
        "draft_confidence": confidence,
        "threshold_action": "accept" if confidence >= THRESHOLD else "rewrite",
    }
    for key in ("draft_step", "target_step"):
        if type(record[key]["truncated"]) is not bool:
            raise ValueError(f"Invalid {key}.truncated")
        row[key + "_truncated"] = record[key]["truncated"]
    for arm in ("accept", "rewrite"):
        outcome = record[arm]
        if not isinstance(outcome["answer"], str) or type(outcome["forced_final"]) is not bool:
            raise ValueError(f"Invalid {arm} answer or forced_final")
        suffix_seconds = measurement(outcome["seconds"], arm + " suffix seconds")
        row[arm] = {
            "answer": outcome["answer"],
            "correct": correct_answer(outcome["answer"], targets),
            "seconds": draft_seconds + (target_seconds if arm == "rewrite" else 0) + suffix_seconds,
            "forced_final": outcome["forced_final"],
        }
    row["rewrite_seconds_excluding_draft"] = target_seconds + record["rewrite"]["seconds"]
    return row


def paired_difference(rows, choices, baseline):
    correct_diff = []
    time_diff = []
    for row, choice in zip(rows, choices):
        correct_diff.append(100 * (row[choice]["correct"] - row[baseline]["correct"]))
        time_diff.append(row[choice]["seconds"] - row[baseline]["seconds"])
    indices = range(len(rows))
    rng = random.Random(BOOTSTRAP_SEED)
    accuracy_samples = []
    timing_samples = []
    for _ in range(BOOTSTRAP_REPLICATES):
        sample = rng.choices(indices, k=len(rows))
        accuracy_samples.append(sum(correct_diff[i] for i in sample) / len(rows))
        timing_samples.append(sum(time_diff[i] for i in sample) / len(rows))
    accuracy_cuts = statistics.quantiles(accuracy_samples, n=40, method="inclusive")
    timing_cuts = statistics.quantiles(timing_samples, n=40, method="inclusive")
    return {
        "accuracy_diff_pp": statistics.mean(correct_diff),
        "accuracy_diff_pp_ci95": [accuracy_cuts[0], accuracy_cuts[-1]],
        "mean_seconds_diff": statistics.mean(time_diff),
        "mean_seconds_diff_ci95": [timing_cuts[0], timing_cuts[-1]],
    }


def summarize(rows):
    count = len(rows)
    paired = {"both_correct": 0, "accept_only": 0, "rewrite_only": 0, "both_wrong": 0}
    labels = {(True, True): "both_correct", (True, False): "accept_only",
              (False, True): "rewrite_only", (False, False): "both_wrong"}
    strict_paired = dict.fromkeys(paired, 0)
    strict_correct = {"always_accept": 0, "always_rewrite": 0, "confidence_threshold": 0}
    for row in rows:
        paired[labels[row["accept"]["correct"], row["rewrite"]["correct"]]] += 1
        strict = {arm: strict_answer(row[arm]["answer"], row["gold"]) for arm in ("accept", "rewrite")}
        strict_paired[labels[strict["accept"], strict["rewrite"]]] += 1
        strict_correct["always_accept"] += strict["accept"]
        strict_correct["always_rewrite"] += strict["rewrite"]
        strict_correct["confidence_threshold"] += strict[row["threshold_action"]]
    discordant = paired["accept_only"] + paired["rewrite_only"]
    smaller = min(paired["accept_only"], paired["rewrite_only"])
    tail = sum(math.comb(discordant, k) for k in range(smaller + 1)) / 2**discordant

    policies = {}
    comparisons = {}
    for name, fixed_arm in (("always_accept", "accept"), ("always_rewrite", "rewrite"),
                            ("confidence_threshold", None)):
        choices = [fixed_arm or row["threshold_action"] for row in rows]
        outcomes = [row[choice] for row, choice in zip(rows, choices)]
        seconds = [outcome["seconds"] for outcome in outcomes]
        correct = sum(outcome["correct"] for outcome in outcomes)
        policies[name] = {
            "accepted": choices.count("accept"), "correct": correct,
            "accuracy": correct / count, "mean_seconds": statistics.mean(seconds),
            "median_seconds": statistics.median(seconds),
            "forced_final": sum(outcome["forced_final"] for outcome in outcomes),
        }
        for baseline in ("rewrite", "accept"):
            if fixed_arm is None or (fixed_arm == "accept" and baseline == "rewrite"):
                comparisons[f"{name}_minus_always_{baseline}"] = paired_difference(rows, choices, baseline)
    return {
        "split": rows[0]["split"], "n": count,
        "confidence_threshold": THRESHOLD,
        "score": "ChartQA relaxed accuracy (fraction). Numeric tolerance 5%, any reference.",
        "timing": "Batch-one serial component sums. Both arms include the draft step. "
                  "Rewrite adds target step generation before the target suffix.",
        "policies": policies, "paired_correctness": paired,
        "strict_answer_sensitivity": {
            "score": "Numeric equality after percent normalization (relative tolerance 1e-12), "
                     "case-insensitive literal text match, any reference.",
            "confidence_threshold": THRESHOLD,
            "policies": {name: {"correct": correct} for name, correct in strict_correct.items()},
            "paired_correctness": strict_paired,
        },
        "paired_differences": comparisons,
        "ci_method": f"95% paired percentile bootstrap over questions, {BOOTSTRAP_REPLICATES} "
                     f"replicates, seed {BOOTSTRAP_SEED}.",
        "mcnemar_exact_two_sided_p": min(1, 2 * tail),
        "hindsight_best_accuracy": 1 - paired["both_wrong"] / count,
        "hindsight_note": "Post-hoc ceiling over the two observed answers using gold labels.",
        "mean_rewrite_seconds_excluding_draft": statistics.mean(
            row["rewrite_seconds_excluding_draft"] for row in rows),
        "rewrite_excluding_draft_note": "Component estimate using the measured target observation "
                                        "and target suffix. A direct target-only response was not timed.",
        "draft_steps_truncated": sum(row["draft_step_truncated"] for row in rows),
        "target_steps_truncated": sum(row["target_step_truncated"] for row in rows),
        "per_question": rows,
    }


def evaluate(input_dir, output, expected=None):
    paths = sorted(p for p in input_dir.glob("*.json") if p.resolve() != output.resolve())
    if not paths or (expected is not None and len(paths) != expected):
        raise ValueError(f"Found {len(paths)} input records in {input_dir}, expected {expected or 'at least one'}")
    rows = []
    seen = set()
    for path in paths:
        try:
            row = score_row(json.loads(path.read_text(encoding="utf-8")))
            if row["id"] in seen:
                raise ValueError(f"Duplicate question {row['id']}")
            if rows and rows[0]["split"] != row["split"]:
                raise ValueError("Input contains multiple splits")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
        seen.add(row["id"])
        rows.append(row)
    summary = summarize(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        staged = Path(staging) / "summary.json"
        with staged.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        staged.replace(output)
    return summary


def main():
    import setproctitle
    setproctitle.setproctitle("JSH")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--expected", type=int, help="Require exactly this many paired questions")
    args = parser.parse_args()
    if args.expected is not None and args.expected < 1:
        parser.error("--expected must be positive")
    summary = evaluate(args.input_dir, args.output, args.expected)
    print(f"Scored {summary['n']} {summary['split']} questions: {args.output}")


if __name__ == "__main__":
    main()
