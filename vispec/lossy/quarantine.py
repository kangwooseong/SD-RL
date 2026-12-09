"""Move sweep rows timed under CPU overload to a quarantine file (PREREG change 5), CPU only.

Rule: in every sweep file, a row whose lossless mean ms/cycle (mean over exact@3x30, exact@5x40,
exact@7x50 of decode seconds / cycles) exceeds ``factor`` x the median of the first ``head`` rows of
that file is moved to <file>.quarantine.jsonl. Re-running the same sweep job then re-times exactly
those prompts (finished prompts are skipped). Rows written by a sweep that recorded its load are
also quarantined when the 1-min load before or after the prompt exceeded 0.75 x cores.

  python -m vispec.lossy.quarantine --run-name kt --sets sqa_lea_dev,coco17_dev [--dry-run]
"""

import argparse
import glob
import json
import os

LOSSLESS = ("exact@3x30", "exact@5x40", "exact@7x50")


def ms_per_cycle(row):
    vals = [1e3 * row["runs"][c]["decode"] / row["runs"][c]["cycles"] for c in LOSSLESS if c in row["runs"]]
    return sum(vals) / len(vals)


def split_file(path, factor, head, max_load):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    ref = sorted(ms_per_cycle(r) for r in rows[:head])
    median = ref[len(ref) // 2]
    keep, out = [], []
    for r in rows:
        loaded = any(x > max_load for x in r.get("load", []))
        (out if ms_per_cycle(r) > factor * median or loaded else keep).append(r)
    return rows, keep, out, median


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-name", default="kt")
    p.add_argument("--out-root", default="vispec_data/lossy")
    p.add_argument("--sets", required=True)
    p.add_argument("--factor", type=float, default=1.08)
    p.add_argument("--head", type=int, default=60)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    max_load = 0.75 * (os.cpu_count() or 1)
    for s in args.sets.split(","):
        for path in sorted(glob.glob(os.path.join(args.out_root, args.run_name, s, "sweep*.jsonl"))):
            if path.endswith(".quarantine.jsonl"):
                continue
            rows, keep, out, median = split_file(path, args.factor, args.head, max_load)
            print(f"{path}: {len(rows)} rows, median ms/cycle of the first {args.head} = {median:.2f}, "
                  f"quarantine {len(out)}: {[r['sample_id'] for r in out]}")
            if args.dry_run or not out:
                continue
            with open(path + ".quarantine.jsonl", "a") as f:
                for r in out:
                    f.write(json.dumps(r) + "\n")
            tmp = path + ".tmp"
            with open(tmp, "w") as f:
                for r in keep:
                    f.write(json.dumps(r) + "\n")
            os.replace(tmp, path)  # atomic: an appending sweep reopens the path for every row


if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    main()
