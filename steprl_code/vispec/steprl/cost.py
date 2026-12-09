"""Linear time model for one model call, fitted from the call logs in records.jsonl.

  seconds ~ w0 + w1 * prefill tokens + w2 * generated tokens + w3 * cold

`cold` marks the first call of a question (image preprocessing and vision encoder).
Used as a noise-free time for the training reward; final numbers are always measured.

  python -m vispec.steprl.cost --records out/gate1/records.jsonl --out out/cost.json
"""

import argparse
import json

import numpy as np


def _x(call):
    return [1.0, float(call["prefill"]), float(call["new"]), float(call.get("cold", False))]


def fit(records):
    out = {"w": {}, "r2": {}, "n": {}}
    for name in ("S", "L"):
        calls = [c for r in records for c in r.get("calls", []) if c["m"] == name]
        if len(calls) < 20:
            continue
        X = np.array([_x(c) for c in calls])
        y = np.array([c["t"] for c in calls])
        w, *_ = np.linalg.lstsq(X, y, rcond=None)
        ss_res = float(((y - X @ w) ** 2).sum())
        ss_tot = float(((y - y.mean()) ** 2).sum())
        out["w"][name] = [float(v) for v in w]
        out["r2"][name] = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        out["n"][name] = len(calls)
    return out


def predict(model, calls):
    """Predicted seconds for the calls of one episode."""
    total = 0.0
    for c in calls:
        w = model["w"][c["m"]]
        total += max(sum(a * b for a, b in zip(w, _x(c))), 1e-5)
    return total


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--records", nargs="+", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    records = [json.loads(line) for path in args.records for line in open(path) if line.strip()]
    model = fit(records)
    with open(args.out, "w") as f:
        json.dump(model, f, indent=2)
    print(json.dumps({"r2": model["r2"], "n": model["n"]}, indent=2))
    if any(v < 0.8 for v in model["r2"].values()):
        print("warning: R2 below 0.8; do not use this model for the reward (use measured time)")


if __name__ == "__main__":
    main()
