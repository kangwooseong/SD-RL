"""Verifier check (fair rival for the 11-27 value policies): score every fixed (threshold, budget) action of the
value policy's 16-action menu on the 11-25 validation split, pick the best on validation only, and compare it
and the value policies with the anchor rule (0.10, 20) on the 71 test prompts (RL-episode simulator, pooled).
Usage: python -B value_rival_check.py <out_json>
"""
import json
import sys
from pathlib import Path

ROOT = "/ceph_data/jsh030809/SD-RL"
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

DATASETS = ("coco_caption", "sqa", "textvqa", "docvqa")


def main():
    from vispec.rl import value_train as vt
    from vispec.rl.history_policy import ACTIONS

    split = json.load(open(f"{ROOT}/results/2026-11-25_oracle_rl/splits.json"))["datasets"]
    data = vt.load_data(Path(f"{ROOT}/vispec_data/motivation/main"), split)
    vpol = json.load(open(f"{ROOT}/vispec_data/value_rl/20261127/train/policies.json"))["policies"]
    sel = {arm: vt.selector(p) for arm, p in vpol.items()}
    # validation score of each fixed action, same metric as value_train.score (mean over datasets of ratios vs anchor)
    val = {}
    for j, act in enumerate(ACTIONS):
        val[j] = vt.score(data["val"], lambda ep, j=j: vt.fixed_result(ep, j))
    best_j = max(val, key=val.get)
    print("validation score vs anchor per fixed action:",
          {f"{ACTIONS[j][0]}/{ACTIONS[j][1]}": round(v, 5) for j, v in val.items()}, flush=True)
    print("best fixed on validation:", ACTIONS[best_j], round(val[best_j], 5), "| anchor", ACTIONS[vt.ANCHOR], flush=True)
    # test, pooled over 71 prompts
    sp = {"anchor": [], "best_fixed_val": [], "one_cycle": [], "sequential": []}
    for ds in DATASETS:
        for ep in data["test"][ds]:
            sp["anchor"].append(ep.n_out / (ep.prefix + vt.fixed_result(ep, vt.ANCHOR)[0]))
            sp["best_fixed_val"].append(ep.n_out / (ep.prefix + vt.fixed_result(ep, best_j)[0]))
            sp["one_cycle"].append(ep.n_out / (ep.prefix + vt.policy_replay(ep, sel["myopic"])[0]))
            sp["sequential"].append(ep.n_out / (ep.prefix + vt.policy_replay(ep, sel["sequential"])[0]))
    sp = {k: np.array(v) for k, v in sp.items()}
    n = len(sp["anchor"])
    idx = np.random.default_rng(5150).integers(0, n, size=(4000, n))
    out = {"best_fixed_on_val": list(ACTIONS[best_j]), "val_scores": {f"{a[0]}/{a[1]}": v for a, v in zip(ACTIONS, val.values())}}
    for a, b in (("best_fixed_val", "anchor"), ("one_cycle", "anchor"), ("sequential", "anchor"),
                 ("one_cycle", "best_fixed_val"), ("sequential", "best_fixed_val")):
        pt = 100 * (sp[a].mean() / sp[b].mean() - 1)
        reps = 100 * (sp[a][idx].mean(1) / sp[b][idx].mean(1) - 1)
        ci = [float(x) for x in np.percentile(reps, [2.5, 97.5])]
        out[f"{a}_vs_{b}"] = {"pct": float(pt), "ci95": ci}
        print(f"test pooled n={n}: {a} vs {b}: {pt:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]", flush=True)
    json.dump(out, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
