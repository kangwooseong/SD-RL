"""Rank calibrated Raptor configs by simulated train-split gain (mean over datasets)."""
import json
import sys

import numpy as np

DATASETS = ("coco_caption", "sqa", "textvqa", "docvqa")


def summarise(path, top=12):
    d = json.load(open(path))
    res, cfgs = d["results"], d["configs"]
    out = []
    for j, cfg in enumerate(cfgs):
        per_ds = {}
        for ds in DATASETS:
            rs = [r for r in res if r["ds"] == ds]
            if not rs:
                continue
            per_ds[ds] = float(np.mean([r["raptor"][j]["speed"] for r in rs]) / np.mean([r["base"]["d3_n30"][0] for r in rs]))
        out.append((float(np.mean(list(per_ds.values()))), j, per_ds))
    rule = {ds: float(np.mean([r["base"]["rule"][0] for r in res if r["ds"] == ds]) /
                  np.mean([r["base"]["d3_n30"][0] for r in res if r["ds"] == ds])) for ds in DATASETS
            if any(r["ds"] == ds for r in res)}
    print(f"rule (tau 0.1, 20, max 6): mean {np.mean(list(rule.values())):.4f}  " +
          " ".join(f"{k}={v:.4f}" for k, v in rule.items()))
    keys = sorted({k for r in res for k in r["base"] if k.startswith("d")})
    best_fixed = {}
    for ds in DATASETS:
        rs = [r for r in res if r["ds"] == ds]
        if rs:
            sp = {k: np.mean([r["base"][k][0] for r in rs]) for k in keys}
            kb = max(sp, key=sp.get)
            best_fixed[ds] = (kb, float(sp[kb] / sp["d3_n30"]))
    print("best fixed per dataset (train):", best_fixed)
    out.sort(reverse=True)
    for g, j, per_ds in out[:top]:
        c = cfgs[j]
        r0 = [r["raptor"][j] for r in res]
        print(f"{g:.4f} cfg{j}: a_ref={c['a_ref']} g_ref={c['g_ref']} w_ref={c['w_ref']} s=({c['s_a']},{c['s_g']},{c['s_w']}) "
              f"beta={c['beta']} mu={c['mu']} eta={c['eta']} | " + " ".join(f"{k[:4]}={v:.3f}" for k, v in per_ds.items()) +
              f" | W={np.mean([x['mean_W'] for x in r0]):.2f} E={np.mean([x['mean_E'] for x in r0]):.2f} "
              f"n={np.mean([x['mean_n'] for x in r0]):.1f} trunc={sum(x['truncated_cycles'] for x in r0)}/{sum(x['cycles'] for x in r0)}")
    print("worst:", f"{out[-1][0]:.4f}", cfgs[out[-1][1]])
    return out, cfgs


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    summarise(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 12)
