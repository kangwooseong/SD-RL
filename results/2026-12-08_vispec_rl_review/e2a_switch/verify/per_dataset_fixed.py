"""Verifier diagnostic (CPU only): how much of the "best fixed depth per prompt" hindsight is available causally
through the dataset identity alone? Fixed depths never switch, so this is independent of sigma.
Per dataset, the depth is chosen on train (top-k irrelevant: 6 candidates) and confirmed on validation;
the sealed gain vs the global best fixed depth (4) is reported with a stratified paired bootstrap.
Writes verify/per_dataset_fixed.json.
"""

import json
import sys

import numpy as np

ROOT = "/ceph_data/jsh030809/SD-RL"
E2A = ROOT + "/results/2026-12-08_vispec_rl_review/e2a_switch"


def main():
    sys.path.insert(0, ROOT)
    sys.path.insert(0, E2A + "/verify")
    import independent_check as I
    sets = I.load()
    out = {}
    T = {}
    for k in ("train", "val", "sealed", "test"):
        T[k] = np.array([[I.run(ep, I.fixed(d), 0.0)[0] for _, ep in sets[k]] for d in range(6)])  # [6, N]
    per_ds = {}
    for di, d in enumerate(I.DATASETS):
        row = {}
        for k in ("train", "val"):
            ds, n_out, pre, ref = I.arrays(sets[k])
            m = ds == di
            sp = n_out[m] / (pre[m] + T[k][:, m])
            row[k] = (sp.mean(1) / ref[m].mean()).tolist()
        tr, va = np.array(row["train"]), np.array(row["val"])
        top = np.argsort(-tr, kind="stable")[:2]  # two-stage: 2 best on train, best of those on validation
        row["chosen_depth_index"] = int(top[np.argmax(va[top])])
        per_ds[d] = row
    out["per_dataset"] = per_ds
    for k in ("sealed", "test"):
        ds, n_out, pre, ref = I.arrays(sets[k])
        choice = np.array([per_ds[I.DATASETS[x]]["chosen_depth_index"] for x in ds])
        t_pd = T[k][choice, np.arange(len(ds))]
        sp_pd = n_out / (pre + t_pd)
        sp_4 = n_out / (pre + T[k][3])
        sp_oracle = n_out / (pre + T[k].min(0))
        out[k] = {"per_dataset_fixed_vs_global_d4": I.boot(sp_pd, sp_4, ds),
                  "best_fixed_per_prompt_vs_global_d4": I.boot(sp_oracle, sp_4, ds)}
    print(json.dumps(out, indent=1))
    with open(f"{E2A}/verify/per_dataset_fixed.json", "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
