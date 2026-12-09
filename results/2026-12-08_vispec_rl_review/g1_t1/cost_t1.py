"""T = 1 cost model from the profile_t1 runs (CPU only).

For every dataset with <run>/<dataset>/cycles_t1.jsonl:
  * fits the draft / verify forms of sim_t1.FORMS (base = the T = 0 motivation form, ntok, ext, ext2)
    on the T = 1 passes and on the T = 0 pass of the same prompts on the same GPU, with R^2 and
    mean absolute error (robust least squares as vispec.motivation.simulate);
  * per total_token: mean verify time at T = 1 and at T = 0 (random passes share the budget
    sequence) and their difference = the T = 1 verification overhead per tree size;
  * the default (3, 30) cycle at both temperatures (fixed passes);
  * the 11-23 motivation T = 0 model evaluated on the GPU-4 T = 0 cycles (hardware / day drift).

Usage: cost_t1.py [--run vispec_data/review_20261208/g1_t1/main] [--out .../cost.json]
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import sim_t1 as S  # noqa: E402
from vispec.motivation.store import read_jsonl  # noqa: E402


def predict_verify(cost, c):
    return cost.verify(c[:, 1], c[:, 3], c[:, 4], c[:, 8] if c.shape[1] > 8 else 0)


def report(dataset, run):
    path = os.path.join(run, dataset, "cycles_t1.jsonl")
    rows = read_jsonl(path)
    if not rows:
        return None
    out = {"dataset": dataset, "prompts": len({r["sample_id"] for r in rows}), "fits": {}}
    for temp in (1.0, 0.0):
        cyc = np.asarray(S.profile_cycles(rows, temperature=temp), float)
        if len(cyc) < 32:
            continue
        key = f"T{int(temp)}"
        out["fits"][key] = {}
        for form in S.FORMS:
            try:
                c = S.fit_cost(cyc, form)
            except ValueError as e:
                out["fits"][key][form] = {"error": str(e)}
                continue
            out["fits"][key][form] = c.to_dict()
        rnd = np.asarray(S.profile_cycles(rows, temperature=temp, modes=("random",)), float)
        if len(rnd):
            sizes = np.unique(rnd[:, 1])
            out[f"{key}_verify_ms_by_size"] = {int(s): float(1e3 * np.median(rnd[rnd[:, 1] == s, 6])) for s in sizes}
            out[f"{key}_draft_ms_by_levels"] = {int(lv): float(1e3 * np.median(rnd[(rnd[:, 0] == lv) & (rnd[:, 7] == 0), 5]))
                                                for lv in np.unique(rnd[:, 0])}
        fx = np.asarray(S.profile_cycles(rows, temperature=temp, modes=("fixed",)), float)
        if len(fx):
            later = fx[fx[:, 7] == 0]
            out[f"{key}_default_3x30"] = {"cycles": int(len(fx)), "verify_ms_mean": float(1e3 * fx[:, 6].mean()),
                                          "draft_ms_mean": float(1e3 * later[:, 5].mean()),
                                          "accepted_mean": float(fx[:, 4].mean() - 1),
                                          "leaves_mean": float(fx[:, 8].mean()) if fx.shape[1] > 8 else None}
    if "T1_verify_ms_by_size" in out and "T0_verify_ms_by_size" in out:
        out["T1_minus_T0_verify_ms_by_size"] = {s: out["T1_verify_ms_by_size"][s] - out["T0_verify_ms_by_size"][s]
                                               for s in out["T1_verify_ms_by_size"] if s in out["T0_verify_ms_by_size"]}
    # drift of the 11-23 T = 0 model on today's GPU-4 T = 0 cycles
    cyc0 = np.asarray(S.profile_cycles(rows, temperature=0.0), float)
    if len(cyc0):
        old = S.motivation_cost(dataset, train_only=True)[0]
        pv = predict_verify(old, cyc0)
        later = cyc0[cyc0[:, 7] == 0]
        pdraft = old.tree_part(later[:, 0], later[:, 1], 0) + old.draft_fixed(later[:, 2])
        out["motivation_t0_on_gpu4_t0"] = {"verify_mean_error_pct": float(100 * (pv.mean() / cyc0[:, 6].mean() - 1)),
                                           "draft_mean_error_pct": float(100 * (pdraft.mean() / later[:, 5].mean() - 1))}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default=S.T1_RUN)
    p.add_argument("--datasets", default=",".join(S.DATASETS))
    p.add_argument("--out", default="")
    args = p.parse_args()
    res = [r for r in (report(ds, args.run) for ds in args.datasets.split(",")) if r]
    lines = []
    for r in res:
        lines.append(f"## {r['dataset']} ({r['prompts']} prompts)")
        for key, fits in r["fits"].items():
            for form, f in fits.items():
                if "error" in f:
                    continue
                v, d = f["stats"]["verify"], f["stats"]["draft"]
                lines.append(f"  {key} {form:5s} verify R2 {v['r2']:.3f} MAE {v['mae_ms']:.2f} ms | draft R2 {d['r2']:.4f} "
                             f"MAE {d['mae_ms']:.3f} ms | verify w {json.dumps({k: round(x * 1e3, 4) for k, x in f['verify'].items()})} ms")
        if "T1_minus_T0_verify_ms_by_size" in r:
            lines.append("  T1 - T0 median verify ms by total_token-1: " + ", ".join(
                f"{s}: {x:+.2f}" for s, x in sorted(r["T1_minus_T0_verify_ms_by_size"].items())))
        for key in ("T1_default_3x30", "T0_default_3x30"):
            if key in r:
                lines.append(f"  {key}: {json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r[key].items()})}")
        if "motivation_t0_on_gpu4_t0" in r:
            lines.append(f"  11-23 T=0 model on GPU-4 T=0 cycles: {r['motivation_t0_on_gpu4_t0']}")
    text = "\n".join(lines)
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(res, open(args.out, "w"), indent=1)
        open(os.path.splitext(args.out)[0] + ".md", "w").write(text + "\n")


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
