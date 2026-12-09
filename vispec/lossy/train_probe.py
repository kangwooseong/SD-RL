"""Supervised lossy-acceptance judge (AutoJudge-style logistic probe), CPU only.

Labels come from the forced-swap data of vispec/lossy/run.py:
  census  one swap per generation; harmful = the task answer key changed, or (when judged)
          the VLM judge found an extra error / another answer
  oracle  cumulative swaps; harmful = not "harmless" in the oracle test
Features per swap = what ProbeJudge sees at run time for any tree node: the target hidden
states of the node and of its parent (2 x 4096, projected on the top principal directions
of the training rows) and the scalar features dlogp, logp, top_logp, entropy, log(1+rank),
depth, log(1+pos). The logistic weights use class-balanced loss and an L2 penalty chosen by
cross-validation grouped by prompt.

Cross-fitting on the benchmark prompts: --fold k --num-folds n trains on the prompts whose
index % n != k, so the probe can be evaluated end to end (run.py sweep with
probe<ckpt>:<threshold>) on the held-out prompts index % n == k only.

  python -m vispec.lossy.train_probe --run-name pilot --dataset sqa --source census \\
      --fold 0 --num-folds 2 --out vispec_data/lossy/pilot/probes/sqa_census_f0.pt
"""

import argparse
import json
import math
import os

import numpy as np

SCALARS = ("dlogp", "logp", "top_logp", "entropy", "log_rank", "depth", "log_pos")


def scalar_row(f):
    return [f["logp"] - f["top_logp"], f["logp"], f["top_logp"], f["entropy"], math.log1p(f["rank"]),
            f["depth"], math.log1p(f["pos"])]


def load_rows(run_root, dataset, source, data_root, base_model_path):
    """(rows, hidden) with rows = dicts {sample_id, index, label, scalars}, hidden [n, 8192] fp32."""
    import torch

    from . import report

    base = os.path.join(run_root, dataset)
    rows, hidden = [], []
    if source == "census":
        texts = report.Texts(base_model_path, data_root)
        _, crow = report.census_rows(base, dataset, texts)
        cache = {}
        for r in crow:
            if r["key_changed"] is None and r["judge_harm"] is None:
                continue
            harmful = int(bool(r["key_changed"]) or (r["judge_harm"] is not None and (r["judge_harm"] > 0 or r["judge_same"] < 1)))
            sid = r["sample_id"]
            if sid not in cache:
                path = os.path.join(base, "census_hidden", f"{sid}.pt")
                cache[sid] = torch.load(path) if os.path.exists(path) else None
            if cache[sid] is None:
                continue
            h = torch.cat([cache[sid]["child"][r["event"]], cache[sid]["parent"][r["event"]]]).float().numpy()
            f = {"logp": r["logp"], "top_logp": r["top_logp"], "entropy": r["entropy"], "rank": r["rank"],
                 "depth": r["depth"], "pos": r["pos"]}
            rows.append({"sample_id": sid, "index": None, "label": harmful, "scalars": scalar_row(f)})
            hidden.append(h)
        index_of = {}
        for line in report.read_jsonl(os.path.join(base, "census*.jsonl")):
            index_of[line["sample_id"]] = line["index"]
        for r in rows:
            r["index"] = index_of[r["sample_id"]]
    elif source == "oracle":
        for line in report.read_jsonl(os.path.join(base, "oracle*.jsonl")):
            path = os.path.join(base, "oracle_hidden", f"{line['sample_id']}.pt")
            if not os.path.exists(path):
                continue
            hid = torch.load(path)
            for t in line["tests"]:
                if t["swap"] is None or t.get("hidden_row") is None:
                    continue
                h = torch.cat([hid["child"][t["hidden_row"]], hid["parent"][t["hidden_row"]]]).float().numpy()
                rows.append({"sample_id": line["sample_id"], "index": line["index"], "label": int(not t["harmless"]),
                             "scalars": scalar_row(t["swap"])})
                hidden.append(h)
    else:
        raise ValueError(source)
    return rows, (np.stack(hidden) if hidden else np.zeros((0, 8192), np.float32))


def fit(rows, H, n_components=128, lams=(1e-4, 1e-3, 1e-2, 1e-1), seed=0):
    """PCA + standardisation + L2 logistic regression; lambda by grouped CV. Returns a dict."""
    from . import report

    y = np.array([r["label"] for r in rows])
    S = np.array([r["scalars"] for r in rows], dtype=np.float64)
    groups = [r["sample_id"] for r in rows]
    mean = H.mean(0)
    _, _, vt = np.linalg.svd(H - mean, full_matrices=False)
    proj = vt[:n_components].T  # [2H, k]
    Z = (H - mean) @ proj
    X = np.concatenate([Z, S], 1)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xs = (X - mu) / sd
    uniq = sorted(set(groups))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    fold_of = {g: i % 4 for i, g in enumerate(uniq)}
    folds = np.array([fold_of[g] for g in groups])
    best, best_lam = -1.0, lams[0]
    for lam in lams:
        pred, lab = [], []
        for f in range(4):
            tr, te = folds != f, folds == f
            if y[tr].sum() == 0 or (1 - y[tr]).sum() == 0 or te.sum() == 0:
                continue
            w, b = report._fit_logreg(Xs[tr], y[tr], lam, steps=150)
            pred += list(Xs[te] @ w + b)
            lab += list(y[te])
        a = report.auroc(pred, lab)
        if a is not None and a > best:
            best, best_lam = a, lam
    w, b = report._fit_logreg(Xs, y, best_lam)
    return {"mean": mean.astype(np.float32), "proj": proj.astype(np.float32), "mu": mu.astype(np.float32),
            "sd": sd.astype(np.float32), "w": w.astype(np.float32), "b": float(b), "lam": best_lam,
            "cv_auroc": best, "n": int(len(y)), "positives": int(y.sum()), "scalars": SCALARS}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-name", default="pilot")
    p.add_argument("--out-root", default="vispec_data/lossy")
    p.add_argument("--data-root", default="vispec_data/bench_data")
    p.add_argument("--base-model-path", default="llava-hf/llava-v1.6-vicuna-7b-hf")
    p.add_argument("--dataset", required=True, help="one dataset or a comma separated list (pooled)")
    p.add_argument("--source", default="census", choices=("census", "oracle"))
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--num-folds", type=int, default=2, help="1 = train on every prompt")
    p.add_argument("--components", type=int, default=128)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    import torch

    run_root = os.path.join(args.out_root, args.run_name)
    rows, H = [], []
    for ds in args.dataset.split(","):
        r, h = load_rows(run_root, ds, args.source, args.data_root, args.base_model_path)
        for x in r:
            x["sample_id"] = f"{ds}:{x['sample_id']}"
        rows += r
        if len(h):
            H.append(h)
    H = np.concatenate(H) if H else np.zeros((0, 8192), np.float32)
    keep = [i for i, r in enumerate(rows) if args.num_folds == 1 or r["index"] % args.num_folds != args.fold]
    rows = [rows[i] for i in keep]
    H = H[keep]
    if len(rows) < 20 or sum(r["label"] for r in rows) < 5:
        raise SystemExit(f"too few training rows ({len(rows)}, {sum(r['label'] for r in rows)} harmful)")
    model = fit(rows, H, n_components=min(args.components, len(rows) - 1))
    model.update({"datasets": args.dataset, "source": args.source, "fold": args.fold, "num_folds": args.num_folds})
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({k: (torch.from_numpy(v) if isinstance(v, np.ndarray) else v) for k, v in model.items()}, args.out)
    print(json.dumps({k: model[k] for k in ("n", "positives", "lam", "cv_auroc", "datasets", "fold", "num_folds")}))


if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    main()
