"""Supervised commit classifier of PREREG_draft.md section 4.4 (contraction labels, DAgger) and the R1
readout (section 5.1): logistic regression or a 2-layer MLP (256 hidden, <= 0.2M parameters) on CPU over
the per-(step, masked position) features of features.py, group folds by prompt group, theta selection
on the training half so that the policy's mean commits per step match the oracle's, and a
deployment-ready weights file read by ``make_score_fn`` (policies.ClassifierPolicy).

Importing this module never imports setproctitle; only ``main`` under the ``__main__`` guard sets the
process title.

Public API
  ClassifierWeights            kind, feature_names, mean, std, W1, b1, W2, b2, theta, theta_a, theta_b, theta_0,
                               oracle_cps, meta;  predict_proba(X) -> p [n] (numpy only);  save(path); load(path);
                               n_params
  fit(kind, X, y, feature_names, seed=0, **kw) -> ClassifierWeights   (standardises X; kind "logistic" | "mlp")
  fit_logistic(Xs, y, lam=1e-3, steps=300) / fit_mlp(Xs, y, hidden=256, epochs=20, lr=1e-3, lam=1e-5, seed=0, batch=1024)
  auroc(scores, labels) -> float;  log_loss(p, y) -> float
  fold_ids(groups, folds=5, seed=0) -> int [n]
  cross_validate(kind, X, y, groups, feature_names, folds=5, seed=0, **fit_kw) -> {"auroc", "log_loss", "oof", "folds"}
  commits_per_step(p, step_ids, theta) -> float      mean over steps of max(1, #{i : p_i >= theta})
  select_thetas(p, step_ids, oracle_cps) -> {"theta_0", "theta_a", "theta_b", "cps_0", "cps_a", "cps_b"}
  group_half(group) -> 0 | 1                        cross-fit half by group parity (sha1, as vispec/lossy/killtest.py)
  build_dataset(items, vocab_class, label="contraction", use_hidden=False, use_attn=False, mask_id=MASK_ID)
                               items = [(row, traj, ystar or None)]; -> {"X", "y", "steps", "idx", "step_ids", "groups",
                               "sample_ids", "n_forced", "n_undefined_states", "n_undefined_units"}; label "contraction" |
                               "safe" | "dagger" (dagger drops the units of states where O1 is undefined, FIX-1)
  make_score_fn(weights, vocab_class) -> callable(decode.StepState) -> np.ndarray [L]
  main(argv=None)              CLI (see --help): trains on the oracle logs of one set, writes <out>.npz + <out>.json
"""

import argparse
import hashlib
import json
import os
import sys

import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from vispec.dvlm import features as F  # noqa: E402
from vispec.dvlm import labels as LB  # noqa: E402
from vispec.dvlm import metrics as M  # noqa: E402

MASK_ID = LB.MASK_ID
KINDS = ("logistic", "mlp")


# --------------------------------------------------------------------------- weights
class ClassifierWeights:
    """Standardisation + weights of one classifier; inference in numpy (no torch at decode time)."""

    def __init__(self, kind, feature_names, mean, std, W1, b1, W2=None, b2=None, theta=None, theta_a=None,
                 theta_b=None, theta_0=None, oracle_cps=None, meta=None):
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        self.kind = kind
        self.feature_names = list(feature_names)
        self.mean = np.asarray(mean, dtype=np.float64)
        self.std = np.asarray(std, dtype=np.float64)
        self.W1 = np.asarray(W1, dtype=np.float64)
        self.b1 = np.asarray(b1, dtype=np.float64)
        self.W2 = None if W2 is None else np.asarray(W2, dtype=np.float64)
        self.b2 = None if b2 is None else float(b2)
        self.theta = None if theta is None else float(theta)
        self.theta_a = None if theta_a is None else float(theta_a)
        self.theta_b = None if theta_b is None else float(theta_b)
        self.theta_0 = None if theta_0 is None else float(theta_0)
        self.oracle_cps = None if oracle_cps is None else float(oracle_cps)
        self.meta = dict(meta or {})

    @property
    def n_params(self):
        n = self.W1.size + self.b1.size
        if self.W2 is not None:
            n += self.W2.size + 1
        return int(n)

    def logits(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != len(self.feature_names):
            raise ValueError(f"X must be [n, {len(self.feature_names)}], got {X.shape}")
        Xs = (X - self.mean) / self.std
        if self.kind == "logistic":
            return Xs @ self.W1 + float(self.b1.reshape(-1)[0])
        h = np.maximum(Xs @ self.W1 + self.b1, 0.0)
        return h @ self.W2 + self.b2

    def predict_proba(self, X):
        z = self.logits(X)
        return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))

    def save(self, path):
        d = {"kind": np.array(self.kind), "feature_names": np.array(self.feature_names), "mean": self.mean,
             "std": self.std, "W1": self.W1, "b1": self.b1, "meta": np.array(json.dumps(self.meta))}
        if self.W2 is not None:
            d["W2"], d["b2"] = self.W2, np.array(self.b2)
        for k in ("theta", "theta_a", "theta_b", "theta_0", "oracle_cps"):
            v = getattr(self, k)
            d[k] = np.array(np.nan if v is None else v)
        np.savez(path, **d)
        return path

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}

        def opt(k):
            if k not in d:
                return None
            v = float(d[k])
            return None if np.isnan(v) else v

        return cls(str(d["kind"]), [str(s) for s in d["feature_names"]], d["mean"], d["std"], d["W1"], d["b1"],
                   W2=d.get("W2"), b2=None if "b2" not in d else float(d["b2"]), theta=opt("theta"),
                   theta_a=opt("theta_a"), theta_b=opt("theta_b"), theta_0=opt("theta_0"), oracle_cps=opt("oracle_cps"),
                   meta=json.loads(str(d["meta"])) if "meta" in d else {})


# --------------------------------------------------------------------------- fitting (CPU torch)
def _standardise(X):
    X = np.asarray(X, dtype=np.float64)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return (X - mean) / std, mean, std


def fit_logistic(Xs, y, lam=1e-3, steps=300):
    """L2-regularised logistic regression (LBFGS, strong-Wolfe line search) on standardised features."""
    import torch

    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    Xt = torch.tensor(np.asarray(Xs, dtype=np.float64))
    yt = torch.tensor(np.asarray(y, dtype=np.float64))
    w = torch.zeros(Xt.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=int(steps), line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Xt @ w + b, yt) + lam * (w * w).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy(), b.detach().numpy()


def fit_mlp(Xs, y, hidden=256, epochs=20, lr=1e-3, lam=1e-5, seed=0, batch=1024):
    """2-layer ReLU MLP (d -> hidden -> 1), Adam with weight decay, fixed seed, mini-batches."""
    import torch

    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    g = torch.Generator().manual_seed(int(seed))
    torch.manual_seed(int(seed))
    Xt = torch.tensor(np.asarray(Xs, dtype=np.float32))
    yt = torch.tensor(np.asarray(y, dtype=np.float32))
    d = Xt.shape[1]
    net = torch.nn.Sequential(torch.nn.Linear(d, int(hidden)), torch.nn.ReLU(), torch.nn.Linear(int(hidden), 1))
    opt = torch.optim.Adam(net.parameters(), lr=float(lr), weight_decay=float(lam))
    n = Xt.shape[0]
    for _ in range(int(epochs)):
        perm = torch.randperm(n, generator=g)
        for k in range(0, n, int(batch)):
            sel = perm[k:k + int(batch)]
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(Xt[sel]).squeeze(-1), yt[sel])
            loss.backward()
            opt.step()
    W1 = net[0].weight.detach().numpy().T.astype(np.float64)
    b1 = net[0].bias.detach().numpy().astype(np.float64)
    W2 = net[2].weight.detach().numpy().reshape(-1).astype(np.float64)
    b2 = float(net[2].bias.detach().numpy()[0])
    return W1, b1, W2, b2


def fit(kind, X, y, feature_names, seed=0, **kw):
    """Standardise X, fit ``kind`` ("logistic" | "mlp"), return ClassifierWeights (theta unset)."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if X.shape[0] != y.shape[0] or X.shape[1] != len(feature_names):
        raise ValueError("X, y and feature_names disagree in shape")
    if y.min() == y.max():
        raise ValueError("labels of one class only")
    Xs, mean, std = _standardise(X)
    if kind == "logistic":
        w, b = fit_logistic(Xs, y, **kw)
        return ClassifierWeights("logistic", feature_names, mean, std, w, b)
    W1, b1, W2, b2 = fit_mlp(Xs, y, seed=seed, **kw)
    return ClassifierWeights("mlp", feature_names, mean, std, W1, b1, W2=W2, b2=b2)


# --------------------------------------------------------------------------- readouts
def auroc(scores, labels):
    """Mann-Whitney AUROC with average ranks for ties; None when one class is missing."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels).astype(bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def log_loss(p, y):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
    y = np.asarray(y, dtype=np.float64)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def fold_ids(groups, folds=5, seed=0):
    """Group folds: the unique groups are shuffled with ``seed`` and dealt round-robin."""
    import random

    uniq = sorted(set(map(str, groups)))
    random.Random(int(seed)).shuffle(uniq)
    fold_of = {g: k % int(folds) for k, g in enumerate(uniq)}
    return np.array([fold_of[str(g)] for g in groups], dtype=np.int64)


def cross_validate(kind, X, y, groups, feature_names, folds=5, seed=0, **fit_kw):
    """Out-of-fold probabilities over group folds; AUROC and log-loss of the pooled OOF predictions."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y).astype(bool)
    fid = fold_ids(groups, folds, seed)
    oof = np.full(len(y), np.nan)
    for k in range(int(folds)):
        tr, te = fid != k, fid == k
        if not te.any() or y[tr].min() == y[tr].max():
            continue
        w = fit(kind, X[tr], y[tr], feature_names, seed=seed, **fit_kw)
        oof[te] = w.predict_proba(X[te])
    ok = ~np.isnan(oof)
    return {"auroc": auroc(oof[ok], y[ok]) if ok.any() else None, "log_loss": log_loss(oof[ok], y[ok]) if ok.any() else None,
            "oof": oof, "folds": fid, "n": int(ok.sum())}


# --------------------------------------------------------------------------- theta selection (section 4.4)
def commits_per_step(p, step_ids, theta):
    """Mean over steps of max(1, #{i : p_i >= theta}) (the at-least-one rule of the deployment)."""
    p = np.asarray(p, dtype=np.float64)
    step_ids = np.asarray(step_ids)
    uniq, inv = np.unique(step_ids, return_inverse=True)
    counts = np.bincount(inv, weights=(p >= theta).astype(np.float64), minlength=len(uniq))
    return float(np.maximum(counts, 1.0).mean()) if len(uniq) else 0.0


def select_thetas(p, step_ids, oracle_cps, max_grid=4000):
    """theta_0: the threshold whose mean commits per step on these states is closest to the oracle's;
    theta_a <= theta_0 <= theta_b: the two grid values whose commits per step bracket the oracle's
    (a: at least the oracle's, b: at most). Grid = unique probabilities (subsampled to max_grid) plus
    0 and 1; commits per step is non-increasing in theta."""
    p = np.asarray(p, dtype=np.float64)
    grid = np.unique(np.concatenate([[0.0, 1.0], p]))
    if len(grid) > max_grid:
        grid = np.unique(np.concatenate([[0.0, 1.0], np.quantile(grid, np.linspace(0, 1, max_grid))]))
    cps = np.array([commits_per_step(p, step_ids, th) for th in grid])
    eq = np.flatnonzero(np.isclose(cps, oracle_cps, rtol=0, atol=1e-9))
    if len(eq):  # an exact match: the bracket collapses to one value (the largest such theta)
        k0 = ka = kb = int(eq.max())
    else:
        above = np.flatnonzero(cps > oracle_cps)  # more commits than the oracle (lower theta)
        below = np.flatnonzero(cps < oracle_cps)  # fewer commits (higher theta)
        ka = int(above.max()) if len(above) else None  # largest theta still committing more
        kb = int(below.min()) if len(below) else None  # smallest theta committing fewer
        if ka is None:
            ka = kb
        if kb is None:
            kb = ka
        k0 = ka if abs(cps[ka] - oracle_cps) <= abs(cps[kb] - oracle_cps) else kb
    return {"theta_0": float(grid[k0]), "theta_a": float(grid[ka]), "theta_b": float(grid[kb]),
            "cps_0": float(cps[k0]), "cps_a": float(cps[ka]), "cps_b": float(cps[kb]), "oracle_cps": float(oracle_cps)}


def group_half(group):
    """Cross-fit half of a group key: parity of its sha1 (vispec/lossy/killtest.py group_half)."""
    return int(hashlib.sha1(str(group).encode()).hexdigest(), 16) % 2


# --------------------------------------------------------------------------- datasets
def _group_of(row):
    """Group of a jsonl row: row["group"], else meta["group"] (model.py's build_prompt meta), else
    metrics.group_key on the meta fields."""
    meta = row.get("meta") or {}
    for src in (row, meta):
        if src.get("group") is not None:
            return str(src["group"])
    return M.group_key(row.get("set") or meta.get("set") or meta.get("dataset", ""),
                       dict(meta, sample_id=row.get("sample_id")))


def build_dataset(items, vocab_class, label="contraction", use_hidden=False, use_attn=False, mask_id=MASK_ID,
                  include_forced=True):
    """Features and labels of every eligible unit of the given trajectories.
    items: [(row, traj, ystar)] — ystar (int [L]) is needed for "safe" and "dagger" labels, ignored for
    "contraction". Returns X [n, d], y bool [n], steps, idx, step_ids (global "sample:t"), groups,
    sample_ids (per unit), n_forced (states relabelled by a forced commit, dagger only), and for "dagger"
    n_undefined_states / n_undefined_units (states where O1 is undefined — every masked position before the
    deployed stop lies beyond y*'s EOS — dropped from the dataset; labels.dagger_relabel, FIX-1)."""
    if label not in ("contraction", "safe", "dagger"):
        raise ValueError("label must be contraction, safe or dagger")
    Xs, ys, steps_l, idx_l, sid_l, grp_l, step_id_l = [], [], [], [], [], [], []
    n_forced = n_undef_states = n_undef_units = 0
    for row, traj, ystar in items:
        steps, idx, X = F.trajectory_features(traj, vocab_class, use_hidden=use_hidden, use_attn=use_attn)
        if label == "contraction":
            y, keep = LB.contraction_labels(traj, include_forced=include_forced)
        elif label == "safe":
            y, keep = LB.safe_labels(traj, ystar, mask_id=mask_id), np.ones(len(steps), dtype=bool)
        else:
            y, keep, st = LB.dagger_relabel(traj, ystar, mask_id=mask_id)
            n_forced += st["n_forced"]
            n_undef_states += st["n_undefined_states"]
            n_undef_units += st["n_undefined_units"]
        sid = str(row["sample_id"])
        Xs.append(X[keep])
        ys.append(y[keep])
        steps_l.append(steps[keep])
        idx_l.append(idx[keep])
        sid_l += [sid] * int(keep.sum())
        grp_l += [_group_of(row)] * int(keep.sum())
        step_id_l += [f"{sid}:{t}" for t in steps[keep]]
    d = F.feature_dim(use_hidden, use_attn)
    counts = {"n_forced": n_forced, "n_undefined_states": n_undef_states, "n_undefined_units": n_undef_units}
    if not Xs:
        return dict(counts, X=np.zeros((0, d), np.float32), y=np.zeros(0, bool), steps=np.zeros(0, np.int64),
                    idx=np.zeros(0, np.int64), step_ids=np.zeros(0, dtype=object), groups=np.zeros(0, dtype=object),
                    sample_ids=np.zeros(0, dtype=object), feature_names=F.feature_names(use_hidden, use_attn))
    return dict(counts, X=np.concatenate(Xs), y=np.concatenate(ys), steps=np.concatenate(steps_l), idx=np.concatenate(idx_l),
                step_ids=np.array(step_id_l, dtype=object), groups=np.array(grp_l, dtype=object),
                sample_ids=np.array(sid_l, dtype=object), feature_names=F.feature_names(use_hidden, use_attn))


def oracle_cps_of(ds):
    """Mean commits per step of the oracle on the dataset's states (positives per step)."""
    uniq, inv = np.unique(ds["step_ids"], return_inverse=True)
    if not len(uniq):
        return 0.0
    return float(np.bincount(inv, weights=ds["y"].astype(np.float64), minlength=len(uniq)).mean())


# --------------------------------------------------------------------------- deployment
def make_score_fn(weights, vocab_class):
    """Callable(StepState) -> probabilities [L] (0 outside M_t) for policies.ClassifierPolicy. Reads the
    state's mask, x0, conf (-inf -> NaN), entropy, margin, nfe, L, stop_position, block_end, hidden_proj
    and extras["attn"]; feature columns follow weights.feature_names."""
    use_hidden = any(n.startswith("h") and n[1:].isdigit() for n in weights.feature_names)
    use_attn = F.ATTN_NAME in weights.feature_names
    expected = F.feature_names(use_hidden, use_attn)
    if list(weights.feature_names) != expected:
        raise ValueError("weights.feature_names do not match features.feature_names(use_hidden, use_attn)")

    def _np(x):
        return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)

    def score(state):
        masked = _np(state.mask).astype(bool)
        conf = _np(state.conf).astype(np.float64)
        conf = np.where(np.isfinite(conf), conf, np.nan)
        hidden = None if getattr(state, "hidden_proj", None) is None else _np(state.hidden_proj)
        attn = None if not getattr(state, "extras", None) else state.extras.get("attn")
        idx, X = F.state_features(masked, _np(state.x0), conf, _np(state.entropy), _np(state.margin),
                                  int(getattr(state, "nfe", getattr(state, "step", 0))), int(state.L),
                                  int(state.stop_position), int(state.block_end), vocab_class,
                                  hidden64=hidden, attn=None if attn is None else _np(attn),
                                  use_hidden=use_hidden, use_attn=use_attn)
        p = np.zeros(int(state.L), dtype=np.float64)
        if len(idx):
            p[idx] = weights.predict_proba(X)
        return p

    return score


# --------------------------------------------------------------------------- CLI
def _load_vocab_class(args, mask_id):
    if args.vocab_classes:
        with np.load(args.vocab_classes) as z:
            return np.asarray(z["vocab_class"], dtype=np.int8)
    if args.tokenizer:
        from transformers import AutoTokenizer  # CPU, no llava

        tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=False)
        eos = tok.convert_tokens_to_ids("<|eot_id|>") if args.eos_id is None else args.eos_id
        return F.vocab_classes(tok, eos, vocab_size=args.vocab_size or len(tok), mask_id=mask_id)
    if args.vocab_size:
        return F.vocab_classes(None, args.eos_id, vocab_size=args.vocab_size, mask_id=mask_id)
    raise SystemExit("give --vocab-classes <npz>, --tokenizer <dir> or --vocab-size (tiny model)")


def _items(jsonl, mask_id, b0_tokens, npz_dir=None):
    out = []
    for row, traj in F.run_trajectories(jsonl, mask_id=mask_id, npz_dir=npz_dir):
        out.append((row, traj, b0_tokens.get(str(row["sample_id"]))))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="train the section-4.4 commit classifier on CPU")
    ap.add_argument("--set", required=True, help="prompt set name (coco_caption | docvqa | sqa | textvqa)")
    ap.add_argument("--oracle-jsonl", required=True, help="O1 exact-mode run file (section-1 or decode.py npz layout)")
    ap.add_argument("--o1plus-jsonl", default=None, help="O1+ run file; its prompts use O1+ labels")
    ap.add_argument("--b0-jsonl", default=None, help="B0 run file (y*; needed for --label safe/dagger and --dagger-jsonl)")
    ap.add_argument("--dagger-jsonl", action="append", default=[], help="deployed classifier run files to relabel with O1 (round >= 1)")
    ap.add_argument("--label", default="contraction", choices=("contraction", "safe"))
    ap.add_argument("--kind", default="logistic", choices=KINDS)
    ap.add_argument("--hidden", action="store_true", help='variant "+hidden": add the 64-d projection')
    ap.add_argument("--attn", action="store_true", help='variant "+attn": add the attention mass (if logged)')
    ap.add_argument("--half", default="all", choices=("all", "0", "1"), help="train on this cross-fit half (group parity)")
    ap.add_argument("--cv", action="store_true", help="also report 5 group-fold OOF AUROC / log-loss (R1)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mask-id", type=int, default=MASK_ID)
    ap.add_argument("--eos-id", type=int, default=None)
    ap.add_argument("--vocab-classes", default=None, help="npz with 'vocab_class' (features.vocab_classes)")
    ap.add_argument("--tokenizer", default=None, help="tokenizer directory (raw/LLaDA-V-weights) to build the token classes")
    ap.add_argument("--vocab-size", type=int, default=None)
    ap.add_argument("--npz-dir", default=None)
    ap.add_argument("--exclude-forced", action="store_true", help="drop forced oracle commits from the training units")
    ap.add_argument("--out", required=True, help="output prefix: <out>.npz (weights) and <out>.json (summary)")
    args = ap.parse_args(argv)

    vocab_class = _load_vocab_class(args, args.mask_id)
    b0_tokens = {}
    if args.b0_jsonl:
        for row, traj in F.run_trajectories(args.b0_jsonl, mask_id=args.mask_id, npz_dir=args.npz_dir):
            b0_tokens[str(row["sample_id"])] = LB.ystar_of(traj)
    o1 = _items(args.oracle_jsonl, args.mask_id, b0_tokens, args.npz_dir)
    o1plus = _items(args.o1plus_jsonl, args.mask_id, b0_tokens, args.npz_dir) if args.o1plus_jsonl else []
    plus_ids = {str(r["sample_id"]) for r, _, _ in o1plus}
    items = [it for it in o1 if str(it[0]["sample_id"]) not in plus_ids] + o1plus
    if args.half != "all":
        items = [it for it in items if group_half(_group_of(it[0])) == int(args.half)]
    ds = build_dataset(items, vocab_class, label=args.label, use_hidden=args.hidden, use_attn=args.attn,
                       mask_id=args.mask_id, include_forced=not args.exclude_forced)
    summary = {"set": args.set, "label": args.label, "kind": args.kind, "hidden": args.hidden, "attn": args.attn,
               "half": args.half, "n_prompts_oracle": len(items), "n_o1plus": len(o1plus), "n_units": int(len(ds["y"])),
               "pos_rate": float(ds["y"].mean()) if len(ds["y"]) else None}
    oracle_cps = oracle_cps_of(ds)
    X, y, step_ids, groups = ds["X"], ds["y"], ds["step_ids"], ds["groups"]
    dag_units, n_forced, n_undef_states, n_undef_units = 0, 0, 0, 0
    for path in args.dagger_jsonl:
        if not b0_tokens:
            raise SystemExit("--dagger-jsonl needs --b0-jsonl (y*)")
        dag = [it for it in _items(path, args.mask_id, b0_tokens, args.npz_dir) if it[2] is not None]
        if args.half != "all":
            dag = [it for it in dag if group_half(_group_of(it[0])) == int(args.half)]
        d2 = build_dataset(dag, vocab_class, label="dagger", use_hidden=args.hidden, use_attn=args.attn, mask_id=args.mask_id)
        X, y = np.concatenate([X, d2["X"]]), np.concatenate([y, d2["y"]])
        step_ids, groups = np.concatenate([step_ids, d2["step_ids"]]), np.concatenate([groups, d2["groups"]])
        dag_units += int(len(d2["y"]))
        n_forced += int(d2["n_forced"])
        n_undef_states += int(d2["n_undefined_states"])
        n_undef_units += int(d2["n_undefined_units"])
    summary.update({"dagger_units": dag_units, "dagger_forced_states": n_forced, "dagger_undefined_states": n_undef_states,
                    "dagger_undefined_units": n_undef_units, "oracle_cps": oracle_cps})
    if args.cv:
        cv = cross_validate(args.kind, X, y, groups, ds["feature_names"], folds=args.folds, seed=args.seed)
        summary["cv"] = {"auroc": cv["auroc"], "log_loss": cv["log_loss"], "n": cv["n"], "folds": args.folds}
        if ds["feature_names"][0] == "conf":
            summary["cv"]["auroc_conf_only"] = auroc(X[:, 0], y)
    w = fit(args.kind, X, y, ds["feature_names"], seed=args.seed)
    p_train = w.predict_proba(ds["X"]) if len(ds["y"]) else np.zeros(0)
    th = select_thetas(p_train, ds["step_ids"], oracle_cps) if len(ds["y"]) else {}
    w.theta, w.theta_0, w.theta_a, w.theta_b = th.get("theta_0"), th.get("theta_0"), th.get("theta_a"), th.get("theta_b")
    w.oracle_cps = oracle_cps
    w.meta = dict(summary, thetas=th, n_params=w.n_params, train_auroc=auroc(p_train, ds["y"]) if len(ds["y"]) else None)
    w.save(args.out + ".npz")
    with open(args.out + ".json", "w") as f:
        json.dump(w.meta, f, indent=1, default=float)
    print(json.dumps({k: v for k, v in w.meta.items() if k != "cv"}, default=float))
    if "cv" in w.meta:
        print("cv", json.dumps(w.meta["cv"], default=float))
    return 0


if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(main())
