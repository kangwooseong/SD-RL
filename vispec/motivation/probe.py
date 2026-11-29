"""Does the image tell how draftable a prompt is? (numpy only)

Cross-validated ridge regression from per-prompt features to a per-prompt target (for
example the mean number of draft tokens accepted per cycle under the default budget).
Everything is evaluated inside one dataset, so a feature set cannot score by merely
recognising which benchmark a prompt comes from. A permutation test gives the chance
level: with ~100 prompts per dataset small R^2 values are not evidence.
"""

import numpy as np

ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
GV_COMPONENTS = 16


def _standardise(train, test):
    mu, sd = train.mean(axis=0), train.std(axis=0)
    sd[sd < 1e-12] = 1.0
    return (train - mu) / sd, (test - mu) / sd


def _pca(train, test, k):
    """Project on the top-k principal directions of the training rows."""
    mu = train.mean(axis=0)
    _, _, vt = np.linalg.svd(train - mu, full_matrices=False)
    comp = vt[: min(k, vt.shape[0])]
    return (train - mu) @ comp.T, (test - mu) @ comp.T


def _ridge_fit_predict(xtr, ytr, xte):
    """Ridge with the penalty chosen by leave-one-out error on the training rows."""
    y_mean = ytr.mean()
    yc = ytr - y_mean
    u, s, vt = np.linalg.svd(xtr, full_matrices=False)
    uty = u.T @ yc
    best = None
    for alpha in ALPHAS:
        shrink = s**2 / (s**2 + alpha)
        fitted = u @ (shrink * uty)
        leverage = (u**2 * shrink).sum(axis=1) + 1.0 / len(ytr)  # intercept included
        loo = ((yc - fitted) / np.clip(1 - leverage, 1e-6, None)) ** 2
        if best is None or loo.mean() < best[0]:
            best = (loo.mean(), alpha)
    alpha = best[1]
    w = vt.T @ ((s / (s**2 + alpha)) * uty)
    return xte @ w + y_mean


def _design(features, train, test):
    """features = {"low": [n, few] or None, "high": [n, many] or None}; high is PCA-reduced."""
    parts_tr, parts_te = [], []
    if features.get("low") is not None:
        parts_tr.append(features["low"][train])
        parts_te.append(features["low"][test])
    if features.get("high") is not None:
        a, b = _pca(features["high"][train], features["high"][test], GV_COMPONENTS)
        parts_tr.append(a)
        parts_te.append(b)
    return _standardise(np.column_stack(parts_tr), np.column_stack(parts_te))


def cv_r2(features, y, n_folds=5, repeats=5, seed=0):
    """Out-of-fold R^2 (relative to predicting the training mean) of a ridge probe."""
    y = np.asarray(y, dtype=np.float64)
    n = len(y)
    if n < 10 or np.ptp(y) == 0:
        return None
    rng = np.random.default_rng(seed)
    n_folds = min(n_folds, n)
    sse = sst = 0.0
    for _ in range(repeats):
        perm = rng.permutation(n)
        for f in range(n_folds):
            test = perm[f::n_folds]
            train = np.setdiff1d(perm, test)
            xtr, xte = _design(features, train, test)
            pred = _ridge_fit_predict(xtr, y[train], xte)
            sse += ((y[test] - pred) ** 2).sum()
            sst += ((y[test] - y[train].mean()) ** 2).sum()
    return float(1 - sse / sst)


def probe(features, y, n_perm=200, seed=0):
    """R^2 of the probe and how often shuffled targets do at least as well."""
    r2 = cv_r2(features, y, seed=seed)
    if r2 is None:
        return None
    rng = np.random.default_rng(seed + 1)
    y = np.asarray(y, dtype=np.float64)
    null = np.array([cv_r2(features, rng.permutation(y), repeats=1, seed=seed) for _ in range(n_perm)])
    return {"cv_r2": r2, "null_r2_p95": float(np.quantile(null, 0.95)),
            "p_value": float((1 + (null >= r2).sum()) / (1 + n_perm)), "n": int(len(y))}


def feature_sets(rows, gv):
    """Feature sets for the prompts in ``rows`` (dicts from DatasetSim.prompt_features).

    gv: {sample_id: vector} or None.
    """
    col = lambda name: np.array([float(r[name]) if r.get(name) is not None else np.nan for r in rows])
    shape = np.column_stack([col("text_len"), col("n_img")])
    sets = {"prompt shape (text length, image tokens)": {"low": shape}}
    stats = np.column_stack([col("entropy"), col("edge_density"),
                             np.log(np.clip(col("width") * col("height"), 1, None)),
                             np.log(np.clip(col("width") / np.clip(col("height"), 1, None), 1e-6, None))])
    if not np.isnan(stats).any():
        sets["image statistics (entropy, edges, size, aspect)"] = {"low": stats}
    if gv and all(r["sample_id"] in gv for r in rows):
        g = np.stack([gv[r["sample_id"]] for r in rows]).astype(np.float64)
        g = g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-9)
        sets[f"global visual feature g_v ({GV_COMPONENTS} principal components)"] = {"high": g}
        sets["g_v + prompt shape"] = {"low": shape, "high": g}
    return sets


def run_probes(rows, gv, targets=("accepted_per_cycle_default", "oracle_mean_depth"), n_perm=200):
    """{target: {feature set: probe result}} for one dataset."""
    out = {}
    sets = feature_sets(rows, gv)
    for target in targets:
        if any(r.get(target) is None for r in rows):
            continue
        y = np.array([r[target] for r in rows], dtype=np.float64)
        out[target] = {name: probe(features, y, n_perm) for name, features in sets.items()}
    return out
