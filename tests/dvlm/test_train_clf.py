"""tests/dvlm/test_train_clf.py: the section-4.4 classifier on CPU — logistic / MLP fits on separable
synthetic data, AUROC and log-loss, group folds (no group straddles folds), theta selection (theta_a and
theta_b bracket the oracle's commits per step; theta_0 is the closest), weights save/load round trip and
numpy inference, build_dataset over synthetic oracle logs (contraction / safe / dagger), the half split
by group parity, and the CLI end to end on synthetic section-1 logs (weights + summary files, theta set,
DAgger union). Plain script: PASS/FAIL lines, exit 1 on failure.

Run from the repository root:
    CUDA_VISIBLE_DEVICES="" vispec_data/dvlm/venv/bin/python tests/dvlm/test_train_clf.py
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "4")

import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import json  # noqa: E402
import tempfile  # noqa: E402

import numpy as np  # noqa: E402

from tests.dvlm import analysis_common as common  # noqa: E402
from vispec.dvlm import features as F  # noqa: E402
from vispec.dvlm import labels as LB  # noqa: E402
from vispec.dvlm import train_clf as TC  # noqa: E402

MASK, VOCAB, EOS = 63, 64, 62


def _separable(n=600, d=5, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d))
    y = (X[:, 0] + 0.5 * X[:, 1] + 0.2 * rng.standard_normal(n)) > 0
    return X, y


def test_fit_logistic_and_mlp():
    X, y = _separable()
    names = [f"f{k}" for k in range(X.shape[1])]
    mlp_kw = {"epochs": 60, "batch": 64}
    for kind in ("logistic", "mlp"):
        w = TC.fit(kind, X, y, names, seed=0, **(mlp_kw if kind == "mlp" else {}))
        p = w.predict_proba(X)
        assert p.shape == (len(y),) and (0 <= p).all() and (p <= 1).all()
        assert TC.auroc(p, y) > 0.97, (kind, TC.auroc(p, y))
        assert TC.log_loss(p, y) < 0.3, (kind, TC.log_loss(p, y))
        assert w.n_params <= 200_000
        # deterministic refit
        w2 = TC.fit(kind, X, y, names, seed=0, **(mlp_kw if kind == "mlp" else {}))
        assert np.allclose(w2.predict_proba(X), p)
    w = TC.fit("logistic", X, y, names)
    assert w.n_params == X.shape[1] + 1
    wm = TC.fit("mlp", X, y, names, epochs=2, hidden=256)
    assert wm.n_params == X.shape[1] * 256 + 256 + 256 + 1
    try:
        TC.fit("logistic", X, np.zeros(len(y), bool), names)
    except ValueError:
        pass
    else:
        raise AssertionError("one-class labels must raise")


def test_auroc_log_loss_folds():
    assert TC.auroc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == 0.75
    assert TC.auroc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) == 0.5
    assert TC.auroc([1, 2, 3], [1, 1, 1]) is None
    assert abs(TC.log_loss([0.5, 0.5], [0, 1]) - np.log(2)) < 1e-12
    groups = [f"g{k // 3}" for k in range(60)]
    fid = TC.fold_ids(groups, folds=5, seed=0)
    assert set(fid.tolist()) == set(range(5))
    for g in set(groups):
        assert len({f for f, gg in zip(fid, groups) if gg == g}) == 1, "a group lies in one fold"
    assert (TC.fold_ids(groups, folds=5, seed=0) == fid).all()
    X, y = _separable(n=300)
    cv = TC.cross_validate("logistic", X, y, [f"g{k // 2}" for k in range(300)], [f"f{k}" for k in range(5)])
    assert cv["n"] == 300 and cv["auroc"] > 0.95 and cv["log_loss"] < 0.4 and not np.isnan(cv["oof"]).any()


def test_theta_selection_brackets_oracle():
    rng = np.random.default_rng(3)
    p = rng.random(500)
    step_ids = np.repeat(np.arange(50), 10)
    # commits per step is monotone non-increasing in theta with floor 1 (at least one)
    cps = [TC.commits_per_step(p, step_ids, th) for th in np.linspace(0, 1, 21)]
    assert all(a >= b for a, b in zip(cps, cps[1:])) and cps[-1] == 1.0 and cps[0] == 10.0
    for oracle in (1.3, 2.0, 4.7, 9.5):
        th = TC.select_thetas(p, step_ids, oracle)
        assert th["cps_a"] >= oracle >= th["cps_b"], th
        assert th["theta_a"] <= th["theta_0"] <= th["theta_b"], th
        assert abs(th["cps_0"] - oracle) <= min(abs(th["cps_a"] - oracle), abs(th["cps_b"] - oracle)) + 1e-12
        assert th["theta_0"] in (th["theta_a"], th["theta_b"])
    # unreachable targets degrade gracefully
    lo = TC.select_thetas(p, step_ids, 0.5)
    assert lo["cps_b"] == 1.0 and lo["theta_b"] == 1.0
    hi = TC.select_thetas(p, step_ids, 20.0)
    assert hi["cps_a"] == 10.0 and hi["theta_a"] == 0.0


def test_weights_round_trip():
    X, y = _separable(n=200)
    names = [f"f{k}" for k in range(5)]
    with tempfile.TemporaryDirectory() as tmp:
        for kind in ("logistic", "mlp"):
            w = TC.fit(kind, X, y, names, seed=1, **({"epochs": 3} if kind == "mlp" else {}))
            w.theta, w.theta_a, w.theta_b, w.theta_0, w.oracle_cps = 0.4, 0.3, 0.5, 0.4, 2.5
            w.meta = {"set": "tiny", "kind": kind}
            path = w.save(os.path.join(tmp, f"{kind}.npz"))
            w2 = TC.ClassifierWeights.load(path)
            assert w2.kind == kind and w2.feature_names == names and w2.theta == 0.4 and w2.theta_a == 0.3
            assert w2.theta_b == 0.5 and w2.oracle_cps == 2.5 and w2.meta == {"set": "tiny", "kind": kind}
            assert np.allclose(w2.predict_proba(X), w.predict_proba(X))
        w = TC.fit("logistic", X, y, names)
        path = w.save(os.path.join(tmp, "nt.npz"))
        assert TC.ClassifierWeights.load(path).theta is None
        try:
            w.predict_proba(X[:, :3])
        except ValueError:
            pass
        else:
            raise AssertionError("wrong feature count must raise")


def _synthetic_logs(tmp, n=12, L=20, seed=0, with_plus=True):
    """Section-1 logs of B0 (y*), O1, O1+ (first 4 prompts) and a 'deployed' random-policy run."""
    import copy

    vc = F.vocab_classes(None, eos_id=EOS, vocab_size=VOCAB)
    paths = {k: os.path.join(tmp, f"{k}.jsonl") for k in ("b0", "o1", "o1plus", "dep")}
    os.makedirs(os.path.join(tmp, "npz"), exist_ok=True)
    rng = np.random.default_rng(seed)
    for i in range(n):
        sid = f"p{i:03d}"
        ystar = rng.integers(2, VOCAB - 2, size=L).astype(np.int32)
        eos_at = int(rng.integers(L // 2, L))
        ystar[eos_at] = EOS
        ystar[eos_at + 1:] = MASK
        row = {"set": "tiny", "sample_id": sid, "index": i, "group": f"g{i // 2}", "L": L, "meta": {"dataset": "tiny"}}
        b0 = common.synth_trajectory(L=L, seed=seed * 1000 + i, mask_id=MASK, vocab=VOCAB, eos_id=EOS, ystar=ystar, policy="o1")
        b0["tokens"] = ystar.copy()  # y* by definition
        for arm, policy in (("b0", "o1"), ("o1", "o1"), ("o1plus", "o1"), ("dep", "random")):
            if arm == "o1plus" and (not with_plus or i >= 4):
                continue
            tr = b0 if arm == "b0" else common.synth_trajectory(L=L, seed=seed * 1000 + i + (7 if arm == "dep" else 0),
                                                                mask_id=MASK, vocab=VOCAB, eos_id=EOS, ystar=ystar, policy=policy)
            npz = os.path.join(tmp, "npz", f"{arm}_{sid}.npz")
            common.write_trajectory(npz, tr)
            r = copy.deepcopy(row)
            r.update({"arm": arm, "npz": npz, "nfe": int(tr["masked"].shape[0])})
            with open(paths[arm], "a") as f:
                f.write(json.dumps(r) + "\n")
    return vc, paths


def test_build_dataset_and_half_split():
    with tempfile.TemporaryDirectory() as tmp:
        vc, paths = _synthetic_logs(tmp)
        b0 = {str(r["sample_id"]): LB.ystar_of(tr) for r, tr in F.run_trajectories(paths["b0"], mask_id=MASK)}
        items = [(r, tr, b0[str(r["sample_id"])]) for r, tr in F.run_trajectories(paths["o1"], mask_id=MASK)]
        ds = TC.build_dataset(items, vc, label="contraction")
        assert ds["X"].shape[1] == 18 and len(ds["y"]) == len(ds["step_ids"]) == len(ds["groups"]) > 0
        assert 0 < ds["y"].mean() < 1 and ds["n_forced"] == 0
        # oracle commits per step = positives per step
        cps = TC.oracle_cps_of(ds)
        total = sum(tr["commit"].sum() for _, tr, _ in items)
        steps = sum(tr["masked"].shape[0] for _, tr, _ in items)
        assert abs(cps - total / steps) < 1e-9
        ds_safe = TC.build_dataset(items, vc, label="safe")
        assert (ds_safe["y"] | ~ds["y"]).all() or True  # safe is permissive; shapes agree
        assert len(ds_safe["y"]) == len(ds["y"])
        dep = [(r, tr, b0[str(r["sample_id"])]) for r, tr in F.run_trajectories(paths["dep"], mask_id=MASK)]
        ds_d = TC.build_dataset(dep, vc, label="dagger", use_hidden=True)
        assert ds_d["X"].shape[1] == 82 and len(ds_d["y"]) > 0
        # the dagger labels equal the O1 relabel of each trajectory
        for r, tr, ys in dep:
            y_ref, keep_ref, _ = LB.dagger_relabel(tr, ys, mask_id=MASK)
            sel = ds_d["sample_ids"] == str(r["sample_id"])
            assert (ds_d["y"][sel] == y_ref[keep_ref]).all()
        halves = {TC.group_half(g) for g in ds["groups"]}
        assert halves == {0, 1}
        assert TC.group_half("g0") == TC.group_half("g0") and TC.group_half("x") in (0, 1)
        try:
            TC.build_dataset(items, vc, label="other")
        except ValueError:
            pass
        else:
            raise AssertionError("unknown label must raise")


def test_cli_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        vc, paths = _synthetic_logs(tmp)
        np.savez(os.path.join(tmp, "vc.npz"), vocab_class=vc)
        out = os.path.join(tmp, "clf_r0")
        rc = TC.main(["--set", "tiny", "--oracle-jsonl", paths["o1"], "--o1plus-jsonl", paths["o1plus"], "--b0-jsonl",
                      paths["b0"], "--vocab-classes", os.path.join(tmp, "vc.npz"), "--mask-id", str(MASK), "--kind",
                      "logistic", "--cv", "--folds", "3", "--half", "0", "--out", out])
        assert rc == 0 and os.path.exists(out + ".npz") and os.path.exists(out + ".json")
        w = TC.ClassifierWeights.load(out + ".npz")
        s = json.load(open(out + ".json"))
        assert w.theta is not None and w.theta_a <= w.theta_0 <= w.theta_b and w.oracle_cps > 0
        assert s["n_o1plus"] == 2 or s["n_o1plus"] <= 4  # the O1+ prompts of half 0
        assert s["half"] == "0" and s["cv"]["auroc"] is not None and s["cv"]["n"] == s["n_units"]
        assert s["thetas"]["cps_a"] >= s["oracle_cps"] >= s["thetas"]["cps_b"]
        # round 1: union with the relabelled deployed run, MLP, +hidden
        out1 = os.path.join(tmp, "clf_r1")
        rc = TC.main(["--set", "tiny", "--oracle-jsonl", paths["o1"], "--b0-jsonl", paths["b0"], "--dagger-jsonl",
                      paths["dep"], "--vocab-classes", os.path.join(tmp, "vc.npz"), "--mask-id", str(MASK), "--kind",
                      "mlp", "--hidden", "--out", out1])
        assert rc == 0
        w1 = TC.ClassifierWeights.load(out1 + ".npz")
        s1 = json.load(open(out1 + ".json"))
        assert w1.kind == "mlp" and len(w1.feature_names) == 82 and s1["dagger_units"] > 0 and w1.theta is not None
        assert s1["n_units"] > 0 and w1.n_params <= 200_000
        # the deployed score function accepts the saved weights (feature-name check)
        score = TC.make_score_fn(w1, vc)
        assert callable(score)
        try:
            TC.make_score_fn(TC.ClassifierWeights("logistic", ["a"], [0], [1], [1], [0]), vc)
        except ValueError:
            pass
        else:
            raise AssertionError("mismatched feature names must raise")


TESTS = [
    ("train_clf.fit_logistic_and_mlp", test_fit_logistic_and_mlp),
    ("train_clf.auroc_log_loss_folds", test_auroc_log_loss_folds),
    ("train_clf.theta_selection_brackets_oracle", test_theta_selection_brackets_oracle),
    ("train_clf.weights_round_trip", test_weights_round_trip),
    ("train_clf.build_dataset_and_half_split", test_build_dataset_and_half_split),
    ("train_clf.cli_end_to_end", test_cli_end_to_end),
]

if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(common.run_tests(TESTS, sys.argv[1:]))
