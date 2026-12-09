"""tests/dvlm/test_labels.py: contraction labels equal the oracle commit sets (unit-aligned with the
features); safe labels; the O1 rule on one state (safe set, forced commit, mask-id handling); the DAgger
relabel uses only y* and the state (independent of the logged commits, equal to an independent O1
transcription); oracle-arm selection; the npz round trip through features.load_trajectory. CPU only,
synthetic trajectories (tests/dvlm/analysis_common.py), no model. Plain script: PASS/FAIL lines, exit 1
on failure.

Run from the repository root:
    CUDA_VISIBLE_DEVICES="" vispec_data/dvlm/venv/bin/python tests/dvlm/test_labels.py
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import tempfile  # noqa: E402

import numpy as np  # noqa: E402

from tests.dvlm import analysis_common as common  # noqa: E402
from vispec.dvlm import features as F  # noqa: E402
from vispec.dvlm import labels as LB  # noqa: E402

MASK, VOCAB, EOS = 63, 64, 1


def _o1_reference(masked_t, x0_t, p_t, ystar, stop, block_end, mask_id):
    """Independent transcription of PREREG section 4.3 O1 (python loops); (None, False) where O1 is
    undefined (no masked position before the stop has a y* token: all lie beyond y*'s EOS; FIX-1)."""
    L = len(masked_t)
    M = [i for i in range(L) if masked_t[i] and i < stop and i < block_end]
    S = [i for i in M if ystar[i] != mask_id and x0_t[i] == ystar[i]]
    commit = np.zeros(L, dtype=bool)
    if S:
        commit[S] = True
        return commit, False
    if not any(ystar[i] != mask_id for i in M):
        return None, False
    best, best_p = None, -1.0
    for i in M:
        if ystar[i] == mask_id or not np.isfinite(p_t[i]):
            continue
        if p_t[i] > best_p:
            best, best_p = i, float(p_t[i])
    commit[best] = True
    return commit, True


def test_contraction_labels_equal_oracle_sets():
    for seed in range(4):
        tr = common.synth_trajectory(L=24, seed=seed, mask_id=MASK, vocab=VOCAB, eos_id=EOS, policy="o1")
        y, keep = LB.contraction_labels(tr)
        steps, idx = F.eligible_units(tr)
        assert len(y) == len(steps) == len(keep)
        # unit-wise equality with the logged commit sets, and every commit is covered by a unit
        assert (y == tr["commit"][steps, idx]).all()
        assert int(y.sum()) == int(tr["commit"].sum()), "every commit is an eligible unit"
        assert keep.all()
        # forced commits are positive under the literal reading and dropped with include_forced=False
        y2, keep2 = LB.contraction_labels(tr, include_forced=False)
        assert (y2 == y).all() and int((~keep2).sum()) == int(tr["forced"].sum())
        if tr["forced"].any():
            assert y[~keep2].all()
    # a trajectory whose commits follow a random policy: labels are whatever was committed
    tr = common.synth_trajectory(L=16, seed=9, mask_id=MASK, vocab=VOCAB, eos_id=EOS, policy="random")
    y, _ = LB.contraction_labels(tr)
    steps, idx = F.eligible_units(tr)
    assert int(y.sum()) == int(tr["commit"].sum()) and (y == tr["commit"][steps, idx]).all()


def test_safe_labels():
    tr = common.synth_trajectory(L=24, seed=5, mask_id=MASK, vocab=VOCAB, eos_id=EOS, policy="o1")
    ystar = tr["ystar"]
    y = LB.safe_labels(tr, ystar, mask_id=MASK)
    steps, idx = F.eligible_units(tr)
    ref = np.array([ystar[i] != MASK and tr["x0"][t, i] == ystar[i] for t, i in zip(steps, idx)])
    assert (y == ref).all()
    # on an O1 trajectory the safe label implies the contraction label (safe set is committed), not vice versa
    c, _ = LB.contraction_labels(tr)
    assert (c | ~y).all()


def test_o1_select_single_state():
    L = 8
    ystar = np.array([5, 6, 7, EOS, MASK, MASK, MASK, MASK])
    masked = np.array([False, True, True, True, True, True, True, True])
    x0 = np.array([5, 9, 7, 2, 4, 4, 4, 4])
    p = np.array([np.nan, 0.1, 0.9, 0.3, np.nan, np.nan, np.nan, np.nan], dtype=np.float32)
    commit, forced = LB.o1_select(masked, x0, p, ystar, L, L, mask_id=MASK)
    assert not forced and commit.tolist() == [False, False, True, False, False, False, False, False]
    # positions whose y* is the mask id are never safe even if x0 happens to equal the mask id
    x0b = x0.copy()
    x0b[4:] = MASK
    commit, forced = LB.o1_select(masked, x0b, p, ystar, L, L, mask_id=MASK)
    assert commit.tolist() == [False, False, True, False, False, False, False, False]
    # no safe position -> the largest p(y*) among masked positions before the stop, forced
    x0c = np.array([5, 9, 8, 2, 4, 4, 4, 4])
    commit, forced = LB.o1_select(masked, x0c, p, ystar, L, L, mask_id=MASK)
    assert forced and commit.tolist() == [False, False, True, False, False, False, False, False]
    # the stop position excludes positions at or after it
    commit, forced = LB.o1_select(masked, x0c, p, ystar, 2, L, mask_id=MASK)
    assert forced and commit.tolist() == [False, True, False, False, False, False, False, False]
    # forced case without p_ystar raises; a safe case does not need it
    try:
        LB.o1_select(masked, x0c, None, ystar, L, L, mask_id=MASK)
    except ValueError:
        pass
    else:
        raise AssertionError("forced commit without p_ystar must raise")
    commit, forced = LB.o1_select(masked, x0, None, ystar, L, L, mask_id=MASK)
    assert not forced and commit[2]
    # the safe set helper agrees
    assert (LB.safe_set(masked, x0, ystar, L, L, mask_id=MASK) == commit).all()


def test_dagger_relabel_uses_only_ystar_and_state():
    for seed in range(5):
        tr = common.synth_trajectory(L=20, seed=100 + seed, mask_id=MASK, vocab=VOCAB, eos_id=EOS, policy="random")
        ystar = tr["ystar"]
        y, keep, st = LB.dagger_relabel(tr, ystar, mask_id=MASK)
        n_forced = st["n_forced"]
        steps, idx = F.eligible_units(tr)
        # (a) equals an independent O1 transcription on every visited state (undefined states: no label)
        ref = np.zeros(len(steps), dtype=bool)
        ref_keep = np.ones(len(steps), dtype=bool)
        forced_ref = 0
        for t in range(tr["masked"].shape[0]):
            c, f = _o1_reference(tr["masked"][t], tr["x0"][t], tr["p_ystar"][t], ystar, tr["stop_position"][t],
                                 tr["block_end"][t], MASK)
            sel = steps == t
            if c is None:
                ref_keep[sel] = False
                continue
            ref[sel] = c[idx[sel]]
            forced_ref += int(f)
        assert (y == ref).all() and (keep == ref_keep).all() and n_forced == forced_ref
        assert st["n_undefined_units"] == int((~keep).sum()) and st["n_states"] == len(np.unique(steps))
        # (b) independent of the logged commit sets and of the hidden projection
        tr2 = dict(tr)
        rng = np.random.default_rng(seed)
        tr2["commit"] = rng.random(tr["commit"].shape) < 0.5
        tr2["hidden64"] = rng.standard_normal(tr["hidden64"].shape).astype(np.float32)
        tr2["forced"] = np.zeros_like(tr["forced"])
        y2, keep2, st2 = LB.dagger_relabel(tr2, ystar, mask_id=MASK)
        assert (y2 == y).all() and (keep2 == keep).all() and st2 == st
        # (c) changing y* changes the labels (the relabel does read y*)
        y3, _, _ = LB.dagger_relabel(tr, np.where(ystar != MASK, (ystar + 1) % (VOCAB - 1), MASK), mask_id=MASK)
        assert not (y3 == y).all()
        # (d) exactly one positive per forced state, and positives are a subset of the safe labels otherwise
        safe = LB.safe_labels(tr, ystar, mask_id=MASK)
        for t in range(tr["masked"].shape[0]):
            sel = steps == t
            if not keep[sel].all():
                assert not keep[sel].any() and not y[sel].any()  # undefined state: no label at all
            elif safe[sel].any():
                assert (y[sel] == safe[sel]).all()
            else:
                assert int(y[sel].sum()) == 1
    # a trajectory without p_ystar relabels fine while every state has a safe position
    tr = common.synth_trajectory(L=16, seed=7, mask_id=MASK, vocab=VOCAB, eos_id=EOS, policy="o1")
    tr_no_p = {k: v for k, v in tr.items() if k != "p_ystar"}
    y, keep, st = LB.dagger_relabel(tr_no_p, tr["ystar"], mask_id=MASK) if not tr["forced"].any() else (None, None, None)
    if y is not None:
        c, _ = LB.contraction_labels(tr)
        assert (y == c).all() and keep.all() and st["n_forced"] == 0, "on an O1 trajectory the relabel reproduces the O1 commits"


def _beyond_support_trajectory():
    """A deployed left-to-right run that writes a non-EOS token at y*'s EOS position (2) and goes on: from
    step 3 on, every masked position before ITS stop lies beyond y*'s support (review defect 1)."""
    L = 8
    ystar = np.array([5, 6, EOS, MASK, MASK, MASK, MASK, MASK])
    T = L
    tr = {k: np.zeros((T, L), dtype=bool) for k in ("masked", "commit", "forced")}
    tr["x0"] = np.zeros((T, L), dtype=np.int64)
    for k in ("conf", "entropy", "margin", "p_ystar"):
        tr[k] = np.full((T, L), np.nan, dtype=np.float32)
    tokens = np.full(L, MASK, dtype=np.int64)
    for t in range(T):
        masked = tokens == MASK
        tr["masked"][t] = masked
        x0 = tokens.copy()
        x0[masked] = 9
        x0[0], x0[1] = (5 if masked[0] else x0[0]), (6 if masked[1] else x0[1])
        if masked[2]:
            x0[2] = 7  # the deployed argmax at y*'s EOS position is not EOS
        tr["x0"][t] = x0
        tr["conf"][t, masked] = 0.5
        tr["entropy"][t, masked] = 1.0
        tr["margin"][t, masked] = 0.1
        tr["p_ystar"][t, masked & (ystar != MASK)] = 0.25  # run.p_ystar_torch: NaN where y* is the mask id
        tr["commit"][t, t] = True
        tokens[t] = x0[t]
    tr["stop_position"] = np.full(T, L, dtype=np.int64)
    tr["block_end"] = np.full(T, L, dtype=np.int64)
    tr["tokens"] = tokens
    return tr, ystar


def test_o1_undefined_beyond_ystar_support():
    """Review defect 1: O1 is undefined where every masked position before the deployed stop lies beyond y*'s
    EOS; o1_select returns no label there and dagger_relabel drops (and counts) those units instead of raising."""
    L = 8
    ystar = np.array([5, 6, EOS] + [MASK] * 5)
    masked = np.array([False, False, False, True, True, True, True, True])
    x0 = np.array([5, 6, 7, 9, 9, 9, 9, 9])
    commit, forced = LB.o1_select(masked, x0, np.full(L, np.nan), ystar, L, L, mask_id=MASK)  # the review's minimal state
    assert commit is None and forced is False
    commit, forced = LB.o1_select(masked, x0, None, ystar, L, L, mask_id=MASK)  # no p_ystar needed to know it
    assert commit is None
    # a support position still masked but no finite p_ystar there: a logging error, still raises
    masked2 = masked.copy()
    masked2[1] = True
    try:
        LB.o1_select(masked2, np.array([5, 8, 7, 9, 9, 9, 9, 9]), np.full(L, np.nan), ystar, L, L, mask_id=MASK)
    except ValueError:
        pass
    else:
        raise AssertionError("a masked support position without p_ystar must raise")
    tr, ys = _beyond_support_trajectory()
    y, keep, st = LB.dagger_relabel(tr, ys, mask_id=MASK)
    steps, idx = F.eligible_units(tr)
    assert st["n_states"] == 8 and st["n_undefined_states"] == 5 and st["n_undefined_units"] == 5 + 4 + 3 + 2 + 1, st
    assert (keep == (steps < 3)).all() and not y[~keep].any()
    # the defined states keep their O1 labels: step 0 safe {0, 1}; step 1 safe {1}; step 2 forced {2}
    assert y[steps == 0].tolist() == [True, True] + [False] * 6 and st["n_forced"] == 1
    assert y[(steps == 2)].tolist() == [True] + [False] * 5
    # train_clf.build_dataset drops the undefined units and counts them
    from vispec.dvlm import train_clf as TC

    vc = F.vocab_classes(None, EOS, vocab_size=VOCAB, mask_id=MASK)
    ds = TC.build_dataset([({"sample_id": "s", "group": "g"}, tr, ys)], vc, label="dagger", mask_id=MASK)
    assert len(ds["y"]) == int(keep.sum()) and ds["n_undefined_states"] == 5 and ds["n_undefined_units"] == 15
    # random synthetic deployments: never raises; the undefined case occurs and is always a whole state
    n_undef = 0
    for seed in range(200):
        trr = common.synth_trajectory(L=12, seed=1000 + seed, mask_id=MASK, vocab=VOCAB, eos_id=EOS, policy="random")
        yy, kk, ss = LB.dagger_relabel(trr, trr["ystar"], mask_id=MASK)
        n_undef += ss["n_undefined_states"]
        stp, _ = F.eligible_units(trr)
        for t in np.unique(stp[~kk]):
            assert not kk[stp == t].any()
    assert n_undef > 0, "no random deployment left y*'s support; the case is not exercised"
    print(f"  undefined O1 states dropped: 5/8 on the constructed run, {n_undef} over 200 random deployments")


def test_oracle_arm_and_commits_per_step():
    assert LB.oracle_arm_for("12797", ["12797", "1"]) == "o1plus" and LB.oracle_arm_for(5, {"6"}) == "o1"
    tr = common.synth_trajectory(L=16, seed=2, mask_id=MASK, vocab=VOCAB, eos_id=EOS, policy="random")
    assert abs(LB.commits_per_step(tr) - tr["commit"].sum(1).mean()) < 1e-12
    assert (LB.ystar_of(tr) == tr["tokens"]).all()
    assert LB.MASK_ID == 126336


def test_npz_round_trip_and_validation():
    tr = common.synth_trajectory(L=24, seed=11, mask_id=MASK, vocab=VOCAB, eos_id=EOS, policy="o1")
    with tempfile.TemporaryDirectory() as d:
        path = common.write_trajectory(os.path.join(d, "t.npz"), tr)
        loaded = F.load_trajectory(path)
        y_a, _ = LB.contraction_labels(tr)
        y_b, _ = LB.contraction_labels(loaded)
        assert (y_a == y_b).all() and loaded["T"] == tr["masked"].shape[0] and loaded["L"] == 24
        r_a, _, _ = LB.dagger_relabel(tr, tr["ystar"], mask_id=MASK)
        r_b, _, _ = LB.dagger_relabel(loaded, tr["ystar"], mask_id=MASK)
        assert (r_a == r_b).all()
        # a commit outside M_t is rejected by the loader
        bad = dict(tr)
        bad["commit"] = tr["commit"].copy()
        t_last = tr["masked"].shape[0] - 1
        bad["commit"][t_last, int(np.flatnonzero(~tr["masked"][t_last])[0])] = True
        common.write_trajectory(os.path.join(d, "bad.npz"), bad)
        try:
            F.load_trajectory(os.path.join(d, "bad.npz"))
        except ValueError:
            pass
        else:
            raise AssertionError("a commit outside M_t must be rejected")
        # a missing required array is rejected
        np.savez_compressed(os.path.join(d, "missing.npz"), masked=tr["masked"])
        try:
            F.load_trajectory(os.path.join(d, "missing.npz"))
        except KeyError:
            pass
        else:
            raise AssertionError("missing arrays must be rejected")
    import ast

    for mod in (F, LB):
        with open(mod.__file__) as f:
            tree = ast.parse(f.read(), mod.__file__)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                assert not any(n.split(".")[0] == "setproctitle" for n in names), f"{mod.__name__} imports setproctitle"


TESTS = [
    ("labels.contraction_labels_equal_oracle_sets", test_contraction_labels_equal_oracle_sets),
    ("labels.safe_labels", test_safe_labels),
    ("labels.o1_select_single_state", test_o1_select_single_state),
    ("labels.dagger_relabel_uses_only_ystar_and_state", test_dagger_relabel_uses_only_ystar_and_state),
    ("labels.o1_undefined_beyond_ystar_support", test_o1_undefined_beyond_ystar_support),
    ("labels.oracle_arm_and_commits_per_step", test_oracle_arm_and_commits_per_step),
    ("labels.npz_round_trip_and_validation", test_npz_round_trip_and_validation),
]

if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(common.run_tests(TESTS, sys.argv[1:]))
