"""tests/dvlm/test_features.py: per-(step, position) features on hand-made states (every scalar of
section 4.4 checked by value), the token-class map, the trajectory/unit alignment, the conversion of
decode.py's per-step log layout (tiny model, CORE's decode loop) into the section-1 trajectory, and the
online score function (train_clf.make_score_fn) reproducing the offline features on the same states.
CPU only. Plain script: PASS/FAIL lines, exit 1 on failure.

Run from the repository root:
    CUDA_VISIBLE_DEVICES="" vispec_data/dvlm/venv/bin/python tests/dvlm/test_features.py
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import json  # noqa: E402
import tempfile  # noqa: E402

import numpy as np  # noqa: E402

from tests.dvlm import analysis_common as common  # noqa: E402
from vispec.dvlm import features as F  # noqa: E402

MASK, VOCAB, EOS = 63, 64, 62


def test_state_features_by_value():
    L = 10
    masked = np.array([False, True, True, False, True, True, True, True, True, True])
    x0 = np.array([5, 7, 12, 9, 3, 4, EOS, 2, 2, 2])
    conf = np.full(L, np.nan)
    conf[[1, 2, 4, 5, 6, 7]] = [0.9, 0.5, 0.7, 0.1, 0.95, 0.3]  # positions 8, 9 are after the stop
    entropy = np.full(L, np.nan)
    entropy[[1, 2, 4, 5, 6, 7]] = [0.1, 1.0, 0.5, 2.0, 0.05, 1.5]
    margin = np.full(L, np.nan)
    margin[[1, 2, 4, 5, 6, 7]] = [0.8, 0.2, 0.6, 0.05, 0.9, 0.1]
    vc = np.zeros(VOCAB, dtype=np.int8)
    vc[12] = F.TOKEN_DIGIT
    vc[3] = F.TOKEN_PUNCT
    vc[EOS] = F.TOKEN_EOS
    stop = 8
    idx, X = F.state_features(masked, x0, conf, entropy, margin, step=3, L=L, stop_position=stop, block_end=L,
                              vocab_class=vc)
    assert idx.tolist() == [1, 2, 4, 5, 6, 7] and X.shape == (6, len(F.FEATURE_NAMES))
    col = {n: k for k, n in enumerate(F.FEATURE_NAMES)}
    f = lambda name: X[:, col[name]].tolist()  # noqa: E731
    assert np.allclose(f("conf"), [0.9, 0.5, 0.7, 0.1, 0.95, 0.3])
    assert np.allclose(f("log_conf"), np.log([0.9, 0.5, 0.7, 0.1, 0.95, 0.3]), atol=1e-6)
    assert np.allclose(f("entropy"), [0.1, 1.0, 0.5, 2.0, 0.05, 1.5]) and np.allclose(f("margin"), [0.8, 0.2, 0.6, 0.05, 0.9, 0.1])
    assert f("rank") == [1, 3, 2, 5, 0, 4]
    assert f("n_masked") == [6] * 6 and np.allclose(f("step_frac"), [0.3] * 6)
    assert np.allclose(f("pos_frac"), [0.1, 0.2, 0.4, 0.5, 0.6, 0.7])
    assert f("offset_left") == [0, 1, 3, 4, 5, 6]
    assert f("left_committed") == [1, 0, 1, 0, 0, 0], f("left_committed")
    assert f("right_committed") == [0, 1, 0, 0, 0, 0], f("right_committed")
    assert f("dist_committed") == [1, 1, 1, 2, 3, 3], f("dist_committed")
    assert np.allclose(f("frac_committed"), [0.2] * 6)
    assert f("tok_digit") == [0, 1, 0, 0, 0, 0] and f("tok_punct") == [0, 0, 1, 0, 0, 0] and f("tok_eos") == [0, 0, 0, 0, 1, 0]
    assert np.allclose(f("step_max_conf"), [0.95] * 6) and np.allclose(f("step_mean_conf"), [np.mean([0.9, 0.5, 0.7, 0.1, 0.95, 0.3])] * 6)
    # boundaries: position 0 counts the prompt as committed, L-1 the window end
    m2 = np.ones(L, dtype=bool)
    c2 = np.full(L, 0.5)
    idx2, X2 = F.state_features(m2, np.zeros(L, int), c2, c2, c2, 0, L, L, L, vc)
    assert X2[0, col["left_committed"]] == 1 and X2[-1, col["right_committed"]] == 1
    assert X2[:, col["dist_committed"]].tolist() == [1, 2, 3, 4, 5, 5, 4, 3, 2, 1]
    assert X2[:, col["rank"]].tolist() == list(range(L)), "ties keep the position order (stable sort)"
    # hidden / attn variants and the empty state
    h = np.zeros((L, 64), dtype=np.float32)
    h[1, 0] = 2.0
    idx3, X3 = F.state_features(masked, x0, conf, entropy, margin, 3, L, stop, L, vc, hidden64=h, use_hidden=True)
    assert X3.shape == (6, 18 + 64) and X3[0, 18] == 2.0 and F.feature_names(True)[18] == "h00"
    idx4, X4 = F.state_features(masked, x0, conf, entropy, margin, 3, L, stop, L, vc, attn=np.full(L, 0.25), use_attn=True)
    assert X4.shape == (6, 19) and np.allclose(X4[:, 18], 0.25) and F.feature_names(False, True)[-1] == "attn"
    idx5, X5 = F.state_features(np.zeros(L, bool), x0, conf, entropy, margin, 3, L, stop, L, vc)
    assert len(idx5) == 0 and X5.shape == (0, 18)
    try:
        F.state_features(masked, x0, conf, entropy, margin, 3, L, stop, L, vc, use_hidden=True)
    except ValueError:
        pass
    else:
        raise AssertionError("use_hidden without a projection must raise")


def test_vocab_classes():
    class Tok:
        def __init__(self):
            self.table = {0: "the", 1: " 12", 2: "!", 3: " ...", 4: " a1", 5: "", 6: " 7"}

        def decode(self, ids, skip_special_tokens=False):
            return self.table.get(ids[0], "")

        def __len__(self):
            return 8

    vc = F.vocab_classes(Tok(), eos_id=7)
    assert vc.tolist() == [F.TOKEN_OTHER, F.TOKEN_DIGIT, F.TOKEN_PUNCT, F.TOKEN_PUNCT, F.TOKEN_OTHER, F.TOKEN_OTHER,
                           F.TOKEN_DIGIT, F.TOKEN_EOS], vc.tolist()
    vc2 = F.vocab_classes(None, eos_id=EOS, vocab_size=VOCAB)
    assert vc2.shape == (VOCAB,) and vc2[EOS] == F.TOKEN_EOS and (vc2 != 0).sum() == 1


def test_trajectory_features_alignment():
    tr = common.synth_trajectory(L=20, seed=4, mask_id=MASK, vocab=VOCAB, eos_id=EOS, policy="random")
    vc = F.vocab_classes(None, eos_id=EOS, vocab_size=VOCAB)
    steps, idx, X = F.trajectory_features(tr, vc, use_hidden=True)
    s2, i2 = F.eligible_units(tr)
    assert (steps == s2).all() and (idx == i2).all() and X.shape[1] == 82 and not np.isnan(X).any()
    # per-step recomputation agrees row by row
    for t in np.unique(steps):
        sel = steps == t
        idx_t, X_t = F.state_features(tr["masked"][t], tr["x0"][t], tr["conf"][t], tr["entropy"][t], tr["margin"][t],
                                      t, 20, tr["stop_position"][t], tr["block_end"][t], vc, hidden64=tr["hidden64"][t],
                                      use_hidden=True)
        assert (idx_t == idx[sel]).all() and np.allclose(X_t, X[sel])
    # the number of units equals the sum over steps of |M_t|
    n_units = sum(int(F.eligible(tr["masked"][t], tr["stop_position"][t], tr["block_end"][t]).sum())
                  for t in range(tr["masked"].shape[0]))
    assert len(steps) == n_units


def _tiny_decode_logs(tmp, n_prompts=3, gen_length=16):
    """B0 trajectories of CORE's decode loop on the tiny model, written with decode.write_log."""
    from tests.dvlm import tiny
    from vispec.dvlm import decode, policies

    model = tiny.tiny_model()
    prompts = tiny.TinyPrompts(n=n_prompts, seed=0, model=model)
    jsonl = os.path.join(tmp, "b0.jsonl")
    results = []
    for i in range(n_prompts):
        prompt = prompts.prompt(i)
        res = decode.decode(model, prompt, policies.SequentialPolicy(), gen_length, stop_sequences=prompts.stop_sequences)
        decode.write_log(res, jsonl, npz_dir=tmp, extra={"set": "tiny", "arm": "b0"})
        results.append(res)
    return model, prompts, jsonl, results


def test_from_decode_log_round_trip():
    from tests.dvlm import tiny

    with tempfile.TemporaryDirectory() as tmp:
        model, prompts, jsonl, results = _tiny_decode_logs(tmp)
        rows = F.load_run(jsonl)
        assert len(rows) == len(results) and all(os.path.isabs(r["npz"]) for r in rows)
        items = F.run_trajectories(jsonl, mask_id=tiny.MASK_ID)
        assert len(items) == len(results)
        for (row, traj), res in zip(items, results):
            T, L = traj["masked"].shape
            assert T == res.nfe == row["nfe"] and L == row["L"]
            # commit sets equal the records; one commit per step for B0
            for t, rec in enumerate(row["steps"]):
                assert sorted(np.flatnonzero(traj["commit"][t]).tolist()) == sorted(rec["commit"])
            assert (traj["commit"].sum(1) == 1).all()
            # masked[t+1] = masked[t] & ~commit[t]; the final window is the logged one
            for t in range(T - 1):
                assert (traj["masked"][t + 1] == (traj["masked"][t] & ~traj["commit"][t])).all()
            assert traj["tokens"].tolist() == row["window_final"]
            # x0 equals the committed token at committed positions; conf is finite exactly on M_t
            for t in range(T):
                M = F.eligible(traj["masked"][t], traj["stop_position"][t], traj["block_end"][t])
                assert (np.isfinite(traj["conf"][t]) == M).all()
                committed = ~traj["masked"][t]
                assert (traj["x0"][t][committed] == traj["tokens"][committed]).all() or t < T - 1
            # the stop position at the start of a step is the previous step's logged value
            assert traj["stop_position"][0] == L
            for t in range(1, T):
                prev = row["steps"][t - 1]
                assert traj["stop_position"][t] == (prev["stop_position"] if prev["found_stop"] else L)
            # the B0 commit at every step is the most confident eligible position (CORE's loop invariant)
            for t in range(T):
                c = np.where(np.isfinite(traj["conf"][t]), traj["conf"][t], -np.inf)
                assert traj["commit"][t][int(np.argmax(c))]
        # a tampered record is rejected
        row, traj = items[0]
        bad = json.loads(json.dumps(row))
        bad["steps"][0]["commit"] = [bad["steps"][0]["commit"][0], (bad["steps"][0]["commit"][0] + 1) % row["L"]]
        try:
            with np.load(row["npz"]) as z:
                F.from_decode_log(bad, {k: z[k] for k in z.files}, tiny.MASK_ID)
        except ValueError:
            pass
        else:
            raise AssertionError("a replay that disagrees with the logged masked positions must raise")


def test_online_score_fn_matches_offline_features():
    """train_clf.make_score_fn on the live StepState gives the same probabilities as the offline
    features of the converted log, on every step of a tiny B0 decode."""
    from tests.dvlm import tiny
    from vispec.dvlm import decode, policies, train_clf

    vc = F.vocab_classes(None, eos_id=tiny.EOS_ID, vocab_size=tiny.VOCAB, mask_id=tiny.MASK_ID)
    rng = np.random.default_rng(0)
    names = F.feature_names(True)
    w = train_clf.ClassifierWeights("logistic", names, np.zeros(len(names)), np.ones(len(names)),
                                    rng.standard_normal(len(names)) * 0.3, np.array([0.1]), theta=0.5)
    score = train_clf.make_score_fn(w, vc)
    with tempfile.TemporaryDirectory() as tmp:
        model = tiny.tiny_model()
        prompts = tiny.TinyPrompts(n=2, seed=0, model=model)
        for i in range(2):
            prompt = prompts.prompt(i)
            online = []

            class Spy(policies.SequentialPolicy):
                def select(self, state):
                    online.append(score(state).copy())
                    return super().select(state)

            res = decode.decode(model, prompt, Spy(), 16, stop_sequences=prompts.stop_sequences)
            jsonl = os.path.join(tmp, f"p{i}.jsonl")
            decode.write_log(res, jsonl, npz_dir=tmp)
            (row, traj), = F.run_trajectories(jsonl, mask_id=tiny.MASK_ID)
            steps, idx, X = F.trajectory_features(traj, vc, use_hidden=True)
            p_off = w.predict_proba(X)
            assert len(online) == traj["masked"].shape[0]
            for t in range(len(online)):
                sel = steps == t
                assert np.allclose(online[t][idx[sel]], p_off[sel], atol=1e-5), (i, t)
                off_mask = np.ones(row["L"], bool)
                off_mask[idx[sel]] = False
                assert (online[t][off_mask] == 0).all()


TESTS = [
    ("features.state_features_by_value", test_state_features_by_value),
    ("features.vocab_classes", test_vocab_classes),
    ("features.trajectory_features_alignment", test_trajectory_features_alignment),
    ("features.from_decode_log_round_trip", test_from_decode_log_round_trip),
    ("features.online_score_fn_matches_offline", test_online_score_fn_matches_offline_features),
]

if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(common.run_tests(TESTS, sys.argv[1:]))
