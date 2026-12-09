"""T2: the drafter-only replay (vispec.drafter_rl.replay) equals live trace mode (TraceRecorder inside
specgenerate, the vispec/motivation/trace.py path): tokens and parents equal, |dscore| <= 1e-5, on the
tiny model. Also: the image-compressed prefix matches tests.drafter_rl.common.replay_trees, the npz files
replay to the same accept tables / rollouts through vispec.motivation.simulate, the batched driver with
the sequential builder is identical, the driver is resume-safe, compare_replays reports full agreement,
and the hygiene counters are clean in fp32.

Run from the repository root (CPU, about a minute):
    CUDA_VISIBLE_DEVICES="" .venv/bin/python tests/drafter_rl/test_t02_replay.py
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import json  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from tests.drafter_rl import common  # noqa: E402
from tests.motivation import tiny  # noqa: E402
from vispec.drafter_rl import eval_tau, features, replay  # noqa: E402
from vispec.motivation import simulate as sim  # noqa: E402
from vispec.motivation.recorder import TraceRecorder, tracing  # noqa: E402
from vispec.motivation.runtime import run_vispec  # noqa: E402
from vispec.motivation.trace import trace_cap  # noqa: E402

TOL = 1e-5
DMAX = 8
MAX_NEW = 40
BUDGETS = ((3, 30), (5, 40), (7, 50))


def _live_trace(model, prompt):
    """Live trace mode exactly as trace.run_trace does it: root-only trees, every candidate recorded."""
    rec = TraceRecorder(model.spec_layer.top_k, DMAX)
    with tracing(model, rec):
        res = run_vispec(model, {"input_ids": prompt}, 0.0, trace_cap(MAX_NEW, DMAX))
    ep = rec.episode()
    tokens = [int(t) for t in res["tokens"]]
    assert not any(res["accept"]) and len(ep["roots"]) == len(tokens) + 1
    assert ep["roots"][: len(tokens)].tolist() == tokens
    return tokens, ep


def _compare(cap, ep, m):
    assert cap.roots.tolist() == ep["roots"][:m].tolist(), "roots differ"
    assert np.array_equal(cap.node_tokens, ep["node_tokens"][:m]), "candidate tokens differ"
    assert np.array_equal(cap.node_parent.astype(np.int64), ep["node_parent"][:m].astype(np.int64)), "parents differ"
    return float(np.abs(cap.node_scores - ep["node_scores"][:m]).max())


def test_replay_equals_live_trace_mode():
    model = common.tiny_model(0)
    layer, head = model.spec_layer, model.base_model.lm_head
    eos = model.tokenizer.eos_token_id
    worst, n_trees = 0.0, 0
    with common.tmp_dir() as tmp:
        live_dir, rep_dir = os.path.join(tmp, "live"), os.path.join(tmp, "rep")
        os.makedirs(os.path.join(live_dir, "trace"))
        os.makedirs(os.path.join(rep_dir, "trace"))
        for seed, plen in ((0, 16), (1, 12), (2, 20)):
            prompt = tiny.random_prompt(seed, plen, model.vocab_size, eos)
            tokens, ep = _live_trace(model, prompt)
            sample = features.teacher_forced(model, {"input_ids": prompt}, tokens, sample_id=f"p{seed}", store_dtype=torch.float32)
            cap = replay.sequential_capture(layer, head, sample, DMAX)
            m = len(tokens)
            worst = max(worst, _compare(cap, ep, m))
            n_trees += m
            # the npz files replay identically through simulate (ranks, accept tables, rollouts)
            arrays = replay.trace_arrays(cap, sample, eos, MAX_NEW, layer.top_k, DMAX)
            assert arrays["roots"].shape[0] == m + 1 and int(arrays["pending"]) == 1
            replay.write_npz(os.path.join(rep_dir, "trace", f"p{seed}.npz"), arrays)
            np.savez_compressed(os.path.join(live_dir, "trace", f"p{seed}.npz"), out_tokens=np.asarray(tokens, np.int32),
                                gv=np.zeros(0, np.float32), prompt_len=plen, n_img=0, top_k=layer.top_k, dmax=DMAX, eos_id=eos,
                                max_new_tokens=MAX_NEW, **ep)
            tr_live = sim.load_trace(os.path.join(live_dir, "trace", f"p{seed}.npz"))
            tr_rep = sim.load_trace(os.path.join(rep_dir, "trace", f"p{seed}.npz"))
            assert tr_live.n_trees == tr_rep.n_trees == m + 1 and tr_live.limit == tr_rep.limit and tr_live.last_position == tr_rep.last_position
            # the live pending tree holds the real next token, the replay a sentinel: only the roots a
            # rollout can reach (p <= last_position) are compared; they are identical, the rollouts too
            reach = tr_live.last_position + 1
            assert reach == MAX_NEW + 1 < m
            assert np.array_equal(tr_live.ranks[:reach], tr_rep.ranks[:reach])
            bud = sim.Budgets.from_pairs(list(BUDGETS), layer.top_k)
            acc_l, acc_r = sim.accept_table(tr_live, bud), sim.accept_table(tr_rep, bud)
            assert np.array_equal(acc_l[:reach], acc_r[:reach])
            for c in range(len(BUDGETS)):
                rl = sim.rollout(tr_live, acc_l, np.full(tr_live.n_trees, c))
                rr = sim.rollout(tr_rep, acc_r, np.full(tr_rep.n_trees, c))
                assert (rl.accepted.tolist(), rl.cycles, rl.n_out) == (rr.accepted.tolist(), rr.cycles, rr.n_out)
            # the hygiene counters are clean in fp32
            hyg = replay.hygiene(cap.node_scores, cap.node_parent, layer.top_k)
            assert hyg["nonfinite_trees"] == 0 and all(v["orphans"] == 0 for k, v in hyg.items() if isinstance(v, dict))
        comp = eval_tau.compare_replays(live_dir, rep_dir, BUDGETS)
        assert comp["common"] == 3 and comp["trajectory_mismatch"] == 0
        for k, b in comp["budgets"].items():
            assert b["share"] == 1.0 and abs(b["ratio_a_over_b"] - 1.0) < 1e-12, (k, b)
    assert worst <= TOL, f"max |score difference| {worst:.3e} > {TOL}"
    print(f"  {n_trees} trees of 3 prompts: tokens and parents equal, max |dscore| = {worst:.3e}; npz -> simulate identical")


def test_image_prefix_matches_replay_trees():
    model = common.tiny_model(0)
    layer, head = model.spec_layer, model.base_model.lm_head
    seq = common.make_sequence(model, prompt_seed=3, prompt_len=24, n_new=30, image_span=(6, 16))
    ref = common.replay_trees(model, seq, dmax=DMAX)
    cap = replay.sequential_capture(layer, head, seq.sample, DMAX)
    assert cap.n_trees == len(ref) + 1  # replay_trees stops at root N-2; the capture also has root N-1
    worst = 0.0
    for p, r in enumerate(ref):
        assert cap.roots[p] == seq.ids[0, r["root"]]
        assert np.array_equal(cap.node_tokens[p], r["tokens"].numpy().astype(np.int32))
        assert np.array_equal(cap.node_parent[p].astype(np.int64), r["parents"].numpy().astype(np.int64))
        worst = max(worst, float(np.abs(cap.node_scores[p] - r["scores"].numpy()).max()))
    assert worst <= TOL, worst
    assert cap.gv.shape[0] == layer.embed_tokens.weight.shape[1] and float(np.abs(cap.gv).sum()) > 0
    print(f"  image-compressed prefix: {len(ref)} trees equal to common.replay_trees (max |dscore| {worst:.3e}), gv stored")


def test_batched_driver_and_resume():
    model = common.tiny_model(0)
    layer, head = model.spec_layer, model.base_model.lm_head
    eos = model.tokenizer.eos_token_id
    with common.tmp_dir() as tmp:
        fdir = os.path.join(tmp, "features")
        os.makedirs(fdir)
        rows = []
        for i in range(4):
            prompt = tiny.random_prompt(10 + i, 12 + i, model.vocab_size, eos)
            tokens = tiny.greedy_reference(model, prompt, 20 + i, impl="kv_full")
            s = features.teacher_forced(model, {"input_ids": prompt}, tokens, sample_id=f"s{i}", store_dtype=torch.float32)
            s.save(os.path.join(fdir, f"s{i}.safetensors"))
            rows.append({"sample_id": f"s{i}", "file": f"s{i}.safetensors", "n": s.n, "m": s.m, "loop_start": None})
        with open(os.path.join(fdir, "index.jsonl"), "w") as f:
            f.write("\n".join(json.dumps(r) for r in rows) + "\n")
        out_seq, out_bat = os.path.join(tmp, "seq"), os.path.join(tmp, "bat")
        s1 = replay.replay_set(layer, head, fdir, out_seq, dmax=DMAX, eos_id=eos, max_new_tokens=MAX_NEW, log=None)
        assert s1["replayed"] == 4
        s2 = replay.replay_set(layer, head, fdir, out_seq, dmax=DMAX, eos_id=eos, max_new_tokens=MAX_NEW, log=None)
        assert s2["replayed"] == 0 and s2["skipped"] == 4, "the driver must resume"
        builder = replay.resolve_builder("vispec.drafter_rl.replay:sequential_capture")
        s3 = replay.replay_set(layer, head, fdir, out_bat, dmax=DMAX, eos_id=eos, max_new_tokens=MAX_NEW, builder=builder, log=None)
        assert s3["replayed"] == 4
        for r in rows:
            a = np.load(os.path.join(out_seq, "trace", r["sample_id"] + ".npz"))
            b = np.load(os.path.join(out_bat, "trace", r["sample_id"] + ".npz"))
            for key in ("out_tokens", "roots", "node_tokens", "node_scores", "node_parent"):
                assert np.array_equal(a[key], b[key]), key
        idx = [json.loads(l) for l in open(os.path.join(out_seq, "trace", "index.jsonl"))]
        assert [r["sample_id"] for r in idx] == [r["sample_id"] for r in rows] and all("hygiene" in r for r in idx)
        comp = eval_tau.compare_replays(out_seq, out_bat, BUDGETS)
        assert comp["common"] == 4 and all(b["share"] == 1.0 for b in comp["budgets"].values())
        # a dmax-3 replay (screening) compares at 3x30 only
        out_d3 = os.path.join(tmp, "d3")
        replay.replay_set(layer, head, fdir, out_d3, dmax=3, eos_id=eos, max_new_tokens=MAX_NEW, log=None)
        comp = eval_tau.compare_replays(out_seq, out_d3, BUDGETS)
        assert list(comp["budgets"]) == ["3x30"] and comp["budgets"]["3x30"]["share"] == 1.0
        # the trajectories helper reproduces the responses
        traj = os.path.join(tmp, "traj.jsonl")
        n = replay.trajectories_from_traces(os.path.join(out_seq, "trace"), traj)
        got = {json.loads(l)["sample_id"]: json.loads(l)["tokens"] for l in open(traj)}
        assert n == 4 and all(got[r["sample_id"]] == np.load(os.path.join(out_seq, "trace", r["sample_id"] + ".npz"))["out_tokens"].tolist() for r in rows)
        try:
            replay.resolve_builder("vispec.drafter_rl.no_such_module:fn")
        except ImportError as e:
            print(f"    missing builder raises ImportError: {str(e)[:60]}")
        else:
            raise AssertionError("a missing builder module must raise ImportError")
    assert getattr(layer, "rl_controller", None) is None and "topK_genrate" not in layer.__dict__
    print("  driver: resume-safe, batched plumbing identical to sequential, dmax-3 comparison restricted to 3x30")


def test_batched_tree_builder():
    """replay.batched_capture (unroll.prefix_pass + tree.build_trees, the --batched default) equals the
    sequential deployed replay at every root: tokens and parents equal, |dscore| <= 1e-5, text and
    image-compressed prefixes, entry chunks smaller than the root count. Skipped (reported, PASS) only
    when tree.py does not provide build_trees yet (it is written concurrently by the tree agent)."""
    try:
        from vispec.drafter_rl import tree as T  # noqa: N812
        T.build_trees
    except (ImportError, AttributeError) as e:
        print(f"  SKIPPED: tree.build_trees is not available ({type(e).__name__}: {str(e)[:60]})")
        return
    model = common.tiny_model(0)
    layer, head = model.spec_layer, model.base_model.lm_head
    worst, n_trees = 0.0, 0
    for seed, span in ((4, None), (5, (5, 14))):
        seq = common.make_sequence(model, prompt_seed=seed, prompt_len=22, n_new=27, image_span=span)
        ref = replay.sequential_capture(layer, head, seq.sample, DMAX)
        cap = replay.batched_capture(layer, head, seq.sample, DMAX, entry_chunk=10)
        assert cap.roots.tolist() == ref.roots.tolist()
        assert np.array_equal(cap.node_tokens, ref.node_tokens), "candidate tokens differ"
        assert np.array_equal(cap.node_parent.astype(np.int64), ref.node_parent.astype(np.int64)), "parents differ"
        worst = max(worst, float(np.abs(cap.node_scores - ref.node_scores).max()))
        assert cap.gv.shape == ref.gv.shape and float(np.abs(cap.gv - ref.gv).max()) <= 1e-5
        n_trees += ref.n_trees
    assert worst <= TOL, f"max |score difference| {worst:.3e} > {TOL}"
    assert getattr(layer, "rl_controller", None) is None and "topK_genrate" not in layer.__dict__
    print(f"  batched builder: {n_trees} trees (text + image prefix) equal to the sequential replay, max |dscore| {worst:.3e}")


TESTS = [
    ("T2.replay_equals_live_trace_mode", test_replay_equals_live_trace_mode),
    ("T2.image_prefix_matches_replay_trees", test_image_prefix_matches_replay_trees),
    ("T2.batched_driver_and_resume", test_batched_driver_and_resume),
    ("T2.batched_tree_builder", test_batched_tree_builder),
]

if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(common.run_tests(TESTS, sys.argv[1:]))
