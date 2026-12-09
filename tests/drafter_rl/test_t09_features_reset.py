"""T9: after a live specgenerate, teacher-forced features (vispec.drafter_rl.features) equal the
features of a fresh model only because reset_tree_mode runs first: the raw forward with the stale
tree mask differs. Also: outputs are ordinary (non-inference) tensors, the mismatch log is empty on
the target's own greedy output, the cache round-trips through safetensors and reconstructs the
drafter inputs, and extract() is resume-safe.

Run from the repository root (CPU):
    CUDA_VISIBLE_DEVICES="" .venv/bin/python tests/drafter_rl/test_t09_features_reset.py
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import json  # noqa: E402

import torch  # noqa: E402

from tests.drafter_rl import common  # noqa: E402
from tests.motivation import tiny  # noqa: E402
from vispec.drafter_rl import features  # noqa: E402

MAX_NEW = 40


def _raw_hidden(model, merged):
    """SpecModel.forward without reset_tree_mode (what a careless caller would do)."""
    with torch.no_grad():
        _, _, h = model(input_ids=None, inputs_embeds=merged, past_key_values=None, output_orig=True)
    return h.clone()


def test_reset_is_required_and_sufficient():
    fresh = tiny.build_tiny_spec_model(seed=0)
    used = common.tiny_model(0)
    prompt = tiny.random_prompt(0, 16, used.vocab_size)
    tokens, accept, _ = tiny.run_spec(used, prompt, MAX_NEW)  # leaves tree_mask (1, 1, 30, 30) on the target
    assert len(tokens) > 30
    stale = getattr(used.base_model.model, "tree_mask", None)
    assert stale is not None and stale.shape[-1] == 30
    ref = features.teacher_forced(fresh, {"input_ids": prompt}, tokens, store_dtype=torch.float32)
    merged = used.base_model.model.embed_tokens(torch.cat((prompt, torch.tensor(tokens)[None]), dim=1))
    stale_h = _raw_hidden(used, merged)[0]
    changed = int((~torch.isclose(stale_h[ref.h_mask], ref.h, atol=1e-6)).any(dim=1).sum())
    assert changed > 0, "the stale tree mask should corrupt the teacher-forced features"
    got = features.teacher_forced(used, {"input_ids": prompt}, tokens, store_dtype=torch.float32)
    assert torch.equal(got.h, ref.h) and torch.equal(got.mismatch, ref.mismatch) and torch.equal(got.ids, ref.ids)
    assert torch.equal(got.h_mask, ref.h_mask) and got.n == ref.n and got.m == len(tokens)
    assert getattr(used.base_model.model, "tree_mask", "unset") is None, "teacher_forced must leave tree mode reset"
    # and the used model is decodable afterwards exactly as before
    assert tiny.run_spec(used, prompt, MAX_NEW)[:2] == (tokens, accept)
    print(f"  stale mask corrupted {changed}/{int(ref.h_mask.sum())} positions; with reset_tree_mode the features equal a fresh model's")


def test_outputs_and_labels():
    model = common.tiny_model(0)
    prompt = tiny.random_prompt(1, 12, model.vocab_size)
    tokens = tiny.greedy_reference(model, prompt, 30, impl="kv_full")
    s = features.teacher_forced(model, {"input_ids": prompt}, tokens, loop_start=10, store_dtype=torch.float32)
    assert not s.h.is_inference() and not s.ids.is_inference()
    hh = s.h.clone().requires_grad_(True)
    (hh * 2).sum().backward()
    assert torch.equal(hh.grad, torch.full_like(hh, 2.0))
    assert s.N == 42 and s.n == 12 and s.m == 30 and s.L == 41 and s.n_img == 0
    assert s.mismatch.numel() == 0 and s.mismatch_rate == 0.0, f"greedy output of the target itself mismatches at {s.mismatch.tolist()}"
    assert bool(s.h_mask[: s.N - 1].all()) and not bool(s.h_mask[s.N - 1])
    assert s.loop_mask.tolist() == [False] * 22 + [True] * 20
    assert s.meta["eos_cut"] is False and s.meta["loop_start"] == 10
    # EOS handling: cut keeps the EOS; a later EOS raises
    eos = model.tokenizer.eos_token_id
    assert features.cut_at_eos([3, 4, eos, 5, eos], eos) == [3, 4, eos]
    cut = features.teacher_forced(model, {"input_ids": prompt}, tokens[:5] + [eos], store_dtype=torch.float32)
    assert cut.meta["eos_cut"] is True and cut.m == 6
    try:
        features.teacher_forced(model, {"input_ids": prompt}, tokens[:5] + [eos, 3], store_dtype=torch.float32)
    except ValueError as e:
        print(f"    EOS not last: raised ValueError: {str(e)[:70]}")
    else:
        raise AssertionError("a response with tokens after EOS must raise")
    # RoPE limit assert (tiny drafter: 1024 positions)
    assert features.rope_limit(model) == 1024
    try:
        features.teacher_forced(model, {"input_ids": prompt}, tokens, max_positions=12 + 30 + 9, store_dtype=torch.float32)
    except ValueError as e:
        print(f"    RoPE limit: raised ValueError: {str(e)[:70]}")
    else:
        raise AssertionError("n + m + 9 >= limit must raise")
    gram = list(range(100, 108))
    assert features.find_loop_start([1, 2, 3] + gram + [9, 9] + gram + [7] + gram + [4]) == 3
    assert features.find_loop_start([5] * 10) == 0 and features.find_loop_start([5] * 9) is None
    assert features.find_loop_start([1, 2, 3] * 10, k=3, times=3) == 0 and features.find_loop_start(list(range(20)), k=8) is None
    print("  non-inference tensors, 0 label mismatches on the target's own greedy output, EOS / loop / RoPE rules hold")


def test_round_trip_and_pair_frame():
    model = common.tiny_model(0)
    layer = model.spec_layer
    seq = common.make_sequence(model, prompt_seed=3, prompt_len=20, n_new=15, image_span=(4, 11))
    s = seq.sample
    assert s.n_img == 7 and int(s.h_mask.sum()) == s.N - 1 - 7
    # the last image token's h is kept (pair t = b with next token a text token), the earlier image pairs are dropped
    assert bool(s.h_mask[10]) and not bool(s.h_mask[3:10].any()) and bool(s.h_mask[:3].all())
    with common.tmp_dir() as d:
        path = os.path.join(d, "x.safetensors")
        s.save(path)
        back = features.FeatureSample.load(path)
        for k in features.TENSOR_KEYS:
            assert torch.equal(getattr(back, k), getattr(s, k).cpu()), k
        assert back.n == s.n and back.meta == s.meta
        # fp16 storage path
        s16 = features.teacher_forced(model, {"input_ids": seq.ids[:, : seq.n]}, seq.response, prompt_embeds=seq.merged[:, : seq.n], image_mask=seq.image_mask[0, : seq.n])
        assert s16.h.dtype == torch.float16 and s16.img_embeds.dtype == torch.float16
        s16.save(path)
        b16 = features.FeatureSample.load(path)
        assert b16.h.dtype == torch.float16 and torch.equal(b16.h, s16.h.cpu())
        h_p, e_p, m_p = b16.pair_frame(layer.embed_tokens.weight, dtype=torch.float32)
        assert torch.allclose(e_p[0], seq.merged[0, 1:], atol=2e-3, rtol=1e-2) and torch.equal(m_p[0], seq.image_mask[0, :-1])
        assert torch.allclose(h_p[0][s.h_mask[:-1]], seq.h[0, :-1][s.h_mask[:-1]], atol=2e-2, rtol=1e-2)
    h_p, e_p, m_p = s.pair_frame(layer.embed_tokens.weight)
    assert torch.equal(e_p[0], seq.merged[0, 1:]) and torch.equal(h_p[0], seq.h[0, :-1])
    assert torch.equal(s.full_h()[0], seq.h[0])
    print(f"  safetensors round trip (fp32 and fp16) and pair-frame reconstruction with a {s.n_img}-token image run")


def test_extract_is_resume_safe():
    model = common.tiny_model(0)
    prompts = [tiny.random_prompt(i, 10 + i, model.vocab_size) for i in range(3)]
    items = [
        {"sample_id": f"s{i}", "inputs": {"input_ids": p}, "tokens": tiny.greedy_reference(model, p, 12, impl="kv_full"), "loop_start": None}
        for i, p in enumerate(prompts)
    ]
    with common.tmp_dir() as d:
        first = features.extract(model, items, d, store_dtype=torch.float32, log=None)
        assert first["written"] == 3 and first["skipped"] == 0 and first["mismatches"] == 0
        rows = [json.loads(l) for l in open(os.path.join(d, "index.jsonl"))]
        assert [r["sample_id"] for r in rows] == ["s0", "s1", "s2"] and all(os.path.isfile(os.path.join(d, r["file"])) for r in rows)
        second = features.extract(model, items + [{**items[0], "sample_id": "s3"}], d, store_dtype=torch.float32, log=None)
        assert second["written"] == 1 and second["skipped"] == 3
        loaded = features.FeatureSample.load(os.path.join(d, rows[1]["file"]))
        again = features.teacher_forced(model, items[1]["inputs"], items[1]["tokens"], sample_id="s1", store_dtype=torch.float32)
        assert torch.equal(loaded.h, again.h) and loaded.meta["sample_id"] == "s1"
        assert features.target_canary(model, items[0]["inputs"]) == features.target_canary(model, items[0]["inputs"])
        assert features.target_canary(model, items[0]["inputs"]) != features.target_canary(model, items[1]["inputs"])
    print("  extract() writes index.jsonl + safetensors, skips finished ids on resume; target canary is deterministic")


TESTS = [
    ("T9.reset_required_and_sufficient", test_reset_is_required_and_sufficient),
    ("T9.outputs_and_labels", test_outputs_and_labels),
    ("T9.round_trip_and_pair_frame", test_round_trip_and_pair_frame),
    ("T9.extract_resume_safe", test_extract_is_resume_safe),
]

if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(common.run_tests(TESTS, sys.argv[1:]))
