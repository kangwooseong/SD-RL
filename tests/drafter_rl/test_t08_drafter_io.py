"""T8: strict save / load round trip of the 17-key drafter checkpoint (vispec.drafter_rl.drafter_io):
missing, unexpected, prefixed and mis-shaped keys raise; a pytorch_model.bin next to the
safetensors file is refused; frozen checksums, fingerprints and the fp16 canary behave. When the
Hugging Face cache holds A0 and the LLaVA-1.6-7B base, the released head is loaded strictly as well.

Run from the repository root (CPU):
    CUDA_VISIBLE_DEVICES="" .venv/bin/python tests/drafter_rl/test_t08_drafter_io.py
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import json  # noqa: E402
import time  # noqa: E402

import torch  # noqa: E402

from tests.drafter_rl import common  # noqa: E402
from vispec.drafter_rl import drafter_io as dio  # noqa: E402

A0_HUB = "JLKang/ViSpec-llava-v1.6-vicuna-7b-hf"
BASE_HUB = "llava-hf/llava-v1.6-vicuna-7b-hf"


def _config_dict(layer):
    cfg = layer.layers[0].self_attn.config.to_dict()
    cfg["bias"] = True
    return cfg


def _expect(exc, fn, what):
    try:
        fn()
    except exc as e:
        print(f"    {what}: raised {type(e).__name__}: {str(e)[:90]}")
        return
    raise AssertionError(f"{what} did not raise {exc.__name__}")


def test_round_trip():
    model = common.tiny_model(0)
    layer = model.spec_layer
    cfg = _config_dict(layer)
    assert tuple(sorted(layer.state_dict())) == tuple(sorted(dio.DRAFTER_KEYS))
    with common.tmp_dir() as d:
        out = dio.save_drafter(layer, d, cfg)
        assert sorted(os.listdir(d)) == ["config.json", "model.safetensors"], os.listdir(d)
        assert not os.path.exists(os.path.join(d, "pytorch_model.bin"))
        cfg_json = json.loads(json.dumps(cfg))  # what survives the file (int dict keys become strings)
        with open(os.path.join(d, "config.json")) as f:
            assert json.load(f) == cfg_json
        loaded, raw = dio.load_drafter(d, total_token=30, depth=3, top_k=8, num_q=2)
        assert raw == cfg_json and loaded.total_tokens == 29 and loaded.depth == 3 and loaded.top_k == 8
        for k in dio.DRAFTER_KEYS:
            assert torch.equal(loaded.state_dict()[k], layer.state_dict()[k].float()), k
        assert not loaded.embed_tokens.weight.requires_grad
        assert dio.fingerprint(loaded) == dio.fingerprint(layer) == out["fingerprint"] == dio.checkpoint_fingerprint(d)
        assert hasattr(loaded, "tree_mask_init") and loaded.tree_mask_init.shape == (1, 1, 8, 8)
        # the reloaded drafter computes the same thing
        h, ids = dio.canary_input(layer.layers[0].self_attn.config, length=16)
        with torch.no_grad():
            layer.reset()
            loaded.reset()
            assert torch.equal(layer(h, input_ids=ids), loaded(h, input_ids=ids))
        _expect(FileExistsError, lambda: dio.save_drafter(layer, d, cfg), "second save without overwrite")
        dio.save_drafter(layer, d, cfg, overwrite=True)
    print(f"  round trip of {len(dio.DRAFTER_KEYS)} keys; fingerprint {out['fingerprint'][:16]}")


def test_bad_state_dicts_raise():
    model = common.tiny_model(0)
    layer = model.spec_layer
    cfg = _config_dict(layer)
    sd = {k: v.clone() for k, v in layer.state_dict().items()}
    shapes = dio.expected_shapes(layer.layers[0].self_attn.config, num_q=2)
    assert {k: tuple(v) for k, v in shapes.items()} == {k: tuple(v.shape) for k, v in sd.items()}
    missing = dict(sd)
    missing.pop("fc.bias")
    _expect(ValueError, lambda: dio.check_state_dict(missing, shapes), "missing key")
    _expect(ValueError, lambda: dio.load_state_dict_strict(layer, missing), "missing key (model)")
    extra = dict(sd)
    extra["layers.0.input_layernorm.weight"] = torch.ones(sd["fc.bias"].shape)
    _expect(ValueError, lambda: dio.check_state_dict(extra, shapes), "unexpected key")
    prefixed = {"module." + k: v for k, v in sd.items()}
    _expect(ValueError, lambda: dio.check_state_dict(prefixed, shapes), "module. prefix")
    _expect(ValueError, lambda: dio.load_state_dict_strict(layer, prefixed), "module. prefix (model)")
    compiled = {"_orig_mod." + k: v for k, v in sd.items()}
    _expect(ValueError, lambda: dio.check_state_dict(compiled, shapes), "_orig_mod. prefix")
    wrong = dict(sd)
    wrong["fc.weight"] = wrong["fc.weight"][:, :-1].clone()
    _expect(ValueError, lambda: dio.check_state_dict(wrong, shapes), "wrong shape")
    integer = dict(sd)
    integer["fc.bias"] = torch.zeros(sd["fc.bias"].shape, dtype=torch.int64)
    _expect(ValueError, lambda: dio.check_state_dict(integer, shapes), "integer tensor")
    # saving strips wrapper prefixes (the writer's own DDP / compiled model), loading never does
    with common.tmp_dir() as d:
        dio.save_drafter({"module._orig_mod." + k: v for k, v in sd.items()}, d, cfg)
        back = dio.read_state_dict(os.path.join(d, "model.safetensors"))
        assert set(back) == set(dio.DRAFTER_KEYS)
        # a file with a prefixed key is refused by the loader
        from safetensors.torch import save_file

        bad_dir = os.path.join(d, "bad")
        os.makedirs(bad_dir)
        save_file({("module." + k if k == "fc.weight" else k): v.contiguous() for k, v in sd.items()}, os.path.join(bad_dir, "model.safetensors"))
        with open(os.path.join(bad_dir, "config.json"), "w") as f:
            json.dump(cfg, f)
        _expect(ValueError, lambda: dio.load_drafter(bad_dir), "checkpoint with a prefixed key")
        _expect(ValueError, lambda: dio.save_drafter(missing, os.path.join(d, "m"), cfg), "saving a short state dict")
    print("  missing / unexpected / prefixed / mis-shaped / integer keys all raise; wrapper prefixes are stripped on save only")


def test_shadowing_bin_is_refused():
    model = common.tiny_model(0)
    layer = model.spec_layer
    cfg = _config_dict(layer)
    with common.tmp_dir() as d:
        dio.save_drafter(layer, d, cfg)
        with open(os.path.join(d, "pytorch_model.bin"), "wb") as f:
            f.write(b"\x80\x02")
        _expect(RuntimeError, lambda: dio.load_drafter(d), "load with a shadowing pytorch_model.bin")
        _expect(RuntimeError, lambda: dio.checkpoint_fingerprint(d), "fingerprint with a shadowing pytorch_model.bin")
        _expect(RuntimeError, lambda: dio.save_drafter(layer, d, cfg, overwrite=True), "save into a directory holding a .bin")
        _expect(FileNotFoundError, lambda: dio.load_drafter(os.path.join(d, "nowhere")), "missing directory / files")
    print("  a pytorch_model.bin next to model.safetensors is refused on load, fingerprint and save")


def test_checksums_fingerprint_canary():
    model = common.tiny_model(0)
    layer = model.spec_layer
    head = dio.frozen_head_from(model)
    assert torch.equal(head.weight, model.base_model.lm_head.weight.float()) and not head.weight.requires_grad
    ref = dio.frozen_checksums(layer, head)
    assert set(ref) == {"embed_tokens.weight", "lm_head.weight"}
    dio.assert_frozen_unchanged(layer, ref, head)
    fp0 = dio.fingerprint(layer)
    assert fp0 == dio.fingerprint(layer.state_dict()) and dio.fingerprint(layer, dtype=torch.float16) != fp0
    c0 = dio.drafter_canary(layer, head, dtype=torch.float16)
    assert c0 == dio.drafter_canary(layer, head, dtype=torch.float16), "the canary must be deterministic"
    assert c0 != dio.drafter_canary(layer, head, dtype=torch.float32), "the canary hashes the dtype it runs in"
    assert layer.embed_tokens.weight.dtype == torch.float32, "the canary must not cast the model in place"
    with torch.no_grad():
        layer.fc.bias[0] += 1e-2
    try:
        assert dio.drafter_canary(layer, head, dtype=torch.float16) != c0, "a changed trainable weight must change the canary"
        assert dio.fingerprint(layer) != fp0
        dio.assert_frozen_unchanged(layer, ref, head)  # trainable change, frozen tensors intact
    finally:
        with torch.no_grad():
            layer.fc.bias[0] -= 1e-2
    assert dio.fingerprint(layer) == fp0
    with torch.no_grad():
        layer.embed_tokens.weight[1, 0] += 1.0
    try:
        _expect(RuntimeError, lambda: dio.assert_frozen_unchanged(layer, ref, head), "frozen embedding changed")
    finally:
        with torch.no_grad():
            layer.embed_tokens.weight[1, 0] -= 1.0
    dio.assert_frozen_unchanged(layer, ref, head)
    # the canary leaves the drafter's decoding state alone
    layer.stable_kv = "sentinel"
    layer.tree_mask = "sentinel"
    dio.drafter_canary(layer, head)
    assert layer.stable_kv == "sentinel" and layer.tree_mask == "sentinel"
    layer.stable_kv, layer.tree_mask = None, None
    print(f"  checksums, fingerprint and fp16 canary {c0[:16]} behave (deterministic, weight-sensitive, state-preserving)")


def _cached(repo_id, filename):
    try:
        from huggingface_hub import hf_hub_download

        return hf_hub_download(repo_id, filename, local_files_only=True)
    except Exception:
        return None


def test_released_head_strict_load():
    """A0 (17 keys, 451.2M parameters) loads strictly from the local Hub cache; the frozen head and
    embedding come from the base shards. Skipped (reported, not failed) without the cached files."""
    if _cached(A0_HUB, "model.safetensors") is None or _cached(BASE_HUB, "model.safetensors.index.json") is None:
        print("  SKIPPED: A0 or the base checkpoint is not in the local Hugging Face cache")
        return
    t0 = time.time()
    model, raw = dio.load_drafter(A0_HUB)
    n_params = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n_params == 451_170_304 and n_train == 451_170_304 - 32064 * 4096, (n_params, n_train)
    assert raw["vocab_size"] == 32064 and raw["num_hidden_layers"] == 1 and model.imadpt.q.shape == (2, 32, 128)
    fp = dio.fingerprint(model)
    assert fp == dio.checkpoint_fingerprint(A0_HUB)
    t1 = time.time()
    head = dio.load_frozen_head(BASE_HUB)
    assert head.weight.shape == (32064, 4096) and head.weight.dtype == torch.float32 and not head.weight.requires_grad
    ok, diff = dio.embedding_matches_base(model, BASE_HUB)
    assert ok, f"A0's embed_tokens differs from the target table by {diff}"
    t2 = time.time()
    canary = dio.drafter_canary(model, head, length=8)
    t3 = time.time()
    print(
        f"  A0 strict load {t1 - t0:.1f}s (fingerprint {fp[:16]}), head + embedding check {t2 - t1:.1f}s, "
        f"fp16 canary {canary[:16]} in {t3 - t2:.1f}s"
    )


TESTS = [
    ("T8.round_trip", test_round_trip),
    ("T8.bad_state_dicts_raise", test_bad_state_dicts_raise),
    ("T8.shadowing_bin_refused", test_shadowing_bin_is_refused),
    ("T8.checksums_fingerprint_canary", test_checksums_fingerprint_canary),
    ("T8.released_head_strict_load", test_released_head_strict_load),
]

if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(common.run_tests(TESTS, sys.argv[1:]))
