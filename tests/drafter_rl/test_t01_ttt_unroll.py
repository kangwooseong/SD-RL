"""T1: the inference-exact TTT unroll (vispec.drafter_rl.unroll) reproduces the deployed
topK_genrate greedy-path cumulative scores within 1e-5 at every root of a greedy trajectory,
for a plain text prompt and for a prompt whose fake image run is compressed to one adaptor token.

Run from the repository root (CPU, about a minute):
    CUDA_VISIBLE_DEVICES="" .venv/bin/python tests/drafter_rl/test_t01_ttt_unroll.py
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch  # noqa: E402

from tests.drafter_rl import common  # noqa: E402
from vispec.drafter_rl import unroll  # noqa: E402

TOL = 1e-5
J = 8
DMAX = 7
PROMPT_LEN = 24
N_NEW = 41


def _check_case(name, image_span):
    model = common.tiny_model(0)
    layer, head = model.spec_layer, model.base_model.lm_head
    seq = common.make_sequence(model, prompt_seed=0, prompt_len=PROMPT_LEN, n_new=N_NEW, image_span=image_span)
    n, N = seq.n, seq.N
    L = N - 1
    captures = common.replay_trees(model, seq, dmax=DMAX)
    assert len(captures) == N - 1 - n

    # the cache reconstructs the drafter inputs exactly (fp32 store)
    h_p, e_p, m_p = seq.sample.pair_frame(layer.embed_tokens.weight)
    assert h_p.shape == (1, L, layer.embed_tokens.weight.shape[1]) and e_p.shape == h_p.shape and m_p.shape == (1, L)
    assert torch.equal(e_p[0], seq.merged[0, 1:]), f"{name}: pair-frame embeddings differ from the merged inputs"
    assert torch.equal(m_p[0], seq.image_mask[0, :L])
    keep = seq.sample.h_mask[:L]
    assert torch.equal(h_p[0][keep], seq.h[0, :L][keep]) and bool((h_p[0][~keep] == 0).all())

    prefix = unroll.prefix_pass(layer, h_p, e_p, m_p)
    pos0 = prefix.pos0
    assert bool((pos0[1:] > pos0[:-1]).all()), "compressed positions must be strictly increasing"
    if image_span is None:
        assert torch.equal(pos0.cpu(), torch.arange(L))
        assert prefix.k0.shape[2] == L
    else:
        a, b = image_span  # image tokens at positions a..b-1
        # pairs whose next token is an image token (t = a-1..b-2) are dropped, except the last one, whose
        # slot (t = b-2) holds the adaptor token; the pair of the last image token (t = b-1) stays
        want = [t for t in range(L) if not (a - 1 <= t <= b - 3)]
        assert pos0.tolist() == want, f"{name}: compressed positions {pos0.tolist()} != {want}"
        assert prefix.k0.shape[2] == L - (b - a) + 1
        assert not bool(prefix.g.abs().sum() == 0), "the global image feature should be non-zero with an image"

    un = unroll.ttt_unroll(layer, prefix, e_p, n, J)
    assert un.steps == J + 1 and un.roots == N - 1 - n
    for j, f in enumerate(un.feats):
        assert f.shape == (un.roots - j, h_p.shape[2]) and un.t_lo[j] == n - 1 + j
    logp, valid = unroll.path_logprobs(un, head.weight, seq.ids[0], chunk=5)
    assert logp.shape == (J + 1, un.roots) and bool(torch.isfinite(logp[valid]).all())
    assert bool(torch.isnan(logp[~valid]).all())
    S = unroll.cumulative_scores(logp, valid)

    max_diff, n_nodes, by_level = 0.0, 0, {}
    for cap in captures:
        r = cap["root"] - n
        for level, score in common.greedy_path_scores(cap, seq.ids, layer.top_k):
            assert bool(valid[level - 1, r]), f"{name}: root {cap['root']} level {level} has no unroll row"
            diff = abs(float(S[level - 1, r]) - score)
            max_diff = max(max_diff, diff)
            n_nodes += 1
            by_level[level] = by_level.get(level, 0) + 1
    hist = " ".join(f"L{k}:{by_level[k]}" for k in sorted(by_level))
    print(f"  {name}: {n_nodes} greedy-path nodes in {len(captures)} trees ({hist}); max |S_ttt - S_tree| = {max_diff:.3e}")
    assert n_nodes >= 40 and max(by_level) >= 3, f"{name}: too few greedy-path nodes to be a meaningful check"
    assert max_diff < TOL, f"{name}: max difference {max_diff:.3e} exceeds {TOL}"

    # gradients flow from the scores into the drafter's trainable parameters (BPTT through own features)
    layer.zero_grad(set_to_none=True)
    S[valid].sum().backward()
    for pname in ("fc.weight", "img_fc.weight", "layers.0.self_attn.q_proj.weight", "layers.0.mlp.down_proj.weight"):
        g = dict(layer.named_parameters())[pname].grad
        assert g is not None and bool(torch.isfinite(g).all()) and float(g.abs().sum()) > 0, f"{name}: no gradient on {pname}"
    assert layer.embed_tokens.weight.grad is None
    layer.zero_grad(set_to_none=True)
    return max_diff


def test_text_prompt():
    _check_case("text", None)


def test_image_compressed_prefix():
    _check_case("image", (6, 16))


def test_unroll_is_deterministic_and_grad_free_equal():
    model = common.tiny_model(0)
    layer, head = model.spec_layer, model.base_model.lm_head
    seq = common.make_sequence(model, prompt_seed=2, prompt_len=20, n_new=25, image_span=(5, 12))
    h_p, e_p, m_p = seq.sample.pair_frame(layer.embed_tokens.weight)
    with torch.no_grad():
        a = unroll.cumulative_scores(*unroll.path_logprobs(unroll.ttt_unroll(layer, unroll.prefix_pass(layer, h_p, e_p, m_p), e_p, seq.n, 4), head.weight, seq.ids[0]))
    b = unroll.cumulative_scores(*unroll.path_logprobs(unroll.ttt_unroll(layer, unroll.prefix_pass(layer, h_p, e_p, m_p), e_p, seq.n, 4), head.weight, seq.ids[0]))
    valid = ~torch.isnan(a)
    assert torch.equal(valid, ~torch.isnan(b)) and bool((a[valid] == b[valid].detach()).all())
    print(f"  no_grad and autograd unrolls are bitwise equal on {int(valid.sum())} nodes")


TESTS = [
    ("T1.text_prompt", test_text_prompt),
    ("T1.image_compressed_prefix", test_image_compressed_prefix),
    ("T1.deterministic", test_unroll_is_deterministic_and_grad_free_equal),
]

if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(common.run_tests(TESTS, sys.argv[1:]))
