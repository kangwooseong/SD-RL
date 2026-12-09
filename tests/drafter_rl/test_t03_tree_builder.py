"""T3: the batched multi-root builder (vispec.drafter_rl.tree.build_trees) equals the deployed
``topK_genrate`` at every root of a greedy trajectory for 3x30, 5x40 and 7x50: all candidates'
tokens and parents equal, cumulative scores within 1e-5, the selected (verified) tree identical to
the one ``topK_genrate`` returns at that budget, and the acceptance A-hat equal to the trie match of
``tiny.derive_tree``'s paths against the trajectory. Also: ``deployed_capture`` (the replay.py
builder contract) equals the sequential FullTreeHooks capture; the grad-mode build and the
fixed-recompute equal the no-grad build; stop causes agree with eval_tau.walk.

Run from the repository root (CPU, a few minutes):
    CUDA_VISIBLE_DEVICES="" .venv/bin/python tests/drafter_rl/test_t03_tree_builder.py
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from tests.drafter_rl import common  # noqa: E402
from tests.motivation import tiny  # noqa: E402
from vispec.drafter_rl import tree, unroll  # noqa: E402

TOL = 1e-5
BUDGETS = ((3, 30), (5, 40), (7, 50))
DMAX = 7
PROMPT_LEN = 24
N_NEW = 41


def _trie_accept(root, tokens, scores, parents, top_k, D, T, ids):
    """The accepted length of the deployed tree at root position p against ids, as replay_trace does it."""
    draft_tokens, retrieve_indices, _, _ = tiny.derive_tree(int(ids[root]), tokens, scores, parents, top_k, D, T)
    padded = torch.cat((draft_tokens[0], draft_tokens.new_full((1,), -1)))
    candidates = padded[retrieve_indices]
    width = candidates.shape[1] - 1
    target = ids[root + 1 : root + 1 + width].tolist()
    target = target + [-2] * (width - len(target))
    target = torch.tensor(target, dtype=candidates.dtype)
    match = (candidates[:, 1:] == target[None]).int()
    return int(torch.cumprod(match, dim=1).sum(dim=1).max()) if width else 0


def _deployed_at_budget(model, seq, roots, D, T):
    """topK_genrate at the real budget (D, T) at every root: (draft tokens, node parents, all-candidate scores)."""
    layer, head = model.spec_layer, model.base_model.lm_head
    has_image = bool(seq.image_mask.any())
    hooks = tiny.PassiveHooks()
    out = []
    tiny.set_budget(model, D, T)
    try:
        with tiny.attached(model, hooks):
            layer.reset_kv()
            for p in roots:
                if p == seq.n:
                    res = layer.topK_genrate(seq.h[:, : seq.n], seq.ids[:, : seq.n + 1], head, None,
                                             inputs_embeds=seq.merged[:, : seq.n] if has_image else None,
                                             image_mask=seq.image_mask[:, : seq.n] if has_image else None)
                else:
                    res = layer.topK_genrate(seq.h[:, p - 1 : p], seq.ids[:, : p + 1], head, None)
                out.append((res[0][0, 1:].clone(), tiny.tree_parents(res[2], res[3]), hooks.scores.clone()))
        layer.reset()
        layer.reset_kv()
    finally:
        tiny.set_budget(model, 3, 30)
    return out


def _check_case(name, image_span):
    model = common.tiny_model(0)
    layer, head = model.spec_layer, model.base_model.lm_head
    k = layer.top_k
    seq = common.make_sequence(model, prompt_seed=0, prompt_len=PROMPT_LEN, n_new=N_NEW, image_span=image_span)
    n, N = seq.n, seq.N
    ids = seq.ids[0]
    captures = common.replay_trees(model, seq, dmax=DMAX)  # roots n..N-2, every candidate of 7 expansions
    roots = list(range(n, N))  # the builder also drafts at the last token (as the replay does)
    h_p, e_p, m_p = seq.sample.pair_frame(layer.embed_tokens.weight)
    with torch.no_grad():
        prefix = unroll.prefix_pass(layer, h_p, e_p, m_p)
    worst = 0.0
    for D, T in BUDGETS:
        tb = tree.build_trees(layer, prefix, head.weight, ids, roots, D, T)
        assert tb.B == len(roots) and tb.n_cand == k + k * k * D and tb.n_keep == min(T - 1, tb.n_cand)
        deployed = _deployed_at_budget(model, seq, roots, D, T)
        n_acc = 0
        for b, p in enumerate(roots):
            d_tokens, d_parents, d_scores = deployed[b]
            s_tokens, s_parents = tb.selected_tree(b)
            assert torch.equal(s_tokens, d_tokens), f"{name} {D}x{T} root {p}: selected tokens differ"
            assert torch.equal(s_parents, d_parents), f"{name} {D}x{T} root {p}: selected parents differ"
            diff = float((tb.scores[b].float() - d_scores.float()).abs().max())
            worst = max(worst, diff)
            assert diff < TOL, f"{name} {D}x{T} root {p}: candidate scores differ by {diff:.3e}"
            if p <= N - 2:
                cap = captures[p - n]
                assert torch.equal(tb.tokens[b], cap["tokens"][: tb.n_cand]), f"{name} {D}x{T} root {p}: candidate tokens differ"
                assert torch.equal(tb.parents_1based()[b], cap["parents"][: tb.n_cand]), f"{name} {D}x{T} root {p}: candidate parents differ"
                acc = _trie_accept(p, cap["tokens"], cap["scores"], cap["parents"], k, D, T, ids)
                assert int(tb.accept[b]) == acc, f"{name} {D}x{T} root {p}: accept {int(tb.accept[b])} != {acc}"
                n_acc += acc
                # the greedy path of the capture is the gt table
                path = common.greedy_path_scores(cap, ids, k)
                lv = [l for l, _ in path if l <= D + 1]
                have = [int(x) for x in tb.gt[b] if int(x) >= 0]
                assert len(have) == len(lv), f"{name} {D}x{T} root {p}: gt levels {len(have)} != {len(lv)}"
                assert int(tb.K[b]) == min(D + 1, N - 1 - p)
            else:
                assert int(tb.K[b]) == 0 and int(tb.accept[b]) == 0
        cause, gap = tree.stop_causes(tb)
        assert cause.shape == (len(roots),) and bool(((cause >= 0) & (cause <= 4)).all())
        print(f"  {name} {D}x{T}: {len(roots)} roots, selected trees identical, max |dS| = {worst:.3e}, "
              f"sum accept {n_acc}, causes {np.bincount(cause.numpy(), minlength=5).tolist()}")
    return worst


def test_text_prompt():
    _check_case("text", None)


def test_image_compressed_prefix():
    _check_case("image", (6, 16))


def test_deployed_capture_contract():
    model = common.tiny_model(0)
    layer, head = model.spec_layer, model.base_model.lm_head
    seq = common.make_sequence(model, prompt_seed=1, prompt_len=20, n_new=30, image_span=(5, 12))
    captures = common.replay_trees(model, seq, dmax=DMAX)
    cap = tree.deployed_capture(layer, head, seq.sample, DMAX)
    m, C = seq.sample.m, layer.top_k + DMAX * layer.top_k**2
    assert cap.node_tokens.shape == (m, C) and cap.node_scores.shape == (m, C) and cap.node_parent.shape == (m, C)
    assert np.array_equal(cap.roots, seq.ids[0, seq.n :].numpy().astype(np.int32))
    worst = 0.0
    for r, c in enumerate(captures):
        assert np.array_equal(cap.node_tokens[r], c["tokens"].numpy())
        assert np.array_equal(cap.node_parent[r], c["parents"].numpy().astype(np.int16))
        worst = max(worst, float(np.abs(cap.node_scores[r] - c["scores"].numpy()).max()))
    assert worst < TOL, f"deployed_capture scores differ by {worst:.3e}"
    assert cap.gv.shape == (seq.h.shape[2],) and float(np.abs(cap.gv).sum()) > 0
    print(f"  deployed_capture: {m} trees x {C} candidates equal the sequential capture (max |dS| = {worst:.3e}), gv kept")


def test_grad_and_fixed_recompute_equal_nograd():
    model = common.tiny_model(0)
    layer, head = model.spec_layer, model.base_model.lm_head
    seq = common.make_sequence(model, prompt_seed=2, prompt_len=20, n_new=25, image_span=(5, 12))
    ids = seq.ids[0]
    roots = list(range(seq.n, seq.N - 1))
    h_p, e_p, m_p = seq.sample.pair_frame(layer.embed_tokens.weight)
    prefix = unroll.prefix_pass(layer, h_p, e_p, m_p)
    D, T = 3, 30
    base = tree.build_trees(layer, prefix, head.weight, ids, roots, D, T)
    assert not base.scores.requires_grad
    g = tree.build_trees(layer, prefix, head.weight, ids, roots, D, T, grad=True, checkpoint_levels=True)
    assert g.scores.requires_grad and g.child_logp.requires_grad
    assert torch.equal(g.tokens, base.tokens) and torch.equal(g.cut, base.cut) and torch.equal(g.beam_cand, base.beam_cand)
    assert float((g.scores.detach() - base.scores).abs().max()) < 1e-6
    fx = tree.build_trees(layer, prefix, head.weight, ids, roots, D, T, grad=True, fixed=base, beta=0.5)
    assert torch.equal(fx.tokens, base.tokens) and torch.equal(fx.cut, base.cut)
    assert float((fx.scores.detach() - base.scores).abs().max()) < 1e-6
    lp = fx.logpi()
    assert lp.shape == (len(roots),) and bool(torch.isfinite(lp).all()) and bool((lp <= 0).all())
    layer.zero_grad(set_to_none=True)
    (fx.scores.sum() + lp.sum()).backward()
    for pname in ("fc.weight", "img_fc.weight", "layers.0.self_attn.q_proj.weight", "layers.0.mlp.down_proj.weight"):
        gr = dict(layer.named_parameters())[pname].grad
        assert gr is not None and bool(torch.isfinite(gr).all()) and float(gr.abs().sum()) > 0, f"no gradient on {pname}"
    layer.zero_grad(set_to_none=True)
    # entry chunks give the same trees
    ch = tree.build_trees(layer, prefix, head.weight, ids, roots, D, T, entry_chunk=5)
    assert torch.equal(ch.tokens, base.tokens) and torch.equal(ch.cut, base.cut)
    d_chunk = float((ch.scores - base.scores).abs().max())
    assert d_chunk < TOL, f"entry-chunked scores differ by {d_chunk:.3e}"  # batch composition changes the kernels' rounding
    print(f"  grad build, fixed recompute (log pi in [{float(lp.min()):.2f}, {float(lp.max()):.2f}]) and entry chunks equal the no-grad build on {len(roots)} roots")


def test_stop_causes_match_walk():
    from vispec.drafter_rl import eval_tau

    model = common.tiny_model(0)
    layer, head = model.spec_layer, model.base_model.lm_head
    seq = common.make_sequence(model, prompt_seed=3, prompt_len=20, n_new=40, image_span=None)
    ids = seq.ids[0]
    roots = list(range(seq.n, seq.N))
    h_p, e_p, m_p = seq.sample.pair_frame(layer.embed_tokens.weight)
    with torch.no_grad():
        prefix = unroll.prefix_pass(layer, h_p, e_p, m_p)
    greedy = ids.numpy()
    counts = {}
    for D, T in BUDGETS:
        tb = tree.build_trees(layer, prefix, head.weight, ids, roots, D, T)
        cause, gap = tree.stop_causes(tb)
        for b, p in enumerate(roots):
            tok = tb.tokens[b].numpy()
            sc = tb.scores[b].numpy()
            par = tb.parents_1based()[b].numpy()
            acc, c, g, _ = eval_tau.walk(tok, sc, par, greedy, p, D, T, layer.top_k)
            assert acc == int(tb.accept[b]), f"{D}x{T} root {p}: walk accept {acc} != {int(tb.accept[b])}"
            assert tree.CAUSES[int(cause[b])] == c, f"{D}x{T} root {p}: cause {tree.CAUSES[int(cause[b])]} != {c}"
            if g is not None:
                assert abs(float(gap[b]) - g) < 1e-5, f"{D}x{T} root {p}: gap {float(gap[b])} != {g}"
            else:
                assert bool(torch.isnan(gap[b]))
            counts[c] = counts.get(c, 0) + 1
    print(f"  stop causes and gaps equal eval_tau.walk on {len(roots)} roots x 3 budgets: {counts}")


TESTS = [
    ("T3.text_prompt", test_text_prompt),
    ("T3.image_compressed_prefix", test_image_compressed_prefix),
    ("T3.deployed_capture", test_deployed_capture_contract),
    ("T3.grad_fixed_chunks", test_grad_and_fixed_recompute_equal_nograd),
    ("T3.stop_causes", test_stop_causes_match_walk),
]

if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(common.run_tests(TESTS, sys.argv[1:]))
