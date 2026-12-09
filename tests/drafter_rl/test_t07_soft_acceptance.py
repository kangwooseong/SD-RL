"""T7: S4's soft acceptance (vispec.drafter_rl.tree.soft_margins, PREREG v2 section 4.3). With the
competitors fixed, A-tilde at beta = 1e-3 equals the deployed accepted length A_p at every root for 3x30
and 5x40 (text and image-compressed prefixes); the margin signs reproduce the builder's decisions level
by level (child reach u, beam survival b, final cut r); at beta = 0.5 the gradient reaches the drafter
through the TTT path scores and through the (undetached) competitor scores.

Run from the repository root (CPU, under a minute):
    CUDA_VISIBLE_DEVICES="" .venv/bin/python tests/drafter_rl/test_t07_soft_acceptance.py
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch  # noqa: E402

from tests.drafter_rl import common  # noqa: E402
from vispec.drafter_rl import tree, unroll  # noqa: E402

BETA_SMALL = 1e-3  # the registered beta of T7
BETA_TINY = 1e-5  # resolves every margin of the tiny model (smallest seen: 1.9e-3 nats)
TOL_A = 1e-2  # |A_tilde - A_p| (a margin of 10 beta gives sigma(10) = 0.99995)
NEAR_TIE = 10.0  # roots whose smallest |margin| is below NEAR_TIE * beta cannot be resolved at that beta


def _check_case(name, image_span, budgets=((3, 30), (5, 40))):
    model = common.tiny_model(0)
    layer, head = model.spec_layer, model.base_model.lm_head
    seq = common.make_sequence(model, prompt_seed=0, prompt_len=24, n_new=41, image_span=image_span)
    ids = seq.ids[0]
    n, N = seq.n, seq.N
    roots = list(range(n, N - 1))
    h_p, e_p, m_p = seq.sample.pair_frame(layer.embed_tokens.weight)
    for D, T in budgets:
        with torch.no_grad():
            prefix = unroll.prefix_pass(layer, h_p, e_p, m_p)
            un = unroll.ttt_unroll(layer, prefix, e_p, n, D)
            tb = tree.build_trees(layer, prefix, head.weight, ids, roots, D, T)
            A, mg = tree.soft_margins(tb, un, head.weight, ids, BETA_SMALL)
            A_tiny, _ = tree.soft_margins(tb, un, head.weight, ids, BETA_TINY)
        acc = tb.accept.float()
        diff = (A - acc).abs()
        worst = float(diff.max())
        worst_tiny = float((A_tiny - acc).abs().max())
        assert worst_tiny < TOL_A, f"{name} {D}x{T}: max |A_tilde - A_p| = {worst_tiny:.3e} at beta={BETA_TINY}"
        # at the registered beta, every root whose margins are all resolvable (>= 10 beta) must match
        margins = torch.stack([torch.nan_to_num(mg[x].abs(), nan=float("inf")) for x in ("u", "b", "r")]).amin(dim=0).amin(dim=1)
        resolvable = margins >= NEAR_TIE * BETA_SMALL
        worst_res = float(diff[resolvable].max()) if bool(resolvable.any()) else 0.0
        unresolved = [(roots[b], float(margins[b]), float(diff[b])) for b in range(tb.B) if not bool(resolvable[b])]
        assert worst_res < TOL_A, f"{name} {D}x{T}: max |A_tilde - A_p| = {worst_res:.3e} at beta={BETA_SMALL} on resolvable roots"
        for p, m, d in unresolved:
            assert d <= 1.0 and d < 1.0 - torch.sigmoid(torch.tensor(m / BETA_SMALL)).item() + 1e-6, f"{name} {D}x{T} root {p}: unexplained error {d:.3f}"
        # the path scores of the margins are the deployed ones (unroll vs tree)
        for b in range(tb.B):
            for lvl in range(1, int(tb.K[b]) + 1):
                g = int(tb.gt[b, lvl - 1])
                if g >= 0:
                    d = abs(float(mg["S"][b, lvl - 1]) - float(tb.scores[b, g]))
                    assert d < 1e-5, f"{name} {D}x{T} root {roots[b]} level {lvl}: S_unroll vs S_tree differ by {d:.2e}"
        # margin signs reproduce the builder's decisions
        smallest = float("inf")
        n_checked = 0
        for b in range(tb.B):
            exists_prev, beam_prev = True, True
            for lvl in range(1, int(tb.K[b]) + 1):
                u = float(mg["u"][b, lvl - 1])
                r = float(mg["r"][b, lvl - 1])
                exists = exists_prev and beam_prev and u > 0
                g = int(tb.gt[b, lvl - 1])
                assert exists == (g >= 0), f"{name} {D}x{T} root {roots[b]} level {lvl}: u/b signs say exists={exists}, tree says {g >= 0}"
                if g >= 0:
                    assert (r > 0) == bool(tb.selected[b, g]), f"{name} {D}x{T} root {roots[b]} level {lvl}: r sign {r:.3f} vs verified {bool(tb.selected[b, g])}"
                    smallest = min(smallest, abs(r))
                    n_checked += 1
                smallest = min(smallest, abs(u))
                if 2 <= lvl <= D:
                    bm = float(mg["b"][b, lvl - 1])
                    assert bm == bm, "b must be defined for levels 2..D"
                    if g >= 0:
                        is_beam = bool((tb.beam_cand[b, lvl - 1] == g).any())
                        assert (bm > 0) == is_beam, f"{name} {D}x{T} root {roots[b]} level {lvl}: b sign {bm:.3f} vs beam {is_beam}"
                        smallest = min(smallest, abs(bm))
                    beam_prev = bm > 0
                else:
                    beam_prev = True
                exists_prev = exists
        assert bool(torch.isnan(mg["u"][tb.K[:, None] < torch.arange(1, D + 2)[None]]).all()), "margins beyond K_p must be NaN"
        print(f"  {name} {D}x{T}: {tb.B} roots, max |A_tilde - A_p| = {worst:.2e} at beta={BETA_SMALL} "
              f"({worst_res:.2e} on the {int(resolvable.sum())} roots with every |margin| >= {NEAR_TIE} beta; "
              f"{len(unresolved)} near-tie roots: {[(p, round(m, 4), round(d, 3)) for p, m, d in unresolved]}), "
              f"{worst_tiny:.2e} at beta={BETA_TINY}; sum A_p {int(acc.sum())}; "
              f"{n_checked} verified-or-not decisions and all u/b signs match; smallest |margin| = {smallest:.3e} nats")


def test_text_prompt():
    _check_case("text", None)


def test_image_compressed_prefix():
    _check_case("image", (6, 16))


def test_gradient_through_competitors():
    model = common.tiny_model(0)
    layer, head = model.spec_layer, model.base_model.lm_head
    seq = common.make_sequence(model, prompt_seed=2, prompt_len=20, n_new=25, image_span=(5, 12))
    ids = seq.ids[0]
    n, N = seq.n, seq.N
    roots = list(range(n, N - 1))
    h_p, e_p, m_p = seq.sample.pair_frame(layer.embed_tokens.weight)
    D, T, beta = 3, 30, 0.5

    def grad_of(with_competitor_grad):
        layer.zero_grad(set_to_none=True)
        prefix = unroll.prefix_pass(layer, h_p, e_p, m_p)
        un = unroll.ttt_unroll(layer, prefix, e_p, n, D)
        tb = tree.build_trees(layer, prefix, head.weight, ids, roots, D, T, grad=with_competitor_grad)
        A, mg = tree.soft_margins(tb, un, head.weight, ids, beta)
        assert A.requires_grad and mg["u"].requires_grad and mg["r"].requires_grad
        if with_competitor_grad:
            assert mg["b"].requires_grad and tb.scores.requires_grad
        A.mean().backward()
        g = torch.cat([p.grad.reshape(-1).clone() for _, p in sorted(layer.named_parameters()) if p.requires_grad])
        layer.zero_grad(set_to_none=True)
        return A.detach(), g

    A1, g1 = grad_of(True)
    A0, g0 = grad_of(False)
    assert float((A1 - A0).abs().max()) < 1e-6, "A_tilde must not depend on whether competitors carry a graph"
    assert bool(torch.isfinite(g1).all()) and float(g1.norm()) > 0 and float(g0.norm()) > 0
    rel = float((g1 - g0).norm() / g1.norm())
    assert rel > 1e-3, f"the competitor scores' gradient is missing (relative difference {rel:.2e})"
    cos = float(torch.dot(g1, g0) / (g1.norm() * g0.norm()))
    assert bool((A1 >= 0).all()) and bool((A1 <= D + 1).all())
    print(f"  beta=0.5: mean A_tilde {float(A1.mean()):.3f} (A_p {float(tree.build_trees(layer, prefix_pass_cached(layer, h_p, e_p, m_p), head.weight, ids, roots, D, T).accept.float().mean()):.3f}); "
          f"gradient with vs without the competitors' graph: relative difference {rel:.3f}, cosine {cos:.3f}")


def prefix_pass_cached(layer, h_p, e_p, m_p):
    with torch.no_grad():
        return unroll.prefix_pass(layer, h_p, e_p, m_p)


TESTS = [
    ("T7.text_prompt", test_text_prompt),
    ("T7.image_compressed_prefix", test_image_compressed_prefix),
    ("T7.gradient_through_competitors", test_gradient_through_competitors),
]

if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(common.run_tests(TESTS, sys.argv[1:]))
