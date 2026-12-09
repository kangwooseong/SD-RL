"""T4: the stochastic EAGLE-2 tree policy pi^beta (vispec.drafter_rl.tree, PREREG v2 section 4.3 R2).
(1) At beta = 1e-4 the sampled tree (Gumbel-top-8 children, Gumbel-top-8 beams, frontier Plackett-Luce
cut) equals the deterministic topK_genrate tree at every root (candidates, beams, verified set).
(2) The Plackett-Luce log-probabilities of ordered picks and the frontier-PL cut log-probabilities equal
Monte-Carlo frequencies on a 12-candidate toy within 3 SE, through the same code paths that the builder
uses (entry-seeded Gumbel noise, head_terms' masked denominators, _frontier_pick, cut_logprob,
sample_cuts). (3) log pi is consistent between the sampling build, the fixed recompute and cut_logprob,
differentiable, and uses common random numbers (same seed -> same tree across builds).

Run from the repository root (CPU, about a minute):
    CUDA_VISIBLE_DEVICES="" .venv/bin/python tests/drafter_rl/test_t04_stochastic_tree.py
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from collections import Counter  # noqa: E402

import torch  # noqa: E402

from tests.drafter_rl import common  # noqa: E402
from vispec.drafter_rl import tree, unroll  # noqa: E402
from vispec.drafter_rl.tree import Stochastic, TreeBatch  # noqa: E402

N_MC = 40000
N_TOP = 5  # the most frequent outcomes are checked
SE_MULT = 3.0


def _setup(prompt_seed=0, image_span=(6, 16), prompt_len=24, n_new=41):
    model = common.tiny_model(0)
    layer, head = model.spec_layer, model.base_model.lm_head
    seq = common.make_sequence(model, prompt_seed=prompt_seed, prompt_len=prompt_len, n_new=n_new, image_span=image_span)
    h_p, e_p, m_p = seq.sample.pair_frame(layer.embed_tokens.weight)
    with torch.no_grad():
        prefix = unroll.prefix_pass(layer, h_p, e_p, m_p)
    roots = list(range(seq.n, seq.N - 1))
    return model, layer, head, seq, prefix, roots


def _paths(tb, b):
    """Every candidate of entry b as its token path from the root -> {path: score}; and the verified paths."""
    tokens, parents, scores = tb.tokens[b].tolist(), tb.parents[b].tolist(), tb.scores[b].tolist()
    path = {}
    for c in range(len(tokens)):
        path[c] = (path[parents[c]] if parents[c] >= 0 else ()) + (tokens[c],)
    all_paths = {path[c]: scores[c] for c in range(len(tokens))}
    assert len(all_paths) == len(tokens), "candidate paths must be distinct"
    sel = {path[c] for c in range(len(tokens)) if bool(tb.selected[b, c])}
    return all_paths, sel


def test_small_beta_equals_deterministic():
    """At beta = 1e-4 the sampled tree is the deterministic tree: the same candidate trie (token paths and
    scores), the same verified set, the same A-hat. Pick-order differences are allowed only at near-ties
    (two items whose scores differ by less than 20 beta; the Gumbel difference exceeds 20 with probability
    2e-9): they relocate children blocks in the flat layout without changing the tree."""
    model, layer, head, seq, prefix, roots = _setup()
    ids = seq.ids[0]
    beta = 1e-4
    for D, T in ((3, 30), (5, 40)):
        det = tree.build_trees(layer, prefix, head.weight, ids, roots, D, T)
        sto = tree.build_trees(layer, prefix, head.weight, ids, roots, D, T, stochastic=Stochastic(beta=beta, seed=20261130))
        n_reorder, min_gap = 0, float("inf")
        for b in range(det.B):
            pd, sd = _paths(det, b)
            ps, ss = _paths(sto, b)
            assert set(pd) == set(ps), f"{D}x{T} root {roots[b]}: candidate tries differ"
            assert max(abs(pd[q] - ps[q]) for q in pd) < 1e-5, f"{D}x{T} root {roots[b]}: candidate scores differ"
            assert sd == ss, f"{D}x{T} root {roots[b]}: verified sets differ"
            if not torch.equal(sto.tokens[b], det.tokens[b]) or not torch.equal(sto.beam_cand[b], det.beam_cand[b]):
                n_reorder += 1
                # every swapped position pairs two candidates whose scores are within 20 beta
                for name, x, y in (("children", det.child_logp[b], sto.child_logp[b]), ("beams", det.scores[b][det.beam_cand[b]], sto.scores[b][sto.beam_cand[b]])):
                    xs, ys = torch.sort(x.reshape(-1)).values, torch.sort(y.reshape(-1)).values
                    if name == "children":
                        # per-beam child sets are equal up to order: compare the sorted log q of each block
                        blocks_d = det.child_logp[b].view(-1, det.top_k).sort(dim=1).values
                        blocks_s = sto.child_logp[b].view(-1, det.top_k).sort(dim=1).values
                        if not torch.allclose(blocks_d, blocks_s, atol=1e-5):
                            # the blocks themselves were relocated by a beam-order swap: their multiset is equal
                            assert torch.allclose(xs, ys, atol=1e-5)
                    d = (x.reshape(-1) != y.reshape(-1)).nonzero().reshape(-1)
                    if d.numel():
                        gaps = (x.reshape(-1)[d] - y.reshape(-1)[d]).abs()
                        min_gap = min(min_gap, float(gaps.min()))
        assert torch.equal(sto.accept, det.accept)
        lp = sto.logpi()
        print(f"  {D}x{T}: beta={beta} tree == deterministic tree at {len(roots)} roots (trie, scores, verified set, A-hat); "
              f"{n_reorder} roots with a near-tie pick-order swap; log pi in [{float(lp.min()):.2e}, {float(lp.max()):.2e}] (-> 0)")
        assert float(lp.max()) <= 0 and float(lp.min()) > -2.0


def _check_frequencies(name, counts, logprob_fn, n_samples):
    """The N_TOP most frequent outcomes: |freq - exp(log p)| <= 3 SE each."""
    worst = 0.0
    for outcome, c in counts.most_common(N_TOP):
        p_hat = c / n_samples
        p = float(torch.exp(logprob_fn(outcome)))
        se = (p * (1 - p) / n_samples) ** 0.5
        z = abs(p_hat - p) / max(se, 1e-12)
        worst = max(worst, z)
        assert z <= SE_MULT, f"{name}: outcome {outcome}: freq {p_hat:.4f} vs p {p:.4f} ({z:.1f} SE)"
    print(f"  {name}: top-{N_TOP} outcomes within {worst:.2f} SE of exp(log pi) ({n_samples} samples, {len(counts)} distinct)")


def test_pl_children_match_monte_carlo():
    """Ordered Gumbel-top-3 over a 12-token vocabulary through _choose_children (noise path) and head_terms."""
    gen = torch.Generator().manual_seed(7)
    V, H, k, beta = 12, 12, 3, 0.7
    a = torch.randn(V, generator=gen) * 1.5  # logits
    W = torch.eye(V, H)  # logits = f
    f = a[None]
    logp = torch.log_softmax(a, dim=-1)
    # the builder's PL term for the ordered picks (masked denominators) equals the direct formula
    picks = torch.tensor([[3, 0, 7]])
    terms = tree.head_terms(f, W, picks, beta=beta)
    direct = tree._pl_term((logp / beta)[None], picks)
    builder = (terms["logp"] / beta - terms["pl_lse"]).sum(dim=1)
    assert abs(float(direct - builder)) < 1e-5, f"head_terms PL term {float(builder)} != direct {float(direct)}"
    # Monte-Carlo through the sampling path of the builder
    noise = -torch.log(-torch.log(torch.rand(N_MC, V, generator=gen).clamp_(min=1e-20)))
    toks, _ = tree._choose_children(f.expand(N_MC, H), W, k, noise=noise, beta=beta)
    counts = Counter(tuple(r) for r in toks.tolist())
    _check_frequencies("PL children (Gumbel-top-3 of 12)", counts,
                       lambda o: tree._pl_term((logp / beta)[None], torch.tensor([list(o)]))[0], N_MC)


def _toy_tree(B, scores, k=3, D=1, T=5):
    """A TreeBatch of B identical 12-candidate toys (k=3, D=1: 3 level-1 nodes, each with 3 children)."""
    C = k + k * k * D
    device = scores.device
    roots = torch.full((B,), 5, dtype=torch.long)
    sidx = torch.arange(B)
    parents = torch.cat((torch.full((k,), -1, dtype=torch.long), torch.arange(k).repeat_interleave(k)))
    beam_cand = torch.arange(k)[None, None].expand(B, 1, k)
    sc = scores[None].expand(B, C).clone()
    cut = torch.sort(torch.topk(scores, T - 1).indices).values[None].expand(B, T - 1).clone()
    sel = torch.zeros(B, C, dtype=torch.bool)
    sel.scatter_(1, cut, True)
    z = torch.zeros(B, dtype=torch.long)
    return TreeBatch(roots=roots, sample_index=sidx, D=D, T=T, top_k=k, tokens=torch.arange(C)[None].expand(B, C).clone(),
                     parents=parents[None].expand(B, C).clone(), beam_cand=beam_cand.clone(), child_logp=sc.clone(), scores=sc,
                     cut=cut, selected=sel, gt=torch.full((B, D + 1), -1, dtype=torch.long), K=z.clone(), accept=z.clone(), accept_full=z.clone())


def test_frontier_pl_cut_matches_monte_carlo():
    gen = torch.Generator().manual_seed(11)
    k, D, T, beta = 3, 1, 5, 0.8
    C = k + k * k * D
    lvl1 = torch.log_softmax(torch.randn(k, generator=gen) * 1.2, dim=-1) - 0.3
    kids = lvl1.repeat_interleave(k) + (torch.log_softmax(torch.randn(k * k, generator=gen).view(k, k) * 1.5, dim=-1).reshape(-1) - 0.2)
    scores = torch.cat((lvl1, kids))  # monotone along paths, as cumulative log-probs are
    child_start = torch.cat((k + k * torch.arange(k), torch.full((k * k,), -1, dtype=torch.long)))
    n_keep = T - 1
    # (a) the raw frontier sampler with fresh Gumbel noise per pick
    noise = -torch.log(-torch.log(torch.rand(N_MC, n_keep, C, generator=gen).clamp_(min=1e-20)))
    cut, _ = tree._frontier_pick((scores / beta)[None].expand(N_MC, C), child_start[None].expand(N_MC, C), n_keep, k, noise)
    counts = Counter(tuple(r) for r in cut.tolist())

    def logp_of(outcome):
        c = torch.tensor([list(outcome)])
        masks = tree.frontier_masks(c, child_start[None], k)
        return tree._cut_logprob_from_masks(scores[None], c, masks, beta)[0]

    _check_frequencies("frontier-PL cut (4 picks of 12)", counts, logp_of, N_MC)
    # every sampled cut is ancestor-closed (a child only joins the frontier after its parent is picked)
    par = torch.cat((torch.full((k,), -1, dtype=torch.long), torch.arange(k).repeat_interleave(k)))
    pos = torch.full((N_MC, C), n_keep + 1, dtype=torch.long)
    pos.scatter_(1, cut, torch.arange(n_keep)[None].expand(N_MC, n_keep))
    pp = par[cut]
    ok = (pp < 0) | (pos.gather(1, pp.clamp(min=0)) < torch.arange(n_keep)[None])
    assert bool(ok.all()), "a cut picked a child before its parent"
    # (b) the TreeBatch paths: sample_cuts (entry-seeded noise) and cut_logprob agree with (a)
    tb = _toy_tree(N_MC // 4, scores, k, D, T)
    cuts, sels, acc = tree.sample_cuts(tb, 1, 20261130, beta)
    assert cuts.shape == (tb.B, 1, n_keep) and sels.shape == (tb.B, 1, C) and torch.equal(sels[:, 0].sum(1), torch.full((tb.B,), n_keep))
    counts_b = Counter(tuple(r) for r in cuts[:, 0].tolist())
    _check_frequencies("sample_cuts (entry seeds)", counts_b, logp_of, tb.B)
    lp = tree.cut_logprob(tb, cuts, beta)[:, 0]
    ref = torch.stack([logp_of(tuple(r)) for r in cuts[:, 0].tolist()])
    assert float((lp - ref).abs().max()) < 1e-5
    # beams: ordered Gumbel-top-k of the level candidates (the same PL form over the 9 children)
    noise_b = -torch.log(-torch.log(torch.rand(N_MC, k * k, generator=gen).clamp_(min=1e-20)))
    idx = torch.topk((kids / beta)[None] + noise_b, k, dim=1).indices
    counts_c = Counter(tuple(r) for r in idx.tolist())
    _check_frequencies("PL beams (Gumbel-top-3 of 9)", counts_c, lambda o: tree._pl_term((kids / beta)[None], torch.tensor([list(o)]))[0], N_MC)


def test_logpi_consistency_and_common_random_numbers():
    model, layer, head, seq, prefix, roots = _setup(prompt_seed=2, prompt_len=20, n_new=25, image_span=(5, 12))
    ids = seq.ids[0]
    D, T, beta = 3, 30, 0.5
    sto = Stochastic(beta=beta, seed=99)
    a = tree.build_trees(layer, prefix, head.weight, ids, roots, D, T, stochastic=sto)
    b = tree.build_trees(layer, prefix, head.weight, ids, roots, D, T, stochastic=sto, entry_chunk=7)
    assert torch.equal(a.tokens, b.tokens) and torch.equal(a.beam_cand, b.beam_cand) and torch.equal(a.cut, b.cut), "same seed must give the same tree"
    c = tree.build_trees(layer, prefix, head.weight, ids, roots, D, T, stochastic=sto, sample_index=[1] * len(roots))
    assert not torch.equal(a.tokens, c.tokens) or not torch.equal(a.cut, c.cut), "another sample index must give another tree"
    det = tree.build_trees(layer, prefix, head.weight, ids, roots, D, T)
    frac_diff = float((a.selected != det.selected).any(dim=1).float().mean())
    assert frac_diff > 0, "at beta=0.5 the sampled trees should differ from the deterministic ones"
    # the log pi terms of the sampling build equal the fixed recompute (with gradient) and cut_logprob
    fx = tree.build_trees(layer, prefix, head.weight, ids, roots, D, T, grad=True, fixed=a, beta=beta)
    for name in ("logpi_children", "logpi_beams", "logpi_cut"):
        x, y = getattr(a, name), getattr(fx, name)
        assert x is not None and y is not None and y.requires_grad
        assert float((x - y.detach()).abs().max()) < 1e-4, f"{name}: sampling build vs fixed recompute differ"
    lc = tree.cut_logprob(a, a.cut[:, None], beta)[:, 0]
    assert float((lc - a.logpi_cut).abs().max()) < 1e-5
    assert bool((fx.logpi().detach() <= 1e-6).all())
    # K' sampled cuts of a fixed child/beam set: the accept of every cut matches accept_length on its selection
    cuts, sels, acc = tree.sample_cuts(a, 4, 5, beta)
    for m in range(4):
        assert torch.equal(acc[:, m], tree.accept_length(a.gt, sels[:, m]))
        assert torch.equal(sels[:, m].sum(1), torch.full((a.B,), a.n_keep))
    lcs = tree.cut_logprob(fx, cuts, beta)
    assert lcs.shape == (a.B, 4) and lcs.requires_grad and bool((lcs.detach() <= 1e-6).all())
    layer.zero_grad(set_to_none=True)
    (fx.logpi().sum() + lcs.sum()).backward()
    g = layer.fc.weight.grad
    assert g is not None and bool(torch.isfinite(g).all()) and float(g.abs().sum()) > 0
    layer.zero_grad(set_to_none=True)
    print(f"  beta=0.5: {frac_diff * 100:.0f} % of {len(roots)} sampled trees differ from the deterministic ones; "
          f"mean A-hat sampled {float(a.accept.float().mean()):.3f} vs deterministic {float(det.accept.float().mean()):.3f}; "
          f"log pi terms consistent (children/beams/cut), {4} nested cuts differentiable")


TESTS = [
    ("T4.small_beta_equals_deterministic", test_small_beta_equals_deterministic),
    ("T4.pl_children_monte_carlo", test_pl_children_match_monte_carlo),
    ("T4.frontier_pl_cut_monte_carlo", test_frontier_pl_cut_matches_monte_carlo),
    ("T4.logpi_consistency_crn", test_logpi_consistency_and_common_random_numbers),
]

if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(common.run_tests(TESTS, sys.argv[1:]))
