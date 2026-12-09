"""T6: the nested-cut leave-one-out tree estimator of R2 (vispec.drafter_rl.objectives.tree_pg_term,
PREREG v2 section 4.3) is an unbiased estimate of grad E_{pi^beta}[A-hat]: on a toy policy (a stub drafter
whose node features are a direct logit table, tests.drafter_rl.common_train.StubDrafter) sampled through
the real builder (tree.build_trees, sample_cuts, cut_logprob), the mean surrogate gradient over 2e4
sampled child/beam sets (K = 8 sets x K' = 32 cuts each, plus the deterministic trees) matches the
gradient of J_beta computed by exact enumeration of every tree in the support: relative error < 5 %,
cosine > 0.98. The enumeration's autograd gradient is itself checked against central finite differences
(fp64, three random directions). Two toys cover the three log pi terms: D = 1 (children + frontier cut)
and D = 2 (children + level-2 beams + frontier cut).

Run from the repository root (CPU, a few minutes):
    CUDA_VISIBLE_DEVICES="" .venv/bin/python tests/drafter_rl/test_t06_tree_estimator.py
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import time  # noqa: E402

import torch  # noqa: E402

from tests.drafter_rl import common, common_train as ct  # noqa: E402
from vispec.drafter_rl import objectives, tree  # noqa: E402

N_SAMPLES = 20_000  # sampled child/beam sets per toy (registered: 2e4)
K, N_CUTS = 8, 32
REL_TOL, COS_TOL = 0.05, 0.98
FD_TOL = 1e-4


def _flat(params):
    return torch.cat([p.grad.reshape(-1).double() if p.grad is not None else torch.zeros(p.numel(), dtype=torch.float64) for p in params])


def _case(name, V, H, D, T, beta, seed, roots_per_call=50):
    torch.manual_seed(0)
    torch.set_num_threads(1)
    stub = ct.StubDrafter(V, H, rope_len=4 * roots_per_call + 16, seed=seed, top_k=2)
    params = [stub.theta, stub.theta_root]
    # greedy tokens from theta's ranks (top-1 at the root, 2nd under it, top-1 under that): the deterministic
    # tree then accepts some levels, so A-hat(T_0) is neither 0 nor D + 1 in general
    with torch.no_grad():
        z1 = int(torch.argmax(stub.theta_root[:V]))
        z2 = int(torch.topk(stub.theta[z1, :V], 2).indices[1])
        z3 = int(torch.argmax(stub.theta[z2, :V]))
    pattern = [z1, z2, z3, 0]
    G = int(roots_per_call)
    roots = [4 * g + 1 for g in range(G)]
    N = max(roots) + D + 3
    ids = ct.stub_ids(N, pattern)
    for p in roots:
        assert [int(ids[p + l]) for l in range(1, D + 2)] == pattern[: D + 1]
    # ---- exact J and its gradient (fp64 autograd), checked by finite differences
    t0 = time.time()
    for p in params:
        p.grad = None
    J = ct.exact_J(stub, ids, roots[0], D, T, beta, top_k=2)
    J.backward()
    g_exact = _flat(params).clone()
    for p in params:
        p.grad = None
    J_val = float(J)
    t_enum = time.time() - t0
    assert 0.0 < J_val < D + 1, f"{name}: J = {J_val}"
    dirs = ct.seeded_directions(params, 3, seed=seed)
    worst_fd = 0.0
    for d in dirs:
        fd = ct.finite_difference(lambda: ct.exact_J(stub, ids, roots[0], D, T, beta, top_k=2), params, d, eps=1e-5)
        an = float(sum((gi.reshape(-1) * di.reshape(-1)).sum() for gi, di in zip([g_exact[: stub.theta.numel()].view_as(stub.theta), g_exact[stub.theta.numel():]], d)))
        worst_fd = max(worst_fd, abs(fd - an) / max(abs(an), 1e-12))
    assert worst_fd < FD_TOL, f"{name}: the enumeration's autograd gradient differs from finite differences (rel {worst_fd:.2e})"
    # ---- the estimator through the real builder
    n_calls = max(1, N_SAMPLES // (G * K))
    g_sum = torch.zeros_like(g_exact)
    g_sq = torch.zeros_like(g_exact)
    a_det, a_sampled, shares, pg_vals = [], [], [], []
    t0 = time.time()
    for call in range(n_calls):
        prefix, W = ct.stub_prefix(stub, roots, N)
        pg, info = objectives.tree_pg_term(stub, prefix, W, ids, roots, D, T, beta, K=K, n_cuts=N_CUTS, seed=1000 * seed + call, top_k=2,
                                           checkpoint_levels=False)
        pg.backward()
        g = _flat(params)
        g_sum += g
        g_sq += g * g
        for p in params:
            p.grad = None
        a_det.append(info["A_det"])
        a_sampled.append(info["A_sampled"])
        shares.append(info["advantage_share"])
        pg_vals.append(info["pg"])
    t_est = time.time() - t0
    g_hat = g_sum / n_calls
    se = torch.sqrt((g_sq / n_calls - g_hat * g_hat).clamp(min=0) / n_calls).norm()
    rel = ct.rel_error(g_hat, g_exact)
    cos = ct.cosine(g_hat, g_exact)
    n_sets = n_calls * G * K
    print(f"  {name}: V={V} D={D} T={T} beta={beta}: J_beta = {J_val:.4f} (exact enumeration {t_enum:.1f}s, FD rel err {worst_fd:.1e}); "
          f"estimator over {n_sets} sampled sets ({n_calls} calls x {G} roots x K={K}, K'={N_CUTS}; {t_est:.1f}s): "
          f"|g_hat - g| / |g| = {rel:.4f}, cosine {cos:.4f}, |g| = {float(g_exact.norm()):.4f}, bootstrap-free SE of the mean {float(se):.4f}; "
          f"A_det {sum(a_det) / len(a_det):.3f}, A_sampled {sum(a_sampled) / len(a_sampled):.3f}, advantage share {sum(shares) / len(shares):.3f}, "
          f"mean surrogate value {sum(pg_vals) / len(pg_vals):+.4f} (only its gradient is meaningful)")
    assert rel < REL_TOL, f"{name}: relative error {rel:.4f} >= {REL_TOL}"
    assert cos > COS_TOL, f"{name}: cosine {cos:.4f} <= {COS_TOL}"
    assert all(abs(v) < float("inf") for v in pg_vals), f"{name}: non-finite surrogate"


def test_children_and_cut_D1():
    _case("D=1 (children + frontier cut)", V=6, H=8, D=1, T=3, beta=0.7, seed=1)


def test_children_beams_and_cut_D2():
    _case("D=2 (children + beams + frontier cut)", V=3, H=4, D=2, T=4, beta=0.7, seed=2, roots_per_call=50)


def test_sampled_tree_matches_enumeration_support():
    """The builder's sampled trees on the stub live in the enumerated support and their rewards agree with
    the enumeration's accept rule (a spot check of the two implementations' conventions)."""
    torch.set_num_threads(1)
    stub = ct.StubDrafter(3, 4, rope_len=64, seed=3, top_k=2)
    roots = [1, 5, 9]
    N = max(roots) + 5
    ids = ct.stub_ids(N, [1, 2, 0, 0])
    prefix, W = ct.stub_prefix(stub, roots, N)
    with torch.no_grad():
        tb = tree.build_trees(stub, prefix, W, ids, roots, 2, 4, top_k=2, stochastic=tree.Stochastic(0.7, 7), sample_index=[0, 1, 2], beta=0.7)
    assert tb.n_cand == 2 + 4 * 2 and tb.n_keep == 3
    for b in range(tb.B):
        toks = tb.tokens[b].tolist()
        assert toks[0] != toks[1] and toks[2] != toks[3] and toks[4] != toks[5], "children are drawn without replacement"
        lp = float(tb.logpi()[b])
        assert lp < 0 and torch.isfinite(tb.logpi()[b])
    acc = tb.accept.tolist()
    assert all(0 <= a <= 3 for a in acc)
    print(f"  stub trees: tokens {tb.tokens.tolist()}, cuts {tb.cut.tolist()}, accepts {acc}, log pi {[round(float(x), 3) for x in tb.logpi()]}")


def test_nested_cut_advantages_formula():
    """A_{i,m}, Rbar_i and A_i on a hand-made reward table (v2 section 4.3)."""
    rewards = torch.tensor([[[1.0, 2.0, 0.0], [0.0, 1.0, 1.0]]])  # R = 1, K = 2, 1 + 2 cuts
    A_set, A_cut, Rbar = objectives.nested_cut_advantages(torch.tensor([1.0]), rewards)
    # set 0: cuts (det 1, sampled 2, 0): A_{0,1} = 2 - (1 + 0)/2 = 1.5, A_{0,2} = 0 - (1 + 2)/2 = -1.5; Rbar_0 = 1
    # set 1: (det 0, sampled 1, 1): A_{1,1} = 1 - (0 + 1)/2 = 0.5, A_{1,2} = 0.5; Rbar_1 = 1
    # A_0 = Rbar_0 - (A_det + Rbar_1)/K = 1 - (1 + 1)/2 = 0; A_1 = 1 - (1 + 1)/2 = 0
    assert torch.allclose(A_cut, torch.tensor([[[1.5, -1.5], [0.5, 0.5]]]))
    assert torch.allclose(Rbar, torch.tensor([[1.0, 1.0]]))
    assert torch.allclose(A_set, torch.tensor([[0.0, 0.0]]))
    A_set2, _, _ = objectives.nested_cut_advantages(torch.tensor([3.0]), rewards)
    assert torch.allclose(A_set2, torch.tensor([[1 - (3 + 1) / 2, 1 - (3 + 1) / 2]]))
    print("  nested-cut advantages match the hand computation")


TESTS = [
    ("T6.nested_cut_advantages_formula", test_nested_cut_advantages_formula),
    ("T6.sampled_tree_support", test_sampled_tree_matches_enumeration_support),
    ("T6.estimator_vs_exact_D1", test_children_and_cut_D1),
    ("T6.estimator_vs_exact_D2", test_children_beams_and_cut_D2),
]

if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(common.run_tests(TESTS, sys.argv[1:]))
