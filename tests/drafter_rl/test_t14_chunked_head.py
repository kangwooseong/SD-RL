"""T14: the chunked LM head (vispec.drafter_rl.unroll.ChunkedHead and helpers) matches a naive head
in value and passes torch.autograd.gradcheck in fp64 for f and W, with chunk sizes that do not
divide the row count; head_topk and checkpointed_rows match their naive counterparts.

Run from the repository root (CPU):
    CUDA_VISIBLE_DEVICES="" .venv/bin/python tests/drafter_rl/test_t14_chunked_head.py
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch  # noqa: E402

from tests.drafter_rl import common  # noqa: E402
from vispec.drafter_rl import unroll  # noqa: E402

R, H, V, G = 7, 5, 11, 3


def _inputs(seed=0, dtype=torch.float64):
    gen = torch.Generator().manual_seed(seed)
    f = torch.randn(R, H, generator=gen, dtype=dtype)
    W = torch.randn(V, H, generator=gen, dtype=dtype)
    index = torch.randint(0, V, (R, G), generator=gen)
    return f, W, index


def _naive(f, W, index):
    logits = f @ W.t()
    return torch.logsumexp(logits, dim=-1), logits.gather(1, index)


def test_values_match_naive():
    f, W, index = _inputs()
    lse_n, picked_n = _naive(f, W, index)
    for chunk in (1, 2, 3, 7, 100):
        lse, picked = unroll.head_lse_gather(f, W, index, chunk=chunk)
        assert lse.dtype == torch.float64 and torch.allclose(lse, lse_n, atol=1e-12) and torch.allclose(picked, picked_n, atol=1e-12), chunk
        lp = unroll.head_logprobs(f, W, index, chunk=chunk)
        assert torch.allclose(lp, torch.log_softmax(f @ W.t(), dim=-1).gather(1, index), atol=1e-12)
        values, indices = unroll.head_topk(f, W, 4, chunk=chunk)
        top = torch.topk(f @ W.t(), 4, dim=-1)
        assert torch.equal(indices, top.indices) and torch.allclose(values, top.values, atol=1e-12)
    # fp32 inputs give fp32 outputs; the matmul can run in another dtype
    f32, W32, _ = _inputs(dtype=torch.float32)
    lse32, _ = unroll.head_lse_gather(f32, W32, index, chunk=3)
    assert lse32.dtype == torch.float32 and torch.allclose(lse32, _naive(f32, W32, index)[0], atol=1e-5)
    lse_h, _ = unroll.head_lse_gather(f32, W32, index, chunk=3, compute_dtype=torch.float16)
    assert lse_h.dtype == torch.float32 and torch.allclose(lse_h, lse32, atol=5e-2)
    print("  lse / gather / log-prob / top-k equal the naive head for chunk sizes 1, 2, 3, 7, 100")


def test_gradcheck_fp64():
    f, W, index = _inputs(seed=1)
    f = f.requires_grad_(True)
    W = W.requires_grad_(True)
    for chunk in (2, 7):
        ok = torch.autograd.gradcheck(lambda a, b: unroll.ChunkedHead.apply(a, b, index, chunk, None), (f, W), eps=1e-6, atol=1e-8, rtol=1e-6)
        assert ok, f"gradcheck failed at chunk {chunk}"
        ok2 = torch.autograd.gradcheck(lambda a: unroll.head_logprobs(a, W.detach(), index, chunk=chunk).sum(), (f,), eps=1e-6, atol=1e-8)
        assert ok2
    # analytic comparison of a composite loss against the naive autograd graph
    f2 = f.detach().clone().requires_grad_(True)
    W2 = W.detach().clone().requires_grad_(True)
    lse, picked = unroll.head_lse_gather(f2, W2, index, chunk=3)
    weights = torch.linspace(-1, 1, R, dtype=torch.float64)
    loss = (weights * lse).sum() + (picked * torch.arange(G, dtype=torch.float64)).sum()
    loss.backward()
    f3 = f.detach().clone().requires_grad_(True)
    W3 = W.detach().clone().requires_grad_(True)
    lse_n, picked_n = _naive(f3, W3, index)
    ((weights * lse_n).sum() + (picked_n * torch.arange(G, dtype=torch.float64)).sum()).backward()
    assert torch.allclose(f2.grad, f3.grad, atol=1e-12) and torch.allclose(W2.grad, W3.grad, atol=1e-12)
    # a frozen head gets no gradient and the function still works
    Wf = W.detach().clone()
    f4 = f.detach().clone().requires_grad_(True)
    unroll.head_logprobs(f4, Wf, index, chunk=4).sum().backward()
    assert Wf.grad is None and f4.grad is not None
    print("  gradcheck (fp64) passes for f and W at chunks 2 and 7; composite-loss gradients equal the naive graph")


def test_checkpointed_rows():
    f, W, index = _inputs(seed=2)
    p = torch.softmax(torch.randn(R, V, dtype=torch.float64, generator=torch.Generator().manual_seed(5)), dim=-1)

    def tvd(f_c, p_c):
        return (torch.softmax(f_c @ W.t(), dim=-1) - p_c).abs().sum()

    fa = f.clone().requires_grad_(True)
    la = unroll.checkpointed_rows(tvd, fa, p, chunk=3)
    la.backward()
    fb = f.clone().requires_grad_(True)
    lb = tvd(fb, p)
    lb.backward()
    assert torch.allclose(la, lb, atol=1e-12) and torch.allclose(fa.grad, fb.grad, atol=1e-12)
    assert float(unroll.checkpointed_rows(tvd, f[:0], p[:0], chunk=3)) == 0.0
    print("  checkpointed_rows: chunked + recomputed loss and gradient equal the plain computation")


TESTS = [
    ("T14.values_match_naive", test_values_match_naive),
    ("T14.gradcheck_fp64", test_gradcheck_fp64),
    ("T14.checkpointed_rows", test_checkpointed_rows),
]

if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(common.run_tests(TESTS, sys.argv[1:]))
