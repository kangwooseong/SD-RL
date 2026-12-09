"""CPU checks of vispec/dvlm/decode.py on the tiny stand-in dLLM (tests/dvlm/tiny.py), PREREG section 10:
termination, at least one commit per step, stop-position exclusion, suffix protection, replay
reproduces the output, exact == cached when refresh = 1, cache mechanics, and the port's equivalence
with line-by-line transcriptions of the two released loops (modeling_llada.py:1302 generate_with_embeds
with steps = gen_length, i.e. B0, and fast_dllm_hook.py:174 _fast_generate_with_embeds with the (n+1)
rule at refresh intervals 1 and 4).

Run from the repository root:
    CUDA_VISIBLE_DEVICES="" vispec_data/dvlm/venv/bin/python tests/dvlm/test_decode_loop.py [substring ...]
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import json  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from tests.dvlm import common, tiny  # noqa: E402
from vispec.dvlm import decode as D  # noqa: E402
from vispec.dvlm import policies as P  # noqa: E402

common.limit_threads(1)
L = 24
MODEL = tiny.tiny_model()
PROMPTS = tiny.TinyPrompts(n=8, seed=0, model=MODEL)
STOP = PROMPTS.stop_sequences
FORBIDDEN = list(MODEL.forbidden_ids)  # the hook's forbidden ids (-inf at masked positions; the softmax normaliser)


def argmax_d1(logits, mask_index, mask_id):
    """torch.argmax with the mask id excluded at masked positions only: the decoder's one deviation from the
    released loops (IMPLEMENTATION_NOTES D1; review defect 7: the normaliser of x0_p stays the hook's)."""
    lg = logits.clone()
    lg[..., mask_id] = torch.where(mask_index, -float("inf"), lg[..., mask_id])
    return torch.argmax(lg, dim=-1)


def run(i, policy, **kw):
    kw.setdefault("stop_sequences", STOP)
    return D.decode(MODEL, PROMPTS.prompt(i), policy, L, **kw)


# --------------------------------------------------------------------------- transcriptions of the released loops
def get_num_transfer_tokens(mask_index, steps):
    """modeling_llada.py:1196-1215 / fast_dllm_hook.py:460-473."""
    mask_num = mask_index.sum(dim=1, keepdim=True)
    base = mask_num // steps
    remainder = mask_num % steps
    num_transfer_tokens = base.expand(-1, steps).clone()
    if remainder.sum() > 0:
        indices = torch.arange(steps, device=mask_index.device)
        mask = indices.unsqueeze(0) < remainder
        num_transfer_tokens[mask] += 1
    return num_transfer_tokens.to(torch.int64)


def stop_check(x, P, gen_length, stop_tokens, found_stop_seq, stop_position):
    """Hook :336-348 (the plain loop :1463-1483 is the same scan)."""
    generated_part = x[0, P:P + gen_length]
    for stop_seq in stop_tokens:
        if not isinstance(stop_seq, list):
            stop_seq = [stop_seq]
        for start_idx in range(generated_part.size(0) - len(stop_seq) + 1):
            if torch.all(generated_part[start_idx:start_idx + len(stop_seq)] == torch.tensor(stop_seq, device=x.device)):
                current_position = P + start_idx
                if not found_stop_seq or current_position < stop_position:
                    stop_position = current_position
                    found_stop_seq = True
                break
        if found_stop_seq:
            break
    return found_stop_seq, stop_position


def plain_loop(model, inputs_embeds, steps, gen_length, block_length, stop_tokens, forbidden, mask_id):
    """modeling_llada.py:1302-1495 generate_with_embeds (temperature 0, cfg 0, low_confidence, no suffix)."""
    P = inputs_embeds.shape[1]
    total_length = P + gen_length
    masked_embed = model.embed(torch.tensor([mask_id]))
    x_embeds = masked_embed.repeat(1, total_length, 1)
    x_embeds[:, :P] = inputs_embeds.clone()
    x = torch.full((1, total_length), mask_id, dtype=torch.long)
    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length
    assert steps % num_blocks == 0
    steps = steps // num_blocks
    stop_position = P + gen_length
    found_stop_seq = False
    nfe = 0
    for num_block in range(num_blocks):
        block_start = P + num_block * block_length
        block_end = P + (num_block + 1) * block_length
        if found_stop_seq and stop_position <= block_start:
            break
        block_embeds = x_embeds[:, block_start:block_end]
        block_mask_index = torch.all(torch.abs(block_embeds - masked_embed) < 1e-5, dim=2)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)
        for i in range(steps):
            mask_index = torch.all(torch.abs(x_embeds - masked_embed) < 1e-5, dim=2)
            if found_stop_seq:
                pre_stop_masks = mask_index[0, P:stop_position]
                if not pre_stop_masks.any():
                    break
            current_block_masks = mask_index[0, block_start:block_end]
            if not current_block_masks.any():
                break
            logits, _ = model.forward(x_embeds)
            nfe += 1
            for token_id in forbidden:
                logits[:, :, token_id] = torch.where(mask_index, -float("inf"), logits[:, :, token_id])
            x0 = argmax_d1(logits, mask_index, mask_id)
            p = F.softmax(logits.to(torch.float64), dim=-1)
            x0_p = torch.squeeze(torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1)
            if found_stop_seq:
                x0_p[:, stop_position:] = -np.inf
            else:
                x0_p[:, block_end:] = -np.inf
            x0_embeds = model.embed(x0)
            x0_embeds = torch.where(mask_index.unsqueeze(-1).expand_as(x_embeds), x0_embeds, x_embeds)
            x0 = torch.where(mask_index, x0, x)
            confidence = torch.where(mask_index, x0_p, -np.inf)
            transfer_index = torch.zeros_like(x0, dtype=torch.bool)
            for j in range(confidence.shape[0]):
                _, select_index = torch.topk(confidence[j], k=num_transfer_tokens[j, i])
                transfer_index[j, select_index] = True
            x_embeds[transfer_index] = x0_embeds[transfer_index]
            x[transfer_index] = x0[transfer_index]
            found_stop_seq, stop_position = stop_check(x, P, gen_length, stop_tokens, found_stop_seq, stop_position)
    out = x[:, P:stop_position] if found_stop_seq else x[:, P:P + gen_length]
    return out[0].tolist(), nfe


def hook_loop(model, inputs_embeds, gen_length, block_length, stop_tokens, forbidden, mask_id, threshold, prefix_refresh_interval):
    """fast_dllm_hook.py:174-365 _fast_generate_with_embeds with threshold = f (cfg 0, T 0, no suffix)."""
    P = inputs_embeds.shape[1]
    total_length = P + gen_length
    masked_embed = model.embed(torch.tensor([mask_id]))
    x_embeds = masked_embed.repeat(1, total_length, 1)
    x_embeds[:, :P] = inputs_embeds.clone()
    x = torch.full((1, total_length), mask_id, dtype=torch.long)
    num_blocks = gen_length // block_length
    stop_position = P + gen_length
    found_stop_seq = False
    nfe, commits = 0, []
    for num_block in range(num_blocks):
        block_start = P + num_block * block_length
        block_end = P + (num_block + 1) * block_length
        if found_stop_seq and stop_position <= block_start:
            break
        i = 0
        while True:
            mask_index = torch.all(torch.abs(x_embeds - masked_embed) < 1e-5, dim=2)
            if found_stop_seq:
                pre_stop_masks = mask_index[0, P:stop_position]
                if not pre_stop_masks.any():
                    break
            current_block_masks = mask_index[0, block_start:block_end]
            if not current_block_masks.any():
                break
            if i % prefix_refresh_interval == 0:
                fast_dllm_cache = []
                logits, _ = model.forward(x_embeds, fast_dllm_cache)
                fast_dllm_cache = model.slice_cache(fast_dllm_cache, block_start)
            else:
                logits, _ = model.forward(x_embeds[:, block_start:], fast_dllm_cache)
            nfe += 1
            if i % prefix_refresh_interval == 0:
                for token_id in forbidden:
                    logits[:, :, token_id] = torch.where(mask_index, -float("inf"), logits[:, :, token_id])
            else:
                for token_id in forbidden:
                    logits[:, :, token_id] = torch.where(mask_index[:, block_start:], -float("inf"), logits[:, :, token_id])
            if i % prefix_refresh_interval == 0:
                x0, transfer_index = get_transfer_index(logits, mask_index, x, found_stop_seq, stop_position, block_end, threshold, mask_id)
                x0_embeds = model.embed(x0)
                x0_embeds = torch.where(mask_index.unsqueeze(-1).expand_as(x_embeds), x0_embeds, x_embeds)
                x_embeds[transfer_index] = x0_embeds[transfer_index]
                x[transfer_index] = x0[transfer_index]
                commits.append(sorted((transfer_index[0].nonzero().flatten() - P).tolist()))
            else:
                x0, transfer_index = get_transfer_index(logits, mask_index[:, block_start:], x[:, block_start:],
                                                        found_stop_seq, stop_position - block_start, block_end - block_start, threshold,
                                                        mask_id)
                x0_embeds = model.embed(x0)
                x0_embeds = torch.where(mask_index[:, block_start:].unsqueeze(-1).expand_as(x_embeds[:, block_start:]),
                                        x0_embeds, x_embeds[:, block_start:])
                x_embeds[:, block_start:][transfer_index] = x0_embeds[transfer_index]
                x[:, block_start:][transfer_index] = x0[transfer_index]
                commits.append(sorted((transfer_index[0].nonzero().flatten() + block_start - P).tolist()))
            found_stop_seq, stop_position = stop_check(x, P, gen_length, stop_tokens, found_stop_seq, stop_position)
            i += 1
    out = x[:, P:stop_position] if found_stop_seq else x[:, P:P + gen_length]
    return out[0].tolist(), nfe, commits


def get_transfer_index(logits, mask_index, x, found_stop_seq, stop_position, block_end, threshold, mask_id):
    """fast_dllm_hook.py:392-447 (temperature 0, low_confidence, suffix_len 0; argmax with D1)."""
    x0 = argmax_d1(logits, mask_index, mask_id)
    p = F.softmax(logits.to(torch.float64), dim=-1)
    x0_p = torch.squeeze(torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1)
    if found_stop_seq:
        x0_p[:, stop_position:] = -np.inf
    else:
        x0_p[:, block_end:] = -np.inf
    x0 = torch.where(mask_index, x0, x)
    confidence = torch.where(mask_index, x0_p, -np.inf)
    transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)
    num_transfer_tokens = mask_index.sum(dim=1, keepdim=True)
    for j in range(confidence.shape[0]):
        ns = list(range(1, num_transfer_tokens[j] + 1))
        es = [threshold / (n + 1) for n in ns]
        threshs = [1 - e for e in es]
        threshs[0] = -1
        sorted_confidence = torch.sort(confidence[j][mask_index[j]], dim=-1, descending=True)[0]
        assert len(sorted_confidence) == len(threshs)
        for top_i in range(len(threshs)):
            if sorted_confidence[top_i] < threshs[top_i]:
                break
        if top_i == 0 or top_i == len(threshs) - 1:
            top_i += 1
        _, select_index = torch.topk(confidence[j], k=top_i)
        transfer_index[j, select_index] = True
    return x0, transfer_index


# --------------------------------------------------------------------------- tests
def _check_invariants(res, policy_name):
    assert res.nfe == len(res.records), f"{policy_name}: nfe {res.nfe} != {len(res.records)} records"
    assert 1 <= res.nfe <= L, f"{policy_name}: nfe {res.nfe} out of [1, {L}]"
    assert MODEL.mask_id not in res.output_ids, f"{policy_name}: mask id in the output"
    seen = set()
    for r in res.records:
        assert len(r["commit"]) >= 1, f"{policy_name}: a step with no commit"
        assert len(r["commit"]) == len(r["commit_tokens"]) == len(r["commit_conf"])
        assert not (set(r["commit"]) & seen), f"{policy_name}: a position committed twice"
        seen |= set(r["commit"])
        if r["found_stop_before"]:
            assert max(r["commit"]) < r["stop_position_before"], f"{policy_name}: commit at/after stop_position"
    if res.found_stop:
        assert len(res.output_ids) == res.stop_position
        assert seen >= set(range(res.stop_position)), "positions before the stop left uncommitted"
        assert res.window_final[res.stop_position] == MODEL.eos_id
    else:
        assert len(res.output_ids) == L and seen == set(range(L))


def test_termination_and_guarantees():
    policies = [("b0", P.SequentialPolicy()), ("factor1", P.FactorPolicy(1.0)), ("factor2", P.FactorPolicy(2.0)),
                ("thr0.5", P.ThresholdPolicy(0.5)), ("topk4", P.TopKPolicy(4)), ("eb0.1", P.EBSamplerPolicy(0.1)),
                ("margin0.5", P.MarginPolicy(0.5)), ("l2r0.5", P.L2RPrefixPolicy(0.5)), ("anti4", P.AntiPolicy(4)),
                ("random2", P.RandomKPolicy(2)), ("schedule12", P.SchedulePolicy(12))]
    n_stop = 0
    for name, pol in policies:
        for mode, refresh in (("exact", 1), ("cached", 4)):
            for i in range(len(PROMPTS)):
                res = run(i, pol, mode=mode, refresh_interval=refresh)
                _check_invariants(res, f"{name}/{mode}{refresh}/p{i}")
                n_stop += int(res.found_stop)
                if mode == "cached":
                    assert [r["refresh"] for r in res.records] == [(t % refresh == 0) for t in range(res.nfe)]
                else:
                    assert all(r["refresh"] for r in res.records)
    assert n_stop > 0, "no prompt ever reached the stop token; the stop path was not exercised"
    print(f"  {len(policies)} policies x 2 modes x {len(PROMPTS)} prompts: invariants hold, {n_stop} runs stopped early")


def test_b0_equals_plain_loop():
    for i in range(len(PROMPTS)):
        pr = PROMPTS.prompt(i)
        ref, nfe_ref = plain_loop(MODEL, pr.prompt_embeds, L, L, L, STOP, FORBIDDEN, MODEL.mask_id)
        res = run(i, P.SequentialPolicy())
        assert res.output_ids == ref, f"prompt {i}: B0 {res.output_ids} != plain loop {ref}"
        assert res.nfe == nfe_ref
        # the plain loop with a 2-token schedule == SchedulePolicy(L // 2)
        ref2, nfe2 = plain_loop(MODEL, pr.prompt_embeds, L // 2, L, L, STOP, FORBIDDEN, MODEL.mask_id)
        res2 = run(i, P.SchedulePolicy(L // 2))
        assert res2.output_ids == ref2 and res2.nfe == nfe2, f"prompt {i}: schedule port differs"
        # two blocks of L/2 with steps = L/2 (1 per step)
        ref3, nfe3 = plain_loop(MODEL, pr.prompt_embeds, L, L, L // 2, STOP, FORBIDDEN, MODEL.mask_id)
        res3 = run(i, P.SchedulePolicy(L // 2), block_length=L // 2)
        assert res3.output_ids == ref3 and res3.nfe == nfe3, f"prompt {i}: two-block port differs"
    print(f"  B0 / schedule / two-block outputs equal the transcription of generate_with_embeds on {len(PROMPTS)} prompts")


def test_factor_equals_hook_loop():
    n_steps = 0
    for f in (0.5, 1.0, 2.0):
        for refresh in (1, 4):
            for i in range(len(PROMPTS)):
                pr = PROMPTS.prompt(i)
                ref, nfe_ref, commits_ref = hook_loop(MODEL, pr.prompt_embeds, L, L, STOP, FORBIDDEN, MODEL.mask_id, f, refresh)
                res = run(i, P.FactorPolicy(f), mode="cached", refresh_interval=refresh)
                assert res.output_ids == ref, f"f={f} refresh={refresh} prompt {i}: {res.output_ids} != {ref}"
                assert res.nfe == nfe_ref, f"f={f} refresh={refresh} prompt {i}: nfe {res.nfe} != {nfe_ref}"
                ours = [sorted(r["commit"]) for r in res.records]
                # the hook may "commit" a -inf position through its +1 quirk; the decoder drops it (n_dropped)
                if res.n_dropped == 0:
                    assert ours == commits_ref, f"f={f} refresh={refresh} prompt {i}: commit sets differ"
                n_steps += res.nfe
    print(f"  factor rule in cached mode equals the transcription of _fast_generate_with_embeds ({n_steps} steps compared)")


def test_confidence_uses_the_hook_normaliser():
    """Review defect 7: x0_p, which every rule, threshold and classifier reads, is p(x0) under the hook's softmax
    normaliser (only the hook's forbidden ids at -inf at masked positions, fast_dllm_hook.py:304-310, :399); the
    mask id is excluded from the argmax only (D1). Bitwise on a full forward of every tiny prompt (also mid-run),
    for decode.Decoder and oracle.make_state (x0, confidence, p_ystar); the old normaliser (mask id removed from
    the softmax too) differs on these states, so the check discriminates."""
    from vispec.dvlm import oracle as O
    from vispec.dvlm import run as R

    n_states = n_old_differs = n_mask_argmax = 0
    for i in range(len(PROMPTS)):
        pr = PROMPTS.prompt(i)
        dec = D.Decoder(MODEL, pr, L, stop_sequences=STOP)
        st = dec.start()
        fwd = O.window_forward(MODEL, pr)
        for k in range(4):
            if st is None:
                break
            logits, _ = MODEL.forward(dec.x_embeds)
            lw = logits[0, dec.P:dec.P + L].clone()
            mask = st.mask
            n_mask_argmax += int((mask & (torch.argmax(lw, dim=-1) == MODEL.mask_id)).sum())
            for tid in MODEL.forbidden_ids:
                lw[:, tid] = torch.where(mask, -float("inf"), lw[:, tid])
            x0 = argmax_d1(lw, mask, MODEL.mask_id)
            p = F.softmax(lw.to(torch.float64), dim=-1)
            want = p.gather(1, x0[:, None]).squeeze(1)
            e = st.eligible
            assert torch.equal(st.x0[e], x0[e]) and torch.equal(st.x0_p[e], want[e]), (i, k)
            old = lw.clone()
            old[:, MODEL.mask_id] = torch.where(mask, -float("inf"), old[:, MODEL.mask_id])
            p_old = F.softmax(old.to(torch.float64), dim=-1).gather(1, x0[:, None]).squeeze(1)
            n_old_differs += int(bool(((p_old[e] - want[e]).abs() > 1e-9 * want[e]).any()))
            # the oracle state of the same window: same argmax and confidence; p_ystar from the decode state's
            # logits (run.p_ystar_torch, the DAgger relabel's input) equals the oracle's
            ys = torch.where(mask, x0, st.x)
            ost = O.make_state(fwd, st.x.clone(), k, MODEL.mask_id, MODEL.eos_id, ystar=ys, forbidden_ids=MODEL.forbidden_ids)
            assert torch.equal(ost.x0[e], x0[e]) and torch.allclose(ost.conf[e], want[e], rtol=1e-12, atol=0), (i, k)
            supp = O.support(ys, MODEL.mask_id, MODEL.eos_id)
            sel = mask & supp
            py = R.p_ystar_torch(st.logits, ys, mask, MODEL.mask_id)
            assert torch.allclose(py[sel], ost.p_ystar[sel], rtol=1e-12, atol=0) and torch.allclose(py[sel], want[sel], rtol=1e-12, atol=0)
            n_states += 1
            st = dec.step(P.TopKPolicy(2).select(st))
    assert n_states >= 20 and n_old_differs == n_states, (n_states, n_old_differs)
    # the D1 helpers on hand-made rows: the excluded id is skipped only in the selected rows, without renormalising
    lg = torch.tensor([[0.0, 5.0, 1.0], [3.0, 1.0, 2.0], [0.0, 5.0, 1.0]])
    rows = torch.tensor([True, False, False])
    assert D.argmax_excluding(lg, 1, rows).tolist() == [2, 0, 1] and lg[0, 1] == 5.0
    pm = torch.tensor([[0.1, 0.6, 0.3], [0.5, 0.2, 0.3], [0.1, 0.6, 0.3]], dtype=torch.float64)
    assert torch.allclose(D.top2_margin(pm, 1, rows), torch.tensor([0.2, 0.2, 0.3], dtype=torch.float64))
    assert torch.allclose(D.top2_margin(pm), torch.tensor([0.3, 0.2, 0.3], dtype=torch.float64))
    print(f"  x0_p = hook-normaliser p(x0) bitwise on {n_states} states (decoder and oracle); the mask-excluded "
          f"normaliser differs on {n_old_differs}; raw argmax was the mask id at {n_mask_argmax} masked positions (D1)")


def test_exact_equals_cached_refresh1():
    for name, pol in (("b0", P.SequentialPolicy()), ("factor1", P.FactorPolicy(1.0)), ("topk3", P.TopKPolicy(3))):
        for i in range(len(PROMPTS)):
            a = run(i, pol, mode="exact")
            b = run(i, pol, mode="cached", refresh_interval=1)
            assert a.output_ids == b.output_ids and a.nfe == b.nfe
            for ra, rb in zip(a.records, b.records):
                assert ra["commit"] == rb["commit"] and ra["commit_tokens"] == rb["commit_tokens"]
                assert ra["commit_conf"] == rb["commit_conf"], "confidences differ bitwise between exact and refresh-1"
            for k in a.arrays:
                if k.startswith("s"):
                    assert np.array_equal(a.arrays[k], b.arrays[k]), f"array {k} differs"
    print("  exact mode == cached mode with refresh 1 (outputs, commit sets, confidences, arrays)")


def test_cache_mechanics():
    """A fresh cache sliced at block_start + an incremental forward over the block reproduces the full
    forward's block logits; an incremental step after a commit differs from the exact logits (stale)."""
    pr = PROMPTS.prompt(0)
    dec = D.Decoder(MODEL, pr, L, mode="cached", refresh_interval=4, stop_sequences=STOP)
    st = dec.start()
    P0 = dec.P
    cache = []
    full, _ = MODEL.forward(dec.x_embeds, cache)
    assert len(cache) == len(MODEL.layers) and cache[0][0].shape[-2] == dec.T
    sliced = MODEL.slice_cache(cache, P0)
    assert sliced[0][0].shape[-2] == P0
    inc, _ = MODEL.forward(dec.x_embeds[:, P0:], sliced)
    assert torch.allclose(inc[0], full[0, P0:], atol=1e-5), "incremental forward with a fresh cache != full forward"
    # after one commit the cached step is stale: logits differ from the exact ones somewhere
    st = dec.step(P.SequentialPolicy().select(st))
    assert st is not None and not st.refresh
    exact_logits, _ = MODEL.forward(dec.x_embeds)
    ex = exact_logits[0, P0:P0 + L]
    finite = torch.isfinite(st.logits) & torch.isfinite(ex)
    diff = (st.logits[finite] - ex[finite]).abs().max()
    assert diff > 1e-6, "an incremental step with a stale prefix cache should differ from the exact forward"
    n_diff = 0
    for i in range(len(PROMPTS)):
        a = run(i, P.FactorPolicy(1.0), mode="exact")
        b = run(i, P.FactorPolicy(1.0), mode="cached", refresh_interval=4)
        n_diff += int(a.output_ids != b.output_ids)
    print(f"  cache slice/concat verified; stale-cache logits differ (max {float(diff):.3g}); "
          f"refresh-4 outputs differ from exact on {n_diff}/{len(PROMPTS)} prompts")


def test_stop_position_exclusion():
    # natural stops
    stopped = [(i, run(i, P.SequentialPolicy())) for i in range(len(PROMPTS))]
    stopped = [(i, r) for i, r in stopped if r.found_stop]
    assert stopped, "need at least one natural stop"
    for i, r in stopped:
        first = next(t for t, rec in enumerate(r.records) if rec["found_stop"])
        for rec in r.records[first + 1:]:
            assert rec["found_stop_before"] and max(rec["commit"]) < rec["stop_position_before"]
            assert rec["stop_position_before"] >= r.stop_position  # the stop only moves earlier
        assert all(tok != MODEL.eos_id for tok in r.output_ids)
    # forced stop: write EOS at window position 5 at step 0, then the loop must fill 0..4 only
    pr = PROMPTS.prompt(3)
    dec = D.Decoder(MODEL, pr, L, stop_sequences=STOP)
    st = dec.start()
    sel = torch.zeros(L, dtype=torch.bool)
    sel[5] = True
    toks = st.x0.clone()
    toks[5] = MODEL.eos_id
    st = dec.step(D.Decision(select=sel, tokens=toks))
    assert dec.found_stop and dec.stop_position - dec.P == 5
    assert st is not None and st.stop_position == 5 and st.n_eligible == 5
    assert bool((st.conf[5:] == -float("inf")).all()) and bool((st.conf[:5] > -float("inf")).all())
    pol = P.TopKPolicy(2)
    while st is not None:
        sel = pol.select(st)
        assert int(sel[5:].sum()) == 0
        st = dec.step(sel)
    res = dec.result()
    assert res.nfe == 1 + 3 and len(res.output_ids) == 5 and res.n_written == 1
    assert res.records[0]["written"] == [5]
    assert all(tok == MODEL.mask_id for tok in res.window_final[6:]), "positions after the stop must stay masked"
    print(f"  {len(stopped)} natural stops and a forced stop at position 5: no commit at/after stop_position")


def test_suffix_protection():
    suffix = [7, 8]
    pr = PROMPTS.prompt(1, suffix_ids=suffix)
    res = D.decode(MODEL, pr, P.FactorPolicy(1.0), L, stop_sequences=STOP)
    assert res.output_ids[-2:] == suffix
    assert all(max(r["commit"]) < L for r in res.records)
    res_c = D.decode(MODEL, pr, P.FactorPolicy(1.0), L, mode="cached", refresh_interval=4, stop_sequences=STOP)
    assert res_c.output_ids[-2:] == suffix
    print("  suffix tokens are kept and never selected (exact and cached)")


def test_dropped_and_min_one():
    class Bad(D.CommitPolicy):
        name = "bad"

        def select(self, state):
            return torch.zeros(state.L, dtype=torch.bool)  # empty set: the decoder must commit argmax c

    class Outside(D.CommitPolicy):
        name = "outside"

        def select(self, state):
            sel = torch.zeros(state.L, dtype=torch.bool)
            sel[:] = True  # everything, including ineligible positions
            return sel

    r = run(2, Bad())
    assert r.n_forced_min_one == r.nfe and all(len(rec["commit"]) == 1 for rec in r.records)
    b0 = run(2, P.SequentialPolicy())
    assert r.output_ids == b0.output_ids, "the at-least-one fallback must equal B0"
    r2 = run(2, Outside())
    assert r2.nfe == 1 and set(r2.records[0]["commit"]) == set(range(L))
    # ineligible positions after a forced stop are dropped
    pr = PROMPTS.prompt(2)
    dec = D.Decoder(MODEL, pr, L, stop_sequences=STOP)
    st = dec.start()
    sel = torch.zeros(L, dtype=torch.bool)
    sel[3] = True
    toks = st.x0.clone()
    toks[3] = MODEL.eos_id
    st = dec.step(D.Decision(sel, toks))
    st = dec.step(Outside().select(st))
    assert dec.records[1]["n_dropped"] == L - 3 and sorted(dec.records[1]["commit"]) == [0, 1, 2]  # 21: committed pos 3 + 20 after the stop
    print("  empty selection -> argmax fallback (== B0); ineligible positions dropped and counted")


def test_replay_reproduces():
    for name, pol in (("b0", P.SequentialPolicy()), ("factor1", P.FactorPolicy(1.0)), ("random2", P.RandomKPolicy(2))):
        for i in range(len(PROMPTS)):
            a = run(i, pol)
            for mode in ("written", "all", "none"):
                b = D.replay(MODEL, PROMPTS.prompt(i), a.records, L, tokens=mode, stop_sequences=STOP)
                assert b.output_ids == a.output_ids, f"{name} p{i} replay({mode}) differs"
                assert b.nfe == a.nfe and b.commit_sets() == a.commit_sets()
                assert b.policy["mismatches"] == 0 and b.policy["steps_used"] == a.nfe
    # an oracle-like run that writes foreign tokens at some positions (forced commits) replays too
    class Writer(D.CommitPolicy):
        name = "writer"

        def select(self, state):
            sel = torch.zeros(state.L, dtype=torch.bool)
            pos = state.eligible.nonzero().flatten()
            sel[pos[:2]] = True
            toks = state.x0.clone()
            toks[pos[0]] = (int(state.x0[pos[0]]) + 1) % 60 + 1  # a different, legal token
            return D.Decision(sel, toks)

    a = run(4, Writer())
    assert a.n_written == a.nfe
    b = D.replay(MODEL, PROMPTS.prompt(4), a.records, L, tokens="written", stop_sequences=STOP)
    assert b.output_ids == a.output_ids and b.policy["mismatches"] == 0
    # replay with positions only cannot reproduce the written tokens: mismatches are reported, output differs
    c = D.replay(MODEL, PROMPTS.prompt(4), a.records, L, tokens="none", stop_sequences=STOP)
    assert c.output_ids != a.output_ids
    print("  replay (written / all / none) reproduces logged runs; forced writes replay via the written list")


def test_determinism_and_logs():
    with common.tmp_dir() as d:
        jsonl = os.path.join(d, "b0.jsonl")
        npz_dir = os.path.join(d, "npz")
        results = []
        for rep in range(2):
            res = run(0, P.FactorPolicy(1.0))
            results.append(res)
            if rep == 0:
                path = D.write_log(res, jsonl, npz_dir, extra={"set": "tiny", "arm": "factor1"})
        a, b = results
        assert a.output_ids == b.output_ids and a.records == b.records or (
            a.output_ids == b.output_ids and all(ra["commit"] == rb["commit"] for ra, rb in zip(a.records, b.records)))
        for k in a.arrays:
            assert np.array_equal(a.arrays[k], b.arrays[k]), f"{k} not deterministic"
        rows = D.read_jsonl(jsonl)
        assert len(rows) == 1 and rows[0]["sample_id"] == a.sample_id and rows[0]["arm"] == "factor1"
        assert rows[0]["nfe"] == a.nfe and rows[0]["output_ids"] == a.output_ids and len(rows[0]["steps"]) == a.nfe
        json.dumps(rows[0])  # serialisable
        z = np.load(path)
        for t in range(a.nfe):
            n = len(z[f"s{t}_pos"])
            assert n == a.records[t]["n_masked"]
            assert z[f"s{t}_x0"].shape == (n,) and z[f"s{t}_x0_p"].dtype == np.float32
            assert z[f"s{t}_entropy"].shape == (n,) and z[f"s{t}_margin"].shape == (n,)
            assert z[f"s{t}_hproj"].shape == (n, 64) and z[f"s{t}_hproj"].dtype == np.float32
        full = sorted(int(k[5:-4]) for k in z.files if k.startswith("fullh") and k.endswith("_pos"))
        assert len(full) == min(8, a.nfe), f"expected {min(8, a.nfe)} sampled full-hidden steps, got {full}"
        for t in full:
            assert z[f"fullh{t}_hidden"].shape == (len(z[f"fullh{t}_pos"]), MODEL.hidden_size)
            assert np.array_equal(z[f"fullh{t}_pos"], z[f"s{t}_pos"])
        # the projection is the fixed-seed matrix applied to the logged hidden rows
        Pm = D.projection_matrix(MODEL.hidden_size, 64, 0)
        t = full[0]
        assert np.allclose(z[f"fullh{t}_hidden"] @ Pm, z[f"s{t}_hproj"], atol=1e-4)
        # arrays of x0_p agree with the record's commit confidences
        t = 0
        pos = list(z["s0_pos"])
        for p_, c in zip(a.records[0]["commit"], a.records[0]["commit_conf"]):
            assert abs(float(z["s0_x0_p"][pos.index(p_)]) - c) < 1e-6
    print("  two runs identical; jsonl + npz written with the section 2.4 fields; 8 reservoir-sampled hidden steps")


def test_decoder_clone():
    pr = PROMPTS.prompt(5)
    dec = D.Decoder(MODEL, pr, L, stop_sequences=STOP)
    st = dec.start()
    for _ in range(3):
        st = dec.step(P.SequentialPolicy().select(st))
    twin = dec.clone()
    pol = P.TopKPolicy(2)
    s1, s2 = dec.state, twin.state
    while s1 is not None:
        s1 = dec.step(pol.select(s1))
    while s2 is not None:
        s2 = twin.step(pol.select(s2))
    assert dec.result().output_ids == twin.result().output_ids
    # diverging the twin does not touch the original
    dec2 = D.Decoder(MODEL, pr, L, stop_sequences=STOP)
    s = dec2.start()
    twin2 = dec2.clone()
    s_t = twin2.state
    s_t = twin2.step(P.TopKPolicy(5).select(s_t))
    assert dec2.state.n_masked == L and twin2.state is not None and twin2.state.n_masked == L - 5
    print("  clone() gives an independent copy (same continuation, no aliasing)")


TESTS = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]

if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(common.run_tests(TESTS, sys.argv[1:]))
