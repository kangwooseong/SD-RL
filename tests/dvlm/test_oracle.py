"""Oracle tests (PREREG_draft.md §4.3, §4.5, §10) on the tiny stand-in of tests/dvlm/tiny.py (CPU):
O1 output == y* with forced commits counted (and O1 through CORE's decode loop); replay of the logged
O1 commit sets reproduces y* (G0(b)); O1+ NFE <= O1 NFE with a lossless winning chain; O3 is the min
over the harmless members (and O3-matched); O4 converges on the tiny model (per timing) and on a
synthetic chain model; loop invariants; the npz mapping of API_ANALYSIS.md.

Run from the repository root (CPU):
    CUDA_VISIBLE_DEVICES="" vispec_data/dvlm/venv/bin/python tests/dvlm/test_oracle.py [name filter ...]
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import importlib  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from tests.dvlm import common, tiny  # noqa: E402
from vispec.dvlm import decode  # noqa: E402
from vispec.dvlm import oracle as O  # noqa: E402

L = 24
SEEDS = (0, 1, 2)
N_PROMPTS = 8


def _cases():
    """(label, model, fwd, ystar, b0 trace) for every (seed, prompt); memoised."""
    if not hasattr(_cases, "cache"):
        out = []
        for seed in SEEDS:
            m = tiny.tiny_model(seed=seed)
            ps = tiny.TinyPrompts(n=N_PROMPTS, seed=0, model=m)
            for i in range(N_PROMPTS):
                p = ps.prompt(i)
                fwd = O.window_forward(m, p)
                b0 = O.decode_window(fwd, O.SequentialB0(), L, m.mask_id, m.eos_id, forbidden_ids=m.forbidden_ids)
                ys = O.reference_window(b0.tokens, m.mask_id, m.eos_id)  # y* = the B0 output (PREREG 3.3)
                out.append((f"seed{seed}/p{i}", m, p, fwd, ys, b0))
        _cases.cache = out
    return _cases.cache


def test_loop_invariants():
    """Reference loop: >= 1 commit per step, commits only at eligible positions (masked, before the stop),
    the stop position is the first committed eos, termination when M_t is empty, NFE = steps."""
    n_eos = 0
    for label, m, p, fwd, ys, b0 in _cases():
        assert 1 <= b0.nfe <= L, label
        for rec in b0.steps:
            assert rec.n_commit == 1, (label, rec.step, rec.n_commit)
            assert bool((rec.commit & ~rec.eligible).sum() == 0), label
            assert bool((rec.eligible & ~rec.masked).sum() == 0), label
            assert bool((rec.eligible & (torch.arange(L) >= rec.stop_position)).sum() == 0), label
        if b0.eos_committed:
            n_eos += 1
            s = b0.stop_position
            # positions after the stop may hold tokens committed before the eos appeared (hook :355-365
            # truncates the output; nothing is un-committed) but none committed at or after that step
            eos_step = next(t for t, rec in enumerate(b0.steps) if bool(rec.commit[s]) and int(rec.written[0]) == m.eos_id)
            for rec in b0.steps[eos_step + 1:]:
                assert bool((rec.commit & (torch.arange(L) >= s)).sum() == 0), (label, "commit after the stop")
            assert b0.n_tokens == s + 1, label
            assert bool((ys[: s + 1] == b0.tokens[: s + 1]).all()) and bool((ys[s + 1:] == m.mask_id).all()), label
            assert bool(O.support(ys, m.mask_id).sum() == s + 1) and bool((O.support(ys, m.mask_id) == O.support(b0.tokens, m.mask_id, m.eos_id)).all()), label
        else:
            assert bool((b0.tokens != m.mask_id).all()) and b0.nfe == L, label
    assert n_eos >= 3, f"only {n_eos} prompts commit an eos; the stop logic is not exercised"
    print(f"  {len(_cases())} B0 trajectories, {n_eos} with an eos")


def test_o1_output_equals_ystar_and_forced_counted():
    n_forced_prompts = 0
    for label, m, p, fwd, ys, b0 in _cases():
        o1 = O.run_o1(fwd, ys, L, m.mask_id, m.eos_id, forbidden_ids=m.forbidden_ids)
        assert bool((o1.tokens == ys).all()), (label, "O1 output != y*")
        assert o1.nfe <= b0.n_tokens, (label, o1.nfe, b0.n_tokens)
        supp = O.support(ys, m.mask_id)
        forced_total = 0
        for rec in o1.steps:
            safe = rec.eligible & supp & (rec.x0 == ys)
            if bool(rec.forced.any()):
                assert int(rec.forced.sum()) == 1 and rec.n_commit == 1, (label, "forced step commits one position")
                i = int(torch.nonzero(rec.forced)[0, 0])
                assert int(rec.written[0]) == int(ys[i]) and bool(rec.commit[i]), label
                assert bool(safe.sum() == 0), (label, "a forced write although a safe position existed")
                assert int(rec.x0[i]) != int(ys[i]), (label, "the record's x0 must keep the argmax, not the written token")
                forced_total += 1
            else:
                assert bool((rec.commit & ~safe).sum() == 0), (label, "O1 committed an unsafe position")
                assert bool((safe & ~rec.commit).sum() == 0), (label, "O1 left a safe position masked")
        assert o1.forced_commits == forced_total and o1.forced_steps == forced_total, label
        n_forced_prompts += int(forced_total > 0)
    assert n_forced_prompts >= 1, "no prompt needed a forced commit; the counter is not exercised"
    print(f"  O1 == y* on {len(_cases())} prompts; forced commits on {n_forced_prompts} prompt(s)")


def test_o1_through_core_decode_loop():
    """O1Policy is a CommitPolicy of decode.py: the same NFE, commit sets and output as the reference loop."""
    for label, m, p, fwd, ys, b0 in _cases():
        o1 = O.run_o1(fwd, ys, L, m.mask_id, m.eos_id, forbidden_ids=m.forbidden_ids)
        pol = O.O1Policy(ys, m.mask_id)
        res = decode.decode(m, p, pol, gen_length=L, stop_sequences=[[m.eos_id]], log=decode.LogConfig(store_arrays=False, hidden_sample_steps=0))
        assert res.window_final == ys.tolist(), (label, "CORE loop O1 output != y*")
        assert res.nfe == o1.nfe, (label, res.nfe, o1.nfe)
        assert res.commit_sets() == [sorted(torch.nonzero(s.commit).flatten().tolist()) for s in o1.steps], label
        assert res.n_written == o1.forced_commits == pol.forced, (label, res.n_written, o1.forced_commits, pol.forced)
    print(f"  CORE decode.decode(O1Policy) == oracle.run_o1 on {len(_cases())} prompts")


def test_replay_reproduces_ystar():
    """G0(b): replaying the logged O1 commit sets (forced tokens rewritten) reproduces y*."""
    for label, m, p, fwd, ys, b0 in _cases():
        o1 = O.run_o1(fwd, ys, L, m.mask_id, m.eos_id, forbidden_ids=m.forbidden_ids)
        rp = O.replay(fwd, o1, m.mask_id, m.eos_id, forbidden_ids=m.forbidden_ids)
        assert bool((rp.tokens == ys).all()) and rp.nfe == o1.nfe, label
        res = decode.decode(m, p, O.O1Policy(ys, m.mask_id), gen_length=L, stop_sequences=[[m.eos_id]], log=decode.LogConfig(store_arrays=False, hidden_sample_steps=0))
        rp2 = decode.replay(m, p, res.records, L, stop_sequences=[[m.eos_id]], log=decode.LogConfig(store_arrays=False, hidden_sample_steps=0))
        assert rp2.window_final == ys.tolist() and rp2.policy["mismatches"] == 0, (label, rp2.policy)
    print("  replay == y* (oracle.replay and decode.replay)")


def test_o1plus_nfe_le_o1():
    n_strict = 0
    n_b_eval = 0
    for label, m, p, fwd, ys, b0 in _cases():
        o1 = O.run_o1(fwd, ys, L, m.mask_id, m.eos_id, forbidden_ids=m.forbidden_ids)
        op = O.run_o1plus(fwd, ys, L, m.mask_id, m.eos_id, beam=3, forbidden_ids=m.forbidden_ids)
        assert op.nfe <= o1.nfe, (label, op.nfe, o1.nfe)
        assert op.nfe == len(op.trace.steps), label
        supp = O.support(ys, m.mask_id)
        assert bool((op.trace.tokens[supp] == ys[supp]).all()), (label, "O1+ chain is not lossless")
        assert bool((op.trace.tokens[~supp] == m.mask_id).all()), label
        for rec in op.trace.steps:
            safe = rec.eligible & supp & (rec.x0 == ys)
            if bool(rec.forced.any()):
                assert rec.n_commit == 1 and int(rec.forced.sum()) == 1, label
            else:
                assert bool((rec.commit & ~safe).sum() == 0) and rec.n_commit >= 1, label
        assert max(op.beam_sizes) <= 3 and op.beam_sizes[0] == 1, label
        assert op.forwards_total <= 1 + 6 * op.nfe, label
        if op.nfe_greedy is not None:
            assert op.nfe_greedy == o1.nfe, (label, op.nfe_greedy, o1.nfe)
        else:
            assert op.nfe < o1.nfe, label
        n_strict += int(op.nfe < o1.nfe)
        n_b_eval += int(op.forwards_total > op.nfe)  # B children were evaluated
    assert n_b_eval >= len(_cases()) // 2, f"B children evaluated on only {n_b_eval} prompts; the beam is not exercised"
    print(f"  O1+ <= O1 on {len(_cases())} prompts, strictly better on {n_strict}, B children evaluated on {n_b_eval}")


class PlanForward:
    """Synthetic window forward where lookahead pays: at the all-masked window positions 0 and 1 are
    predicted correctly (0 more confident than 1), the rest wrongly; afterwards every position is
    predicted correctly iff position 0 is committed and position 1 is still masked (committing 1 early
    "confuses" the model), else wrongly. O1 commits {0, 1} at step 1 and then needs a forced write per
    position: NFE_O1 = n - 1. O1+'s B child commits only {0}: everything is safe at step 2, NFE_O1+ = 2."""

    def __init__(self, ystar, V=64, mask_id=63):
        self.ystar, self.V, self.mask_id = ystar, V, mask_id
        self.calls = 0

    def __call__(self, x):
        self.calls += 1
        Lw = x.numel()
        logits = torch.zeros(Lw, self.V)
        all_masked = bool((x == self.mask_id).all())
        good = (int(x[0]) == int(self.ystar[0])) and int(x[1]) == self.mask_id
        for i in range(Lw):
            y = int(self.ystar[i])
            if y == self.mask_id:
                tgt, scale = 5, 4.0
            elif all_masked:
                tgt = y if i in (0, 1) else (y + 1) % 60
                scale = {0: 8.0, 1: 6.0}.get(i, 5.0)
            else:
                tgt, scale = (y if good else (y + 1) % 60), 6.0
            logits[i, tgt] = scale
        return logits, None


def test_o1plus_planning_gain_on_plan_model():
    for n in (4, 6, 10):
        ys = torch.full((L,), 63, dtype=torch.long)
        ys[:n] = torch.arange(n) % 50 + 1
        ys[n - 1] = 62
        fwd = PlanForward(ys)
        o1 = O.run_o1(fwd, ys, L, 63, 62)
        assert o1.nfe == n - 1 and o1.forced_commits == n - 2 and bool((o1.tokens == ys).all()), (n, o1.nfe, o1.forced_commits)
        op = O.run_o1plus(fwd, ys, L, 63, 62, beam=3)
        assert op.nfe == 2 and not op.winner_greedy and op.nfe_greedy is None, (n, op.nfe, op.winner_greedy)
        assert bool((op.trace.tokens == ys).all()) and op.trace.forced_commits == 0
        assert [s.n_commit for s in op.trace.steps] == [1, n - 1], [s.n_commit for s in op.trace.steps]
        assert op.forwards_total == 3, op.forwards_total  # root + child A + child B at step 1
        op1 = O.run_o1plus(fwd, ys, L, 63, 62, beam=1)
        assert op1.nfe == o1.nfe and op1.winner_greedy
    print("  O1+ = 2 forwards vs O1 = n - 1 on the planning model (beam 3); beam 1 = O1")


def test_o1plus_beam1_equals_o1():
    """With beam 1 only the greedy chain survives: NFE_O1+ == NFE_O1."""
    for label, m, p, fwd, ys, b0 in _cases()[:8]:
        o1 = O.run_o1(fwd, ys, L, m.mask_id, m.eos_id, forbidden_ids=m.forbidden_ids)
        op = O.run_o1plus(fwd, ys, L, m.mask_id, m.eos_id, beam=1, forbidden_ids=m.forbidden_ids)
        assert op.nfe == o1.nfe and op.winner_greedy, (label, op.nfe, o1.nfe)
    print("  beam 1 reproduces O1")


def test_o3_min_over_harmless():
    members = [{"arm": "o1", "nfe": 40, "harmless": True}, {"arm": "o1plus", "nfe": 35, "harmless": True},
               {"arm": "f1", "nfe": 20, "harmless": False}, {"arm": "tau0.9", "nfe": 38, "harmless": True},
               {"arm": "topk4", "nfe": 25, "harmless": False}]
    assert O.o3_min_nfe(members) == (35.0, "o1plus")
    assert O.o3_min_nfe([("o1", 40, True), ("x", 40, True)]) == (40.0, "o1"), "ties keep the first member"
    assert O.o3_min_nfe([("o1", 40, True), ("f", 10, True)]) == (10.0, "f")
    try:
        O.o3_min_nfe([("f1", 20, False)])
        raise AssertionError("no harmless member must raise")
    except ValueError:
        pass
    tab = O.o3_table({"a": members, "b": [("o1", 12, True)]})
    assert tab == {"a": (35.0, "o1plus"), "b": (12.0, "o1")}
    rows = [("a", members), ("b", [("o1", 12, True), ("f1", 11, False)]), ("c", [("o1", 30, True), ("f1", 5, False)])]
    assert {k: v[:2] for k, v in O.o3_matched(rows, 0.0).items()} == {"a": (35.0, "o1plus"), "b": (12.0, "o1"), "c": (30.0, "o1")}
    r = O.o3_matched(rows, 1 / 3)  # one prompt relaxed: the largest saving is c (30 -> 5)
    assert r["c"] == (5.0, "f1", True) and r["a"][2] is False and r["b"][2] is False, r
    r = O.o3_matched(rows, 2 / 3)  # two: c then a (35 -> 20)
    assert r["c"][2] and r["a"] == (20.0, "f1", True) and r["b"][2] is False, r
    print("  O3 = min over harmless members; O3-matched relaxes the largest savings")


class ChainForward:
    """Synthetic window forward: position i predicts y*[i] iff i == 0 or the window holds y*[i-1] at
    i-1, else the wrong token y*[i]+1 (mod 60); the same rule at committed positions; confidence strictly
    decreasing in i. B0 commits left to right (NFE_B0 = |support|); O1 / O4 commit one new correct position
    per step from the left: NFE = |support| for O1 and both O4 variants."""

    def __init__(self, ystar, V=64, mask_id=63):
        self.ystar, self.V, self.mask_id = ystar, V, mask_id
        self.calls = 0

    def __call__(self, x):
        self.calls += 1
        Lw = x.numel()
        logits = torch.zeros(Lw, self.V)
        for i in range(Lw):
            if self.ystar[i] == self.mask_id:
                tgt = 5
            elif i == 0 or int(x[i - 1]) == int(self.ystar[i - 1]):
                tgt = int(self.ystar[i])
            else:
                tgt = (int(self.ystar[i]) + 1) % 60
            logits[i, tgt] = 6.0 - 0.01 * i  # strictly decreasing confidence in i: B0 / "most confident" = lowest index
            logits[i, (tgt + 7) % 60] = 2.0
        return logits, None


def test_o4_converges_on_chain_model():
    for n_supp in (1, 6, 12):
        ys = torch.full((L,), 63, dtype=torch.long)
        ys[:n_supp] = torch.arange(n_supp) % 50 + 1
        if n_supp < L:
            ys[n_supp - 1] = 62  # eos closes the support
        fwd = ChainForward(ys)
        o1 = O.run_o1(fwd, ys, L, 63, 62)
        assert o1.nfe == n_supp and o1.forced_commits == 0 and bool((o1.tokens == ys).all())
        for variant in ("all", "c"):
            for timing in O.O4_TIMINGS:
                r = O.run_o4(fwd, ys, L, 63, 62, variant=variant, timing=timing, cap=4 * L)
                assert r.converged, (n_supp, variant, timing, r.nfe)
                assert bool((r.tokens == ys).all()), (n_supp, variant, timing)
                assert r.remask_events == sum(s.n_remasked for s in r.steps)
                if timing != "after_next_forward" or variant == "c":
                    expect = n_supp if timing != "after_next_forward" else None
                    if expect is not None:
                        assert r.nfe == expect, (n_supp, variant, timing, r.nfe, expect)
                if variant == "all" and timing == "same_forward" and n_supp > 1:
                    assert r.remask_events == sum(range(1, n_supp)), (r.remask_events, n_supp)  # n-1, n-2, ... wrong tokens
    print("  O4-all / O4-c converge on the chain model under every timing")


def test_o4_converges_on_tiny_model():
    """before_forward: equals O1 (NFE and convergence iff no forced commit); after_next_forward: O4-all
    converges whenever O1 needs no forced write, O4-c on a majority; same_forward: cap respected and
    non-convergence flagged with tokens != y*; convergent runs end at y*; remask events counted."""
    stats = {t: {"all": [0, 0], "c": [0, 0]} for t in O.O4_TIMINGS}
    n_no_forced = 0
    for label, m, p, fwd, ys, b0 in _cases():
        o1 = O.run_o1(fwd, ys, L, m.mask_id, m.eos_id, forbidden_ids=m.forbidden_ids)
        n_no_forced += int(o1.forced_commits == 0)
        supp = O.support(ys, m.mask_id)
        for timing in O.O4_TIMINGS:
            for variant in ("all", "c"):
                r = O.run_o4(fwd, ys, L, m.mask_id, m.eos_id, variant=variant, timing=timing, forbidden_ids=m.forbidden_ids)
                assert r.cap == L and r.nfe <= L and len(r.steps) == r.nfe, (label, variant, timing)
                assert r.remask_events == sum(s.n_remasked for s in r.steps), label
                assert bool((r.tokens[~supp] == m.mask_id).all()), (label, "O4 committed outside the support")
                if r.converged:
                    assert bool((r.tokens[supp] == ys[supp]).all()), (label, variant, timing)
                else:
                    assert r.nfe == L and not bool((r.tokens[supp] == ys[supp]).all()), (label, variant, timing)
                stats[timing][variant][0] += int(r.converged)
                stats[timing][variant][1] += 1
                if timing == "before_forward":
                    if variant == "c":  # O4-c carries O1's forced write: before_forward replays O1 exactly
                        assert r.converged and r.nfe == o1.nfe and r.forced_commits == o1.forced_commits, (label, r.nfe, o1.nfe)
                    elif o1.forced_commits == 0:
                        assert r.converged and r.nfe == o1.nfe, (label, variant, r.nfe, o1.nfe)
                    else:
                        assert not r.converged, (label, variant)
                if variant == "c":  # progress guarantee (PREREG section 12 entry 3): no cycle; >= 1 correct token at
                    # every step with a masked candidate, so at most 2 |support| steps (a step may only re-mask)
                    assert r.cycle_at is None and (r.converged or 2 * int(supp.sum()) > L), (label, timing, r.nfe)
                    assert not r.converged or r.nfe <= 2 * int(supp.sum()), (label, timing, r.nfe)
                else:
                    assert r.forced_commits == 0, (label, timing)
                if timing == "after_next_forward" and variant == "all" and o1.forced_commits == 0:
                    assert r.converged and r.nfe == 2 * o1.nfe - 1, (label, r.nfe, o1.nfe)
                cv = O.context_value(r, o1)
                assert 0 <= cv["raised"] <= cv["steps_after_wrong_commit"], cv
                if timing == "before_forward":
                    assert cv["steps_after_wrong_commit"] == 0, cv
    c_ok, c_n = stats["after_next_forward"]["c"]
    assert c_ok >= c_n * 3 / 4, f"O4-c (after_next_forward) converged on {c_ok}/{c_n}"
    a_ok, a_n = stats["after_next_forward"]["all"]
    assert a_ok >= n_no_forced >= 1, f"O4-all (after_next_forward) converged on {a_ok}/{a_n}; {n_no_forced} prompts without forced commits"
    b_ok, b_n = stats["before_forward"]["all"]
    assert b_ok == n_no_forced, f"O4-all (before_forward) converged on {b_ok}/{b_n} != {n_no_forced} forced-free prompts"
    print("  convergence " + "; ".join(f"{t}: all {v['all'][0]}/{v['all'][1]}, c {v['c'][0]}/{v['c'][1]}" for t, v in stats.items()))


class PoisonForward:
    """Synthetic window forward where wrong context poisons every prediction (the smoke sqa prompt 0 pattern: eight
    committed " the" fillers took LLaDA-V's next safe set from 29 to 0): with no wrong token visible, a masked
    position predicts y*[i] iff i % 3 == 0 or its left neighbour holds y*[i-1], else a wrong token with a high
    confidence; with any wrong token visible inside the support every masked position predicts a wrong token."""

    def __init__(self, ystar, V=64, mask_id=63):
        self.ystar, self.V, self.mask_id = ystar, V, mask_id
        self.calls = 0

    def __call__(self, x):
        self.calls += 1
        Lw = x.numel()
        supp = self.ystar != self.mask_id
        vis = (x != self.mask_id) & supp
        poisoned = bool((vis & (x != self.ystar)).any())
        logits = torch.zeros(Lw, self.V)
        for i in range(Lw):
            y = int(self.ystar[i])
            if not bool(supp[i]):
                tgt, conf = 5, 6.0
            elif not poisoned and (i % 3 == 0 or (i > 0 and int(x[i - 1]) == int(self.ystar[i - 1]))):
                tgt, conf = y, 6.0
            else:
                tgt, conf = (y + 1) % 60, 8.0 - 0.01 * i  # confidently wrong
            logits[i, tgt] = conf
            logits[i, y] = max(float(logits[i, y]), 3.0 - 0.01 * i)  # p(y*) ranks the forced write left to right
        return logits, None


def test_o4c_progress_guarantee_on_poison_model():
    """PREREG section 12 entry 3: O4-c carries O1's forced write, so a run whose own wrong tokens empty the safe set
    still commits >= 1 correct token per step and converges; without it (O4-all, no forced write) the same model
    cycles. O1 never sees a wrong token here and finishes first."""
    n_supp = 18
    ys = torch.full((L,), 63, dtype=torch.long)
    ys[:n_supp] = torch.arange(n_supp) % 50 + 1
    ys[n_supp - 1] = 62
    fwd = PoisonForward(ys)
    o1 = O.run_o1(fwd, ys, L, 63, 62)
    assert bool((o1.tokens == ys).all()) and o1.forced_commits == 0, o1.forced_commits
    r = O.run_o4(fwd, ys, L, 63, 62, variant="c", c=4, timing="after_next_forward")
    assert r.converged and bool((r.tokens == ys).all()), (r.nfe, r.safe_sizes)
    assert r.forced_commits >= 1 and r.nfe <= 2 * n_supp and r.cycle_at is None, (r.forced_commits, r.nfe, r.safe_sizes)
    assert r.nfe > o1.nfe, (r.nfe, o1.nfe)  # wrong context costs forwards (negative context value)
    assert all(s.n_safe == 0 for s in r.steps if s.n_forced), r.safe_sizes
    cv = O.context_value(r, o1)
    assert cv["steps_after_wrong_commit"] >= 1 and cv["raised"] == 0, cv
    stall = O.run_o4(fwd, ys, L, 63, 62, variant="c", c=4, timing="after_next_forward", o1_forced=False)
    assert not stall.converged and stall.cycle_at is not None and stall.forced_commits == 0, (stall.nfe, stall.safe_sizes)
    print(f"  poison model: O1 {o1.nfe}, O4-c {r.nfe} ({r.forced_commits} forced writes); without the forced write O4-c "
          f"cycles after {stall.cycle_at} forwards")


def test_o4_cycle_stop_unchanged_results():
    """Review defect 5: a non-converging O4 run spent the full cap even after its window repeated. With the cycle
    stop (default) every result equals the full run's (nfe = cap, convergence, remask events, per-step sizes,
    final window, context value) while the forwards after the first repeated window are not spent."""
    saved, total, n_cycles = {}, {}, {}
    for label, m, p, fwd, ys, b0 in _cases():
        o1 = O.run_o1(fwd, ys, L, m.mask_id, m.eos_id, forbidden_ids=m.forbidden_ids)
        for timing in O.O4_TIMINGS:
            for variant in ("all", "c"):
                kw = dict(variant=variant, timing=timing, forbidden_ids=m.forbidden_ids)
                c0 = fwd.calls
                fast = O.run_o4(fwd, ys, L, m.mask_id, m.eos_id, **kw)
                c1 = fwd.calls
                full = O.run_o4(fwd, ys, L, m.mask_id, m.eos_id, stop_on_cycle=False, **kw)
                c2 = fwd.calls
                key = (variant, timing)
                assert c1 - c0 == fast.forwards and c2 - c1 == full.forwards == len(full.steps), (label, key)
                assert (fast.nfe, fast.converged, fast.remask_events, fast.cap) == (full.nfe, full.converged, full.remask_events, full.cap), (label, key)
                assert torch.equal(fast.tokens, full.tokens), (label, key)
                assert fast.safe_sizes == full.safe_sizes and fast.wrong_sizes == full.wrong_sizes, (label, key)
                for a, b in zip(fast.steps, full.steps):
                    assert (a.step, a.n_commit, a.n_remasked, a.n_candidates) == (b.step, b.n_commit, b.n_remasked, b.n_candidates), (label, key)
                    assert torch.equal(a.commit, b.commit) and torch.equal(a.remask, b.remask) and torch.equal(a.x_before, b.x_before)
                ca, cb = O.context_value(fast, o1), O.context_value(full, o1)
                assert (ca["steps_after_wrong_commit"], ca["raised"]) == (cb["steps_after_wrong_commit"], cb["raised"])
                if fast.cycle_at is None:
                    assert fast.forwards == len(fast.steps) == full.forwards and not any(s.virtual for s in fast.steps)
                else:
                    assert not fast.converged and fast.forwards == fast.cycle_at < fast.cap, (label, key, fast.forwards)
                    assert 1 <= fast.cycle_period <= fast.cycle_at - fast.cycle_start
                    assert sum(not s.virtual for s in fast.steps) == fast.forwards
                    n_cycles[key] = n_cycles.get(key, 0) + 1
                saved[key] = saved.get(key, 0) + full.forwards - fast.forwards
                total[key] = total.get(key, 0) + full.forwards
    a = ("all", "same_forward")
    assert n_cycles.get(a, 0) >= len(_cases()) // 2 and saved[a] > 0, (n_cycles, saved)
    print("  cycle stop, forwards saved / spent without it: " + "; ".join(
        f"{v}/{t}: {saved[(v, t)]}/{total[(v, t)]} ({n_cycles.get((v, t), 0)} cycles)" for v, t in sorted(saved)))


def test_window_forward_returns_copies():
    """Review defect 9: WindowForward returned hidden[0, P:] as a view, so every State (and every O1+ beam node)
    kept the whole [1, P + L, H] forward output alive. The window slices are now copies of exactly L rows."""
    label, m, p, fwd, ys, b0 = _cases()[0]
    P = p.prompt_embeds.shape[1]
    logits, hidden = fwd(torch.full((L,), m.mask_id, dtype=torch.long))
    for t, width in ((logits, m.vocab), (hidden, m.hidden_size)):
        assert t._base is None and t.untyped_storage().nbytes() == L * width * t.element_size(), (t.shape, P)
    st = O.make_state(fwd, torch.full((L,), m.mask_id, dtype=torch.long), 0, m.mask_id, m.eos_id, forbidden_ids=m.forbidden_ids)
    assert st.hidden.untyped_storage().nbytes() == L * m.hidden_size * st.hidden.element_size()
    op = O.run_o1plus(fwd, ys, L, m.mask_id, m.eos_id, beam=3, forbidden_ids=m.forbidden_ids)
    assert op.nfe >= 1
    print(f"  window logits / hidden are copies of L = {L} rows (prompt P = {P} rows not retained)")


def test_trace_npz_format():
    label, m, p, fwd, ys, b0 = _cases()[9]
    o1 = O.run_o1(fwd, ys, L, m.mask_id, m.eos_id, forbidden_ids=m.forbidden_ids)
    d = o1.to_npz()
    T = o1.nfe
    for key, shape, dtype in (("masked", (T, L), np.bool_), ("commit", (T, L), np.bool_), ("x0", (T, L), np.int32),
                              ("conf", (T, L), np.float32), ("entropy", (T, L), np.float32), ("margin", (T, L), np.float32),
                              ("p_ystar", (T, L), np.float32), ("stop_position", (T,), np.int32), ("block_end", (T,), np.int32),
                              ("refresh", (T,), np.bool_), ("step_time", (T,), np.float32), ("forced", (T, L), np.bool_),
                              ("tokens", (L,), np.int32)):
        assert key in d and d[key].shape == shape and d[key].dtype == dtype, (key, d[key].shape if key in d else None)
    assert np.all(np.isnan(d["conf"][~d["masked"]])) and np.all(np.isfinite(d["conf"][d["commit"]]))
    assert np.all(np.isnan(d["p_ystar"][~d["masked"]]))
    assert d["tokens"].tolist() == ys.tolist()
    assert np.all(d["commit"] <= d["masked"]) and d["refresh"].all()
    print("  Trace.to_npz matches API_ANALYSIS.md §1")


def test_o1_matches_labels_o1_select_if_present():
    try:
        labels = importlib.import_module("vispec.dvlm.labels")
    except Exception as e:  # noqa: BLE001
        print(f"  vispec.dvlm.labels not importable ({type(e).__name__}); cross-check skipped")
        return
    if not hasattr(labels, "o1_select"):
        print("  labels.o1_select absent; cross-check skipped")
        return
    n = 0
    for label, m, p, fwd, ys, b0 in _cases():
        o1 = O.run_o1(fwd, ys, L, m.mask_id, m.eos_id, forbidden_ids=m.forbidden_ids)
        for rec in o1.steps:
            commit, forced = labels.o1_select(rec.masked.numpy(), rec.x0.numpy(), rec.p_ystar.numpy(), ys.numpy(),
                                              rec.stop_position, rec.block_end)
            commit = np.asarray(commit, dtype=bool)
            assert bool(forced) == bool(rec.forced.any()), (label, rec.step)
            assert commit.tolist() == rec.commit.numpy().tolist(), (label, rec.step, "commit set")
            n += 1
    print(f"  labels.o1_select agrees with O1Policy on {n} states")


TESTS = [
    ("oracle.loop_invariants", test_loop_invariants),
    ("oracle.o1_equals_ystar_forced_counted", test_o1_output_equals_ystar_and_forced_counted),
    ("oracle.o1_through_core_decode", test_o1_through_core_decode_loop),
    ("oracle.replay_reproduces_ystar", test_replay_reproduces_ystar),
    ("oracle.o1plus_nfe_le_o1", test_o1plus_nfe_le_o1),
    ("oracle.o1plus_beam1_equals_o1", test_o1plus_beam1_equals_o1),
    ("oracle.o1plus_planning_gain", test_o1plus_planning_gain_on_plan_model),
    ("oracle.o3_min_over_harmless", test_o3_min_over_harmless),
    ("oracle.o4_chain_model", test_o4_converges_on_chain_model),
    ("oracle.o4_tiny_model", test_o4_converges_on_tiny_model),
    ("oracle.o4_cycle_stop_unchanged_results", test_o4_cycle_stop_unchanged_results),
    ("oracle.o4c_progress_guarantee", test_o4c_progress_guarantee_on_poison_model),
    ("oracle.window_forward_returns_copies", test_window_forward_returns_copies),
    ("oracle.trace_npz_format", test_trace_npz_format),
    ("oracle.o1_vs_labels_o1_select", test_o1_matches_labels_o1_select_if_present),
]

if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    common.limit_threads(4)
    sys.exit(common.run_tests(TESTS, sys.argv[1:]))
