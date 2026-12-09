"""CPU checks of vispec/dvlm/policies.py (PREREG section 10): the ported factor rule equals a line-by-line
transcription of fast_dllm_hook.py:427-445 on 200 random confidence vectors (f in {0.5, 1, 2}); the
schedule equals the transcription of :460-473; threshold / top-k / EB / margin / L2R / anti / random /
B0 / classifier on hand-made states; the at-least-one and eligible-only guarantees.

Run from the repository root:
    CUDA_VISIBLE_DEVICES="" vispec_data/dvlm/venv/bin/python tests/dvlm/test_policies.py [substring ...]
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import math  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from tests.dvlm import common  # noqa: E402
from vispec.dvlm import decode as D  # noqa: E402
from vispec.dvlm import policies as P  # noqa: E402

common.limit_threads(1)
NEG = -float("inf")


# --------------------------------------------------------------------------- transcriptions
def transcription_427_445(confidence, mask_index, threshold):
    """fast_dllm_hook.py:420-445 for batch tensors [1, L] (threshold not None)."""
    transfer_index = torch.zeros_like(confidence, dtype=torch.bool, device=confidence.device)
    num_transfer_tokens = mask_index.sum(dim=1, keepdim=True)
    for j in range(confidence.shape[0]):
        ns = list(range(1, num_transfer_tokens[j] + 1))
        es = [threshold / (n + 1) for n in ns]
        threshs = [1 - e for e in es]
        threshs[0] = -1  # at least one token is transferred
        sorted_confidence = torch.sort(confidence[j][mask_index[j]], dim=-1, descending=True)[0]
        assert len(sorted_confidence) == len(threshs)
        for top_i in range(len(threshs)):
            if sorted_confidence[top_i] < threshs[top_i]:
                break
        if top_i == 0 or top_i == len(threshs) - 1:
            top_i += 1
        _, select_index = torch.topk(confidence[j], k=top_i)
        transfer_index[j, select_index] = True
    return transfer_index


def transcription_460_473(mask_index, steps):
    mask_num = mask_index.sum(dim=1, keepdim=True)
    base = mask_num // steps
    remainder = mask_num % steps
    num_transfer_tokens = base.expand(-1, steps).clone()
    if remainder.sum() > 0:
        indices = torch.arange(steps, device=mask_index.device)
        mask = indices.unsqueeze(0) < remainder
        num_transfer_tokens[mask] += 1
    return num_transfer_tokens.to(torch.int64)


# --------------------------------------------------------------------------- hand-made states
def make_state(conf, mask=None, entropy=None, margin=None, step=0, block_initial_masked=None, stop_position=None):
    """StepState from a confidence list (None = committed position, -inf = masked but ineligible)."""
    L = len(conf)
    c = torch.tensor([NEG if v is None else float(v) for v in conf], dtype=torch.float64)
    m = torch.tensor([v is not None for v in conf]) if mask is None else torch.as_tensor(mask)
    conf_t = torch.where(m, c, torch.full_like(c, NEG))
    elig = conf_t > NEG
    x = torch.where(m, torch.full((L,), 63, dtype=torch.long), torch.arange(L) % 50)
    x0 = torch.where(m, torch.arange(L) % 7 + 1, x)
    ent = torch.tensor(entropy if entropy is not None else [1.0 - float(v) if v is not None else 0.0 for v in conf], dtype=torch.float32)
    mar = torch.tensor(margin if margin is not None else [float(v) if v is not None else 0.0 for v in conf], dtype=torch.float32)
    return D.StepState(
        step=step, nfe=step, L=L, prompt_len=10, block_index=0, block_start=0, block_end=L,
        stop_position=L if stop_position is None else stop_position, found_stop=stop_position is not None,
        refresh=True, mode="exact", block_initial_masked=int(m.sum()) if block_initial_masked is None else block_initial_masked,
        x=x, mask=m, eligible=elig, covered=torch.ones(L, dtype=torch.bool), x0=x0, x0_p=conf_t, conf=conf_t,
        entropy=ent, margin=mar, logits=torch.zeros(L, 64), hidden=torch.zeros(L, 8), hidden_proj=None, mask_id=63,
        sample_id="hand")


def positions(sel):
    return sorted(int(i) for i in torch.as_tensor(sel).nonzero().flatten().tolist())


# --------------------------------------------------------------------------- tests
def test_factor_rule_equals_transcription():
    rng = np.random.default_rng(0)
    n_vec, n_multi, n_quirk = 0, 0, 0
    for k in range(200):
        L = int(rng.integers(1, 41))
        kind = k % 4
        if kind == 0:
            vals = rng.uniform(0, 1, L)
        elif kind == 1:
            vals = 1.0 - rng.exponential(0.05, L).clip(0, 1)  # many confidences near 1 -> multi-token steps
        elif kind == 2:
            vals = np.where(rng.uniform(size=L) < 0.5, 1.0 - rng.exponential(0.02, L).clip(0, 1), rng.uniform(0, 1, L))
        else:
            # exact threshold ties: some values equal 1 - f/(n+1)
            vals = rng.uniform(0, 1, L)
        masked = rng.uniform(size=L) < 0.8
        if not masked.any():
            masked[int(rng.integers(0, L))] = True
        inelig = (rng.uniform(size=L) < 0.15) & masked  # masked positions after the stop position
        for f in (0.5, 1.0, 2.0):
            v = vals.copy()
            if kind == 3:
                for n in range(1, min(L, 6)):
                    v[n % L] = 1.0 - f / (n + 1)
            conf = torch.tensor(v, dtype=torch.float64)
            conf[~torch.as_tensor(masked)] = NEG
            conf[torch.as_tensor(inelig)] = NEG
            mask = torch.as_tensor(masked)
            ref = transcription_427_445(conf[None], mask[None], f)[0]
            st = make_state([None] * L, mask=mask)
            st.conf = conf
            st.eligible = conf > NEG
            ours = P.FactorPolicy(f).select(st)
            assert torch.equal(ours, ref), f"vector {k} f={f}: {positions(ours)} != {positions(ref)}"
            assert torch.equal(P.factor_rule(conf, mask, f), ref)
            n_vec += 1
            n_multi += int(ref.sum() > 1)
            n_quirk += int(bool((ref & ~(conf > NEG)).any()))
    assert n_multi > 50, f"too few multi-token cases ({n_multi}) to be a meaningful comparison"
    print(f"  {n_vec} (vector, f) pairs equal the transcription; {n_multi} multi-token, {n_quirk} with the +1 quirk selecting a -inf position")


def test_factor_quirk_documented():
    # all but the last sorted confidence pass -> the loop breaks at the last index -> +1 -> all committed
    st = make_state([0.95, 0.96, 0.2])  # f=1: threshs [-1, 1-1/3=0.667, 1-1/4=0.75]; sorted [0.96, 0.95, 0.2]
    sel = P.FactorPolicy(1.0).select(st)
    assert positions(sel) == [0, 1, 2], positions(sel)
    # the same with the last one ineligible (-inf): selected by the raw rule, dropped by the decoder
    st2 = make_state([0.95, 0.96, NEG])
    sel2 = P.FactorPolicy(1.0).select(st2)
    assert positions(sel2) == [0, 1, 2]
    # a middle failure stops before it
    st3 = make_state([0.95, 0.96, 0.2, 0.1])  # threshs [-1, .667, .75, .8]; sorted [.96, .95, .2, .1] -> break at 2 -> 2 tokens
    assert positions(P.FactorPolicy(1.0).select(st3)) == [0, 1]
    # nothing passes except the forced first -> one token (break at index 1 -> top_i = 1)
    st4 = make_state([0.3, 0.2, 0.1])
    assert positions(P.FactorPolicy(1.0).select(st4)) == [0]
    print("  factor quirk (+1 at the last index) and the plain cases behave as the hook")


def test_schedule_equals_transcription():
    for mask_num in range(0, 40):
        for steps in (1, 2, 3, 7, 12, 24):
            m = torch.zeros(1, 40, dtype=torch.bool)
            m[0, :mask_num] = True
            ref = transcription_460_473(m, steps)[0].tolist()
            assert D.num_transfer_tokens(mask_num, steps) == ref, (mask_num, steps)
    st = make_state([0.5, 0.9, 0.7, 0.1, 0.3], step=0, block_initial_masked=5)
    assert positions(P.SchedulePolicy(2).select(st)) == [0, 1, 2]  # 5 // 2 = 2, remainder 1 -> first step 3 (top-3: .9 .7 .5)
    st.step = 1
    assert positions(P.SchedulePolicy(2).select(st)) == [1, 2]
    st_small = make_state([0.5, NEG, NEG], step=0, block_initial_masked=3)  # k=3 but only one eligible -> clipped
    assert positions(P.SchedulePolicy(1).select(st_small)) == [0]
    print("  num_transfer_tokens equals the transcription for 240 (mask_num, steps) pairs; schedule policy clips to |M|")


def test_b0_and_topk():
    st = make_state([0.2, None, 0.9, 0.5, NEG, 0.7])
    assert positions(P.SequentialPolicy().select(st)) == [2]
    assert positions(P.TopKPolicy(2).select(st)) == [2, 5]
    assert positions(P.TopKPolicy(10).select(st)) == [0, 2, 3, 5]  # fewer eligible than k -> all of M
    print("  B0 = argmax; top-k takes the k largest, all of M when |M| < k")


def test_threshold():
    st = make_state([0.2, None, 0.9, 0.95, NEG, 0.7])
    assert positions(P.ThresholdPolicy(0.9).select(st)) == [2, 3]
    assert positions(P.ThresholdPolicy(0.7).select(st)) == [2, 3, 5]
    assert positions(P.ThresholdPolicy(0.99).select(st)) == [3]  # empty -> argmax (at least one)
    print("  threshold: c >= tau, boundary inclusive, argmax fallback")


def test_eb_sampler():
    H = [0.05, 0.06, 0.07, 0.09, 0.0]
    st = make_state([0.5, 0.5, 0.5, 0.5, None], entropy=H)
    # ascending [0.05, 0.06, 0.07, 0.09]: n=4 -> 0.27-0.09=0.18 > 0.1; n=3 -> 0.18-0.07=0.11 > 0.1; n=2 -> 0.11-0.06=0.05 ok
    assert positions(P.EBSamplerPolicy(0.1).select(st)) == [0, 1]
    st2 = make_state([0.5, 0.5, 0.5, 0.5], entropy=[0.05, 0.06, 0.07, 0.12])
    assert positions(P.EBSamplerPolicy(0.2).select(st2)) == [0, 1, 2, 3]  # n=4: 0.30 - 0.12 = 0.18 <= 0.2
    print("  EB-sampler prefix bound (ineligible positions ignored)")


def test_eb_sampler_strict():
    st2 = make_state([0.5, 0.5, 0.5, 0.5], entropy=[0.05, 0.06, 0.07, 0.08])
    # n=4: sum .26 - max .08 = .18 > .1; n=3: .18 - .07 = .11 > .1; n=2: .11 - .06 = .05 -> 2
    assert positions(P.EBSamplerPolicy(0.1).select(st2)) == [0, 1]
    st3 = make_state([0.5, 0.5, 0.5], entropy=[2.0, 3.0, 4.0])
    assert positions(P.EBSamplerPolicy(0.1).select(st3)) == [0]  # |S| = 1 always satisfies the bound
    st4 = make_state([0.5, 0.5, 0.5], entropy=[0.0, 0.0, 0.0])
    assert positions(P.EBSamplerPolicy(0.0).select(st4)) == [0, 1, 2]
    print("  EB-sampler: largest low-entropy prefix with sum - max <= gamma, at least one")


def test_margin_l2r_anti_random():
    st = make_state([0.2, None, 0.9, 0.95, NEG, 0.7], margin=[0.1, 0.0, 0.6, 0.8, 0.0, 0.4])
    assert positions(P.MarginPolicy(0.5).select(st)) == [2, 3]
    assert positions(P.MarginPolicy(0.9).select(st)) == [3]  # fallback argmax c
    # L2R: M = [0, 2, 3, 5]; leftmost 0 has 0.2 < 0.5 -> fallback argmax
    assert positions(P.L2RPrefixPolicy(0.5).select(st)) == [3]
    st_l = make_state([0.9, None, 0.8, 0.95, 0.3, 0.99])  # M = [0, 2, 3, 4, 5]; prefix with c >= .5: 0, 2, 3 (4 breaks)
    assert positions(P.L2RPrefixPolicy(0.5).select(st_l)) == [0, 2, 3]
    assert positions(P.AntiPolicy(4).select(st)) == [0, 2, 3, 5]  # only 4 eligible
    assert positions(P.AntiPolicy(2).select(st)) == [0, 5]
    r = P.RandomKPolicy(2, seed=0)
    r.reset("p1")
    a = positions(r.select(st))
    r.reset("p1")
    b = positions(r.select(st))
    assert a == b and len(a) == 2 and set(a) <= {0, 2, 3, 5}
    picks = set()
    for sid in range(50):
        r.reset(f"p{sid}")
        picks.add(tuple(positions(r.select(st))))
    assert len(picks) > 1, "random-k never varies across prompts"
    st_one = make_state([NEG, 0.4, NEG])
    assert positions(P.RandomKPolicy(2).select(st_one)) == [1]
    print("  margin / L2R / anti / random behave on hand-made states; random-k is seeded per prompt")


def test_classifier_policy():
    st = make_state([0.2, None, 0.9, 0.95, NEG, 0.7])
    scores = np.array([0.9, 0.9, 0.1, 0.6, 0.99, 0.55])  # ineligible positions 1 and 4 must be ignored
    pol = P.ClassifierPolicy(lambda s: scores, theta=0.5)
    assert positions(pol.select(st)) == [0, 3, 5]
    assert positions(P.ClassifierPolicy(lambda s: scores, theta=0.95).select(st)) == [3]  # fallback argmax c (0.95)
    assert positions(P.ClassifierPolicy(lambda s: scores, theta=0.95, fallback="score").select(st)) == [0]  # argmax p over M
    assert positions(P.ClassifierPolicy(lambda s: torch.as_tensor(scores), theta=0.5).select(st)) == [0, 3, 5]
    assert pol.config()["theta"] == 0.5
    print("  classifier wrapper: p_clf >= theta over M, both fallbacks")


def test_eligible_only_and_min_one():
    st = make_state([NEG, 0.1, None, 0.05, NEG])  # M = [1, 3]
    rules = [P.SequentialPolicy(), P.TopKPolicy(4), P.ThresholdPolicy(0.9), P.EBSamplerPolicy(0.1), P.MarginPolicy(0.9),
             P.L2RPrefixPolicy(0.9), P.AntiPolicy(4), P.RandomKPolicy(3), P.SchedulePolicy(1),
             P.ClassifierPolicy(lambda s: np.zeros(5), 0.5)]
    for rule in rules:
        rule.reset("x")
        sel = rule.select(st)
        assert int(sel.sum()) >= 1, f"{rule.name} committed nothing"
        assert set(positions(sel)) <= {1, 3}, f"{rule.name} selected an ineligible position: {positions(sel)}"
    names = sorted(P.POLICIES)
    assert P.make_policy("factor", f=1.0).config() == {"name": "factor", "f": 1.0}
    print(f"  {len(rules)} rules: non-empty and inside M; registry {names}")


TESTS = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]

if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(common.run_tests(TESTS, sys.argv[1:]))
