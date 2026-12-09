"""Census tests (PREREG_draft.md §5.3): strata partition NFE_B0; on the synthetic chain model the forced
wrong commit cascades exactly (positions_differing = horizon - 1, slope 1, compounding exact, placebo
harmless); on the tiny stand-in every run applies one wrong (or safe) commit, the NFE accounting and the
divergence length are consistent, the placebo that equals B0's own commit changes nothing; summary.
Review defect 3: the literal placebo is B0's own pick (read from the B0 trace without a forward, identical
to running it) and placebo_other commits a safe position other than B0's pick (a real intervention).

Run from the repository root (CPU):
    CUDA_VISIBLE_DEVICES="" vispec_data/dvlm/venv/bin/python tests/dvlm/test_census.py [name filter ...]
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import math  # noqa: E402

import torch  # noqa: E402

from tests.dvlm import common, tiny  # noqa: E402
from tests.dvlm.test_oracle import ChainForward  # noqa: E402
from vispec.dvlm import census as C  # noqa: E402
from vispec.dvlm import oracle as O  # noqa: E402

L = 24


def test_strata_partition():
    for n in range(1, 41):
        st = C.strata(n)
        e, m, l = st["early"], st["mid"], st["late"]
        assert e[0] == 0 and e[1] >= e[0], (n, st)
        assert l[1] == n - 1 and l[1] >= l[0], (n, st)
        covered = list(range(e[0], e[1] + 1)) + list(range(m[0], m[1] + 1)) + list(range(l[0], l[1] + 1))
        if n == 1:
            assert e == l == (0, 0) and m[0] > m[1], st  # one step: early and late coincide, mid empty
        else:
            assert covered == list(range(n)), (n, st)
            assert e[1] < l[0], (n, st)
        if n >= 10:
            k = int(math.floor(0.2 * n))
            assert e == (0, k - 1) and l == (n - k, n - 1), (n, st)
    print("  strata partition [0, NFE_B0) for NFE_B0 = 1..40")


def test_chain_model_exact():
    n = 12
    ys = torch.full((L,), 63, dtype=torch.long)
    ys[:n] = torch.arange(n) % 50 + 1
    ys[n - 1] = 62
    fwd = ChainForward(ys)
    b0 = O.decode_window(fwd, O.SequentialB0(), L, 63, 62)
    assert b0.nfe == n and bool((O.reference_window(b0.tokens, 63, 62) == ys).all())
    res = C.run_census_prompt(fwd, b0, ys, 63, 62, seed=0)
    r = res["runs"]
    for run in C.RUNS:
        if run == "placebo_other":  # one safe position per step on the chain model, and it is B0's own pick
            assert r[run] == {"skipped": "no candidate step in a stratum"}, r[run]
            continue
        assert "skipped" not in r[run], (run, r[run])
        assert r[run]["applied"], run
    se, sl, sm = r["early"]["s"], r["late"]["s"], r["mid"]["s"]
    assert 0 <= se <= 1 and sl == 10 and 2 <= sm <= 9, (se, sl, sm)
    for run in ("early", "mid", "late"):
        s = r[run]["s"]
        assert r[run]["interventions"][0]["position"] == s + 1 and r[run]["interventions"][0]["token"] != int(ys[s + 1]), run
        assert r[run]["positions_differing"] == n - 1 - s, (run, r[run]["positions_differing"], n - 1 - s)
        assert r[run]["horizon"] == n - s and r[run]["nfe"] == L and r[run]["divergence_len"] == L - s - 1, (run, r[run])
    assert r["both"]["positions_differing"] == n - 1 - se
    assert [e["step"] for e in r["both"]["interventions"]] == [se, sl]
    assert abs(C.compounding(res) - (n - 1 - se) / ((n - 1 - se) + 1)) < 1e-12
    assert r["placebo"]["positions_differing"] == 0 and r["placebo"]["divergence_len"] == 0 and r["placebo"]["nfe"] == n
    assert r["placebo"]["interventions"][0]["position"] == r["placebo"]["s"]
    assert r["placebo"]["equals_b0"] and r["placebo"]["forwards"] == 0  # read from the B0 trace (no forward)
    hs = C.horizon_slope(C.horizon_pairs(res))
    assert hs["n"] == 3 and abs(hs["slope"] - 1.0) < 1e-9 and abs(hs["intercept"] + 1.0) < 1e-9, hs
    print(f"  chain model: differing = horizon - 1 (slope 1), compounding {C.compounding(res):.3f}, placebo 0")


def test_placebo_other_is_an_intervention():
    """Review defect 3 (tiny model, 24 prompts as the review's check): the literal placebo picks B0's own position
    whenever that is inside y*'s support (the review: 23/23), so it replays B0; it is now read from the B0 trace
    at zero forwards with exactly the outcome of running it. placebo_other commits a safe position that is not
    B0's pick on every applied run (the control for the deferral each wrong-commit run makes)."""
    m = tiny.tiny_model()
    ps = tiny.TinyPrompts(n=24, seed=0, model=m)
    n_lit = n_same = n_other = n_div = 0
    fw_saved = 0
    for i in range(24):
        p = ps.prompt(i)
        fwd = O.window_forward(m, p)
        b0 = O.decode_window(fwd, O.SequentialB0(), L, m.mask_id, m.eos_id, forbidden_ids=m.forbidden_ids)
        ys = O.reference_window(b0.tokens, m.mask_id, m.eos_id)
        fast = C.run_census_prompt(fwd, b0, ys, m.mask_id, m.eos_id, seed=i, runs=("placebo", "placebo_other"), forbidden_ids=m.forbidden_ids)
        slow = C.run_census_prompt(fwd, b0, ys, m.mask_id, m.eos_id, seed=i, runs=("placebo",), forbidden_ids=m.forbidden_ids,
                                   placebo_shortcut=False)
        assert fast["steps"] == slow["steps"], "the step draws do not depend on the runs requested"
        lit, ran = fast["runs"]["placebo"], slow["runs"]["placebo"]
        if "skipped" not in lit:
            n_lit += 1
            e = ran["interventions"][0]
            assert lit["equals_b0"] == ran["equals_b0"] == (e["position"] == e["b0_position"]), (i, lit, e)
            for k in ("positions_differing", "divergence_len", "nfe", "tokens", "output_ids", "eos_committed", "s", "horizon", "n_tokens"):
                assert lit[k] == ran[k], (i, k, lit[k], ran[k])
            if lit["equals_b0"]:
                n_same += 1
                assert lit["forwards"] == 0 < ran["forwards"] == ran["nfe"] - ran["s"]
                fw_saved += ran["forwards"]
        oth = fast["runs"]["placebo_other"]
        if "skipped" not in oth:
            n_other += 1
            e = oth["interventions"][0]
            assert oth["applied"] and e["position"] != e["b0_position"] and e["token"] == e["ystar_token"], (i, e)
            n_div += int(oth["divergence_len"] > 0)
    assert n_same >= 20 and n_same >= n_lit - 2, (n_same, n_lit)
    assert n_other >= 20 and n_div >= n_other // 2, (n_other, n_div)
    print(f"  literal placebo = B0's own pick on {n_same}/{n_lit} prompts ({fw_saved} forwards saved); placebo_other applied "
          f"on {n_other}, its trajectory diverges from B0 on {n_div}")


def test_horizon_slope_and_compounding_helpers():
    assert C.horizon_slope([]) == {"slope": float("nan"), "intercept": float("nan"), "n": 0} or math.isnan(C.horizon_slope([])["slope"])
    hs = C.horizon_slope([(1, 0), (2, 1), (3, 2), (5, 4)])
    assert abs(hs["slope"] - 1) < 1e-12 and abs(hs["intercept"] + 1) < 1e-12 and hs["n"] == 4
    assert math.isnan(C.horizon_slope([(3, 1), (3, 5)])["slope"])
    pr = {"runs": {"early": {"positions_differing": 3}, "late": {"positions_differing": 1}, "both": {"positions_differing": 6}}}
    assert abs(C.compounding(pr) - 1.5) < 1e-12
    pr["runs"]["late"] = {"skipped": "x"}
    assert math.isnan(C.compounding(pr))
    print("  horizon_slope / compounding helpers")


def test_tiny_model_runs():
    n_prompts = 0
    n_placebo_identity = 0
    results = []
    for seed in (0, 1, 2):
        m = tiny.tiny_model(seed=seed)
        ps = tiny.TinyPrompts(n=8, seed=0, model=m)
        for i in range(8):
            p = ps.prompt(i)
            fwd = O.window_forward(m, p)
            b0 = O.decode_window(fwd, O.SequentialB0(), L, m.mask_id, m.eos_id, forbidden_ids=m.forbidden_ids)
            ys = O.reference_window(b0.tokens, m.mask_id, m.eos_id)
            if b0.nfe < 5:
                continue
            res = C.run_census_prompt(fwd, b0, ys, m.mask_id, m.eos_id, seed=i, forbidden_ids=m.forbidden_ids)
            results.append(res)
            n_prompts += 1
            supp = O.support(ys, m.mask_id)
            st = res["strata"]
            for run, r in res["runs"].items():
                if "skipped" in r:
                    continue
                assert r["nfe_b0"] == b0.nfe and r["nfe"] >= r["s"] + 1 and r["nfe"] <= L, (seed, i, run, r["nfe"])
                assert 0 <= r["divergence_len"] <= max(r["nfe"], b0.nfe) - r["s"] - 1, (seed, i, run)
                assert 0 <= r["positions_differing"] <= int(supp.sum()), (seed, i, run)
                assert r["interventions"][0]["position"] is not None, (seed, i, run, "the first intervention always applies")
                for idx, e in enumerate(r["interventions"]):
                    stratum, kind = C.RUN_PLAN[run][idx]
                    lo, hi = st[stratum]
                    assert lo <= e["step"] <= hi and e["kind"] == kind, (seed, i, run, e)
                    if e["position"] is None:
                        assert run == "both" and not r["applied"], (seed, i, run, e)  # late step on a diverged trajectory
                        continue
                    if kind == "wrong":
                        assert e["token"] != e["ystar_token"], (seed, i, run, e)
                    else:
                        assert e["token"] == e["ystar_token"], (seed, i, run, e)
                if run != "both":
                    assert r["applied"], (seed, i, run)
                if run in ("early", "mid", "late", "both"):
                    assert r["positions_differing"] >= 1, (seed, i, run, "a wrong token committed irreversibly must survive")
                    assert r["divergence_len"] >= 0
                if run == "placebo":
                    e = r["interventions"][0]
                    assert r["equals_b0"] == (e["position"] == e["b0_position"]), (seed, i, r)
                    if e["position"] == e["b0_position"]:
                        n_placebo_identity += 1
                        assert r["positions_differing"] == 0 and r["divergence_len"] == 0 and r["nfe"] == b0.nfe, (seed, i, r)
                        assert r["tokens"] == b0.tokens.tolist() and r["forwards"] == 0
                if run == "placebo_other":
                    e = r["interventions"][0]
                    assert e["position"] != e["b0_position"] and r["forwards"] == r["nfe"] - r["s"], (seed, i, e)
    assert n_prompts >= 10, n_prompts
    summ = C.summarize(results)
    assert summ["n_prompts"] == n_prompts and set(summ["runs"]) == set(C.RUNS)
    for run in ("early", "late"):
        assert summ["runs"][run]["n"] >= n_prompts // 2 and summ["runs"][run]["positions_differing_mean"] >= 1, summ["runs"][run]
    assert math.isfinite(summ["horizon"]["slope"]) and summ["horizon"]["n"] >= 3 * (n_prompts // 2)
    print(f"  {n_prompts} tiny prompts; placebo identical to B0 on {n_placebo_identity}; early mean differing "
          f"{summ['runs']['early']['positions_differing_mean']:.2f}, late {summ['runs']['late']['positions_differing_mean']:.2f}, "
          f"compounding {summ['compounding_mean']:.3f} (n={summ['compounding_n']}), slope {summ['horizon']['slope']:.3f}")


TESTS = [
    ("census.strata_partition", test_strata_partition),
    ("census.chain_model_exact", test_chain_model_exact),
    ("census.helpers", test_horizon_slope_and_compounding_helpers),
    ("census.placebo_other_is_an_intervention", test_placebo_other_is_an_intervention),
    ("census.tiny_model_runs", test_tiny_model_runs),
]

if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    common.limit_threads(4)
    sys.exit(common.run_tests(TESTS, sys.argv[1:]))
