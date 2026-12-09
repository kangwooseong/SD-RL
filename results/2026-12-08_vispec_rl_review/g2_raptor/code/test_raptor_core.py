"""CPU checks of raptor_core against the rules quoted from arXiv 2611.25436 (App. A.1-A.3)."""

import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from raptor_core import PAPER_MATRIX, RaptorConfig, RaptorCore, capacity  # noqa: E402


def test_init_and_plan():
    core = RaptorCore(RaptorConfig())
    assert (core.D, core.W, core.n) == (6, 5, 29)            # B.1: D=6, W=5, N=30 incl. root
    E, W, n, c_eff = core.plan()
    assert (E, W, n, c_eff) == (6, 5, 29, None)
    assert [core.stop_after(k) for k in range(1, 7)] == [False] * 5 + [True]


def test_first_update_matches_equations():
    cfg = RaptorConfig(a_ref=3.0, g_ref=0.5, w_ref=0.5, s_a=1.0, s_g=0.25, s_w=0.25, mu=0.5, eta=0.5)
    core = RaptorCore(cfg)
    core.plan()
    a, g, w = 1, 0.8, 0.7
    core.update(a, g, w, exhausted=False, tree_depth=7)
    P = (math.tanh((3.0 - 1) / 1.0), math.tanh((0.8 - 0.5) / 0.25), math.tanh((0.7 - 0.5) / 0.25))
    dB = [sum(PAPER_MATRIX[i][j] * P[j] for j in range(3)) for i in range(3)]
    v = [0.5 * x for x in dB]                                  # v_1 = (1 - mu) dB (v_0 = 0)
    expect = [6 + 0.5 * v[0], 5 + 0.5 * v[1], 29 + 1.0 * v[2]]  # budget channel: 2 * eta
    for got, exp in zip(core.Bf, expect):
        assert abs(got - exp) < 1e-9, (core.Bf, expect)
    # a = 1 <= 7 / 2 and 7 - 1 >= 2 with candidates left -> genuine shallow rejection -> limit 2
    assert core.limit == min(2, min(6, core.D)) and core.shallow_count == 1


def test_limit_recovery_and_reduction():
    core = RaptorCore(RaptorConfig(eta=0.0))  # freeze D/W/n to isolate the execution layer
    core.plan()
    core.update(1, 0.9, 0.8, exhausted=False, tree_depth=7)    # shallow #1 -> c = 2
    E, W, n, c_eff = core.plan()
    assert c_eff == 2 and E == 6
    assert core.executed_expansions() == 2                     # pool after 2 expansions: 5 + 2*25 = 55 >= 29
    core.update(1, 0.9, 0.8, exhausted=False, tree_depth=3)    # shallow #2
    E, W, n, c_eff = core.plan()
    assert E == 5 and core.round["reduced"]                    # >= 2 consecutive shallow -> one level less
    core.update(3, 0.0, 0.0, exhausted=True, tree_depth=3)     # exhaustion under a limit -> c_eff + 1
    assert core.limit == 3 and core.shallow_count == 0
    E, W, n, c_eff = core.plan()
    assert c_eff == 3 and E == 6
    core.update(2, 0.6, 0.3, exhausted=False, tree_depth=7)    # 2 <= 3.5 and 7-2 >= 2 -> shallow again
    assert core.limit == 2
    core.plan()
    core.update(5, 0.6, 0.1, exhausted=False, tree_depth=7)    # neither -> unset
    assert core.limit is None


def test_budget_fallback_when_pool_too_small():
    core = RaptorCore(RaptorConfig(eta=0.0, init_width=2, init_total=30))
    assert core.n == capacity(2, 6) == 26          # N=30 is clipped to the width-2 capacity
    core.n = 20
    core.limit = 1
    E, W, n, c_eff = core.plan()
    # width 2: pool after k expansions = 2 + 4k; the limit 1 is passed until 2 + 4k >= 20 (k = 5)
    assert core.executed_expansions() == 5


def test_bounds_and_capacity():
    cfg = RaptorConfig(a_ref=10.0, s_a=0.1, g_ref=0.0, s_g=0.05, w_ref=1.0, s_w=0.05, eta=3.0, mu=0.0)
    core = RaptorCore(cfg)
    for _ in range(50):
        core.plan()
        core.update(0, 1.0, 0.0, exhausted=False, tree_depth=1)
    assert core.D <= cfg.d_max and core.W <= cfg.w_max and core.n <= cfg.n_max
    assert core.n <= capacity(core.W, core.D)


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
