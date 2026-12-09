"""Raptor controller (arXiv 2611.25436), framework-independent core.

Implements Sec. 3.1-3.3 and App. A.1-A.3 of the paper (no official code was found; see
raptor_spec.md for every choice the paper leaves open). Pure Python, no torch / numpy, so
the same object drives the offline simulator (raptor_sim.py) and the live ViSpec hooks
(raptor_live.py).

Per question (state reset in ``reset``):
  B_t = (D_t, W_t, n_t): expansions (ViSpec ``depth``), branching width (ViSpec ``top_k``),
  non-root node budget (ViSpec ``total_token - 1``). Start (6, 5, 29) = (D, W, N=30) of App. B.1.
Per round:
  plan()   -> (E, W, n, c_eff) before tree construction (App. A.3: one-level reduction after
              >= 2 consecutive genuine shallow rejections, effective expansion limit)
  stop_after(k) -> True if the tree should stop growing after k expansions (A.3: stop at the
              effective limit only when the candidate pool already holds n non-root nodes)
  update(a, g, w, exhausted, tree_depth) after verification (Eq. 6-12, A.2, A.3)
"""

import math
from dataclasses import asdict, dataclass, field
from typing import List, Optional

# App. A.2: rows = depth, width, non-root node budget; columns = acceptance, coverage (gap), waste
PAPER_MATRIX = ((0.55, 0.00, -0.75),
                (0.20, 0.90, -0.15),
                (0.70, 0.35, -0.65))


@dataclass
class RaptorConfig:
    # given by the paper
    init_depth: int = 6            # App. B.1: D = 6
    init_width: int = 5            # App. B.1: W = 5
    init_total: int = 30           # App. B.1: N = 30 incl. the root -> n = 29
    matrix: List[List[float]] = field(default_factory=lambda: [list(r) for r in PAPER_MATRIX])
    budget_step_mult: float = 2.0  # Sec. 3.3 / A.2: "twice the base step size" on the budget channel
    # NOT given by the paper (raptor_spec.md, "Unspecified"): calibrated on the train split
    a_ref: float = 3.0             # operating point of the smoothed acceptance length (tokens)
    g_ref: float = 0.5             # operating point of the smoothed frontier gap
    w_ref: float = 0.5             # operating point of the smoothed deep waste
    s_a: float = 1.0               # tanh normalisers sigma_i (Eq. 7)
    s_g: float = 0.25
    s_w: float = 0.25
    beta: float = 0.5              # EMA coefficient (Eq. 6)
    mu: float = 0.5                # momentum coefficient (Eq. 11)
    eta: float = 0.5               # base step size (Eq. 11)
    d_min: int = 1
    d_max: int = 8
    w_min: int = 2
    w_max: int = 8
    n_min: int = 9                 # N >= 10
    n_max: int = 59                # N <= 60
    exec_control: bool = True      # App. A.3 (limit + recovery + one-level reduction)

    def to_dict(self):
        return asdict(self)


def capacity(width, expansions):
    """Non-root candidates a ViSpec/EAGLE-2 tree holds after ``expansions`` expansions."""
    return width + expansions * width * width


def _round_half_up(x):
    return int(math.floor(x + 0.5))


class RaptorCore:
    def __init__(self, cfg: RaptorConfig):
        self.cfg = cfg
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        c = self.cfg
        self.D, self.W = int(c.init_depth), int(c.init_width)
        self.n = min(int(c.init_total) - 1, capacity(self.W, self.D))
        self.Bf = [float(self.D), float(self.W), float(self.n)]
        self.v = [0.0, 0.0, 0.0]
        self.ema = [None, None, None]
        self.shallow_count = 0
        self.limit = None            # requested additional expansion limit c_t (None = unset)
        self.round = None            # plan of the current round
        self.log = []                # per-round audit rows (optional)

    # ------------------------------------------------------------------ before the tree
    def plan(self):
        c = self.cfg
        expansions = self.D
        reduced = False
        if (c.exec_control and self.shallow_count >= 2 and self.D - 1 >= 1
                and capacity(self.W, self.D - 1) >= self.n):
            expansions = self.D - 1
            reduced = True
        c_eff = None
        if c.exec_control and self.limit is not None:
            c_eff = max(1, min(int(self.limit), expansions))
        self.round = {"D": self.D, "W": self.W, "n": self.n, "E": expansions, "c_eff": c_eff,
                      "reduced": reduced}
        return expansions, self.W, self.n, c_eff

    def stop_after(self, k):
        """After k expansions: stop at the effective limit if the pool already covers n."""
        r = self.round
        if k >= r["E"]:
            return True
        if r["c_eff"] is not None and k >= r["c_eff"] and capacity(r["W"], k) >= r["n"]:
            return True
        return False

    def executed_expansions(self):
        """Expansions the drafter runs this round (used by the simulator)."""
        k = 0
        while True:
            k += 1
            if self.stop_after(k):
                return k

    # ------------------------------------------------------------------ after verification
    def update(self, a, g, w, exhausted, tree_depth, keep_log=False):
        c = self.cfg
        r = self.round
        shallow = (not exhausted) and (a <= tree_depth / 2.0) and (tree_depth - a >= 2)
        # Eq. 6: EMA, initialised with the first observation of each signal
        obs = (float(a), float(g), float(w))
        for i in range(3):
            self.ema[i] = obs[i] if self.ema[i] is None else c.beta * self.ema[i] + (1 - c.beta) * obs[i]
        a_bar, g_bar, w_bar = self.ema
        # Eq. 7-8 with the signs of App. A.2 (acceptance below its operating point -> positive)
        P = (math.tanh((c.a_ref - a_bar) / c.s_a),
             math.tanh((g_bar - c.g_ref) / c.s_g),
             math.tanh((w_bar - c.w_ref) / c.s_w))
        M = c.matrix
        dB = [M[i][0] * P[0] + M[i][1] * P[1] + M[i][2] * P[2] for i in range(3)]
        # Eq. 11: momentum velocity, continuous configuration; budget channel gets 2 * eta
        steps = (c.eta, c.eta, c.budget_step_mult * c.eta)
        for i in range(3):
            self.v[i] = c.mu * self.v[i] + (1 - c.mu) * dB[i]
            self.Bf[i] += steps[i] * self.v[i]
        # Sec. 3.3: bounds and candidate capacity on the continuous state, then round + integer check
        Df = min(max(self.Bf[0], c.d_min), c.d_max)
        Wf = min(max(self.Bf[1], c.w_min), c.w_max)
        nf = min(max(self.Bf[2], c.n_min), c.n_max)
        nf = min(nf, Wf + Df * Wf * Wf)
        self.Bf = [Df, Wf, nf]
        D_new = min(max(_round_half_up(Df), c.d_min), c.d_max)
        W_new = min(max(_round_half_up(Wf), c.w_min), c.w_max)
        n_new = min(max(_round_half_up(nf), c.n_min), c.n_max)
        n_new = min(n_new, capacity(W_new, D_new))
        # App. A.3: execution limit for the next round
        if c.exec_control:
            d_bar = min(self.D, D_new)
            if shallow:
                limit = min(2, d_bar)
            elif exhausted and r is not None and r["c_eff"] is not None:
                limit = min(r["c_eff"] + 1, d_bar)
            else:
                limit = None
            self.limit = limit
            self.shallow_count = self.shallow_count + 1 if shallow else 0
        if keep_log:
            self.log.append({"D": r["D"] if r else None, "W": r["W"] if r else None, "n": r["n"] if r else None,
                             "E": r["E"] if r else None, "c_eff": r["c_eff"] if r else None,
                             "a": a, "g": round(g, 4), "w": round(w, 4), "exh": bool(exhausted),
                             "shallow": bool(shallow), "tree_depth": tree_depth,
                             "P": [round(x, 3) for x in P]})
        self.D, self.W, self.n = D_new, W_new, n_new
        return shallow
