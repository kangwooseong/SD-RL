"""Forced-wrong-commit census of PREREG_draft.md §5.3 (readout R3; horizon regression inputs).

On the B0 trajectory of a prompt, at a step s inside a stratum of NFE_B0 (first 20 % / middle 60 % /
last 20 %), the most confident masked position whose argmax differs from y* is committed (its wrong
argmax token) and decoding continues with B0 (argmax confidence, one token per step). Registered runs:
early, late, early+late (the late write on the already diverged trajectory), placebo (the most confident
*safe* position early); the mid run is added for the horizon regression (three horizons per prompt).
Placebo (review defect 3, FIX-3): y* is B0's own output, so B0's pick at a step is a safe position whenever
it lies inside y*'s support, and it is the most confident one: the literal placebo IS B0's trajectory. It is
therefore recorded from the B0 trace without a forward when its position equals B0's pick ("equals_b0",
"forwards" 0; run as usual otherwise), and the informative control is run as "placebo_other": the most
confident safe position OTHER than B0's own pick, early (the same deferral of B0's pick that every
wrong-commit run makes, without a wrong token). Which of the two is R3's registered placebo is the PREREG
section 5.3 amendment (HANDOFF.md section 0).
Outcomes per run: positions_differing (final support positions != y*), divergence_len (later steps whose
argmax set differs from the B0 trace), nfe, forwards (continuation forwards spent), output_ids (for
harmless(p) by the caller); per prompt: compounding = differing(both) / (differing(early) + differing(late));
across prompts: the OLS slope of positions_differing on the horizon NFE_B0 - s. Every forward goes through
the oracle module's window forward and reference loop (API_ORACLE.md). Importing this module imports only
torch / numpy.

Public API
  strata(nfe_b0) -> {"early": (lo, hi), "mid": (lo, hi), "late": (lo, hi)}     0-based step ranges, inclusive
  b0_pick(rec) -> bool[L]                              B0's choice on a state: argmax confidence (one position)
  candidates(rec, ystar, supp, kind, b0_sel=None) -> bool[L]
                                                       wrong / safe / safe_other (safe minus B0's pick) eligible
                                                       support positions of a step
  choose_step(b0, ystar, supp, stratum, kind, rng) -> int | None
                                                       a seeded uniform step of the stratum with a candidate
  CensusPolicy(interventions, ystar, supp)            B0 with one-position interventions {step: kind}
  run_intervention(fwd, b0, ystar, interventions, mask_id, eos_id, **kw) -> dict
  b0_replay_outcome(b0, ystar, s, entry, mask_id, eos_id) -> dict   an intervention equal to B0's own pick
  run_census_prompt(fwd, b0, ystar, mask_id, eos_id, seed=0, runs=RUNS, **kw) -> dict
  compounding(prompt_result) -> float               differing(both) / (differing(early) + differing(late))
  horizon_pairs(prompt_result) -> [(horizon, positions_differing)]   single-intervention runs
  horizon_slope(pairs) -> {"slope", "intercept", "n"}  OLS of positions_differing on NFE_B0 - s
  summarize(prompt_results) -> dict                   per-run means, compounding mean, slope, placebo
  RUNS = ("early", "mid", "late", "both", "placebo", "placebo_other")
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from vispec.dvlm.oracle import SequentialB0, Trace, decode_window, support

RUNS = ("early", "mid", "late", "both", "placebo", "placebo_other")
RUN_PLAN = {  # run -> [(stratum, kind)]
    "early": [("early", "wrong")],
    "mid": [("mid", "wrong")],
    "late": [("late", "wrong")],
    "both": [("early", "wrong"), ("late", "wrong")],
    "placebo": [("early", "safe")],  # literal section 5.3 (B0's own pick whenever that is inside y*'s support)
    "placebo_other": [("early", "safe_other")],  # FIX-3: the most confident safe position other than B0's pick
}


def strata(nfe_b0: int) -> Dict[str, Tuple[int, int]]:
    """Inclusive 0-based step ranges: early = the first 20 % of the steps (at least one), late = the last
    20 % (at least one, disjoint from early when NFE_B0 >= 2), mid = the rest (empty -> (lo, lo - 1))."""
    n = int(nfe_b0)
    if n <= 0:
        raise ValueError("nfe_b0 must be positive")
    k = max(1, int(math.floor(0.2 * n)))
    early = (0, min(k, n) - 1)
    late = (max(n - k, early[1] + 1), n - 1) if n >= 2 else (0, 0)
    mid = (early[1] + 1, late[0] - 1)
    return {"early": early, "mid": mid, "late": late}


def b0_pick(rec) -> torch.Tensor:
    """B0's choice on a state or step record (oracle.SequentialB0): the eligible position with the largest
    confidence, as bool[L]."""
    return SequentialB0().select(rec)


def candidates(rec, ystar: torch.Tensor, supp: torch.Tensor, kind: str, b0_sel: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Eligible support positions of a step whose argmax is wrong (x0 != y*) or safe (x0 == y*); "safe_other" =
    the safe positions other than B0's own pick at that step (``b0_sel`` bool[L]; default b0_pick(rec))."""
    if kind == "wrong":
        return rec.eligible & supp & (rec.x0 != ystar)
    if kind in ("safe", "safe_other"):
        safe = rec.eligible & supp & (rec.x0 == ystar)
        if kind == "safe":
            return safe
        if b0_sel is None:
            b0_sel = b0_pick(rec)
        return safe & ~b0_sel.to(device=safe.device, dtype=torch.bool)
    raise ValueError(kind)


def choose_step(b0: Trace, ystar: torch.Tensor, supp: torch.Tensor, stratum: Tuple[int, int], kind: str, rng: np.random.Generator) -> Optional[int]:
    """A step drawn uniformly (seeded) among the stratum's steps that have a candidate; None if none has. On
    the B0 trace, B0's pick at a step is its logged commit (used by "safe_other")."""
    lo, hi = stratum
    steps = [t for t in range(lo, hi + 1) if t < len(b0.steps)
             and bool(candidates(b0.steps[t], ystar, supp, kind, b0_sel=b0.steps[t].commit).any())]
    if not steps:
        return None
    return int(steps[int(rng.integers(0, len(steps)))])


class CensusPolicy:
    """B0 (argmax confidence) except at the intervention steps, where the most confident candidate of the
    given kind is committed (its own argmax token: a wrong token for "wrong", y*'s token for "safe").
    `log` records the intervention (step, position, token, candidate count); a step without a candidate
    falls back to B0 and is logged with position None."""

    name = "census"

    def __init__(self, interventions: Dict[int, str], ystar: torch.Tensor, supp: torch.Tensor):
        self.interventions = {int(k): str(v) for k, v in interventions.items()}
        self.ystar = ystar
        self.supp = supp
        self.b0 = SequentialB0()
        self.reset()

    def reset(self, sample_id=None):
        self.log: List[Dict] = []

    def config(self):
        return {"name": self.name, "interventions": dict(self.interventions)}

    def select(self, state) -> torch.Tensor:
        kind = self.interventions.get(int(state.step))
        if kind is None:
            return self.b0.select(state)
        cand = candidates(state, self.ystar.to(state.x.device), self.supp.to(state.x.device), kind, b0_sel=self.b0.select(state))
        sel = torch.zeros_like(state.eligible)
        if not bool(cand.any()):
            self.log.append({"step": int(state.step), "kind": kind, "position": None, "token": None, "n_candidates": 0})
            return self.b0.select(state)
        score = torch.where(cand, state.conf, torch.full_like(state.conf, -float("inf")))
        i = int(torch.argmax(score))
        sel[i] = True
        self.log.append({"step": int(state.step), "kind": kind, "position": i, "token": int(state.x0[i]),
                         "ystar_token": int(self.ystar[i]), "conf": float(state.conf[i]), "n_candidates": int(cand.sum()),
                         "b0_position": int(torch.argmax(state.conf))})
        return sel


def _argmax_set(rec) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    pos = torch.nonzero(rec.masked).flatten()
    return tuple(pos.tolist()), tuple(rec.x0[pos].tolist())


def run_intervention(fwd, b0: Trace, ystar: torch.Tensor, interventions: Dict[int, str], mask_id: int, eos_id: int,
                     forbidden_ids: Sequence[int] = (), **kw) -> Dict:
    """Decode from the B0 window before the first intervention step with CensusPolicy; the steps before it
    are B0's own (shared, not recomputed): nfe = s0 + continuation steps. Outcomes as in the module doc."""
    if not interventions:
        raise ValueError("no intervention")
    s0 = min(int(s) for s in interventions)
    if s0 >= len(b0.steps):
        raise ValueError(f"intervention step {s0} beyond NFE_B0 = {len(b0.steps)}")
    supp = support(ystar, mask_id, eos_id)
    pol = CensusPolicy(interventions, ystar, supp)
    x_init = b0.steps[s0].x.clone()
    tr = decode_window(fwd, pol, b0.L, mask_id, eos_id, ystar=None, x_init=x_init, step0=s0, forbidden_ids=forbidden_ids, **kw)
    # outcomes
    n_diff = int((tr.tokens[supp] != ystar[supp]).sum())
    cont = {s0 + j: rec for j, rec in enumerate(tr.steps)}
    n_b0 = len(b0.steps)
    n_run = tr.nfe
    div = 0
    for t in range(s0 + 1, max(n_b0, n_run)):
        a = b0.steps[t] if t < n_b0 else None
        b = cont.get(t)
        if a is None or b is None or _argmax_set(a) != _argmax_set(b):
            div += 1
    return {
        "interventions": pol.log, "s": s0, "horizon": n_b0 - s0, "nfe": n_run, "nfe_b0": n_b0,
        "positions_differing": n_diff, "divergence_len": div, "eos_committed": tr.eos_committed,
        "output_ids": tr.output_ids(), "tokens": tr.tokens.tolist(), "n_tokens": tr.n_tokens,
        "applied": all(e["position"] is not None for e in pol.log) and len(pol.log) == len(interventions),
        "forwards": len(tr.steps),
    }


def _b0_own_pick_entry(b0: Trace, ystar: torch.Tensor, supp: torch.Tensor, s: int, kind: str) -> Optional[Dict]:
    """The CensusPolicy log entry of a ``kind`` intervention at B0 step s when its position is B0's own logged
    pick (then the run is B0's trajectory), else None."""
    rec = b0.steps[s]
    cand = candidates(rec, ystar, supp, kind, b0_sel=rec.commit)
    if not bool(cand.any()):
        return None
    i = int(torch.argmax(torch.where(cand, rec.conf, torch.full_like(rec.conf, -float("inf")))))
    if not bool(rec.commit[i]):
        return None
    return {"step": int(s), "kind": kind, "position": i, "token": int(rec.x0[i]), "ystar_token": int(ystar[i]),
            "conf": float(rec.conf[i]), "n_candidates": int(cand.sum()), "b0_position": i}


def b0_replay_outcome(b0: Trace, ystar: torch.Tensor, s: int, entry: Dict, mask_id: int, eos_id: int) -> Dict:
    """Outcome of an intervention at step s whose position is B0's own pick: the deterministic exact loop then
    reproduces B0's trajectory, so the outcome is read from the B0 trace without a forward ("equals_b0",
    "forwards" 0; the literal section-5.3 placebo, review defect 3)."""
    supp = support(ystar, mask_id, eos_id)
    n_b0 = len(b0.steps)
    return {"interventions": [entry], "s": int(s), "horizon": n_b0 - int(s), "nfe": n_b0, "nfe_b0": n_b0,
            "positions_differing": int((b0.tokens[supp] != ystar[supp]).sum()), "divergence_len": 0,
            "eos_committed": b0.eos_committed, "output_ids": b0.output_ids(), "tokens": b0.tokens.tolist(),
            "n_tokens": b0.n_tokens, "applied": True, "equals_b0": True, "forwards": 0}


def run_census_prompt(fwd, b0: Trace, ystar: torch.Tensor, mask_id: int, eos_id: int, seed: int = 0,
                      runs: Sequence[str] = RUNS, forbidden_ids: Sequence[int] = (), placebo_shortcut: bool = True, **kw) -> Dict:
    """All registered runs of one prompt. Steps are drawn once per (stratum, kind) with a generator
    seeded by `seed` so that `both` reuses the early / late steps of the single runs (the safe_other step is
    drawn last, so the other draws do not depend on it). A run whose stratum holds no candidate step is
    recorded as {"skipped": reason}. The literal placebo is read from the B0 trace when its position is B0's
    own pick (``placebo_shortcut``; False runs it through the loop, for tests)."""
    supp = support(ystar, mask_id, eos_id)
    st = strata(len(b0.steps))
    rng = np.random.default_rng(int(seed))
    chosen: Dict[Tuple[str, str], Optional[int]] = {}
    for name in ("early", "mid", "late"):
        chosen[(name, "wrong")] = choose_step(b0, ystar, supp, st[name], "wrong", rng)
    chosen[("early", "safe")] = choose_step(b0, ystar, supp, st["early"], "safe", rng)
    chosen[("early", "safe_other")] = choose_step(b0, ystar, supp, st["early"], "safe_other", rng)
    out: Dict = {"nfe_b0": len(b0.steps), "strata": st, "steps": {f"{k[0]}:{k[1]}": v for k, v in chosen.items()}, "runs": {}}
    for run in runs:
        plan = RUN_PLAN[run]
        steps = [chosen[(stratum, kind)] for stratum, kind in plan]
        if any(s is None for s in steps) or len(set(steps)) < len(steps):
            out["runs"][run] = {"skipped": "no candidate step in a stratum" if any(s is None for s in steps) else "strata steps coincide"}
            continue
        inter = {s: kind for s, (stratum, kind) in zip(steps, plan)}
        if run == "placebo":
            entry = _b0_own_pick_entry(b0, ystar, supp, steps[0], "safe")
            if entry is not None and placebo_shortcut:
                out["runs"][run] = b0_replay_outcome(b0, ystar, steps[0], entry, mask_id, eos_id)
                continue
            res = run_intervention(fwd, b0, ystar, inter, mask_id, eos_id, forbidden_ids=forbidden_ids, **kw)
            res["equals_b0"] = entry is not None
            out["runs"][run] = res
            continue
        out["runs"][run] = run_intervention(fwd, b0, ystar, inter, mask_id, eos_id, forbidden_ids=forbidden_ids, **kw)
    return out


def compounding(prompt_result: Dict) -> float:
    """differing(both) / (differing(early) + differing(late)); NaN when a run is missing or the sum is 0."""
    r = prompt_result["runs"]
    if any(k not in r or "skipped" in r[k] for k in ("early", "late", "both")):
        return float("nan")
    den = r["early"]["positions_differing"] + r["late"]["positions_differing"]
    return (r["both"]["positions_differing"] / den) if den > 0 else float("nan")


def horizon_pairs(prompt_result: Dict) -> List[Tuple[int, int]]:
    pairs = []
    for run in ("early", "mid", "late"):
        r = prompt_result["runs"].get(run)
        if r and "skipped" not in r:
            pairs.append((int(r["horizon"]), int(r["positions_differing"])))
    return pairs


def horizon_slope(pairs: Sequence[Tuple[float, float]]) -> Dict[str, float]:
    """OLS of positions_differing on the horizon NFE_B0 - s (slope NaN with < 2 distinct horizons)."""
    n = len(pairs)
    if n < 2:
        return {"slope": float("nan"), "intercept": float("nan"), "n": n}
    h = np.asarray([p[0] for p in pairs], dtype=np.float64)
    y = np.asarray([p[1] for p in pairs], dtype=np.float64)
    if np.ptp(h) == 0:
        return {"slope": float("nan"), "intercept": float(y.mean()), "n": n}
    slope, intercept = np.polyfit(h, y, 1)
    return {"slope": float(slope), "intercept": float(intercept), "n": n}


def summarize(prompt_results: Sequence[Dict]) -> Dict:
    """Per-run means of positions_differing / divergence_len / applied rate, total continuation forwards,
    the rate at which the run equalled B0 (literal placebo), mean compounding over the prompts where it is
    finite, the pooled horizon slope and the per-prompt lists (for the bootstrap)."""
    runs: Dict[str, Dict[str, List[float]]] = {}
    comp = []
    pairs: List[Tuple[int, int]] = []
    for pr in prompt_results:
        for run, r in pr["runs"].items():
            d = runs.setdefault(run, {"positions_differing": [], "divergence_len": [], "applied": [], "skipped": [],
                                      "forwards": [], "equals_b0": []})
            if "skipped" in r:
                d["skipped"].append(1.0)
                continue
            d["skipped"].append(0.0)
            d["positions_differing"].append(float(r["positions_differing"]))
            d["divergence_len"].append(float(r["divergence_len"]))
            d["applied"].append(float(bool(r["applied"])))
            if "forwards" in r:
                d["forwards"].append(float(r["forwards"]))
            if "equals_b0" in r:
                d["equals_b0"].append(float(bool(r["equals_b0"])))
        c = compounding(pr)
        if math.isfinite(c):
            comp.append(c)
        pairs.extend(horizon_pairs(pr))
    mean = lambda v: (float(np.mean(v)) if v else float("nan"))
    return {
        "n_prompts": len(prompt_results),
        "runs": {run: {"n": len(d["positions_differing"]), "skipped": int(sum(d["skipped"])),
                       "positions_differing_mean": mean(d["positions_differing"]), "divergence_len_mean": mean(d["divergence_len"]),
                       "applied_rate": mean(d["applied"]), "forwards_total": float(sum(d["forwards"])),
                       "equals_b0_rate": mean(d["equals_b0"])} for run, d in runs.items()},
        "compounding_mean": mean(comp), "compounding_n": len(comp), "compounding_values": comp,
        "horizon": horizon_slope(pairs), "horizon_pairs": pairs,
    }
