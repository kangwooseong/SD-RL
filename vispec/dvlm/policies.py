"""Training-free commit rules of PREREG_draft.md section 4.1 / 4.2 / 4.6 and the classifier wrapper of
section 4.4, every one a ``CommitPolicy`` with ``select(state) -> bool[L]`` over the StepState of
vispec/dvlm/decode.py. Notation (section 4): M = state.eligible (masked positions before the stop
position inside the block), c_i = state.conf[i] (probability of the argmax token; -inf outside M);
"at least one" = if the rule's set is empty, commit the single position with the largest c_i
(fast_dllm_hook.py:431-432) — applied inside every rule and again by the decoder.

Public API (ids as in PREREG section 4.2)
  SequentialPolicy()                     B0: {argmax_i in M of c_i} (one token per step)
  TopKPolicy(k)                          B1: the k largest c_i (all of M when |M| < k)
  ThresholdPolicy(tau)                   B2: {i in M : c_i >= tau}, at least one (Fast-dLLM Alg. 1)
  FactorPolicy(f)                        B2': the released LLaDA-V (n+1) rule, line by line from
                                         fast_dllm_hook.py:427-445 (threshold=f): sorted confidences of ALL
                                         masked positions, accept while sorted[n] >= 1 - f/(n+1) (threshs[0] = -1),
                                         the "+1 when the loop stops at 0 or at the last index" quirk kept
  SchedulePolicy(steps)                  the plain loop / hook with threshold=None: topk(c, num_transfer_tokens[i])
                                         with the per-block schedule of fast_dllm_hook.py:460-473 (k clipped to |M|)
  EBSamplerPolicy(gamma)                 B3: M sorted by entropy ascending, the largest prefix S with
                                         sum_S H - max_S H <= gamma (2505.24857 Eq. 2), at least one
  MarginPolicy(m)                        B5: {i in M : top1_i - top2_i >= m}, at least one
  L2RPrefixPolicy(tau)                   B6: M in left-to-right order, the longest prefix with every c_i >= tau,
                                         at least one
  AntiPolicy(k=4)                        control: the k least confident positions of M
  RandomKPolicy(k=2, seed=0)             control: k uniformly random positions of M; RNG seeded from
                                         (seed, sample_id) in reset()
  ClassifierPolicy(score_fn, theta, fallback="conf")
                                         section 4.4 deployment: {i in M : p_clf(i) >= theta}, at least one;
                                         score_fn(state) -> float[L] (numpy or torch); fallback "conf" = argmax c_i
                                         (section 4 notation) or "score" = argmax p_clf
  at_least_one(sel, state)               the fallback helper
  factor_rule(conf, mask, f) -> bool[L]  the (n+1) rule as a function (used by FactorPolicy)
  POLICIES                               name -> class; make_policy(name, **kwargs)
Importing this module never imports setproctitle.
"""

from typing import Callable, Dict

import numpy as np
import torch

from .decode import NEG_INF, CommitPolicy, StepState, num_transfer_tokens, stable_seed


def at_least_one(sel: torch.Tensor, state: StepState) -> torch.Tensor:
    """If ``sel`` (restricted to M) is empty, commit the position with the largest confidence."""
    sel = sel & state.eligible
    if not bool(sel.any()) and state.n_eligible > 0:
        sel = sel.clone()
        sel[state.argmax_eligible()] = True
    return sel


def _topk_mask(conf: torch.Tensor, k: int) -> torch.Tensor:
    sel = torch.zeros_like(conf, dtype=torch.bool)
    if k > 0:
        _, idx = torch.topk(conf, k=k)
        sel[idx] = True
    return sel


class SequentialPolicy(CommitPolicy):
    """B0 (section 4.1): the single most confident masked position; defines y* and NFE_B0."""

    name = "b0"

    def select(self, state: StepState):
        return _topk_mask(state.conf, 1 if state.n_eligible > 0 else 0)


class TopKPolicy(CommitPolicy):
    name = "topk"

    def __init__(self, k: int):
        self.k = int(k)

    def select(self, state: StepState):
        return _topk_mask(state.conf, min(self.k, state.n_eligible))

    def config(self):
        return {"name": self.name, "k": self.k}


class ThresholdPolicy(CommitPolicy):
    """B2: Fast-dLLM Algorithm 1 threshold rule (2505.22618): every c_i >= tau, at least one."""

    name = "threshold"

    def __init__(self, tau: float):
        self.tau = float(tau)

    def select(self, state: StepState):
        return at_least_one(state.eligible & (state.conf >= self.tau), state)

    def config(self):
        return {"name": self.name, "tau": self.tau}


def factor_rule(conf: torch.Tensor, mask: torch.Tensor, f: float) -> torch.Tensor:
    """fast_dllm_hook.py:427-445 for one row (``threshold`` = f): the (n+1) rule over ALL masked positions
    (``mask`` = the hook's mask_index, ``conf`` = its confidence with -inf outside M)."""
    num_transfer_tokens_j = int(mask.sum())
    transfer_index = torch.zeros_like(conf, dtype=torch.bool)
    if num_transfer_tokens_j == 0:
        return transfer_index
    ns = list(range(1, num_transfer_tokens_j + 1))
    es = [f / (n + 1) for n in ns]
    threshs = [1 - e for e in es]
    threshs[0] = -1  # at least one token is transferred
    sorted_confidence = torch.sort(conf[mask], dim=-1, descending=True)[0]
    assert len(sorted_confidence) == len(threshs)
    for top_i in range(len(threshs)):
        if sorted_confidence[top_i] < threshs[top_i]:
            break
    if top_i == 0 or top_i == len(threshs) - 1:
        top_i += 1
    _, select_index = torch.topk(conf, k=top_i)
    transfer_index[select_index] = True
    return transfer_index


class FactorPolicy(CommitPolicy):
    """B2': the released LLaDA-V rule (generate_demo.py:76 threshold=1 is f = 1). The raw set may contain
    positions with c = -inf (masked but after the stop position) through the hook's "+1" quirk; the
    decoder drops them (guarantee) and counts them as n_dropped."""

    name = "factor"

    def __init__(self, f: float):
        self.f = float(f)

    def select(self, state: StepState):
        return factor_rule(state.conf, state.mask, self.f)

    def config(self):
        return {"name": self.name, "f": self.f}


class SchedulePolicy(CommitPolicy):
    """The hook with threshold=None / the plain loop: commit num_transfer_tokens[i] positions, the per-block
    uniform schedule of fast_dllm_hook.py:460-473 over the block's initial masked count. steps = steps per
    block (the hook divides ``steps`` by the number of blocks, :226-227). k is clipped to |M| so the set stays
    legal (the hook's topk would pick -inf positions when k > |M|; the decoder would drop them anyway)."""

    name = "schedule"

    def __init__(self, steps: int):
        self.steps = int(steps)

    def select(self, state: StepState):
        sched = num_transfer_tokens(state.block_initial_masked, self.steps)
        k = sched[state.step] if state.step < len(sched) else 0
        return _topk_mask(state.conf, min(max(k, 0), state.n_eligible))

    def config(self):
        return {"name": self.name, "steps": self.steps}


class EBSamplerPolicy(CommitPolicy):
    """B3 (2505.24857 Eq. 2): entropy-bounded set; |S| = 1 always satisfies the bound (sum - max = 0)."""

    name = "eb"

    def __init__(self, gamma: float):
        self.gamma = float(gamma)

    def select(self, state: StepState):
        sel = torch.zeros_like(state.eligible)
        pos = state.eligible.nonzero().flatten()
        if pos.numel() == 0:
            return sel
        H = state.entropy[pos].to(torch.float64)
        order = torch.argsort(H, stable=True)
        Hs = H[order]
        csum = torch.cumsum(Hs, 0)
        cmax = torch.cummax(Hs, 0)[0]
        ok = (csum - cmax) <= self.gamma  # prefix n = idx + 1 satisfies the bound
        n = int(ok.nonzero().flatten().max()) + 1 if bool(ok.any()) else 0
        n = max(n, 1)
        sel[pos[order[:n]]] = True
        return at_least_one(sel, state)

    def config(self):
        return {"name": self.name, "gamma": self.gamma}


class MarginPolicy(CommitPolicy):
    name = "margin"

    def __init__(self, m: float):
        self.m = float(m)

    def select(self, state: StepState):
        return at_least_one(state.eligible & (state.margin.to(torch.float64) >= self.m), state)

    def config(self):
        return {"name": self.name, "m": self.m}


class L2RPrefixPolicy(CommitPolicy):
    """B6: M in left-to-right order (committed positions in between do not break the run), the longest
    prefix with every c_i >= tau; at least one (argmax c_i when the leftmost is below tau)."""

    name = "l2r"

    def __init__(self, tau: float):
        self.tau = float(tau)

    def select(self, state: StepState):
        sel = torch.zeros_like(state.eligible)
        pos = state.eligible.nonzero().flatten()  # ascending
        for p in pos.tolist():
            if float(state.conf[p]) >= self.tau:
                sel[p] = True
            else:
                break
        return at_least_one(sel, state)

    def config(self):
        return {"name": self.name, "tau": self.tau}


class AntiPolicy(CommitPolicy):
    """Control (section 4.6): the k least confident positions of M."""

    name = "anti"

    def __init__(self, k: int = 4):
        self.k = int(k)

    def select(self, state: StepState):
        sel = torch.zeros_like(state.eligible)
        pos = state.eligible.nonzero().flatten()
        k = min(self.k, pos.numel())
        if k > 0:
            _, idx = torch.topk(-state.conf[pos], k=k)
            sel[pos[idx]] = True
        return sel

    def config(self):
        return {"name": self.name, "k": self.k}


class RandomKPolicy(CommitPolicy):
    """Control (section 4.6): k uniformly random positions of M (seed 0); the RNG is re-seeded per prompt
    from (seed, sample_id) in reset() so shards and resumes are reproducible."""

    name = "random"

    def __init__(self, k: int = 2, seed: int = 0):
        self.k, self.seed = int(k), int(seed)
        self.rng = np.random.default_rng(self.seed)

    def reset(self, sample_id=None):
        self.rng = np.random.default_rng(stable_seed(self.seed, sample_id))

    def select(self, state: StepState):
        sel = torch.zeros_like(state.eligible)
        pos = state.eligible.nonzero().flatten().cpu().numpy()
        k = min(self.k, len(pos))
        if k > 0:
            pick = self.rng.choice(pos, size=k, replace=False)
            sel[torch.as_tensor(pick, device=sel.device, dtype=torch.long)] = True
        return sel

    def config(self):
        return {"name": self.name, "k": self.k, "seed": self.seed}


class ClassifierPolicy(CommitPolicy):
    """Section 4.4 deployment of a per-position classifier: commit {i in M : p_clf(i) >= theta}, at least
    one. ``score_fn(state)`` returns the classifier probabilities for the L window positions (values
    outside M are ignored). ``fallback`` names the at-least-one position: "conf" = argmax c_i (the
    section 4 notation, default) or "score" = argmax p_clf over M."""

    name = "classifier"

    def __init__(self, score_fn: Callable[[StepState], object], theta: float, fallback: str = "conf", label: str = ""):
        assert fallback in ("conf", "score")
        self.score_fn, self.theta, self.fallback, self.label = score_fn, float(theta), fallback, str(label)
        self.last_scores = None

    def select(self, state: StepState):
        p = self.score_fn(state)
        p = torch.as_tensor(np.asarray(p, dtype=np.float64) if not isinstance(p, torch.Tensor) else p,
                            device=state.conf.device).to(torch.float64).reshape(state.L)
        self.last_scores = p
        sel = state.eligible & (p >= self.theta)
        if not bool(sel.any()) and state.n_eligible > 0:
            sel = sel.clone()
            if self.fallback == "score":
                pm = torch.where(state.eligible, p, torch.full_like(p, NEG_INF))
                sel[int(torch.argmax(pm))] = True
            else:
                sel[state.argmax_eligible()] = True
        return sel

    def config(self):
        return {"name": self.name, "theta": self.theta, "fallback": self.fallback, "label": self.label}


POLICIES: Dict[str, type] = {
    "b0": SequentialPolicy, "topk": TopKPolicy, "threshold": ThresholdPolicy, "factor": FactorPolicy,
    "schedule": SchedulePolicy, "eb": EBSamplerPolicy, "margin": MarginPolicy, "l2r": L2RPrefixPolicy,
    "anti": AntiPolicy, "random": RandomKPolicy, "classifier": ClassifierPolicy,
}


def make_policy(name: str, **kwargs) -> CommitPolicy:
    if name not in POLICIES:
        raise KeyError(f"unknown policy {name!r}; choose from {sorted(POLICIES)}")
    return POLICIES[name](**kwargs)
