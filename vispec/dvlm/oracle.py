"""Hindsight oracles of PREREG_draft.md §4.3 / §4.5 (O1, O1+, O3, O4) over the exact-mode window loop.

Contract: vispec/dvlm/API_ORACLE.md (window forward `fwd(x [L]) -> (logits [L, V], hidden)`, the
`policy.select(state) -> bool[L]` protocol with hindsight writes through `state.x0`, traces in the
API_ANALYSIS.md npz format). Model-agnostic: the tiny stand-in of tests/dvlm and LLaDA-V (through
model.py) both enter as a `WindowForward`. Importing this module imports only torch / numpy.

Public API
  support(ystar, mask_id, eos_id=None) -> bool[L]        positions of the y* output (up to the first eos)
  reference_window(tokens, mask_id, eos_id) -> ystar     B0 final window with post-eos commits reset to mask
  find_stop(x, eos_id) -> int                              first committed eos in the window, else L (hook :336-348)
  WindowForward(embed_fn, forward_fn, prompt_embeds, mask_id, window_len=None)
                                                           fwd closure over `embed_tokens` / `forward(inputs_embeds)`
  State, make_state(fwd, x, step, mask_id, eos_id, ystar=None, forbidden_ids=(), stop_override=None,
                    keep_logits=False, hidden_proj=None)   one forward -> the policy state (hook :396-417)
  StepRecord, Trace(steps, tokens, ...)                    per-step log; .nfe .forced_commits .n_tokens
                                                           .eos_committed .output_ids() .to_npz() .commit_sets()
  decode_window(fwd, policy, L, mask_id, eos_id, ystar=None, x_init=None, step0=0, max_steps=None,
                forbidden_ids=(), keep_logits=False, hidden_proj=None) -> Trace
                                                           the reference exact loop (at least one commit, stop
                                                           exclusion, termination when M_t is empty)
  window_forward(model, prompt) -> WindowForward           from CORE's (ForwardModel, PromptInputs), exact mode
  SequentialB0()                                           PREREG §4.1 (argmax confidence, one token per step)
  O1Policy(ystar, mask_id, eos_id=None)                    PREREG §4.3 O1 (safe set; forced write = decode.Decision);
                                                           a CommitPolicy for decode.decode() and for decode_window()
  run_o1(fwd, ystar, L, mask_id, eos_id, **kw) -> Trace
  ReplayPolicy(trace) + replay(fwd, trace, mask_id, eos_id, **kw) -> Trace
                                                           G0(b): replay logged commit sets (forced tokens rewritten)
  run_o1plus(fwd, ystar, L, mask_id, eos_id, beam=3, **kw) -> O1PlusResult
                                                           PREREG §4.3 replanning beam (greedy chain always kept)
  o3_min_nfe(members) -> (nfe, arm); o3_table(per_prompt) -> {pid: (nfe, arm)}; o3_matched(rows, frac)
                                                           PREREG §4.3 O3 offline union / O3-matched
  run_o4(fwd, ystar, L, mask_id, eos_id, variant="all"|"c", c=8, cap=None, timing=None, stop_on_cycle=True, **kw)
        -> O4Result                                        PREREG §4.5 hindsight remask oracle; timing in O4_TIMINGS
                                                           (default per variant: O4_DEFAULT_TIMING); a repeated window
                                                           ends a run early with unchanged results (.forwards, .cycle_at)
  context_value(o4_result, o1_trace) -> dict               "context value of a wrong token" readout (§4.5)
"""

from __future__ import annotations

import dataclasses
import math
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

from vispec.dvlm.decode import Decision, argmax_excluding, top2_margin

Forward = Callable[[torch.Tensor], Tuple[torch.Tensor, Optional[torch.Tensor]]]


def _mask_of(state) -> torch.Tensor:
    """bool[L] masked positions of either state type (oracle.State.masked / decode.StepState.mask)."""
    m = getattr(state, "masked", None)
    return m if m is not None else state.mask


def _p_ystar_of(state, ystar: torch.Tensor, mask_id: int, supp: Optional[torch.Tensor] = None) -> torch.Tensor:
    """float64[L] p_i(y*[i]) at masked support positions (NaN elsewhere) from either state type."""
    p = getattr(state, "p_ystar", None)
    if p is not None:
        return p
    logits = state.logits
    if logits is None:
        raise ValueError("the state carries neither p_ystar nor logits; O1's forced commit needs one")
    if supp is None:
        supp = support(ystar, mask_id)
    V = logits.shape[-1]
    idx = torch.where(supp, ystar, torch.zeros_like(ystar)).clamp(0, V - 1)
    prob = torch.softmax(logits.double(), dim=-1).gather(1, idx.view(-1, 1)).squeeze(1)
    nan = torch.full_like(prob, float("nan"))
    return torch.where(_mask_of(state) & supp, prob, nan)


def window_forward(model, prompt) -> "WindowForward":
    """The exact-mode window forward of CORE's (ForwardModel, PromptInputs) pair (decode.py), i.e.
    `model.forward(cat(prompt_embeds, embed(x)))` sliced to the window."""
    return WindowForward(model.embed, lambda e: model.forward(e, None), prompt.prompt_embeds, model.mask_id)


# ----------------------------------------------------------------------------------------------
# window helpers
# ----------------------------------------------------------------------------------------------
def support(ystar: torch.Tensor, mask_id: int, eos_id: Optional[int] = None) -> torch.Tensor:
    """bool[L]: positions of y* = the B0 output (PREREG §3.3): committed tokens up to and including the
    first eos; tokens B0 committed after a position where the eos was committed later are part of the
    window but not of the output (hook :355-365) and are outside the support. The rest is never safe."""
    supp = ystar != mask_id
    if eos_id is not None:
        stop = find_stop(ystar, eos_id)
        supp = supp & (torch.arange(ystar.numel(), device=ystar.device) <= stop)
    return supp


def reference_window(tokens: torch.Tensor, mask_id: int, eos_id: int) -> torch.Tensor:
    """y* as a window: the B0 final window with every position after the first eos reset to the mask id
    (so `support(y*, mask_id)` and `support(y*, mask_id, eos_id)` agree)."""
    ys = tokens.clone()
    stop = find_stop(ys, eos_id)
    if stop < ys.numel():
        ys[stop + 1:] = mask_id
    return ys


def find_stop(x: torch.Tensor, eos_id: int) -> int:
    """Window-relative stop position: the first committed eos (hook :336-348), else L."""
    hits = torch.nonzero(x == eos_id, as_tuple=False)
    return int(hits[0, 0]) if hits.numel() else int(x.numel())


class WindowForward:
    """`fwd(x [L]) -> (logits [L, V] float32, hidden [L, D] | None)` from a model that offers
    `embed_tokens(ids [1, n]) -> [1, n, D]` and `forward(inputs_embeds [1, n, D]) -> (logits, hidden)`
    (PREREG §10 interface). `prompt_embeds` [1, P, D] (image + text, already merged) is bound once;
    the window embeddings are rebuilt from the token ids at every call (exact mode, no cache)."""

    def __init__(self, embed_fn, forward_fn, prompt_embeds: torch.Tensor, mask_id: int, window_len: Optional[int] = None):
        self.embed = embed_fn
        self.forward = forward_fn
        self.prompt_embeds = prompt_embeds
        self.mask_id = int(mask_id)
        self.window_len = window_len
        self.calls = 0

    def __call__(self, x: torch.Tensor):
        if self.window_len is not None and x.numel() != self.window_len:
            raise ValueError(f"window length {x.numel()} != {self.window_len}")
        ids = x.view(1, -1).to(self.prompt_embeds.device)
        emb = self.embed(ids).to(self.prompt_embeds.dtype)
        inputs = torch.cat([self.prompt_embeds, emb], dim=1)
        with torch.no_grad():
            out = self.forward(inputs)
        logits, hidden = (out if isinstance(out, (tuple, list)) else (out, None))
        P = self.prompt_embeds.shape[1]
        # copies of the window slices, not views: a view keeps the whole [1, P + L, .] forward output alive as long
        # as the state holding it (O1+ beam nodes keep theirs for the whole search; review defect 9, FIX-9)
        logits = logits[0, P:].to(dtype=torch.float32, copy=True)
        hidden = None if hidden is None else hidden[0, P:].clone()
        self.calls += 1
        return logits, hidden


# ----------------------------------------------------------------------------------------------
# state
# ----------------------------------------------------------------------------------------------
@dataclass
class State:
    """One forward of the window (API_ORACLE.md §2). `x0_raw`/`conf_raw` keep the argmax and its
    probability at every position (before the hook's `where(mask, x0, x)`, :416); O4 needs them at
    positions that held a wrong token during the forward."""

    step: int
    L: int
    V: int
    x: torch.Tensor
    masked: torch.Tensor
    stop_position: int
    block_end: int
    eligible: torch.Tensor
    x0: torch.Tensor
    conf: torch.Tensor
    entropy: torch.Tensor
    margin: torch.Tensor
    x0_raw: torch.Tensor
    conf_raw: torch.Tensor
    p_ystar: Optional[torch.Tensor] = None
    hidden: Optional[torch.Tensor] = None
    hidden64: Optional[torch.Tensor] = None
    logits: Optional[torch.Tensor] = None
    forced: Optional[torch.Tensor] = None
    step_time: float = 0.0

    @property
    def n_eligible(self) -> int:
        return int(self.eligible.sum())


def make_state(fwd: Forward, x: torch.Tensor, step: int, mask_id: int, eos_id: int, ystar: Optional[torch.Tensor] = None,
               forbidden_ids: Sequence[int] = (), stop_override: Optional[int] = None, keep_logits: bool = False,
               hidden_proj: Optional[torch.Tensor] = None) -> State:
    """Run one forward on window `x` and build the policy state (hook :303-317, :396-417).
    `stop_override` replaces the window's own stop position (O4 uses y*'s eos, known in hindsight)."""
    L = int(x.numel())
    t0 = time.perf_counter()
    logits, hidden = fwd(x)
    dt = time.perf_counter() - t0
    logits = logits.float()
    if logits.shape[0] != L:
        raise ValueError(f"fwd returned {tuple(logits.shape)} for a window of length {L}")
    V = int(logits.shape[1])
    masked = x == mask_id
    # hook :304-310: the hook's forbidden ids are -inf at masked positions only (so the softmax normaliser is the
    # hook's, :399); the mask id itself is excluded from the argmax at masked positions only, as CORE's
    # decode.Decoder does (a masked position must never commit the mask token; D1 / review defect 7, FIX-7)
    for tid in sorted(set(int(t) for t in forbidden_ids)):
        logits[:, tid] = torch.where(masked, torch.full_like(logits[:, tid], -float("inf")), logits[:, tid])
    stop = find_stop(x, eos_id) if stop_override is None else int(stop_override)
    block_end = L
    pos = torch.arange(L, device=x.device)
    eligible = masked & (pos < stop) & (pos < block_end)

    p = torch.softmax(logits.double(), dim=-1)  # hook :399 softmax in float64
    x0_raw = argmax_excluding(logits, mask_id, masked)
    conf_raw = p.gather(1, x0_raw.view(-1, 1)).squeeze(1)
    x0 = torch.where(masked, x0_raw, x)  # hook :416
    neg_inf = torch.full_like(conf_raw, -float("inf"))
    conf = torch.where(eligible, conf_raw, neg_inf)  # hook :407-417
    nan = torch.full_like(conf_raw, float("nan"))
    plogp = torch.where(p > 0, p * torch.log(p.clamp_min(1e-300)), torch.zeros_like(p))
    entropy = torch.where(masked, -plogp.sum(-1), nan)
    margin = torch.where(masked, top2_margin(p, mask_id, masked), nan)
    p_ystar = None
    if ystar is not None:
        supp = support(ystar, mask_id, eos_id)
        idx = torch.where(supp, ystar, torch.zeros_like(ystar)).clamp(0, V - 1)
        p_ystar = torch.where(masked & supp, p.gather(1, idx.view(-1, 1)).squeeze(1), nan)
    hidden64 = None
    if hidden is not None and hidden_proj is not None:
        hidden64 = (hidden.float() @ hidden_proj.to(hidden.device).float()) * masked.unsqueeze(-1).float()
    return State(step=int(step), L=L, V=V, x=x.clone(), masked=masked, stop_position=stop, block_end=block_end,
                 eligible=eligible, x0=x0.clone(), conf=conf, entropy=entropy, margin=margin, x0_raw=x0_raw, conf_raw=conf_raw,
                 p_ystar=p_ystar, hidden=hidden, hidden64=hidden64, logits=(logits if keep_logits else None),
                 forced=torch.zeros(L, dtype=torch.bool, device=x.device), step_time=dt)


# ----------------------------------------------------------------------------------------------
# trace
# ----------------------------------------------------------------------------------------------
@dataclass
class StepRecord:
    step: int
    x: torch.Tensor
    masked: torch.Tensor
    eligible: torch.Tensor
    stop_position: int
    block_end: int
    x0: torch.Tensor
    conf: torch.Tensor
    entropy: torch.Tensor
    margin: torch.Tensor
    p_ystar: Optional[torch.Tensor]
    commit: torch.Tensor
    forced: torch.Tensor
    written: torch.Tensor
    step_time: float
    hidden64: Optional[torch.Tensor] = None
    extra: Dict[str, float] = field(default_factory=dict)

    @property
    def n_commit(self) -> int:
        return int(self.commit.sum())


@dataclass
class Trace:
    """One prompt under one arm. `tokens` = final window (mask id where never committed)."""

    steps: List[StepRecord]
    tokens: torch.Tensor
    L: int
    mask_id: int
    eos_id: int
    step0: int = 0
    arm: str = ""

    @property
    def nfe(self) -> int:
        return self.step0 + len(self.steps)

    @property
    def forced_commits(self) -> int:
        return int(sum(int(s.forced.sum()) for s in self.steps))

    @property
    def forced_steps(self) -> int:
        return int(sum(1 for s in self.steps if bool(s.forced.any())))

    @property
    def eos_committed(self) -> bool:
        return bool((self.tokens == self.eos_id).any())

    @property
    def stop_position(self) -> int:
        return find_stop(self.tokens, self.eos_id)

    @property
    def n_tokens(self) -> int:
        """Committed tokens up to and including eos (PREREG §4.1); all committed tokens when no eos."""
        if self.eos_committed:
            return self.stop_position + 1
        return int((self.tokens != self.mask_id).sum())

    def output_ids(self) -> List[int]:
        if self.eos_committed:
            return self.tokens[: self.stop_position + 1].tolist()
        return self.tokens.tolist()

    def commit_sets(self) -> List[torch.Tensor]:
        return [s.commit for s in self.steps]

    def to_npz(self) -> Dict[str, np.ndarray]:
        """Arrays with the keys of API_ANALYSIS.md §1 (T = len(steps))."""
        T, L = len(self.steps), self.L
        c = lambda key, dtype: np.stack([getattr(s, key).detach().cpu().numpy().astype(dtype) for s in self.steps]) if T else np.zeros((0, L), dtype)
        out = {
            "masked": c("masked", np.bool_), "commit": c("commit", np.bool_), "x0": c("x0", np.int32),
            "conf": np.where(c("masked", np.bool_), np.where(np.isfinite(c("conf", np.float32)), c("conf", np.float32), np.nan), np.nan).astype(np.float32),
            "entropy": c("entropy", np.float32), "margin": c("margin", np.float32),
            "stop_position": np.array([s.stop_position for s in self.steps], dtype=np.int32),
            "block_end": np.array([s.block_end for s in self.steps], dtype=np.int32),
            "refresh": np.ones(T, dtype=np.bool_),
            "step_time": np.array([s.step_time for s in self.steps], dtype=np.float32),
            "forced": c("forced", np.bool_),
            "tokens": self.tokens.detach().cpu().numpy().astype(np.int32),
        }
        if T and self.steps[0].p_ystar is not None:
            out["p_ystar"] = c("p_ystar", np.float32)
        if T and self.steps[0].hidden64 is not None:
            out["hidden64"] = np.stack([s.hidden64.detach().cpu().numpy().astype(np.float32) for s in self.steps])
        return out


# ----------------------------------------------------------------------------------------------
# reference loop
# ----------------------------------------------------------------------------------------------
def decode_window(fwd: Forward, policy, L: int, mask_id: int, eos_id: int, ystar: Optional[torch.Tensor] = None, *,
                  x_init: Optional[torch.Tensor] = None, step0: int = 0, max_steps: Optional[int] = None,
                  forbidden_ids: Sequence[int] = (), keep_logits: bool = False, hidden_proj: Optional[torch.Tensor] = None,
                  device=None) -> Trace:
    """Exact-mode loop (fast_dllm_hook.py:257-348 with the commit decision replaced by `policy.select`).
    Every iteration is one forward; it commits `select(state) & eligible`, or the most confident
    eligible position when that is empty (:431-432), writing `state.x0` (so a hindsight policy's write
    to `state.x0` lands); it stops when no masked position remains before the stop position."""
    if x_init is None:
        x = torch.full((L,), mask_id, dtype=torch.long, device=device)
    else:
        x = x_init.clone().to(dtype=torch.long)
    if ystar is not None:
        ystar = ystar.to(x.device)
    if hasattr(policy, "reset"):
        policy.reset()
    cap = L if max_steps is None else int(max_steps)
    steps: List[StepRecord] = []
    for step in range(step0, step0 + cap):
        if not ((x == mask_id) & (torch.arange(L, device=x.device) < find_stop(x, eos_id))).any():
            break
        st = make_state(fwd, x, step, mask_id, eos_id, ystar=ystar, forbidden_ids=forbidden_ids, keep_logits=keep_logits, hidden_proj=hidden_proj)
        out = policy.select(st)
        if isinstance(out, Decision) or (not isinstance(out, torch.Tensor) and hasattr(out, "tokens")):
            sel, tokens = out.select, out.tokens
        else:
            sel, tokens = out, None
        sel = torch.as_tensor(sel).to(device=x.device, dtype=torch.bool) & st.eligible
        if not sel.any():
            sel = torch.zeros_like(st.eligible)
            sel[int(torch.argmax(st.conf))] = True  # hook :431-432, topk(confidence, 1)
        commit_tokens = st.x0.clone()
        forced = torch.zeros_like(sel)
        if tokens is not None:
            tokens = torch.as_tensor(tokens, device=x.device, dtype=torch.long).reshape(L)
            forced = sel & (tokens != st.x0)
            commit_tokens = torch.where(sel, tokens, commit_tokens)
        st.forced = forced
        written = commit_tokens[sel].clone()  # the record keeps x0 = argmax; `written` = the tokens committed
        x[sel] = commit_tokens[sel]
        steps.append(StepRecord(step=step, x=st.x, masked=st.masked, eligible=st.eligible, stop_position=st.stop_position,
                                block_end=st.block_end, x0=st.x0, conf=st.conf, entropy=st.entropy, margin=st.margin,
                                p_ystar=st.p_ystar, commit=sel, forced=forced, written=written, step_time=st.step_time,
                                hidden64=st.hidden64))
    return Trace(steps=steps, tokens=x, L=L, mask_id=mask_id, eos_id=eos_id, step0=step0, arm=getattr(policy, "name", ""))


# ----------------------------------------------------------------------------------------------
# policies: B0, O1, replay
# ----------------------------------------------------------------------------------------------
class SequentialB0:
    """PREREG §4.1: commit the single eligible position with the largest confidence."""

    name = "b0"

    def reset(self, sample_id=None):
        pass

    def config(self):
        return {"name": self.name}

    def select(self, state) -> torch.Tensor:
        sel = torch.zeros_like(state.eligible)
        if state.eligible.any():
            sel[int(torch.argmax(state.conf))] = True
        return sel


class O1Policy:
    """PREREG §4.3 O1 greedy lossless: S = {i in M : x0[i] == y*[i]}; commit S; if S is empty commit the
    single position i* = argmax_{i in M} p_i(y*[i]) and write y*[i*] (the only hindsight write, counted)."""

    name = "o1"

    def __init__(self, ystar: torch.Tensor, mask_id: int, eos_id: Optional[int] = None):
        self.ystar = ystar
        self.mask_id = int(mask_id)
        self.eos_id = eos_id
        self.supp = support(ystar, mask_id, eos_id)
        self.reset()

    def reset(self, sample_id=None):
        self.forced = 0
        self.steps = 0

    def config(self):
        return {"name": self.name, "n_support": int(self.supp.sum())}

    def safe_set(self, state) -> torch.Tensor:
        dev = state.x.device
        return state.eligible & self.supp.to(dev) & (state.x0 == self.ystar.to(dev))

    def select(self, state):
        """bool[L] (the safe set) or a Decision carrying the forced hindsight token."""
        self.steps += 1
        safe = self.safe_set(state)
        if safe.any():
            return safe
        dev = state.x.device
        ystar = self.ystar.to(dev)
        cand = state.eligible & self.supp.to(dev)
        if not cand.any():
            raise RuntimeError("O1: no masked position inside the y* support although the loop did not stop")
        p_ystar = _p_ystar_of(state, ystar, self.mask_id, self.supp.to(dev))
        score = torch.where(cand, torch.nan_to_num(p_ystar, nan=-float("inf")), torch.full_like(p_ystar, -float("inf")))
        i = int(torch.argmax(score))
        self.forced += 1
        sel = torch.zeros_like(state.eligible)
        sel[i] = True
        tokens = state.x0.clone()
        tokens[i] = ystar[i]
        return Decision(select=sel, tokens=tokens)


def run_o1(fwd: Forward, ystar: torch.Tensor, L: int, mask_id: int, eos_id: int, **kw) -> Trace:
    """O1 trajectory of one prompt; `trace.tokens` equals y* on the support by construction."""
    tr = decode_window(fwd, O1Policy(ystar, mask_id, eos_id), L, mask_id, eos_id, ystar=ystar, **kw)
    tr.arm = "o1"
    return tr


class ReplayPolicy:
    """G0(b): replay the logged commit sets of a trace; logged forced positions are rewritten with the
    logged tokens (the hindsight writes), everything else takes the fresh forward's argmax."""

    name = "replay"

    def __init__(self, trace: Trace):
        self.trace = trace
        self.reset()

    def reset(self, sample_id=None):
        self.t = 0

    def select(self, state):
        rec = self.trace.steps[self.t]
        self.t += 1
        dev = state.x.device
        sel = rec.commit.to(dev).clone()
        if not bool(rec.forced.any()):
            return sel
        tokens = state.x0.clone()
        idx = torch.nonzero(rec.commit, as_tuple=False).view(-1)
        for j, i in enumerate(idx.tolist()):
            if bool(rec.forced[i]):
                tokens[i] = rec.written[j]
        return Decision(select=sel, tokens=tokens)


def replay(fwd: Forward, trace: Trace, mask_id: int, eos_id: int, **kw) -> Trace:
    out = decode_window(fwd, ReplayPolicy(trace), trace.L, mask_id, eos_id, max_steps=len(trace.steps), **kw)
    out.arm = "replay:" + trace.arm
    return out


# ----------------------------------------------------------------------------------------------
# O1+ replanning beam (PREREG §4.3)
# ----------------------------------------------------------------------------------------------
@dataclass
class _Node:
    x: torch.Tensor
    state: Optional[State]
    parent: Optional["_Node"]
    record: Optional[StepRecord]
    greedy: bool
    kind: str
    remaining: int = -1


@dataclass
class O1PlusResult:
    nfe: int
    trace: Trace
    nfe_greedy: Optional[int]
    forwards_total: int
    beam_sizes: List[int]
    winner_kind: str
    winner_greedy: bool


def _o1_children(node: _Node, ystar: torch.Tensor, supp: torch.Tensor, mask_id: int) -> List[Tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """(kind, commit set, tokens to write, forced flags) for the A / B / forced children of a node."""
    st = node.state
    safe = st.eligible & supp & (st.x0 == ystar)
    n_safe = int(safe.sum())
    out = []
    if n_safe == 0:
        cand = st.eligible & supp
        score = torch.where(cand, torch.nan_to_num(st.p_ystar, nan=-float("inf")), torch.full_like(st.p_ystar, -float("inf")))
        i = int(torch.argmax(score))
        sel = torch.zeros_like(safe)
        sel[i] = True
        x0w = st.x0.clone()
        x0w[i] = ystar[i]
        out.append(("A", sel, x0w, sel.clone()))
    else:
        out.append(("A", safe, st.x0, torch.zeros_like(safe)))
        if n_safe > 1:
            k = math.ceil(n_safe / 2)
            score = torch.where(safe, st.conf, torch.full_like(st.conf, -float("inf")))
            top = torch.topk(score, k=k).indices
            selb = torch.zeros_like(safe)
            selb[top] = True
            out.append(("B", selb, st.x0, torch.zeros_like(safe)))
    return out


def _chain_trace(node: _Node, L: int, mask_id: int, eos_id: int, arm: str) -> Trace:
    recs = []
    n = node
    while n.parent is not None:
        recs.append(n.record)
        n = n.parent
    recs.reverse()
    return Trace(steps=recs, tokens=node.x.clone(), L=L, mask_id=mask_id, eos_id=eos_id, arm=arm)


def run_o1plus(fwd: Forward, ystar: torch.Tensor, L: int, mask_id: int, eos_id: int, beam: int = 3, max_steps: Optional[int] = None,
               forbidden_ids: Sequence[int] = (), hidden_proj: Optional[torch.Tensor] = None, device=None) -> O1PlusResult:
    """PREREG §4.3 O1+: beam search over lossless commit sets. Children of a beam state: A = all safe
    positions (the O1 step), B = the ceil(|safe|/2) safe positions with the largest c_i (only when
    |safe| > 1); the O1 forced commit when safe is empty. Each unfinished child costs one forward; the
    next beam = the greedy chain (A-child of the greedy state) plus the `beam - 1` other children with
    the fewest remaining masked positions (ties by creation order, duplicates by window dropped). The
    search stops at the first finished child (no masked position before its stop position): NFE = t.
    NFE_O1+ <= NFE_O1 because the greedy chain reproduces O1 step for step."""
    ystar = ystar.to(device) if device is not None else ystar
    dev = ystar.device
    supp = support(ystar, mask_id, eos_id)
    x0 = torch.full((L,), mask_id, dtype=torch.long, device=dev)
    root = _Node(x=x0, state=make_state(fwd, x0, 0, mask_id, eos_id, ystar=ystar, forbidden_ids=forbidden_ids, hidden_proj=hidden_proj),
                 parent=None, record=None, greedy=True, kind="root")
    root.remaining = root.state.n_eligible
    forwards = 1
    beam_nodes = [root]
    beam_sizes: List[int] = []
    cap = L if max_steps is None else int(max_steps)
    winner = None
    nfe_greedy = None
    for t in range(1, cap + 1):
        beam_sizes.append(len(beam_nodes))
        children: List[_Node] = []
        seen = set()
        for node in beam_nodes:
            st = node.state
            for kind, sel, x0w, forced in _o1_children(node, ystar, supp, mask_id):
                xc = node.x.clone()
                xc[sel] = x0w[sel]
                rec = StepRecord(step=t - 1, x=st.x, masked=st.masked, eligible=st.eligible, stop_position=st.stop_position,
                                 block_end=st.block_end, x0=st.x0, conf=st.conf, entropy=st.entropy, margin=st.margin, p_ystar=st.p_ystar,
                                 commit=sel, forced=forced, written=x0w[sel].clone(), step_time=st.step_time, hidden64=st.hidden64,
                                 extra={"kind": 0.0 if kind == "A" else 1.0, "greedy": float(node.greedy and kind == "A")})
                child = _Node(x=xc, state=None, parent=node, record=rec, greedy=(node.greedy and kind == "A"), kind=kind)
                stop = find_stop(xc, eos_id)
                remaining = int(((xc == mask_id) & (torch.arange(L, device=dev) < stop)).sum())
                child.remaining = remaining
                if remaining == 0:
                    if child.greedy:
                        nfe_greedy = t
                    if winner is None:
                        winner = child
                    continue
                key = tuple(xc.tolist())
                if key in seen:
                    continue
                seen.add(key)
                children.append(child)
        if winner is not None:
            tr = _chain_trace(winner, L, mask_id, eos_id, "o1plus")
            return O1PlusResult(nfe=t, trace=tr, nfe_greedy=nfe_greedy, forwards_total=forwards, beam_sizes=beam_sizes,
                                winner_kind=winner.kind, winner_greedy=winner.greedy)
        for child in children:  # evaluate (one forward each)
            child.state = make_state(fwd, child.x, t, mask_id, eos_id, ystar=ystar, forbidden_ids=forbidden_ids, hidden_proj=hidden_proj)
            forwards += 1
        greedy_child = [c for c in children if c.greedy]
        others = [c for c in children if not c.greedy]
        others.sort(key=lambda c: c.remaining)  # stable: creation order breaks ties
        beam_nodes = greedy_child + others[: max(0, beam - len(greedy_child))]
        if not beam_nodes:
            raise RuntimeError("O1+: empty beam")
    raise RuntimeError(f"O1+: no finished child within {cap} steps")


# ----------------------------------------------------------------------------------------------
# O3 offline union oracle (PREREG §4.3)
# ----------------------------------------------------------------------------------------------
def _member(m) -> Tuple[str, float, bool]:
    if isinstance(m, dict):
        return str(m["arm"]), float(m["nfe"]), bool(m["harmless"])
    arm, nfe, harmless = m
    return str(arm), float(nfe), bool(harmless)


def o3_min_nfe(members: Iterable) -> Tuple[float, str]:
    """Per prompt: the fewest NFE among the harmless observed trajectories (O1 always; O1+ where run;
    every exact-mode rule configuration whose output is harmless on that prompt). Ties keep the first
    member in input order. Raises when no member is harmless (O1 is harmless by construction)."""
    best = None
    for m in members:
        arm, nfe, harmless = _member(m)
        if not harmless:
            continue
        if best is None or nfe < best[0]:
            best = (nfe, arm)
    if best is None:
        raise ValueError("O3: no harmless member (O1 must be present)")
    return best


def o3_table(per_prompt: Dict) -> Dict:
    """{prompt_id: (nfe, arm)} over {prompt_id: [members]}."""
    return {pid: o3_min_nfe(members) for pid, members in per_prompt.items()}


def o3_matched(rows: Sequence, frac: float) -> Dict:
    """O3-matched (§4.3 sensitivity): rows = (prompt_id, members); O3 may be non-harmless on
    round(frac * N) prompts, chosen by the largest saving (harmless min NFE - unrestricted min NFE;
    ties by row order). Returns {prompt_id: (nfe, arm, relaxed)}."""
    base = []
    for pid, members in rows:
        ms = [_member(m) for m in members]
        h = o3_min_nfe(ms)
        u = min(((nfe, arm) for arm, nfe, _ in ms), key=lambda z: z[0])
        base.append((pid, h, u, h[0] - u[0]))
    k = int(round(float(frac) * len(base)))
    order = sorted(range(len(base)), key=lambda j: (-base[j][3], j))
    relax = set(order[:k])
    out = {}
    for j, (pid, h, u, _) in enumerate(base):
        if j in relax and u[0] < h[0]:
            out[pid] = (u[0], u[1], True)
        else:
            out[pid] = (h[0], h[1], False)
    return out


# ----------------------------------------------------------------------------------------------
# O4 hindsight remask oracle (PREREG §4.5)
# ----------------------------------------------------------------------------------------------
O4_TIMINGS = ("before_forward", "same_forward", "after_next_forward")
O4_DEFAULT_TIMING = {"all": "same_forward", "c": "after_next_forward"}


@dataclass
class O4Step:
    step: int
    n_wrong_seen: int  # wrong committed tokens in place during this step's forward (0 under before_forward)
    n_remasked: int  # remask events booked at this step
    n_candidates: int
    n_safe: int
    n_commit: int
    commit: torch.Tensor
    remask: torch.Tensor
    x_before: torch.Tensor
    step_time: float
    virtual: bool = False  # filled in by periodicity after a repeated window (no forward spent; FIX-5)
    n_forced: int = 0  # O4-c: O1's forced write of y*[i*] at this step (safe set empty; PREREG section 12 entry 3)

    @property
    def n_wrong_remasked(self) -> int:
        return self.n_remasked


@dataclass
class O4Result:
    variant: str
    timing: str
    nfe: int
    converged: bool
    remask_events: int
    steps: List[O4Step]
    tokens: torch.Tensor
    cap: int
    forwards: int = 0  # forwards actually spent (< nfe when a repeated window ended the run early)
    cycle_at: Optional[int] = None  # the window after this many steps repeated an earlier one (non-convergence proven)
    cycle_start: Optional[int] = None  # ... the window after this many steps (0 = the all-mask start)
    cycle_period: Optional[int] = None

    @property
    def safe_sizes(self) -> List[int]:
        return [s.n_safe for s in self.steps]

    @property
    def forced_commits(self) -> int:
        return int(sum(s.n_forced for s in self.steps))

    @property
    def wrong_sizes(self) -> List[int]:
        return [s.n_wrong_seen for s in self.steps]


def run_o4(fwd: Forward, ystar: torch.Tensor, L: int, mask_id: int, eos_id: int, variant: str = "all", c: int = 8,
           cap: Optional[int] = None, timing: Optional[str] = None, forbidden_ids: Sequence[int] = (), device=None,
           stop_on_cycle: bool = True, o1_forced: bool = True) -> O4Result:
    """PREREG §4.5 hindsight remask oracle. Commits are revisable: a committed position inside the y*
    support whose token != y* is re-masked (one remask event per position per re-mask; no extra forward).
      O4-all: step 1 commits every candidate to its argmax; every later step commits every candidate.
      O4-c:   O1's commit set (the safe set; O1's forced write of y*[i*], i* = argmax p_i(y*[i]) over the masked
              candidates, when the safe set is empty) plus the `c` most confident other unsafe candidates each
              step. The forced write is the progress guarantee of O1 (PREREG section 12 entry 3): without it the
              run stalls whenever its own wrong tokens empty the safe set (smoke sqa prompt 0: eight committed
              " the" fillers took the next safe set from 29 to 0 and the run cycled). ``o1_forced=False`` drops
              it (ablation / tests only). A step whose candidates are all visible wrong tokens (after_next_forward)
              only re-masks them, so a converging O4-c run takes at most 2 |support| steps.
    Candidates = masked positions inside the support (the stop position is y*'s eos, hindsight). The run
    stops when the support equals y* (NFE = steps so far) or at `cap` steps (default L): did not converge.
    Cycle stop (review defect 5): a step is a deterministic function of the window it starts from, so once a
    window repeats, the run cycles and can never converge. With ``stop_on_cycle`` the loop stops there and
    fills the remaining steps up to the cap by periodicity (``virtual`` records, no forward): nfe = cap,
    converged False, remask events, per-step sizes and final tokens are exactly those of the full run;
    ``forwards`` counts the forwards actually spent, ``cycle_at`` / ``cycle_start`` / ``cycle_period`` say where.
    `timing` (IMPLEMENTATION_NOTES O4-1) says when the wrong tokens are re-masked relative to the forward:
      before_forward     re-mask, then forward, then commit the candidates (the literal order of the O4-all
                         sentence; the forward never sees a wrong token, so the run equals O1 without its
                         forced write — an engine check, not a new bound);
      same_forward       forward (wrong tokens in place), re-mask them, commit the candidates including
                         the re-masked positions from this forward's argmax (default for O4-all: "each later
                         step re-masks ..., forwards once, commits all re-masked positions to argmax");
      after_next_forward forward (wrong tokens in place), commit from the masked positions, then re-mask
                         the wrong tokens that this forward saw; they are re-predicted as masks at the next
                         forward (default for O4-c: "remask unsafe commits at the next step"; TIPS/ReMaRL).
    """
    if variant not in ("all", "c"):
        raise ValueError(variant)
    timing = O4_DEFAULT_TIMING[variant] if timing is None else timing
    if timing not in O4_TIMINGS:
        raise ValueError(timing)
    ystar = ystar.to(device) if device is not None else ystar
    dev = ystar.device
    supp = support(ystar, mask_id, eos_id)
    n_supp = int(supp.sum())
    cap = L if cap is None else int(cap)
    x = torch.full((L,), mask_id, dtype=torch.long, device=dev)
    steps: List[O4Step] = []
    remask_events = 0
    converged = False
    nfe = cap
    neg = lambda t: torch.full_like(t, -float("inf"))
    inputs: List[torch.Tensor] = []  # the window each executed step started from (x_0, x_1, ...)
    seen: Dict[Tuple[int, ...], int] = {}
    forwards = 0
    cycle = None
    for k in range(1, cap + 1):
        key = tuple(x.tolist())
        if stop_on_cycle and key in seen:  # x_{k-1} == x_j: steps k.. repeat steps j+1.. with period (k-1) - j
            j, a = seen[key], k - 1
            period = a - j
            for m in range(cap - a):
                src = steps[j + (m % period)]
                steps.append(dataclasses.replace(src, step=a + m, step_time=0.0, virtual=True))
                remask_events += src.n_remasked
            x = inputs[j + ((cap - j) % period)]  # the window the full run would end with (x_cap)
            cycle = (a, j, period)
            break
        seen[key] = k - 1
        inputs.append(x)
        forwards += 1
        remask_before = torch.zeros(L, dtype=torch.bool, device=dev)
        if timing == "before_forward":
            remask_before = supp & (x != mask_id) & (x != ystar)
            x = x.clone()
            x[remask_before] = mask_id
        st = make_state(fwd, x, k - 1, mask_id, eos_id, ystar=ystar, forbidden_ids=forbidden_ids, stop_override=n_supp)
        wrong_seen = supp & ~st.masked & (x != ystar)
        n_seen = int(wrong_seen.sum())
        if timing == "same_forward":
            cand = (st.masked | wrong_seen) & supp
            x0w = torch.where(wrong_seen, st.x0_raw, st.x0)
            conf = torch.where(cand, st.conf_raw, neg(st.conf_raw))
        else:
            cand = st.masked & supp
            x0w = st.x0
            conf = torch.where(cand, st.conf_raw, neg(st.conf_raw))
        safe = cand & (x0w == ystar)
        forced_i = -1
        if variant == "all":
            sel = cand.clone()
        else:
            unsafe = cand & ~safe
            sel = safe.clone()
            if o1_forced and not bool(safe.any()) and bool(cand.any()):  # O1's forced write (progress guarantee)
                score = torch.where(cand, torch.nan_to_num(st.p_ystar, nan=-float("inf")), neg(st.p_ystar))
                if not bool(torch.isfinite(score).any()):  # only non-masked candidates (same_forward): most confident
                    score = torch.where(cand, conf, neg(conf)).to(score.dtype)
                forced_i = int(torch.argmax(score))
                sel[forced_i] = True
                unsafe[forced_i] = False
            n_u = int(unsafe.sum())
            if n_u > 0:
                top = torch.topk(torch.where(unsafe, conf, neg(conf)), k=min(int(c), n_u)).indices
                sel[top] = True
        x_new = x.clone()
        if timing == "same_forward":
            x_new[wrong_seen] = mask_id
            remask_now = wrong_seen
        elif timing == "after_next_forward":
            remask_now = wrong_seen & ~sel
            x_new[remask_now] = mask_id
        else:
            remask_now = remask_before
        x_new[sel] = x0w[sel]
        if forced_i >= 0:
            x_new[forced_i] = ystar[forced_i]
        n_rm = int(remask_now.sum())
        remask_events += n_rm
        steps.append(O4Step(step=k - 1, n_wrong_seen=n_seen, n_remasked=n_rm, n_candidates=int(cand.sum()), n_safe=int(safe.sum()),
                            n_commit=int(sel.sum()), commit=sel, remask=remask_now, x_before=x.clone(), step_time=st.step_time,
                            n_forced=int(forced_i >= 0)))
        x = x_new
        if bool((x[supp] == ystar[supp]).all()):
            converged = True
            nfe = k
            break
    return O4Result(variant=variant, timing=timing, nfe=nfe, converged=converged, remask_events=remask_events, steps=steps,
                    tokens=x.clone(), cap=cap, forwards=forwards, cycle_at=None if cycle is None else cycle[0],
                    cycle_start=None if cycle is None else cycle[1], cycle_period=None if cycle is None else cycle[2])


def context_value(o4: O4Result, o1: Trace) -> Dict[str, float]:
    """§4.5 readout: over O4 steps whose forward saw >= 1 wrong committed token, the fraction where O4's
    safe-set size exceeds O1's safe-set size at the same step index (O1's safe size = its commit count,
    0 on forced steps); compared over step indices < min(NFE_O4, NFE_O1). Meaningless (always 0 steps)
    under timing "before_forward"."""
    o1_safe = [0 if bool(s.forced.any()) else s.n_commit for s in o1.steps]
    n = 0
    raised = 0
    for k in range(0, min(len(o4.steps), len(o1_safe))):
        if o4.steps[k].n_wrong_seen > 0:
            n += 1
            if o4.steps[k].n_safe > o1_safe[k]:
                raised += 1
    return {"steps_after_wrong_commit": n, "raised": raised, "fraction": (raised / n) if n else float("nan")}
