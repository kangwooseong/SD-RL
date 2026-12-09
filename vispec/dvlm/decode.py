"""Generation loop of PREREG_draft.md section 2.4: the body of ``_fast_generate_with_embeds``
(raw/LLaDA-V/train/llava/hooks/fast_dllm_hook.py:174-365) with the commit decision factored out.
At every step the loop builds a ``StepState`` (window coordinates, 0..L-1) and calls
``policy.select(state) -> bool[L]`` (or a ``Decision``) instead of ``_get_transfer_index`` (:392-447),
keeping the hook's guarantees: at least one commit per step (:431-432), no commit after
``stop_position`` or past ``block_end`` (:407-410), suffix protection (:413-414), only masked positions.

Modes (section 2.3)
  exact   full forward over prompt + image + window at every step (no cache; equal to the hook with
          prefix_refresh_interval=1 and to modeling_llada.py:1302 generate_with_embeds)
  cached  the hook as is: full forward when i % refresh_interval == 0 (cache rebuilt and sliced to
          block_start, :287-295), incremental forward over x_embeds[:, block_start:] otherwise (:297-301)
NFE = number of forwards = number of steps.

Public API
  ForwardModel            protocol: mask_id, forbidden_ids, hidden_size, device, dtype,
                          embed(ids [1, n]) -> [1, n, D], forward(x_embeds, cache=None) -> (logits f32 [1, T, V],
                          hidden [1, T, H]), slice_cache(cache, block_start)
  PromptInputs            prompt_embeds [1, P, D], sample_id, meta (dict), suffix_ids (list[int] | None)
  StepState               the state object (fields documented in API.md; window coordinates)
  Decision(select, tokens=None)
                          select bool[L]; tokens long[L] overrides the argmax x0 at selected positions
                          (the oracle's forced commit, replay); None = commit the argmax
  CommitPolicy            base class: name, reset(sample_id), select(state) -> bool[L] | Decision, config()
  Decoder(model, prompt, gen_length, mode="exact", refresh_interval=32, block_length=None,
          stop_sequences=None, log=LogConfig(), seed=0, max_steps=None)
                          start() -> StepState; step(decision) -> StepState | None; finished; result()
                          clone() -> independent copy (for beam search in exact mode)
  decode(model, prompt, policy, gen_length, **decoder_kwargs) -> DecodeResult
  DecodeResult            output_ids, nfe, found_stop, stop_position, records (per-step dicts),
                          arrays (per-step npz arrays), n_forced_min_one, n_written, n_dropped, elapsed_s,
                          commit_sets(), to_json(), meta
  ReplayPolicy(records, tokens="written")
                          replays logged commit sets; tokens="written" | "all" | "none"; .mismatches;
                          raises ReplayExhausted when asked for a step beyond the log
  replay(model, prompt, records, gen_length, **kw) -> DecodeResult
                          policy["ran_out"] True when the replay still had masked positions before its stop
                          after the last logged step (it diverged from the log; the partial result is
                          returned and its output differs from the logged one; review defect 6)
  ReplayExhausted         RuntimeError subclass
  LogConfig(projection_dim=64, projection_seed=0, hidden_sample_steps=8, store_arrays=True)
  projection_matrix(hidden_size, dim=64, seed=0) -> np.ndarray [H, dim] float32
  write_log(result, jsonl_path, npz_dir=None, extra=None) -> npz path | None
  read_jsonl(path) -> list of dicts
  num_transfer_tokens(mask_num, steps) -> list[int]   (fast_dllm_hook.py:460-473 for one row)
  argmax_excluding(logits, token_id, rows) -> long [n];  top2_margin(p, exclude_id=None, rows=None) -> [n]
  NEG_INF
Normaliser (review defect 7): x0_p = p(x0) under the hook's softmax (only the hook's forbidden ids at -inf at
masked positions, fast_dllm_hook.py:304-310, :399); the mask id is excluded from the argmax only (D1).
Importing this module never imports setproctitle, llava or a GPU.
"""

import copy
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import torch

NEG_INF = -float("inf")


# --------------------------------------------------------------------------- interfaces
class ForwardModel:
    """Protocol (duck-typed) that vispec/dvlm/model.py (LLaDA-V) and tests/dvlm/tiny.py satisfy."""

    mask_id: int
    forbidden_ids: Sequence[int]
    hidden_size: int

    def embed(self, ids: torch.Tensor) -> torch.Tensor:  # [1, n] -> [1, n, D]
        raise NotImplementedError

    def forward(self, x_embeds: torch.Tensor, cache=None):  # -> (logits float32 [1, T, V], hidden [1, T, H])
        raise NotImplementedError

    def slice_cache(self, cache, block_start: int):
        raise NotImplementedError


@dataclass
class PromptInputs:
    prompt_embeds: torch.Tensor  # [1, P, D] (prompt text + image embeddings, model dtype)
    sample_id: str
    meta: Dict[str, Any] = field(default_factory=dict)
    suffix_ids: Optional[List[int]] = None  # generation_suffix token ids (hook :197-203); None in the PREREG


@dataclass
class Decision:
    select: torch.Tensor  # bool [L]
    tokens: Optional[torch.Tensor] = None  # long [L]; where select, written instead of x0 (forced commit)


@dataclass
class StepState:
    """Everything a rule, oracle or classifier of section 4 may read; window coordinates [0, L)."""

    step: int  # i in the hook: step index within the current block (resets per block)
    nfe: int  # forwards done before this one (global step index)
    L: int
    prompt_len: int
    block_index: int
    block_start: int  # window-relative
    block_end: int  # window-relative
    stop_position: int  # window-relative; L (= block end of the last block) when no stop found
    found_stop: bool
    refresh: bool  # full forward this step (always True in exact mode)
    mode: str
    block_initial_masked: int  # masked count of the block at its first step (schedule rule input)
    x: torch.Tensor  # long [L] current window tokens (mask_id at masked positions)
    mask: torch.Tensor  # bool [L] masked positions (hook: mask_index on the window)
    eligible: torch.Tensor  # bool [L] = M: masked & before stop_position & inside the block & covered
    covered: torch.Tensor  # bool [L] positions the forward produced logits for (all, except before block_start on incremental steps)
    x0: torch.Tensor  # long [L] argmax token (x at committed / uncovered positions, hook :416)
    x0_p: torch.Tensor  # float64 [L] probability of x0 (-inf where ineligible, as the hook's x0_p after :407-414)
    conf: torch.Tensor  # float64 [L] = where(mask, x0_p, -inf) (hook :417): the "confidence" every rule reads
    entropy: torch.Tensor  # float32 [L] entropy of softmax (nats) at covered positions, 0 elsewhere
    margin: torch.Tensor  # float32 [L] top-1 minus top-2 probability at covered positions, 0 elsewhere
    logits: torch.Tensor  # float32 [L, V] window logits (the hook's forbidden ids -inf at masked positions, the mask id
    #                       not: softmax(logits) is the hook's normaliser); 0 where not covered
    hidden: torch.Tensor  # [L, H] last-layer hidden state (model dtype); 0 where not covered
    hidden_proj: Optional[torch.Tensor] = None  # float32 [L, 64] seeded random projection of hidden (0 where not covered)
    mask_id: int = -1
    sample_id: str = ""
    forward_ms: float = 0.0
    extras: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_masked(self) -> int:
        return int(self.mask.sum())

    @property
    def n_eligible(self) -> int:
        return int(self.eligible.sum())

    def argmax_eligible(self) -> int:
        """Position of the largest confidence (the hook's at-least-one fallback, topk(confidence, 1))."""
        return int(torch.topk(self.conf, k=1)[1][0])


class CommitPolicy:
    """select(state) -> bool[L] (torch bool / numpy bool / list) or Decision. reset(sample_id) is called
    once per prompt before the first step (seeded policies derive their RNG from it)."""

    name = "policy"

    def reset(self, sample_id: Optional[str] = None):
        pass

    def select(self, state: StepState):
        raise NotImplementedError

    def config(self) -> Dict[str, Any]:
        return {"name": self.name}


# --------------------------------------------------------------------------- helpers
def argmax_excluding(logits: torch.Tensor, token_id: int, rows: torch.Tensor) -> torch.Tensor:
    """argmax over the last dim of ``logits`` [n, V] with ``token_id`` excluded in the rows where ``rows`` (bool [n])
    is True (== argmax with that column at -inf there); the logits are not modified (D1, FIX-7)."""
    x0 = torch.argmax(logits, dim=-1)
    bad = rows & (x0 == int(token_id))
    if bool(bad.any()):
        sub = logits[bad].clone()
        sub[:, int(token_id)] = NEG_INF
        x0[bad] = torch.argmax(sub, dim=-1)
    return x0


def top2_margin(p: torch.Tensor, exclude_id: Optional[int] = None, rows: Optional[torch.Tensor] = None) -> torch.Tensor:
    """top-1 minus top-2 probability per row of ``p`` [n, V]; with ``exclude_id``, that id is skipped in the ranking
    of the rows where ``rows`` is True (not renormalised: the mask id is never a committable token)."""
    V = p.shape[-1]
    if V < 2:
        return p[:, 0].clone()
    tv, ti = torch.topk(p, k=min(3, V), dim=-1)
    a, b = tv[:, 0], tv[:, 1]
    if exclude_id is not None and V >= 3:
        r = rows if rows is not None else torch.ones(p.shape[0], dtype=torch.bool, device=p.device)
        first, second = r & (ti[:, 0] == int(exclude_id)), r & (ti[:, 1] == int(exclude_id))
        a = torch.where(first, tv[:, 1], a)
        b = torch.where(first | second, tv[:, 2], b)
    return a - b


def num_transfer_tokens(mask_num: int, steps: int) -> List[int]:
    """fast_dllm_hook.py:460-473 (_get_num_transfer_tokens) for one row: base = mask_num // steps,
    the first mask_num % steps entries get one more."""
    base, remainder = int(mask_num) // int(steps), int(mask_num) % int(steps)
    return [base + 1 if k < remainder else base for k in range(int(steps))]


def projection_matrix(hidden_size: int, dim: int = 64, seed: int = 0) -> np.ndarray:
    """Fixed-seed Gaussian projection [H, dim] / sqrt(dim) (section 2.4; one matrix for every arm)."""
    rng = np.random.default_rng(int(seed))
    return (rng.standard_normal((int(hidden_size), int(dim))) / math.sqrt(dim)).astype(np.float32)


def stable_seed(*parts) -> int:
    h = hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:8], 16)


def _as_bool(select, L: int, device) -> torch.Tensor:
    if isinstance(select, torch.Tensor):
        t = select.to(device=device, dtype=torch.bool)
    else:
        t = torch.as_tensor(np.asarray(select), device=device).to(torch.bool)
    if t.shape != (L,):
        raise ValueError(f"select must have shape ({L},), got {tuple(t.shape)}")
    return t


def _find_stop(generated: torch.Tensor, stop_sequences, found_stop: bool, stop_position: int):
    """fast_dllm_hook.py:336-348: scan the window for each stop sequence (ascending start index); the
    first match of the first matching sequence moves stop_position earlier."""
    n = int(generated.shape[0])
    for stop_seq in stop_sequences:
        if not isinstance(stop_seq, (list, tuple)):
            stop_seq = [stop_seq]
        k = len(stop_seq)
        if k == 0 or k > n:
            continue
        seq = torch.as_tensor(list(stop_seq), device=generated.device, dtype=generated.dtype)
        windows = generated.unfold(0, k, 1)  # [n-k+1, k]
        hits = (windows == seq[None, :]).all(dim=1).nonzero(as_tuple=False)
        if hits.numel() > 0:
            current_position = int(hits[0, 0])
            if not found_stop or current_position < stop_position:
                stop_position = current_position
                found_stop = True
            break
    return found_stop, stop_position


@dataclass
class LogConfig:
    projection_dim: int = 64
    projection_seed: int = 0
    hidden_sample_steps: int = 8  # full hidden states kept for this many reservoir-sampled steps per prompt
    store_arrays: bool = True  # per-step arrays (x0, x0_p, entropy, margin, projection) for the npz
    store_logits: bool = False  # window logits per step in the state only (never in the npz)


# --------------------------------------------------------------------------- result
@dataclass
class DecodeResult:
    sample_id: str
    output_ids: List[int]
    nfe: int
    found_stop: bool
    stop_position: Optional[int]  # window-relative, None when no stop sequence was found
    L: int
    prompt_len: int
    mode: str
    refresh_interval: int
    block_length: int
    records: List[Dict[str, Any]]
    arrays: Dict[str, np.ndarray]
    n_forced_min_one: int
    n_written: int
    n_dropped: int
    elapsed_s: float
    forward_s: float
    meta: Dict[str, Any] = field(default_factory=dict)
    policy: Dict[str, Any] = field(default_factory=dict)
    window_final: List[int] = field(default_factory=list)  # the full window (mask_id where never committed)

    def commit_sets(self) -> List[List[int]]:
        return [list(r["commit"]) for r in self.records]

    def to_json(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id, "nfe": self.nfe, "output_ids": list(self.output_ids),
            "n_output": len(self.output_ids), "found_stop": bool(self.found_stop), "stop_position": self.stop_position,
            "L": self.L, "prompt_len": self.prompt_len, "mode": self.mode, "refresh_interval": self.refresh_interval,
            "block_length": self.block_length, "n_forced_min_one": self.n_forced_min_one, "n_written": self.n_written,
            "n_dropped": self.n_dropped, "elapsed_s": self.elapsed_s, "forward_s": self.forward_s,
            "window_full": not self.found_stop, "meta": self.meta, "policy": self.policy,
            "window_final": list(self.window_final), "steps": self.records,
        }


# --------------------------------------------------------------------------- the loop
class Decoder:
    """One prompt's generation, driven step by step (start() then step(decision) until it returns None).

    State kept between steps: x (ids, [1, T]), x_embeds ([1, T, D]), block index, i (step in block),
    found_stop / stop_position (absolute), the prefix cache (cached mode) and the logs.
    T = P + L + suffix_len. The window is [P, P+L); every StepState is in window coordinates.
    """

    def __init__(self, model: ForwardModel, prompt: PromptInputs, gen_length: int, mode: str = "exact",
                 refresh_interval: int = 32, block_length: Optional[int] = None, stop_sequences=None,
                 log: Optional[LogConfig] = None, seed: int = 0, max_steps: Optional[int] = None,
                 sync=None, forbid_mask_token: bool = True):
        if mode not in ("exact", "cached"):
            raise ValueError(f"mode must be 'exact' or 'cached', got {mode!r}")
        self.model = model
        self.prompt = prompt
        self.sample_id = str(prompt.sample_id)
        self.mode = mode
        self.refresh_interval = int(refresh_interval) if mode == "cached" else 1
        self.L = int(gen_length)
        self.block_length = int(block_length) if block_length else self.L
        assert self.L % self.block_length == 0, "gen_length must be a multiple of block_length (hook :224)"
        self.num_blocks = self.L // self.block_length
        self.stop_sequences = [list(s) for s in (stop_sequences or [])]
        self.log = log if log is not None else LogConfig()
        self.seed = int(seed)
        self.max_steps = int(max_steps) if max_steps else self.block_length  # each step commits >= 1 in-block position
        self._sync = sync
        self.mask_id = int(model.mask_id)
        # the hook's forbidden ids (fast_dllm_hook.py:304-310): -inf at masked positions, so the softmax
        # normaliser of x0_p is the hook's (:399)
        self.forbidden_ids = [int(t) for t in getattr(model, "forbidden_ids", ())]
        # committing the mask token itself would leave the position masked (no progress, the hook would spin);
        # excluding it from the ARGMAX at masked positions keeps the "at least one commit per step" guarantee
        # (API.md, IMPLEMENTATION_NOTES D1) without touching the normaliser (review defect 7, FIX-7)
        self.forbid_mask_token = bool(forbid_mask_token) and self.mask_id not in self.forbidden_ids

        dev = prompt.prompt_embeds.device
        self.device = dev
        P = int(prompt.prompt_embeds.shape[1])
        self.P = P
        suffix_ids = list(prompt.suffix_ids) if prompt.suffix_ids else []
        self.suffix_len = len(suffix_ids)
        T = P + self.L + self.suffix_len
        self.T = T
        with torch.no_grad():
            masked_embed = model.embed(torch.tensor([[self.mask_id]], device=dev))  # [1, 1, D]
            self.masked_embed = masked_embed[0]
            x_embeds = masked_embed.repeat(1, T, 1).to(prompt.prompt_embeds.dtype)
            x_embeds[:, :P] = prompt.prompt_embeds.clone()
            x = torch.full((1, T), self.mask_id, dtype=torch.long, device=dev)
            if self.suffix_len:
                sids = torch.tensor([suffix_ids], dtype=torch.long, device=dev)
                x[:, -self.suffix_len:] = sids
                x_embeds[:, -self.suffix_len:] = model.embed(sids)
        self.x = x
        self.x_embeds = x_embeds
        self.stop_position = P + self.L  # absolute (hook :229)
        self.found_stop = False
        self.block = 0
        self.i = 0
        self.nfe = 0
        self.cache = None
        self.block_initial_masked = 0
        self.finished = False
        self.state: Optional[StepState] = None
        self.records: List[Dict[str, Any]] = []
        self.arrays: Dict[str, np.ndarray] = {}
        self.n_forced_min_one = 0
        self.n_written = 0
        self.n_dropped = 0
        self.forward_s = 0.0
        self.t_start = time.perf_counter()
        self.elapsed_s = 0.0
        H = int(getattr(model, "hidden_size", 0) or 0)
        self.proj = None
        if self.log.projection_dim and H:
            self.proj = torch.as_tensor(projection_matrix(H, self.log.projection_dim, self.log.projection_seed), device=dev)
        self._reservoir: List[Any] = []  # [(step, positions, hidden float32)] for hidden_sample_steps
        self._res_rng = np.random.default_rng(stable_seed(self.seed, self.sample_id, "hidden"))
        self._prepare_started = False

    # ----------------------------------------------------------------- stepping
    def start(self) -> Optional[StepState]:
        if self._prepare_started:
            raise RuntimeError("start() called twice")
        self._prepare_started = True
        self.state = self._prepare()
        return self.state

    def _mask_index(self) -> torch.Tensor:
        """Hook :259: masked positions (from the ids; prompt positions are never masked)."""
        m = self.x[0] == self.mask_id
        m[: self.P] = False
        return m

    def _finish(self):
        self.finished = True
        self.state = None
        self.elapsed_s = time.perf_counter() - self.t_start
        return None

    def _prepare(self) -> Optional[StepState]:
        P, L = self.P, self.L
        # block loop (hook :241-266)
        while True:
            if self.block >= self.num_blocks:
                return self._finish()
            block_start = P + self.block * self.block_length
            block_end = P + (self.block + 1) * self.block_length
            if self.found_stop and self.stop_position <= block_start:
                return self._finish()
            mask_index = self._mask_index()
            if self.i == 0:
                self.block_initial_masked = int(mask_index[block_start:block_end].sum())
            if self.found_stop:
                if not bool(mask_index[P:self.stop_position].any()):
                    return self._finish()
            if not bool(mask_index[block_start:block_end].any()):
                self.block += 1
                self.i = 0
                self.cache = None
                continue
            if self.i >= self.max_steps:
                raise RuntimeError(f"{self.sample_id}: block {self.block} exceeded max_steps={self.max_steps}")
            break
        self._block_start, self._block_end = block_start, block_end
        refresh = self.mode == "exact" or (self.i % self.refresh_interval == 0)
        # forward (hook :287-301)
        t0 = time.perf_counter()
        with torch.no_grad():
            if refresh:
                cache = [] if self.mode == "cached" else None
                logits, hidden = self.model.forward(self.x_embeds, cache)
                if self.mode == "cached":
                    self.cache = self.model.slice_cache(cache, block_start)
                offset = 0
            else:
                logits, hidden = self.model.forward(self.x_embeds[:, block_start:], self.cache)
                offset = block_start
        if self._sync is not None:
            self._sync()
        forward_ms = (time.perf_counter() - t0) * 1000.0
        self.forward_s += forward_ms / 1000.0
        return self._build_state(logits, hidden, offset, mask_index, refresh, forward_ms)

    def _build_state(self, logits, hidden, offset, mask_index, refresh, forward_ms) -> StepState:
        P, L, dev = self.P, self.L, self.device
        T = self.T
        # window slice of the forward's outputs: covered absolute positions [offset, T)
        w_lo = max(offset, P)  # first covered window position (absolute)
        cov_lo = w_lo - P  # window-relative
        logits_w = logits[0, w_lo - offset: P + L - offset]  # [L - cov_lo, V] float32
        hidden_w = hidden[0, w_lo - offset: P + L - offset]
        mask_w = mask_index[P:P + L].clone()
        x_w = self.x[0, P:P + L].clone()
        covered = torch.zeros(L, dtype=torch.bool, device=dev)
        covered[cov_lo:] = True
        # forbidden tokens (hook :303-310): -inf at masked positions
        logits_w = logits_w.clone()
        m_cov = mask_w[cov_lo:]
        if self.forbidden_ids:
            for tid in self.forbidden_ids:
                logits_w[:, tid] = torch.where(m_cov, torch.full_like(logits_w[:, tid], NEG_INF), logits_w[:, tid])
        # hook :395-400 (temperature 0): argmax of the float32 logits, softmax in float64 (the hook's normaliser);
        # D1: the mask id is excluded from the argmax only, at masked positions
        x0_cov = argmax_excluding(logits_w, self.mask_id, m_cov) if self.forbid_mask_token else torch.argmax(logits_w, dim=-1)
        p = torch.softmax(logits_w.to(torch.float64), dim=-1)
        x0_p_cov = torch.gather(p, dim=-1, index=x0_cov.unsqueeze(-1)).squeeze(-1)
        # entropy (of the model's distribution) and top-2 margin among the committable tokens (section 2.4 logging /
        # section 4.2 rules): top1 = p(x0), top2 = the runner-up other than the mask id at masked positions
        plogp = torch.where(p > 0, p * torch.log(p), torch.zeros_like(p))
        entropy_cov = (-plogp.sum(-1)).to(torch.float32)
        margin_cov = top2_margin(p, self.mask_id if self.forbid_mask_token else None, m_cov).to(torch.float32)
        # hook :403-414: -inf after stop_position (if found) or past block_end; suffix protected (outside the window)
        x0_p = torch.full((L,), NEG_INF, dtype=torch.float64, device=dev)
        x0_p[cov_lo:] = x0_p_cov
        if self.found_stop:
            x0_p[self.stop_position - P:] = NEG_INF
        else:
            x0_p[self._block_end - P:] = NEG_INF
        # hook :416-417
        x0 = x_w.clone()
        x0[cov_lo:] = torch.where(mask_w[cov_lo:], x0_cov, x_w[cov_lo:])
        conf = torch.where(mask_w, x0_p, torch.full_like(x0_p, NEG_INF))
        eligible = conf > NEG_INF
        entropy = torch.zeros(L, dtype=torch.float32, device=dev)
        entropy[cov_lo:] = entropy_cov
        margin = torch.zeros(L, dtype=torch.float32, device=dev)
        margin[cov_lo:] = margin_cov
        full_logits = torch.zeros((L, logits_w.shape[-1]), dtype=torch.float32, device=dev)
        full_logits[cov_lo:] = logits_w
        full_hidden = torch.zeros((L, hidden_w.shape[-1]), dtype=hidden_w.dtype, device=dev)
        full_hidden[cov_lo:] = hidden_w
        hproj = None
        if self.proj is not None:
            hproj = torch.zeros((L, self.proj.shape[1]), dtype=torch.float32, device=dev)
            hproj[cov_lo:] = hidden_w.to(torch.float32) @ self.proj
        return StepState(
            step=self.i, nfe=self.nfe, L=L, prompt_len=P, block_index=self.block, block_start=self._block_start - P,
            block_end=self._block_end - P, stop_position=self.stop_position - P, found_stop=self.found_stop,
            refresh=refresh, mode=self.mode, block_initial_masked=self.block_initial_masked, x=x_w, mask=mask_w,
            eligible=eligible, covered=covered, x0=x0, x0_p=x0_p, conf=conf, entropy=entropy, margin=margin,
            logits=full_logits, hidden=full_hidden, hidden_proj=hproj, mask_id=self.mask_id, sample_id=self.sample_id,
            forward_ms=forward_ms,
        )

    def step(self, decision) -> Optional[StepState]:
        """Apply the policy's decision to the current state (guarantees enforced), run the stop check and the
        logging, then prepare the next state. Returns None when generation finished."""
        st = self.state
        if st is None:
            raise RuntimeError("no current state: call start() first / generation finished")
        L, P, dev = self.L, self.P, self.device
        if isinstance(decision, Decision):
            select, tokens = decision.select, decision.tokens
        else:
            select, tokens = decision, None
        select = _as_bool(select, L, dev)
        dropped = select & ~st.eligible
        sel = select & st.eligible
        forced_min_one = False
        if not bool(sel.any()):
            sel[st.argmax_eligible()] = True  # hook :431-432 (threshs[0] = -1 -> at least one)
            forced_min_one = True
        commit_tokens = st.x0.clone()
        written = torch.zeros(L, dtype=torch.bool, device=dev)
        if tokens is not None:
            tokens = torch.as_tensor(tokens, device=dev, dtype=torch.long).reshape(L)
            written = sel & (tokens != st.x0)
            commit_tokens = torch.where(sel, tokens, commit_tokens)
        pos = sel.nonzero(as_tuple=False).flatten()
        ids = commit_tokens[pos]
        with torch.no_grad():
            self.x[0, P + pos] = ids
            self.x_embeds[0, P + pos] = self.model.embed(ids[None])[0].to(self.x_embeds.dtype)
        # stop words (hook :336-348), window only
        generated = self.x[0, P:P + L]
        found_before = self.found_stop
        stop_before = self.stop_position - P
        self.found_stop, stop_w = _find_stop(generated, self.stop_sequences, self.found_stop, self.stop_position - P)
        self.stop_position = stop_w + P
        n_dropped = int(dropped.sum())
        n_written = int(written.sum())
        self.n_forced_min_one += int(forced_min_one)
        self.n_written += n_written
        self.n_dropped += n_dropped
        conf_el = st.conf[st.eligible]
        rec = {
            "step": int(st.step), "nfe": int(st.nfe), "block": int(st.block_index), "refresh": bool(st.refresh),
            "n_masked": st.n_masked, "n_eligible": st.n_eligible, "commit": pos.tolist(), "commit_tokens": ids.tolist(),
            "commit_conf": [float(v) for v in st.conf[pos].tolist()], "written": written.nonzero().flatten().tolist(),
            "forced_min_one": bool(forced_min_one), "n_dropped": n_dropped,
            "max_conf": float(conf_el.max()) if conf_el.numel() else None,
            "mean_conf": float(conf_el.mean()) if conf_el.numel() else None,
            "found_stop_before": bool(found_before), "stop_position_before": int(stop_before) if found_before else None,
            "found_stop": bool(self.found_stop), "stop_position": int(self.stop_position - P) if self.found_stop else None,
            "forward_ms": float(st.forward_ms),
        }
        self.records.append(rec)
        if self.log.store_arrays:
            mpos = st.mask.nonzero().flatten()
            t = st.nfe
            self.arrays[f"s{t}_pos"] = mpos.to(torch.int16).cpu().numpy()
            self.arrays[f"s{t}_x0"] = st.x0[mpos].to(torch.int32).cpu().numpy()
            self.arrays[f"s{t}_x0_p"] = st.x0_p[mpos].to(torch.float32).cpu().numpy()
            self.arrays[f"s{t}_entropy"] = st.entropy[mpos].cpu().numpy()
            self.arrays[f"s{t}_margin"] = st.margin[mpos].cpu().numpy()
            if st.hidden_proj is not None:
                self.arrays[f"s{t}_hproj"] = st.hidden_proj[mpos].cpu().numpy()
            if self.log.hidden_sample_steps:
                self._reservoir_add(t, mpos, st.hidden[mpos].to(torch.float32).cpu().numpy())
        self.nfe += 1
        self.i += 1
        self.state = self._prepare()
        return self.state

    def _reservoir_add(self, t, mpos, hidden_np):
        k = int(self.log.hidden_sample_steps)
        item = (int(t), mpos.to(torch.int16).cpu().numpy(), hidden_np)
        if len(self._reservoir) < k:
            self._reservoir.append(item)
        else:
            j = int(self._res_rng.integers(0, t + 1))
            if j < k:
                self._reservoir[j] = item

    # ----------------------------------------------------------------- output
    def output_ids(self) -> List[int]:
        """Hook :355-365: the window up to stop_position (or all of it) plus the suffix."""
        P, L = self.P, self.L
        if self.found_stop:
            out = self.x[0, P:self.stop_position]
        else:
            out = self.x[0, P:P + L]
        if self.suffix_len:
            out = torch.cat([out, self.x[0, -self.suffix_len:]])
        return out.tolist()

    def result(self, policy: Optional[CommitPolicy] = None) -> DecodeResult:
        if not self.finished:
            raise RuntimeError("generation not finished")
        arrays = dict(self.arrays)
        for (t, mpos, h) in sorted(self._reservoir, key=lambda it: it[0]):
            arrays[f"fullh{t}_pos"] = mpos
            arrays[f"fullh{t}_hidden"] = h
        return DecodeResult(
            sample_id=self.sample_id, output_ids=self.output_ids(), nfe=self.nfe, found_stop=self.found_stop,
            stop_position=(self.stop_position - self.P) if self.found_stop else None, L=self.L, prompt_len=self.P,
            mode=self.mode, refresh_interval=self.refresh_interval, block_length=self.block_length,
            records=list(self.records), arrays=arrays, n_forced_min_one=self.n_forced_min_one,
            n_written=self.n_written, n_dropped=self.n_dropped, elapsed_s=self.elapsed_s, forward_s=self.forward_s,
            meta=dict(self.prompt.meta), policy=(policy.config() if policy is not None else {}),
            window_final=self.x[0, self.P:self.P + self.L].tolist(),
        )

    def clone(self) -> "Decoder":
        """Independent copy of the generation state (tensors copied; the cache list is shared read-only as
        the hook never mutates cache tensors in place). Logs are copied too."""
        new = copy.copy(self)
        new.x = self.x.clone()
        new.x_embeds = self.x_embeds.clone()
        new.records = [dict(r) for r in self.records]
        new.arrays = dict(self.arrays)
        new._reservoir = list(self._reservoir)
        new._res_rng = copy.deepcopy(self._res_rng)
        new.cache = list(self.cache) if self.cache is not None else None
        new.state = copy.copy(self.state) if self.state is not None else None
        return new


def decode(model: ForwardModel, prompt: PromptInputs, policy: CommitPolicy, gen_length: int, **kw) -> DecodeResult:
    """Run one prompt to completion with ``policy``; ``kw`` are Decoder arguments (mode, refresh_interval,
    block_length, stop_sequences, log, seed, max_steps, sync)."""
    dec = Decoder(model, prompt, gen_length, **kw)
    policy.reset(prompt.sample_id)
    st = dec.start()
    while st is not None:
        st = dec.step(policy.select(st))
    return dec.result(policy)


# --------------------------------------------------------------------------- replay
class ReplayExhausted(RuntimeError):
    """A ReplayPolicy was asked for a step beyond its logged records."""


class ReplayPolicy(CommitPolicy):
    """Replays logged commit sets (the ``steps`` records of a DecodeResult / jsonl line).
    tokens="written": the logged tokens are written only at the positions the log marks as written
    (forced commits); elsewhere the model's current argmax is committed, so the output equals the logged
    one iff the model reproduces the argmaxes (G0(b)). tokens="all": every logged token is written
    (byte-exact reconstruction). tokens="none": positions only. ``mismatches`` counts logged tokens
    that differ from the current argmax at non-written positions (both modes), ``steps_used`` the steps."""

    name = "replay"

    def __init__(self, records, tokens: str = "written"):
        assert tokens in ("written", "all", "none")
        self.records = list(records)
        self.tokens_mode = tokens
        self.t = 0
        self.mismatches = 0
        self.steps_used = 0

    def reset(self, sample_id=None):
        self.t, self.mismatches, self.steps_used = 0, 0, 0

    def select(self, state: StepState):
        if self.t >= len(self.records):
            raise ReplayExhausted(f"replay ran out of logged steps at step {self.t}")
        rec = self.records[self.t]
        self.t += 1
        self.steps_used += 1
        L, dev = state.L, state.conf.device
        pos = torch.as_tensor(list(rec["commit"]), dtype=torch.long, device=dev)
        toks = torch.as_tensor(list(rec["commit_tokens"]), dtype=torch.long, device=dev)
        written = set(int(p) for p in rec.get("written", []))
        sel = torch.zeros(L, dtype=torch.bool, device=dev)
        sel[pos] = True
        not_written = torch.tensor([int(p) not in written for p in pos.tolist()], dtype=torch.bool, device=dev)
        if pos.numel():
            self.mismatches += int((state.x0[pos] != toks)[not_written].sum())
        if self.tokens_mode == "none":
            return sel
        tokens = state.x0.clone()
        if self.tokens_mode == "all":
            tokens[pos] = toks
        else:
            for p, tk in zip(pos.tolist(), toks.tolist()):
                if p in written:
                    tokens[p] = tk
        return Decision(select=sel, tokens=tokens)

    def config(self):
        return {"name": self.name, "tokens": self.tokens_mode, "n_steps": len(self.records)}


def replay(model: ForwardModel, prompt: PromptInputs, records, gen_length: int, tokens: str = "written", **kw):
    """decode() with a ReplayPolicy; the result's policy config carries ``mismatches``, ``steps_used``,
    ``steps_logged`` and ``ran_out``. A replay whose forward differs from the logged one (the nondeterminism
    G0(b) exists to detect) may still have masked positions before its stop when the log ends, e.g. when it
    does not reproduce the logged EOS; it then stops there with ran_out True instead of raising, and its
    output (the partial window, mask ids included) differs from the logged output (review defect 6)."""
    pol = ReplayPolicy(records, tokens=tokens)
    dec = Decoder(model, prompt, gen_length, **kw)
    pol.reset(prompt.sample_id)
    st = dec.start()
    ran_out = False
    while st is not None:
        if pol.t >= len(pol.records):
            ran_out = True
            dec._finish()
            break
        st = dec.step(pol.select(st))
    res = dec.result(pol)
    res.policy.update({"mismatches": pol.mismatches, "steps_used": pol.steps_used, "steps_logged": len(pol.records),
                       "ran_out": ran_out})
    return res


# --------------------------------------------------------------------------- logs
def write_log(result: DecodeResult, jsonl_path: str, npz_dir: Optional[str] = None, extra: Optional[Dict[str, Any]] = None):
    """Append one JSON line (DecodeResult.to_json() + extra) to ``jsonl_path`` and save the per-step
    arrays as ``<npz_dir>/<sample_id>.npz`` (compressed). Returns the npz path (None when no npz_dir)."""
    row = result.to_json()
    if extra:
        row.update(extra)
    npz_path = None
    if npz_dir is not None and result.arrays:
        os.makedirs(npz_dir, exist_ok=True)
        safe = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in str(result.sample_id))
        npz_path = os.path.join(npz_dir, f"{safe}.npz")
        np.savez_compressed(npz_path, **result.arrays)
        row["npz"] = os.path.basename(npz_path)
    os.makedirs(os.path.dirname(os.path.abspath(jsonl_path)), exist_ok=True)
    with open(jsonl_path, "a") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()
    return npz_path


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows
