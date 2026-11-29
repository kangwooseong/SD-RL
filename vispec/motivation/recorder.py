"""Recorders that plug into the [RL] hooks of ViSpec without any policy network.

``Model.topK_genrate`` (cnets_ours.py) and ``SpecModel.specgenerate`` (spec_model_ours.py)
call an object stored at ``spec_layer.rl_controller``. vispec/rl/controller.py is the RL
implementation of that protocol; the classes here implement the same protocol for the
motivation experiments, which run plain ViSpec:

  CycleProfiler   times every draft-and-verify cycle, optionally with a random
                  (depth, size) per cycle            -> data for the cost model
  TraceRecorder   records the complete depth-``dmax`` draft tree at every output
                  position while the target advances one token per cycle
                                                      -> data for the offline simulator

Protocol (call order inside one specgenerate call)
  begin_episode(input_len, n_img)
  [first tree, inside initialize_tree]  on_draft_start, loop_depth, continue_drafting*, choose_size, on_draft_end
  per cycle:  now()                      cycle start
              on_verified(accepted + 1)  after the target verified the tree
              on_draft_start ... on_draft_end   next tree (built by update_inference_inputs)
              end_cycle(now() - cycle start)
  attribute ``max_size`` is read once at the start of specgenerate.
"""

import random
import time
from contextlib import contextmanager

import numpy as np
import torch


class DraftHooks:
    """No-op implementation of the controller protocol (plain ViSpec behaviour)."""

    max_size = 0  # specgenerate only uses this to shorten its loop bound

    def begin_episode(self, ctx_len, n_img):
        pass

    def now(self):
        return 0.0

    def on_verified(self, n_tokens):
        pass

    def end_cycle(self, iter_time):
        pass

    def on_draft_start(self):
        pass

    def loop_depth(self, fixed_depth):
        return fixed_depth

    def continue_drafting(self, depth_done, scores, topk_p, last_p):
        return True

    def choose_size(self, scores_list, fixed_size):
        return fixed_size

    def on_draft_end(self):
        pass


@contextmanager
def attached(model, hooks):
    """Attach ``hooks`` as the controller of ``model`` for the duration of the block."""
    layer = model.spec_layer
    if getattr(layer, "rl_controller", None) is not None:
        raise RuntimeError("a controller is already attached to this model")
    layer.rl_controller = hooks
    try:
        yield hooks
    finally:
        del layer.rl_controller


# --------------------------------------------------------------------------- timing
class CycleProfiler(DraftHooks):
    """Wall-clock time of every draft tree and every verification.

    depth_choices / size_choices = None  -> ViSpec's fixed --depth / --total-token
    otherwise a (depth, total_token) pair is drawn uniformly for every draft tree, which
    spreads the cycles over the whole (depth, size) plane for the cost-model fit.

    One row per verified cycle (same column order as CostModel.fit in vispec/rl):
        [levels, size, prev_tokens, ctx_len, n_tokens, t_draft, t_verify, first]
      levels       expansions of the verified tree (= --depth)
      size         draft nodes sent to the target (= --total-token - 1, capped by the tree)
      prev_tokens  tokens committed by the previous cycle (the draft model catches up on them)
      ctx_len      tokens in the target's KV cache when the tree is verified
      n_tokens     tokens committed by this cycle (accepted draft tokens + 1)
      t_draft      time to build the verified tree
      t_verify     rest of the iteration: target forward, acceptance, KV-cache update
      first        1 for the first cycle of a generation (its tree was built from the whole
                   prompt inside initialize_tree, so t_draft is not comparable)
    Every time stamp is taken after torch.cuda.synchronize().
    """

    def __init__(self, device, depth_choices=None, size_choices=None, seed=0):
        self.device = torch.device(device)
        self.depth_choices = list(depth_choices) if depth_choices else None
        self.size_choices = list(size_choices) if size_choices else None
        self.rng = random.Random(seed)
        self.max_size = max(self.size_choices) - 1 if self.size_choices else 0
        self.begin_episode(0, 0)

    def begin_episode(self, ctx_len, n_img):
        self.ctx_len = int(ctx_len)
        self.n_img = int(n_img)
        self.cycles = []
        self.t_first_cycle = None  # perf_counter() at the start of the first cycle
        self._mark_next_now = False
        self._drafting = None
        self._verified = None
        self._last_tokens = 0

    def now(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t = time.perf_counter()
        if self._mark_next_now:  # first now() after the first tree = start of cycle 1
            self.t_first_cycle = t
            self._mark_next_now = False
        return t

    def on_draft_start(self):
        self._verified = self._drafting
        self._drafting = d = {
            "first": self._drafting is None and not self.cycles,
            "ctx": self.ctx_len,
            "prev": self._last_tokens,
            "levels": 0,
            "size": 0,
            "depth": self.rng.choice(self.depth_choices) if self.depth_choices else None,
            "total_token": self.rng.choice(self.size_choices) if self.size_choices else None,
            "t_draft": 0.0,
        }
        d["t0"] = self.now()

    def loop_depth(self, fixed_depth):
        depth = self._drafting["depth"]
        return fixed_depth if depth is None else depth

    def continue_drafting(self, depth_done, scores, topk_p, last_p):
        self._drafting["levels"] = int(depth_done)
        return True

    def choose_size(self, scores_list, fixed_size):
        total_token = self._drafting["total_token"]
        size = fixed_size if total_token is None else total_token - 1
        size = min(int(size), int(scores_list.shape[0]))
        self._drafting["size"] = size
        return size

    def on_draft_end(self):
        d = self._drafting
        d["t_draft"] = self.now() - d["t0"]
        if d["first"]:
            self._mark_next_now = True

    def on_verified(self, n_tokens):
        self._last_tokens = int(n_tokens)
        self.ctx_len += int(n_tokens)

    def end_cycle(self, iter_time):
        d = self._verified
        self._verified = None
        if d is None:
            return
        t_next = self._drafting["t_draft"]  # tree built at the end of this iteration
        self.cycles.append(
            [
                d["levels"],
                d["size"],
                d["prev"],
                d["ctx"],
                self._last_tokens,
                d["t_draft"],
                max(float(iter_time) - t_next, 0.0),
                int(d["first"]),
            ]
        )

    def episode(self):
        """Records of the generation that just finished."""
        last = self._drafting or {"levels": 0, "size": 0, "prev": 0, "t_draft": 0.0}
        return {
            "cycles": self.cycles,
            # the tree built after the last verification is never used
            "last_draft": [last["levels"], last["size"], last["prev"], last["t_draft"]],
            "t_first_cycle": self.t_first_cycle,
        }


# --------------------------------------------------------------------------- tracing
class TraceRecorder(DraftHooks):
    """Record the full draft tree at every output position.

    Used together with ``tracing(model, recorder)``. The expansion loop always runs
    ``dmax`` levels and every candidate is kept, so one recorded tree contains the tree
    of any (depth <= dmax, size) as a subset (see simulate.py). ``capture`` then hands a
    root-only tree back to specgenerate: the target verifies just the root, nothing is
    accepted, and the generation advances by exactly one target token per cycle. The
    committed tokens are therefore the target's own greedy output, and a tree is
    recorded for every position of it.

    Candidate layout (flattened, as in topK_genrate): top_k children of the root, then
    one block of top_k**2 children per expansion.
    """

    def __init__(self, top_k, dmax):
        self.top_k = int(top_k)
        self.dmax = int(dmax)
        self.n_nodes = self.top_k + self.dmax * self.top_k**2
        self.max_size = self.n_nodes
        self._scores = None
        self.begin_episode(0, 0)

    def begin_episode(self, ctx_len, n_img):
        self.ctx_len = int(ctx_len)
        self.n_img = int(n_img)
        self.roots, self.tokens, self.scores, self.parents = [], [], [], []

    def loop_depth(self, fixed_depth):
        return self.dmax

    def choose_size(self, scores_list, fixed_size):
        self._scores = scores_list.detach().float().cpu()
        return int(scores_list.shape[0])  # keep every candidate

    def capture(self, out):
        """Store the tree returned by topK_genrate and return a root-only tree."""
        draft_tokens, retrieve_indices, tree_mask, tree_position_ids = out
        n = draft_tokens.shape[1] - 1
        if self._scores is None or self._scores.shape[0] != n or n != self.n_nodes:
            raise RuntimeError(
                f"trace: expected {self.n_nodes} candidates, tree has {n} "
                f"(scores: {None if self._scores is None else self._scores.shape[0]})"
            )
        tokens = draft_tokens[0].detach().cpu()
        depth = tree_position_ids.detach().cpu().long()
        # tree_mask[i, j] = 1 when j is i itself, an ancestor of i, or the root
        anc = tree_mask[0, 0].detach().cpu() > 0
        anc.fill_diagonal_(False)
        # parent = deepest proper ancestor (the root, index 0, has depth 0)
        parent = (anc.long() * (depth[None, :] + 1)).argmax(dim=1)
        self.roots.append(int(tokens[0]))
        self.tokens.append(tokens[1:].numpy().astype(np.int32))
        self.scores.append(self._scores.numpy().astype(np.float32))
        self.parents.append(parent[1:].numpy().astype(np.int16))
        self._scores = None
        return (
            draft_tokens[:, :1],
            torch.zeros(1, 1, dtype=torch.long),
            torch.ones(1, 1, 1, 1),
            tree_position_ids[:1],
        )

    def episode(self):
        """Arrays of the generation that just finished ([positions, n_nodes])."""
        n = self.n_nodes
        return {
            "roots": np.asarray(self.roots, dtype=np.int32),
            "node_tokens": np.stack(self.tokens) if self.tokens else np.zeros((0, n), np.int32),
            "node_scores": np.stack(self.scores) if self.scores else np.zeros((0, n), np.float32),
            # 0 = root, k >= 1 = candidate k - 1
            "node_parent": np.stack(self.parents) if self.parents else np.zeros((0, n), np.int16),
        }


@contextmanager
def tracing(model, recorder):
    """Attach ``recorder`` and route topK_genrate's result through ``recorder.capture``."""
    layer = model.spec_layer
    original = layer.topK_genrate  # bound method of the class

    def traced(*args, **kwargs):
        return recorder.capture(original(*args, **kwargs))

    with attached(model, recorder):
        layer.topK_genrate = traced  # instance attribute shadows the method
        try:
            yield recorder
        finally:
            del layer.topK_genrate
