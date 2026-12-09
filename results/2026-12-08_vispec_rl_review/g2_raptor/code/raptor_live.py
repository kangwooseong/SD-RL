"""Raptor as a live ViSpec controller (T = 0), through the existing [RL] hooks.

No file under vispec/ is modified. While a Raptor generation runs, ``raptor_attached``
  * sets ``spec_layer.rl_controller`` to a LiveRaptor (hooks: begin_episode, loop_depth,
    continue_drafting, choose_size, on_verified; see vispec/motivation/recorder.py);
  * shadows ``spec_layer.topK_genrate`` with an instance attribute that keeps the depth of every
    node of the tree it returns (from the CPU tree mask), like vispec/motivation/recorder.tracing;
  * replaces the module global ``vispec.model.spec_model_ours.evaluate_posterior`` with a
    pass-through wrapper that keeps (candidates, best candidate, target logits at the last
    accepted node) for the frontier gap.
Everything is restored on exit, and the draft width is reset to the model's original top_k.

Width W_t is ViSpec's ``top_k``; it is read at the start of topK_genrate, so the next width is
installed in on_verified (before update_inference_inputs builds the next tree) and the first
width in begin_episode (before initialize_tree). Depth = loop bound + early stop from Raptor's
execution control; node budget = choose_size. Acceptance is still ViSpec's greedy check, so the
output is the target's greedy sequence (lossless up to fp16 tie effects of the tree shape).
"""

import os
import sys
import time
from contextlib import contextmanager

import numpy as np
import torch

REPO = "/ceph_data/jsh030809/SD-RL"
HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (REPO, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from raptor_core import RaptorConfig, RaptorCore  # noqa: E402
from vispec.motivation.recorder import DraftHooks  # noqa: E402


class _Holder:
    posterior = None   # (candidates, best_candidate, accept_length, sample_p)
    depths = None      # numpy int64 [n + 1], depth of every node of the last returned tree


def set_width(layer, width, cache=None):
    """Change ViSpec's draft width (top_k) between trees."""
    width = int(width)
    if layer.top_k == width and layer.tree_mask_init.shape[-1] == width:
        return
    dev = layer.embed_tokens.weight.device
    if cache is not None and width in cache:
        eye, zeros = cache[width]
    else:
        eye = torch.eye(width, device=dev)[None, None]
        zeros = torch.zeros(width, device=dev, dtype=torch.long)
    layer.top_k = width
    layer.tree_mask_init = eye   # registered (non-persistent) buffers: assignment replaces them
    layer.position_ids = zeros


class LiveRaptor(DraftHooks):
    def __init__(self, layer, cfg: RaptorConfig, audit=True):
        self.layer = layer
        self.cfg = cfg
        self.core = RaptorCore(cfg)
        self.max_size = int(cfg.n_max)
        self.audit = audit
        dev = layer.embed_tokens.weight.device
        self.cache = {w: (torch.eye(w, device=dev)[None, None], torch.zeros(w, device=dev, dtype=torch.long))
                      for w in range(int(cfg.w_min), int(cfg.w_max) + 1)}
        self.holder = _Holder()
        self.core.reset()          # the layer is only touched once specgenerate calls begin_episode
        self.rows, self.overhead, self._levels = [], [], 0

    # --------------------------------------------------------------- episode
    def begin_episode(self, ctx_len, n_img):
        self.core.reset()
        self.rows = []           # per verified cycle: (W, executed expansions, n, a, g, w, exhausted)
        self.overhead = []       # seconds spent in on_verified (signals + update + next plan)
        self._levels = 0
        self._plan()

    def _plan(self):
        _, W, _, _ = self.core.plan()
        set_width(self.layer, W, self.cache)

    # --------------------------------------------------------------- tree hooks
    def loop_depth(self, fixed_depth):
        return self.core.round["E"]

    def on_draft_start(self):
        self._levels = 0

    def continue_drafting(self, depth_done, scores, topk_p, last_p):
        self._levels = int(depth_done)
        return not self.core.stop_after(int(depth_done))

    def choose_size(self, scores_list, fixed_size):
        return int(self.core.round["n"])

    # --------------------------------------------------------------- verification
    def on_verified(self, n_tokens):
        t0 = time.perf_counter()
        a = int(n_tokens) - 1
        cand_t, best_t, _, sample_p = self.holder.posterior
        nodes = self.holder.depths[1:]          # numpy, depth of every verified non-root node
        n_nodes = int(nodes.size)
        w = float((nodes > a).sum()) / max(n_nodes, 1)
        tree_depth = int(nodes.max()) if n_nodes else 0
        exhausted, g = True, 0.0
        if a + 1 < cand_t.shape[1]:
            cand = cand_t.cpu().numpy()
            best = int(best_t)
            rows = (cand[:, : a + 1] == cand[best, : a + 1]).all(axis=1)
            ch = cand[rows, a + 1]
            ch = np.unique(ch[ch >= 0])
            if ch.size:
                exhausted = False
                z = sample_p.float()
                lse = torch.logsumexp(z, dim=-1)
                covered = torch.exp(z[torch.from_numpy(ch).to(z.device)] - lse).sum()
                g = max(0.0, 1.0 - float(covered))
        r = self.core.round
        self.rows.append((r["W"], self._levels, n_nodes, a, round(g, 4), round(w, 4), int(exhausted)))
        self.core.update(a, g, w, exhausted, tree_depth)
        self._plan()
        self.overhead.append(time.perf_counter() - t0)


@contextmanager
def raptor_attached(model, controller):
    import vispec.model.spec_model_ours as smo

    layer = model.spec_layer
    if getattr(layer, "rl_controller", None) is not None:
        raise RuntimeError("a controller is already attached")
    original_top_k = layer.top_k
    original_post = smo.evaluate_posterior
    original_topk = layer.topK_genrate  # bound method of the class
    holder = controller.holder

    def posterior(logits, candidates, logits_processor):
        out = original_post(logits, candidates, logits_processor)
        holder.posterior = (candidates, out[0], out[1], out[2])
        return out

    def topk_genrate(*args, **kwargs):
        out = original_topk(*args, **kwargs)
        mask = out[2]  # CPU float [1, 1, n + 1, n + 1]; row i marks i, its ancestors and the root
        holder.depths = mask[0, 0].numpy().sum(axis=1).astype(np.int64) - 1
        return out

    layer.rl_controller = controller
    smo.evaluate_posterior = posterior
    layer.topK_genrate = topk_genrate
    try:
        yield controller
    finally:
        del layer.topK_genrate
        smo.evaluate_posterior = original_post
        del layer.rl_controller
        set_width(layer, original_top_k)
