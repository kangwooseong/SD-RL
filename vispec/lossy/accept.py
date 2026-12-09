"""Judge-based (lossy) acceptance for ViSpec tree verification, greedy decoding (T=0) only.

Upstream ViSpec (vispec/model/utils.py::evaluate_posterior with logits_processor=None)
accepts the longest tree path whose draft tokens equal the target's argmax at their parent.
Inside ``lossy_acceptance(model, judge, prompt_len)`` a judge may also accept a draft token
that differs from that argmax. Everything else is upstream code: tree drafting, the KV-cache
update, the bonus token (target argmax after the accepted path) and the EOS / length stop.

Per verified tree, for every node m >= 1 with parent n (``NodeView``):
  token[m]     draft token of m
  logp[m]      log p_target(token[m] | path to n)          (float32 log-softmax)
  top[m]       target argmax at n, top_logp[m] its log-probability
  rank[m]      number of tokens the target prefers to token[m] at n (0 = argmax)
  entropy[m]   entropy (nats) of the target distribution at n
  exact[m]     token[m] == top[m] (exactly upstream's test)
  depth[m]     1 = child of the root;  pos[m] output position of token[m]
  hidden[m]    target last-layer hidden state at m (token[m] as input)   [need_hidden]
  visual[m]    mean of the 10 largest cosines between hidden[m] and the target's last-layer
               states of the image tokens (LVSpec-style visual relevance)  [need_visual]
  kl[m]        KL(p_target(. | n) || p_draft(. | n)) over the vocabulary, draft_logp[m] =
               log p_draft(token[m] | n)   (JuDi-style)                    [need_draft]

Guards (``Guard``) hold for every judge, forced swaps included: a lossy token is never EOS,
never replaces a target EOS, never fills a padding slot, never sits before ``min_pos``, is
never a "critical" token (single capital letter or containing a digit, for the draft token
and for the target's argmax), and, with ``answer_region``, never comes before the committed
text contains "answer is (X" (ScienceQA answer-first prompts).

Selection (``mode``):
  frontier  (default) the exact chain is always accepted; a lossy token may only extend the
            current end of the accepted chain, exact descendants below it are accepted
            automatically and the next rejection is a new decision in the same cycle.
            Among the paths through the exact frontier the longest accepted one wins, then
            the one with fewest lossy tokens, then the largest summed target log-prob.
  free      ablation: any root-to-leaf path, so a lossy sibling with a longer subtree may
            replace exactly accepted tokens (branch switching).
When no path gains from a lossy token, upstream's own result is returned, so a judge that
never accepts reproduces upstream ViSpec bitwise.

Decisions (frontier-chain): walking from the exact frontier, every node without an exact
child but with an allowed child is a decision. ForceJudge / EventRecorder / AntiJudge count
decisions over the whole generation, so ForceJudge({e1, e2, ...}) replays any set of swaps.

Not an entrypoint; importing it changes nothing until ``lossy_acceptance`` is entered.
"""

import contextlib
import math
import os
import re

import torch

from ..model import spec_model_ours as _smo

_UPSTREAM_EVALUATE = _smo.evaluate_posterior
_UPSTREAM_TREE_DECODING = _smo.tree_decoding
_UPSTREAM_INITIALIZE_TREE = _smo.initialize_tree

MODES = ("frontier", "free")
_ANSWER_SEEN = re.compile(r"answer is\s*:?\s*\(?\s*[A-E]")


# --------------------------------------------------------------------------- guards
class Guard:
    """Where lossy acceptance is forbidden for every judge (see the module docstring)."""

    def __init__(self, min_pos=0, critical=True, answer_region=False):
        self.min_pos = int(min_pos)
        self.critical = bool(critical)
        self.answer_region = bool(answer_region)
        self._mask = {}  # (tokenizer id, vocab, device) -> bool tensor

    def describe(self):
        return {"min_pos": self.min_pos, "critical": self.critical, "answer_region": self.answer_region}

    def critical_mask(self, tokenizer, vocab, device):
        """Bool [vocab]: single capital letter (option letters) or any digit in the piece."""
        key = (id(tokenizer), int(vocab), str(device))
        if key not in self._mask:
            mask = torch.zeros(int(vocab), dtype=torch.bool)
            if self.critical:
                n = min(len(tokenizer), int(vocab))
                for i, piece in enumerate(tokenizer.convert_ids_to_tokens(list(range(n)))):
                    s = (piece or "").replace("▁", "").strip()
                    if (len(s) == 1 and s.isalpha() and s.isupper()) or any(ch.isdigit() for ch in s):
                        mask[i] = True
            self._mask[key] = mask.to(device)
        return self._mask[key]


# --------------------------------------------------------------------------- node view
class _Cpu:
    """Host copies of the per-node quantities the chain logic needs (one transfer per cycle)."""

    def __init__(self, view):
        ints = torch.stack([view.parent, view.token, view.exact.long(), view.allowed.long(), view.rank,
                            view.depth, view.pos, view.top]).cpu().tolist()
        flts = torch.stack([view.logp, view.top_logp, view.entropy]).cpu().tolist()
        self.parent, self.token, exact, allowed, self.rank, self.depth, self.pos, self.top = ints
        self.exact = [bool(x) for x in exact]
        self.allowed = [bool(x) for x in allowed]
        self.logp, self.top_logp, self.entropy = flts
        self.children = [[] for _ in range(view.n_nodes)]
        for m in range(1, view.n_nodes):
            if self.parent[m] >= 0:
                self.children[self.parent[m]].append(m)  # increasing index = decreasing draft score
        node = 0
        while True:  # the exact chain: at most one exact child per node
            nxt = [k for k in self.children[node] if self.exact[k]]
            if not nxt:
                break
            node = nxt[0]
        self.frontier = node

    def record(self, m):
        return {"pos": self.pos[m], "token": self.token[m], "target_token": self.top[m], "logp": self.logp[m],
                "top_logp": self.top_logp[m], "rank": self.rank[m], "entropy": self.entropy[m],
                "depth": self.depth[m]}


class NodeView:
    """Per-node quantities of one verified tree (index 0 = root, 1..N = draft nodes)."""

    def __init__(self, logits, candidates, retrieve_indices, hidden, root_pos, eos_id, need_hidden,
                 guard=None, tokenizer=None, locked=False, image_hidden=None, draft=None):
        device = logits.device
        self.n_nodes = n = int(retrieve_indices.max()) + 1  # CPU tensor: no device sync
        ri = retrieve_indices.to(device)
        valid = ri >= 0
        node_logits = logits.new_empty((n, logits.shape[-1]))
        node_logits[ri[valid]] = logits[valid]  # every node lies on >= 1 path; duplicates agree
        self.node_logits = node_logits
        cand = candidates.to(device)
        token = torch.full((n,), -1, dtype=torch.long, device=device)
        token[ri[valid]] = cand[valid]
        depth = torch.zeros(n, dtype=torch.long, device=device)
        cols = torch.arange(ri.shape[1], device=device).expand_as(ri)
        depth[ri[valid]] = cols[valid]
        parent = torch.full((n,), -1, dtype=torch.long, device=device)
        child = valid[:, 1:]
        parent[ri[:, 1:][child]] = ri[:, :-1][child]
        self.ri, self.valid, self.token, self.depth, self.parent = ri, valid, token, depth, parent
        self.pos = depth + int(root_pos)  # output position (the root was committed last cycle)
        par = parent.clamp(min=0)
        self._par = par
        top_all = node_logits.argmax(dim=-1)  # the op upstream uses
        logp_all = torch.log_softmax(node_logits.float(), dim=-1)
        self.logp_all = logp_all  # [n, V]; row = distribution AT node n (predicting its child)
        self.top = top_all[par]
        self.top_logp = logp_all[par, self.top]
        tok_safe = token.clamp(min=0)
        self.logp = logp_all[par, tok_safe]
        self._rank = self._entropy = None  # computed on first use (not every judge needs them)
        self.exact = (token == self.top) & (parent >= 0)
        self.is_node = (parent >= 0) & (token >= 0)
        allowed = self.is_node & (token != eos_id) & (self.top != eos_id)
        if guard is not None:
            allowed &= self.pos >= guard.min_pos
            if guard.critical and tokenizer is not None:
                crit = guard.critical_mask(tokenizer, logits.shape[-1], device)
                allowed &= ~crit[tok_safe] & ~crit[self.top]
            if locked:
                allowed = torch.zeros_like(allowed)
        self.allowed = allowed
        self.hidden = hidden[0] if (need_hidden and hidden is not None) else None
        self.eos_id = eos_id
        self.visual = None
        if image_hidden is not None and hidden is not None:
            h = torch.nn.functional.normalize(hidden[0].float(), dim=-1)
            sims = h @ image_hidden.T  # image_hidden is normalised already
            self.visual = sims.topk(min(10, sims.shape[1]), dim=1).values.mean(dim=1)
        self.kl = self.draft_logp = None
        self.draft = draft
        if draft is not None:  # [n, V] draft log-distributions at nodes (NaN rows: not expanded)
            dpar = draft[par]
            have = ~torch.isnan(dpar[:, 0])
            d0 = torch.nan_to_num(dpar, nan=0.0)
            lp = logp_all[par]
            kl = (lp.exp() * (lp - d0)).sum(dim=1)
            nan = torch.full_like(kl, float("nan"))
            self.kl = torch.where(have, kl, nan)
            self.draft_logp = torch.where(have, d0.gather(1, tok_safe[:, None]).squeeze(1), nan)
        self._cpu = None

    @property
    def rank(self):
        """Number of tokens the target prefers to token[m] at its parent (0 = argmax)."""
        if self._rank is None:
            self._rank = (self.logp_all[self._par] > self.logp[:, None]).sum(dim=1)
        return self._rank

    @property
    def entropy(self):
        """Entropy (nats) of the target distribution at the parent."""
        if self._entropy is None:
            ent_all = -(self.logp_all.exp() * self.logp_all).sum(dim=-1)
            self._entropy = ent_all[self._par]
        return self._entropy

    @property
    def cpu(self):
        if self._cpu is None:
            self._cpu = _Cpu(self)
        return self._cpu

    def children(self, node):
        """Indices of the children of ``node`` in tree order (lowest index = highest draft score)."""
        return torch.nonzero(self.parent == node).flatten()

    def path_lengths(self, node_ok):
        """Accepted length of every path when node m may be accepted iff node_ok[m]."""
        ok = self.valid[:, 1:] & node_ok[self.ri[:, 1:].clamp(min=0)]
        return torch.cumprod(ok.int(), dim=1).sum(dim=1)


# --------------------------------------------------------------------------- threshold judges
class Judge:
    """Base class. ``decide`` returns a bool tensor over nodes: may node m be accepted although
    it is not exact? Guards are applied by the caller. ``on_cycle`` sees what was chosen."""

    name = "base"
    need_hidden = False
    need_visual = False
    need_draft = False
    lossless = False  # True: never accepts anything that is not exact (upstream fast path)

    def reset(self):
        """Called at the start of every generation."""

    def decide(self, view):  # pragma: no cover - interface
        raise NotImplementedError

    def on_cycle(self, view, info):
        """``info``: dict with exact_len, chosen_len, lossy_nodes (list of node ids used). ``view``
        is None for cycles without any decision (frontier fast path)."""

    def describe(self):
        return {"name": self.name}


def _none(view):
    return torch.zeros(view.n_nodes, dtype=torch.bool, device=view.token.device)


class ExactJudge(Judge):
    """Upstream ViSpec (lossless), through upstream's own evaluate_posterior."""

    name = "exact"
    lossless = True

    def decide(self, view):
        return _none(view)


class NeverJudge(Judge):
    """Runs the whole judge path (node view, guards, selection) but never accepts: must equal
    ExactJudge bitwise; its time over exact is the judge overhead."""

    name = "never"

    def decide(self, view):
        return _none(view)


class RatioJudge(Judge):
    """Accept when p_target(token) >= alpha * p_target(argmax)."""

    def __init__(self, alpha):
        self.alpha = float(alpha)
        self.name = f"ratio{self.alpha:g}"

    def decide(self, view):
        return view.logp - view.top_logp >= math.log(self.alpha)

    def describe(self):
        return {"name": self.name, "alpha": self.alpha}


class TopKJudge(Judge):
    """Accept when the token is among the target's k most likely tokens (k huge = accept all)."""

    def __init__(self, k):
        self.k = int(k)
        self.name = f"top{self.k}"

    def decide(self, view):
        return view.rank < self.k

    def describe(self):
        return {"name": self.name, "k": self.k}


class ProbJudge(Judge):
    """Accept when p_target(token) >= tau."""

    def __init__(self, tau):
        self.tau = float(tau)
        self.name = f"prob{self.tau:g}"

    def decide(self, view):
        return view.logp >= math.log(self.tau)

    def describe(self):
        return {"name": self.name, "tau": self.tau}


class TypicalJudge(Judge):
    """Medusa's typical acceptance: p_target(token) > min(eps, delta * exp(-entropy))."""

    def __init__(self, eps, delta=None):
        self.eps = float(eps)
        self.delta = float(delta) if delta is not None else math.sqrt(self.eps)
        self.name = f"typical{self.eps:g}"

    def decide(self, view):
        thr = torch.minimum(torch.full_like(view.entropy, self.eps), self.delta * torch.exp(-view.entropy))
        return view.logp.exp() > thr

    def describe(self):
        return {"name": self.name, "eps": self.eps, "delta": self.delta}


class NucleusJudge(Judge):
    """Accept when the token lies in the target's top-p nucleus (the probability of the tokens
    the target prefers to it is below p), as in nucleus speculative decoding."""

    def __init__(self, p):
        self.p = float(p)
        self.name = f"nucleus{self.p:g}"

    def decide(self, view):
        par = view.parent.clamp(min=0)
        probs = view.logp_all[par].exp()  # [n, V]
        above = (probs * (view.logp_all[par] > view.logp[:, None])).sum(dim=1)
        return above < self.p

    def describe(self):
        return {"name": self.name, "p": self.p}


class EntropyJudge(Judge):
    """Accept when the target is uncertain at the parent (entropy >= theta nats) and the token is
    among its ``k`` most likely tokens (entropy gate without lookahead)."""

    def __init__(self, theta, k=5):
        self.theta = float(theta)
        self.k = int(k)
        self.name = f"entropy{self.theta:g}"

    def decide(self, view):
        return (view.entropy >= self.theta) & (view.rank < self.k)

    def describe(self):
        return {"name": self.name, "theta": self.theta, "k": self.k}


class FLyJudge(Judge):
    """FLy in a tree: entropy gate (target entropy at the parent >= theta, token among the
    target's k best) plus a one-step lookahead window: the lossy node needs an exact child."""

    def __init__(self, theta, k=5):
        self.theta = float(theta)
        self.k = int(k)
        self.name = f"fly{self.theta:g}"

    def decide(self, view):
        gate = (view.entropy >= self.theta) & (view.rank < self.k)
        has_exact_child = torch.zeros_like(gate)
        kids = view.is_node & view.exact
        has_exact_child[view.parent[kids]] = True
        return gate & has_exact_child

    def describe(self):
        return {"name": self.name, "theta": self.theta, "k": self.k}


class KLJudge(Judge):
    """JuDi-style: accept when KL(p_target || p_draft) at the parent is <= tau, except where the
    target is confident (top-1 probability > strict_p), which stays strict."""

    need_draft = True

    def __init__(self, tau, strict_p=0.9):
        self.tau = float(tau)
        self.strict_p = float(strict_p)
        self.name = f"kl{self.tau:g}"

    def decide(self, view):
        if view.kl is None:
            raise RuntimeError("KLJudge needs the draft distributions")
        ok = torch.nan_to_num(view.kl, nan=float("inf")) <= self.tau
        return ok & (view.top_logp.exp() <= self.strict_p)

    def describe(self):
        return {"name": self.name, "tau": self.tau, "strict_p": self.strict_p}


class VisualJudge(Judge):
    """LVSpec-style: ratio rule (p/p_top >= kappa) only for tokens of low visual relevance
    (visual <= vmax); visually grounded tokens stay strict."""

    need_visual = True

    def __init__(self, kappa, vmax):
        self.kappa = float(kappa)
        self.vmax = float(vmax)
        self.name = f"visual{self.kappa:g}v{self.vmax:g}"

    def decide(self, view):
        if view.visual is None:
            raise RuntimeError("VisualJudge needs the image-token states")
        return (view.logp - view.top_logp >= math.log(self.kappa)) & (view.visual <= self.vmax)

    def describe(self):
        return {"name": self.name, "kappa": self.kappa, "vmax": self.vmax}


class RandomJudge(Judge):
    """Accept every rejected token independently with probability q (placebo relaxation)."""

    def __init__(self, q, seed=0):
        self.q = float(q)
        self.seed = int(seed)
        self.name = f"random{self.q:g}"
        self.reset()

    def reset(self):
        self.gen = torch.Generator().manual_seed(self.seed)

    def decide(self, view):
        draw = torch.rand(view.n_nodes, generator=self.gen)
        return (draw < self.q).to(view.token.device)

    def describe(self):
        return {"name": self.name, "q": self.q, "seed": self.seed}


class ProbeJudge(Judge):
    """Supervised judge (vispec/lossy/train_probe.py): accept a rejected token when the probe's
    probability that the swap is harmful is below ``threshold``. Features per node: target
    hidden states of the node and its parent projected on the probe's principal directions,
    plus the scalar features of train_probe.SCALARS (same order and standardisation)."""

    need_hidden = True

    def __init__(self, path, threshold):
        ckpt = torch.load(path, map_location="cpu")
        self.path = path
        self.threshold = float(threshold)
        self.name = f"probe{os.path.basename(path).rsplit('.', 1)[0]}:{self.threshold:g}"
        self._cpu = {k: ckpt[k].float() for k in ("mean", "proj", "mu", "sd", "w")}
        self.b = float(ckpt["b"])
        self._dev = None

    def _on(self, device):
        if self._dev is None or self._dev[0] != device:
            self._dev = (device, {k: v.to(device) for k, v in self._cpu.items()})
        return self._dev[1]

    def scores(self, view):
        """P(harmful) for every node (index 0 = root: meaningless)."""
        if view.hidden is None:
            raise RuntimeError("ProbeJudge needs the target hidden states")
        t = self._on(view.hidden.device)
        par = view.parent.clamp(min=0)
        h = torch.cat([view.hidden, view.hidden[par]], dim=1).float()
        z = (h - t["mean"]) @ t["proj"]
        scal = torch.stack([
            view.logp - view.top_logp, view.logp, view.top_logp, view.entropy,
            torch.log1p(view.rank.float()), view.depth.float(), torch.log1p(view.pos.clamp(min=0).float()),
        ], dim=1)
        x = (torch.cat([z, scal], dim=1) - t["mu"]) / t["sd"]
        return torch.sigmoid(x @ t["w"] + self.b)

    def decide(self, view):
        return self.scores(view) < self.threshold

    def describe(self):
        return {"name": self.name, "path": self.path, "threshold": self.threshold}


# --------------------------------------------------------------------------- chain judges
def target_best(cpu, kids):
    """The allowed child the target likes most (lowest rank; ties: tree order)."""
    return min(kids, key=lambda k: (cpu.rank[k], k))


def walk_decisions(view, choose):
    """Frontier-chain walk. ``choose(cpu, node, allowed_children)`` returns the child to accept
    or None at every decision; returns the accepted (lossy) nodes in order."""
    cpu = view.cpu
    node, marked = cpu.frontier, []
    while True:
        kids = cpu.children[node]
        if not kids:
            break
        exact = [k for k in kids if cpu.exact[k]]
        if exact:  # only possible below a lossy node
            node = exact[0]
            continue
        allowed = [k for k in kids if cpu.allowed[k]]
        if not allowed:
            break
        pick = choose(cpu, node, allowed)
        if pick is None:
            break
        marked.append(pick)
        node = pick
    return marked


def _extra(view, m):
    """KL / visual relevance / draft log-prob of node m when the view computed them."""
    out = {}
    if view.visual is not None:
        out["visual"] = float(view.visual[m])
    if view.kl is not None:
        kl, dlp = float(view.kl[m]), float(view.draft_logp[m])
        out["kl"] = None if kl != kl else kl
        out["draft_logp"] = None if dlp != dlp else dlp
    return out


def _mask(view, nodes):
    out = _none(view)
    if nodes:
        out[torch.tensor(nodes, device=out.device)] = True
    return out


class ForceJudge(Judge):
    """Forced swaps at frontier-chain decisions (0-based, counted over the whole generation):
    at decision e in ``events`` the target-best allowed child is accepted; everything else is
    lossless. ForceJudge(e) = one swap (census); ForceJudge({e1, e2, ...}) = cumulative swaps
    (oracle). After the generation ``count`` = number of decisions of the trajectory and
    ``swaps`` describes every swap (in order). With keep_hidden each swap also carries the
    target hidden states of the swapped node and of its parent (CPU fp16)."""

    name = "force"

    def __init__(self, events, keep_hidden=False, features=False):
        self.events = {int(events)} if isinstance(events, int) else {int(e) for e in events}
        self.need_hidden = bool(keep_hidden)
        self.need_visual = self.need_draft = bool(features)  # record KL / visual relevance of swaps
        self.reset()

    def reset(self):
        self.count = 0
        self.swaps = []
        self.decision_pos = []  # output position decided at every decision of the trajectory
        self._pending = []

    def decisions_before(self, n):
        """Number of decisions at output positions < n (the truncated output)."""
        return sum(1 for p in self.decision_pos if p < n)

    @property
    def fired(self):
        return self.swaps[-1] if self.swaps else None

    def decide(self, view):
        def choose(cpu, node, allowed):
            e = self.count
            self.count += 1
            self.decision_pos.append(cpu.pos[allowed[0]])
            if e not in self.events:
                return None
            child = target_best(cpu, allowed)
            rec = dict(cpu.record(child), event=e, node=child, n_allowed=len(allowed),
                       draft_choice=allowed.index(child), **_extra(view, child))
            if self.need_hidden and view.hidden is not None:
                rec["hidden_child"] = view.hidden[child].detach().to("cpu", torch.float16)
                rec["hidden_parent"] = view.hidden[node].detach().to("cpu", torch.float16)
            self.swaps.append(rec)
            self._pending.append(rec)
            return child

        return _mask(view, walk_decisions(view, choose))

    def on_cycle(self, view, info):
        for rec in self._pending:  # tokens this cycle accepted beyond the lossless path
            rec["cycle_gain"] = info["chosen_len"] - info["exact_len"]
        self._pending = []

    def describe(self):
        return {"name": self.name, "events": sorted(self.events)}


class EventRecorder(Judge):
    """Lossless; records every decision of the generation (= the first decision of each cycle,
    since nothing is accepted): features of the target-best allowed child (what ForceJudge(i)
    swaps), all children, and target hidden states of that child and of its parent."""

    name = "exact+events"
    need_hidden = True

    def __init__(self, keep_hidden=True, features=False):
        self.keep_hidden = keep_hidden
        self.need_visual = self.need_draft = bool(features)  # record KL / visual relevance of events
        self.reset()

    def reset(self):
        self.events = []
        self.hidden_child = []
        self.hidden_parent = []

    def decide(self, view):
        def choose(cpu, node, allowed):
            child = target_best(cpu, allowed)
            rec = cpu.record(child)
            rec["children"] = [[cpu.token[k], cpu.rank[k], round(cpu.logp[k], 4), cpu.allowed[k]]
                               for k in cpu.children[node]]
            rec["draft_choice"] = allowed.index(child)
            rec["n_allowed"] = len(allowed)
            rec.update(_extra(view, child))
            self.events.append(rec)
            if self.keep_hidden and view.hidden is not None:
                self.hidden_child.append(view.hidden[child].detach().to("cpu", torch.float16))
                self.hidden_parent.append(view.hidden[node].detach().to("cpu", torch.float16))
            return None

        walk_decisions(view, choose)
        return _none(view)


class AntiJudge(Judge):
    """Positive control: at the first ``k`` decisions that offer an allowed child with
    p/p_top < ``ratio``, accept the draft's favourite among those children (a known-bad swap);
    lossless otherwise."""

    def __init__(self, k, ratio=0.05):
        self.k = int(k)
        self.ratio = float(ratio)
        self.name = f"anti{self.k}"
        self.reset()

    def reset(self):
        self.done = 0

    def decide(self, view):
        def choose(cpu, node, allowed):
            if self.done >= self.k:
                return None
            bad = [c for c in allowed if cpu.logp[c] - cpu.top_logp[c] < math.log(self.ratio)]
            if not bad:
                return None
            self.done += 1
            return bad[0]

        return _mask(view, walk_decisions(view, choose))

    def describe(self):
        return {"name": self.name, "k": self.k, "ratio": self.ratio}


# --------------------------------------------------------------------------- draft capture
class _DraftCapture:
    """Draft log-distributions at the tree nodes (for KL / draft features), captured from
    topK_genrate without changing it: the draft's nn.LogSoftmax is wrapped (call 0 = root,
    call i+1 = the beams of expansion i) and the [RL] hook protocol hands over scores_list.
    The beams are recomputed exactly as topK_genrate selects them (same tensors, same ops)."""

    max_size = 0  # specgenerate only uses this to shorten its loop bound

    def __init__(self, layer):
        self.layer = layer
        self.calls = []
        self.scores = None
        self.fixed = None
        self.ready = None  # [N+1, V] float32 for the tree just built, NaN rows = not expanded

    # hook protocol (see vispec/motivation/recorder.py)
    def begin_episode(self, ctx_len, n_img):
        self.ready = None

    def now(self):
        return 0.0

    def on_verified(self, n_tokens):
        pass

    def end_cycle(self, iter_time):
        pass

    def on_draft_start(self):
        self.calls = []

    def loop_depth(self, fixed_depth):
        return fixed_depth

    def continue_drafting(self, depth_done, scores, topk_p, last_p):
        return True

    def choose_size(self, scores_list, fixed_size):
        self.scores = scores_list
        self.fixed = int(fixed_size)
        return fixed_size

    def on_draft_end(self):
        """Map every node of the tree just built to the draft distribution it was expanded with,
        with GPU ops only (no host sync): row r of torch.cat(calls) is call 0 (root) or beam b of
        expansion i; a node that was never expanded gets a NaN row."""
        top_k = int(self.layer.top_k)
        scores = self.scores
        device = scores.device
        total = min(self.fixed, scores.shape[0])
        idx = torch.sort(torch.topk(scores, total, dim=-1).indices).values  # node j <-> idx[j-1]
        allrows = torch.cat(self.calls, dim=0)  # [1 + top_k * expansions, V]
        cand_row = torch.full((scores.shape[0],), -1, dtype=torch.long, device=device)
        offset = 1
        for i in range(len(self.calls) - 1):  # beams of expansion i
            if i == 0:
                beams = torch.arange(top_k, device=device)
            else:
                start = top_k + top_k * top_k * (i - 1)
                beams = start + torch.topk(scores[start: start + top_k * top_k], top_k, dim=-1).indices
            cand_row[beams] = torch.arange(offset, offset + top_k, device=device)
            offset += top_k
        node_row = torch.cat([torch.zeros(1, dtype=torch.long, device=device), cand_row[idx]])
        rows = allrows[node_row.clamp(min=0)].float()
        self.ready = torch.where((node_row >= 0)[:, None], rows, torch.full_like(rows, float("nan")))

    def wrap(self, module):
        def wrapped(x):
            out = module(x)
            self.calls.append(out.detach())
            return out

        return wrapped


# --------------------------------------------------------------------------- verification
class _State:
    """What the patched functions hand to the patched evaluate_posterior."""

    def __init__(self, judge, eos_id, prompt_len, mode, guard, tokenizer):
        self.judge = judge
        self.eos_id = eos_id
        self.prompt_len = prompt_len
        self.mode = mode
        self.guard = guard
        self.tokenizer = tokenizer
        self.retrieve_indices = None
        self.hidden = None
        self.root_pos = 0
        self.locked = bool(guard is not None and guard.answer_region)
        self.image_hidden = None
        self.capture = None
        self.draft_rows = None
        self.cycles = []  # (exact_len, chosen_len, n_lossy) per cycle
        self.lossy_tokens = []  # one dict per lossy-accepted token


def _make_initialize_tree(state):
    def initialize_tree(input_ids, model, past_key_values, logits_processor, inputs_embeds=None,
                        embed_weights=None, image_mask=None, **kwargs):
        out = _UPSTREAM_INITIALIZE_TREE(input_ids, model, past_key_values, logits_processor, inputs_embeds,
                                        embed_weights, image_mask=image_mask, **kwargs)
        if state.judge.need_visual and image_mask is not None:
            hs = out[5]  # last-layer hidden states of the prompt
            img = hs[0][image_mask[0].to(hs.device)]
            state.image_hidden = torch.nn.functional.normalize(img.float(), dim=-1)
        return out

    return initialize_tree


def _make_tree_decoding(state):
    def tree_decoding(model, tree_candidates, past_key_values, tree_position_ids, input_ids, retrieve_indices):
        logits, hidden_state, outputs = _UPSTREAM_TREE_DECODING(
            model, tree_candidates, past_key_values, tree_position_ids, input_ids, retrieve_indices
        )
        state.retrieve_indices = retrieve_indices
        state.hidden = hidden_state
        # input_ids = prompt + committed tokens; the root (tree index 0) comes right after them
        state.root_pos = int(input_ids.shape[1]) - state.prompt_len
        if state.locked and state.tokenizer is not None:
            text = state.tokenizer.decode(input_ids[0, state.prompt_len:].tolist(), skip_special_tokens=True)
            state.locked = _ANSWER_SEEN.search(text) is None
        if state.capture is not None:
            state.draft_rows = state.capture.ready  # the tree being verified was built last
        return logits, hidden_state, outputs

    return tree_decoding


def _make_evaluate(state):
    def evaluate_posterior(logits, candidates, logits_processor):
        if logits_processor is not None:
            raise RuntimeError("lossy acceptance is implemented for greedy decoding (temperature 0) only")
        judge = state.judge
        if judge.lossless:
            best, acc, sample_p = _UPSTREAM_EVALUATE(logits, candidates, logits_processor)
            state.cycles.append((int(acc), int(acc), 0))
            return best, acc, sample_p
        upstream = None
        if state.mode == "frontier":
            # fast path: when the end of the exact chain has no child in the tree there is no
            # decision for any judge, so skip the node view (most cycles; same result)
            upstream = _UPSTREAM_EVALUATE(logits, candidates, logits_processor)
            best, acc, sample_p = upstream
            a = int(acc)
            ri = state.retrieve_indices
            if a + 1 >= ri.shape[1] or not bool(((ri[:, a] == ri[int(best), a]) & (ri[:, a + 1] >= 0)).any()):
                state.cycles.append((a, a, 0))
                judge.on_cycle(None, {"exact_len": a, "chosen_len": a, "lossy_nodes": []})
                return upstream
        view = NodeView(
            logits, candidates, state.retrieve_indices, state.hidden, state.root_pos, state.eos_id,
            judge.need_hidden or judge.need_visual, guard=state.guard, tokenizer=state.tokenizer,
            locked=state.locked, image_hidden=state.image_hidden if judge.need_visual else None,
            draft=state.draft_rows if judge.need_draft else None,
        )
        lossy = judge.decide(view).to(torch.bool) & view.allowed & ~view.exact
        exact_lens = view.path_lengths(view.exact)
        exact_len = int(exact_lens.max())
        lens = view.path_lengths(view.exact | lossy)
        if state.mode == "frontier":  # only paths through the end of the exact chain may gain
            p_star = int(torch.argmax(exact_lens))
            frontier = view.ri[p_star, exact_len]
            through = view.ri[:, exact_len] == frontier
            lens = torch.where(through, lens, exact_lens)
        if torch.equal(lens, exact_lens):
            best, acc, sample_p = upstream or _UPSTREAM_EVALUATE(logits, candidates, logits_processor)
            state.cycles.append((exact_len, int(acc), 0))
            judge.on_cycle(view, {"exact_len": exact_len, "chosen_len": int(acc), "lossy_nodes": []})
            return best, acc, sample_p
        # lexicographic choice: longest, then fewest lossy tokens, then most likely under the target
        D = view.ri.shape[1] - 1
        steps = torch.arange(D, device=lens.device)[None, :]
        inside = steps < lens[:, None]
        path_nodes = view.ri[:, 1:].clamp(min=0)
        n_lossy = (lossy[path_nodes] & inside).sum(dim=1)
        logp_sum = torch.where(inside, view.logp[path_nodes], torch.zeros_like(view.logp[path_nodes])).sum(dim=1)
        best_len = lens.max()
        keep = lens == best_len
        fewest = torch.where(keep, n_lossy, torch.full_like(n_lossy, 1 << 30)).min()
        keep &= n_lossy == fewest
        score = torch.where(keep, logp_sum, torch.full_like(logp_sum, -float("inf")))
        best = torch.argmax(score)
        acc = lens[best]
        chosen = path_nodes[best][: int(acc)].tolist()
        lossy_cpu = lossy.cpu().tolist()
        used = [m for m in chosen if lossy_cpu[m]]
        cpu = view.cpu
        for m in used:
            state.lossy_tokens.append(dict(cpu.record(m), **_extra(view, m)))
        state.cycles.append((exact_len, int(acc), len(used)))
        judge.on_cycle(view, {"exact_len": exact_len, "chosen_len": int(acc), "lossy_nodes": used})
        return best.to(torch.long), acc, logits[best, acc]

    return evaluate_posterior


@contextlib.contextmanager
def lossy_acceptance(model, judge, prompt_len, mode="frontier", guard=None):
    """Route specgenerate's verification through ``judge`` for the generations run inside.

    ``prompt_len`` = input_ids.shape[1] of the prompt (to number output positions). Yields
    the state whose ``cycles`` and ``lossy_tokens`` lists describe the generation."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if getattr(_smo, "_lossy_active", False):
        raise RuntimeError("lossy_acceptance is not re-entrant")
    judge.reset()
    state = _State(judge, int(model.tokenizer.eos_token_id), int(prompt_len), mode, guard,
                   getattr(model, "tokenizer", None))
    layer = model.spec_layer
    if judge.need_draft:
        if getattr(layer, "rl_controller", None) is not None:
            raise RuntimeError("draft capture needs the [RL] hook slot, which is in use")
        state.capture = _DraftCapture(layer)
        layer.rl_controller = state.capture
        # an instance attribute shadows the registered submodule only for attribute lookup
        object.__setattr__(layer, "logsoftmax", state.capture.wrap(layer._modules["logsoftmax"]))
    _smo.initialize_tree = _make_initialize_tree(state)
    _smo.tree_decoding = _make_tree_decoding(state)
    _smo.evaluate_posterior = _make_evaluate(state)
    _smo._lossy_active = True
    try:
        yield state
    finally:
        _smo.initialize_tree = _UPSTREAM_INITIALIZE_TREE
        _smo.tree_decoding = _UPSTREAM_TREE_DECODING
        _smo.evaluate_posterior = _UPSTREAM_EVALUATE
        _smo._lossy_active = False
        if state.capture is not None:
            layer.rl_controller = None
            if "logsoftmax" in layer.__dict__:
                object.__delattr__(layer, "logsoftmax")


# --------------------------------------------------------------------------- registry
def make_judge(spec):
    """'exact' | 'never' | 'ratio<alpha>' | 'top<k>' | 'prob<tau>' | 'typical<eps>' | 'nucleus<p>' |
    'entropy<theta>' | 'fly<theta>' | 'kl<tau>' | 'visual<kappa>v<vmax>' | 'random<q>' | 'anti<k>' |
    'force<event>' | 'probe<checkpoint>:<threshold>'. A '#tag' suffix is ignored (aliases)."""
    spec = spec.strip().split("#", 1)[0]
    if spec == "exact":
        return ExactJudge()
    if spec == "never":
        return NeverJudge()
    if spec.startswith("probe"):  # probe<checkpoint path>:<threshold>
        path, _, thr = spec[len("probe"):].rpartition(":")
        return ProbeJudge(path, float(thr))
    if spec.startswith("visual"):
        kappa, _, vmax = spec[len("visual"):].partition("v")
        return VisualJudge(float(kappa), float(vmax))
    for prefix, cls, conv in (
        ("ratio", RatioJudge, float),
        ("top", TopKJudge, int),
        ("prob", ProbJudge, float),
        ("typical", TypicalJudge, float),
        ("nucleus", NucleusJudge, float),
        ("entropy", EntropyJudge, float),
        ("fly", FLyJudge, float),
        ("kl", KLJudge, float),
        ("random", RandomJudge, float),
        ("anti", AntiJudge, int),
        ("force", ForceJudge, int),
    ):
        if spec.startswith(prefix):
            return cls(conv(spec[len(prefix):]))
    raise ValueError(f"unknown judge {spec!r}")
