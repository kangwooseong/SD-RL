"""Rules that choose the action for each draft step: baselines and the learned policy.

Spec strings (used by run.py --methods):
  accept_all            keep every S step            (step-wise S, no L)
  rewrite_all           L writes every step
  score_all             L scores every step but the step is always kept (for gates 3/4)
  fixed:7               SpecReason-style fixed threshold: always CHECK with tau=7
  type_rule:8:5         CHECK with tau=8 for "read" steps and tau=5 for all other steps
  router:-0.3           question-level router: after S's first step, keep S for the whole
                        question if its mean token log-prob >= -0.3, otherwise L writes the rest
  clf:path.json         logistic model from gate 4: REWRITE / CHECK / ACCEPT by predicted risk
  policy:path.pt        trained PPO policy (greedy)
"""

import json
import math

from .runner import ACCEPT, CHECK, FEAT_NAMES, L_REST, REWRITE

_MEAN_LP = FEAT_NAMES.index("s_mean_logprob")
_TYPE_READ = FEAT_NAMES.index("type_read")


class Decider:
    name = "base"

    def reset(self, item):
        pass

    def act(self, feat, draft, st):
        """Returns (action, tau). tau only matters for CHECK."""
        raise NotImplementedError


class AcceptAll(Decider):
    name = "accept_all"

    def act(self, feat, draft, st):
        return ACCEPT, 0.0


class RewriteAll(Decider):
    name = "rewrite_all"

    def act(self, feat, draft, st):
        return REWRITE, 0.0


class ScoreAll(Decider):
    name = "score_all"

    def act(self, feat, draft, st):
        return CHECK, -1.0  # every score passes


class Fixed(Decider):
    def __init__(self, tau):
        self.tau = float(tau)
        self.name = f"fixed:{tau:g}"

    def act(self, feat, draft, st):
        return CHECK, self.tau


class TypeRule(Decider):
    def __init__(self, tau_read, tau_other):
        self.tau_read, self.tau_other = float(tau_read), float(tau_other)
        self.name = f"type_rule:{tau_read:g}:{tau_other:g}"

    def act(self, feat, draft, st):
        return CHECK, self.tau_read if feat[_TYPE_READ] > 0.5 else self.tau_other


class Router(Decider):
    def __init__(self, theta):
        self.theta = float(theta)
        self.name = f"router:{theta:g}"

    def act(self, feat, draft, st):
        if st.n_steps == 0 and feat[_MEAN_LP] < self.theta:
            return L_REST, 0.0
        return ACCEPT, 0.0


class Scripted(Decider):
    """Gate 3: L rewrites step k, S writes every other step."""

    def __init__(self, k):
        self.k = int(k)
        self.name = f"cf:{k}"

    def act(self, feat, draft, st):
        return (REWRITE if st.n_steps == self.k else ACCEPT), 0.0


class Classifier(Decider):
    """Uses the gate-4 logistic model on the state features (no L score needed)."""

    def __init__(self, path, tau):
        with open(path) as f:
            m = json.load(f)
        self.w, self.b, self.mu, self.sd = m["w"], m["b"], m["mean"], m["std"]
        self.lo, self.hi = m.get("lo", 0.1), m.get("hi", 0.5)
        self.tau = tau
        self.name = f"clf:{path}"

    def act(self, feat, draft, st):
        z = self.b + sum(w * (x - mu) / sd for w, x, mu, sd in zip(self.w, feat, self.mu, self.sd))
        p = 1.0 / (1.0 + math.exp(-max(min(z, 30.0), -30.0)))
        if p >= self.hi:
            return REWRITE, 0.0
        if p >= self.lo:
            return CHECK, self.tau
        return ACCEPT, 0.0


class PolicyDecider(Decider):
    """The PPO policy. With greedy=False it samples and records the transitions."""

    def __init__(self, net, tau, greedy=True, name="policy"):
        self.net, self.tau, self.greedy, self.name = net, tau, greedy, name
        self.traj = []

    def reset(self, item):
        self.traj = []

    def act(self, feat, draft, st):
        import torch

        obs = torch.tensor([feat], dtype=torch.float32, device=next(self.net.parameters()).device)
        with torch.no_grad():
            logits, value = self.net(obs)
        if self.greedy:
            action = int(logits.argmax(-1))
            logp = 0.0
        else:
            dist = torch.distributions.Categorical(logits=logits)
            a = dist.sample()
            action, logp = int(a), float(dist.log_prob(a))
        self.traj.append((feat, action, logp, float(value)))
        return action, self.tau


def make_decider(spec, tau=7.0, device="cpu"):
    kind, _, rest = spec.partition(":")
    if kind == "accept_all":
        return AcceptAll()
    if kind == "rewrite_all":
        return RewriteAll()
    if kind == "score_all":
        return ScoreAll()
    if kind == "fixed":
        return Fixed(float(rest))
    if kind == "type_rule":
        a, b = rest.split(":")
        return TypeRule(float(a), float(b))
    if kind == "router":
        return Router(float(rest))
    if kind == "cf":
        return Scripted(int(rest))
    if kind == "clf":
        return Classifier(rest, tau)
    if kind == "policy":
        from .policy import load_policy

        net, saved = load_policy(rest, device)
        return PolicyDecider(net, saved.get("tau", tau), greedy=True, name=spec)
    raise ValueError(f"unknown method '{spec}'")
