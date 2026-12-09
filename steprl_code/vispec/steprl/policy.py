"""Actor-critic policy over the step features and the clipped PPO update.

The update is the same as PPOTrainer._update_one in vispec/rl/ppo.py; that class is tied
to the draft controller's two networks, so the few lines are repeated here.
"""

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from .runner import CHECK, FEAT_DIM, N_POLICY_ACTIONS


def _mlp(in_dim, hidden, out_dim):
    layers, d = [], in_dim
    for h in hidden:
        layers += [nn.Linear(d, h), nn.Tanh()]
        d = h
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, feat_dim=FEAT_DIM, hidden=(64, 64), n_actions=N_POLICY_ACTIONS):
        super().__init__()
        self.cfg = {"feat_dim": feat_dim, "hidden": list(hidden), "n_actions": n_actions}
        self.pi = _mlp(feat_dim, hidden, n_actions)
        self.vf = _mlp(feat_dim, hidden, 1)

    def forward(self, obs):
        return self.pi(obs), self.vf(obs).squeeze(-1)

    def init_as_fixed_threshold(self, p_check=0.9):
        """Start from the baseline: the fixed-threshold method is "always CHECK", so cloning
        it is the same as zeroing the last layer and biasing it towards CHECK."""
        last = self.pi[-1]
        nn.init.zeros_(last.weight)
        other = (1.0 - p_check) / (self.cfg["n_actions"] - 1)
        with torch.no_grad():
            last.bias.fill_(math.log(other))
            last.bias[CHECK] = math.log(p_check)


def ppo_update(
    net, opt, obs, act, logp_old, adv_raw, ret,
    clip=0.2, epochs=4, minibatch=256, vf_coef=0.5, ent_coef=0.01, max_grad_norm=0.5,
):
    """obs (N, F) float, act (N,) long, logp_old / adv_raw / ret (N,) float, all on one device."""
    adv = (adv_raw - adv_raw.mean()) / (adv_raw.std() + 1e-8)
    n = obs.shape[0]
    net.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=obs.device)
        for s in range(0, n, minibatch):
            idx = perm[s : s + minibatch]
            logits, value = net(obs[idx])
            dist = Categorical(logits=logits)
            ratio = (dist.log_prob(act[idx]) - logp_old[idx]).exp()
            surr = torch.min(ratio * adv[idx], ratio.clamp(1 - clip, 1 + clip) * adv[idx])
            pi_loss = -surr.mean()
            v_loss = F.mse_loss(value, ret[idx])
            ent = dist.entropy().mean()
            loss = pi_loss + vf_coef * v_loss - ent_coef * ent
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), max_grad_norm)
            opt.step()
    net.eval()
    counts = torch.bincount(act, minlength=logits.shape[-1]).float()
    return {
        "n": n,
        "return": ret.mean().item(),
        "pi_loss": pi_loss.item(),
        "v_loss": v_loss.item(),
        "entropy": ent.item(),
        "action_dist": [round(x, 3) for x in (counts / n).tolist()],
    }


def save_policy(net, path, **extra):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({"cfg": net.cfg, "state": net.state_dict(), **extra}, path)


def load_policy(path, device="cpu"):
    ck = torch.load(path, map_location="cpu")
    net = ActorCritic(ck["cfg"]["feat_dim"], tuple(ck["cfg"]["hidden"]), ck["cfg"]["n_actions"])
    net.load_state_dict(ck["state"])
    return net.to(device).eval(), ck
