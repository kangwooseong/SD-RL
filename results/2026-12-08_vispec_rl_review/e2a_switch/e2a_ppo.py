"""Step 3 (iv) of E2a: trace PPO under a per-switch overhead sigma, trained like vispec/rl/oracle_train.py.

Same linear actor-critic over per-level continue/stop decisions, same PPOTrainer and DraftController GAE
(gamma = 1 per request, lambda = 0.9), same rollout size, learning rate, epochs and minibatch, same two
reward kinds:
  oracle: 100 * (V*(s) - cycle cost - V*(s')), V* = hindsight DP cost-to-go that includes sigma and whose
          state includes the previous budget (telescopes to V*(s0) - request decode time);
  gain:   0.25 * (committed tokens - rate_ref * cycle cost), rate_ref EMA as in oracle_train.
The cycle cost includes sigma when the final depth differs from the previous cycle's depth. The state is
the five oracle_train depth features plus the previous budget (has_prev, prev_depth / 6, [level < prev],
[level == prev]). Warm start = the confidence rule tuned under the same sigma (two-stage: train top-10,
then validation), exactly as oracle_train --init-confidence; cold start = default initialisation.
Checkpoints are scored on the validation split with the deterministic policy; the best is kept.

Usage: e2a_ppo.py RUN_SPEC [RUN_SPEC ...]   with RUN_SPEC = sigma_ms:kind:init:seed[:updates[:lr:rollout:minibatch]]
The default recipe is oracle_train's (lr 0.005, 1024 decisions per update, minibatch 256); a run with
explicit lr/rollout/minibatch is tagged as the "tuned" recipe.
"""

import json
import math
import sys
import time

import numpy as np

sys.path.insert(0, "/ceph_data/jsh030809/SD-RL")
sys.path.insert(0, "/ceph_data/jsh030809/SD-RL/results/2026-12-08_vispec_rl_review/e2a_switch")

ROLLOUT = 1024
LR = 0.005
VAL_EVERY = 10


def make_net(feat_dim):
    import torch
    from torch import nn

    class LinearDepthPrev(nn.Module):
        def __init__(self):
            super().__init__()
            self.actor = nn.Linear(feat_dim, 1)
            self.critic = nn.Linear(feat_dim, 1)

        def forward(self, features):
            logit = self.actor(features)
            return torch.cat((torch.zeros_like(logit), logit), dim=-1), self.critic(features).squeeze(-1)

        def export(self):
            return {"weights": self.actor.weight[0].detach().tolist(), "bias": self.actor.bias.detach().item()}

    return LinearDepthPrev()


def _probability(logit):
    if logit >= 0:
        return 1 / (1 + math.exp(-logit))
    odds = math.exp(logit)
    return odds / (1 + odds)


def collect_episode(ep, V, V0, sl, sv, pl, pv, rng, ctrl, kind, reference, sigma):
    """One stochastic request. sl/sv: [P,5] static logits/values; pl/pv: [7,5] previous-budget parts."""
    import torch
    import e2a_lib as L
    pos, prev, cycle = 0, -1, 0
    recs = []
    tokens, seconds, reward_total = 0, 0.0, 0.0
    P = len(ep.next_roots)
    while pos < P:
        depth = 0
        while depth < L.NL:
            prob = _probability(float(sl[pos, depth] + pl[prev + 1, depth]))
            action = int(rng.random() < prob)
            logp = math.log(prob if action else 1 - prob)
            recs.append([pos, depth, prev, action, logp, float(sv[pos, depth] + pv[prev + 1, depth]), 0.0, cycle])
            if not action:
                break
            depth += 1
        a = depth
        switch = prev >= 0 and a != prev
        cost = ep.cycle_times[pos, a] + (sigma if switch else 0.0)
        nxt = int(ep.next_roots[pos, a])
        generated = min(int(ep.n_accepted[pos, a]) + 1, ep.n_out - pos)
        if kind == "oracle":
            before = V0 if prev < 0 else V[pos, prev]
            reward = 100 * (before - cost - V[nxt, a])
        else:
            reward = 0.25 * (generated - reference * cost)
        recs[-1][6] = reward
        reward_total += reward
        prev, pos = a, nxt
        cycle += 1
        tokens += generated
        seconds += cost
    if kind == "oracle" and not math.isclose(reward_total / 100, V0 - seconds, abs_tol=1e-9):
        raise ArithmeticError("oracle reward did not telescope")
    r = np.array(recs, dtype=np.float64)
    p_i, k_i, b_i = r[:, 0].astype(int), r[:, 1].astype(int), r[:, 2].astype(int)
    obs = np.concatenate([ep.features[p_i, k_i], L.PREV_TABLE[b_i + 1, k_i]], axis=1).astype(np.float32)
    obs_t = torch.from_numpy(obs)
    logps = torch.tensor(r[:, 4], dtype=torch.float32)
    vals = torch.tensor(r[:, 5], dtype=torch.float32)
    ctrl._ep["depth"] = [[obs_t[i], int(r[i, 3]), logps[i], vals[i], float(r[i, 6]), int(r[i, 7])]
                         for i in range(len(recs))]
    ctrl.finish_episode()
    return tokens, seconds, cycle, reward_total


def train_one(train_eps, Vs, val_pack, kind, init, seed, updates, sigma, init_wb, log_path,
              lr=LR, rollout=ROLLOUT, minibatch=256):
    import torch
    import e2a_lib as L
    from vispec.rl.controller import DraftController, RLConfig
    from vispec.rl.ppo import PPOTrainer
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    cfg = RLConfig(hidden_size=1, min_depth=1, max_depth=6, size_choices=[20], use_visual=False, hist_len=0,
                   vis_dim=1, pi_hidden=[], gamma=1.0, gae_lambda=0.9)
    ctrl = DraftController(cfg, "cpu")
    net = make_net(L.FEAT_DIM)
    if init_wb is not None:
        with torch.no_grad():
            net.actor.weight.copy_(torch.as_tensor(np.asarray(init_wb[0], dtype=np.float32))[None, :])
            net.actor.bias.fill_(float(init_wb[1]))
    ctrl.depth_net = net
    ctrl.set_modes("policy", "fixed", True, False)
    trainer = PPOTrainer(ctrl, lr=lr, epochs=4, minibatch=minibatch)
    reference = sum(ep.n_out for ep in train_eps) / sum(ep.fixed20[0] - ep.prefix for ep in train_eps)
    best, logs, total_cycles = None, [], 0
    t0 = time.time()
    for update in range(0, updates + 1):
        w = net.actor.weight[0].detach().numpy().astype(np.float64)
        b = float(net.actor.bias.detach().item())
        if update == 0 or update % VAL_EVERY == 0 or update == updates:
            r = L.simulate(val_pack, L.decide_linear(val_pack, w[None], [b]), 1, sigma)
            score = float(L.rel_score(val_pack, r["decode"])[0])
            sw = float(r["switches"].sum() / r["cycles"].sum())
            entry_v = {"update": update, "validation_vs_fixed20": score, "val_switch_per_cycle": sw,
                       "val_mean_depth": float((r["mean_depth"] * r["cycles"]).sum() / r["cycles"].sum())}
            if update > 0 and (best is None or score > best["validation_vs_fixed20"]):
                best = {"policy": {"weights": w.tolist(), "bias": b}, "seed": seed, "update": update,
                        "cycles": total_cycles, "validation_vs_fixed20": score}
            if update == 0:
                logs.append({**entry_v, "cycles": 0})
                continue
        if update == 0:
            continue
        vw = net.critic.weight[0].detach().numpy().astype(np.float64)
        vb = float(net.critic.bias.detach().item())
        pl = L.PREV_TABLE @ w[5:]
        pv = L.PREV_TABLE @ vw[5:]
        tokens, seconds, cycles, reward_total = 0, 0.0, 0, 0.0
        while trainer.num_ready() < rollout:
            i = int(rng.integers(len(train_eps)))
            ep = train_eps[i]
            sl = ep.features.astype(np.float64) @ w[:5] + b
            svv = ep.features.astype(np.float64) @ vw[:5] + vb
            V, V0 = Vs[i]
            t, s, c, rew = collect_episode(ep, V, V0, sl, svv, pl, pv, rng, ctrl, kind, reference, sigma)
            tokens += t
            seconds += s
            cycles += c
            reward_total += rew
        stats = trainer.update()
        total_cycles += cycles
        entry = {"update": update, "cycles": total_cycles, "reward_per_cycle": reward_total / cycles,
                 "rate_ref": reference, "entropy": stats.get("depth/entropy"),
                 "action_dist": stats.get("depth/action_dist")}
        if kind == "gain":
            reference = 0.5 * (reference + tokens / seconds)
        if update % VAL_EVERY == 0 or update == updates:
            entry.update(entry_v)
        logs.append(entry)
        if update % 50 == 0:
            L.log(f"{log_path.name}: u{update} val={entry.get('validation_vs_fixed20')} best={best['validation_vs_fixed20']:.4f}"
                  f"@{best['update']} ({(time.time() - t0) / update:.2f}s/update)")
    return best, logs


_CACHE = {}


def data():
    import e2a_lib as L
    if not _CACHE:
        sets = L.load_sets(("train", "val"))
        _CACHE["train_eps"] = [it[3] for it in sets["train"]]
        _CACHE["train"] = L.Pack(sets["train"])
        _CACHE["val"] = L.Pack(sets["val"])
    return _CACHE


def run(spec):
    import torch
    import e2a_lib as L
    parts = spec.split(":")
    sigma_ms, kind, init, seed = float(parts[0]), parts[1], parts[2], int(parts[3])
    updates = int(parts[4]) if len(parts) > 4 else 400
    tuned = len(parts) > 5
    lr = float(parts[5]) if tuned else LR
    rollout = int(parts[6]) if tuned else ROLLOUT
    minibatch = int(parts[7]) if tuned else 256
    recipe = "tuned" if tuned else "base"
    sigma = sigma_ms / 1000
    out_dir = L.OUT / "ppo_runs"
    out_dir.mkdir(exist_ok=True)
    tag = f"s{sigma_ms:g}_{kind}_{init}_seed{seed}" + (f"_tuned_lr{lr:g}_r{rollout}_mb{minibatch}" if tuned else "")
    path = out_dir / f"{tag}.json"
    if path.exists():
        L.log(f"skip {tag} (exists)")
        return
    d = data()
    tau, st, sv, _ = L.select_rule(d["train"], d["val"], sigma)
    init_wb, schmitt = None, None
    if init == "warm":  # oracle_train --init-confidence
        w0 = np.zeros(L.FEAT_DIM)
        w0[1] = 12.0
        init_wb = (w0, -3.0 * math.log(tau))
    elif init == "warmhys":  # best h = 1 hysteresis (Schmitt trigger) rule, exactly representable
        s_tau, s_dd, s_du, s_tr, s_va = L.select_schmitt(d["train"], d["val"], sigma)
        schmitt = {"tau": s_tau, "dd": s_dd, "du": s_du, "train": s_tr, "val": s_va}
        init_wb = L.schmitt_linear(s_tau, s_dd, s_du)
    elif init == "warmfix":  # best fixed depth (two-stage selected), exactly representable
        ft = L.rel_score(d["train"], L.simulate(d["train"], L.decide_fixed(range(6)), 6, sigma)["decode"])
        fv = L.rel_score(d["val"], L.simulate(d["val"], L.decide_fixed(range(6)), 6, sigma)["decode"])
        init_wb = L.fixed_linear(L.select_two_stage(ft, fv) + 1)
    elif init != "cold":
        raise ValueError(init)
    Vs = []
    for ep in d["train_eps"]:
        V, _, V0, _ = L.dp_values(ep.next_roots, ep.cycle_times, sigma)
        Vs.append((V, V0))
    torch.set_num_threads(1)
    t0 = time.time()
    best, logs = train_one(d["train_eps"], Vs, d["val"], kind, init, seed, updates, sigma, init_wb, path,
                           lr=lr, rollout=rollout, minibatch=minibatch)
    res = {"sigma_ms": sigma_ms, "kind": kind, "init": init, "seed": seed, "updates": updates, "recipe": recipe,
           "rollout_decisions": rollout, "lr": lr, "minibatch": minibatch, "val_every": VAL_EVERY, "gamma": 1.0,
           "gae_lambda": 0.9,
           "warm_tau": tau if init == "warm" else None, "warm_schmitt": schmitt,
           "init_policy": None if init_wb is None else {"weights": list(map(float, init_wb[0])), "bias": float(init_wb[1])},
           "rule_tau_selected": tau, "rule_train": st, "rule_val": sv,
           "best": best, "log": logs, "seconds": time.time() - t0}
    L.jdump(res, path)
    L.log(f"done {tag}: best val {best['validation_vs_fixed20']:.4f} @ {best['update']} (rule val {sv:.4f}) "
          f"in {time.time() - t0:.0f}s")


def main():
    for spec in sys.argv[1:]:
        run(spec)


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
