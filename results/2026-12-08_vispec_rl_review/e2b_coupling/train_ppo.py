"""E2b step 3: PPO (gamma = 1 per request) on coupled trace rollouts; the state includes the carry-over.

Usage: train_ppo.py <variant> <kappa> <lam> <kind: oracle|gain> <init: warm|cold> <seed> <updates> <out.json>
Reuses the 11-25 machinery (vispec.rl.controller.DraftController GAE, vispec.rl.ppo.PPOTrainer, linear
stop/continue policy, rollout 1024 decisions, lr 0.005, gae_lambda 0.9). Observation = the 5 causal
trace features of oracle_policy.depth_features + 2 carry-over features (coupling.state_feats).
Checkpoints are selected on the 11-25 validation split only.
"""
import json
import math
import sys
import time

import numpy as np

sys.path.insert(0, "/ceph_data/jsh030809/SD-RL")
sys.path.insert(0, "/ceph_data/jsh030809/SD-RL/results/2026-12-08_vispec_rl_review/e2b_coupling")

N_FEAT = 7


def make_net():
    import torch
    from torch import nn

    class LinearDepth7(nn.Module):
        def __init__(self):
            super().__init__()
            self.actor = nn.Linear(N_FEAT, 1)
            self.critic = nn.Linear(N_FEAT, 1)

        def forward(self, features):
            logit = self.actor(features)
            return torch.cat((torch.zeros_like(logit), logit), dim=-1), self.critic(features).squeeze(-1)

        def export(self):
            return {"weights": self.actor.weight[0].detach().tolist(), "bias": self.actor.bias.detach().item()}

    return LinearDepth7()


def val_score(eps, cp, policy, ref_speed, dsid):
    import coupling as C
    walls = np.array([C.rollout_tables(ce, cp, C.linear_table(ce, cp, policy)[None])[0][0] for ce in eps])
    n = np.array([ce.n_out for ce in eps], dtype=np.float64)
    return C.pooled_ratio(n / walls, ref_speed, dsid)


def select_plain_tau(eps, cp, ref_speed, dsid):
    import coupling as C
    n = np.array([ce.n_out for ce in eps], dtype=np.float64)
    walls = np.stack([C.rollout_tables(ce, cp, C.rule_tables(ce, cp, C.FINE_TAUS))[0] for ce in eps])  # [E, R]
    scores = [C.pooled_ratio(n / walls[:, j], ref_speed, dsid) for j in range(walls.shape[1])]
    j = int(np.argmax(scores))
    return C.FINE_TAUS[j], scores[j]


def collect_episode(ce, cp, pre, w, b, vw, vb, rng, ctrl, kind, ref_rate, V):
    import torch
    import coupling as C
    base, g_next, unit, hidden, sf = pre
    p, g = 0, 0
    cycle = 0
    records = []
    tokens = 0
    seconds = 0.0
    reward_total = 0.0
    while True:
        depth = 0
        while depth < 5:
            f = np.concatenate([ce.features[p, depth], sf[g, depth]])
            logit = float(f @ w + b)
            prob = 1 / (1 + math.exp(-logit)) if logit >= 0 else math.exp(logit) / (1 + math.exp(logit))
            prob = min(max(prob, 1e-12), 1 - 1e-12)
            action = int(rng.random() < prob)
            logp = math.log(prob if action else 1 - prob)
            records.append([f, action, logp, float(f @ vw + vb), 0.0, cycle])
            if not action:
                break
            depth += 1
        a = depth
        X = unit * g
        c = base[p, a] + (max(0.0, X - ce.draft_dur[a]) if hidden else X)
        inc = int(g_next[p, a])
        gn = int(C.next_state(cp, g, inc))
        term = bool(ce.terminal[p, a])
        if term:
            c += float(C.terminal_pay(cp, unit, inc))
        generated = min(int(ce.acc[p, a]) + 1, ce.n_out - p)
        if kind == "oracle":
            v_next = 0.0 if term else V[ce.next_roots[p, a], gn]
            reward = 100 * (V[p, g] - c - v_next)
        else:
            reward = 0.25 * (generated - ref_rate * c)
        records[-1][4] = reward
        reward_total += reward
        tokens += generated
        seconds += c
        cycle += 1
        if term:
            break
        p, g = int(ce.next_roots[p, a]), gn
    if kind == "oracle" and not math.isclose(reward_total / 100, V[0, 0] - seconds, rel_tol=0, abs_tol=1e-7):
        raise ArithmeticError("oracle reward did not telescope")
    obs = torch.from_numpy(np.array([r[0] for r in records], dtype=np.float32))
    logps = torch.tensor([r[2] for r in records], dtype=torch.float32)
    est = torch.tensor([r[3] for r in records], dtype=torch.float32)
    ctrl._ep["depth"] = [[obs[i], r[1], logps[i], est[i], r[4], r[5]] for i, r in enumerate(records)]
    ctrl.finish_episode()
    return tokens, seconds, cycle, reward_total


def main():
    import torch
    import coupling as C
    from vispec.rl.controller import DraftController, RLConfig
    from vispec.rl.ppo import PPOTrainer
    variant, kappa, lam, kind, init, seed, updates, out_path = sys.argv[1:9]
    kappa, lam, seed, updates = float(kappa), float(lam), int(seed), int(updates)
    torch.set_num_threads(1)
    t0 = time.time()
    cp = C.Coupling(variant, kappa, lam)
    sets = C.load_split_sets(("train", "val"))
    train, val = sets["train"], sets["val"]
    dsid_val = np.array([ce.ds for ce in val])
    n_val = np.array([ce.n_out for ce in val], dtype=np.float64)
    ref_val = n_val / np.array([C.rollout_tables(ce, cp, C.fixed_table(ce, 2, cp)[None])[0][0] for ce in val])
    tau, tau_score = select_plain_tau(val, cp, ref_val, dsid_val)
    pre = {}
    Vs = {}
    fixed_dec = 0.0
    for i, ce in enumerate(train):
        base, g_next, unit, hidden = ce.pieces(cp)
        pre[i] = (base, g_next, unit, hidden, C.state_feats(ce, cp))
        if kind == "oracle":
            Vs[i] = C.dp(ce, cp)[0]
        fixed_dec += C.rollout_tables(ce, cp, C.fixed_table(ce, 2, cp)[None])[0][0] - ce.prefix
    reference = sum(ce.n_out for ce in train) / fixed_dec
    print(f"[ppo {cp.key()} {kind} {init} s{seed}] loaded in {time.time()-t0:.1f}s; val plain rule tau={tau} "
          f"score={tau_score:.4f}", flush=True)

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    cfg = RLConfig(hidden_size=1, min_depth=1, max_depth=C.N_ACT, size_choices=[20], use_visual=False, hist_len=0,
                   vis_dim=1, pi_hidden=[], gamma=1.0, gae_lambda=0.9)
    ctrl = DraftController(cfg, "cpu")
    net = make_net()
    if init == "warm":
        with torch.no_grad():
            net.actor.weight.zero_()
            net.actor.weight[0, 1] = 12.0
            net.actor.bias.fill_(-3.0 * math.log(tau))  # tau = 1 -> bias 0: deterministic depth 1, still stochastic
    ctrl.depth_net = net
    ctrl.set_modes("policy", "fixed", True, False)
    trainer = PPOTrainer(ctrl, lr=0.005, epochs=4, minibatch=256)
    best, logs, total_cycles = None, [], 0
    for update in range(0, updates + 1):
        if update > 0:
            w = net.actor.weight[0].detach().numpy().astype(np.float64)
            b = float(net.actor.bias.detach().item())
            vw = net.critic.weight[0].detach().numpy().astype(np.float64)
            vb = float(net.critic.bias.detach().item())
            tokens, seconds, cycles, reward_total = 0, 0.0, 0, 0.0
            while trainer.num_ready() < 1024:
                i = int(rng.integers(len(train)))
                t, s, c, r = collect_episode(train[i], cp, pre[i], w, b, vw, vb, rng, ctrl, kind, reference, Vs.get(i))
                tokens += t
                seconds += s
                cycles += c
                reward_total += r
            stats = trainer.update()
            total_cycles += cycles
            entry = {"update": update, "cycles": total_cycles, "reward_per_cycle": reward_total / cycles,
                     "entropy": stats.get("depth/entropy"), "action_dist": stats.get("depth/action_dist")}
            if kind == "gain":
                reference = 0.5 * (reference + tokens / seconds)
        else:
            entry = {"update": 0, "cycles": 0}
        if update % 10 == 0 or update == updates:
            policy = net.export()
            score = val_score(val, cp, policy, ref_val, dsid_val)
            entry["validation_vs_fixed20"] = score
            if best is None or score > best["validation_vs_fixed20"]:
                best = {"policy": policy, "seed": seed, "update": update, "cycles": total_cycles,
                        "validation_vs_fixed20": score}
            if update % 50 == 0 or update == updates:
                print(f"  u{update:03d} val={score:.4f} best={best['validation_vs_fixed20']:.4f}@{best['update']} "
                      f"ent={entry.get('entropy')} ({time.time()-t0:.0f}s)", flush=True)
        logs.append(entry)
    out = {"coupling": cp.__dict__, "kind": kind, "init": init, "seed": seed, "updates": updates,
           "plain_rule_tau_val": tau, "plain_rule_val_score": tau_score, "best": best, "logs": logs,
           "seconds": time.time() - t0}
    with open(out_path, "w") as f:
        json.dump(out, f)
    print(f"[ppo {cp.key()} {kind} {init} s{seed}] best val {best['validation_vs_fixed20']:.4f} at update {best['update']} "
          f"(plain rule {tau_score:.4f}); {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
