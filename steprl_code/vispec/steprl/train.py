"""PPO training of the step-acceptance policy.

  python -m vispec.steprl.train --datasets chartqa --train-num 2000 --val-num 100 \
      --lam 0.3 --updates 60 --episodes 64 --seed 0 --save-dir rl_ckpt/steprl/lam0.3_s0

One question is one episode. The reward comes once, at the end:

  r = correct - lam * (episode time / L-only time of the same question) - L-only correct

The last term is a per-question baseline (it does not depend on the policy), so it only
reduces variance. Every decision of the episode gets that return (no discounting).

The L-only reference (correctness and time per question) is computed once and cached in
--ref-cache, so several seeds / lambdas can share it. The policy starts as the
fixed-threshold baseline ("always CHECK") and is selected on the validation questions by
accuracy - lam * time ratio.
"""

import argparse
import json
import os
import random

import torch

from . import cost as cost_lib
from .data import drop_overlap, load_items
from .deciders import PolicyDecider
from .policy import ActorCritic, load_policy, ppo_update, save_policy
from .run import add_model_args, episode_cfg, load_models
from .runner import ACTION_NAMES, FEAT_NAMES, N_POLICY_ACTIONS, run_episode, run_single


class Reference:
    """L-only result per question, cached on disk."""

    def __init__(self, path, L, cfg):
        self.path, self.L, self.cfg = path, L, cfg
        self.data = {}
        if os.path.exists(path):
            for line in open(path):
                if line.strip():
                    r = json.loads(line)
                    self.data[r["id"]] = r

    def get(self, item):
        if item.id not in self.data:
            rec = run_single(self.L, item, self.cfg, "l_only")
            row = {"id": item.id, "correct": rec["correct"], "wall": rec["wall"], "calls": rec["calls"]}
            with open(self.path, "a") as f:
                f.write(json.dumps(row) + "\n")
            self.data[item.id] = row
        return self.data[item.id]


def main():
    p = argparse.ArgumentParser()
    add_model_args(p)
    p.add_argument("--datasets", default="chartqa")
    p.add_argument("--train-num", type=int, default=2000, help="training questions per dataset")
    p.add_argument("--val-datasets", default=None, help="default: same as --datasets")
    p.add_argument("--val-num", type=int, default=100, help="validation questions per dataset (0 = off)")
    p.add_argument("--val-every", type=int, default=5)
    p.add_argument("--lam", type=float, default=0.3, help="weight of time in the reward")
    p.add_argument("--updates", type=int, default=60)
    p.add_argument("--episodes", type=int, default=64, help="episodes per PPO update")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--hidden", type=int, nargs="+", default=[64, 64])
    p.add_argument("--init-p-check", type=float, default=0.9, help="0 = random initialisation")
    p.add_argument("--no-baseline", action="store_true", help="ablation: drop the L-only baseline term")
    p.add_argument("--cost-model", default=None, help="cost.json; use predicted instead of measured time")
    p.add_argument("--resume", default=None)
    p.add_argument("--ref-cache", default=None, help="default: <save-dir>/ref_l_only.jsonl")
    p.add_argument("--save-dir", required=True)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    with open(os.path.join(args.save_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    val_items = load_items(args.val_datasets or args.datasets, "val", args.val_num) if args.val_num else []
    train_items = load_items(args.datasets, "train", args.train_num)
    if val_items:
        n0 = len(train_items)
        train_items = drop_overlap(train_items, val_items)
        print(f"train questions: {len(train_items)} ({n0 - len(train_items)} dropped: image also in val)")

    S, L = load_models(args)
    cfg = episode_cfg(args)
    ref = Reference(args.ref_cache or os.path.join(args.save_dir, "ref_l_only.jsonl"), L, cfg)
    cost = json.load(open(args.cost_model)) if args.cost_model else None

    def seconds(wall, calls):
        return cost_lib.predict(cost, calls) if cost else wall

    if args.resume:
        net, _ = load_policy(args.resume)
    else:
        net = ActorCritic(hidden=tuple(args.hidden))
        if args.init_p_check > 0:
            net.init_as_fixed_threshold(args.init_p_check)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    extra = {"tau": args.tau, "lam": args.lam, "feat_names": list(FEAT_NAMES)}

    def episode(item, greedy):
        r = ref.get(item)
        dec = PolicyDecider(net, args.tau, greedy=greedy)
        rec = run_episode(S, L, item, dec, cfg)
        ratio = seconds(rec["wall"], rec["calls"]) / max(seconds(r["wall"], r["calls"]), 1e-6)
        reward = float(rec["correct"]) - args.lam * ratio
        if not args.no_baseline:
            reward -= float(r["correct"])
        return rec, dec.traj, reward, ratio, r

    def validate():
        if not val_items:
            return {}
        acc = l_acc = ratio = 0.0
        for item in val_items:
            rec, _, _, rt, r = episode(item, greedy=True)
            acc += rec["correct"]
            l_acc += r["correct"]
            ratio += rt
        n = len(val_items)
        return {"val_acc": acc / n, "val_l_acc": l_acc / n, "val_time_ratio": ratio / n,
                "val_objective": acc / n - args.lam * ratio / n}

    run_single(S, train_items[0], cfg, "warmup")
    run_single(L, train_items[0], cfg, "warmup")

    log = open(os.path.join(args.save_dir, "train_log.jsonl"), "a")
    order, pos, best = [], 0, float("-inf")
    for upd in range(1, args.updates + 1):
        obs, act, logp, val, ret = [], [], [], [], []
        stats = {"reward": 0.0, "acc": 0.0, "l_acc": 0.0, "time_ratio": 0.0}
        counts = [0] * N_POLICY_ACTIONS
        for _ in range(args.episodes):
            if pos >= len(order):
                order, pos = random.sample(range(len(train_items)), len(train_items)), 0
            item = train_items[order[pos]]
            pos += 1
            rec, traj, reward, ratio, r = episode(item, greedy=False)
            stats["reward"] += reward
            stats["acc"] += rec["correct"]
            stats["l_acc"] += r["correct"]
            stats["time_ratio"] += ratio
            for feat, a, lp, v in traj:
                obs.append(feat)
                act.append(a)
                logp.append(lp)
                val.append(v)
                ret.append(reward)
                counts[a] += 1
        row = {"update": upd, **{k: v / args.episodes for k, v in stats.items()}}
        if len(obs) >= 8:
            obs_t = torch.tensor(obs, dtype=torch.float32)
            ret_t = torch.tensor(ret, dtype=torch.float32)
            out = ppo_update(
                net, opt, obs_t, torch.tensor(act, dtype=torch.long),
                torch.tensor(logp, dtype=torch.float32), ret_t - torch.tensor(val, dtype=torch.float32), ret_t,
                ent_coef=args.ent_coef,
            )
            row.update(entropy=out["entropy"], v_loss=out["v_loss"], decisions=out["n"])
        total = max(sum(counts), 1)
        row["action_dist"] = {ACTION_NAMES[i]: round(c / total, 3) for i, c in enumerate(counts)}

        save_policy(net, os.path.join(args.save_dir, "policy_last.pt"), **extra)
        if val_items and (upd % args.val_every == 0 or upd == args.updates):
            row.update(validate())
            if row["val_objective"] > best:
                best = row["val_objective"]
                save_policy(net, os.path.join(args.save_dir, "policy_best.pt"), **extra)
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(json.dumps(row), flush=True)
    log.close()


if __name__ == "__main__":
    main()
