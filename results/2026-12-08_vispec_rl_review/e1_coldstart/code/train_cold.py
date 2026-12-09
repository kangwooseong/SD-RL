"""E1: cold-start trace PPO for the per-cycle depth controller, with checkpoint export.

Adapted from evidence/c2_coldstart/cold_probe.py.
`train_one_ckpt` is a line-by-line copy of vispec.rl.oracle_train.train_one. It adds only
`checkpoints[update] = policy` at each validation step, which consumes no randomness, so a
(kind, seed) trajectory is identical to train_one's.

Usage (from /ceph_data/jsh030809/SD-RL, CPU only):
  CUDA_VISIBLE_DEVICES= python <this file> --kind oracle --seed 0 --updates 300 --val-every 10 --out <json>
"""
import argparse
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path("/ceph_data/jsh030809/SD-RL")
sys.path.insert(0, str(ROOT))


def train_one_ckpt(episodes, validation, kind, seed, args, initial_threshold=None):
    import numpy as np
    import torch
    from vispec.rl import oracle_train as ot
    from vispec.rl.controller import DraftController, RLConfig
    from vispec.rl.ppo import PPOTrainer

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    cfg = RLConfig(hidden_size=1, min_depth=1, max_depth=ot.MAX_DEPTH, size_choices=[ot.CANDIDATE_BUDGET],
                   use_visual=False, hist_len=0, vis_dim=1, pi_hidden=[], gamma=1.0, gae_lambda=0.9)
    ctrl = DraftController(cfg, "cpu")
    net = ot.LinearDepth()
    if initial_threshold is not None:
        with torch.no_grad():
            net.actor.weight.zero_()
            net.actor.weight[0, 1] = 12.0
            net.actor.bias.fill_(-3.0 * math.log(initial_threshold))
    ctrl.depth_net = net
    ctrl.set_modes("policy", "fixed", True, False)
    trainer = PPOTrainer(ctrl, lr=args.lr, epochs=4, minibatch=256)
    reference = sum(ep.n_out for ep in episodes) / sum(ep.fixed20[0] - ep.prefix for ep in episodes)
    init_policy = net.export()
    best = None
    logs = []
    checkpoints = {}
    total_cycles = 0
    for update in range(1, args.updates + 1):
        weights = net.actor.weight[0].detach().numpy()
        bias = net.actor.bias.detach().item()
        value_weights = net.critic.weight[0].detach().numpy()
        value_bias = net.critic.bias.detach().item()
        tokens, seconds, cycles, reward_total = 0, 0., 0, 0.
        while trainer.num_ready() < args.rollout:
            episode = episodes[rng.integers(len(episodes))]
            logits = episode.features @ weights + bias
            values = episode.features @ value_weights + value_bias
            t, s, c, reward = ot.collect_episode(episode, logits, values, rng, ctrl, kind, reference)
            tokens += t
            seconds += s
            cycles += c
            reward_total += reward
        stats = trainer.update()
        total_cycles += cycles
        entry = {"update": update, "cycles": total_cycles, "reward_per_cycle": reward_total / cycles,
                 "rate_ref": reference, **stats}
        if kind == "gain":
            reference = 0.5 * (reference + tokens / seconds)
        if update == 1 or update % args.val_every == 0 or update == args.updates:
            policy = net.export()
            score = ot.relative_speed(validation, lambda episode: ot.policy_actions(episode, policy))
            entry["validation_vs_fixed20"] = score
            checkpoints[update] = {"policy": policy, "validation_vs_fixed20": score, "cycles": total_cycles}
            if best is None or score > best["validation_vs_fixed20"]:
                best = {"policy": policy, "seed": seed, "update": update, "cycles": total_cycles,
                        "validation_vs_fixed20": score}
        logs.append(entry)
    print(f"[oracle-train] {kind} seed={seed} cycles={total_cycles} "
          f"best validation/fixed20={best['validation_vs_fixed20']:.4f} (update {best['update']})", flush=True)
    return best, logs, checkpoints, init_policy


def main():
    import numpy as np
    import torch
    torch.set_num_threads(1)
    from vispec.rl import oracle_train as ot

    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=("oracle", "gain"), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--updates", type=int, default=300)
    ap.add_argument("--val-every", type=int, default=10)
    ap.add_argument("--rollout", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.time()
    split_bytes = (ROOT / "results/2026-11-25_oracle_rl/splits.json").read_bytes()
    split = json.loads(split_bytes)["datasets"]
    data = ot.load_episodes(ROOT / "vispec_data/motivation/main", split)
    t1 = time.time()
    episodes = [ep for d in data["train"].values() for ep in d]
    val = data["val"]
    rule = {str(tau): ot.relative_speed(val, lambda ep, tau=tau: ot.confidence_actions(ep, tau))
            for tau in ot.CONFIDENCE_THRESHOLDS}
    print(f"load {t1 - t0:.1f}s; val rule by tau {json.dumps({k: round(v, 4) for k, v in rule.items()})}",
          flush=True)

    t2 = time.time()
    best, logs, checkpoints, init_policy = train_one_ckpt(episodes, val, args.kind, args.seed, args, None)
    t3 = time.time()
    for e in logs:
        if "validation_vs_fixed20" in e:
            print(f"u{e['update']:03d} cyc={e['cycles']} rpc={e['reward_per_cycle']:.3f} "
                  f"ent={e['depth/entropy']:.3f} val={e['validation_vs_fixed20']:.4f} "
                  f"dist={e.get('depth/action_dist')}", flush=True)
    print(f"train {t3 - t2:.1f}s for {args.updates} updates ({(t3 - t2) / args.updates:.3f}s/update)", flush=True)
    out = {
        "kind": args.kind, "seed": args.seed,
        "config": {"updates": args.updates, "val_every": args.val_every, "rollout_decisions": args.rollout,
                   "lr": args.lr, "ppo": {"epochs": 4, "minibatch": 256, "clip": 0.2, "vf_coef": 0.5,
                                          "ent_coef": 0.01, "max_grad_norm": 0.5},
                   "gamma": 1.0, "gae_lambda": 0.9, "init": "pytorch_default_linear_init (no --init-confidence)",
                   "torch_threads": 1},
        "env": {"OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "torch": torch.__version__, "numpy": np.__version__, "python": platform.python_version(),
                "host": platform.node()},
        "splits_sha256": __import__("hashlib").sha256(split_bytes).hexdigest(),
        "n_train_episodes": len(episodes), "n_val_prompts": {k: len(v) for k, v in val.items()},
        "val_rule_by_tau": rule,
        "init_policy": init_policy,
        "best": best,
        "checkpoints": {str(k): v for k, v in checkpoints.items()},
        "logs": logs,
        "timing_s": {"load": t1 - t0, "train": t3 - t2},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(out))
    tmp.replace(args.out)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
