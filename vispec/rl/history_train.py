"""Train matched joint threshold-and-budget policies on causal trace rollouts."""

import argparse
from collections import deque
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..motivation.headroom import fit_cost
from ..motivation.simulate import Budgets, accept_table, load_trace, prefix_base, rollout, rollout_time
from ..motivation.store import read_jsonl, write_json
from .controller import DraftController, RLConfig
from .history_policy import ACTIONS, FEATURE_DIM, HISTORY_LEN, LOG_THRESHOLDS, MAX_DEPTH, cycle_features
from .oracle_train import action_costs, oracle_values
from .ppo import PPOTrainer


ARM_DISCOUNTS = {"myopic": 0.0, "sequential": 1.0, "oracle": 1.0}
INITIAL_ADVANTAGE = 0.65


class CycleActorCritic(nn.Module):
    def __init__(self, fixed_action):
        super().__init__()
        self.actor = nn.Linear(FEATURE_DIM, len(ACTIONS))
        self.critic = nn.Linear(FEATURE_DIM, 1)
        with torch.no_grad():
            self.actor.weight.zero_()
            self.actor.bias.zero_()
            self.actor.bias[fixed_action] = INITIAL_ADVANTAGE

    def forward(self, observation):
        return self.actor(observation), self.critic(observation).squeeze(-1)

    def export(self):
        return {"weight": self.actor.weight.detach().tolist(), "bias": self.actor.bias.detach().tolist()}


@dataclass
class Episode:
    prompt_len: int
    n_img: int
    n_out: int
    prefix: float
    default_wall: float
    depths: np.ndarray
    committed: np.ndarray
    next_roots: np.ndarray
    cycle_times: np.ndarray
    best_actions: np.ndarray
    oracle_values: np.ndarray


@dataclass
class Replay:
    decode_time: float
    counts: np.ndarray
    depth_sum: int
    reward_total: float = 0.0

    @property
    def cycles(self):
        return int(self.counts.sum())


def load_episode(path, info, cost, learned_prefix, fallback):
    trace = load_trace(path, info)
    prefix = max(0.0, learned_prefix.get(trace.sample_id, fallback(trace.prompt_len)))
    sizes = sorted({size for _, size in ACTIONS})
    budgets = Budgets.grid(range(1, MAX_DEPTH + 1), sizes, trace.top_k)
    roots, times, accepted = action_costs(trace, budgets, cost)

    # At depth d the gate sees the best cumulative score of that level. A threshold
    # determines the first level at which to stop; precomputing those stops just makes
    # trace replay faster and leaves the policy observation independent of the tree.
    scores = trace.frontier[:len(roots), 1:MAX_DEPTH]
    thresholds = np.asarray(LOG_THRESHOLDS)
    below = scores[:, :, None] < thresholds[None, None, :]
    depths = np.where(below.any(axis=1), below.argmax(axis=1) + 1, MAX_DEPTH)
    size_offset = np.array([sizes.index(size) for _, size in ACTIONS])
    indices = (depths - 1) * len(sizes) + size_offset[None, :]
    rows = np.arange(len(roots))[:, None]
    roots, times, accepted = roots[rows, indices], times[rows, indices], accepted[rows, indices]
    values, actions = oracle_values(roots, times)

    default = Budgets.from_pairs([(3, 30)], trace.top_k)
    fixed_run = rollout(trace, accept_table(trace, default), np.zeros(trace.n_trees, dtype=int))
    default_wall = rollout_time(trace, fixed_run, default, cost, prefix)
    return Episode(trace.prompt_len, trace.n_img, trace.last_position + 1, prefix, default_wall, depths,
                   accepted + 1, roots, times, actions, values)


def load_data(run_root, splits):
    data = {split: {} for split in ("train", "val", "test")}
    for dataset, split in splits.items():
        folder = run_root / dataset
        index = {str(row["sample_id"]): row for path in sorted((folder / "trace").glob("index*.jsonl"))
                 for row in read_jsonl(str(path))}
        ids = [str(sid) for name in data for sid in split[name]]
        if len(set(ids)) != len(ids) or not set(ids).issubset(index):
            raise ValueError(f"Split contains duplicate or missing trace IDs for {dataset}")
        train_ids = set(map(str, split["train"]))
        profile = [row for row in read_jsonl(str(folder / "cycles.jsonl")) if str(row["sample_id"]) in train_ids]
        cost = fit_cost(profile)
        measured_prefix, fallback = prefix_base(profile, cost)
        for name in data:
            ids = list(map(str, split[name]))
            if not ids:
                raise ValueError(f"Empty {name} split for {dataset}")
            data[name][dataset] = [load_episode(folder / "trace" / index[sid]["file"], index[sid], cost,
                                                measured_prefix, fallback) for sid in ids]
        counts = ", ".join(f"{name}={len(data[name][dataset])}" for name in data)
        print(f"[history-train] {dataset} {counts}", flush=True)
    return data


def replay(episode, select, reward_kind=None, reference_rate=None, trainer=None):
    history = deque(maxlen=HISTORY_LEN)
    counts = np.zeros(len(ACTIONS), dtype=np.int64)
    pos = 0
    decode_time = 0.0
    depth_sum = 0
    reward_total = 0.0
    trajectory = []
    while pos < episode.n_out:
        state = cycle_features(episode.prompt_len + pos, episode.n_img, pos, tuple(history))
        action, logp, value = select(state, pos)
        depth = int(episode.depths[pos, action])
        next_pos = int(episode.next_roots[pos, action])
        duration = float(episode.cycle_times[pos, action])
        committed = int(episode.committed[pos, action])
        if trainer is not None:
            if reward_kind == "oracle":
                reward = 100 * (episode.oracle_values[pos] - duration - episode.oracle_values[next_pos])
            else:
                credited = min(committed, episode.n_out - pos)
                reward = 0.25 * (credited - reference_rate * duration)
            trajectory.append((state, action, logp, value, reward))
            reward_total += reward
        history.append((depth, ACTIONS[action][1], committed))
        counts[action] += 1
        pos = next_pos
        decode_time += duration
        depth_sum += depth

    if trainer is not None:
        if reward_kind == "oracle" and not math.isclose(reward_total / 100,
                                                        episode.oracle_values[0] - decode_time, abs_tol=1e-9):
            raise ArithmeticError("Oracle rewards do not sum to negative episode regret")
        states = torch.tensor([step[0] for step in trajectory], dtype=torch.float32)
        logps = torch.tensor([step[2] for step in trajectory], dtype=torch.float32)
        values = torch.tensor([step[3] for step in trajectory], dtype=torch.float32)
        trainer.ctrl._ep["depth"] = [[states[i], step[1], logps[i], values[i], step[4], i]
                                     for i, step in enumerate(trajectory)]
        trainer.ctrl.finish_episode()
    return Replay(decode_time, counts, depth_sum, reward_total)


def fixed_replay(episode, actions):
    """Replay a per-position precomputed selector without constructing observations."""
    pos = 0
    counts = np.zeros(len(ACTIONS), dtype=np.int64)
    decode_time = 0.0
    depth_sum = 0
    while pos < episode.n_out:
        action = int(actions[pos])
        counts[action] += 1
        decode_time += episode.cycle_times[pos, action]
        depth_sum += int(episode.depths[pos, action])
        pos = int(episode.next_roots[pos, action])
    return Replay(float(decode_time), counts, depth_sum)


def fixed_pick(index):
    return lambda episode: fixed_replay(episode, np.full(episode.n_out, index))


def adaptive_pick(policy):
    weights = np.asarray(policy["weight"], dtype=np.float32)
    bias = np.asarray(policy["bias"], dtype=np.float32)

    def choose(state, _):
        logits = weights @ np.asarray(state, dtype=np.float32) + bias
        return int(np.argmax(logits)), None, None

    return lambda episode: replay(episode, choose)


def validation_score(data, run):
    ratios = []
    for episodes in data.values():
        rates = [ep.n_out / (ep.prefix + run(ep).decode_time) for ep in episodes]
        default = [ep.n_out / ep.default_wall for ep in episodes]
        ratios.append(np.mean(rates) / np.mean(default))
    return float(np.mean(ratios))


def train_one(episodes, validation, arm, seed, fixed_action, reference, args):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    config = RLConfig(hidden_size=1, min_depth=1, max_depth=MAX_DEPTH, size_choices=[ACTIONS[fixed_action][1]],
                      use_visual=False, hist_len=0, vis_dim=1, pi_hidden=[], gamma=ARM_DISCOUNTS[arm], gae_lambda=.9)
    controller = DraftController(config, "cpu")
    net = CycleActorCritic(fixed_action)
    controller.depth_net = net
    controller.set_modes("policy", "fixed", True, False)
    trainer = PPOTrainer(controller, lr=args.lr, epochs=4, minibatch=256)
    best = None
    logs = []
    cycles = 0
    for update in range(1, args.updates + 1):
        weights, bias = net.actor.weight.detach().numpy(), net.actor.bias.detach().numpy()
        value_weights, value_bias = net.critic.weight[0].detach().numpy(), net.critic.bias.detach().item()

        def sample(state, _):
            observation = np.asarray(state, dtype=np.float32)
            logits = weights @ observation + bias
            probs = np.exp(logits - logits.max(), dtype=np.float64)
            probs /= probs.sum()
            action = int(rng.choice(len(ACTIONS), p=probs))
            value = float(value_weights @ observation + value_bias)
            return action, math.log(probs[action]), value

        reward_sum = 0.0
        while trainer.num_ready() < args.rollout:
            ep = episodes[rng.integers(len(episodes))]
            rollout_stats = replay(ep, sample, arm, reference, trainer)
            reward_sum += rollout_stats.reward_total
        count = trainer.num_ready()
        cycles += count
        record = {"update": update, "cycles": cycles, "reward_per_cycle": reward_sum / count, **trainer.update()}
        if update == 1 or update % args.val_every == 0 or update == args.updates:
            policy = net.export()
            score = validation_score(validation, adaptive_pick(policy))
            record["validation_vs_default"] = score
            if best is None or score > best["validation_vs_default"]:
                best = {"seed": seed, "update": update, "cycles": cycles, "validation_vs_default": score,
                        "policy": policy}
        logs.append(record)
    print(f"[history-train] {arm} seed={seed} best validation/default={best['validation_vs_default']:.4f} "
          f"at {best['cycles']} cycles (update {best['update']})", flush=True)
    return best, logs


def compare(data, policies, fixed_action):
    pickers = {"fixed": fixed_pick(fixed_action), "clairvoyant": lambda ep: fixed_replay(ep, ep.best_actions)}
    pickers.update({arm: adaptive_pick(policy) for arm, policy in policies.items()})
    results = {}
    budgets = np.array([size for _, size in ACTIONS])
    for dataset, episodes in data.items():
        rate = float(np.mean([ep.n_out / ep.default_wall for ep in episodes]))
        default = {"mean_prompt_tok_s": rate, "mean_wall_s": float(np.mean([ep.default_wall for ep in episodes])),
                   "mean_depth": 3.0, "mean_budget": 30.0, "speedup_vs_default": 1.0}
        arms = {"default": default}
        for arm, picker in pickers.items():
            runs = [picker(ep) for ep in episodes]
            walls = [ep.prefix + run.decode_time for ep, run in zip(episodes, runs)]
            throughput = float(np.mean([ep.n_out / wall for ep, wall in zip(episodes, walls)]))
            counts = sum(run.counts for run in runs)
            cycles = int(counts.sum())
            arms[arm] = {"mean_prompt_tok_s": throughput, "mean_wall_s": float(np.mean(walls)),
                         "mean_depth": sum(run.depth_sum for run in runs) / cycles,
                         "mean_budget": float(counts @ budgets / cycles), "action_counts": counts.tolist(),
                         "cycles": cycles, "speedup_vs_default": throughput / rate}
        results[dataset] = {"prompts": len(episodes), "arms": arms}
    return results


def main():
    import setproctitle

    setproctitle.setproctitle("JSH")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=28)
    parser.add_argument("--rollout", type=int, default=1024)
    parser.add_argument("--val-every", type=int, default=4)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--lr", type=float, default=.012)
    args = parser.parse_args()
    seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
    if args.rollout < 8 or min(args.updates, args.val_every) < 1 or args.lr <= 0 or not seeds:
        parser.error("Require positive update, validation, and learning rate settings, rollout >= 8, and at least one seed")
    torch.set_num_threads(1)
    if FEATURE_DIM != len(cycle_features(32, 2, 0, ())):
        raise ValueError("FEATURE_DIM does not match history policy observations")
    split_bytes = args.splits.read_bytes()
    data = load_data(args.run_root, json.loads(split_bytes)["datasets"])
    train = [ep for episodes in data["train"].values() for ep in episodes]
    validation = data["val"]
    scores = [validation_score(validation, fixed_pick(index)) for index in range(len(ACTIONS))]
    fixed_action = int(np.argmax(scores))
    reference = sum(ep.n_out for ep in train) / sum(fixed_pick(fixed_action)(ep).decode_time for ep in train)
    print(f"[history-train] fixed action {fixed_action} {ACTIONS[fixed_action]}, train reference {reference:.2f} tok/s",
          flush=True)

    selected = {}
    history = {}
    for arm in ARM_DISCOUNTS:
        history[arm] = {}
        for seed in seeds:
            best, logs = train_one(train, validation, arm, seed, fixed_action, reference, args)
            history[arm][str(seed)] = {"best": best, "updates": logs}
        selected[arm] = max((trial["best"] for trial in history[arm].values()),
                            key=lambda trial: trial["validation_vs_default"])
    policies = {arm: result["policy"] for arm, result in selected.items()}
    protocol = {"version": 1, "actions": [list(pair) for pair in ACTIONS], "best_fixed_action": fixed_action,
                "policies": policies, "splits_sha256": hashlib.sha256(split_bytes).hexdigest()}
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(str(args.out / "policies.json"), protocol)
    validation_summary = compare(validation, policies, fixed_action)
    for arm, winner in selected.items():
        counts = np.sum([dataset["arms"][arm]["action_counts"] for dataset in validation_summary.values()], axis=0)
        winner["validation_action_counts"] = counts.tolist()
        winner["validation_nonfixed_share"] = float(1 - counts[fixed_action] / counts.sum())
        print(f"[history-train] {arm} validation uses non-fixed presets in "
              f"{winner['validation_nonfixed_share']:.1%} of cycles", flush=True)
    report = {"protocol": protocol, "selected": selected, "history": history, "fixed_validation_scores": scores,
              "validation": validation_summary,
              "test": compare(data["test"], policies, fixed_action),
              "training_setup": {"updates": args.updates, "rollout_cycles": args.rollout, "seeds": seeds,
                                 "learning_rate": args.lr, "gamma": ARM_DISCOUNTS, "gae_lambda": .9,
                                 "fixed_gain_reference_tok_s": reference, "oracle_reward_scale": 100.,
                                 "gain_reward_scale": .25, "warm_bias_advantage": INITIAL_ADVANTAGE,
                                 "cost_fit_split": "train", "history_cycles": HISTORY_LEN,
                                 "unused_terminal_tree": "same budget and depth as final verified tree"}}
    write_json(str(args.out / "summary.json"), report)
    print(f"[history-train] wrote {args.out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
