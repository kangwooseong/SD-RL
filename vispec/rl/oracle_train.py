"""Train depth PPO policies on trace rollouts with matched simulated rewards."""

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..motivation.headroom import fit_cost
from ..motivation.simulate import (Budgets, accept_table, level_bounds, load_trace,
                                   prefix_base, rollout, rollout_time)
from ..motivation.store import read_jsonl, write_json
from .controller import DraftController, RLConfig
from .oracle_policy import CANDIDATE_BUDGET, DEPTH_FEATURE_DIM, MAX_DEPTH, depth_features
from .ppo import PPOTrainer


DEFAULT_DEPTH = 3
CONFIDENCE_THRESHOLDS = (0.02, 0.05, 0.10, 0.20, 0.30, 0.50, 0.70)


class LinearDepth(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = nn.Linear(DEPTH_FEATURE_DIM, 1)
        self.critic = nn.Linear(DEPTH_FEATURE_DIM, 1)

    def forward(self, features):
        logit = self.actor(features)
        return torch.cat((torch.zeros_like(logit), logit), dim=-1), self.critic(features).squeeze(-1)

    def export(self):
        return {"weights": self.actor.weight[0].detach().tolist(), "bias": self.actor.bias.detach().item()}


@dataclass
class Episode:
    features: np.ndarray
    next_roots: np.ndarray
    cycle_times: np.ndarray
    n_accepted: np.ndarray
    optimal_actions: np.ndarray
    oracle_values: np.ndarray
    confidence: np.ndarray
    prefix: float
    n_out: int
    default: tuple
    fixed20: tuple


def action_costs(trace, budgets, cost):
    """Time and next root for each (root position, final depth) pair."""
    last = trace.last_position
    positions = np.arange(last + 1)[:, None]
    accepted = accept_table(trace, budgets)[:last + 1]
    next_roots = positions + accepted + 1
    terminal = next_roots > trace.limit
    if trace.eos_pos is not None:
        terminal |= positions + accepted >= trace.eos_pos
    next_roots = np.where(terminal, last + 1, next_roots)
    tree_time = cost.tree_part(budgets.depth, budgets.size)
    cycle_times = (tree_time[None, :] + cost.verify(budgets.size[None, :], trace.prompt_len + positions)
                   + cost.draft(0, 0, accepted + 1))
    # Match rollout_time's default estimate for the final, unused draft tree.
    cycle_times += terminal * tree_time[None, :]
    return next_roots, cycle_times, accepted


def oracle_values(next_roots, cycle_times):
    """Undiscounted cost-to-go with a zero value at the terminal state."""
    values = np.zeros(len(next_roots) + 1)
    actions = np.empty(len(next_roots), dtype=np.int64)
    for pos in range(len(next_roots) - 1, -1, -1):
        cost = cycle_times[pos] + values[next_roots[pos]]
        actions[pos] = np.argmin(cost)
        values[pos] = cost[actions[pos]]
    return values, actions


def trace_features(path, trace):
    bounds = level_bounds(trace.top_k, MAX_DEPTH)
    count = trace.last_position + 1
    features = np.empty((count, MAX_DEPTH - 1, DEPTH_FEATURE_DIM), dtype=np.float32)
    with np.load(path) as data:
        scores = data["node_scores"][:count]
    previous = [None] * count
    for depth in range(1, MAX_DEPTH):
        level = scores[:, bounds[depth - 1]:bounds[depth]]
        top = np.partition(level, -2, axis=1)[:, -2:]
        best = np.maximum(top[:, 0], top[:, 1])
        runner_up = np.minimum(top[:, 0], top[:, 1])
        for pos in range(count):
            prior = None if previous[pos] is None else float(previous[pos])
            features[pos, depth - 1] = depth_features(depth, float(best[pos]), float(runner_up[pos]),
                                                       prior, trace.prompt_len + pos)
        previous = best
    return features


def simulate(episode, actions):
    pos = 0
    cycles = 0
    depth_sum = 0
    wall = episode.prefix
    while pos < len(episode.next_roots):
        action = int(actions[pos])
        wall += episode.cycle_times[pos, action]
        depth_sum += action + 1
        cycles += 1
        pos = episode.next_roots[pos, action]
    return float(wall), depth_sum / cycles


def load_episode(path, info, cost, prefix_for):
    trace = load_trace(path, info)
    prefix = prefix_for(trace)
    budgets = Budgets.grid(range(1, MAX_DEPTH + 1), [CANDIDATE_BUDGET], trace.top_k)
    next_roots, cycle_times, accepted = action_costs(trace, budgets, cost)
    values, actions = oracle_values(next_roots, cycle_times)
    default_budget = Budgets.from_pairs([(DEFAULT_DEPTH, 30)], trace.top_k)
    default_rollout = rollout(trace, accept_table(trace, default_budget), np.zeros(trace.n_trees, dtype=int))
    default = (rollout_time(trace, default_rollout, default_budget, cost, prefix), DEFAULT_DEPTH)
    # Evaluate every arm on the same target continuation at the common token cap.
    ep = Episode(trace_features(path, trace), next_roots, cycle_times, accepted, actions, values,
                 trace.frontier[:len(next_roots), 1:MAX_DEPTH], prefix, trace.last_position + 1, default, ())
    ep.fixed20 = simulate(ep, np.full(len(next_roots), DEFAULT_DEPTH - 1))
    return ep


def load_episodes(run_root, split_spec):
    datasets = {name: {} for name in ("train", "val", "test")}
    for ds, splits in split_spec.items():
        folder = run_root / ds
        indices = {}
        for index in sorted((folder / "trace").glob("index*.jsonl")):
            indices.update({str(item["sample_id"]): item for item in read_jsonl(str(index))})
        ids = [str(sid) for split in datasets for sid in splits[split]]
        if len(ids) != len(set(ids)) or not set(ids).issubset(indices):
            raise ValueError(f"Duplicate or missing trace IDs for {ds}")
        train_ids = set(map(str, splits["train"]))
        profile = [row for row in read_jsonl(str(folder / "cycles.jsonl")) if str(row["sample_id"]) in train_ids]
        cost = fit_cost(profile)
        prefixes, fallback = prefix_base(profile, cost)
        for split, collection in datasets.items():
            collection[ds] = []
            for sid in map(str, splits[split]):
                info = indices[sid]
                collection[ds].append(load_episode(folder / "trace" / info["file"], info, cost,
                                                   lambda t: max(0.0, prefixes.get(t.sample_id, fallback(t.prompt_len)))))
            if not collection[ds]:
                raise ValueError(f"Empty {split} split for {ds}")
        counts = ", ".join(f"{split}={len(collection[ds])}" for split, collection in datasets.items())
        print(f"[oracle-train] {ds} {counts}", flush=True)
    return datasets


def choose_actions(continue_at_depth):
    stops = ~continue_at_depth
    return np.where(stops.any(axis=1), stops.argmax(axis=1), MAX_DEPTH - 1)


def confidence_actions(episode, threshold):
    return choose_actions(episode.confidence >= math.log(threshold))


def policy_actions(episode, policy):
    # Match the scalar decision and stop-on-tie rule used by live inference.
    logits = episode.features.astype(np.float64) @ np.asarray(policy["weights"]) + policy["bias"]
    return choose_actions(logits > 0)


def relative_speed(datasets, actions):
    gains = []
    for episodes in datasets.values():
        new = np.mean([ep.n_out / simulate(ep, actions(ep))[0] for ep in episodes])
        fixed = np.mean([ep.n_out / ep.fixed20[0] for ep in episodes])
        gains.append(new / fixed)
    return float(np.mean(gains))


def _probability(logit):
    if logit >= 0:
        return 1 / (1 + math.exp(-logit))
    odds = math.exp(logit)
    return odds / (1 + odds)


def collect_episode(episode, logits, values, rng, controller, reward_kind, reference_rate):
    pos = 0
    cycle = 0
    records = []
    tokens = 0
    time = 0.0
    first_value = episode.oracle_values[0]
    reward_total = 0.0
    while pos < len(episode.next_roots):
        depth = 0
        while depth < MAX_DEPTH - 1:
            prob = _probability(float(logits[pos, depth]))
            action = int(rng.random() < prob)
            logp = math.log(prob if action else 1 - prob)
            records.append([episode.features[pos, depth], action, logp, values[pos, depth], 0.0, cycle])
            if not action:
                break
            depth += 1
        next_pos = episode.next_roots[pos, depth]
        cycle_time = episode.cycle_times[pos, depth]
        generated = min(episode.n_accepted[pos, depth] + 1, episode.n_out - pos)
        if reward_kind == "oracle":
            # Positive unit scaling converts seconds to units of 10 ms.
            reward = 100 * (episode.oracle_values[pos] - cycle_time - episode.oracle_values[next_pos])
        else:
            reward = 0.25 * (generated - reference_rate * cycle_time)
        records[-1][4] = reward
        reward_total += reward
        pos = next_pos
        cycle += 1
        tokens += generated
        time += cycle_time
    if reward_kind == "oracle" and not math.isclose(reward_total / 100, first_value - time, abs_tol=1e-9):
        raise ArithmeticError("Oracle reward did not telescope to excess simulated generation time")
    observations = torch.from_numpy(np.array([r[0] for r in records]))
    logps = torch.tensor([r[2] for r in records], dtype=torch.float32)
    estimates = torch.tensor([r[3] for r in records], dtype=torch.float32)
    controller._ep["depth"] = [[observations[i], record[1], logps[i], estimates[i], record[4], record[5]]
                               for i, record in enumerate(records)]
    controller.finish_episode()
    return tokens, time, cycle, reward_total


def train_one(episodes, validation, kind, seed, args, initial_threshold=None):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    # Reuse the production trajectory/GAE and PPO update code, with only depth active.
    cfg = RLConfig(hidden_size=1, min_depth=1, max_depth=MAX_DEPTH, size_choices=[CANDIDATE_BUDGET],
                   use_visual=False, hist_len=0, vis_dim=1, pi_hidden=[], gamma=1.0, gae_lambda=0.9)
    ctrl = DraftController(cfg, "cpu")
    net = LinearDepth()
    if initial_threshold is not None:
        # A steep but stochastic logit centered on the validation confidence rule.
        # The second observation is the current best log-probability divided by four.
        with torch.no_grad():
            net.actor.weight.zero_()
            net.actor.weight[0, 1] = 12.0
            net.actor.bias.fill_(-3.0 * math.log(initial_threshold))
    ctrl.depth_net = net
    ctrl.set_modes("policy", "fixed", True, False)
    trainer = PPOTrainer(ctrl, lr=args.lr, epochs=4, minibatch=256)
    reference = sum(ep.n_out for ep in episodes) / sum(ep.fixed20[0] - ep.prefix for ep in episodes)
    best = None
    logs = []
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
            t, s, c, reward = collect_episode(episode, logits, values, rng, ctrl, kind, reference)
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
            score = relative_speed(validation, lambda episode: policy_actions(episode, policy))
            entry["validation_vs_fixed20"] = score
            if best is None or score > best["validation_vs_fixed20"]:
                best = {"policy": policy, "seed": seed, "update": update, "cycles": total_cycles,
                        "validation_vs_fixed20": score}
        logs.append(entry)
    print(f"[oracle-train] {kind} seed={seed} cycles={total_cycles} "
          f"best validation/fixed20={best['validation_vs_fixed20']:.4f} (update {best['update']})", flush=True)
    return best, logs


def compare(data, policies, threshold):
    all_metrics = {}
    for ds, episodes in data.items():
        rows = {}
        for ep in episodes:
            timings = {"default": ep.default, "fixed20": ep.fixed20,
                       "confidence": simulate(ep, confidence_actions(ep, threshold)),
                       "clairvoyant": simulate(ep, ep.optimal_actions)}
            for name, policy in policies.items():
                timings[name] = simulate(ep, policy_actions(ep, policy))
            for arm, (wall, depth) in timings.items():
                rows.setdefault(arm, []).append([ep.n_out / wall, wall, depth])
        baseline_speed = np.mean(rows["default"], axis=0)[0]
        arms = {}
        for arm, samples in rows.items():
            rate, wall, depth = [float(v) for v in np.mean(samples, axis=0)]
            arms[arm] = {"mean_prompt_tok_s": rate, "mean_wall_s": wall, "mean_prompt_depth": depth,
                         "speedup_vs_default": float(rate / baseline_speed)}
        all_metrics[ds] = {"prompts": len(episodes), "arms": arms}
    return all_metrics


def main():
    import setproctitle

    setproctitle.setproctitle("JSH")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=20)
    parser.add_argument("--rollout", type=int, default=1024, help="minimum depth decisions per PPO update")
    parser.add_argument("--val-every", type=int, default=4)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--init-confidence", action="store_true",
                        help="initialize both policies to the validation-selected confidence rule")
    args = parser.parse_args()
    seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
    if min(args.updates, args.rollout, args.val_every) < 1 or args.rollout < 8 or not seeds or args.lr <= 0:
        parser.error("training sizes and learning rate must be positive, with rollout >= 8 and at least one seed")
    torch.set_num_threads(1)
    splits = args.splits.read_bytes()
    data = load_episodes(args.run_root, json.loads(splits)["datasets"])
    episodes = [ep for dataset in data["train"].values() for ep in dataset]
    validation = data["val"]
    threshold = max(CONFIDENCE_THRESHOLDS,
                    key=lambda tau: relative_speed(validation, lambda ep: confidence_actions(ep, tau)))
    initial_threshold = threshold if args.init_confidence else None
    selected = {}
    history = {}
    for kind in ("oracle", "gain"):
        trials = []
        history[kind] = {}
        for seed in seeds:
            best, logs = train_one(episodes, validation, kind, seed, args, initial_threshold)
            trials.append(best)
            history[kind][str(seed)] = {"best": best, "updates": logs}
        selected[kind] = max(trials, key=lambda trial: trial["validation_vs_fixed20"])
    policies = {kind: result["policy"] for kind, result in selected.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    config = {"version": 1, "candidate_budget": CANDIDATE_BUDGET, "max_depth": MAX_DEPTH, "policies": policies,
              "confidence_threshold": threshold, "splits_sha256": hashlib.sha256(splits).hexdigest()}
    write_json(str(args.out / "policies.json"), config)
    report = {"protocol": config, "selected": selected, "history": history,
              "validation": compare(validation, policies, threshold), "test": compare(data["test"], policies, threshold),
              "training_setup": {"updates": args.updates, "rollout_decisions": args.rollout,
                                 "seeds": seeds, "lr": args.lr, "gamma": 1., "gae_lambda": .9,
                                 "confidence_initialization": initial_threshold,
                                 "oracle_reward_scale": 100., "gain_reward_scale": .25,
                                 "gain_reference": "fixed20 training decode rate, EMA 0.5 per rollout",
                                 "gain_credited_tokens": "committed tokens up to the common generation cap",
                                 "cost_fit_split": "train",
                                 "terminal_unused_tree": "same budget as last verified tree"}}
    write_json(str(args.out / "summary.json"), report)
    print(f"[oracle-train] wrote {args.out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
