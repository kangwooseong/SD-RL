"""Fit matched one-step and sequential action values from causal trace observations."""

import argparse
from collections import deque
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..motivation.headroom import fit_cost
from ..motivation.simulate import prefix_base
from ..motivation.store import read_jsonl, write_json
from .history_policy import ACTIONS, HISTORY_LEN
from .history_train import Episode, fixed_replay, load_episode
from .value_policy import ANCHOR_ACTION, FEATURE_DIM, select_action, value_features


ANCHOR = ANCHOR_ACTION
MARGINS_MS = (0.0, 0.15, 0.35, 0.7, 1.25, 2.0, 3.0, 5.0)
NEVER_SWITCH_MS = 1_000_000.0
BATCH_SIZE = 1024
TARGET_SCALE_MS = 10.0


@dataclass
class ValueEpisode(Episode):
    first_scores: np.ndarray
    anchor_value: np.ndarray


def anchor_values(next_roots, cycle_times):
    """Cost under the same causal confidence rule from any trace root."""
    values = np.zeros(len(next_roots) + 1, dtype=np.float64)
    for pos in range(len(next_roots) - 1, -1, -1):
        values[pos] = cycle_times[pos, ANCHOR] + values[next_roots[pos, ANCHOR]]
    return values


def load_value_episode(path, info, cost, prefixes, fallback):
    episode = load_episode(path, info, cost, prefixes, fallback)
    with np.load(path) as raw:
        top_k = int(raw["top_k"].item())
        if top_k < 4:
            raise ValueError("Value policy requires at least four frontier scores")
        first = raw["node_scores"][:episode.n_out, top_k:top_k + top_k**2]
        top4 = np.sort(np.partition(first, -4, axis=1)[:, -4:], axis=1)[:, ::-1].copy()
    return ValueEpisode(**vars(episode), first_scores=top4,
                        anchor_value=anchor_values(episode.next_roots, episode.cycle_times))


def load_data(root, splits):
    data = {split: {} for split in ("train", "val", "test")}
    for dataset, split_ids in splits.items():
        folder = root / dataset
        index = {str(row["sample_id"]): row for path in sorted((folder / "trace").glob("index*.jsonl"))
                 for row in read_jsonl(str(path))}
        ids = [str(sid) for split in data for sid in split_ids[split]]
        if len(set(ids)) != len(ids) or not set(ids).issubset(index):
            raise ValueError(f"Split contains duplicate or missing trace IDs for {dataset}")
        train_ids = set(map(str, split_ids["train"]))
        profile = [row for row in read_jsonl(str(folder / "cycles.jsonl")) if str(row["sample_id"]) in train_ids]
        cost = fit_cost(profile)
        prefixes, fallback = prefix_base(profile, cost)
        for split, datasets in data.items():
            records = [index[str(sid)] for sid in split_ids[split]]
            if not records:
                raise ValueError(f"Empty {split} split for {dataset}")
            datasets[dataset] = [load_value_episode(folder / "trace" / record["file"], record, cost,
                                                     prefixes, fallback) for record in records]
        print(f"[value-train] {dataset} " + ", ".join(f"{key}={len(d[dataset])}" for key, d in data.items()),
              flush=True)
    return data


def advance(episode, pos, action, history):
    history.append((int(episode.depths[pos, action]), ACTIONS[action][1], int(episode.committed[pos, action])))
    return int(episode.next_roots[pos, action])


def observations(episode, select):
    history = deque(maxlen=HISTORY_LEN)
    pos = 0
    while pos < episode.n_out:
        state = value_features(episode.prompt_len + pos, episode.n_img, pos, history, episode.first_scores[pos])
        action = select(state)
        yield state, pos, action
        pos = advance(episode, pos, action, history)


def action_advantages(episode, reference):
    """Action value relative to a fixed confidence rule in milliseconds."""
    pos = np.arange(episode.n_out)[:, None]
    credited = episode.next_roots - pos  # Capped on the final verification.
    local_cost = episode.cycle_times - credited / reference
    follow_cost = episode.cycle_times + episode.anchor_value[episode.next_roots]
    return {"myopic": 1000 * (local_cost[:, ANCHOR:ANCHOR + 1] - local_cost),
            "sequential": 1000 * (episode.anchor_value[:-1, None] - follow_cost)}


def collect(episodes, reference, seed):
    rng = np.random.default_rng(seed)
    states = []
    targets = {"myopic": [], "sequential": []}
    for episode in episodes:
        values = action_advantages(episode, reference)
        # Sample plausible policy histories, always advancing by the selected action's
        # actual accepted length. All actions are labeled at each reached root.
        for exploration in (0.0, 0.25, 0.5, 1.0):
            def choose(_):
                return int(rng.integers(len(ACTIONS))) if exploration and rng.random() < exploration else ANCHOR

            for state, pos, _ in observations(episode, choose):
                states.append(state)
                for arm, costs in values.items():
                    targets[arm].append(costs[pos])
    features = np.asarray(states, dtype=np.float32)
    if features.shape[1] != FEATURE_DIM or not np.isfinite(features).all():
        raise ValueError("Training observations do not match the deployable feature extractor")
    values = {arm: torch.from_numpy(np.asarray(y, dtype=np.float32) / TARGET_SCALE_MS) for arm, y in targets.items()}
    return features, values


class ActionValues(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.first = nn.Linear(FEATURE_DIM, hidden)
        self.last = nn.Linear(hidden, len(ACTIONS))

    def forward(self, x):
        return self.last(self.first(x).relu())

    def export(self, center, scale, margin):
        # Fold train-only feature normalization into the deployable first layer.
        weights = self.first.weight.detach().numpy() / scale
        bias = self.first.bias.detach().numpy() - weights @ center
        last = self.last.weight.detach().numpy()
        last_bias = self.last.bias.detach().numpy()
        return {"w1": weights.tolist(), "b1": bias.tolist(),
                "w2": ((last - last[ANCHOR]) * TARGET_SCALE_MS).tolist(),
                "b2": ((last_bias - last_bias[ANCHOR]) * TARGET_SCALE_MS).tolist(), "margin": margin}


def selector(policy):
    w1, b1, w2, b2 = (np.asarray(policy[key], dtype=np.float32) for key in ("w1", "b1", "w2", "b2"))
    margin = policy["margin"]

    def select(state):
        return select_action(state, w1, b1, w2, b2, margin)

    return select


def policy_replay(episode, select):
    wall = 0.0
    depths = 0
    counts = np.zeros(len(ACTIONS), dtype=np.int64)
    for _, pos, action in observations(episode, select):
        wall += episode.cycle_times[pos, action]
        depths += episode.depths[pos, action]
        counts[action] += 1
    return float(wall), depths, counts


def fixed_result(episode, action=None):
    actions = episode.best_actions if action is None else np.full(episode.n_out, action, dtype=np.int64)
    result = fixed_replay(episode, actions)
    return result.decode_time, result.depth_sum, result.counts


def score(validation, pick):
    ratios = []
    for episodes in validation.values():
        speed = np.mean([ep.n_out / (ep.prefix + pick(ep)[0]) for ep in episodes])
        fixed = np.mean([ep.n_out / (ep.prefix + ep.anchor_value[0]) for ep in episodes])
        ratios.append(speed / fixed)
    return float(np.mean(ratios))


def fit(arm, features, labels, center, scale, validation, args):
    best = None
    trials = []
    for seed in range(args.seeds):
        torch.manual_seed(seed)
        net = ActionValues(args.hidden)
        optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01)
        for epoch in range(1, args.epochs + 1):
            loss_sum = 0.0
            for batch in torch.randperm(len(features)).split(BATCH_SIZE):
                fit_loss = nn.functional.mse_loss(net(features[batch]), labels[batch])
                optimizer.zero_grad()
                fit_loss.backward()
                optimizer.step()
                loss_sum += fit_loss.item() * len(batch)
            if epoch % args.validate_every and epoch != args.epochs:
                continue
            exported = net.export(center, scale, 0.0)
            for margin in MARGINS_MS:
                policy = {**exported, "margin": margin}
                pick = selector(policy)
                ratio = score(validation, lambda ep: policy_replay(ep, pick))
                entry = {"seed": seed, "epoch": epoch, "margin_ms": margin, "validation_vs_anchor": ratio,
                         "train_mse_scaled": loss_sum / len(features)}
                trials.append(entry)
                if ratio > (best["validation_vs_anchor"] if best else 1.0):
                    best = {**entry, "policy": policy}
        if best is None:
            best = {"seed": seed, "epoch": args.epochs, "margin_ms": NEVER_SWITCH_MS,
                    "validation_vs_anchor": 1.0, "policy": net.export(center, scale, NEVER_SWITCH_MS)}
        print(f"[value-train] {arm} after seed {seed}: best validation/anchor="
              f"{best['validation_vs_anchor']:.5f}, margin {best['margin_ms']:g} ms", flush=True)
    return best, trials


def summarize(data, policies):
    selections = {arm: selector(policy) for arm, policy in policies.items()}
    results = {}
    budgets = np.array([size for _, size in ACTIONS])
    for dataset, episodes in data.items():
        base_rate = float(np.mean([ep.n_out / ep.default_wall for ep in episodes]))
        results[dataset] = {"prompts": len(episodes), "default_tok_s": base_rate, "arms": {}}
        arms = results[dataset]["arms"]
        for arm in ("anchor", *policies, "clairvoyant"):
            if arm == "anchor":
                runs = [fixed_result(ep, ANCHOR) for ep in episodes]
            elif arm == "clairvoyant":
                runs = [fixed_result(ep) for ep in episodes]
            else:
                runs = [policy_replay(ep, selections[arm]) for ep in episodes]
            walls = np.array([ep.prefix + run[0] for ep, run in zip(episodes, runs)])
            rate = float(np.mean(np.array([ep.n_out for ep in episodes]) / walls))
            counts = np.sum([run[2] for run in runs], axis=0)
            cycles = int(counts.sum())
            arms[arm] = {"mean_prompt_tok_s": rate, "mean_wall_s": float(walls.mean()),
                         "speedup_vs_default": rate / base_rate, "mean_depth": float(sum(run[1] for run in runs) / cycles),
                         "mean_budget": float(counts @ budgets / cycles), "action_counts": counts.tolist(),
                         "nonanchor_share": float(1 - counts[ANCHOR] / cycles), "cycles": cycles}
            arms[arm]["speedup_vs_anchor"] = rate / arms["anchor"]["mean_prompt_tok_s"]
    return results


def main():
    import setproctitle

    setproctitle.setproctitle("JSH")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--splits", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--epochs", default=18, type=int)
    parser.add_argument("--validate-every", default=6, type=int)
    parser.add_argument("--seeds", default=2, type=int)
    parser.add_argument("--hidden", default=24, type=int)
    parser.add_argument("--lr", default=0.003, type=float)
    args = parser.parse_args()
    if min(args.epochs, args.validate_every, args.seeds, args.hidden) < 1 or args.lr <= 0:
        parser.error("Require positive training settings")
    torch.set_num_threads(1)
    split_bytes = args.splits.read_bytes()
    data = load_data(args.run_root, json.loads(split_bytes)["datasets"])
    train = [ep for episodes in data["train"].values() for ep in episodes]
    reference = sum(ep.n_out for ep in train) / sum(ep.anchor_value[0] for ep in train)
    raw, labels = collect(train, reference, seed=20261127)
    center, scale = raw.mean(axis=0), np.maximum(raw.std(axis=0), 0.03)
    features = torch.from_numpy((raw - center) / scale)
    print(f"[value-train] {len(raw):,} states × {len(ACTIONS)} all-action targets; train rate {reference:.2f} tok/s",
          flush=True)
    selected, trials = {}, {}
    for arm, values in labels.items():
        selected[arm], trials[arm] = fit(arm, features, values, center, scale, data["val"], args)
    policies = {arm: entry["policy"] for arm, entry in selected.items()}
    protocol = {"version": 1, "actions": [list(action) for action in ACTIONS], "anchor_action": ANCHOR,
                "policies": policies, "splits_sha256": hashlib.sha256(split_bytes).hexdigest()}
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(str(args.out / "policies.json"), protocol)
    write_json(str(args.out / "summary.json"), {"protocol": protocol, "selected": selected, "trials": trials,
               "validation": summarize(data["val"], policies), "test": summarize(data["test"], policies),
               "training_setup": {"method": "all-action fitted advantage over the causal confidence anchor",
                                  "training_examples": len(raw), "actions_per_state": len(ACTIONS),
                                  "train_reference_tok_s": float(reference), "epochs": args.epochs,
                                  "seeds": args.seeds, "hidden": args.hidden, "lr": args.lr,
                                  "cost_fit_split": "train", "terminal_unused_tree": "same as final verified tree"}})
    print(f"[value-train] wrote {args.out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
