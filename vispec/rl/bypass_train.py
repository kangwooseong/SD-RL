"""Fit matched draft-bypass policies from measured costs and exact trace replay."""

import argparse
from collections import Counter, deque
from dataclasses import dataclass
from itertools import combinations, product
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..motivation.headroom import fit_cost
from ..motivation.simulate import Budgets, accept_table, load_trace, prefix_base
from ..motivation.store import read_jsonl, write_json
from .bypass_policy import ACTIVE_BUDGET, FEATURE_DIM, MAX_SKIP, THRESHOLD, bypass_features, heuristic_skip
from .history_policy import HISTORY_LEN, MAX_DEPTH


MARGINS_MS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 1_000_000.0)
SPLITS = ("train", "val", "test")
TARGET_SCALE_MS = 10.0


def positive_fit(design, seconds):
    """Fit a small monotone model, with ridge regularization and outlier trimming."""
    def fit(keep):
        x, y = design[keep], seconds[keep]
        columns = range(design.shape[1] - 1)
        candidates = []
        for width in range(len(columns) + 1):
            for subset in combinations(columns, width):
                indices = [0, *(index + 1 for index in subset)]
                ridge = np.diag([0.0] + [2.0] * width)
                coef = np.linalg.lstsq(np.vstack((x[:, indices], ridge)),
                                       np.r_[y, np.zeros(len(indices))], rcond=None)[0]
                if (coef >= 0).all():
                    weights = np.zeros(design.shape[1])
                    weights[indices] = coef
                    loss = np.square(y - x @ weights).sum() + np.square(ridge @ coef).sum()
                    candidates.append((loss, weights))
        return min(candidates, key=lambda item: item[0])[1]

    keep = np.ones(len(seconds), dtype=bool)
    weights = fit(keep)
    for _ in range(2):
        residual = seconds - design @ weights
        center = np.median(residual[keep])
        mad = np.median(np.abs(residual[keep] - center))
        trimmed = np.abs(residual - center) <= max(7.5 * mad, 0.00005)
        if trimmed.sum() < max(8, len(seconds) // 2):
            break
        keep = trimmed
        weights = fit(keep)
    residual = np.abs(seconds - design @ weights)
    return weights, {"n": len(seconds), "n_used": int(keep.sum()),
                     "weights_seconds": weights.tolist(),
                     "median_seconds": float(np.median(seconds)),
                     "p90_seconds": float(np.quantile(seconds, 0.9)),
                     "mae_seconds": float(residual[keep].mean())}


@dataclass
class Timing:
    active_draft: np.ndarray
    skip_draft: float
    active_verify: np.ndarray
    skip_verify: np.ndarray
    context_origin: int
    context_ceiling: int

    def draft(self, depth, pending, previous):
        w = self.active_draft
        return w[0] + w[1] * (depth - 1) + w[2] * np.maximum(0, pending + previous - 1)

    def verify(self, context, skip):
        w = self.skip_verify if skip else self.active_verify
        relative = (np.clip(context, self.context_origin, self.context_ceiling) - self.context_origin) / 1000.0
        return w[0] + w[1] * relative


def calibrate(rows, splits):
    training_ids = {(dataset, str(sid)) for dataset, data in splits.items() for sid in data["train"]}
    unexpected = {(row["dataset"], str(row["sample_id"])) for row in rows} - training_ids
    if unexpected:
        raise ValueError(f"Calibration profile contains non-training examples: {sorted(unexpected)[:8]}")
    later = [row for row in rows if not row["first"]]
    active = [row for row in later if not row["skip"]]
    skipped = [row for row in later if row["skip"]]
    if min(len(active), len(skipped)) < 12:
        raise ValueError("Calibration requires at least 12 measured non-first cycles per arm")
    measurements = np.array([[row["draft_s"], row["verify_s"]] for row in later])
    if (not np.isfinite(measurements).all() or (measurements < 0).any()
            or (measurements[:, 1] <= 0).any()):
        raise ValueError("Calibration contains invalid draft or verify measurements")
    if any(row["depth"] != 0 or row["budget"] != 1 or row["committed"] != 1 for row in skipped):
        raise ValueError("A measured bypass did not verify only its root")
    if any(row["budget"] != ACTIVE_BUDGET or not 1 <= row["depth"] <= MAX_DEPTH for row in active):
        raise ValueError("Calibration includes a different active-tree controller")

    def draft_fit(group, columns):
        return positive_fit(
            np.array([[1.0, *columns(row)] for row in group]),
            np.array([row["draft_s"] for row in group]),
        )

    draft, draft_stats = draft_fit(active, lambda row: (row["depth"] - 1, row["pending"] + row["previous"] - 1))
    bypass, bypass_stats = draft_fit(skipped, lambda _: ())
    context_min = min(row["context"] for row in later)
    context_max = max(row["context"] for row in later)

    def fit_verify(group):
        return positive_fit(
            np.array([[1.0, (row["context"] - context_min) / 1000.0] for row in group]),
            np.array([row["verify_s"] for row in group]),
        )

    verify, verify_stats = fit_verify(active)
    skip_verify, skip_verify_stats = fit_verify(skipped)
    return Timing(draft, float(bypass[0]), verify, skip_verify, context_min, context_max), {
        "active_draft": draft_stats, "bypass_draft": bypass_stats,
        "active_verify": verify_stats, "bypass_verify": skip_verify_stats,
        "verify_context_range": [context_min, context_max],
        "training_datasets": dict(Counter(row["dataset"] for row in rows)),
        "training_prompts": len({(row["dataset"], str(row["sample_id"])) for row in rows}),
        "nonfirst_catchup_tokens": [min(row["pending"] + row["previous"] for row in active),
                                   max(row["pending"] + row["previous"] for row in active)],
        "active_resumes_after_skip": sum(row["pending"] > 0 for row in active),
        "first_cycles": len(rows) - len(later),
    }


@dataclass
class Episode:
    prompt_len: int
    image_tokens: int
    prefix: float
    n_out: int
    depths: np.ndarray
    committed: np.ndarray
    next_root: np.ndarray
    active_verify: np.ndarray
    bypass_verify: np.ndarray
    continuation: np.ndarray


def load_episode(path, info, prefix, timing):
    trace = load_trace(path, info)
    n_out = trace.last_position + 1
    below = trace.frontier[:n_out + 1, 1:MAX_DEPTH] < math.log(THRESHOLD)
    depths = np.where(below.any(axis=1), below.argmax(axis=1) + 1, MAX_DEPTH)
    if len(depths) <= n_out:
        depths = np.r_[depths, depths[-1]]
    budgets = Budgets.grid(range(1, MAX_DEPTH + 1), [ACTIVE_BUDGET], trace.top_k)
    committed = accept_table(trace, budgets)[np.arange(n_out), depths[:n_out] - 1] + 1
    next_root = np.minimum(np.arange(n_out) + committed, n_out)
    contexts = trace.prompt_len + np.arange(n_out)
    active_verify = timing.verify(contexts, False)
    bypass_verify = timing.verify(contexts, True)
    # After a normal tree, deferred state is empty and the old verification owns
    # the new root's catch-up count. Anchor values can be solved in reverse order.
    continuation = np.zeros(n_out + 1)
    for pos in range(n_out - 1, -1, -1):
        after = next_root[pos]
        continuation[pos] = (
            active_verify[pos] + timing.draft(depths[after], 0, committed[pos]) + continuation[after]
        )
    return Episode(trace.prompt_len, trace.n_img, prefix, n_out, depths, committed, next_root,
                   active_verify, bypass_verify, continuation)


def load_data(root, splits, timing):
    data = {split: {} for split in SPLITS}
    for dataset, partition in splits.items():
        folder = root / dataset
        index = {str(row["sample_id"]): row for path in sorted((folder / "trace").glob("index*.jsonl"))
                 for row in read_jsonl(str(path))}
        ids = [str(sid) for split in SPLITS for sid in partition[split]]
        if len(set(ids)) != len(ids) or not set(ids).issubset(index):
            raise ValueError(f"Split contains duplicate or missing trace IDs for {dataset}")
        train_ids = set(map(str, partition["train"]))
        profile = [row for row in read_jsonl(str(folder / "cycles.jsonl"))
                   if str(row["sample_id"]) in train_ids]
        prior_cost = fit_cost(profile)
        _, prefix_fit = prefix_base(profile, prior_cost)
        for split in SPLITS:
            part = []
            for sid in map(str, partition[split]):
                info = index[sid]
                # The historical prefix excludes only the first tree's variable
                # topology cost. The controller cannot affect this first tree.
                prefix = max(0, prefix_fit(info["prompt_len"]))
                part.append(load_episode(folder / "trace" / info["file"], info, prefix, timing))
            if not part:
                raise ValueError(f"Empty {split} split for {dataset}")
            data[split][dataset] = part
        counts = ", ".join(f"{split}={len(data[split][dataset])}" for split in SPLITS)
        print(f"[bypass-train] {dataset}: {counts}", flush=True)
    return data


def anchor_choice(*_):
    return False


def walk(episode, choose):
    pos, pending, previous, streak = 0, 0, 0, 0
    hist = deque(maxlen=HISTORY_LEN)
    while pos < episode.n_out:
        skip = bool(pos and streak < MAX_SKIP and choose(pos, hist, pending, streak, previous))
        yield pos, hist, pending, streak, previous, skip
        if skip:
            pending += previous
            streak += 1
            previous = 1
            hist.append((0, 1, 1))
            pos += 1
        else:
            pending = streak = 0
            previous = int(episode.committed[pos])
            hist.append((int(episode.depths[pos]), ACTIVE_BUDGET, previous))
            pos += previous
    # Generation builds one unused final tree after the last verification.
    skip = bool(streak < MAX_SKIP and choose(pos, hist, pending, streak, previous))
    yield pos, hist, pending, streak, previous, skip


def draft_time(episode, pos, pending, previous, timing):
    return timing.draft(episode.depths[min(pos, episode.n_out)], pending, previous)


def replay(episode, choose, timing):
    wall = episode.prefix
    skips = cycles = 0
    for pos, _, pending, _, previous, skip in walk(episode, choose):
        if pos:
            wall += timing.skip_draft if skip else draft_time(episode, pos, pending, previous, timing)
        else:
            wall += timing.active_draft[1] * (episode.depths[0] - 1)
        if pos < episode.n_out:
            wall += episode.bypass_verify[pos] if skip else episode.active_verify[pos]
            skips += skip
            cycles += 1
    return wall, skips, cycles


def clairvoyant_wall(episode, timing):
    """Trace-only optimum over active trees and blocks of at most MAX_SKIP bypasses."""
    previous = np.arange(int(episode.committed.max()) + 1)
    n_out = episode.n_out
    values = np.empty((n_out + 1, len(previous)))
    values[n_out] = np.minimum(timing.draft(episode.depths[n_out], 0, previous), timing.skip_draft)
    for pos in range(n_out - 1, 0, -1):
        next_root = episode.next_root[pos]
        after = episode.active_verify[pos] + values[next_root, episode.committed[pos]]
        best = timing.draft(episode.depths[pos], 0, previous) + after
        bypass_cost = 0.0
        for streak in range(1, min(MAX_SKIP, n_out - pos) + 1):
            resume = pos + streak
            bypass_cost += timing.skip_draft + episode.bypass_verify[resume - 1]
            tail = timing.draft(episode.depths[resume], streak, previous)
            if resume < n_out:
                tail += episode.active_verify[resume] + values[episode.next_root[resume], episode.committed[resume]]
            elif streak < MAX_SKIP:
                tail = np.minimum(tail, timing.skip_draft)
            np.minimum(best, bypass_cost + tail, out=best)
        values[pos] = best
    return (episode.prefix + timing.active_draft[1] * (episode.depths[0] - 1)
            + episode.active_verify[0] + values[episode.next_root[0], episode.committed[0]])


def state(episode, pos, hist, pending, streak, previous):
    return bypass_features(episode.prompt_len + pos, episode.image_tokens, pos, hist, pending, streak, previous)


def collect(by_dataset, timing, seed):
    episodes = [episode for subset in by_dataset.values() for episode in subset]
    tokens = sum(ep.n_out for ep in episodes)
    decode = sum(replay(ep, anchor_choice, timing)[0] - ep.prefix for ep in episodes)
    reference = tokens / decode
    samples, targets = [], []
    rng = np.random.default_rng(seed)
    for episode in episodes:
        for exploration in (0.0, 0.15, 0.4, 0.7):
            def choose(*_):
                return exploration > 0 and rng.random() < exploration

            for pos, hist, pending, streak, previous, _ in walk(episode, choose):
                if not 0 < pos < episode.n_out or streak >= MAX_SKIP:
                    continue
                next_active = episode.next_root[pos]
                next_skip = pos + 1
                draft = draft_time(episode, pos, pending, previous, timing) + episode.active_verify[pos]
                bypass = timing.skip_draft + episode.bypass_verify[pos]
                myopic = draft - bypass - (next_active - next_skip) / reference
                # Both interventions are followed by the same anchor. A bypass
                # changes the next context and defers hidden state to the next tree.
                future_active = (draft_time(episode, next_active, 0, episode.committed[pos], timing)
                                 + episode.continuation[next_active])
                future_bypass = (draft_time(episode, next_skip, pending + previous, 1, timing)
                                 + episode.continuation[next_skip])
                sequential = draft + future_active - bypass - future_bypass
                samples.append(state(episode, pos, hist, pending, streak, previous))
                targets.append((myopic, sequential))
    x = np.asarray(samples, dtype=np.float32)
    y = np.asarray(targets, dtype=np.float32) * (1000.0 / TARGET_SCALE_MS)
    if x.ndim != 2 or x.shape[1] != FEATURE_DIM or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Training data does not match the deployable features and cost model")
    return x, y, reference


def learner(data, labels, center, scale, seed, epochs):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(data.shape[1], 24), nn.ReLU(), nn.Linear(24, 1))
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    for _ in range(epochs):
        for indices in torch.randperm(len(data)).split(1024):
            prediction = net(data[indices]).squeeze(1)
            loss = nn.functional.mse_loss(prediction, labels[indices])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        w1 = net[0].weight.numpy() / scale
        b1 = net[0].bias.numpy() - w1 @ center
        w2 = net[2].weight.numpy()[0] * TARGET_SCALE_MS
        b2 = float(net[2].bias.item() * TARGET_SCALE_MS)
    return {"w1": w1.tolist(), "b1": b1.tolist(),
            "w2": [np.zeros(len(w2)).tolist(), w2.tolist()], "b2": [0.0, b2]}


def learned_selector(episode, checkpoint):
    w1, b1, w2, b2 = (np.asarray(checkpoint[key], dtype=np.float32) for key in ("w1", "b1", "w2", "b2"))
    margin = checkpoint["margin"]

    def choose(pos, hist, pending, streak, previous):
        x = np.asarray(state(episode, pos, hist, pending, streak, previous), dtype=np.float32)
        return float(w2[1] @ np.maximum(w1 @ x + b1, 0) + b2[1]) > margin

    return choose


def heuristic_selector(settings):
    def choose(_, hist, __, streak, ___):
        return heuristic_skip(hist, streak, **settings)

    return choose


def evaluate(datasets, selector, timing):
    stats = {}
    for dataset, episodes in datasets.items():
        rows = [replay(ep, selector(ep), timing) for ep in episodes]
        wall, skips, cycles = map(sum, zip(*rows))
        stats[dataset] = {
            "samples": len(episodes), "cycles": cycles, "bypass_cycles": skips, "bypass_fraction": skips / cycles,
            "wall_seconds": wall,
            "tokens_per_sec": sum(ep.n_out for ep in episodes) / wall,
            "mean_prompt_tokens_per_sec": float(np.mean([ep.n_out / row[0] for ep, row in zip(episodes, rows)])),
        }
    return stats


def selection_score(candidate, baseline):
    key = "mean_prompt_tokens_per_sec"
    return float(np.mean([result[key] / baseline[dataset][key]
                          for dataset, result in candidate.items()]))


def main():
    import setproctitle
    setproctitle.setproctitle("JSH")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--splits", required=True, type=Path)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=32)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Training requires at least one epoch")
    torch.set_num_threads(1)

    split_bytes = args.splits.read_bytes()
    splits = json.loads(split_bytes)["datasets"]
    if not args.profile.is_file():
        raise FileNotFoundError(args.profile)
    timing, calibration = calibrate(read_jsonl(str(args.profile)), splits)
    print(f"[bypass-train] measured timing: {json.dumps(calibration)}", flush=True)
    data = load_data(args.run_root, splits, timing)
    x, y, reference = collect(data["train"], timing, args.seed)
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 0.02)
    features = torch.from_numpy((x - center) / scale)
    print(f"[bypass-train] {len(features)} matched observations, anchor {reference:.2f} decode tokens/s", flush=True)

    validation = data["val"]
    validation_anchor = evaluate(validation, lambda _: anchor_choice, timing)
    policies = {}
    validation_trials = {}
    for index, arm in enumerate(("myopic", "sequential")):
        checkpoint = learner(features, torch.from_numpy(y[:, index]), center, scale, args.seed, args.epochs)
        scores = []
        for margin in MARGINS_MS:
            candidate = dict(checkpoint, margin=margin)
            stats = evaluate(validation, lambda ep: learned_selector(ep, candidate), timing)
            scores.append((selection_score(stats, validation_anchor), margin))
        score, margin = max(scores)
        policies[arm] = dict(checkpoint, margin=margin)
        validation_trials[arm] = [{"anchor_ratio": value, "margin_ms": m} for value, m in scores]
        print(f"[bypass-train] {arm}: validation {score:.4f}× anchor, margin {margin:g} ms", flush=True)

    scores = []
    for low_tokens, required_cycles, max_streak in product((1, 2, 3), range(1, HISTORY_LEN + 1), (1, 2, MAX_SKIP)):
        candidate = {"low_tokens": low_tokens, "required_cycles": required_cycles, "max_streak": max_streak}
        stats = evaluate(validation, lambda _: heuristic_selector(candidate), timing)
        score = selection_score(stats, validation_anchor)
        scores.append((score, sum(row["bypass_cycles"] for row in stats.values()), candidate))
    _, _, hysteresis = max(scores, key=lambda item: (item[0], -item[1]))
    validation_trials["heuristic"] = [dict(params, anchor_ratio=value, bypass_cycles=n)
                                      for value, n, params in scores]

    selectors = {"anchor": lambda _: anchor_choice, "heuristic": lambda _: heuristic_selector(hysteresis)}
    for arm, checkpoint in policies.items():
        selectors[arm] = lambda episode, policy=checkpoint: learned_selector(episode, policy)
    summary = {
        "cost_calibration": calibration,
        "split_sha256": hashlib.sha256(split_bytes).hexdigest(),
        "calibration_profile_sha256": hashlib.sha256(args.profile.read_bytes()).hexdigest(),
        "training_observations": len(features),
        "training_reference_decode_tokens_per_sec": reference,
        "training_positive_bypass_labels": dict(zip(policies, (y > 0).mean(axis=0).tolist())),
        "validation_trials": validation_trials,
        "method": "Matched causal input and explored states; sequential labels compare two exact trace "
                  "interventions followed by the same anchored confidence rule, including deferred catch-up. "
                  "The target can use future trace outcomes during training only.",
        "simulation_limits": "Active/bypass timing is calibrated on training prompts and pooled across datasets. "
                             "Verification context is clipped to the measured range. Prefill uses the original "
                             "train-only profile. An unused terminal tree is charged, with its depth approximated "
                             "by the last traced threshold decision when the terminal state is unavailable.",
        "simulation": {},
        "clairvoyant_test_upper_bound": {},
    }
    for split, datasets in data.items():
        rows = {arm: evaluate(datasets, pick, timing) for arm, pick in selectors.items()}
        summary["simulation"][split] = rows
        print(f"[bypass-train] {split}: " + ", ".join(
            f"{arm}={selection_score(result, rows['anchor']):.4f}×,"
            f" bypasses={sum(row['bypass_cycles'] for row in result.values())}"
            for arm, result in rows.items()), flush=True)
    for dataset, episodes in data["test"].items():
        walls = np.array([clairvoyant_wall(episode, timing) for episode in episodes])
        mean_rate = float(np.mean([episode.n_out for episode in episodes] / walls))
        anchor = summary["simulation"]["test"]["anchor"][dataset]
        summary["clairvoyant_test_upper_bound"][dataset] = {
            "wall_seconds": float(walls.sum()), "anchor_ratio": mean_rate / anchor["mean_prompt_tokens_per_sec"]}
    write_json(str(args.out / "policies.json"),
               {"version": 1, "max_skip": MAX_SKIP, "heuristic": hysteresis, "policies": policies})
    write_json(str(args.out / "summary.json"), summary)


if __name__ == "__main__":
    main()
