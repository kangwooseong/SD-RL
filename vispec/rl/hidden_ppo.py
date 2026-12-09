"""PPO depth policy that also sees the target's hidden state (trace-trained, CPU, numpy only).

Question
  Two cycles with the same draft confidence can end with different accepted lengths, so a
  policy that only sees the confidence has to treat them alike. Does the target's hidden
  state at the root of the tree tell them apart, and does a policy that sees it choose
  better depths?

Inputs
  --run-root      traces made by vispec.rl.hidden_trace: <run-root>/<dataset>/trace/*.npz with `hidden`
  --profile-root  folder with <dataset>/cycles.jsonl of the profile stage (default: --run-root)
  --splits        splits.json of the earlier experiments (train / val / test sample ids per dataset)

What it does (everything is simulated with the traces and the cost model of vispec.motivation.simulate)
  1. signal   logistic regression on hindsight labels from (a) confidence features, (b) hidden
              features, (c) both; AUROC on the validation and test prompts. Labels: "the full-depth
              tree gets more tokens accepted than a depth-d tree can" and "the oracle goes deeper
              than d".
  2. ppo      the same PPO twice, both started from the confidence rule chosen on validation:
              observation = confidence features (as in oracle_train.py), and
              observation = confidence features + hidden features.
              Reward: how much slower the chosen depth is than the oracle's choice at that cycle
              (the "oracle" reward of oracle_train.py). Checkpoint and seed are chosen on validation.
  3. compare  simulated throughput on the test prompts: default (3, 30), fixed (3, 20), confidence
              rule, the two supervised rules of step 1, the two PPO policies, and the oracle.

The hidden state is projected to --pca dimensions (fitted on the training prompts only).
Decisions, features and costs follow oracle_train.py / oracle_policy.py: depth 1..6, 20 candidates,
one continue/stop decision after every expansion.

  python -m vispec.rl.hidden_ppo --run-root vispec_data/motivation/hidden \\
      --profile-root vispec_data/motivation/main --splits results/2026-11-25_oracle_rl/splits.json \\
      --out vispec_data/rl/hidden_ppo
"""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..motivation.headroom import fit_cost
from ..motivation.simulate import (Budgets, accept_table, level_bounds, load_trace, prefix_base,
                                   rollout, rollout_time)
from ..motivation.store import read_jsonl, write_json

MAX_DEPTH = 6
CANDIDATE_BUDGET = 20  # ViSpec convention: includes the root token
DEFAULT_DEPTH = 3
N_DEC = MAX_DEPTH - 1  # continue/stop decisions of one cycle (after expansion 1 .. 5)
N_CONF = 5
CONFIDENCE_THRESHOLDS = (0.02, 0.05, 0.10, 0.20, 0.30, 0.50, 0.70)
SPLITS = ("train", "val", "test")


# ----------------------------------------------------------------------------- episodes
@dataclass
class Episode:
    dataset: str
    sample_id: str
    conf: np.ndarray  # [n, N_DEC, N_CONF] confidence features (oracle_policy.depth_features)
    hidden: np.ndarray  # [n, H] float16 until project() replaces it by z
    next_roots: np.ndarray  # [n, MAX_DEPTH] root of the next cycle for every final depth (n = finished)
    cycle_times: np.ndarray  # [n, MAX_DEPTH] simulated seconds of the cycle
    n_accepted: np.ndarray  # [n, MAX_DEPTH] accepted draft tokens
    optimal_actions: np.ndarray  # [n] hindsight-best final depth index
    oracle_values: np.ndarray  # [n + 1] cost-to-go of the oracle
    frontier: np.ndarray  # [n, N_DEC] best cumulative log-prob of the level made by expansion 1 .. 5
    prefix: float
    n_out: int
    default: float = 0.0  # simulated wall time of plain ViSpec (3, 30)
    fixed20: float = 0.0  # simulated wall time of (3, 20)
    z: np.ndarray = None  # [n, k] projected hidden state


def conf_features(scores, top_k, prompt_len):
    """Same numbers as oracle_policy.depth_features for every position and decision."""
    bounds = level_bounds(top_k, MAX_DEPTH)
    n = scores.shape[0]
    out = np.empty((n, N_DEC, N_CONF), dtype=np.float32)
    ctx = np.minimum(prompt_len + np.arange(n), 8192) / 4096.0
    previous = None
    for depth in range(1, MAX_DEPTH):
        level = scores[:, bounds[depth - 1]:bounds[depth]]
        top = np.partition(level, -2, axis=1)[:, -2:]
        best, runner_up = top.max(axis=1), top.min(axis=1)
        drop = np.zeros(n) if previous is None else previous - best
        out[:, depth - 1, 0] = depth / MAX_DEPTH
        out[:, depth - 1, 1] = np.clip(best, -16.0, 0.0) / 4.0
        out[:, depth - 1, 2] = np.clip(best - runner_up, 0.0, 8.0) / 4.0
        out[:, depth - 1, 3] = np.clip(drop, 0.0, 8.0) / 4.0
        out[:, depth - 1, 4] = ctx
        previous = best
    return out


def action_costs(trace, budgets, cost):
    """Time and next root for each (root position, final depth) pair (as in oracle_train.py)."""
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
    cycle_times = cycle_times + terminal * tree_time[None, :]  # the last, unused tree
    return next_roots, cycle_times, accepted


def oracle_values(next_roots, cycle_times):
    values = np.zeros(len(next_roots) + 1)
    actions = np.empty(len(next_roots), dtype=np.int64)
    for pos in range(len(next_roots) - 1, -1, -1):
        total = cycle_times[pos] + values[next_roots[pos]]
        actions[pos] = np.argmin(total)
        values[pos] = total[actions[pos]]
    return values, actions


def simulate(ep, actions):
    """Simulated wall time when the final depth index at every root is actions[root]."""
    pos, wall = 0, ep.prefix
    n = len(ep.next_roots)
    while pos < n:
        a = int(actions[pos])
        wall += ep.cycle_times[pos, a]
        pos = int(ep.next_roots[pos, a])
    return float(wall)


def mean_depth(ep, actions):
    pos, total, cycles = 0, 0, 0
    while pos < len(ep.next_roots):
        a = int(actions[pos])
        total += a + 1
        cycles += 1
        pos = int(ep.next_roots[pos, a])
    return total / max(cycles, 1)


def choose_actions(continue_at):
    """[n, N_DEC] bool -> final depth index: first decision that says stop, else the deepest."""
    stops = ~continue_at
    return np.where(stops.any(axis=1), stops.argmax(axis=1), MAX_DEPTH - 1)


def load_episode(path, info, cost, prefix_for, dataset):
    trace = load_trace(str(path), info)
    if trace.dmax < MAX_DEPTH:
        raise SystemExit(f"{path}: traced depth {trace.dmax} is below {MAX_DEPTH}; trace with --dmax {MAX_DEPTH} or more")
    budgets = Budgets.grid(range(1, MAX_DEPTH + 1), [CANDIDATE_BUDGET], trace.top_k)
    next_roots, cycle_times, accepted = action_costs(trace, budgets, cost)
    values, actions = oracle_values(next_roots, cycle_times)
    n = len(next_roots)
    with np.load(str(path)) as data:
        if "hidden" not in data.files:
            raise SystemExit(f"{path} has no hidden states. Make the traces with: python -m vispec.rl.hidden_trace")
        scores = data["node_scores"][:n]
        hidden = data["hidden"][:n]
    if hidden.shape[0] != n:
        raise SystemExit(f"{path}: {hidden.shape[0]} hidden states for {n} root positions")
    prefix = prefix_for(trace)
    default_budget = Budgets.from_pairs([(DEFAULT_DEPTH, 30)], trace.top_k)
    default_run = rollout(trace, accept_table(trace, default_budget), np.zeros(trace.n_trees, dtype=int))
    ep = Episode(dataset, trace.sample_id, conf_features(scores, trace.top_k, trace.prompt_len),
                 hidden.astype(np.float16), next_roots, cycle_times, accepted, actions, values,
                 trace.frontier[:n, 1:MAX_DEPTH], prefix, trace.last_position + 1)
    ep.default = rollout_time(trace, default_run, default_budget, cost, prefix)
    ep.fixed20 = simulate(ep, np.full(n, DEFAULT_DEPTH - 1))
    return ep


def load_episodes(run_root, profile_root, split_spec):
    data = {split: {} for split in SPLITS}
    for ds, splits in split_spec.items():
        folder = run_root / ds
        indices = {}
        for index in sorted((folder / "trace").glob("index*.jsonl")):
            indices.update({str(row["sample_id"]): row for row in read_jsonl(str(index))})
        if not indices:
            print(f"[hidden-ppo] {ds}: no traces under {folder / 'trace'}, dataset skipped", flush=True)
            continue
        train_ids = set(map(str, splits["train"]))
        profile = [row for row in read_jsonl(str(profile_root / ds / "cycles.jsonl")) if str(row["sample_id"]) in train_ids]
        if not profile:
            raise SystemExit(f"no profiled cycles of the training prompts in {profile_root / ds / 'cycles.jsonl'} "
                             "(--profile-root must point at the run that holds the profile stage)")
        cost = fit_cost(profile)
        prefixes, fallback = prefix_base(profile, cost)
        missing = 0
        for split in SPLITS:
            data[split][ds] = []
            for sid in map(str, splits[split]):
                if sid not in indices:
                    missing += 1
                    continue
                info = indices[sid]
                data[split][ds].append(load_episode(
                    folder / "trace" / info["file"], info, cost,
                    lambda t: max(0.0, prefixes.get(t.sample_id, fallback(t.prompt_len))), ds))
        counts = ", ".join(f"{split}={len(data[split][ds])}" for split in SPLITS)
        print(f"[hidden-ppo] {ds}: {counts}" + (f"  ({missing} ids of the split file have no trace)" if missing else ""),
              flush=True)
        if not all(data[split][ds] for split in SPLITS):
            raise SystemExit(f"{ds}: a split is empty; trace the prompts listed in the split file")
    if not data["train"]:
        raise SystemExit("no dataset loaded")
    return data


# ----------------------------------------------------------------------------- hidden features
def fit_projection(episodes, k, seed=0, max_rows=30000, iters=3):
    """Randomised PCA of the hidden states of the training prompts. Returns a dict of arrays."""
    rng = np.random.default_rng(seed)
    total = sum(len(ep.hidden) for ep in episodes)
    keep = min(1.0, max_rows / max(total, 1))
    rows = [ep.hidden[rng.random(len(ep.hidden)) < keep] for ep in episodes]
    X = np.concatenate(rows).astype(np.float32)
    mean = X.mean(axis=0)
    scale = float(X.std()) + 1e-8
    X = (X - mean) / scale
    k = min(k, X.shape[1], X.shape[0] - 1)
    q = min(k + 16, X.shape[1])
    Q = rng.standard_normal((X.shape[1], q)).astype(np.float32)
    for _ in range(iters):
        Q, _ = np.linalg.qr(X @ Q)
        Q, _ = np.linalg.qr(X.T @ Q)
    _, s, vt = np.linalg.svd(X @ Q, full_matrices=False)
    components = (Q @ vt.T)[:, :k].T  # [k, H]
    zstd = (X @ components.T).std(axis=0) + 1e-6
    explained = float((s[:k] ** 2).sum() / (X ** 2).sum())
    return {"mean": mean, "scale": np.float32(scale), "components": components.astype(np.float32),
            "zstd": zstd.astype(np.float32), "explained_variance": explained, "rows": int(X.shape[0])}


def project(ep, proj):
    h = (ep.hidden.astype(np.float32) - proj["mean"]) / proj["scale"]
    ep.z = (h @ proj["components"].T / proj["zstd"]).astype(np.float32)
    ep.hidden = None


# ----------------------------------------------------------------------------- step 1: signal
def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def fit_logistic(X, y, l2=1.0, iters=40):
    """L2-regularised logistic regression (Newton steps). Returns weights, the last one is the bias."""
    X1 = np.column_stack([X.astype(np.float64), np.ones(len(X))])
    w = np.zeros(X1.shape[1])
    reg = np.full(X1.shape[1], l2)
    reg[-1] = 0.0
    y = y.astype(np.float64)
    for _ in range(iters):
        p = _sigmoid(X1 @ w)
        grad = X1.T @ (p - y) + reg * w
        hess = (X1 * (p * (1 - p))[:, None]).T @ X1 + np.diag(reg + 1e-8)
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.abs(step).max() < 1e-7:
            break
    return w


def auroc(score, label):
    label = np.asarray(label, dtype=bool)
    n1, n0 = int(label.sum()), int((~label).sum())
    if n1 == 0 or n0 == 0:
        return None
    _, inverse, counts = np.unique(score, return_inverse=True, return_counts=True)
    rank = (np.cumsum(counts) - (counts - 1) / 2.0)[inverse]
    return float((rank[label].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def design(ep, i, kind):
    conf = ep.conf[:, i, 1:]  # the depth feature is constant within one decision
    if kind == "conf":
        return conf
    if kind == "hidden":
        return ep.z
    return np.concatenate([conf, ep.z], axis=1)


def labels(ep, i, target):
    if target == "accept":  # the full-depth tree gets more accepted than a tree of depth i + 1 can hold
        return ep.n_accepted[:, MAX_DEPTH - 1] >= i + 2
    return ep.optimal_actions > i  # the oracle goes deeper than depth i + 1


def flat(datasets):
    return [ep for eps in datasets.values() for ep in eps]


def fit_probes(train, target, kinds=("conf", "hidden", "both"), l2=1.0):
    probes = {}
    for kind in kinds:
        weights = []
        for i in range(N_DEC):
            X = np.concatenate([design(ep, i, kind) for ep in train])
            y = np.concatenate([labels(ep, i, target) for ep in train])
            weights.append(fit_logistic(X, y, l2))
        probes[kind] = np.stack(weights)  # [N_DEC, dim + 1]
    return probes


def probe_logits(ep, weights, kind):
    return np.stack([design(ep, i, kind).astype(np.float64) @ weights[i, :-1] + weights[i, -1]
                     for i in range(N_DEC)], axis=1)


def signal_table(data, probes, target):
    out = {}
    for split in ("val", "test"):
        eps = flat(data[split])
        out[split] = {}
        for kind, weights in probes.items():
            scores = [probe_logits(ep, weights, kind) for ep in eps]
            per_depth = []
            for i in range(N_DEC):
                s = np.concatenate([sc[:, i] for sc in scores])
                y = np.concatenate([labels(ep, i, target) for ep in eps])
                per_depth.append(auroc(s, y))
            known = [v for v in per_depth if v is not None]
            out[split][kind] = {"per_decision": per_depth, "mean": float(np.mean(known)) if known else None}
        raw = []  # the confidence itself, without any fitting
        for i in range(N_DEC):
            s = np.concatenate([ep.frontier[:, i] for ep in eps])
            y = np.concatenate([labels(ep, i, target) for ep in eps])
            raw.append(auroc(s, y))
        known = [v for v in raw if v is not None]
        out[split]["raw_confidence"] = {"per_decision": raw, "mean": float(np.mean(known)) if known else None}
    return out


# ----------------------------------------------------------------------------- policies
def relative_speed(datasets, actions_of):
    """Mean over datasets of (mean prompt tok/s of the policy) / (mean prompt tok/s of fixed (3, 20))."""
    gains = []
    for eps in datasets.values():
        new = np.mean([ep.n_out / simulate(ep, actions_of(ep)) for ep in eps])
        fixed = np.mean([ep.n_out / ep.fixed20 for ep in eps])
        gains.append(new / fixed)
    return float(np.mean(gains))


def confidence_actions(ep, threshold):
    return choose_actions(ep.frontier >= math.log(threshold))


def policy_logits(ep, policy):
    """policy: W [N_DEC, N_CONF], b [N_DEC], U [N_DEC, k] (k = 0 without the hidden state).
    logit of "continue" after expansion i + 1 = W[i] . conf[pos, i] + b[i] + U[i] . z[pos]."""
    logits = (ep.conf.astype(np.float64) * policy["W"][None]).sum(axis=2) + policy["b"][None]
    if policy["U"].shape[1]:
        logits = logits + ep.z.astype(np.float64) @ policy["U"].T
    return logits


def policy_actions(ep, policy):
    return choose_actions(policy_logits(ep, policy) > 0)


def rule_policy(tau, k):
    """The confidence rule as a steep logit, 3 * (best log-prob - log tau), as in oracle_train.py."""
    W = np.zeros((N_DEC, N_CONF))
    W[:, 1] = 12.0
    return {"W": W, "b": np.full(N_DEC, -3.0 * math.log(tau)), "U": np.zeros((N_DEC, k))}


def probe_policy(weights, kind, delta, k):
    """A logistic regression of step 1 (features: conf[1:] and, for kind 'both', z) as a policy."""
    W = np.zeros((N_DEC, N_CONF))
    W[:, 1:] = weights[:, :N_CONF - 1]
    U = weights[:, N_CONF - 1:-1].copy() if kind == "both" else np.zeros((N_DEC, k))
    return {"W": W, "b": weights[:, -1] + delta, "U": U}


def copy_policy(policy):
    return {name: np.array(value, dtype=np.float64, copy=True) for name, value in policy.items()}


# ----------------------------------------------------------------------------- step 2: PPO
class Adam:
    def __init__(self, shapes, lr):
        self.lr, self.t = lr, 0
        self.m = [np.zeros(s) for s in shapes]
        self.v = [np.zeros(s) for s in shapes]

    def step(self, params, grads):  # gradient ascent
        self.t += 1
        for p, g, m, v in zip(params, grads, self.m, self.v):
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g * g
            p += self.lr * (m / (1 - 0.9 ** self.t)) / (np.sqrt(v / (1 - 0.999 ** self.t)) + 1e-8)


def collect(episodes, policy, rng, rollout_size):
    """Sample cycles with the stochastic policy until rollout_size decisions are collected.

    The reward of a cycle is 100 * (oracle cost-to-go here - time of this cycle - oracle cost-to-go
    at the next root): zero for the oracle's depth, negative by the lost time (in units of 10 ms)
    otherwise. It already contains the best possible future, so every decision of the cycle gets it
    as its return and no discounting over cycles is needed.
    """
    conf, zz, dec, act, logp, ret = [], [], [], [], [], []
    cycles, regret = 0, 0.0
    while len(act) < rollout_size:
        ep = episodes[rng.integers(len(episodes))]
        prob = _sigmoid(policy_logits(ep, policy))
        pos, n = 0, len(ep.next_roots)
        while pos < n:
            start, depth = len(act), 0
            while depth < N_DEC:
                p = float(prob[pos, depth])
                a = int(rng.random() < p)
                conf.append(ep.conf[pos, depth])
                zz.append(ep.z[pos])
                dec.append(depth)
                act.append(a)
                logp.append(math.log(max(p if a else 1.0 - p, 1e-12)))
                if not a:
                    break
                depth += 1
            nxt = int(ep.next_roots[pos, depth])
            reward = 100.0 * (ep.oracle_values[pos] - ep.cycle_times[pos, depth] - ep.oracle_values[nxt])
            ret.extend([reward] * (len(act) - start))
            regret -= reward
            cycles += 1
            pos = nxt
    return {"conf": np.asarray(conf, dtype=np.float64), "z": np.asarray(zz, dtype=np.float64),
            "dec": np.asarray(dec), "act": np.asarray(act, dtype=np.float64), "logp": np.asarray(logp),
            "ret": np.asarray(ret), "cycles": cycles, "regret_ms_per_cycle": 10.0 * regret / max(cycles, 1)}


def baseline(batch, use_hidden, ridge=1.0):
    """Linear value estimate of the return from the observation (ridge regression on the batch)."""
    cols = [batch["conf"], np.eye(N_DEC)[batch["dec"]]]
    if use_hidden and batch["z"].shape[1]:
        cols.append(batch["z"])
    phi = np.column_stack(cols)
    gram = phi.T @ phi + ridge * np.eye(phi.shape[1])
    return phi @ np.linalg.solve(gram, phi.T @ batch["ret"])


def train_ppo(episodes, validation, start, seed, args):
    """PPO from the policy `start` (the hidden state is used when start["U"] has columns)."""
    rng = np.random.default_rng(seed)
    policy = copy_policy(start)
    k = policy["U"].shape[1]
    use_hidden = k > 0
    params = [policy["W"], policy["b"], policy["U"]]
    opt = Adam([p.shape for p in params], args.lr)
    best, logs = None, []

    def snapshot(update):
        nonlocal best
        score = relative_speed(validation, lambda ep: policy_actions(ep, policy))
        if best is None or score > best["validation_vs_fixed20"]:
            best = {"policy": copy_policy(policy), "seed": seed, "update": update, "validation_vs_fixed20": score}
        return score

    logs.append({"update": 0, "validation_vs_fixed20": snapshot(0)})
    for update in range(1, args.updates + 1):
        batch = collect(episodes, policy, rng, args.rollout)
        adv = batch["ret"] - baseline(batch, use_hidden)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        n = len(adv)
        for _ in range(args.epochs):
            order = rng.permutation(n)
            for lo in range(0, n, args.minibatch):
                idx = order[lo:lo + args.minibatch]
                c, zb, d, a = batch["conf"][idx], batch["z"][idx], batch["dec"][idx], batch["act"][idx]
                logit = (c * policy["W"][d]).sum(axis=1) + policy["b"][d]
                if k:
                    logit = logit + (zb * policy["U"][d]).sum(axis=1)
                p = _sigmoid(logit)
                new_logp = np.log(np.maximum(np.where(a > 0, p, 1.0 - p), 1e-12))
                ratio = np.exp(new_logp - batch["logp"][idx])
                unclipped = ratio * adv[idx]
                clipped = np.clip(ratio, 1 - args.clip, 1 + args.clip) * adv[idx]
                # d/dlogit of min(unclipped, clipped) + entropy bonus
                coef = np.where(unclipped <= clipped, unclipped, 0.0) * (a - p)
                coef = coef - args.ent_coef * p * (1 - p) * logit
                m = len(idx)
                grad_w, grad_b, grad_u = np.zeros_like(policy["W"]), np.zeros_like(policy["b"]), np.zeros_like(policy["U"])
                np.add.at(grad_w, d, c * coef[:, None])
                np.add.at(grad_b, d, coef)
                if k:
                    np.add.at(grad_u, d, zb * coef[:, None])
                    grad_u = grad_u / m - args.weight_decay * policy["U"]
                opt.step(params, [grad_w / m, grad_b / m, grad_u])
        entry = {"update": update, "cycles": batch["cycles"], "regret_ms_per_cycle": batch["regret_ms_per_cycle"]}
        if update % args.val_every == 0 or update == args.updates:
            entry["validation_vs_fixed20"] = snapshot(update)
        logs.append(entry)
    name = "confidence + hidden" if use_hidden else "confidence"
    print(f"[hidden-ppo] ppo ({name}) seed={seed}: best validation/fixed20 = "
          f"{best['validation_vs_fixed20']:.4f} at update {best['update']}", flush=True)
    return best, logs


# ----------------------------------------------------------------------------- step 3: compare
def bootstrap_ratio(a, b, reps=2000, seed=0):
    """95% interval of mean(a) / mean(b) - 1 over prompts drawn with replacement (a, b paired)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(a), size=(reps, len(a)))
    vals = a[idx].mean(axis=1) / b[idx].mean(axis=1) - 1.0
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def compare(datasets, arms):
    """arms: name -> function(episode) -> final depth index per root. Rates are prompt tok/s.
    Plain ViSpec uses 30 candidates, which is outside the action set, so its time is the stored one."""
    rates = {"default": {ds: np.array([ep.n_out / ep.default for ep in eps]) for ds, eps in datasets.items()}}
    depths = {"default": [float(DEFAULT_DEPTH)] * sum(len(eps) for eps in datasets.values())}
    for name, fn in arms.items():
        rates[name], depths[name] = {}, []
        for ds, eps in datasets.items():
            acts = [fn(ep) for ep in eps]
            rates[name][ds] = np.array([ep.n_out / simulate(ep, a) for ep, a in zip(eps, acts)])
            depths[name] += [mean_depth(ep, a) for ep, a in zip(eps, acts)]
    out = {"prompts": {ds: len(eps) for ds, eps in datasets.items()}, "arms": {}, "pairs": {}}
    pooled = {name: np.concatenate(list(per.values())) for name, per in rates.items()}
    for name in rates:
        out["arms"][name] = {
            "mean_prompt_tok_s": float(pooled[name].mean()),
            "speedup_vs_default": float(pooled[name].mean() / pooled["default"].mean()),
            "mean_depth": float(np.mean(depths[name])),
            "by_dataset_speedup_vs_default": {ds: float(rates[name][ds].mean() / rates["default"][ds].mean())
                                              for ds in datasets},
        }
    for key in PAIRS:
        first, second = key.split("_vs_")
        if first in pooled and second in pooled:
            out["pairs"][key] = {"gain": float(pooled[first].mean() / pooled[second].mean() - 1.0),
                                 "ci95": bootstrap_ratio(pooled[first], pooled[second])}
    return out


NAMES = {"default": "기본 ViSpec (깊이 3, 후보 30)", "fixed20": "고정 (깊이 3, 후보 20)", "confidence": "확신도 규칙",
         "rule_conf": "지도학습 규칙 (확신도)", "rule_hidden": "지도학습 규칙 (확신도 + hidden state)",
         "ppo_conf": "PPO (확신도)", "ppo_hidden": "PPO (확신도 + hidden state)", "oracle": "사이클별 oracle (상한)"}
PAIRS = {"ppo_hidden_vs_ppo_conf": "PPO: hidden state 를 넣은 것 대 넣지 않은 것",
         "ppo_hidden_vs_confidence": "PPO (확신도 + hidden state) 대 확신도 규칙",
         "ppo_conf_vs_confidence": "PPO (확신도) 대 확신도 규칙",
         "ppo_hidden_vs_rule_hidden": "hidden state 를 넣었을 때: PPO 대 지도학습 규칙",
         "rule_hidden_vs_rule_conf": "지도학습 규칙: hidden state 를 넣은 것 대 넣지 않은 것",
         "rule_hidden_vs_confidence": "지도학습 규칙 (확신도 + hidden state) 대 확신도 규칙",
         "oracle_vs_confidence": "oracle 대 확신도 규칙 (남아 있는 여지)"}


def result_markdown(report):
    sig, test, setup = report["signal"], report["test"], report["setup"]
    lines = ["# hidden state 를 상태에 넣은 깊이 정책: 결과 (시뮬레이션)", "",
             "- 모든 속도는 trace 와 비용 모델로 계산한 시뮬레이션 값이다. GPU 실측이 아니다.",
             "- 문항: 학습 %d, 검증 %d, 테스트 %d. hidden state 는 %d 차원에서 %d 차원으로 줄였다 (학습 문항으로 맞춘 PCA, 분산의 %.0f%%)."
             % (setup["prompts"]["train"], setup["prompts"]["val"], setup["prompts"]["test"], setup["hidden_dim"],
                setup["pca"], 100 * setup["explained_variance"]),
             "- 확신도 규칙의 임계값은 검증 문항에서 고른 %s 이다." % setup["confidence_threshold"],
             "- PPO 는 확신도 규칙과 지도학습 규칙 가운데 검증에서 더 빠른 쪽에서 시작했다: 확신도만 볼 때 %s, hidden state 까지 볼 때 %s."
             % tuple({"confidence rule": "확신도 규칙", "supervised rule": "지도학습 규칙"}[setup["ppo_start"][n]]
                     for n in ("ppo_conf", "ppo_hidden")), "",
             "## 1. hidden state 가 수락 깊이를 더 잘 알려 주는가", "",
             "사후에 알 수 있는 정답을 결정 시점의 값으로 맞히는 정도다 (AUROC, 0.5 = 정보 없음). 다섯 번의 결정(깊이 1~5 뒤)의 평균이다.", "",
             "| 맞히려는 것 | 분할 | 확신도 그대로 | 확신도 특징 | hidden state | 둘 다 |", "|---|---|---|---|---|---|"]
    for target, title in (("accept", "더 깊은 트리가 토큰을 더 수락받는가"), ("oracle", "oracle 이 더 깊이 가는가")):
        for split in ("val", "test"):
            row = sig[target][split]
            cell = lambda k: "-" if row[k]["mean"] is None else "%.3f" % row[k]["mean"]  # noqa: E731
            lines.append("| %s | %s | %s | %s | %s | %s |" % (title, "검증" if split == "val" else "테스트",
                                                             cell("raw_confidence"), cell("conf"), cell("hidden"), cell("both")))
    lines += ["", "## 2. 테스트 문항의 처리량", "", "| 방법 | 문항당 tok/s 평균 | 기본 대비 | 평균 깊이 |", "|---|---|---|---|"]
    for name in NAMES:
        if name in test["arms"]:
            arm = test["arms"][name]
            lines.append("| %s | %.2f | %+.2f%% | %.2f |" % (NAMES[name], arm["mean_prompt_tok_s"],
                                                           100 * (arm["speedup_vs_default"] - 1), arm["mean_depth"]))
    lines += ["", "| 비교 | 처리량 차이 | 95% 구간 (문항 단위 부트스트랩) |", "|---|---|---|"]
    for key, title in PAIRS.items():
        if key in test["pairs"]:
            pair = test["pairs"][key]
            lines.append("| %s | %+.2f%% | %+.2f%% ~ %+.2f%% |" % (title, 100 * pair["gain"], 100 * pair["ci95"][0],
                                                                 100 * pair["ci95"][1]))
    lines += ["", "## 3. 데이터셋별 (기본 대비)", "",
              "| 방법 | " + " | ".join(test["prompts"]) + " |", "|---|" + "---|" * len(test["prompts"])]
    for name in NAMES:
        if name in test["arms"]:
            by = test["arms"][name]["by_dataset_speedup_vs_default"]
            lines.append("| %s | %s |" % (NAMES[name], " | ".join("%+.2f%%" % (100 * (by[ds] - 1)) for ds in test["prompts"])))
    lines += ["", "## 읽는 법", "",
              "- 1번 표에서 '둘 다' 가 '확신도 특징' 보다 높으면 hidden state 에 확신도에 없는 정보가 있다는 뜻이다.",
              "- 2번 표의 핵심은 'PPO: hidden state 를 넣은 것 대 넣지 않은 것' 이다. 구간이 0 을 포함하면 차이가 확인되지 않은 것이다.",
              "- 지도학습 규칙은 1번의 분류기('oracle 이 더 깊이 가는가')를 그대로 정책으로 쓴 것이다. 'PPO 대 지도학습 규칙' 이 0 근처면 강화학습이 더한 것이 없다는 뜻이다.",
              "- 실제 속도로 확인하려면 이 정책을 ViSpec 안에서 돌려 GPU 로 재야 한다. 이 실행에는 포함되지 않았다."]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--profile-root", type=Path, default=None)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pca", type=int, default=64, help="dimensions kept of the hidden state")
    parser.add_argument("--updates", type=int, default=60)
    parser.add_argument("--rollout", type=int, default=8192, help="decisions per PPO update")
    parser.add_argument("--val-every", type=int, default=2)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatch", type=int, default=256)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=1e-3, help="on the hidden-state weights")
    parser.add_argument("--l2", type=float, default=1.0, help="of the logistic regressions of step 1")
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    spec = json.loads(args.splits.read_text())["datasets"]
    data = load_episodes(args.run_root, args.profile_root or args.run_root, spec)
    train = flat(data["train"])
    hidden_dim = int(train[0].hidden.shape[1])
    proj = fit_projection(train, args.pca)
    for split in SPLITS:
        for ep in flat(data[split]):
            project(ep, proj)
    k = int(proj["components"].shape[0])
    print(f"[hidden-ppo] hidden state {hidden_dim} -> {k} dimensions "
          f"({100 * proj['explained_variance']:.0f}% of the variance, fitted on {proj['rows']} positions)", flush=True)

    # step 1: is the signal better?
    signal, probes = {}, {}
    for target in ("accept", "oracle"):
        probes[target] = fit_probes(train, target, l2=args.l2)
        signal[target] = signal_table(data, probes[target], target)
        row = signal[target]["test"]
        print(f"[hidden-ppo] signal ({target}), test AUROC: raw confidence {row['raw_confidence']['mean']:.3f}, "
              f"confidence features {row['conf']['mean']:.3f}, hidden {row['hidden']['mean']:.3f}, "
              f"both {row['both']['mean']:.3f}", flush=True)

    # baselines chosen on validation
    validation = data["val"]
    speed = lambda pol: relative_speed(validation, lambda ep: policy_actions(ep, pol))  # noqa: E731
    tau = max(CONFIDENCE_THRESHOLDS, key=lambda t: relative_speed(validation, lambda ep: confidence_actions(ep, t)))
    deltas = [round(x, 2) for x in np.arange(-3.0, 3.01, 0.25)]
    rules, offsets = {}, {}
    for kind in ("conf", "both"):  # the supervised rules: a classifier of step 1 plus an offset
        offsets[kind] = max(deltas, key=lambda d: speed(probe_policy(probes["oracle"][kind], kind, d, 0)))
        rules[kind] = probe_policy(probes["oracle"][kind], kind, offsets[kind], 0)

    # step 2: PPO without and with the hidden state, each from the better of its two starting points
    selected, history, starts = {}, {}, {}
    for name, kind, width in (("ppo_conf", "conf", 0), ("ppo_hidden", "both", k)):
        options = {"confidence rule": rule_policy(tau, width), "supervised rule": rules[kind]}
        starts[name] = max(options, key=lambda key: speed(options[key]))
        print(f"[hidden-ppo] {name} starts from the {starts[name]} "
              f"(validation/fixed20: " + ", ".join(f"{key} {speed(pol):.4f}" for key, pol in options.items()) + ")", flush=True)
        trials = []
        history[name] = {}
        for seed in seeds:
            best, logs = train_ppo(train, validation, options[starts[name]], seed, args)
            trials.append(best)
            history[name][str(seed)] = logs
        selected[name] = max(trials, key=lambda t: t["validation_vs_fixed20"])

    # step 3: compare on the test prompts
    arms = {
        "fixed20": lambda ep: np.full(len(ep.next_roots), DEFAULT_DEPTH - 1),
        "confidence": lambda ep: confidence_actions(ep, tau),
        "rule_conf": lambda ep: policy_actions(ep, rules["conf"]),
        "rule_hidden": lambda ep: policy_actions(ep, rules["both"]),
        "ppo_conf": lambda ep: policy_actions(ep, selected["ppo_conf"]["policy"]),
        "ppo_hidden": lambda ep: policy_actions(ep, selected["ppo_hidden"]["policy"]),
        "oracle": lambda ep: ep.optimal_actions,
    }

    report = {
        "setup": {"prompts": {split: len(flat(data[split])) for split in SPLITS}, "hidden_dim": hidden_dim, "pca": k,
                  "explained_variance": proj["explained_variance"], "confidence_threshold": tau,
                  "rule_offsets": offsets, "ppo_start": starts, "max_depth": MAX_DEPTH,
                  "candidate_budget": CANDIDATE_BUDGET, "seeds": seeds, "updates": args.updates,
                  "rollout_decisions": args.rollout, "lr": args.lr, "reward": "oracle regret per cycle (x100 s)",
                  "initialisation": "the better on validation of: confidence rule, supervised rule"},
        "signal": signal,
        "selected": {name: {"seed": s["seed"], "update": s["update"], "validation_vs_fixed20": s["validation_vs_fixed20"]}
                     for name, s in selected.items()},
        "history": history,
        "validation": compare(validation, arms),
        "test": compare(data["test"], arms),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(str(args.out / "summary.json"), report)
    np.savez(str(args.out / "policy_hidden.npz"), W=selected["ppo_hidden"]["policy"]["W"],
             b=selected["ppo_hidden"]["policy"]["b"], U=selected["ppo_hidden"]["policy"]["U"],
             pca_mean=proj["mean"], pca_scale=proj["scale"], pca_components=proj["components"], pca_zstd=proj["zstd"],
             conf_W=selected["ppo_conf"]["policy"]["W"], conf_b=selected["ppo_conf"]["policy"]["b"])
    text = result_markdown(report)
    (args.out / "RESULT.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"[hidden-ppo] wrote {args.out / 'RESULT.md'} and summary.json", flush=True)


if __name__ == "__main__":
    main()
