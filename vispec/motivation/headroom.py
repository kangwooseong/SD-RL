"""How much a dynamic budget could gain: simulation on the traces (numpy only).

All speeds here are simulated (trace + cost model) and are compared with the simulated
default configuration, never with a measured number. ``validate`` checks the simulator
against the measured sweep; report.py prints that check next to every simulated result.
"""

import glob
import os

import numpy as np

from .simulate import (ABSENT, Budgets, CostModel, accept_table, confidence_rule, load_trace, oracle,
                       prefix_base, rollout, rollout_time)
from .store import parse_config_key, read_jsonl


def load_traces(dataset_dir, limit=None):
    trace_dir = os.path.join(dataset_dir, "trace")
    rows = {}
    for path in sorted(glob.glob(os.path.join(trace_dir, "index*.jsonl"))):
        for row in read_jsonl(path):
            rows[str(row["sample_id"])] = row
    traces = []
    for sid, row in sorted(rows.items(), key=lambda kv: kv[1].get("index", 0)):
        path = os.path.join(trace_dir, row["file"])
        if os.path.exists(path):
            traces.append(load_trace(path, row))
        if limit and len(traces) >= limit:
            break
    return traces


def fit_cost(profile_rows):
    cycles = [c for row in profile_rows for c in row["cycles"]]
    return CostModel.fit(cycles)


def _speed_gain(speed, ref):
    return 100 * (float(speed.mean() / ref.mean()) - 1)


def _cross_fit(score_matrix, ref, n_folds=5, repeats=20, seed=0):
    """score_matrix [n_prompts, n_candidates] speeds; pick the best candidate on the
    training folds, score it on the held-out fold. Returns (gain %, pick frequencies)."""
    rng = np.random.default_rng(seed)
    n = score_matrix.shape[0]
    n_folds = max(2, min(n_folds, n))
    num = den = 0.0
    picks = np.zeros(score_matrix.shape[1])
    for _ in range(repeats):
        perm = rng.permutation(n)
        for f in range(n_folds):
            test = perm[f::n_folds]
            train = np.setdiff1d(perm, test)
            j = int(np.argmax(score_matrix[train].mean(axis=0)))
            picks[j] += 1
            num += score_matrix[test, j].sum()
            den += ref[test].sum()
    return 100 * (num / den - 1), picks / picks.sum()


class DatasetSim:
    """Simulated generations of one dataset for a set of budgets.

    budgets  every (depth, total_token) that is simulated (may exceed the RL action space)
    action   boolean mask over budgets: the planned RL action space
    """

    def __init__(self, name, traces, cost, prefix_of, budgets, action, default):
        self.name, self.traces, self.cost, self.budgets = name, traces, cost, budgets
        self.action = np.asarray(action, dtype=bool)
        self.default = budgets.index(*default)
        self.prefix = np.array([prefix_of(t) for t in traces])
        self.acc = [accept_table(t, budgets) for t in traces]
        n, c = len(traces), len(budgets)
        self.time = np.zeros((n, c))
        self.n_out = np.zeros((n, c))
        self.cycles = np.zeros((n, c))
        for i, (t, acc) in enumerate(zip(traces, self.acc)):
            for j in range(c):
                ro = rollout(t, acc, np.full(acc.shape[0], j))
                self.time[i, j] = rollout_time(t, ro, budgets, cost, self.prefix[i])
                self.n_out[i, j] = ro.n_out
                self.cycles[i, j] = ro.cycles
        self.speed = self.n_out / self.time  # [prompts, budgets]
        self.ref = self.speed[:, self.default]

    # ------------------------------------------------------------------ fixed budgets
    def fixed_table(self):
        keys = self.budgets.keys()
        out = []
        for j, key in enumerate(keys):
            out.append({
                "config": key, "depth": int(self.budgets.depth[j]),
                "total_token": int(self.budgets.total_token[j]),
                "in_action_space": bool(self.action[j]),
                "tokens_per_s": float(self.speed[:, j].mean()),
                "gain_vs_default_pct": _speed_gain(self.speed[:, j], self.ref),
                "tokens_per_cycle": float(self.n_out[:, j].sum() / self.cycles[:, j].sum()),
                "cycles_per_prompt": float(self.cycles[:, j].mean()),
            })
        return out

    def _dynamic(self, tables, final_tree):
        """Speeds [prompts] of a policy given as one position table per prompt."""
        speed, rollouts = np.zeros(len(self.traces)), []
        for i, (t, acc) in enumerate(zip(self.traces, self.acc)):
            ro = rollout(t, acc, tables[i])
            tt = rollout_time(t, ro, self.budgets, self.cost, self.prefix[i], final_tree)
            speed[i] = ro.n_out / tt
            rollouts.append(ro)
        return speed, rollouts

    def oracle(self, allowed):
        """Per-cycle hindsight oracle restricted to the budgets in ``allowed`` (indices)."""
        allowed = np.asarray(allowed)
        final = float(self.cost.tree_part(self.budgets.depth[allowed], self.budgets.size[allowed]).min())
        tables = []
        for t, acc in zip(self.traces, self.acc):
            best, _ = oracle(t, acc, self.budgets, self.cost, allowed)
            tables.append(best)
        return self._dynamic(tables, final)

    def rule(self, total_token, log_tau, max_depth):
        tables = [confidence_rule(t, self.budgets, total_token, log_tau, max_depth) for t in self.traces]
        return self._dynamic(tables, None)

    # ------------------------------------------------------------------ the ladder
    def ladder(self, taus=(0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7), seed=0):
        """Throughput of increasingly informed budget choices, relative to the default."""
        b, act = self.budgets, np.flatnonzero(self.action)
        d0, n0 = int(b.depth[self.default]), int(b.total_token[self.default])
        rows = []

        def add(name, kind, speed, **extra):
            rows.append({"name": name, "kind": kind, "tokens_per_s": float(speed.mean()),
                         "gain_vs_default_pct": _speed_gain(speed, self.ref), **extra})

        add(f"default ({d0}, {n0})", "fixed", self.ref)
        # one fixed budget for the dataset
        best = act[int(np.argmax(self.speed[:, act].mean(axis=0)))]
        cv_gain, picks = _cross_fit(self.speed[:, act], self.ref, seed=seed)
        add("best fixed budget (this dataset)", "fixed", self.speed[:, best],
            config=b.keys()[best], cross_fitted_gain_pct=cv_gain)
        # causal rule on the draft's own confidence (depth only, size fixed)
        max_depth = int(b.depth[act].max())
        sizes = sorted({int(n) for n in b.total_token[act]})
        cand, cand_speed = [], []
        for n in sizes:
            for tau in taus:
                speed, _ = self.rule(n, float(np.log(tau)), max_depth)
                cand.append((n, tau))
                cand_speed.append(speed)
        cand_speed = np.stack(cand_speed, axis=1)
        j = int(np.argmax(cand_speed.mean(axis=0)))
        cv_gain, _ = _cross_fit(cand_speed, self.ref, seed=seed)
        add("confidence-threshold depth rule", "causal", cand_speed[:, j],
            total_token=cand[j][0], tau=cand[j][1], cross_fitted_gain_pct=cv_gain)
        # hindsight choices
        add("best fixed budget per prompt (oracle)", "oracle", self.speed[:, act].max(axis=1))
        same_depth = act[b.depth[act] == d0]
        same_size = act[b.total_token[act] == n0]
        speed, _ = self.oracle(same_depth)
        add(f"per-cycle oracle, size only (depth {d0})", "oracle", speed)
        speed, _ = self.oracle(same_size)
        add(f"per-cycle oracle, depth only (size {n0})", "oracle", speed)
        speed, ros = self.oracle(act)
        add("per-cycle oracle, depth and size", "oracle", speed)
        if not self.action.all():
            speed_ext, _ = self.oracle(np.arange(len(b)))
            best_ext = int(np.argmax(self.speed.mean(axis=0)))
            add("best fixed budget (extended space)", "fixed", self.speed[:, best_ext],
                config=b.keys()[best_ext])
            add("per-cycle oracle (extended space)", "oracle", speed_ext)
        return rows, ros

    def oracle_behaviour(self, rollouts):
        """What the joint per-cycle oracle chooses, and how much of it varies inside a prompt."""
        b = self.budgets
        depth = [b.depth[ro.actions] for ro in rollouts]
        total = [b.total_token[ro.actions] for ro in rollouts]
        all_d, all_n = np.concatenate(depth), np.concatenate(total)
        d_vals, n_vals = np.unique(b.depth[self.action]), np.unique(b.total_token[self.action])
        per_prompt = np.array([d.mean() for d in depth])
        within = float(np.mean([d.var() for d in depth]))
        between = float(per_prompt.var())
        return {
            "depth_values": [int(v) for v in d_vals],
            "depth_share": [float((all_d == v).mean()) for v in d_vals],
            "size_values": [int(v) for v in n_vals],
            "size_share": [float((all_n == v).mean()) for v in n_vals],
            "mean_depth": float(all_d.mean()), "mean_total_token": float(all_n.mean()),
            "per_prompt_mean_depth": {"mean": float(per_prompt.mean()), "std": float(per_prompt.std()),
                                      "min": float(per_prompt.min()), "max": float(per_prompt.max())},
            # share of the oracle-depth variance that lives inside a prompt (cycle to cycle)
            "depth_variance_within_prompt_share": within / (within + between + 1e-12),
            "per_prompt_mean_depth_values": [float(v) for v in per_prompt],
        }

    # ------------------------------------------------------------------ predictability
    def position_stats(self):
        """Draft quality per position, and how well the draft's own confidence predicts it."""
        top1_ok, any_ok, conf, path_len, conf3 = [], [], [], [], []
        for t in self.traces:
            last = t.last_position + 1
            r = t.ranks[:last]
            top1_ok.append(r[:, 0, 0] == 0)
            any_ok.append(r[:, 0, 0] != ABSENT)
            path_len.append((r[:, :, t.dmax] != ABSENT).sum(axis=1))
            conf.append(t.frontier[:last, 0])
            conf3.append(t.frontier[:last, min(3, t.dmax)])
        top1_ok, any_ok = np.concatenate(top1_ok), np.concatenate(any_ok)
        conf, path_len, conf3 = np.concatenate(conf), np.concatenate(path_len), np.concatenate(conf3)
        return {
            "positions": int(len(conf)),
            "first_token_top1_correct": float(top1_ok.mean()),
            "first_token_in_top_k": float(any_ok.mean()),
            "mean_path_length_full_tree": float(path_len.mean()),
            "auroc_confidence_predicts_top1_correct": auroc(conf, top1_ok),
            "auroc_depth3_confidence_predicts_path_ge_4": auroc(conf3, path_len >= 4),
            "spearman_confidence_vs_path_length": spearman(conf, path_len),
        }

    def prompt_features(self, rollouts=None):
        """Per-prompt targets and features for the probe (see probe.py)."""
        out = []
        ro_default = [rollout(t, acc, np.full(acc.shape[0], self.default))
                      for t, acc in zip(self.traces, self.acc)]
        act = np.flatnonzero(self.action)
        for i, t in enumerate(self.traces):
            img = t.info.get("image", {})
            row = {
                "sample_id": t.sample_id, "dataset": self.name,
                "prompt_len": t.prompt_len, "n_img": t.n_img, "text_len": t.prompt_len - t.n_img,
                "n_out": int(ro_default[i].n_out),
                "accepted_per_cycle_default": float(ro_default[i].accepted.mean()),
                "best_fixed_depth": int(self.budgets.depth[act[int(np.argmax(self.speed[i, act]))]]),
                "entropy": img.get("entropy"), "edge_density": img.get("edge_density"),
                "width": img.get("width"), "height": img.get("height"),
            }
            if rollouts is not None:
                row["oracle_mean_depth"] = float(self.budgets.depth[rollouts[i].actions].mean())
            out.append(row)
        return out


# --------------------------------------------------------------------------- validation
def _accept_match(sim, meas):
    """Same cycles; the last measured cycle may also count tokens accepted after an EOS."""
    if len(sim) != len(meas):
        return False
    return bool(np.array_equal(sim[:-1], meas[:-1]) and sim[-1] <= meas[-1])


def validate(sim, sweep):
    """Compare the simulator with the measured sweep on the configurations both have."""
    by_id = {str(r["sample_id"]): r for r in sweep.rows}
    keys = [k for k in sim.budgets.keys() if k in sweep.speed]
    idx = [sim.budgets.index(*parse_config_key(k)[:2]) for k in keys]
    runs = same_out = acc_ok = cyc_ok = 0
    t_err = []
    sim_speed = {k: [] for k in keys}
    meas_speed = {k: [] for k in keys}
    for i, t in enumerate(sim.traces):
        row = by_id.get(t.sample_id)
        if row is None:
            continue
        for k, j in zip(keys, idx):
            run = row["runs"][k]
            out = np.asarray(row["outputs"][run["out"]])
            runs += 1
            m = min(len(out), len(t.greedy))
            if not np.array_equal(out[:m], t.greedy[:m]):
                continue  # the generation itself differs (half-precision near-ties)
            same_out += 1
            ro = rollout(t, sim.acc[i], np.full(sim.acc[i].shape[0], j))
            acc_ok += _accept_match(ro.accepted, np.asarray(run["accept"]))
            cyc_ok += ro.cycles == run["cycles"]
            t_err.append(sim.time[i, j] / run["wall"] - 1)
            sim_speed[k].append(sim.speed[i, j])
            meas_speed[k].append(run["n_out"] / run["wall"])
    keys = [k for k in keys if sim_speed[k]]
    if not keys or not same_out:
        return None
    s = np.array([np.mean(sim_speed[k]) for k in keys])
    m = np.array([np.mean(meas_speed[k]) for k in keys])
    default = sim.budgets.keys()[sim.default]
    out = {
        "runs_compared": int(runs), "runs_with_same_output": int(same_out),
        "accept_sequence_match": acc_ok / same_out, "cycle_count_match": cyc_ok / same_out,
        "time_error_mean_pct": 100 * float(np.mean(t_err)),
        "time_error_abs_mean_pct": 100 * float(np.mean(np.abs(t_err))),
        "config_speed_mape_pct": 100 * float(np.mean(np.abs(s / m - 1))),
        "config_speed_spearman": spearman(s, m),
        "configs": [{"config": k, "sim_tokens_per_s": float(a), "measured_tokens_per_s": float(b)}
                    for k, a, b in zip(keys, s, m)],
    }
    if default in keys:
        d = keys.index(default)
        gs, gm = 100 * (s / s[d] - 1), 100 * (m / m[d] - 1)
        out["gain_vs_default_abs_error_pct_points"] = float(np.mean(np.abs(gs - gm)))
        out["gain_vs_default_max_error_pct_points"] = float(np.max(np.abs(gs - gm)))
        out["best_config_sim"] = keys[int(np.argmax(s))]
        out["best_config_measured"] = keys[int(np.argmax(m))]
    return out


# --------------------------------------------------------------------------- small statistics
def _rank(x):
    """Average ranks (ties share their mean rank)."""
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    ranks[order] = np.arange(len(x))
    uniq, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.zeros(len(uniq))
    np.add.at(sums, inv, ranks)
    return sums[inv] / counts[inv]


def spearman(x, y):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(_rank(x), _rank(y))[0, 1])


def auroc(score, label):
    """Probability that a positive has a higher score than a negative."""
    label = np.asarray(label, dtype=bool)
    n_pos, n_neg = int(label.sum()), int((~label).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    r = _rank(score)
    return float((r[label].sum() - n_pos * (n_pos - 1) / 2) / (n_pos * n_neg))


def build_sim(name, dataset_dir, profile_rows, sim_depths, sim_sizes, action_depths, action_sizes,
              default=(3, 30), cost=None, limit=None):
    """Load traces + cost model of one dataset and simulate every fixed budget."""
    traces = load_traces(dataset_dir, limit)
    if not traces:
        return None
    if cost is None:
        cost = fit_cost(profile_rows)
    dmax = min(t.dmax for t in traces)
    depths = [d for d in sim_depths if d <= dmax]
    budgets = Budgets.grid(depths, sim_sizes, traces[0].top_k)
    action = np.isin(budgets.depth, action_depths) & np.isin(budgets.total_token, action_sizes)
    per_sample, fallback = prefix_base(profile_rows, cost)
    prefix_of = lambda t: per_sample.get(t.sample_id, fallback(t.prompt_len))
    return DatasetSim(name, traces, cost, prefix_of, budgets, action, default)
