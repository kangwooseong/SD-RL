"""(b) Trace-PPO and a one-cycle supervised stopping policy at T = 1, vs the rule re-tuned at T = 1 (CPU only).

Decision and observations are those of results/2026-11-25_oracle_rl (vispec/rl/oracle_train.py):
after every draft expansion d = 1..5 the policy continues or stops (depth 1..6), with the
verification budget fixed at total_token 20; observation = oracle_policy.depth_features
(depth, best and runner-up cumulative log-probability of the new level, drop, context).
Only the episodes differ: they are built from the T = 1 traces (sampled continuation) and the
T = 1 cost matrix of sim_t1 (verify cost depends on accepted length and leaves).

Arms (selection on the validation split, report on test + unused):
  rule         confidence threshold re-selected at T = 1 on validation (oracle_train.CONFIDENCE_THRESHOLDS)
  rule_t0tau   the T = 0 threshold of the 11-25 run (0.1) applied at T = 1
  ppo_warm     oracle-reward PPO initialised at the T = 1 rule (oracle_train.train_one initial_threshold),
               >= 3 seeds, checkpoint = best validation over seeds and updates
  ppo_cold     the same from the default random initialisation, >= 300 updates
  supervised   one-cycle optimal stopping fitted by backward regression on exact labels
               (Longstaff-Schwartz): at expansion d, continue iff E[V_{d+1} - r_d | features] > margin,
               r_d = committed tokens - rho * cycle time (rho = train decode rate at fixed 20),
               V_{d+1} = value of the fitted rule from d + 1 on; ridge regression on [1, x, x^2]
               or [1, x] per depth; basis and margin selected on validation
  fixed20, default (3, 30), myopic clairvoyant (per cycle best tokens/s, knows the sample),
  DP clairvoyant (oracle_train optimal actions)
Paired, dataset-stratified bootstrap of mean per-prompt tok/s vs the rule (95% and 90% CI,
TOST +-1%), per dataset gains, and the depth-only planning share (DP vs myopic clairvoyant).

Usage (from /ceph_data/jsh030809/SD-RL):
  .venv/bin/python results/2026-12-08_vispec_rl_review/g1_t1/rl_t1.py --cost-source gpu4_t1 \
      --updates 300 --seeds 0,1,2 --out results/2026-12-08_vispec_rl_review/g1_t1/out/rl
"""

import argparse
import json
import math
import os
import sys
import time
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import sim_t1 as S  # noqa: E402
from vispec.motivation.simulate import Budgets  # noqa: E402
from vispec.rl import oracle_train as OT  # noqa: E402
from vispec.rl.oracle_policy import CANDIDATE_BUDGET, MAX_DEPTH  # noqa: E402

T0_THRESHOLD = 0.1  # validation-selected rule of results/2026-11-25_oracle_rl (T = 0)


def load_episode_t1(t1, cost, prefix):
    """oracle_train.load_episode with the T = 1 cost matrix of sim_t1."""
    tr = t1.trace
    S.attach_leaves(t1, list(range(1, MAX_DEPTH + 1)), [CANDIDATE_BUDGET, 30])
    b = Budgets.grid(range(1, MAX_DEPTH + 1), [CANDIDATE_BUDGET], tr.top_k)
    sim = S.SimTrace(t1, b, cost, prefix)
    last = tr.last_position
    pos = np.arange(last + 1)[:, None]
    accepted = sim.acc[: last + 1]
    next_roots = pos + accepted + 1
    terminal = next_roots > tr.limit
    if tr.eos_pos is not None:
        terminal |= pos + accepted >= tr.eos_pos
    next_roots = np.where(terminal, last + 1, next_roots)
    cycle_times = sim.C[: last + 1] + terminal * sim.tree[: last + 1]
    values, actions = OT.oracle_values(next_roots, cycle_times)
    d30 = S.SimTrace(t1, Budgets.from_pairs([(3, 30)], tr.top_k), cost, prefix)
    default = (d30.fixed(0)[1], 3)
    ep = OT.Episode(OT.trace_features(t1.path, tr), next_roots, cycle_times, accepted, actions, values,
                    tr.frontier[: last + 1, 1:MAX_DEPTH], prefix, last + 1, default, ())
    ep.fixed20 = OT.simulate(ep, np.full(len(next_roots), 2))
    ep.sample_id, ep.dataset, ep.split = str(tr.sample_id), t1.dataset, t1.split
    return ep


def load_data(run, datasets, cost_source, form, limit=None, splits=S.SPLITS):
    data = {"train": {}, "val": {}, "eval": {}}
    costs = {}
    for ds in datasets:
        cost = S.load_cost(ds, cost_source, run, form)
        costs[ds] = cost.to_dict()
        prefix_of = S.prefix_function(ds)
        traces = S.load_traces(run, ds, splits_path=splits, limit=limit)
        for k in data:
            data[k][ds] = []
        for t1 in traces:
            key = "eval" if t1.split in S.EVAL_SPLITS else t1.split
            data[key][ds].append(load_episode_t1(t1, cost, prefix_of(t1.trace)))
        print(f"[rl-t1] {ds}: " + ", ".join(f"{k}={len(v[ds])}" for k, v in data.items()), flush=True)
    for k in data:
        data[k] = {ds: eps for ds, eps in data[k].items() if eps}
    return data, costs


# --------------------------------------------------------------------------- supervised stopping
def basis(x, kind):
    if kind == "linear":
        return np.column_stack([np.ones(len(x)), x])
    return np.column_stack([np.ones(len(x)), x, x * x])


def local_rewards(ep, rho):
    pos = np.arange(ep.n_out)[:, None]
    credited = np.minimum(ep.n_accepted + 1, ep.n_out - pos)
    return credited - rho * ep.cycle_times  # [n, MAX_DEPTH], tokens


def fit_stopping(episodes, rho, kind, ridge=1e-3):
    feats = np.concatenate([ep.features for ep in episodes]).astype(np.float64)  # [N, MAX_DEPTH-1, F]
    r = np.concatenate([local_rewards(ep, rho) for ep in episodes])  # [N, MAX_DEPTH]
    V = r[:, MAX_DEPTH - 1].copy()
    coefs = [None] * (MAX_DEPTH - 1)
    for k in range(MAX_DEPTH - 2, -1, -1):  # decision after expansion k + 1
        X = basis(feats[:, k], kind)
        y = V - r[:, k]
        A = X.T @ X + ridge * len(X) * np.eye(X.shape[1])
        w = np.linalg.solve(A, X.T @ y)
        coefs[k] = w
        cont = X @ w > 0
        V = np.where(cont, V, r[:, k])
    return coefs


def stopping_actions(ep, coefs, kind, margin):
    cont = np.stack([basis(ep.features[:, k].astype(np.float64), kind) @ coefs[k] > margin
                     for k in range(MAX_DEPTH - 1)], axis=1)
    return OT.choose_actions(cont)


def train_supervised(train, val, rho):
    best = None
    trials = []
    for kind in ("linear", "quadratic"):
        coefs = fit_stopping(train, rho, kind)
        for margin in (-0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2, 0.4):
            score = OT.relative_speed(val, lambda ep: stopping_actions(ep, coefs, kind, margin))
            trials.append({"basis": kind, "margin": margin, "validation_vs_fixed20": score})
            if best is None or score > best["validation_vs_fixed20"]:
                best = {"basis": kind, "margin": margin, "validation_vs_fixed20": score,
                        "coefs": [c.tolist() for c in coefs]}
    return best, trials


# --------------------------------------------------------------------------- evaluation
def myopic_actions(ep):
    credited = np.minimum(ep.n_accepted + 1, ep.n_out - np.arange(ep.n_out)[:, None])
    return np.argmax(credited / ep.cycle_times, axis=1)


def evaluate(data_eval, arms):
    """arms: name -> function(ep) -> actions (or 'default'). Returns per-dataset speed arrays."""
    out = {}
    for ds, eps in data_eval.items():
        out[ds] = {}
        for name, fn in arms.items():
            if name == "default":
                walls = np.array([ep.default[0] for ep in eps])
            else:
                walls = np.array([OT.simulate(ep, fn(ep))[0] for ep in eps])
            out[ds][name] = {"speed": np.array([ep.n_out for ep in eps]) / walls, "wall": walls,
                             "prefix": np.array([ep.prefix for ep in eps]), "n": np.array([ep.n_out for ep in eps])}
    return out


def compare_to(res, arm, ref):
    groups = [(res[ds][arm]["speed"], res[ds][ref]["speed"]) for ds in res]
    pt, lo, hi, lo90, hi90 = S.strat_boot_ratio(groups)
    per = {ds: float(100 * (res[ds][arm]["speed"].mean() / res[ds][ref]["speed"].mean() - 1)) for ds in res}
    return {"pct": pt, "ci95": [lo, hi], "ci90": [lo90, hi90], "tost_1pct": bool(lo90 > -1 and hi90 < 1),
            "per_dataset": per}


def planning_share_depth(res):
    t_my = np.concatenate([res[ds]["myopic_clairvoyant"]["wall"] for ds in res])
    t_dp = np.concatenate([res[ds]["dp_clairvoyant"]["wall"] for ds in res])
    pre = np.concatenate([res[ds]["dp_clairvoyant"]["prefix"] for ds in res])
    return {"full_request_pct": float(100 * (t_my.sum() - t_dp.sum()) / t_my.sum()),
            "decode_pct": float(100 * ((t_my - pre).sum() - (t_dp - pre).sum()) / (t_my - pre).sum())}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--t1-run", default=S.T1_RUN)
    p.add_argument("--splits", default=S.SPLITS, help="split file (default: results/2026-11-25_oracle_rl/splits.json)")
    p.add_argument("--datasets", default=",".join(S.DATASETS))
    p.add_argument("--cost-source", default="gpu4_t1")
    p.add_argument("--form", default="auto", help="cost form for gpu4 sources: auto | base | ntok | ext | ext2")
    p.add_argument("--updates", type=int, default=300)
    p.add_argument("--warm-updates", type=int, default=0, help="default: --updates")
    p.add_argument("--rollout", type=int, default=1024)
    p.add_argument("--val-every", type=int, default=10)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--kinds", default="oracle", help="PPO rewards: oracle[,gain]")
    p.add_argument("--limit", type=int, default=0, help="traces per dataset (smoke)")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    import torch

    torch.set_num_threads(1)
    t_start = time.time()
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    data, costs = load_data(args.t1_run, datasets, args.cost_source, args.form, args.limit or None, args.splits)
    if not data["train"] or not data["val"] or not data["eval"]:
        raise SystemExit(f"need train, val and eval episodes, have {[(k, sum(map(len, v.values()))) for k, v in data.items()]}")
    train = [ep for eps in data["train"].values() for ep in eps]
    val = data["val"]
    print(f"[rl-t1] loaded in {time.time() - t_start:.0f}s", flush=True)

    threshold = max(OT.CONFIDENCE_THRESHOLDS,
                    key=lambda tau: OT.relative_speed(val, lambda ep: OT.confidence_actions(ep, tau)))
    rule_val = {tau: OT.relative_speed(val, lambda ep: OT.confidence_actions(ep, tau)) for tau in OT.CONFIDENCE_THRESHOLDS}
    print(f"[rl-t1] T=1 validation-selected threshold {threshold} ({rule_val})", flush=True)

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    ppo = {}
    history = {}
    for kind in [k.strip() for k in args.kinds.split(",") if k.strip()]:
        for init in ("warm", "cold"):
            ns = SimpleNamespace(updates=(args.warm_updates or args.updates) if init == "warm" else args.updates,
                                 rollout=args.rollout, val_every=args.val_every, lr=args.lr)
            trials = []
            for seed in seeds:
                t0 = time.time()
                best, logs = OT.train_one(train, val, kind, seed, ns, threshold if init == "warm" else None)
                trials.append(best)
                history[f"{kind}_{init}_s{seed}"] = {"best": best, "curve": [
                    {k: e[k] for k in ("update", "cycles", "validation_vs_fixed20", "reward_per_cycle") if k in e}
                    for e in logs]}
                print(f"[rl-t1] {kind}/{init} seed {seed}: best val {best['validation_vs_fixed20']:.4f} at update "
                      f"{best['update']} ({time.time() - t0:.0f}s)", flush=True)
            ppo[f"ppo_{init}" + ("" if kind == "oracle" else f"_{kind}")] = max(
                trials, key=lambda t: t["validation_vs_fixed20"])
    rho = sum(ep.n_out for ep in train) / sum(ep.fixed20[0] - ep.prefix for ep in train)
    sup, sup_trials = train_supervised(train, val, rho)
    sup_coefs = [np.asarray(c) for c in sup["coefs"]]
    print(f"[rl-t1] supervised stopping: {sup['basis']} margin {sup['margin']} val {sup['validation_vs_fixed20']:.4f}",
          flush=True)

    arms = {"default": "default", "fixed20": lambda ep: np.full(ep.n_out, 2),
            "rule": lambda ep: OT.confidence_actions(ep, threshold),
            "rule_t0tau": lambda ep: OT.confidence_actions(ep, T0_THRESHOLD),
            "supervised": lambda ep: stopping_actions(ep, sup_coefs, sup["basis"], sup["margin"]),
            "myopic_clairvoyant": myopic_actions, "dp_clairvoyant": lambda ep: ep.optimal_actions}
    for name, best in ppo.items():
        arms[name] = (lambda pol: (lambda ep: OT.policy_actions(ep, pol)))(best["policy"])
    res = evaluate(data["eval"], arms)
    val_scores = {name: OT.relative_speed(val, fn) for name, fn in arms.items() if name != "default"}
    table = {}
    for name in arms:
        if name == "rule":
            continue
        table[name] = {"vs_rule": compare_to(res, name, "rule"), "vs_default": compare_to(res, name, "default")}
    table["rule"] = {"vs_default": compare_to(res, "rule", "default")}
    agree = {}
    for name in [n for n in arms if n.startswith("ppo") or n == "supervised"]:
        same = tot = 0
        for eps in data["eval"].values():
            for ep in eps:
                a, r = arms[name](ep), arms["rule"](ep)
                same += int((a == r).sum())
                tot += len(a)
        agree[name] = same / max(tot, 1)
    summary = {
        "args": vars(args), "costs": costs, "threshold_t1": threshold, "rule_validation": rule_val,
        "eval_prompts": {ds: len(e) for ds, e in data["eval"].items()},
        "validation_vs_fixed20": val_scores, "ppo_selected": ppo, "supervised": {k: v for k, v in sup.items()},
        "supervised_trials": sup_trials, "rho_tok_per_s": float(rho), "eval": table,
        "decision_agreement_with_rule": agree, "planning_share_depth_only": planning_share_depth(res),
        "mean_tok_s": {ds: {a: float(v["speed"].mean()) for a, v in res[ds].items()} for ds in res},
        "seconds": time.time() - t_start}
    os.makedirs(args.out, exist_ok=True)
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1, default=float)
    json.dump(history, open(os.path.join(args.out, "curves.json"), "w"), default=float)
    lines = [f"T = 1 trace-PPO vs rule (threshold {threshold}), eval = test + unused "
             f"({sum(summary['eval_prompts'].values())} prompts), cost {args.cost_source}/{args.form}", "",
             "| arm | vs T=1 rule [95% CI] | 90% CI | TOST +-1% | vs default 3x30 | per dataset vs rule | val/fixed20 |",
             "|---|---|---|---|---|---|---|"]
    for name, row in table.items():
        vd = row["vs_default"]
        if "vs_rule" in row:
            vr = row["vs_rule"]
            per = ", ".join(f"{k[:6]} {v:+.2f}" for k, v in vr["per_dataset"].items())
            lines.append(f"| {name} | {vr['pct']:+.2f}% [{vr['ci95'][0]:+.2f}, {vr['ci95'][1]:+.2f}] | "
                         f"[{vr['ci90'][0]:+.2f}, {vr['ci90'][1]:+.2f}] | {'pass' if vr['tost_1pct'] else 'fail'} | "
                         f"{vd['pct']:+.2f}% | {per} | {val_scores.get(name, float('nan')):.4f} |")
        else:
            lines.append(f"| {name} | - | - | - | {vd['pct']:+.2f}% | - | {val_scores.get(name, float('nan')):.4f} |")
    ps = summary["planning_share_depth_only"]
    lines += ["", f"Depth-only planning share (DP vs myopic clairvoyant, eval): full {ps['full_request_pct']:.2f}%, "
              f"decode {ps['decode_pct']:.2f}%.",
              f"Decision agreement with the rule: " + ", ".join(f"{k} {v:.3f}" for k, v in agree.items()),
              f"PPO selected: " + ", ".join(f"{k} update {v['update']} (seed {v['seed']}, val {v['validation_vs_fixed20']:.4f})"
                                            for k, v in ppo.items()),
              f"Supervised: basis {sup['basis']}, margin {sup['margin']}, val {sup['validation_vs_fixed20']:.4f}; "
              f"rho {rho:.2f} tok/s", f"Total {summary['seconds']:.0f}s"]
    text = "\n".join(lines)
    open(os.path.join(args.out, "summary.md"), "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
