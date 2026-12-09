"""E3 (CPU only, read-only on the project): numbers for the ViSpec RL appendix tables.

Computes from the recorded T=0 traces, the stored policies and the stored live measurements:
  ladder      motivation simulator, 100 prompts per dataset: CV-best fixed budget, CV confidence
              rule, one-cycle (myopic) clairvoyant, DP hindsight oracle (36-budget space and
              depth-only at size 30), extended-space DP oracle
  rlsim       RL-episode simulator of the 11-25 runs (cost model fit on the train split) on the
              71-prompt test split: rule, warm-start PPO, random-init PPO, value policies,
              clairvoyant arms
  planning    planning share = DP oracle vs one-cycle clairvoyant (same action space)
  sim_live    simulator vs live on the 71 test prompts (rule, PPO)
  t1          clairvoyant depth-shrink bound at T=0 and T=1 (checklist logs)
All intervals are prompt-level paired percentile bootstraps (NBOOT resamples). No checkpoint,
threshold or hyperparameter is selected here; every policy is loaded as it was selected on the
11-25 validation split (or on validation inside the re-run cold-start probe).

Usage: python e3_compute.py <out_json> <cold_probe_stdout>
"""
import glob
import json
import math
import os
import sys
import time

ROOT = "/ceph_data/jsh030809/SD-RL"
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

DATASETS = ("coco_caption", "sqa", "textvqa", "docvqa")
NBOOT = 10000
TAUS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7)  # as in vispec/motivation/headroom.py ladder()


# ----------------------------------------------------------------------------- bootstrap helpers
def boot_index(n, seed, nboot=NBOOT):
    return np.random.default_rng(seed).integers(0, n, size=(nboot, n))


def gain(a, b, idx):
    """100 * (mean(a) / mean(b) - 1), paired percentile CI and the replicate vector."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    reps = 100 * (a[idx].mean(axis=1) / b[idx].mean(axis=1) - 1)
    return {"pct": float(100 * (a.mean() / b.mean() - 1)), "ci95": pct_ci(reps), "_reps": reps}


def pct_ci(reps):
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return [float(lo), float(hi)]


def mean_over(entries):
    """Unweighted mean over datasets; datasets were resampled independently (stratified)."""
    reps = np.mean([e["_reps"] for e in entries], axis=0)
    return {"pct": float(np.mean([e["pct"] for e in entries])), "ci95": pct_ci(reps), "_reps": reps}


def strip(x):
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if not k.startswith("_")}
    if isinstance(x, (list, tuple)):
        return [strip(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def share_stats(t_long, t_short, pre, n_long, n_short, idx):
    """Planning share S: how much shorter the DP oracle is than the one-cycle clairvoyant.
    full: request time; decode: request time minus the policy-independent prefix;
    per_token: decode time per output token (the two rollouts can end at different n_out)."""
    tl, ts, pre = np.asarray(t_long), np.asarray(t_short), np.asarray(pre)
    nl, ns = np.asarray(n_long, float), np.asarray(n_short, float)

    def full(i):
        return 100 * (tl[i].sum(-1) - ts[i].sum(-1)) / tl[i].sum(-1)

    def decode(i):
        a, b = (tl - pre)[i].sum(-1), (ts - pre)[i].sum(-1)
        return 100 * (a - b) / a

    def per_token(i):
        a = (tl - pre)[i].sum(-1) / nl[i].sum(-1)
        b = (ts - pre)[i].sum(-1) / ns[i].sum(-1)
        return 100 * (1 - b / a)

    allidx = np.arange(len(tl))
    out = {}
    for name, fn in (("full_request", full), ("decode_only", decode), ("decode_per_token", per_token)):
        reps = fn(idx)
        out[name] = {"pct": float(fn(allidx)), "ci95": pct_ci(reps), "_reps": reps}
    out["same_n_out_share"] = float(np.mean(nl == ns))
    out["prompts"] = int(len(tl))
    return out


# ----------------------------------------------------------------------------- (a, b) motivation simulator
def greedy_tables(sim, allowed):
    """One-cycle clairvoyant: per root, the budget with the best (accepted + 1) / cycle time.
    Copied from evidence/planning_share/planning_share_v2.py."""
    b, c = sim.budgets, sim.cost
    d, m = b.depth[allowed], b.size[allowed]
    out = []
    for t, acc in zip(sim.traces, sim.acc):
        a = acc[:, allowed]
        p = np.arange(acc.shape[0])[:, None]
        cyc = c.tree_part(d, m)[None, :] + c.verify(m[None, :], t.prompt_len + p) + c.draft(0, 0, a + 1)
        out.append(allowed[np.argmax((a + 1) / cyc, axis=1)])
    return out


def cv_per_prompt(score, ref, n_folds=5, repeats=20, seed=0):
    """Same folds and selection as headroom._cross_fit, keeping the held-out speed per prompt."""
    rng = np.random.default_rng(seed)
    n = score.shape[0]
    n_folds = max(2, min(n_folds, n))
    held, cnt = np.zeros(n), np.zeros(n)
    picks = np.zeros(score.shape[1])
    for _ in range(repeats):
        perm = rng.permutation(n)
        for f in range(n_folds):
            test = perm[f::n_folds]
            train = np.setdiff1d(perm, test)
            j = int(np.argmax(score[train].mean(axis=0)))
            picks[j] += 1
            held[test] += score[test, j]
            cnt[test] += 1
    return held / cnt, picks / picks.sum()


def motivation_part(log):
    from vispec.motivation.headroom import _cross_fit, build_sim
    from vispec.motivation.store import read_jsonl

    res = {}
    for k, ds in enumerate(DATASETS):
        t0 = time.time()
        rows = read_jsonl(f"{ROOT}/vispec_data/motivation/main/{ds}/cycles.jsonl")
        # Same call as evidence/sim_vs_live/ladder_by_draft.py (motivation source) -> 11-23 ladder.
        sim = build_sim(ds, f"{ROOT}/vispec_data/motivation/main/{ds}", rows, list(range(1, 9)),
                        list(range(10, 90, 10)), list(range(1, 7)), list(range(10, 70, 10)), (3, 30))
        b = sim.budgets
        act = np.flatnonzero(sim.action)
        allb = np.arange(len(b))
        size30 = act[b.total_token[act] == 30]
        ref = sim.ref
        n = len(sim.traces)
        idx = boot_index(n, seed=100 + k)
        arms, meta = {}, {}
        # fixed budgets
        best = act[int(np.argmax(sim.speed[:, act].mean(axis=0)))]
        arms["fixed_best_insample"] = sim.speed[:, best]
        cv_speed, picks = cv_per_prompt(sim.speed[:, act], ref)
        cv_check, _ = _cross_fit(sim.speed[:, act], ref, seed=0)
        arms["fixed_cv"] = cv_speed
        meta["fixed_best_insample_config"] = b.keys()[best]
        meta["fixed_cv_pick_frequencies"] = {b.keys()[act[j]]: float(p) for j, p in enumerate(picks) if p > 0}
        meta["fixed_cv_check_headroom_cross_fit_pct"] = float(cv_check)
        # confidence-threshold rule: grid as in headroom.ladder()
        max_depth = int(b.depth[act].max())
        sizes = sorted({int(x) for x in b.total_token[act]})
        cand, cand_speed = [], []
        for size in sizes:
            for tau in TAUS:
                speed, _ = sim.rule(size, float(np.log(tau)), max_depth)
                cand.append((size, tau))
                cand_speed.append(speed)
        cand_speed = np.stack(cand_speed, axis=1)
        j = int(np.argmax(cand_speed.mean(axis=0)))
        arms["rule_insample"] = cand_speed[:, j]
        rule_cv, rule_picks = cv_per_prompt(cand_speed, ref)
        rule_check, _ = _cross_fit(cand_speed, ref, seed=0)
        arms["rule_cv"] = rule_cv
        meta["rule_insample_config"] = {"total_token": cand[j][0], "tau": cand[j][1]}
        meta["rule_cv_pick_frequencies"] = {f"n{cand[i][0]}_tau{cand[i][1]}": float(p)
                                            for i, p in enumerate(rule_picks) if p > 0}
        meta["rule_cv_check_headroom_cross_fit_pct"] = float(rule_check)
        # hindsight arms
        arms["best_fixed_per_prompt_oracle"] = sim.speed[:, act].max(axis=1)
        rollouts = {}
        for name, allowed in (("36", act), ("depth_only_size30", size30), ("extended", allb)):
            final = float(sim.cost.tree_part(b.depth[allowed], b.size[allowed]).min())
            sp_dp, ro_dp = sim.oracle(allowed)
            sp_gr, ro_gr = sim._dynamic(greedy_tables(sim, allowed), final)
            arms[f"dp_oracle_{name}"] = sp_dp
            arms[f"one_cycle_clairvoyant_{name}"] = sp_gr
            rollouts[name] = (sp_dp, ro_dp, sp_gr, ro_gr)
        meta["extended_space"] = {"budgets": int(len(b)), "max_depth": int(b.depth.max()),
                                  "max_total_token": int(b.total_token.max())}
        meta["action_space_budgets"] = int(len(act))
        meta["default_tokens_per_s"] = float(ref.mean())
        meta["prompts"] = n
        gains = {name: gain(sp, ref, idx) for name, sp in arms.items()}
        # share of the DP-oracle-over-rule gap that the one-cycle clairvoyant already captures
        g = {name: gains[name]["_reps"] for name in gains}
        p = {name: gains[name]["pct"] for name in gains}
        frac_reps = 100 * (g["one_cycle_clairvoyant_36"] - g["rule_cv"]) / (g["dp_oracle_36"] - g["rule_cv"])
        captured = {"pct": float(100 * (p["one_cycle_clairvoyant_36"] - p["rule_cv"]) / (p["dp_oracle_36"] - p["rule_cv"])),
                    "ci95": pct_ci(frac_reps), "_reps": frac_reps}
        planning = {}
        for name, (sp_dp, ro_dp, sp_gr, ro_gr) in rollouts.items():
            n_dp = np.array([r.n_out for r in ro_dp], float)
            n_gr = np.array([r.n_out for r in ro_gr], float)
            st = share_stats(n_gr / sp_gr, n_dp / sp_dp, sim.prefix, n_gr, n_dp, idx)
            st["cycles_per_prompt"] = {"dp": float(np.mean([r.cycles for r in ro_dp])),
                                       "one_cycle": float(np.mean([r.cycles for r in ro_gr])),
                                       "default": float(sim.cycles[:, sim.default].mean())}
            planning[name] = st
        res[ds] = {"meta": meta, "gains_vs_default": gains, "one_cycle_share_of_dp_minus_rule_gap": captured,
                   "planning_share": planning,
                   "_speeds": {name: np.asarray(v) for name, v in arms.items()}, "_ref": ref}
        log(f"[ladder] {ds} n={n} " + " ".join(f"{k2}={v['pct']:+.2f}" for k2, v in gains.items())
            + f" | S36 full {planning['36']['full_request']['pct']:.2f} tok {planning['36']['decode_per_token']['pct']:.2f}"
            + f" | Sd30 full {planning['depth_only_size30']['full_request']['pct']:.2f}"
            + f" [{time.time() - t0:.0f}s]")
    # unweighted mean over datasets (stratified bootstrap: datasets resampled independently)
    pooled = {}
    for name in res[DATASETS[0]]["gains_vs_default"]:
        pooled[name] = mean_over([res[ds]["gains_vs_default"][name] for ds in DATASETS])
    pooled_plan = {}
    for space in res[DATASETS[0]]["planning_share"]:
        pooled_plan[space] = {m: mean_over([res[ds]["planning_share"][space][m] for ds in DATASETS])
                              for m in ("full_request", "decode_only", "decode_per_token")}
    pooled_captured = mean_over([res[ds]["one_cycle_share_of_dp_minus_rule_gap"] for ds in DATASETS])
    return {"per_dataset": res, "mean_over_datasets": {"gains_vs_default": pooled, "planning_share": pooled_plan,
                                                        "one_cycle_share_of_dp_minus_rule_gap": pooled_captured}}


# ----------------------------------------------------------------------------- RL-episode simulator (11-25)
def parse_probe_policy(path):
    """Best (validation-selected) policy printed by evidence/c2_coldstart/cold_probe.py."""
    for line in open(path):
        if line.startswith("train ") and "best " in line:
            best = line.split("best ", 1)[1].strip()
            weights = json.loads(best.split('"weights": ', 1)[1].split("]", 1)[0] + "]")
            bias = float(best.split('"bias": ', 1)[1].split("}", 1)[0])
            update = int(best.split('"update": ', 1)[1].split(",", 1)[0])
            val = float(best.split('"validation_vs_fixed20": ', 1)[1].split("}", 1)[0])
            return {"weights": weights, "bias": bias}, update, val
    raise ValueError(f"no policy in {path}")


def rlsim_part(log, probe_path):
    from pathlib import Path

    from vispec.rl import oracle_train as ot
    from vispec.rl import value_train as vt

    split = json.load(open(f"{ROOT}/results/2026-11-25_oracle_rl/splits.json"))["datasets"]
    t0 = time.time()
    data = ot.load_episodes(Path(f"{ROOT}/vispec_data/motivation/main"), split)
    warm = json.load(open(f"{ROOT}/vispec_data/oracle_rl/20261125/train_warm/policies.json"))
    cold = json.load(open(f"{ROOT}/vispec_data/oracle_rl/20261125/train/policies.json"))
    probe_policy, probe_update, probe_val = parse_probe_policy(probe_path)
    thr = warm["confidence_threshold"]
    arms = {
        "default_3x30": None, "fixed20_d3": None,
        "rule_tau0.1_b20": lambda ep: ot.confidence_actions(ep, thr),
        "warm_oracle_ppo": lambda ep: ot.policy_actions(ep, warm["policies"]["oracle"]),
        "warm_gain_ppo": lambda ep: ot.policy_actions(ep, warm["policies"]["gain"]),
        "cold1125_oracle_ppo": lambda ep: ot.policy_actions(ep, cold["policies"]["oracle"]),
        "cold1125_gain_ppo": lambda ep: ot.policy_actions(ep, cold["policies"]["gain"]),
        "cold_probe_oracle_ppo_u%d" % probe_update: lambda ep: ot.policy_actions(ep, probe_policy),
        "dp_clairvoyant_depth_b20": lambda ep: ep.optimal_actions,
        "one_cycle_clairvoyant_depth_b20": lambda ep: np.argmax((ep.n_accepted + 1) / ep.cycle_times, axis=1),
    }
    log(f"[rlsim] loaded 11-25 episodes in {time.time() - t0:.1f}s; rule threshold {thr}; "
        f"probe policy update {probe_update} (validation/fixed20 {probe_val:.4f})")

    def run_split(name):
        out = {}
        for ds in DATASETS:
            eps = data[name][ds]
            walls = {a: [] for a in arms}
            for ep in eps:
                for a, fn in arms.items():
                    if a == "default_3x30":
                        w = ep.default[0]
                    elif a == "fixed20_d3":
                        w = ep.fixed20[0]
                    else:
                        w = ot.simulate(ep, fn(ep))[0]
                    walls[a].append(w)
            out[ds] = {"ids": [str(s) for s in split[ds][name]],
                       "n_out": np.array([ep.n_out for ep in eps], float),
                       "prefix": np.array([ep.prefix for ep in eps], float),
                       "walls": {a: np.array(v) for a, v in walls.items()}}
        return out

    test = run_split("test")
    # value policies (11-27) on the same test split, with their own 16-action menu
    t1 = time.time()
    vdata = vt.load_data(Path(f"{ROOT}/vispec_data/motivation/main"), split)
    vpol = json.load(open(f"{ROOT}/vispec_data/value_rl/20261127/train/policies.json"))["policies"]
    sel = {arm: vt.selector(p) for arm, p in vpol.items()}
    vtest = {}
    for ds in DATASETS:
        eps = vdata["test"][ds]
        walls = {"value_default_3x30": [ep.default_wall for ep in eps],
                 "value_anchor_rule": [ep.prefix + vt.fixed_result(ep, vt.ANCHOR)[0] for ep in eps],
                 "value_one_cycle": [ep.prefix + vt.policy_replay(ep, sel["myopic"])[0] for ep in eps],
                 "value_sequential": [ep.prefix + vt.policy_replay(ep, sel["sequential"])[0] for ep in eps],
                 "value_dp_clairvoyant_16": [ep.prefix + vt.fixed_result(ep)[0] for ep in eps]}
        vtest[ds] = {"n_out": np.array([ep.n_out for ep in eps], float),
                     "walls": {a: np.array(v, float) for a, v in walls.items()}}
        if not np.allclose(vtest[ds]["n_out"], test[ds]["n_out"]):
            raise RuntimeError("value and oracle episodes disagree on n_out")
    log(f"[rlsim] value episodes loaded and replayed in {time.time() - t1:.1f}s")

    # gains on the test split
    res = {"per_dataset": {}, "pooled_over_prompts": {}, "mean_over_datasets": {}}
    speeds_all = {}
    for k, ds in enumerate(DATASETS):
        n_out = test[ds]["n_out"]
        sp = {a: n_out / w for a, w in test[ds]["walls"].items()}
        sp.update({a: vtest[ds]["n_out"] / w for a, w in vtest[ds]["walls"].items()})
        speeds_all[ds] = sp
        idx = boot_index(len(n_out), seed=200 + k)
        res["per_dataset"][ds] = {
            "prompts": int(len(n_out)),
            "vs_default": {a: gain(s, sp["default_3x30"], idx) for a, s in sp.items() if not a.startswith("value_")},
            "vs_rule": {a: gain(s, sp["rule_tau0.1_b20"], idx) for a, s in sp.items() if not a.startswith("value_")},
            "value_vs_default": {a: gain(s, sp["value_default_3x30"], idx) for a, s in sp.items() if a.startswith("value_")},
            "value_vs_rule": {a: gain(s, sp["value_anchor_rule"], idx) for a, s in sp.items() if a.startswith("value_")},
            "mean_prompt_tok_s": {a: float(s.mean()) for a, s in sp.items()},
        }
    for group in ("vs_default", "vs_rule", "value_vs_default", "value_vs_rule"):
        res["mean_over_datasets"][group] = {a: mean_over([res["per_dataset"][ds][group][a] for ds in DATASETS])
                                            for a in res["per_dataset"][DATASETS[0]][group]}
    # pooled over the 71 prompts (ratio of mean prompt tok/s, plain paired bootstrap like the live memos)
    cat = {a: np.concatenate([speeds_all[ds][a] for ds in DATASETS]) for a in speeds_all[DATASETS[0]]}
    idx = boot_index(len(cat["default_3x30"]), seed=299)
    res["pooled_over_prompts"] = {
        "prompts": int(len(cat["default_3x30"])),
        "vs_default": {a: gain(s, cat["default_3x30"], idx) for a, s in cat.items() if not a.startswith("value_")},
        "vs_rule": {a: gain(s, cat["rule_tau0.1_b20"], idx) for a, s in cat.items() if not a.startswith("value_")},
        "value_vs_default": {a: gain(s, cat["value_default_3x30"], idx) for a, s in cat.items() if a.startswith("value_")},
        "value_vs_rule": {a: gain(s, cat["value_anchor_rule"], idx) for a, s in cat.items() if a.startswith("value_")},
    }
    res["probe_policy"] = {"update": probe_update, "validation_vs_fixed20": probe_val, "policy": probe_policy}
    res["rule_threshold"] = thr
    log("[rlsim] test split, mean over datasets vs default: " + " ".join(
        f"{a}={v['pct']:+.2f}" for a, v in res["mean_over_datasets"]["vs_default"].items()))
    log("[rlsim] test split, mean over datasets vs rule: " + " ".join(
        f"{a}={v['pct']:+.2f}" for a, v in res["mean_over_datasets"]["vs_rule"].items()))
    log("[rlsim] value arms vs anchor rule: " + " ".join(
        f"{a}={v['pct']:+.2f}" for a, v in res["mean_over_datasets"]["value_vs_rule"].items()))

    # planning share in the RL action space (depth 1-6 at budget 20) on all split traces
    plan = {}
    for k, ds in enumerate(DATASETS):
        walls_dp, walls_gr, pre, n = [], [], [], []
        for name in ("train", "val", "test"):
            for ep in data[name][ds]:
                walls_dp.append(ot.simulate(ep, ep.optimal_actions)[0])
                walls_gr.append(ot.simulate(ep, arms["one_cycle_clairvoyant_depth_b20"](ep))[0])
                pre.append(ep.prefix)
                n.append(ep.n_out)
        idx = boot_index(len(n), seed=300 + k)
        plan[ds] = share_stats(np.array(walls_gr), np.array(walls_dp), np.array(pre), np.array(n), np.array(n), idx)
    plan_mean = {m: mean_over([plan[ds][m] for ds in DATASETS]) for m in ("full_request", "decode_only")}
    res["planning_share_depth_b20_split_traces"] = {"per_dataset": plan, "mean_over_datasets": plan_mean}
    log("[rlsim] planning share depth-only b20 (split traces): " + " ".join(
        f"{ds}={plan[ds]['full_request']['pct']:.2f}/{plan[ds]['decode_only']['pct']:.2f}" for ds in DATASETS))
    return res, test, speeds_all


def sealed_planning(log):
    """Depth-only (budget 20) planning share per dataset on the 246 sealed traces; loading copied
    from evidence/c2_coldstart/sealed_probe.py. Nothing is selected on these traces."""
    from vispec.motivation.headroom import fit_cost
    from vispec.motivation.simulate import prefix_base
    from vispec.motivation.store import read_jsonl
    from vispec.rl import oracle_train as ot

    split = json.load(open(f"{ROOT}/results/2026-11-25_oracle_rl/splits.json"))["datasets"]
    mot = f"{ROOT}/vispec_data/motivation/main"
    vdir = f"{ROOT}/vispec_data/drafter_rl/runs/replay/A0_v_seq/trace"
    vrows = [json.loads(line) for line in open(f"{vdir}/index.jsonl")]
    prefix_map = {"coco": "coco_caption", "sqa": "sqa", "textvqa": "textvqa", "docvqa": "docvqa"}
    out, allw = {}, {"dp": [], "gr": [], "pre": [], "n": [], "src": []}
    for k, ds in enumerate(DATASETS):
        train_ids = set(map(str, split[ds]["train"]))
        profile = [r for r in read_jsonl(f"{mot}/{ds}/cycles.jsonl") if str(r["sample_id"]) in train_ids]
        cost = fit_cost(profile)
        prefixes, fallback = prefix_base(profile, cost)
        pf = lambda t, prefixes=prefixes, fallback=fallback: max(0.0, prefixes.get(t.sample_id, fallback(t.prompt_len)))
        eps = []
        if ds == "textvqa":
            used = {str(x) for key in ("train", "val", "test") for x in split[ds][key]}
            index = {}
            for f in sorted(glob.glob(f"{mot}/{ds}/trace/index*.jsonl")):
                index.update({str(r["sample_id"]): r for r in read_jsonl(f)})
            for sid, info in sorted(index.items()):
                if sid not in used:
                    eps.append(("mot", ot.load_episode(f"{mot}/{ds}/trace/{info['file']}", info, cost, pf)))
        for info in vrows:
            if prefix_map[info["file"].split("_")[0]] == ds:
                eps.append(("vset", ot.load_episode(f"{vdir}/{info['file']}", info, cost, pf)))
        dp = np.array([ot.simulate(ep, ep.optimal_actions)[0] for _, ep in eps])
        gr = np.array([ot.simulate(ep, np.argmax((ep.n_accepted + 1) / ep.cycle_times, axis=1))[0] for _, ep in eps])
        pre = np.array([ep.prefix for _, ep in eps])
        n = np.array([ep.n_out for _, ep in eps], float)
        out[ds] = share_stats(gr, dp, pre, n, n, boot_index(len(n), seed=400 + k))
        out[ds]["sources"] = {s: int(sum(1 for src, _ in eps if src == s)) for s in ("mot", "vset")}
        for key, arr in (("dp", dp), ("gr", gr), ("pre", pre), ("n", n)):
            allw[key].extend(arr.tolist())
    dp, gr, pre = np.array(allw["dp"]), np.array(allw["gr"]), np.array(allw["pre"])
    pooled_full = float(100 * (gr.sum() - dp.sum()) / gr.sum())
    pooled_dec = float(100 * ((gr - pre).sum() - (dp - pre).sum()) / (gr - pre).sum())
    log("[sealed] depth-only b20 planning share per dataset (full/decode): " + " ".join(
        f"{ds}={out[ds]['full_request']['pct']:.2f}/{out[ds]['decode_only']['pct']:.2f}" for ds in DATASETS)
        + f" | pooled sums {pooled_full:.2f}/{pooled_dec:.2f} (sealed_probe.txt prints 0.89/1.15)")
    return {"per_dataset": out, "pooled_sum_full_request_pct": pooled_full, "pooled_sum_decode_only_pct": pooled_dec,
            "prompts": int(len(dp))}


# ----------------------------------------------------------------------------- (c) simulator vs live
def sim_live_part(log, test, rl_speeds):
    from vispec.motivation.headroom import fit_cost, load_traces
    from vispec.motivation.simulate import Budgets, accept_table, confidence_rule, prefix_base, rollout, rollout_time
    from vispec.motivation.store import read_jsonl

    split = json.load(open(f"{ROOT}/results/2026-11-25_oracle_rl/splits.json"))["datasets"]
    live_arms = ("default", "fixed20", "confidence", "gain_ppo", "oracle_ppo")
    rl_name = {"default": "default_3x30", "fixed20": "fixed20_d3", "confidence": "rule_tau0.1_b20",
               "gain_ppo": "warm_gain_ppo", "oracle_ppo": "warm_oracle_ppo"}
    per_ds, cat = {}, {}
    for k, ds in enumerate(DATASETS):
        live = {}
        for p in glob.glob(f"{ROOT}/vispec_data/oracle_rl/20261125/eval/{ds}/**/prompts.jsonl", recursive=True):
            for r in read_jsonl(p):
                live[str(r["sample_id"])] = r["runs"]
        ids = test[ds]["ids"]
        if set(ids) - set(live):
            raise RuntimeError(f"live data missing for {ds}")
        rows = read_jsonl(f"{ROOT}/vispec_data/motivation/main/{ds}/cycles.jsonl")
        cost = fit_cost(rows)  # motivation cost model (all profiled prompts), as in sim_vs_live_rule.py
        per_sample, fallback = prefix_base(rows, cost)
        traces = {t.sample_id: t for t in load_traces(f"{ROOT}/vispec_data/motivation/main/{ds}") if t.sample_id in set(ids)}
        budgets = Budgets.from_pairs([(3, 30)] + [(d, 20) for d in range(1, 7)], traces[ids[0]].top_k)
        d = {"live_nout": {a: [] for a in live_arms}, "live_official": {a: [] for a in live_arms},
             "live_cycles": {a: [] for a in live_arms}, "motsim": {"default": [], "confidence": []},
             "motsim_cycles": {"default": [], "confidence": []}}
        for sid in ids:
            t = traces[sid]
            acc = accept_table(t, budgets)
            pre = per_sample.get(t.sample_id, fallback(t.prompt_len))
            ro_d = rollout(t, acc, np.zeros(acc.shape[0], dtype=int))
            ro_c = rollout(t, acc, confidence_rule(t, budgets, 20, math.log(0.1), 6))
            d["motsim"]["default"].append(ro_d.n_out / rollout_time(t, ro_d, budgets, cost, pre))
            d["motsim"]["confidence"].append(ro_c.n_out / rollout_time(t, ro_c, budgets, cost, pre))
            d["motsim_cycles"]["default"].append(ro_d.cycles)
            d["motsim_cycles"]["confidence"].append(ro_c.cycles)
            for a in live_arms:
                run = live[sid][a]
                d["live_nout"][a].append(run["n_out"] / run["wall"])
                d["live_official"][a].append(len(run["tokens"]) / run["wall"])
                d["live_cycles"][a].append(run["cycles"])
        d = {g: {a: np.array(v, float) for a, v in arms.items()} for g, arms in d.items()}
        d["rlsim"] = {a: rl_speeds[ds][rl_name[a]] for a in live_arms}
        per_ds[ds] = d
        for g, arms in d.items():
            for a, v in arms.items():
                cat.setdefault(g, {}).setdefault(a, []).append(v)
    cat = {g: {a: np.concatenate(v) for a, v in arms.items()} for g, arms in cat.items()}

    comparisons = (("confidence", "default"), ("fixed20", "default"), ("oracle_ppo", "confidence"),
                   ("gain_ppo", "confidence"), ("oracle_ppo", "default"), ("gain_ppo", "default"))

    def block(d, seed):
        idx = boot_index(len(d["live_nout"]["default"]), seed=seed)
        out = {}
        for left, right in comparisons:
            key = f"{left}_vs_{right}"
            e = {"live_official": gain(d["live_official"][left], d["live_official"][right], idx),
                 "live_nout": gain(d["live_nout"][left], d["live_nout"][right], idx),
                 "rlsim": gain(d["rlsim"][left], d["rlsim"][right], idx)}
            if left in d["motsim"] and right in d["motsim"]:
                e["motsim"] = gain(d["motsim"][left], d["motsim"][right], idx)
            for sim_key, live_key in (("motsim", "live_nout"), ("rlsim", "live_official"), ("rlsim", "live_nout")):
                if sim_key in e:
                    reps = e[sim_key]["_reps"] - e[live_key]["_reps"]
                    e[f"{sim_key}_minus_{live_key}_pp"] = {"pct": e[sim_key]["pct"] - e[live_key]["pct"],
                                                         "ci95": pct_ci(reps), "_reps": reps}
            out[key] = e
        out["cycles_total"] = {"live_confidence": float(d["live_cycles"]["confidence"].sum()),
                               "motsim_confidence": float(d["motsim_cycles"]["confidence"].sum()),
                               "live_default": float(d["live_cycles"]["default"].sum()),
                               "motsim_default": float(d["motsim_cycles"]["default"].sum())}
        out["mean_prompt_tok_s"] = {g: {a: float(v.mean()) for a, v in arms.items()}
                                    for g, arms in d.items() if not g.endswith("cycles")}
        out["prompts"] = int(len(d["live_nout"]["default"]))
        return out

    res = {"per_dataset": {ds: block(per_ds[ds], 500 + k) for k, ds in enumerate(DATASETS)},
           "pooled_over_prompts": block(cat, 599)}
    p = res["pooled_over_prompts"]["confidence_vs_default"]
    log(f"[sim-vs-live] pooled n={res['pooled_over_prompts']['prompts']}: rule/default live(n_out) "
        f"{p['live_nout']['pct']:+.2f} live(official) {p['live_official']['pct']:+.2f} motsim {p['motsim']['pct']:+.2f} "
        f"rlsim {p['rlsim']['pct']:+.2f}")
    q = res["pooled_over_prompts"]["oracle_ppo_vs_confidence"]
    log(f"[sim-vs-live] pooled oracle PPO/rule: live(official) {q['live_official']['pct']:+.2f} rlsim {q['rlsim']['pct']:+.2f}")
    return res


# ----------------------------------------------------------------------------- (d) T=1 bound
def t1_part(log):
    cm = json.load(open(f"{ROOT}/results/2026-11-23_motivation/results.json"))["profile"]
    base = f"{ROOT}/vispec_data/checklist/main"
    files = {"T0": "s0_vispec_r1/test-temperature-0.0.jsonl", "T1": "s1_vispec_t1/test-temperature-1.0.jsonl"}
    out = {}
    for k, ds in enumerate(("coco_caption", "sqa", "textvqa")):
        dw = cm[ds]["cost_model"]["draft_w"]
        vw = cm[ds]["cost_model"]["verify_w"]
        cyc_ms = 1e3 * (dw[0] + dw[1] * 3 + dw[2] * 30 + vw[0] + vw[1] * 30 + vw[2] * 2.4)  # as in t1_bound.py
        per = {}
        for tag, f in files.items():
            rows = {}
            for line in open(f"{base}/{ds}/{f}"):
                r = json.loads(line)
                c = r["choices"][0]
                a = np.array(c["acceptance_length"])
                need = np.maximum(np.maximum(a - 1, 1), 1)
                rows[r["question_id"]] = {"save_ms": float((1e3 * dw[1] * (3 - need)).sum()), "cycles": len(a),
                                          "zero": int((a == 0).sum()), "sat": int((a == 4).sum()),
                                          "acc": float(a.sum()), "tok": float(sum(c["new_tokens"])),
                                          "wall": float(sum(c["wall_time"]))}
            per[tag] = rows
        qids = sorted(set(per["T0"]) & set(per["T1"]))
        arr = {tag: {key: np.array([per[tag][q][key] for q in qids]) for key in per[tag][qids[0]]} for tag in per}
        idx = boot_index(len(qids), seed=600 + k)

        def saving(tag, i):
            return 100 * arr[tag]["save_ms"][i].sum(-1) / arr[tag]["cycles"][i].sum(-1) / cyc_ms

        res = {"prompts_paired": len(qids), "cycle_ms_3x30_ctx2400": cyc_ms, "draft_ms_per_level": 1e3 * dw[1]}
        for tag in ("T0", "T1"):
            reps = saving(tag, idx)
            res[tag] = {"cycles": int(arr[tag]["cycles"].sum()),
                        "mean_accepted": float(arr[tag]["acc"].sum() / arr[tag]["cycles"].sum()),
                        "zero_accept_pct": float(100 * arr[tag]["zero"].sum() / arr[tag]["cycles"].sum()),
                        "saturated_a4_pct": float(100 * arr[tag]["sat"].sum() / arr[tag]["cycles"].sum()),
                        "wall_tok_s": float(arr[tag]["tok"].sum() / arr[tag]["wall"].sum()),
                        "shrink_saving_pct_of_cycle": {"pct": float(saving(tag, np.arange(len(qids)))),
                                                       "ci95": pct_ci(reps), "_reps": reps}}
        diff = res["T1"]["shrink_saving_pct_of_cycle"]["_reps"] - res["T0"]["shrink_saving_pct_of_cycle"]["_reps"]
        res["T1_minus_T0_pp"] = {"pct": res["T1"]["shrink_saving_pct_of_cycle"]["pct"] - res["T0"]["shrink_saving_pct_of_cycle"]["pct"],
                                 "ci95": pct_ci(diff)}
        out[ds] = res
        log(f"[t1] {ds}: saving T0 {res['T0']['shrink_saving_pct_of_cycle']['pct']:.2f} "
            f"{res['T0']['shrink_saving_pct_of_cycle']['ci95']} T1 {res['T1']['shrink_saving_pct_of_cycle']['pct']:.2f} "
            f"{res['T1']['shrink_saving_pct_of_cycle']['ci95']} sat T0 {res['T0']['saturated_a4_pct']:.1f} T1 {res['T1']['saturated_a4_pct']:.1f}")
    return out


def main():
    out_path, probe_path = sys.argv[1], sys.argv[2]
    lines = []

    def log(msg):
        print(msg, flush=True)
        lines.append(msg)

    t0 = time.time()
    result = {"protocol": {"bootstrap_resamples": NBOOT, "interval": "95% percentile, prompt-level paired resampling",
                           "mean_over_datasets": "unweighted mean of per-dataset gains; datasets resampled independently"}}
    result["ladder_motivation_sim"] = motivation_part(log)
    rl, test, rl_speeds = rlsim_part(log, probe_path)
    result["rlsim_test_split"] = rl
    result["planning_share_depth_b20_sealed246"] = sealed_planning(log)
    result["sim_vs_live_71"] = sim_live_part(log, test, rl_speeds)
    result["t1_bound"] = t1_part(log)
    result["seconds"] = time.time() - t0
    with open(out_path, "w") as f:
        json.dump(strip(result), f, indent=1)
    log(f"wrote {out_path} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
