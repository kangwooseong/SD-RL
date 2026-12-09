"""Adversarial re-computation of the E3 headline numbers (CPU only, read-only on the project).

Independent implementations (own DP, own one-cycle clairvoyant, own rollout timing, own bootstrap with
other seeds) of:
  A  motivation simulator: CV rule / CV fixed, DP oracle and one-cycle clairvoyant (36 budgets and
     depth-only size 30), planning share (full, decode, per token, full per token), gap share
  B  RL-episode simulator on the 71 test prompts: rule, warm PPO, random-init PPO (11-25 and probe
     update 90 parsed from the evidence file), DP / one-cycle depth at budget 20, planning share on
     the 354 split traces
  C  simulator vs live on the same 71 prompts, plus a cycle / n_out decomposition of the bias
Usage: python -B verify_e3.py <out_json>
"""
import glob
import json
import math
import sys
import time
from pathlib import Path

ROOT = "/ceph_data/jsh030809/SD-RL"
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

DATASETS = ("coco_caption", "sqa", "textvqa", "docvqa")
NB = 4000
TAUS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7)


def pct_ci(x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


# ------------------------------------------------------------------ A: motivation simulator
def cycle_cost(cost, d, m, ctx, a):
    w, v = cost.draft_w, cost.verify_w
    return (w[1] * d + w[2] * m) + (v[0] + v[1] * m + v[2] * ctx / 1000.0) + (w[0] + w[3] * (a + 1))


def my_dp(t, acc, b, cost, allowed):
    d, m = b.depth[allowed], b.size[allowed]
    final = float((cost.draft_w[1] * d + cost.draft_w[2] * m).min())
    last, limit, eos = t.last_position, t.limit, t.eos_pos
    V = np.zeros(last + 2)
    table = np.zeros(acc.shape[0], dtype=np.int64)
    for p in range(last, -1, -1):
        a = acc[p, allowed].astype(np.int64)
        c = cycle_cost(cost, d, m, t.prompt_len + p, a)
        nxt = p + a + 1
        stop = nxt > limit
        if eos is not None:
            stop = stop | (p + a >= eos)
        fut = np.where(stop, final, V[np.minimum(nxt, last + 1)])
        tot = c + fut
        j = int(np.argmin(tot))
        V[p] = tot[j]
        table[p] = allowed[j]
    return table, final


def my_greedy(t, acc, b, cost, allowed):
    d, m = b.depth[allowed], b.size[allowed]
    p = np.arange(acc.shape[0])[:, None]
    a = acc[:, allowed].astype(np.int64)
    c = cycle_cost(cost, d[None, :], m[None, :], t.prompt_len + p, a)
    return allowed[np.argmax((a + 1) / c, axis=1)]


def my_run(t, acc, table, b, cost, prefix, final_tree):
    p, tm, cyc = 0, float(prefix), 0
    eos, limit = t.eos_pos, t.limit
    while True:
        j = int(table[p])
        a = int(acc[p, j])
        tm += float(cycle_cost(cost, b.depth[j], b.size[j], t.prompt_len + p, a))
        cyc += 1
        hit = eos is not None and p + a >= eos
        if hit or p + a + 1 > limit:
            n_out = eos + 1 if hit else p + a + 1
            last_j = j
            break
        p += a + 1
    tm += final_tree if final_tree is not None else float(cost.draft_w[1] * b.depth[last_j] + cost.draft_w[2] * b.size[last_j])
    return n_out, tm, cyc


def part_a(log):
    from vispec.motivation.headroom import _cross_fit, build_sim
    from vispec.motivation.store import read_jsonl

    out, reps = {}, {}
    for k, ds in enumerate(DATASETS):
        t0 = time.time()
        rows = read_jsonl(f"{ROOT}/vispec_data/motivation/main/{ds}/cycles.jsonl")
        sim = build_sim(ds, f"{ROOT}/vispec_data/motivation/main/{ds}", rows, list(range(1, 9)),
                        list(range(10, 90, 10)), list(range(1, 7)), list(range(10, 70, 10)), (3, 30))
        b, cost = sim.budgets, sim.cost
        act = np.flatnonzero(sim.action)
        size30 = act[b.total_token[act] == 30]
        n = len(sim.traces)
        # default with my own runner (check vs simulator's table)
        dflt = np.array([my_run(t, acc, np.full(acc.shape[0], sim.default), b, cost, sim.prefix[i], None)
                         for i, (t, acc) in enumerate(zip(sim.traces, sim.acc))])
        ref = dflt[:, 0] / dflt[:, 1]
        ref_err = float(np.max(np.abs(ref / sim.ref - 1)))
        res = {"n": n, "default_check_max_rel_err": ref_err}
        # CV fixed and CV rule (headroom._cross_fit, seed 0) -> point estimates only
        cvf, _ = _cross_fit(sim.speed[:, act], sim.ref, seed=0)
        cand = []
        for size in sorted({int(x) for x in b.total_token[act]}):
            for tau in TAUS:
                cand.append(sim.rule(size, float(np.log(tau)), int(b.depth[act].max()))[0])
        cand = np.stack(cand, axis=1)
        cvr, _ = _cross_fit(cand, sim.ref, seed=0)
        res["cv_fixed_pct"], res["cv_rule_pct"] = float(cvf), float(cvr)
        per = {}
        for name, allowed in (("36", act), ("d_size30", size30)):
            T = {"dp": [], "gr": []}
            N = {"dp": [], "gr": []}
            C = {"dp": [], "gr": []}
            for i, (t, acc) in enumerate(zip(sim.traces, sim.acc)):
                tab_dp, final = my_dp(t, acc, b, cost, allowed)
                tab_gr = my_greedy(t, acc, b, cost, allowed)
                for key, tab in (("dp", tab_dp), ("gr", tab_gr)):
                    no, tm, cy = my_run(t, acc, tab, b, cost, sim.prefix[i], final)
                    T[key].append(tm)
                    N[key].append(no)
                    C[key].append(cy)
            T = {kk: np.array(v) for kk, v in T.items()}
            N = {kk: np.array(v, float) for kk, v in N.items()}
            pre = sim.prefix
            sp = {kk: N[kk] / T[kk] for kk in T}
            # check against the project's own DP rollout
            if name == "36":
                sp_proj, _ = sim.oracle(allowed)
                res["dp36_vs_project_oracle_max_rel_err"] = float(np.max(np.abs(sp["dp"] / sp_proj - 1)))
            per[name] = {"T": T, "N": N, "pre": pre, "sp": sp,
                         "gain_dp": 100 * (sp["dp"].mean() / ref.mean() - 1),
                         "gain_gr": 100 * (sp["gr"].mean() / ref.mean() - 1),
                         "cycles_dp": float(np.mean(C["dp"])), "cycles_gr": float(np.mean(C["gr"])),
                         "same_n_out": float(np.mean(N["dp"] == N["gr"]))}
        reps[ds] = {"per": per, "ref": ref, "cvr": float(cvr)}

        def shares(i, P):
            T, N, pre = P["T"], P["N"], P["pre"]
            full = 100 * (T["gr"][i].sum() - T["dp"][i].sum()) / T["gr"][i].sum()
            dec = 100 * ((T["gr"] - pre)[i].sum() - (T["dp"] - pre)[i].sum()) / (T["gr"] - pre)[i].sum()
            tok = 100 * (1 - ((T["dp"] - pre)[i].sum() / N["dp"][i].sum()) / ((T["gr"] - pre)[i].sum() / N["gr"][i].sum()))
            full_tok = 100 * (1 - (T["dp"][i].sum() / N["dp"][i].sum()) / (T["gr"][i].sum() / N["gr"][i].sum()))
            return full, dec, tok, full_tok

        allidx = np.arange(n)
        for name, P in per.items():
            f, d_, tk, ft = shares(allidx, P)
            res[f"S_{name}"] = {"full": f, "decode": d_, "per_token": tk, "full_per_token": ft,
                                "gain_dp": P["gain_dp"], "gain_one_cycle": P["gain_gr"],
                                "same_n_out": P["same_n_out"], "cycles_dp": P["cycles_dp"], "cycles_gr": P["cycles_gr"]}
        g36 = per["36"]
        res["gap_share_pct"] = 100 * (g36["gain_gr"] - cvr) / (g36["gain_dp"] - cvr)
        # bootstrap (own seeds)
        rng = np.random.default_rng(777 + k)
        idx = rng.integers(0, n, size=(NB, n))
        boot = {"full": [], "tok": [], "full_tok": [], "d30_full": []}
        for i in idx:
            f, _, tk, ft = shares(i, g36)
            boot["full"].append(f)
            boot["tok"].append(tk)
            boot["full_tok"].append(ft)
            boot["d30_full"].append(shares(i, per["d_size30"])[0])
        reps[ds]["boot"] = {kk: np.array(v) for kk, v in boot.items()}
        out[ds] = res
        log(f"[A] {ds} n={n} cvfixed {cvf:+.2f} cvrule {cvr:+.2f} dp36 {g36['gain_dp']:+.2f} gr36 {g36['gain_gr']:+.2f} "
            f"S36 full {res['S_36']['full']:.2f} dec {res['S_36']['decode']:.2f} tok {res['S_36']['per_token']:.2f} "
            f"fulltok {res['S_36']['full_per_token']:.2f} | Sd30 full {res['S_d_size30']['full']:.2f} | gap share "
            f"{res['gap_share_pct']:.1f} | dp check {res['dp36_vs_project_oracle_max_rel_err']:.1e} default check {ref_err:.1e} "
            f"[{time.time() - t0:.0f}s]")
    mean = {}
    for key in ("full", "decode", "per_token", "full_per_token"):
        mean[f"S36_{key}"] = float(np.mean([out[ds]["S_36"][key] for ds in DATASETS]))
    mean["S36_full_ci"] = pct_ci(np.mean([reps[ds]["boot"]["full"] for ds in DATASETS], axis=0))
    mean["S36_tok_ci"] = pct_ci(np.mean([reps[ds]["boot"]["tok"] for ds in DATASETS], axis=0))
    mean["S36_full_tok_ci"] = pct_ci(np.mean([reps[ds]["boot"]["full_tok"] for ds in DATASETS], axis=0))
    mean["Sd30_full"] = float(np.mean([out[ds]["S_d_size30"]["full"] for ds in DATASETS]))
    mean["Sd30_full_ci"] = pct_ci(np.mean([reps[ds]["boot"]["d30_full"] for ds in DATASETS], axis=0))
    for key in ("cv_fixed_pct", "cv_rule_pct", "gap_share_pct"):
        mean[key] = float(np.mean([out[ds][key] for ds in DATASETS]))
    mean["dp36_gain"] = float(np.mean([out[ds]["S_36"]["gain_dp"] for ds in DATASETS]))
    mean["one_cycle36_gain"] = float(np.mean([out[ds]["S_36"]["gain_one_cycle"] for ds in DATASETS]))
    log("[A] mean over datasets: " + json.dumps({k2: (round(v, 3) if isinstance(v, float) else v) for k2, v in mean.items()}))
    return {"per_dataset": out, "mean_over_datasets": mean}


# ------------------------------------------------------------------ B: RL-episode simulator
def probe_policy_from_evidence():
    path = f"{ROOT}/results/2026-12-08_vispec_rl_review/evidence/c2_coldstart/cold_oracle_s0.txt"
    line = [x for x in open(path) if x.startswith("train ")][0]
    best = json.loads(line.split("best ", 1)[1])
    return best


def my_sim(ep, actions):
    pos, wall = 0, ep.prefix
    while pos < len(ep.next_roots):
        a = int(actions[pos])
        wall += ep.cycle_times[pos, a]
        pos = int(ep.next_roots[pos, a])
    return wall


def part_b(log):
    from vispec.rl import oracle_train as ot

    split = json.load(open(f"{ROOT}/results/2026-11-25_oracle_rl/splits.json"))["datasets"]
    data = ot.load_episodes(Path(f"{ROOT}/vispec_data/motivation/main"), split)
    warm = json.load(open(f"{ROOT}/vispec_data/oracle_rl/20261125/train_warm/policies.json"))
    cold = json.load(open(f"{ROOT}/vispec_data/oracle_rl/20261125/train/policies.json"))
    probe = probe_policy_from_evidence()
    thr = warm["confidence_threshold"]
    # threshold re-selected on validation (must be 0.1)
    val_by_tau = {tau: ot.relative_speed(data["val"], lambda ep, tau=tau: ot.confidence_actions(ep, tau))
                  for tau in ot.CONFIDENCE_THRESHOLDS}
    tau_val = max(val_by_tau, key=val_by_tau.get)
    arms = {
        "rule": lambda ep: ot.confidence_actions(ep, thr),
        "warm_oracle": lambda ep: ot.policy_actions(ep, warm["policies"]["oracle"]),
        "warm_gain": lambda ep: ot.policy_actions(ep, warm["policies"]["gain"]),
        "cold1125_oracle": lambda ep: ot.policy_actions(ep, cold["policies"]["oracle"]),
        "probe_u%d" % probe["update"]: lambda ep: ot.policy_actions(ep, probe["policy"]),
        "dp_b20": lambda ep: ep.optimal_actions,
        "one_cycle_b20": lambda ep: np.argmax((ep.n_accepted + 1) / ep.cycle_times, axis=1),
        "fixed20": lambda ep: np.full(len(ep.next_roots), ot.DEFAULT_DEPTH - 1),
    }
    sp = {a: [] for a in arms}
    sp["default"] = []
    mismatch = 0
    for ds in DATASETS:
        for ep in data["test"][ds]:
            sp["default"].append(ep.n_out / ep.default[0])
            for a, fn in arms.items():
                w = my_sim(ep, fn(ep))
                if a == "rule":
                    mismatch += abs(w - ot.simulate(ep, fn(ep))[0]) > 1e-9
                sp[a].append(ep.n_out / w)
    sp = {a: np.array(v) for a, v in sp.items()}
    n = len(sp["default"])
    rng = np.random.default_rng(4242)
    idx = rng.integers(0, n, size=(NB, n))

    def g(a, b_):
        point = 100 * (sp[a].mean() / sp[b_].mean() - 1)
        rep = 100 * (sp[a][idx].mean(axis=1) / sp[b_][idx].mean(axis=1) - 1)
        return {"pct": round(float(point), 4), "ci95": pct_ci(rep)}

    res = {"n_test": n, "rule_tau": thr, "tau_reselected_on_val": tau_val,
           "val_by_tau": {str(k): round(v, 5) for k, v in val_by_tau.items()},
           "probe_update": probe["update"], "probe_val": probe["validation_vs_fixed20"], "sim_mismatch": int(mismatch),
           "vs_default": {a: g(a, "default") for a in sp if a != "default"},
           "vs_rule": {a: g(a, "rule") for a in sp if a not in ("rule",)}}
    # planning share depth-only b20 on the 354 split traces
    plan = {}
    for ds in DATASETS:
        dp, gr, pre = [], [], []
        for name in ("train", "val", "test"):
            for ep in data[name][ds]:
                dp.append(my_sim(ep, ep.optimal_actions))
                gr.append(my_sim(ep, np.argmax((ep.n_accepted + 1) / ep.cycle_times, axis=1)))
                pre.append(ep.prefix)
        dp, gr, pre = np.array(dp), np.array(gr), np.array(pre)
        plan[ds] = {"n": len(dp), "full": float(100 * (gr.sum() - dp.sum()) / gr.sum()),
                    "decode": float(100 * ((gr - pre).sum() - (dp - pre).sum()) / (gr - pre).sum())}
    res["plan_b20_split"] = plan
    res["plan_b20_split_mean_full"] = float(np.mean([plan[d]["full"] for d in DATASETS]))
    res["plan_b20_split_mean_decode"] = float(np.mean([plan[d]["decode"] for d in DATASETS]))
    log(f"[B] n={n} tau={thr} (val re-selection {tau_val}) probe u{probe['update']} val {probe['validation_vs_fixed20']:.4f} "
        f"sim mismatches {mismatch}")
    for a in res["vs_default"]:
        log(f"[B]   {a:16s} vs default {res['vs_default'][a]['pct']:+.2f} {res['vs_default'][a]['ci95']}  "
            f"vs rule {res['vs_rule'].get(a, {'pct': 0.0})['pct']:+.2f} {res['vs_rule'].get(a, {'ci95': None})['ci95']}")
    log(f"[B] plan b20 split: " + " ".join(f"{d}={plan[d]['full']:.2f}/{plan[d]['decode']:.2f}" for d in DATASETS)
        + f" mean {res['plan_b20_split_mean_full']:.3f}/{res['plan_b20_split_mean_decode']:.3f}")
    return res


# ------------------------------------------------------------------ C: simulator vs live
def part_c(log):
    from vispec.motivation.headroom import fit_cost, load_traces
    from vispec.motivation.simulate import Budgets, accept_table, confidence_rule, prefix_base, rollout
    from vispec.motivation.store import read_jsonl

    split = json.load(open(f"{ROOT}/results/2026-11-25_oracle_rl/splits.json"))["datasets"]
    agg = {k: [] for k in ("live_def", "live_rule", "sim_def", "sim_rule",
                           "n_live_def", "n_live_rule", "n_sim_def", "n_sim_rule",
                           "c_live_def", "c_live_rule", "c_sim_def", "c_sim_rule",
                           "w_live_def", "w_live_rule", "t_sim_def", "t_sim_rule", "pre")}
    for ds in DATASETS:
        test = [str(s) for s in split[ds]["test"]]
        live = {}
        for p in glob.glob(f"{ROOT}/vispec_data/oracle_rl/20261125/eval/{ds}/**/prompts.jsonl", recursive=True):
            for r in read_jsonl(p):
                live[str(r["sample_id"])] = r["runs"]
        rows = read_jsonl(f"{ROOT}/vispec_data/motivation/main/{ds}/cycles.jsonl")
        cost = fit_cost(rows)
        per_sample, fallback = prefix_base(rows, cost)
        traces = {t.sample_id: t for t in load_traces(f"{ROOT}/vispec_data/motivation/main/{ds}")}
        for sid in test:
            t = traces[sid]
            b = Budgets.from_pairs([(3, 30)] + [(d, 20) for d in range(1, 7)], t.top_k)
            acc = accept_table(t, b)
            pre = per_sample.get(t.sample_id, fallback(t.prompt_len))
            for arm, tab in (("def", np.zeros(acc.shape[0], dtype=int)),
                             ("rule", confidence_rule(t, b, 20, math.log(0.1), 6))):
                ro = rollout(t, acc, tab)
                no, tm, cy = my_run(t, acc, tab, b, cost, pre, None)
                assert no == ro.n_out and cy == ro.cycles
                agg[f"sim_{arm}"].append(no / tm)
                agg[f"n_sim_{arm}"].append(no)
                agg[f"c_sim_{arm}"].append(cy)
                agg[f"t_sim_{arm}"].append(tm)
                lv = live[sid]["default" if arm == "def" else "confidence"]
                agg[f"live_{arm}"].append(lv["n_out"] / lv["wall"])
                agg[f"n_live_{arm}"].append(lv["n_out"])
                agg[f"c_live_{arm}"].append(lv["cycles"])
                agg[f"w_live_{arm}"].append(lv["wall"])
            agg["pre"].append(pre)
    a = {k: np.array(v, float) for k, v in agg.items()}
    n = len(a["live_def"])
    rng = np.random.default_rng(9090)
    idx = rng.integers(0, n, size=(NB, n))
    live_g = 100 * (a["live_rule"].mean() / a["live_def"].mean() - 1)
    sim_g = 100 * (a["sim_rule"].mean() / a["sim_def"].mean() - 1)
    rl = 100 * (a["live_rule"][idx].mean(1) / a["live_def"][idx].mean(1) - 1)
    rs = 100 * (a["sim_rule"][idx].mean(1) / a["sim_def"][idx].mean(1) - 1)
    res = {"n": n, "live_rule_vs_def": round(float(live_g), 4), "live_ci": pct_ci(rl),
           "sim_rule_vs_def": round(float(sim_g), 4), "sim_ci": pct_ci(rs),
           "diff_pp": round(float(sim_g - live_g), 4), "diff_ci": pct_ci(rs - rl)}
    tot = {k: float(a[k].sum()) for k in a if k.startswith(("n_", "c_", "w_", "t_")) or k == "pre"}
    res["totals"] = tot
    # decomposition: cycles saved by the rule (sim vs live), tokens per cycle, decode time per cycle
    res["cycle_ratio_rule_over_def"] = {"live": tot["c_live_rule"] / tot["c_live_def"], "sim": tot["c_sim_rule"] / tot["c_sim_def"]}
    res["cycles_sim_over_live"] = {"def": tot["c_sim_def"] / tot["c_live_def"], "rule": tot["c_sim_rule"] / tot["c_live_rule"]}
    res["n_out_sim_over_live"] = {"def": tot["n_sim_def"] / tot["n_live_def"], "rule": tot["n_sim_rule"] / tot["n_live_rule"]}
    res["tok_per_cycle"] = {k: tot[f"n_{k}"] / tot[f"c_{k}"] for k in ("live_def", "live_rule", "sim_def", "sim_rule")}
    # counterfactual: sim speeds with the sim's time per cycle but the live cycle count and live n_out (per prompt)
    tpc_sim = {arm: (a[f"t_sim_{arm}"] - a["pre"]) / a[f"c_sim_{arm}"] for arm in ("def", "rule")}
    cf = {arm: a[f"n_live_{arm}"] / (a["pre"] + tpc_sim[arm] * a[f"c_live_{arm}"]) for arm in ("def", "rule")}
    res["counterfactual_sim_time_per_cycle_live_cycles_and_nout_gain"] = float(100 * (cf["rule"].mean() / cf["def"].mean() - 1))
    log(f"[C] n={n} rule/default live(n_out) {live_g:+.2f} {res['live_ci']} sim {sim_g:+.2f} {res['sim_ci']} diff "
        f"{sim_g - live_g:+.2f} {res['diff_ci']}")
    log(f"[C] cycles live def {tot['c_live_def']:.0f} rule {tot['c_live_rule']:.0f} | sim def {tot['c_sim_def']:.0f} rule "
        f"{tot['c_sim_rule']:.0f} | sim/live cycles def {res['cycles_sim_over_live']['def']:.4f} rule "
        f"{res['cycles_sim_over_live']['rule']:.4f} | n_out sim/live def {res['n_out_sim_over_live']['def']:.4f} rule "
        f"{res['n_out_sim_over_live']['rule']:.4f}")
    log(f"[C] tok/cycle {json.dumps({k: round(v, 4) for k, v in res['tok_per_cycle'].items()})}; counterfactual gain with "
        f"sim time/cycle but live cycles+n_out: {res['counterfactual_sim_time_per_cycle_live_cycles_and_nout_gain']:+.2f}")
    return res


def main():
    out_path = sys.argv[1]
    lines = []

    def log(msg):
        print(msg, flush=True)
        lines.append(msg)

    t0 = time.time()
    res = {"bootstrap_resamples": NB}
    res["A_motivation"] = part_a(log)
    res["B_rlsim"] = part_b(log)
    res["C_sim_vs_live"] = part_c(log)
    res["seconds"] = time.time() - t0
    with open(out_path, "w") as f:
        json.dump(res, f, indent=1, default=float)
    log(f"wrote {out_path} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
