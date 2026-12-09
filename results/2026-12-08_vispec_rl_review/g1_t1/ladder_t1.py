"""(a) T = 1 headroom ladder in simulation, per dataset (CPU only).

Budget space: depth 1-6 x total_token 10-60 (36 budgets, as in the T = 0 motivation ladder).
Selection uses the validation split of results/2026-11-25_oracle_rl/splits.json; numbers are
reported on the held-out prompts (test + the 46 unused TextVQA prompts) and, for the fixed
budget and the rule, also cross-fitted over all prompts (5-fold x 20, as headroom.py).

Rungs (gain = mean per-prompt tok/s relative to ViSpec default 3x30, same traces):
  default (3, 30) | best fixed budget (val-selected; CV) | confidence rule re-tuned at T = 1
  (tau x total_token, max depth 6, val-selected; CV) | one-cycle (myopic) clairvoyant
  (per cycle the budget with the most tokens per second of THIS cycle, knowing the sampled
  outcome) | DP oracle (hindsight-optimal sequence of budgets) | planning share
  S = 1 - T_DP / T_myopic, full request and decode only (decode time per output token).
At T = 1 both clairvoyant rungs know the sampled continuation, i.e. they include sampling
luck that no policy (and no expected-label predictor) can have.

--t0 also computes the same ladder from the T = 0 traces of the same prompts with the
11-23 T = 0 cost model, and applies the T = 0-tuned rule to the T = 1 traces.

Usage (from /ceph_data/jsh030809/SD-RL):
  .venv/bin/python results/2026-12-08_vispec_rl_review/g1_t1/ladder_t1.py --cost-source gpu4_t1 --t0 \
      --out results/2026-12-08_vispec_rl_review/g1_t1/out/ladder.json
"""

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import sim_t1 as S  # noqa: E402
from vispec.motivation.headroom import _cross_fit  # noqa: E402
from vispec.motivation.simulate import Budgets  # noqa: E402

DEPTHS = list(range(1, 7))
SIZES = list(range(10, 61, 10))
TAUS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7)


def build(dataset, run, cost, prefix_of, limit=None, splits=S.SPLITS):
    traces = S.load_traces(run, dataset, splits_path=splits, limit=limit)
    budgets = Budgets.grid(DEPTHS, SIZES, 8)
    sims = []
    for t1 in traces:
        S.attach_leaves(t1, DEPTHS, SIZES)
        sims.append(S.SimTrace(t1, budgets, cost, prefix_of(t1.trace)))
    return sims, budgets


def speeds_of(sims, tables):
    out = np.zeros(len(sims))
    walls = np.zeros(len(sims))
    nout = np.zeros(len(sims))
    for i, (sim, tab) in enumerate(zip(sims, tables)):
        ro, wall = sim.run(tab)
        out[i], walls[i], nout[i] = ro.n_out / wall, wall, ro.n_out
    return out, walls, nout


def gain(x, ref):
    return float(100 * (x.mean() / ref.mean() - 1))


def boot_gain(x, ref, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(n):
        i = rng.integers(0, len(x), len(x))
        v.append(100 * (x[i].mean() / ref[i].mean() - 1))
    return [float(a) for a in np.percentile(v, [2.5, 97.5])]


def planning_share(t_my, t_dp, n_my, n_dp, prefix, idx, n_boot=4000, seed=1):
    def stats(i):
        full = 100 * (t_my[i].sum() - t_dp[i].sum()) / t_my[i].sum()
        tok = 100 * (1 - ((t_dp[i] - prefix[i]).sum() / n_dp[i].sum()) / ((t_my[i] - prefix[i]).sum() / n_my[i].sum()))
        return full, tok

    full, tok = stats(idx)
    rng = np.random.default_rng(seed)
    bs = np.array([stats(idx[rng.integers(0, len(idx), len(idx))]) for _ in range(n_boot)])
    return {"full_request_pct": float(full), "full_request_ci95": [float(x) for x in np.percentile(bs[:, 0], [2.5, 97.5])],
            "decode_per_token_pct": float(tok), "decode_per_token_ci95": [float(x) for x in np.percentile(bs[:, 1], [2.5, 97.5])]}


def ladder(dataset, sims, budgets, t0_rule=None):
    n = len(sims)
    splits = np.array([s.t1.split for s in sims])
    val = np.flatnonzero(splits == "val")
    ev = np.flatnonzero(np.isin(splits, S.EVAL_SPLITS))
    allp = np.arange(n)
    prefix = np.array([s.prefix for s in sims])
    C = len(budgets)
    fixed = np.zeros((n, C))
    fixed_wall = np.zeros((n, C))
    for i, sim in enumerate(sims):
        for j in range(C):
            ro, w = sim.fixed(j)
            fixed[i, j], fixed_wall[i, j] = ro.n_out / w, w
    dflt = budgets.index(3, 30)
    ref = fixed[:, dflt]
    # rule grid
    cand, rule_speed = [], []
    for tt in SIZES:
        for tau in TAUS:
            tabs = [S.confidence_table(s, tt, float(np.log(tau)), max(DEPTHS)) for s in sims]
            sp, _, _ = speeds_of(sims, tabs)
            cand.append((tt, tau))
            rule_speed.append(sp)
    rule_speed = np.stack(rule_speed, axis=1)
    my_sp, my_t, my_n = speeds_of(sims, [s.myopic() for s in sims])
    dp_sp, dp_t, dp_n = speeds_of(sims, [s.dp_oracle() for s in sims])

    def pick(mat, idx):
        return int(np.argmax(mat[idx].mean(axis=0)))

    rows = {"dataset": dataset, "prompts_all": int(n), "prompts_val": int(len(val)), "prompts_eval": int(len(ev))}
    res = {}
    for name, idx in (("eval", ev), ("all", allp)):
        if len(idx) == 0:
            continue
        r = {"default_tok_s": float(ref[idx].mean())}
        if len(val):
            jf = pick(fixed, val)
            jr = pick(rule_speed, val)
            r["best_fixed_val"] = {"config": budgets.keys()[jf], "gain_pct": gain(fixed[idx, jf], ref[idx]),
                                   "ci95": boot_gain(fixed[idx, jf], ref[idx])}
            r["rule_val"] = {"total_token": cand[jr][0], "tau": cand[jr][1], "gain_pct": gain(rule_speed[idx, jr], ref[idx]),
                             "ci95": boot_gain(rule_speed[idx, jr], ref[idx])}
        r["myopic_clairvoyant"] = {"gain_pct": gain(my_sp[idx], ref[idx]), "ci95": boot_gain(my_sp[idx], ref[idx])}
        r["dp_oracle"] = {"gain_pct": gain(dp_sp[idx], ref[idx]), "ci95": boot_gain(dp_sp[idx], ref[idx])}
        r["planning_share"] = planning_share(my_t, dp_t, my_n, dp_n, prefix, idx)
        if len(val) and "rule_val" in r:
            r["dp_vs_rule_pct"] = gain(dp_sp[idx], rule_speed[idx, pick(rule_speed, val)])
            r["myopic_vs_rule_pct"] = gain(my_sp[idx], rule_speed[idx, pick(rule_speed, val)])
        res[name] = r
    cvf, _ = _cross_fit(fixed, ref, seed=0)
    cvr, _ = _cross_fit(rule_speed, ref, seed=0)
    jbest = int(np.argmax(fixed.mean(axis=0)))
    res["all"]["best_fixed_cv_gain_pct"] = float(cvf)
    res["all"]["best_fixed_in_sample"] = {"config": budgets.keys()[jbest], "gain_pct": gain(fixed[:, jbest], ref)}
    res["all"]["rule_cv_gain_pct"] = float(cvr)
    jr_all = int(np.argmax(rule_speed.mean(axis=0)))
    res["all"]["rule_in_sample"] = {"total_token": cand[jr_all][0], "tau": cand[jr_all][1],
                                    "gain_pct": gain(rule_speed[:, jr_all], ref)}
    if t0_rule is not None and len(ev):
        tt, tau = t0_rule
        sp, _, _ = speeds_of([sims[i] for i in ev], [S.confidence_table(sims[i], tt, float(np.log(tau)), max(DEPTHS)) for i in ev])
        res["eval"]["rule_tuned_at_t0"] = {"total_token": tt, "tau": tau, "gain_pct": gain(sp, ref[ev])}
    # per-cycle acceptance at default (dispersion that motivated G1)
    acc = np.concatenate([s.run(np.full(s.acc.shape[0], dflt))[0].accepted for s in sims])
    rows["default_accept"] = {"zero_share": float((acc == 0).mean()), "mean": float(acc.mean()),
                              "sd": float(acc.std())}
    rows.update(res)
    rows["_raw"] = {"ref": ref, "fixed": fixed, "rule": rule_speed, "cand": cand, "myopic": my_sp, "dp": dp_sp,
                    "splits": splits, "budget_keys": budgets.keys()}
    return rows


def md_table(all_rows, title):
    lines = [f"### {title}", "",
             "| dataset | n eval | default tok/s | best fixed (val) | rule re-tuned (val) | myopic clairvoyant | DP oracle | "
             "planning share full / decode-per-token [95% CI] | zero-accept @3x30 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in all_rows:
        e = r.get("eval")
        if not e:
            continue
        ps = e["planning_share"]
        lines.append(
            f"| {r['dataset']} | {r['prompts_eval']} | {e['default_tok_s']:.2f} | "
            f"{e['best_fixed_val']['gain_pct']:+.2f}% ({e['best_fixed_val']['config']}) | "
            f"{e['rule_val']['gain_pct']:+.2f}% [{e['rule_val']['ci95'][0]:+.2f}, {e['rule_val']['ci95'][1]:+.2f}] "
            f"(n={e['rule_val']['total_token']}, tau={e['rule_val']['tau']}) | {e['myopic_clairvoyant']['gain_pct']:+.2f}% | "
            f"{e['dp_oracle']['gain_pct']:+.2f}% | {ps['full_request_pct']:.2f}% [{ps['full_request_ci95'][0]:.2f}, "
            f"{ps['full_request_ci95'][1]:.2f}] / {ps['decode_per_token_pct']:.2f}% [{ps['decode_per_token_ci95'][0]:.2f}, "
            f"{ps['decode_per_token_ci95'][1]:.2f}] | {100 * r['default_accept']['zero_share']:.1f}% |")
    lines += ["", "| dataset | n all | best fixed CV | rule CV | rule in-sample | myopic | DP | planning share full / per token |",
              "|---|---|---|---|---|---|---|---|"]
    for r in all_rows:
        a = r["all"]
        ps = a["planning_share"]
        lines.append(f"| {r['dataset']} | {r['prompts_all']} | {a['best_fixed_cv_gain_pct']:+.2f}% | {a['rule_cv_gain_pct']:+.2f}% | "
                     f"{a['rule_in_sample']['gain_pct']:+.2f}% (n={a['rule_in_sample']['total_token']}, "
                     f"tau={a['rule_in_sample']['tau']}) | {a['myopic_clairvoyant']['gain_pct']:+.2f}% | "
                     f"{a['dp_oracle']['gain_pct']:+.2f}% | {ps['full_request_pct']:.2f}% / {ps['decode_per_token_pct']:.2f}% |")
    return "\n".join(lines)


def strip(r):
    return {k: v for k, v in r.items() if k != "_raw"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--t1-run", default=S.T1_RUN)
    p.add_argument("--splits", default=S.SPLITS, help="split file (default: results/2026-11-25_oracle_rl/splits.json)")
    p.add_argument("--datasets", default=",".join(S.DATASETS))
    p.add_argument("--cost-source", default="gpu4_t1", help="gpu4_t1 | gpu4_t0 | motivation_t0 | <cycles_t1.jsonl>")
    p.add_argument("--form", default="auto", help="cost form for gpu4 sources: auto | base | ntok | ext | ext2")
    p.add_argument("--t0", action="store_true", help="also the T = 0 ladder (T = 0 traces, 11-23 cost) on the same prompts")
    p.add_argument("--limit", type=int, default=0, help="traces per dataset (smoke)")
    p.add_argument("--out", default="")
    args = p.parse_args()
    t_start = time.time()
    out = {"args": vars(args), "t1": [], "t0": []}
    md = []
    for ds in [d.strip() for d in args.datasets.split(",") if d.strip()]:
        prefix_of = S.prefix_function(ds)
        t0_rule = None
        if args.t0:
            cost0 = S.load_cost(ds, "motivation_t0")
            sims0, b0 = build(ds, S.T0_RUN, cost0, prefix_of, splits=args.splits)
            ids = set(S.trace_index(args.t1_run, ds))  # the prompts that have a T = 1 trace
            sims0 = [s for s in sims0 if str(s.trace.sample_id) in ids]
            if not sims0:
                continue
            r0 = ladder(ds, sims0, b0)
            if "rule_val" in r0.get("eval", {}):
                t0_rule = (r0["eval"]["rule_val"]["total_token"], r0["eval"]["rule_val"]["tau"])
            out["t0"].append(strip(r0))
            print(f"[ladder] {ds} T=0 done ({time.time() - t_start:.0f}s)", flush=True)
        cost = S.load_cost(ds, args.cost_source, args.t1_run, args.form)
        sims, b = build(ds, args.t1_run, cost, prefix_of, args.limit or None, args.splits)
        if not sims:
            print(f"[ladder] {ds}: no T=1 traces", flush=True)
            continue
        r = ladder(ds, sims, b, t0_rule)
        r["cost"] = cost.to_dict()
        out["t1"].append(strip(r))
        print(f"[ladder] {ds} T=1 done ({time.time() - t_start:.0f}s)", flush=True)
    md.append(md_table(out["t1"], f"T = 1 (cost: {args.cost_source}/{args.form})"))
    if out["t0"]:
        md.append(md_table(out["t0"], "T = 0, same prompts (T = 0 traces, 11-23 cost model)"))
    text = "\n\n".join(md)
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(out, open(args.out, "w"), indent=1, default=float)
        open(os.path.splitext(args.out)[0] + ".md", "w").write(text + "\n")
        print(f"[ladder] wrote {args.out} ({time.time() - t_start:.0f}s)")


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
