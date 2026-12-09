"""(c) Consistency of the T = 1 trace simulator with live ViSpec at T = 1 (CPU only).

For every dataset with live logs (coco_caption, sqa, textvqa: vispec_data/checklist/main/<ds>/
s1_vispec_t1, plain ViSpec 3x30, T = 1, seed 0 per prompt, 100 prompts) the simulated 3x30
rollouts on the T = 1 traces are compared with the live cycles:

  * per-cycle accepted draft tokens: zero-accept share, mean, distribution 0..4, tokens per
    cycle, cycles per prompt (pooled over prompts; 95% bootstrap CI of sim - live, prompts
    resampled, paired by prompt). Sim and live are DIFFERENT samples of the same law, so only
    distributional agreement is expected (per-prompt Spearman of mean acceptance is shown);
  * the same statistics at T = 0 (T = 0 traces vs live s0_vispec_r1) as the reference for how
    well the simulator matched live decoding where the outputs coincide;
  * an internal test of the coupling on the T = 1 traces themselves: at every position the
    realised event "the sampled next token is a first-level node of the 3x30 tree" must have
    the expectation sum_{c in level 1 of the tree} p_T(c) (SpecRouter Prop. 2 at depth 1),
    with p_T stored by the trace (tgt_child_p);
  * optionally (--cost-source) simulated vs live tokens per second and seconds per cycle.

Usage (from /ceph_data/jsh030809/SD-RL):
  .venv/bin/python results/2026-12-08_vispec_rl_review/g1_t1/consistency_t1.py \
      --t1-run vispec_data/review_20261208/g1_t1/main --cost-source gpu4_t1 \
      --out results/2026-12-08_vispec_rl_review/g1_t1/out/consistency.json
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import sim_t1 as S  # noqa: E402
from vispec.motivation.simulate import Budgets, level_bounds  # noqa: E402

MAXA = 4  # 3x30 accepts at most depth + 1 = 4 draft tokens


def live_rows(dataset, cond):
    path = {"t1": "s1_vispec_t1/test-temperature-1.0.jsonl", "t0": "s0_vispec_r1/test-temperature-0.0.jsonl"}[cond]
    out = {}
    for line in open(os.path.join(S.LIVE, dataset, path)):
        r = json.loads(line)
        c = r["choices"][0]
        out[str(r["question_id"])] = {"acc": np.asarray(c["acceptance_length"], int),
                                      "new_tokens": int(sum(c["new_tokens"])), "wall": float(sum(c["wall_time"]))}
    return out


def sim_rows(traces, cost, prefix_of, budget=(3, 30)):
    b = Budgets.from_pairs([budget], 8)
    out = {}
    for t1 in traces:
        if cost is not None:
            S.attach_leaves(t1, [budget[0]], [budget[1]])
        sim = S.SimTrace(t1, b, cost if cost is not None else _zero_cost(), prefix_of(t1.trace) if prefix_of else 0.0)
        ro, wall = sim.fixed(0)
        out[str(t1.trace.sample_id)] = {"acc": ro.accepted.astype(int), "n_out": int(ro.n_out),
                                        "wall": wall if cost is not None else np.nan}
    return out


def _zero_cost():
    return S.CostT1("base", S.FORMS["base"][0], np.zeros(4), S.FORMS["base"][1], np.zeros(3))


def acc_stats(rows, ids):
    a = np.concatenate([rows[i]["acc"] for i in ids])
    return {"cycles": int(len(a)), "zero_share": float((a == 0).mean()), "mean_acc": float(a.mean()),
            "dist": [float((a == k).mean()) for k in range(MAXA + 1)],
            "cycles_per_prompt": float(len(a) / len(ids))}


def boot_diff(sim, live, ids, fn, n_boot=4000, seed=0):
    rng = np.random.default_rng(seed)
    ids = np.asarray(ids)
    vals = []
    for _ in range(n_boot):
        pick = ids[rng.integers(0, len(ids), len(ids))]
        vals.append(fn(sim, pick) - fn(live, pick))
    return [float(x) for x in np.percentile(vals, [2.5, 97.5])]


def zero_share(rows, ids):
    a = np.concatenate([rows[i]["acc"] for i in ids])
    return float((a == 0).mean())


def mean_acc(rows, ids):
    a = np.concatenate([rows[i]["acc"] for i in ids])
    return float(a.mean())


def spearman(x, y):
    from vispec.motivation.headroom import spearman as sp

    return sp(x, y)


def coupling_check(traces, budget=(3, 30)):
    """Realised vs expected first-level acceptance on the sampled trajectories (Prop. 2, depth 1)."""
    d, n = budget
    per_prompt = []
    for t1 in traces:
        with np.load(t1.path) as z:
            if "tgt_child_p" not in z.files:
                return None
            scores, child_p = z["node_scores"], z["tgt_child_p"]
        tr = t1.trace
        k = tr.top_k
        nb = int(level_bounds(k, d)[d])
        m = min(n - 1, nb)
        s = scores[:, :nb]
        # rank of each first-level candidate inside the depth-d tree (ties: lower index first)
        better = (s[:, None, :] > s[:, :k, None]) | ((s[:, None, :] == s[:, :k, None])
                                                     & (np.arange(nb)[None, None, :] < np.arange(k)[None, :, None]))
        rank = better.sum(axis=2)  # [P, k]
        inside = rank < m
        last = tr.last_position + 1  # roots that a real run can verify
        P = min(last, len(tr.greedy) - 1, child_p.shape[0])
        ok = np.isfinite(child_p[:P]).all(axis=1)
        expected = (child_p[:P] * inside[:P]).sum(axis=1)
        realised = tr.ranks[:P, 0, d] < m
        per_prompt.append((realised[ok].astype(float), expected[ok]))
    real = np.concatenate([r for r, _ in per_prompt])
    exp = np.concatenate([e for _, e in per_prompt])
    rng = np.random.default_rng(1)
    diffs = []
    for _ in range(4000):
        pick = rng.integers(0, len(per_prompt), len(per_prompt))
        rr = np.concatenate([per_prompt[i][0] for i in pick])
        ee = np.concatenate([per_prompt[i][1] for i in pick])
        diffs.append(rr.mean() - ee.mean())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"positions": int(len(real)), "realised_first_level_accept": float(real.mean()),
            "expected_first_level_accept": float(exp.mean()),
            "diff": float(real.mean() - exp.mean()), "diff_ci95": [float(lo), float(hi)],
            "z_naive": float((real.mean() - exp.mean()) / max(np.sqrt((exp * (1 - exp)).sum()) / len(exp), 1e-12))}


def compare(dataset, t1_run, cost_source, t0_too=True):
    res = {"dataset": dataset}
    tr1 = S.load_traces(t1_run, dataset)
    if not tr1:
        return None
    if not os.path.exists(os.path.join(S.LIVE, dataset)):  # no live logs (docvqa): sim + coupling only
        sim1 = sim_rows(tr1, None, None)
        res["t1_sim_only"] = {"prompts": len(sim1), "sim": acc_stats(sim1, sorted(sim1)),
                              "coupling_first_level": coupling_check(tr1)}
        return res
    live1 = live_rows(dataset, "t1")
    cost = prefix = None
    if cost_source:
        cost = S.load_cost(dataset, cost_source, t1_run)
        prefix = S.prefix_function(dataset)
    sim1 = sim_rows(tr1, cost, prefix)
    ids = sorted(set(sim1) & set(live1))
    res["t1"] = {"prompts": len(ids), "sim": acc_stats(sim1, ids), "live": acc_stats(live1, ids),
                 "live_all_100": acc_stats(live1, sorted(live1)),
                 "zero_share_diff_ci95": boot_diff(sim1, live1, ids, zero_share),
                 "mean_acc_diff_ci95": boot_diff(sim1, live1, ids, mean_acc),
                 "per_prompt_mean_acc_spearman": spearman([sim1[i]["acc"].mean() for i in ids],
                                                          [live1[i]["acc"].mean() for i in ids]),
                 "coupling_first_level": coupling_check(tr1)}
    if cost is not None:
        pre = {str(t.trace.sample_id): prefix(t.trace) for t in tr1}
        s_tps = np.array([sim1[i]["n_out"] / sim1[i]["wall"] for i in ids])
        l_tps = np.array([live1[i]["new_tokens"] / live1[i]["wall"] for i in ids])
        s_dec = sum(sim1[i]["wall"] - pre[i] for i in ids)
        l_dec = sum(live1[i]["wall"] - pre[i] for i in ids)
        s_cyc = sum(len(sim1[i]["acc"]) for i in ids)
        l_cyc = sum(len(live1[i]["acc"]) for i in ids)
        s_tok = sum(sim1[i]["n_out"] for i in ids)
        l_tok = sum(live1[i]["new_tokens"] for i in ids)
        res["t1"]["time"] = {
            "cost_source": cost_source, "cost": cost.to_dict(),
            "sim_tok_s_mean_prompt": float(s_tps.mean()), "live_tok_s_mean_prompt": float(l_tps.mean()),
            "sim_over_live_pct": float(100 * (s_tps.mean() / l_tps.mean() - 1)),
            "sim_decode_ms_per_cycle": float(1e3 * s_dec / s_cyc), "live_decode_ms_per_cycle": float(1e3 * l_dec / l_cyc),
            "decode_ms_per_cycle_sim_over_live_pct": float(100 * ((s_dec / s_cyc) / (l_dec / l_cyc) - 1)),
            "sim_decode_tok_s": float(s_tok / s_dec), "live_decode_tok_s": float(l_tok / l_dec),
            "note": "decode = wall minus the per-prompt prefix of the 11-23 T=0 profile (same prompt on both sides); "
                    "per-prompt tok/s mixes different sampled output lengths; live = upstream gen_spec_answer script "
                    "on 11-28 (GPUs 0-2), new_tokens include post-EOS tokens; sim = trace + cost model"}
    if t0_too:
        live0 = live_rows(dataset, "t0")
        tr0 = S.load_traces(S.T0_RUN, dataset)
        sim0 = sim_rows(tr0, None, None)
        ids0 = sorted(set(sim0) & set(live0))
        res["t0_reference"] = {"prompts": len(ids0), "sim": acc_stats(sim0, ids0), "live": acc_stats(live0, ids0),
                               "zero_share_diff_ci95": boot_diff(sim0, live0, ids0, zero_share),
                               "mean_acc_diff_ci95": boot_diff(sim0, live0, ids0, mean_acc),
                               "per_prompt_mean_acc_spearman": spearman([sim0[i]["acc"].mean() for i in ids0],
                                                                        [live0[i]["acc"].mean() for i in ids0])}
    return res


def table(results):
    lines = ["| dataset | T | prompts | zero-accept sim / live [95% CI of diff, pp] | mean accepted sim / live "
             "[95% CI of diff] | cycles/prompt sim / live | Spearman per prompt |", "|---|---|---|---|---|---|---|"]
    for r in results:
        if "t1_sim_only" in r:
            x = r["t1_sim_only"]["sim"]
            lines.append(f"| {r['dataset']} | 1 (sim only, no live log) | {r['t1_sim_only']['prompts']} | "
                         f"{100 * x['zero_share']:.1f}% / - | {x['mean_acc']:.3f} / - | {x['cycles_per_prompt']:.1f} / - | - |")
        for key, tname in (("t1", "1"), ("t0_reference", "0")):
            if key not in r:
                continue
            x = r[key]
            zs = x["zero_share_diff_ci95"]
            ma = x["mean_acc_diff_ci95"]
            lines.append(
                f"| {r['dataset']} | {tname} | {x['prompts']} | {100 * x['sim']['zero_share']:.1f}% / "
                f"{100 * x['live']['zero_share']:.1f}% [{100 * zs[0]:+.1f}, {100 * zs[1]:+.1f}] | "
                f"{x['sim']['mean_acc']:.3f} / {x['live']['mean_acc']:.3f} [{ma[0]:+.3f}, {ma[1]:+.3f}] | "
                f"{x['sim']['cycles_per_prompt']:.1f} / {x['live']['cycles_per_prompt']:.1f} | "
                f"{x['per_prompt_mean_acc_spearman'] if x['per_prompt_mean_acc_spearman'] is None else round(x['per_prompt_mean_acc_spearman'], 3)} |")
    lines.append("")
    lines.append("| dataset | coupling check: realised / expected first-level accept (3x30) | diff [95% CI] | positions |")
    lines.append("|---|---|---|---|")
    for r in results:
        c = (r.get("t1") or r.get("t1_sim_only") or {}).get("coupling_first_level")
        if c:
            lines.append(f"| {r['dataset']} | {c['realised_first_level_accept']:.4f} / {c['expected_first_level_accept']:.4f} | "
                         f"{c['diff']:+.4f} [{c['diff_ci95'][0]:+.4f}, {c['diff_ci95'][1]:+.4f}] | {c['positions']} |")
    times = [r for r in results if "time" in r.get("t1", {})]
    if times:
        lines += ["", "| dataset | decode ms/cycle sim / live (sim/live) | decode tok/s sim / live | per-prompt tok/s sim / live |",
                  "|---|---|---|---|"]
        for r in times:
            t = r["t1"]["time"]
            lines.append(f"| {r['dataset']} | {t['sim_decode_ms_per_cycle']:.2f} / {t['live_decode_ms_per_cycle']:.2f} "
                         f"({t['decode_ms_per_cycle_sim_over_live_pct']:+.1f}%) | {t['sim_decode_tok_s']:.1f} / "
                         f"{t['live_decode_tok_s']:.1f} | {t['sim_tok_s_mean_prompt']:.1f} / {t['live_tok_s_mean_prompt']:.1f} |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--t1-run", default=S.T1_RUN)
    p.add_argument("--datasets", default="coco_caption,sqa,textvqa,docvqa", help="docvqa: no live log (sim + coupling only)")
    p.add_argument("--cost-source", default="", help="'' (acceptance only), gpu4_t1, motivation_t0, ...")
    p.add_argument("--no-t0", action="store_true")
    p.add_argument("--out", default="")
    args = p.parse_args()
    results = []
    for ds in [d.strip() for d in args.datasets.split(",") if d.strip()]:
        r = compare(ds, args.t1_run, args.cost_source, not args.no_t0)
        if r is None:
            print(f"[consistency] {ds}: no T=1 traces in {args.t1_run}", flush=True)
            continue
        results.append(r)
    md = table(results)
    print(md)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(results, open(args.out, "w"), indent=1)
        open(os.path.splitext(args.out)[0] + ".md", "w").write(md + "\n")
        print(f"[consistency] wrote {args.out}")


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
