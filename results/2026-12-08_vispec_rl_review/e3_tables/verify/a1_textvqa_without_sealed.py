"""Verifier check: the (a1) motivation ladder for TextVQA uses all 100 motivation traces, 46 of which belong to
the 246 sealed traces. Recompute the TextVQA (a1) rungs and the mean over datasets on the 54 split traces only
(cost model from all profiled prompts as in 11-23, and from the 54 split prompts only).
Usage: python -B a1_textvqa_without_sealed.py <out_json>
"""
import json
import sys

ROOT = "/ceph_data/jsh030809/SD-RL"
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

TAUS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7)


def ladder(traces, rows_cost, rows_prefix):
    from vispec.motivation.headroom import DatasetSim, _cross_fit, fit_cost
    from vispec.motivation.simulate import Budgets, prefix_base

    cost = fit_cost(rows_cost)
    dmax = min(t.dmax for t in traces)
    budgets = Budgets.grid([d for d in range(1, 9) if d <= dmax], list(range(10, 90, 10)), traces[0].top_k)
    action = np.isin(budgets.depth, list(range(1, 7))) & np.isin(budgets.total_token, list(range(10, 70, 10)))
    per_sample, fallback = prefix_base(rows_prefix, cost)
    sim = DatasetSim("textvqa", traces, cost, lambda t: per_sample.get(t.sample_id, fallback(t.prompt_len)),
                     budgets, action, (3, 30))
    act = np.flatnonzero(sim.action)
    cvf, picks_f = _cross_fit(sim.speed[:, act], sim.ref, seed=0)
    cand, names = [], []
    for size in sorted({int(x) for x in budgets.total_token[act]}):
        for tau in TAUS:
            cand.append(sim.rule(size, float(np.log(tau)), int(budgets.depth[act].max()))[0])
            names.append(f"n{size}_tau{tau}")
    cand = np.stack(cand, axis=1)
    cvr, picks_r = _cross_fit(cand, sim.ref, seed=0)
    sp_dp, ro_dp = sim.oracle(act)
    final = float(cost.tree_part(budgets.depth[act], budgets.size[act]).min())
    tables = []
    for t, acc in zip(sim.traces, sim.acc):
        a = acc[:, act]
        p = np.arange(acc.shape[0])[:, None]
        cyc = cost.tree_part(budgets.depth[act], budgets.size[act])[None, :] + cost.verify(budgets.size[act][None, :], t.prompt_len + p) + cost.draft(0, 0, a + 1)
        tables.append(act[np.argmax((a + 1) / cyc, axis=1)])
    sp_gr, ro_gr = sim._dynamic(tables, final)
    g = lambda s: float(100 * (s.mean() / sim.ref.mean() - 1))
    t_dp = np.array([r.n_out for r in ro_dp]) / sp_dp
    t_gr = np.array([r.n_out for r in ro_gr]) / sp_gr
    return {"n": len(traces), "cv_fixed": float(cvf), "cv_rule": float(cvr),
            "rule_picks": {names[i]: float(p) for i, p in enumerate(picks_r) if p > 0},
            "dp36": g(sp_dp), "one_cycle36": g(sp_gr),
            "S36_full": float(100 * (t_gr.sum() - t_dp.sum()) / t_gr.sum()),
            "gap_share": float(100 * (g(sp_gr) - cvr) / (g(sp_dp) - cvr))}


def main():
    from vispec.motivation.headroom import load_traces
    from vispec.motivation.store import read_jsonl

    split = json.load(open(f"{ROOT}/results/2026-11-25_oracle_rl/splits.json"))["datasets"]["textvqa"]
    ids = {str(x) for k in ("train", "val", "test") for x in split[k]}
    d = f"{ROOT}/vispec_data/motivation/main/textvqa"
    rows = read_jsonl(f"{d}/cycles.jsonl")
    rows_split = [r for r in rows if str(r["sample_id"]) in ids]
    traces = load_traces(d)
    out = {"all100_cost_all": ladder(traces, rows, rows),
           "split54_cost_all": ladder([t for t in traces if t.sample_id in ids], rows, rows),
           "split54_cost_split": ladder([t for t in traces if t.sample_id in ids], rows_split, rows_split)}
    for k, v in out.items():
        print(k, json.dumps({kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()}), flush=True)
    json.dump(out, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
