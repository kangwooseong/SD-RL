"""E1 addendum (post hoc, exploratory; see PROTOCOL.md "Addendum A").

A1: 1000-update convergence check. Verifies that the first 300 updates reproduce the main runs. Then,
    using the 246 held-out traces, scores two checkpoints per run against the rule: the
    validation-selected one (best of 101) and the last one (u1000).
A2: Splits the held-out R of the primary (300-update) selected checkpoints by source: the 46
    motivation TextVQA traces versus the 200 V-set replays.
The statistics match eval_heldout.py (paired, prompt-level, dataset-stratified percentile bootstrap,
B=10000).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path("/ceph_data/jsh030809/SD-RL")
OUT = ROOT / "results/2026-12-08_vispec_rl_review/e1_coldstart"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OUT / "code"))
B = 10000
BOOT_SEED = 20261208
KINDS = ("oracle", "gain")
SEEDS = tuple(range(8))


class Strata:
    """tok/s per prompt for several arms over named strata (non-empty), with paired stratified bootstrap."""

    def __init__(self, strata_eps, rule_fn, ot):
        self.ot = ot
        self.names = [n for n, eps in strata_eps if eps]
        self.eps, lab = [], []
        for n, eps in strata_eps:
            for ep in eps:
                self.eps.append(ep)
                lab.append(n)
        lab = np.array(lab)
        self.idx = [np.flatnonzero(lab == n) for n in self.names]
        self.nout = np.array([ep.n_out for ep in self.eps], float)
        rng = np.random.default_rng(BOOT_SEED)
        self.boot = [s[rng.integers(0, len(s), size=(B, len(s)))] for s in self.idx]
        self.speed = {}
        self.add("rule", rule_fn)

    def add(self, arm, fn):
        self.speed[arm] = self.nout / np.array([self.ot.simulate(ep, fn(ep))[0] for ep in self.eps])

    def summary(self, arm, ref="rule"):
        pt = float(np.mean([self.speed[arm][s].mean() / self.speed[ref][s].mean() for s in self.idx]))
        bs = np.mean([self.speed[arm][b].mean(axis=1) / self.speed[ref][b].mean(axis=1) for b in self.boot], axis=0)
        lo, hi = np.percentile(bs, [5, 95])
        return {"R": pt, "pct": 100 * (pt - 1), "ci90": [float(lo), float(hi)],
                "ci90_pct": [100 * (lo - 1), 100 * (hi - 1)], "tost_1pct": bool(lo > 0.99 and hi < 1.01),
                "n": int(sum(len(s) for s in self.idx))}

    def mean_of(self, arms, ref="rule"):
        pt = float(np.mean([self.summary(a, ref)["R"] for a in arms]))
        bs = np.mean([np.mean([self.speed[a][b].mean(axis=1) / self.speed[ref][b].mean(axis=1) for b in self.boot], axis=0)
                      for a in arms], axis=0)
        lo, hi = np.percentile(bs, [5, 95])
        return {"R": pt, "pct": 100 * (pt - 1), "ci90_pct": [100 * (lo - 1), 100 * (hi - 1)]}


def main():
    from vispec.rl import oracle_train as ot
    from eval_heldout import DSS, load_sealed
    t0 = time.time()
    sealed, _ = load_sealed(ot)
    thr = 0.1  # validation-selected in eval_heldout.py (asserted there)
    rule_fn = lambda ep: ot.confidence_actions(ep, thr)
    raw = json.loads((OUT / "eval_raw.json").read_text())
    assert raw["protocol"]["rule_threshold"] == thr

    # ---- A1: 1000-update runs
    a1 = {"runs": {}}
    held = Strata([(d, [ep for _, ep in sealed[d]]) for d in DSS], rule_fn, ot)
    for kind in KINDS:
        for seed in SEEDS:
            key = f"{kind}_s{seed}"
            long = json.loads((OUT / f"runs_u1000/{key}.json").read_text())
            short = json.loads((OUT / f"runs/{key}.json").read_text())
            ck = {int(u): c for u, c in long["checkpoints"].items()}
            ups = sorted(ck)
            # determinism: first 300 updates identical to the main run
            same = all(ck[int(u)]["policy"] == c["policy"] and ck[int(u)]["validation_vs_fixed20"] == c["validation_vs_fixed20"]
                       for u, c in short["checkpoints"].items() if int(u) <= 300)
            same_cycles = all(a["cycles"] == b["cycles"] for a, b in zip(long["logs"][:300], short["logs"]))
            vals = np.array([ck[u]["validation_vs_fixed20"] for u in ups])
            sel = ups[int(np.argmax(vals))]
            assert sel == long["best"]["update"]
            for u in (sel, max(ups)):
                p = ck[u]["policy"]
                held.add(f"{key}_u{u}", lambda ep, p=p: ot.policy_actions(ep, p))
            late = [ck[u]["validation_vs_fixed20"] for u in ups if u >= 500]
            a1["runs"][key] = {
                "first300_identical_to_main_run": bool(same and same_cycles),
                "selected_update": sel, "selected_validation": ck[sel]["validation_vs_fixed20"],
                "final_validation_u1000": ck[max(ups)]["validation_vs_fixed20"],
                "validation_u500_1000_mean": float(np.mean(late)), "validation_u500_1000_min": float(np.min(late)),
                "validation_u500_1000_max": float(np.max(late)),
                "selected_heldout": held.summary(f"{key}_u{sel}"),
                "last_heldout": held.summary(f"{key}_u{max(ups)}"),
                "val_curve": {str(u): ck[u]["validation_vs_fixed20"] for u in ups}}
    for label, members in (("oracle", [f"oracle_s{s}" for s in SEEDS]), ("gain", [f"gain_s{s}" for s in SEEDS]),
                           ("all16", [f"{k}_s{s}" for k in KINDS for s in SEEDS])):
        for which in ("selected", "last"):
            arms = [f"{m}_u{a1['runs'][m]['selected_update'] if which == 'selected' else 1000}" for m in members]
            pcts = np.array([held.summary(a)["pct"] for a in arms])
            a1[f"pooled_{label}_{which}"] = {
                "mean_pct": float(pcts.mean()), "sd_pct": float(pcts.std(ddof=1)), "min_pct": float(pcts.min()),
                "max_pct": float(pcts.max()), "n_tost_pass": int(sum(held.summary(a)["tost_1pct"] for a in arms)),
                "n_ci_lo_above_0": int(sum(held.summary(a)["ci90"][0] > 1 for a in arms)),
                "seed_averaged": held.mean_of(arms)}
    rv = raw["validation_levels"]["rule_tau_0.1"]
    a1["n_selected_validation_ge_rule"] = int(sum(r["selected_validation"] >= rv for r in a1["runs"].values()))
    a1["n_final_validation_ge_rule"] = int(sum(r["final_validation_u1000"] >= rv for r in a1["runs"].values()))

    # ---- A2: per-source split of the primary selected checkpoints
    a2 = {}
    mot = Strata([("textvqa_mot", [ep for s, ep in sealed["textvqa"] if s == "mot"])], rule_fn, ot)
    vset = Strata([(d, [ep for s, ep in sealed[d] if s == "vset"]) for d in DSS], rule_fn, ot)
    prim = raw["trace_sets"]["heldout246"]["primary_selected"]
    for key, p in prim.items():
        pol = raw["runs"][key]["selected_policy"]
        fn = lambda ep, pol=pol: ot.policy_actions(ep, pol)
        mot.add(key, fn)
        vset.add(key, fn)
        a2[key] = {"update": p["update"], "mot_textvqa46": mot.summary(key), "vset200": vset.summary(key)}
    warm = json.load(open(ROOT / "vispec_data/oracle_rl/20261125/train_warm/policies.json"))
    for name in ("oracle", "gain"):
        pol = warm["policies"][name]
        fn = lambda ep, pol=pol: ot.policy_actions(ep, pol)
        mot.add(f"warm1125_{name}", fn)
        vset.add(f"warm1125_{name}", fn)
        a2[f"warm1125_{name}"] = {"mot_textvqa46": mot.summary(f"warm1125_{name}"),
                                  "vset200": vset.summary(f"warm1125_{name}")}
    keys16 = list(prim)
    a2["seed_mean_all16"] = {"mot_textvqa46": mot.mean_of(keys16), "vset200": vset.mean_of(keys16)}
    out = {"A1_u1000": a1, "A2_per_source": a2}
    (OUT / "eval_addendum.json").write_text(json.dumps(out, indent=1))
    print(f"wrote eval_addendum.json in {time.time() - t0:.1f}s", flush=True)

    print("A1 (1000 updates): run | first300 identical | sel u, val | u1000 val | held-out sel [CI] TOST | held-out u1000 [CI] TOST")
    for key, r in a1["runs"].items():
        s, l = r["selected_heldout"], r["last_heldout"]
        print(f"{key:10s} {r['first300_identical_to_main_run']} u{r['selected_update']:4d} {r['selected_validation']:.4f} | "
              f"{r['final_validation_u1000']:.4f} (u500-1000 mean {r['validation_u500_1000_mean']:.4f}) | "
              f"{s['pct']:+.2f}% [{s['ci90_pct'][0]:+.2f}, {s['ci90_pct'][1]:+.2f}] {'PASS' if s['tost_1pct'] else 'fail'} | "
              f"{l['pct']:+.2f}% [{l['ci90_pct'][0]:+.2f}, {l['ci90_pct'][1]:+.2f}] {'PASS' if l['tost_1pct'] else 'fail'}")
    for k, v in a1.items():
        if k.startswith("pooled"):
            sa = v["seed_averaged"]
            print(f"{k:24s} mean {v['mean_pct']:+.2f} sd {v['sd_pct']:.2f} [{v['min_pct']:+.2f}, {v['max_pct']:+.2f}] TOST {v['n_tost_pass']}/"
                  f"{8 if 'all16' not in k else 16} lo>0 {v['n_ci_lo_above_0']} | seed-avg {sa['pct']:+.2f} [{sa['ci90_pct'][0]:+.2f}, {sa['ci90_pct'][1]:+.2f}]")
    print("selected val >= rule:", a1["n_selected_validation_ge_rule"], "/16; u1000 val >= rule:", a1["n_final_validation_ge_rule"], "/16")
    print("A2 per source (primary selected):")
    for key, r in a2.items():
        m, v = r["mot_textvqa46"], r["vset200"]
        print(f"{key:16s} mot46 {m['pct']:+.2f}% [{m['ci90_pct'][0]:+.2f}, {m['ci90_pct'][1]:+.2f}] | vset200 {v['pct']:+.2f}% "
              f"[{v['ci90_pct'][0]:+.2f}, {v['ci90_pct'][1]:+.2f}]")


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
