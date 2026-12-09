"""Verifier fairness probe: was the confidence-rule rival tuned with effort comparable to PPO's selection?
Selects tau on finer grids using the 11-25 VALIDATION split (and, separately, the TRAIN split) only, then
scores on the 246 held-out traces (and test71, exploratory) with E1's bootstrap scheme
(paired, prompt-level, dataset-stratified percentile, B=10000, seed 20261208). Read-only on E1 files."""
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/ceph_data/jsh030809/SD-RL")
E1 = ROOT / "results/2026-12-08_vispec_rl_review/e1_coldstart"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(E1 / "verify"))
DSS = ("coco_caption", "sqa", "textvqa", "docvqa")


class TS:
    def __init__(self, eps_by_ds, ot):
        self.ot = ot
        self.eps = [ep for d in DSS for ep in eps_by_ds[d]]
        dsid = np.array([d for d in DSS for _ in eps_by_ds[d]])
        self.strata = [np.flatnonzero(dsid == d) for d in DSS]
        self.nout = np.array([ep.n_out for ep in self.eps], float)
        rng = np.random.default_rng(20261208)
        self.boot = [s[rng.integers(0, len(s), size=(10000, len(s)))] for s in self.strata]

    def speed(self, fn):
        return self.nout / np.array([self.ot.simulate(ep, fn(ep))[0] for ep in self.eps])

    def R(self, a, r):
        return float(np.mean([a[s].mean() / r[s].mean() for s in self.strata]))

    def B(self, a, r):
        return np.mean([a[b].mean(axis=1) / r[b].mean(axis=1) for b in self.boot], axis=0)


def ci(bs):
    lo, hi = np.percentile(bs, [5, 95])
    return [100 * (lo - 1), 100 * (hi - 1)]


def main():
    from vispec.rl import oracle_train as ot
    from recompute_headline import load_heldout
    split = json.loads((ROOT / "results/2026-11-25_oracle_rl/splits.json").read_bytes())["datasets"]
    data = ot.load_episodes(ROOT / "vispec_data/motivation/main", split)
    val, train, test = data["val"], data["train"], data["test"]
    held = load_heldout(ot)
    H = TS({d: [ep for _, ep in held[d]] for d in DSS}, ot)
    T = TS(test, ot)
    raw = json.loads((E1 / "eval_raw.json").read_text())
    add = json.loads((E1 / "eval_addendum.json").read_text())
    sel = {k: v["selected_policy"] for k, v in raw["runs"].items()}
    a1 = {}
    for k in sel:
        r = json.loads((E1 / f"runs_u1000/{k}.json").read_text())
        a1[k] = r["checkpoints"][str(add["A1_u1000"]["runs"][k]["selected_update"])]["policy"]
    warm = json.load(open(ROOT / "vispec_data/oracle_rl/20261125/train_warm/policies.json"))["policies"]
    pol = lambda p: (lambda ep, p=p: ot.policy_actions(ep, p))
    rule = lambda t: (lambda ep, t=t: ot.confidence_actions(ep, t))
    SH = {k: H.speed(pol(p)) for k, p in sel.items()}
    ST = {k: T.speed(pol(p)) for k, p in sel.items()}
    SA1 = {k: H.speed(pol(p)) for k, p in a1.items()}
    SW = {k: H.speed(pol(p)) for k, p in warm.items()}
    r01_h, r01_t = H.speed(rule(0.1)), T.speed(rule(0.1))
    peaks300 = np.array([raw["runs"][k]["peak_validation"] for k in sel])
    peaks1000 = np.array([add["A1_u1000"]["runs"][k]["selected_validation"] for k in sel])
    out = {}
    base = list(ot.CONFIDENCE_THRESHOLDS)
    for label, split_eps in (("val", val), ("train", train)):
        for n in (7, 15, 30, 60, 120, 240):
            grid = base if n == 7 else sorted(set(np.round(np.geomspace(0.02, 0.7, n), 6).tolist()) | set(base))
            sc = {float(t): ot.relative_speed(split_eps, rule(t)) for t in grid}
            tau = max(sc, key=sc.get)
            rv = ot.relative_speed(val, rule(tau))
            rh, rt = H.speed(rule(tau)), T.speed(rule(tau))
            per = {k: H.B(s, rh) for k, s in SH.items()}
            row = {"n_grid": len(grid), "tau": tau, "val_score_of_tau": rv,
                   "heldout_rule_vs_tau0.1_pct": 100 * (H.R(rh, r01_h) - 1), "heldout_rule_vs_tau0.1_ci90": ci(H.B(rh, r01_h)),
                   "ppo_selected_seed_mean_pct": float(np.mean([100 * (H.R(s, rh) - 1) for s in SH.values()])),
                   "ppo_selected_seed_mean_ci90": ci(np.mean(list(per.values()), axis=0)),
                   "ppo_selected_range_pct": [min(100 * (H.R(s, rh) - 1) for s in SH.values()), max(100 * (H.R(s, rh) - 1) for s in SH.values())],
                   "n_tost_pass": int(sum(np.percentile(b, 5) > 0.99 and np.percentile(b, 95) < 1.01 for b in per.values())),
                   "n_ci_hi_below_0": int(sum(np.percentile(b, 95) < 1 for b in per.values())),
                   "n_ci_lo_above_0": int(sum(np.percentile(b, 5) > 1 for b in per.values())),
                   "worst_run_ci90": min((ci(b) for b in per.values()), key=lambda c: c[0]),
                   "a1_u1000_selected_seed_mean_pct": float(np.mean([100 * (H.R(s, rh) - 1) for s in SA1.values()])),
                   "a1_u1000_selected_seed_mean_ci90": ci(np.mean([H.B(s, rh) for s in SA1.values()], axis=0)),
                   "warm1125_vs_rule_pct": {k: 100 * (H.R(s, rh) - 1) for k, s in SW.items()},
                   "warm1125_vs_rule_ci90": {k: ci(H.B(s, rh)) for k, s in SW.items()},
                   "test71_rule_vs_tau0.1_pct": 100 * (T.R(rt, r01_t) - 1),
                   "test71_ppo_seed_mean_pct": float(np.mean([100 * (T.R(s, rt) - 1) for s in ST.values()])),
                   "test71_ppo_seed_mean_ci90": ci(np.mean([T.B(s, rt) for s in ST.values()], axis=0)),
                   "n_ppo300_val_peak_ge_rule_val": int((peaks300 >= rv).sum()),
                   "n_ppo1000_val_sel_ge_rule_val": int((peaks1000 >= rv).sum())}
            out[f"{label}_grid{n}"] = row
            print(f"{label:5s} grid {len(grid):3d}: tau {tau:.4f} val {rv:.4f} | held-out rule vs 0.1 {row['heldout_rule_vs_tau0.1_pct']:+.2f}% "
                  f"[{row['heldout_rule_vs_tau0.1_ci90'][0]:+.2f}, {row['heldout_rule_vs_tau0.1_ci90'][1]:+.2f}] | PPO seed mean "
                  f"{row['ppo_selected_seed_mean_pct']:+.2f}% [{row['ppo_selected_seed_mean_ci90'][0]:+.2f}, {row['ppo_selected_seed_mean_ci90'][1]:+.2f}] "
                  f"TOST {row['n_tost_pass']}/16 hi<0 {row['n_ci_hi_below_0']} lo>0 {row['n_ci_lo_above_0']} worst {np.round(row['worst_run_ci90'], 2).tolist()} | "
                  f"A1 {row['a1_u1000_selected_seed_mean_pct']:+.2f}% | warm {np.round(list(row['warm1125_vs_rule_pct'].values()), 2).tolist()} | "
                  f"test71 PPO {row['test71_ppo_seed_mean_pct']:+.2f}% | val peaks>=rule 300u {row['n_ppo300_val_peak_ge_rule_val']}/16, 1000u {row['n_ppo1000_val_sel_ge_rule_val']}/16",
                  flush=True)
    (E1 / "verify/fine_rule.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
