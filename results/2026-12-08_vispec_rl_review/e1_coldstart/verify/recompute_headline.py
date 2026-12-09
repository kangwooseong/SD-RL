"""Verifier: independent recomputation of E1's primary endpoint (read-only on E1 files; writes verify/).

1. Re-select the rule threshold on the 11-25 validation split and re-score every stored checkpoint on
   validation; confirm stored validation values and the selected (argmax, earliest-tie) checkpoints.
2. Rebuild the 246 held-out traces from the sealed_probe definition (own loader).
3. Recompute per-run R (selected checkpoint vs rule), the 16-run seed mean, TOST, and CIs with
   (a) E1's exact bootstrap (B=10000, seed 20261208) and (b) an independently coded bootstrap
   (B=10000, different seed), plus (c) a two-level bootstrap that also resamples the 16 runs.
4. Fairness probe: a finer confidence-threshold grid selected on validation only.
"""
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path("/ceph_data/jsh030809/SD-RL")
E1 = ROOT / "results/2026-12-08_vispec_rl_review/e1_coldstart"
sys.path.insert(0, str(ROOT))
DSS = ("coco_caption", "sqa", "textvqa", "docvqa")


def load_heldout(ot):
    from vispec.motivation.headroom import fit_cost
    from vispec.motivation.simulate import prefix_base
    from vispec.motivation.store import read_jsonl
    split = json.loads((ROOT / "results/2026-11-25_oracle_rl/splits.json").read_text())["datasets"]
    mot = ROOT / "vispec_data/motivation/main"
    vdir = ROOT / "vispec_data/drafter_rl/runs/replay/A0_v_seq/trace"
    vrows = [json.loads(l) for l in open(vdir / "index.jsonl")]
    tag = {"coco": "coco_caption", "sqa": "sqa", "textvqa": "textvqa", "docvqa": "docvqa"}
    out = {}
    for ds in DSS:
        tr = {str(x) for x in split[ds]["train"]}
        prof = [r for r in read_jsonl(str(mot / ds / "cycles.jsonl")) if str(r["sample_id"]) in tr]
        cost = fit_cost(prof)
        pre, fb = prefix_base(prof, cost)

        def pf(t, pre=pre, fb=fb):
            return max(0.0, pre.get(t.sample_id, fb(t.prompt_len)))
        eps = []
        if ds == "textvqa":
            used = {str(x) for k in ("train", "val", "test") for x in split[ds][k]}
            idx = {}
            for f in sorted(glob.glob(str(mot / ds / "trace/index*.jsonl"))):
                idx.update({str(r["sample_id"]): r for r in read_jsonl(f)})
            for sid in sorted(idx):
                if sid not in used:
                    eps.append(("mot", ot.load_episode(str(mot / ds / "trace" / idx[sid]["file"]), idx[sid], cost, pf)))
        for info in vrows:
            if tag[info["file"].split("_")[0]] == ds:
                eps.append(("vset", ot.load_episode(str(vdir / info["file"]), info, cost, pf)))
        out[ds] = eps
    return out


def ratio(sa, sr, strata):
    return float(np.mean([sa[s].mean() / sr[s].mean() for s in strata]))


def main():
    from vispec.rl import oracle_train as ot
    t0 = time.time()
    split = json.loads((ROOT / "results/2026-11-25_oracle_rl/splits.json").read_bytes())["datasets"]
    data = ot.load_episodes(ROOT / "vispec_data/motivation/main", split)
    val = data["val"]
    rep = {}

    # ---- 1. rule threshold + checkpoint re-scoring on validation
    rule_val = {tau: ot.relative_speed(val, lambda ep, tau=tau: ot.confidence_actions(ep, tau)) for tau in ot.CONFIDENCE_THRESHOLDS}
    thr = max(ot.CONFIDENCE_THRESHOLDS, key=lambda t: rule_val[t])
    rep["rule_threshold"] = thr
    rep["rule_val"] = rule_val[thr]
    sel, mism, maxdiff = {}, [], 0.0
    for kind in ("oracle", "gain"):
        for seed in range(8):
            key = f"{kind}_s{seed}"
            r = json.loads((E1 / f"runs/{key}.json").read_text())
            ups = sorted(int(u) for u in r["checkpoints"])
            vals = []
            for u in ups:
                c = r["checkpoints"][str(u)]
                v = ot.relative_speed(val, lambda ep, p=c["policy"]: ot.policy_actions(ep, p))
                maxdiff = max(maxdiff, abs(v - c["validation_vs_fixed20"]))
                vals.append(v)
            b = ups[int(np.argmax(vals))]
            sel[key] = (b, r["checkpoints"][str(b)]["policy"], vals[int(np.argmax(vals))])
            if b != r["best"]["update"]:
                mism.append((key, b, r["best"]["update"]))
            assert len(ups) == 31 and ups[0] == 1 and ups[-1] == 300, (key, ups[:3], ups[-3:])
    rep["validation_rescore_max_abs_diff"] = maxdiff
    rep["selection_mismatches"] = mism
    rep["selected_updates"] = {k: v[0] for k, v in sel.items()}
    print("validation re-score max |diff|", maxdiff, "selection mismatches", mism, flush=True)

    # ---- 2. held-out traces
    held = load_heldout(ot)
    counts = [len(held[d]) for d in DSS]
    rep["heldout_counts"] = counts
    eps = [ep for d in DSS for _, ep in held[d]]
    dsid = np.array([d for d in DSS for _ in held[d]])
    src = np.array([s for d in DSS for s, _ in held[d]])
    strata = [np.flatnonzero(dsid == d) for d in DSS]
    nout = np.array([ep.n_out for ep in eps], float)

    def speed(fn):
        return nout / np.array([ot.simulate(ep, fn(ep))[0] for ep in eps])
    s_rule = speed(lambda ep: ot.confidence_actions(ep, thr))
    S = {k: speed(lambda ep, p=v[1]: ot.policy_actions(ep, p)) for k, v in sel.items()}
    per = {k: 100 * (ratio(s, s_rule, strata) - 1) for k, s in S.items()}
    rep["per_run_pct"] = per
    mean_pct = float(np.mean(list(per.values())))
    rep["seed_mean_pct"] = mean_pct

    # (a) E1's exact bootstrap scheme
    rng = np.random.default_rng(20261208)
    boot = [s[rng.integers(0, len(s), size=(10000, len(s)))] for s in strata]

    def bratio(sa, sr, boot):
        return np.mean([sa[b].mean(axis=1) / sr[b].mean(axis=1) for b in boot], axis=0)
    BR = {k: bratio(s, s_rule, boot) for k, s in S.items()}
    lo, hi = np.percentile(np.mean(list(BR.values()), axis=0), [5, 95])
    rep["seed_mean_ci90_pct_e1_scheme"] = [100 * (lo - 1), 100 * (hi - 1)]
    rep["per_run_ci90_pct_e1_scheme"] = {k: [100 * (np.percentile(v, 5) - 1), 100 * (np.percentile(v, 95) - 1)] for k, v in BR.items()}
    rep["tost_pass_e1_scheme"] = int(sum((np.percentile(v, 5) > 0.99) and (np.percentile(v, 95) < 1.01) for v in BR.values()))
    rep["n_ci_lo_above_0"] = int(sum(np.percentile(v, 5) > 1 for v in BR.values()))
    rep["n_ci_hi_below_0"] = int(sum(np.percentile(v, 95) < 1 for v in BR.values()))

    # (b) independent bootstrap: different seed, loop implementation, 95% CI too
    rng2 = np.random.default_rng(777)
    keys = list(S)
    bm, bper = [], {k: [] for k in keys}
    for _ in range(10000):
        idx = [rng2.choice(s, size=len(s), replace=True) for s in strata]
        rr = {k: np.mean([S[k][i].mean() / s_rule[i].mean() for i in idx]) for k in keys}
        for k in keys:
            bper[k].append(rr[k])
        bm.append(np.mean(list(rr.values())))
    bm = np.array(bm)
    rep["seed_mean_ci90_pct_independent"] = (100 * (np.percentile(bm, [5, 95]) - 1)).tolist()
    rep["seed_mean_ci95_pct_independent"] = (100 * (np.percentile(bm, [2.5, 97.5]) - 1)).tolist()
    rep["tost_pass_independent"] = int(sum((np.percentile(bper[k], 5) > 0.99) and (np.percentile(bper[k], 95) < 1.01) for k in keys))
    rep["frac_boot_seed_mean_above_0"] = float(np.mean(bm > 1))

    # (c) two-level bootstrap: resample the 16 runs (within reward kind) and prompts
    rng3 = np.random.default_rng(4242)
    BRm = np.array([BR[k] for k in keys])  # 16 x B (E1 prompt resamples)
    kinds = np.array([k.split("_")[0] for k in keys])
    two = []
    for b in range(10000):
        rows = np.concatenate([rng3.choice(np.flatnonzero(kinds == kk), size=8) for kk in ("oracle", "gain")])
        two.append(BRm[rows, b].mean())
    rep["seed_mean_ci90_pct_two_level"] = (100 * (np.percentile(two, [5, 95]) - 1)).tolist()

    # per source (A2) point estimates
    for name in ("mot", "vset"):
        m = src == name
        st = [np.flatnonzero((dsid == d) & m) for d in DSS if ((dsid == d) & m).any()]
        rep[f"a2_{name}_seed_mean_pct"] = float(np.mean([100 * (ratio(s, s_rule, st) - 1) for s in S.values()]))

    # ---- 4. fairness probe: finer threshold grid chosen on validation only
    grid = np.unique(np.round(np.concatenate([np.geomspace(0.02, 0.7, 60), ot.CONFIDENCE_THRESHOLDS]), 5))
    gv = {float(t): ot.relative_speed(val, lambda ep, t=t: ot.confidence_actions(ep, t)) for t in grid}
    tbest = max(gv, key=gv.get)
    s_fine = speed(lambda ep: ot.confidence_actions(ep, tbest))
    rep["fine_rule"] = {"tau": tbest, "val": gv[tbest], "heldout_vs_tau0.1_pct": 100 * (ratio(s_fine, s_rule, strata) - 1),
                        "ppo_seed_mean_vs_fine_rule_pct": float(np.mean([100 * (ratio(s, s_fine, strata) - 1) for s in S.values()]))}
    BRf = np.mean([bratio(s, s_fine, boot) for s in S.values()], axis=0)
    rep["fine_rule"]["ppo_seed_mean_vs_fine_rule_ci90_pct"] = (100 * (np.percentile(BRf, [5, 95]) - 1)).tolist()
    rep["fine_rule"]["top5_val_taus"] = sorted(gv.items(), key=lambda kv: -kv[1])[:5]
    rep["seconds"] = time.time() - t0
    (E1 / "verify/recompute_headline.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps(rep, indent=1, default=float), flush=True)


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
