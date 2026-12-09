"""E1 evaluation: frozen cold-start PPO checkpoints against the validation-selected confidence rule.

Adapted from evidence/c2_coldstart/sealed_probe.py. The 246 unused traces are defined exactly as there:
the 46 motivation TextVQA traces outside the 11-25 splits, plus the 200 A0 V-set replays. Each dataset
uses the cost and prefix model fit on its own 11-25 train-split profile.

The statistic for arm A against the rule is
  R = mean over datasets d of [mean_{prompts in d} tok/s(A) / mean_{prompts in d} tok/s(rule)].
CIs come from a paired, prompt-level percentile bootstrap, stratified by dataset (B = 10000, seed
20261208), using the same resample indices for every arm. TOST(+-1%) passes iff the 90% CI lies inside
(0.99, 1.01). Checkpoints and thresholds are selected on the 11-25 validation split only.
"""
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path("/ceph_data/jsh030809/SD-RL")
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results/2026-12-08_vispec_rl_review/e1_coldstart"
DSS = ("coco_caption", "sqa", "textvqa", "docvqa")
B = 10000
BOOT_SEED = 20261208
KINDS = ("oracle", "gain")
SEEDS = tuple(range(8))


def load_sealed(ot):
    """Verbatim trace selection from sealed_probe.py."""
    from vispec.motivation.headroom import fit_cost
    from vispec.motivation.simulate import prefix_base
    from vispec.motivation.store import read_jsonl
    split = json.load(open(f"{ROOT}/results/2026-11-25_oracle_rl/splits.json"))["datasets"]
    mot = f"{ROOT}/vispec_data/motivation/main"
    vdir = f"{ROOT}/vispec_data/drafter_rl/runs/replay/A0_v_seq/trace"
    vrows = [json.loads(l) for l in open(f"{vdir}/index.jsonl")]
    prefix_map = {"coco": "coco_caption", "sqa": "sqa", "textvqa": "textvqa", "docvqa": "docvqa"}
    sealed, ids = {}, {}
    for ds in DSS:
        train_ids = set(map(str, split[ds]["train"]))
        profile = [r for r in read_jsonl(f"{mot}/{ds}/cycles.jsonl") if str(r["sample_id"]) in train_ids]
        cost = fit_cost(profile)
        prefixes, fallback = prefix_base(profile, cost)
        pf = lambda t, prefixes=prefixes, fallback=fallback: max(0.0, prefixes.get(t.sample_id, fallback(t.prompt_len)))
        eps, sids = [], []
        if ds == "textvqa":
            used = {str(x) for k in ("train", "val", "test") for x in split[ds][k]}
            idx = {}
            for f in sorted(glob.glob(f"{mot}/{ds}/trace/index*.jsonl")):
                idx.update({str(r["sample_id"]): r for r in read_jsonl(f)})
            for sid, info in sorted(idx.items()):
                if sid not in used:
                    eps.append(("mot", ot.load_episode(f"{mot}/{ds}/trace/{info['file']}", info, cost, pf)))
                    sids.append(f"mot:{sid}")
        for info in vrows:
            if prefix_map[info["file"].split("_")[0]] == ds:
                eps.append(("vset", ot.load_episode(f"{vdir}/{info['file']}", info, cost, pf)))
                sids.append(f"vset:{info['file']}")
        sealed[ds] = eps
        ids[ds] = sids
    return sealed, ids


class TraceSet:
    """Per-prompt simulated tok/s for many arms on one trace set, plus paired stratified bootstrap."""

    def __init__(self, name, episodes_by_ds, rule_fn, ot):
        self.name, self.ot = name, ot
        self.eps, self.dsid = [], []
        for ds in DSS:
            for ep in episodes_by_ds[ds]:
                self.eps.append(ep)
                self.dsid.append(ds)
        self.dsid = np.array(self.dsid)
        self.nout = np.array([ep.n_out for ep in self.eps], float)
        self.strata = [np.flatnonzero(self.dsid == d) for d in DSS]
        rng = np.random.default_rng(BOOT_SEED)
        self.boot = [s[rng.integers(0, len(s), size=(B, len(s)))] for s in self.strata]
        self.rule_actions = [rule_fn(ep) for ep in self.eps]
        self.speed, self.depth, self.agree = {}, {}, {}
        self.add("rule", rule_fn)

    def add(self, arm, fn):
        walls, depths, agree, total = [], [], 0, 0
        for ep, ra in zip(self.eps, self.rule_actions):
            act = fn(ep)
            wall, depth = self.ot.simulate(ep, act)
            walls.append(wall)
            depths.append(depth)
            agree += int(np.sum(act == ra))
            total += len(act)
        self.speed[arm] = self.nout / np.array(walls)
        self.depth[arm] = np.array(depths)
        self.agree[arm] = agree / total

    def ratio(self, arm, ref="rule"):
        return float(np.mean([self.speed[arm][s].mean() / self.speed[ref][s].mean() for s in self.strata]))

    def boot_ratio(self, arm, ref="rule"):
        return np.mean([self.speed[arm][b].mean(axis=1) / self.speed[ref][b].mean(axis=1) for b in self.boot], axis=0)

    def summary(self, arm, ref="rule"):
        pt = self.ratio(arm, ref)
        bs = self.boot_ratio(arm, ref)
        lo, hi = np.percentile(bs, [5, 95])
        per = {d: float(self.speed[arm][s].mean() / self.speed[ref][s].mean()) for d, s in zip(DSS, self.strata)}
        return {"R": pt, "pct": 100 * (pt - 1), "ci90": [float(lo), float(hi)],
                "ci90_pct": [100 * (lo - 1), 100 * (hi - 1)], "tost_1pct": bool(lo > 0.99 and hi < 1.01),
                "ci_excludes_0": bool(lo > 1 or hi < 1), "per_dataset_R": per,
                "mean_depth": float(self.depth[arm].mean()), "agree_with_rule": float(self.agree[arm]),
                "boot_sd_pct": float(100 * bs.std())}

    def mean_of_arms(self, arms, ref="rule"):
        """Seed-averaged R with prompt-bootstrap CI (policies held fixed)."""
        pt = float(np.mean([self.ratio(a, ref) for a in arms]))
        bs = np.mean([self.boot_ratio(a, ref) for a in arms], axis=0)
        lo, hi = np.percentile(bs, [5, 95])
        return {"R": pt, "pct": 100 * (pt - 1), "ci90": [float(lo), float(hi)],
                "ci90_pct": [100 * (lo - 1), 100 * (hi - 1)], "tost_1pct": bool(lo > 0.99 and hi < 1.01)}


def main():
    from vispec.rl import oracle_train as ot
    t0 = time.time()
    split_bytes = (ROOT / "results/2026-11-25_oracle_rl/splits.json").read_bytes()
    data = ot.load_episodes(ROOT / "vispec_data/motivation/main", json.loads(split_bytes)["datasets"])
    val, test = data["val"], data["test"]
    sealed, sealed_ids = load_sealed(ot)
    print(f"loaded in {time.time() - t0:.1f}s; sealed {[(d, len(sealed[d])) for d in DSS]}", flush=True)
    assert [len(sealed[d]) for d in DSS] == [50, 50, 96, 50], "246-trace definition changed"

    # Rule: threshold selected on validation only.
    rule_val = {tau: ot.relative_speed(val, lambda ep, tau=tau: ot.confidence_actions(ep, tau))
                for tau in ot.CONFIDENCE_THRESHOLDS}
    thr = max(ot.CONFIDENCE_THRESHOLDS, key=lambda tau: rule_val[tau])
    warm = json.load(open(ROOT / "vispec_data/oracle_rl/20261125/train_warm/policies.json"))
    cold1125 = json.load(open(ROOT / "vispec_data/oracle_rl/20261125/train/policies.json"))
    assert thr == warm["confidence_threshold"] == 0.1, (thr, warm["confidence_threshold"])
    rule_fn = lambda ep: ot.confidence_actions(ep, thr)

    # Runs: selected (best validation, earliest on ties) and last checkpoint.
    runs = {}
    for kind in KINDS:
        for seed in SEEDS:
            r = json.load(open(OUT / f"runs/{kind}_s{seed}.json"))
            ck = {int(u): c for u, c in r["checkpoints"].items()}
            ups = sorted(ck)
            best_u = ups[int(np.argmax([ck[u]["validation_vs_fixed20"] for u in ups]))]  # argmax = earliest max
            assert best_u == r["best"]["update"], (kind, seed, best_u, r["best"]["update"])
            runs[(kind, seed)] = {"ck": ck, "ups": ups, "sel": best_u, "last": max(ups), "logs": r["logs"]}

    # Validation reference levels (same split as checkpoint selection).
    myopic = lambda ep: np.argmax((ep.n_accepted + 1) / ep.cycle_times, axis=1)
    always6 = lambda ep: np.full(len(ep.next_roots), ot.MAX_DEPTH - 1)
    fixed3 = lambda ep: np.full(len(ep.next_roots), ot.DEFAULT_DEPTH - 1)
    val_levels = {
        "rule_tau_0.1": rule_val[thr],
        "rule_by_tau": {str(k): v for k, v in rule_val.items()},
        "always_depth6": ot.relative_speed(val, always6),
        "fixed20_depth3": ot.relative_speed(val, fixed3),
        "dp_clairvoyant": ot.relative_speed(val, lambda ep: ep.optimal_actions),
        "myopic_clairvoyant": ot.relative_speed(val, myopic),
        "default_3x30": float(np.mean([np.mean([ep.n_out / ep.default[0] for ep in eps])
                                       / np.mean([ep.n_out / ep.fixed20[0] for ep in eps]) for eps in val.values()])),
        "warm1125_oracle": ot.relative_speed(val, lambda ep: ot.policy_actions(ep, warm["policies"]["oracle"])),
        "warm1125_gain": ot.relative_speed(val, lambda ep: ot.policy_actions(ep, warm["policies"]["gain"])),
        "cold1125_oracle": ot.relative_speed(val, lambda ep: ot.policy_actions(ep, cold1125["policies"]["oracle"])),
        "cold1125_gain": ot.relative_speed(val, lambda ep: ot.policy_actions(ep, cold1125["policies"]["gain"])),
    }
    print("validation levels:", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in val_levels.items()}), flush=True)

    # Deployment checkpoints: across-seed validation-best, as in oracle_train.main (first max wins).
    deploy = {}
    for kind in KINDS:
        cands = [(kind, s) for s in SEEDS]
        deploy[kind] = max(cands, key=lambda k: runs[k]["ck"][runs[k]["sel"]]["validation_vs_fixed20"])
    allc = [(k, s) for k in KINDS for s in SEEDS]
    deploy["both"] = max(allc, key=lambda k: runs[k]["ck"][runs[k]["sel"]]["validation_vs_fixed20"])

    probe90 = {"weights": [-0.5072166919708252, 1.683090329170227, 2.137833833694458, -2.461679697036743, 0.9029390811920166],
               "bias": 0.4401339888572693}
    s0u90 = runs[("oracle", 0)]["ck"][90]["policy"]
    probe_identical = bool(np.allclose(s0u90["weights"], probe90["weights"], atol=0, rtol=0) and s0u90["bias"] == probe90["bias"])

    def pol(kind, seed, u):
        p = runs[(kind, seed)]["ck"][u]["policy"]
        return lambda ep, p=p: ot.policy_actions(ep, p)

    sets = {"heldout246": sealed_ep_by_ds(sealed), "test71": test}
    results = {"trace_sets": {}, "runs": {}}
    for set_name, eps_by_ds in sets.items():
        t1 = time.time()
        ts = TraceSet(set_name, eps_by_ds, rule_fn, ot)
        refs = {"fixed20_depth3": fixed3, "always_depth6": always6,
                "dp_clairvoyant": lambda ep: ep.optimal_actions, "myopic_clairvoyant": myopic,
                "warm1125_oracle": lambda ep: ot.policy_actions(ep, warm["policies"]["oracle"]),
                "warm1125_gain": lambda ep: ot.policy_actions(ep, warm["policies"]["gain"]),
                "cold1125_oracle": lambda ep: ot.policy_actions(ep, cold1125["policies"]["oracle"]),
                "cold1125_gain": lambda ep: ot.policy_actions(ep, cold1125["policies"]["gain"])}
        for arm, fn in refs.items():
            ts.add(arm, fn)
        for (kind, seed), r in runs.items():
            for u in r["ups"]:
                ts.add(f"{kind}_s{seed}_u{u}", pol(kind, seed, u))
        block = {"n_prompts": {d: int(len(s)) for d, s in zip(DSS, ts.strata)}, "rule_threshold": thr,
                 "rule_mean_tok_s": {d: float(ts.speed["rule"][s].mean()) for d, s in zip(DSS, ts.strata)},
                 "rule_mean_depth": float(ts.depth["rule"].mean()),
                 "references_vs_rule": {a: ts.summary(a) for a in refs},
                 "primary_selected": {}, "secondary_last": {}, "exploratory_all_checkpoints": {}}
        for (kind, seed), r in runs.items():
            key = f"{kind}_s{seed}"
            block["primary_selected"][key] = {"update": r["sel"], **ts.summary(f"{key}_u{r['sel']}")}
            block["secondary_last"][key] = {"update": r["last"], **ts.summary(f"{key}_u{r['last']}")}
            block["exploratory_all_checkpoints"][key] = {str(u): ts.ratio(f"{key}_u{u}") for u in r["ups"]}
        pooled = {}
        for label, members in (("oracle", [(k, s) for k, s in runs if k == "oracle"]),
                               ("gain", [(k, s) for k, s in runs if k == "gain"]), ("all16", list(runs))):
            for which in ("selected", "last"):
                arms = [f"{k}_s{s}_u{runs[(k, s)]['sel' if which == 'selected' else 'last']}" for k, s in members]
                pcts = np.array([100 * (ts.ratio(a) - 1) for a in arms])
                summ = [ts.summary(a) for a in arms]
                pooled[f"{label}_{which}"] = {
                    "n_runs": len(arms), "mean_pct": float(pcts.mean()), "sd_pct": float(pcts.std(ddof=1)),
                    "min_pct": float(pcts.min()), "max_pct": float(pcts.max()),
                    "n_tost_pass": int(sum(s["tost_1pct"] for s in summ)),
                    "n_ci_lo_above_0": int(sum(s["ci90"][0] > 1 for s in summ)),
                    "n_ci_hi_below_0": int(sum(s["ci90"][1] < 1 for s in summ)),
                    "n_ci_hi_below_minus1pct": int(sum(s["ci90"][1] < 0.99 for s in summ)),
                    "seed_averaged": ts.mean_of_arms(arms)}
        block["pooled"] = pooled
        block["deployment"] = {lab: {"run": f"{k}_s{s}", "update": runs[(k, s)]["sel"],
                                     "validation": runs[(k, s)]["ck"][runs[(k, s)]["sel"]]["validation_vs_fixed20"],
                                     **ts.summary(f"{k}_s{s}_u{runs[(k, s)]['sel']}")}
                               for lab, (k, s) in deploy.items()}
        results["trace_sets"][set_name] = block
        print(f"[{set_name}] scored {len(ts.speed)} arms in {time.time() - t1:.1f}s", flush=True)

    # Learning-curve descriptors (validation only).
    for (kind, seed), r in runs.items():
        ups = r["ups"]
        v = {u: r["ck"][u]["validation_vs_fixed20"] for u in ups}
        esc = next((u for u in ups if v[u] > 1.0), None)
        peak_u = r["sel"]
        stay = next((u for u in ups if u >= esc and all(v[w] > 1.0 for w in ups if w >= u)), None) if esc else None
        entry_by_u = {e["update"]: e for e in r["logs"]}
        results["runs"][f"{kind}_s{seed}"] = {
            "kind": kind, "seed": seed, "escape_update": esc, "stays_above_1_from": stay,
            "peak_validation": v[peak_u], "peak_update": peak_u, "final_validation": v[max(ups)],
            "val_curve": {str(u): v[u] for u in ups},
            "cycles_at_update20": entry_by_u[20]["cycles"], "cycles_total": entry_by_u[max(ups)]["cycles"],
            "depth_action_dist_at_peak": entry_by_u[peak_u].get("depth/action_dist"),
            "entropy_at_peak": entry_by_u[peak_u].get("depth/entropy"),
            "selected_policy": r["ck"][peak_u]["policy"], "last_policy": r["ck"][max(ups)]["policy"]}
    rv = val_levels["rule_tau_0.1"]
    peaks = np.array([results["runs"][k]["peak_validation"] for k in results["runs"]])
    finals = np.array([results["runs"][k]["final_validation"] for k in results["runs"]])
    results["curve_summary"] = {
        "rule_validation": rv,
        "n_peak_ge_rule": int((peaks >= rv).sum()), "n_peak_ge_0.99rule": int((peaks >= 0.99 * rv).sum()),
        "n_final_ge_rule": int((finals >= rv).sum()), "n_final_ge_0.99rule": int((finals >= 0.99 * rv).sum()),
        "n_escaped": int(sum(results["runs"][k]["escape_update"] is not None for k in results["runs"])),
        "peak_minus_rule_pct": {k: 100 * (results["runs"][k]["peak_validation"] / rv - 1) for k in results["runs"]},
        "per_kind": {kind: {"escape_updates": [results["runs"][f"{kind}_s{s}"]["escape_update"] for s in SEEDS],
                            "peak_validations": [results["runs"][f"{kind}_s{s}"]["peak_validation"] for s in SEEDS],
                            "peak_updates": [results["runs"][f"{kind}_s{s}"]["peak_update"] for s in SEEDS],
                            "final_validations": [results["runs"][f"{kind}_s{s}"]["final_validation"] for s in SEEDS]}
                     for kind in KINDS}}
    results["validation_levels"] = val_levels
    results["reproducibility"] = {
        "oracle_s0_u90_identical_to_review_probe_u90": probe_identical,
        "oracle_s0_u90_validation": runs[("oracle", 0)]["ck"][90]["validation_vs_fixed20"],
        "oracle_s0_u90_cycles": runs[("oracle", 0)]["ck"][90]["cycles"],
        "update20_cycles": {f"{k}_s{s}": results["runs"][f"{k}_s{s}"]["cycles_at_update20"] for k in KINDS for s in (0, 1, 2)},
        "update20_cycles_1125": {"oracle_s0": 7386, "oracle_s1": 6949, "oracle_s2": 6296,
                                 "gain_s0": 8282, "gain_s1": 8668, "gain_s2": 6882}}
    results["reproducibility"]["update20_matches_1125"] = (
        results["reproducibility"]["update20_cycles"] == results["reproducibility"]["update20_cycles_1125"])
    results["protocol"] = {"bootstrap": {"B": B, "seed": BOOT_SEED, "type": "paired percentile, prompt-level, stratified by dataset"},
                           "tost_margin": 0.01, "ci_level": 0.90, "rule_threshold": thr,
                           "selection": "best validation/fixed20 among updates {1,10,...,300}; earliest on ties",
                           "splits_sha256": __import__("hashlib").sha256(split_bytes).hexdigest(),
                           "heldout246_ids": sealed_ids}
    (OUT / "eval_raw.json").write_text(json.dumps(results, indent=1))
    print(f"wrote eval_raw.json in {time.time() - t0:.1f}s", flush=True)

    # Console summary.
    h = results["trace_sets"]["heldout246"]
    print(f"\nrule tau={thr}; validation levels: rule {rv:.4f}, always-d6 {val_levels['always_depth6']:.4f}, "
          f"myopic {val_levels['myopic_clairvoyant']:.4f}, DP {val_levels['dp_clairvoyant']:.4f}")
    print(f"probe u90 identical: {probe_identical}; update-20 cycles match 11-25: {results['reproducibility']['update20_matches_1125']}")
    print(f"{'run':10s} {'esc':>4s} {'peak':>7s} {'@':>4s} {'final':>7s} | held-out selected R-1 [90% CI] TOST | last R-1 [90% CI]")
    for key, r in results["runs"].items():
        p, l = h["primary_selected"][key], h["secondary_last"][key]
        print(f"{key:10s} {str(r['escape_update']):>4s} {r['peak_validation']:.4f} {r['peak_update']:4d} {r['final_validation']:.4f} | "
              f"{p['pct']:+.2f}% [{p['ci90_pct'][0]:+.2f}, {p['ci90_pct'][1]:+.2f}] {'PASS' if p['tost_1pct'] else 'fail'} | "
              f"{l['pct']:+.2f}% [{l['ci90_pct'][0]:+.2f}, {l['ci90_pct'][1]:+.2f}] {'PASS' if l['tost_1pct'] else 'fail'}")
    for k, v in h["pooled"].items():
        sa = v["seed_averaged"]
        print(f"pooled {k:16s} mean {v['mean_pct']:+.2f}% sd {v['sd_pct']:.2f} range [{v['min_pct']:+.2f}, {v['max_pct']:+.2f}] "
              f"TOST {v['n_tost_pass']}/{v['n_runs']} | seed-avg {sa['pct']:+.2f}% [{sa['ci90_pct'][0]:+.2f}, {sa['ci90_pct'][1]:+.2f}]")
    for k, v in h["deployment"].items():
        print(f"deploy {k:6s} {v['run']} u{v['update']} val {v['validation']:.4f}: {v['pct']:+.2f}% [{v['ci90_pct'][0]:+.2f}, {v['ci90_pct'][1]:+.2f}] "
              f"{'PASS' if v['tost_1pct'] else 'fail'}")
    for k, v in h["references_vs_rule"].items():
        print(f"ref {k:20s} {v['pct']:+.2f}% [{v['ci90_pct'][0]:+.2f}, {v['ci90_pct'][1]:+.2f}] depth {v['mean_depth']:.2f} agree {v['agree_with_rule']:.3f}")


def sealed_ep_by_ds(sealed):
    return {d: [ep for _, ep in sealed[d]] for d in DSS}


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
