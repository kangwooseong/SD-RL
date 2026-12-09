"""Verifier: regenerate notes.md tables from results.json and report mismatches (read-only on E1 files)."""
import json
import re
from pathlib import Path

import numpy as np

E1 = Path("/ceph_data/jsh030809/SD-RL/results/2026-12-08_vispec_rl_review/e1_coldstart")


def f(s):
    return f"{s['pct']:+.2f}% [{s['ci90_pct'][0]:+.2f}, {s['ci90_pct'][1]:+.2f}]"


def main():
    R = json.loads((E1 / "results.json").read_text())
    notes = (E1 / "notes.md").read_text()
    lines = set(l.strip() for l in notes.splitlines())
    miss = []

    def want(row):
        if row.strip() not in lines:
            miss.append(row)

    pr = R["per_run"]
    for key, r in pr.items():
        hs, hl, ts = r["heldout_selected"], r["heldout_last_u300"], r["test71_selected_exploratory"]
        want(f"| {key} | {r['escape_update']} | {r['stays_above_1_from']} | {r['peak_validation']:.4f} ({r['peak_update']}) | "
             f"{r['peak_minus_rule_validation_pct']:+.2f}% | {r['final_validation_u300']:.4f} | {f(hs)} | {'pass' if hs['tost_1pct'] else 'FAIL'} | "
             f"{f(hl)} | {'pass' if hl['tost_1pct'] else 'FAIL'} | {hs['mean_depth']:.2f} | {f(ts)} |")
    for k, v in R["heldout246"]["pooled"].items():
        row = (f"| {k} | {v['mean_pct']:+.2f}% | {v['sd_pct']:.2f} | [{v['min_pct']:+.2f}, {v['max_pct']:+.2f}] | {v['n_tost_pass']}/{v['n_runs']} | "
               f"{v['n_ci_lo_above_0']} | {v['n_ci_hi_below_0']} | {f(v['seed_averaged'])} |")
        # notes uses bold / "(u300)" decorations; compare numerically instead
        print("pooled", row)
    for k, v in R["heldout246"]["deployment"].items():
        t = R["test71_exploratory"]["deployment"][k]
        want(f"| {k} | {v['run']} | {v['update']} | {v['validation']:.4f} | {f(v)} | {'pass' if v['tost_1pct'] else 'FAIL'} | {f(t)} |")
    for k, v in R["heldout246"]["references_vs_rule"].items():
        t = R["test71_exploratory"]["references_vs_rule"][k]
        print("ref", f"| {k} | {f(v)} | {v['mean_depth']:.2f} | {v['agree_with_rule']:.3f} | {f(t)} |")
    a1 = R["addendum_A1_u1000_posthoc"]
    for key, r in a1["runs"].items():
        s, l = r["selected_heldout"], r["last_heldout"]
        want(f"| {key} | {r['selected_update']} | {r['selected_validation']:.4f} | {r['final_validation_u1000']:.4f} | {f(s)} | "
             f"{'pass' if s['tost_1pct'] else 'FAIL'} | {f(l)} | {'pass' if l['tost_1pct'] else 'FAIL'} |")
    print("\nrows not found verbatim in notes.md:", len(miss))
    for m in miss:
        print("  MISSING:", m)

    # ---- spot checks of prose claims
    print("\n== prose checks")
    h = R["heldout246"]
    sel = {k: v["heldout_selected"] for k, v in pr.items()}
    pcts = np.array([v["pct"] for v in sel.values()])
    print("primary pct range", pcts.min(), pcts.max(), "mean", pcts.mean(), "n>0", int((pcts > 0).sum()))
    sa = h["pooled"]["all16_selected"]["seed_averaged"]
    print("all16 selected seed-averaged pct, ci90_pct (full precision):", sa["pct"], sa["ci90_pct"])
    for k, v in h["deployment"].items():
        print("deploy", k, v["run"], v["update"], repr(v["validation"]), v["pct"], v["ci90_pct"])
    # validations of oracle_s3 vs oracle_s7 peaks at full precision
    for k in ("oracle_s3", "oracle_s7", "gain_s3", "gain_s1", "gain_s4", "gain_s7"):
        print("peak", k, repr(pr[k]["peak_validation"]), pr[k]["peak_update"])
    esc = {k: v["escape_update"] for k, v in pr.items()}
    print("escape", esc, "range", min(esc.values()), max(esc.values()))
    print("median esc oracle", np.median([esc[f"oracle_s{s}"] for s in range(8)]), "gain", np.median([esc[f"gain_s{s}"] for s in range(8)]))
    cyc = {k: v["cycles_at_escape"] for k, v in pr.items()}
    print("cycles at escape range", min(cyc.values()), max(cyc.values()))
    rv = R["validation_levels"]["rule_tau_0.1"]
    peaks = np.array([v["peak_validation"] for v in pr.values()])
    print("rule val", rv, "peak range", peaks.min(), peaks.max(), "n>=rule", int((peaks >= rv).sum()),
          "mean peak-rule %", float(np.mean(100 * (peaks / rv - 1))))
    # A1
    a1sel = np.array([r["selected_heldout"]["pct"] for r in a1["runs"].values()])
    a1lo = np.array([r["selected_heldout"]["ci90_pct"][0] for r in a1["runs"].values()])
    print("A1 selected pct:", np.round(a1sel, 3).tolist())
    print("A1 selected n point>0:", int((a1sel > 0).sum()), "n CI lo>0:", int((a1lo > 0).sum()))
    print("A1 pooled all16 selected:", a1["pooled_all16_selected"])
    print("A1 pooled all16 last:", a1["pooled_all16_last"])
    for lab in ("oracle", "gain"):
        print("A1 last SD", lab, a1[f"pooled_{lab}_last"]["sd_pct"])
    print("A1 selected val range", min(r["selected_validation"] for r in a1["runs"].values()),
          max(r["selected_validation"] for r in a1["runs"].values()))
    print("A1 first300 identical:", all(r["first300_identical_to_main_run"] for r in a1["runs"].values()))
    adv = [100 * (r["selected_validation"] / rv - 1) for r in a1["runs"].values()]
    print("A1 val advantage over rule %:", round(min(adv), 3), round(max(adv), 3))
    # X1
    ex = h["exploratory_all_checkpoints_R"]
    allR = [(v, k, u) for k, d in ex.items() for u, v in d.items()]
    print("X1 n checkpoints", len(allR), "best", max(allR))
    vc = R["validation_curves"]
    xs, ys = [], []
    for k, d in ex.items():
        for u, v in d.items():
            if vc[k][u] > 1.0:
                xs.append(vc[k][u]); ys.append(v)
    print("X1 post-escape n", len(xs), "r", float(np.corrcoef(xs, ys)[0, 1]))
    # X4
    ag = [v["agree_with_rule"] for v in sel.values()]
    dp = [v["mean_depth"] for v in sel.values()]
    print("agree range", min(ag), max(ag), "depth range", min(dp), max(dp), "rule depth", h["rule_mean_depth"])
    coco = [100 * (v["per_dataset_R"]["coco_caption"] - 1) for v in sel.values()]
    sqa = [100 * (v["per_dataset_R"]["sqa"] - 1) for v in sel.values()]
    print("coco range", min(coco), max(coco), "sqa range", min(sqa), max(sqa))
    # A2
    a2 = R["addendum_A2_per_source_posthoc"]
    print("A2 seed mean", a2["seed_mean_all16"])
    print("A2 warm", {k: (a2[k]["mot_textvqa46"]["pct"], a2[k]["vset200"]["pct"]) for k in ("warm1125_oracle", "warm1125_gain")})
    # test71
    t = R["test71_exploratory"]["pooled"]["all16_selected"]
    print("test71 all16 selected", t["mean_pct"], t["seed_averaged"]["ci90_pct"], t["n_tost_pass"], t["n_ci_lo_above_0"], t["max_pct"])
    # headroom share
    lv = R["validation_levels"]
    print("validation levels", {k: v for k, v in lv.items() if not isinstance(v, dict)})
    print("rule share of DP gain over fixed3:", (lv["rule_tau_0.1"] - 1) / (lv["dp_clairvoyant"] - 1))
    print("reproducibility", R["reproducibility"])
    print("compute", R["compute"])
    print("interpretation", R["interpretation"])


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
