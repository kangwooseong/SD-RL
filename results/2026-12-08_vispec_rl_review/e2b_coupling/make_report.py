"""E2b: assemble results.json and fig_coupling.png from s_sweep_*.json, eval_*.json and ppo/*.json (no simulation)."""
import glob
import json
import os
import sys

import numpy as np

HERE = "/ceph_data/jsh030809/SD-RL/results/2026-12-08_vispec_rl_review/e2b_coupling"
SETTINGS = ["real", "hidden_S5", "additive_S10", "hidden_S10", "backlog_S10", "additive_S20", "hidden_S20", "backlog_S20"]
SETTING_LABEL = {"real": "real\n(kappa=1)", "hidden_S5": "hidden\nlam=5", "additive_S10": "additive\nS~10%",
                 "hidden_S10": "hidden\nS~10%", "additive_S20": "additive\nS~20%", "hidden_S20": "hidden\nS~20%",
                 "backlog_S10": "backlog\nS~10%", "backlog_S20": "backlog\nS~20%"}
ARMS = ["fixed_d3", "plain_rule", "plain_rule_1125grid", "aware_rule", "supervised_one_cycle", "supervised_imitate_dp",
        "ppo_oracle_warm", "ppo_gain_warm", "ppo_oracle_cold", "ppo_gain_cold", "ppo_selected",
        "myopic_clairvoyant", "myopic_clairvoyant_fold", "dp_clairvoyant"]
BLUE, ORANGE, AQUA, YELLOW, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"
GRAY, INK, INK2 = "#8c8c8c", "#191919", "#666666"


def load(path):
    with open(path) as f:
        return json.load(f)


def curves(name, kind, init):
    out = []
    for f in sorted(glob.glob(os.path.join(HERE, "ppo", f"{name}_{kind}_{init}_s*.json"))):
        r = load(f)
        pts = [(e["update"], e["validation_vs_fixed20"]) for e in r["logs"] if "validation_vs_fixed20" in e]
        out.append((np.array([p[0] for p in pts]), np.array([p[1] for p in pts]), r["plain_rule_val_score"]))
    return out


def fig(sweeps, evals, searches, longs, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlesize": 9, "axes.titlelocation": "left"})
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    # (a) synthetic carry-over: S vs lambda
    ax = axes[0, 0]
    spec = [("additive", BLUE, "tree garbage, paid next cycle"), ("hidden", ORANGE, "tree garbage, hidden behind next draft"),
            ("backlog", VIOLET, "tree garbage into a drained backlog (accumulates)"),
            ("hidden_ver", AQUA, "rejected verified tokens, hidden"), ("additive_ver", YELLOW, "rejected verified tokens, paid next cycle")]
    for v, color, label in spec:
        if v not in sweeps:
            continue
        rows = [r for r in sweeps[v]["grid"] if r["strength"] > 0]
        x = [r["strength"] for r in rows]
        ax.plot(x, [r["trainval"]["S_full_pct"] for r in rows], color=color, lw=2, marker="o", ms=4, label=f"{label}: S")
        if v in ("additive", "hidden", "backlog"):
            ax.plot(x, [r["trainval"]["S_fold_full_pct"] for r in rows], color=color, lw=1.5, ls="--",
                    label=f"{label}: S_fold (myopic also charged its own carry-over)")
    for y in (10, 20):
        ax.axhline(y, color=GRAY, lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_xlabel("synthetic strength lambda  (clean-up = lambda x 0.2 ms per carried token)")
    ax.set_ylabel("planning share S, % of request time (train+val, 283 prompts)")
    ax.set_title("(a) Synthetic carry-over: S = (T_myopic - T_DP) / T_myopic")
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    # (b) real coupling: S vs kappa
    ax = axes[0, 1]
    if "real" in sweeps:
        rows = [r for r in sweeps["real"]["grid"] if r["strength"] > 0]
        x = np.array([r["strength"] for r in rows])
        s = np.array([r["trainval"]["S_full_pct"] for r in rows])
        ax.plot(x, s, color=AQUA, lw=2, marker="o", ms=4, label="S, full request (train+val)")
        ax.plot(x, [r["sealed246"]["S_full_pct"] for r in rows], color=BLUE, lw=1.5, ls="--", marker="o", ms=3,
                label="S, full request (246 unused traces)")
        for r in rows:
            if r["strength"] in (1.0, 100.0, 1000.0, 10000.0):
                ax.annotate(f"catch-up {r['trainval']['carry_share_of_time_dp_pct']:.1f}%\nof time",
                            (r["strength"], r["trainval"]["S_full_pct"]), textcoords="offset points", xytext=(0, 12),
                            ha="center", fontsize=7, color=INK2)
    ax.set_xscale("log")
    ax.set_ylim(0, 2)
    ax.set_xlabel("kappa (scale of the fitted draft catch-up term w3; kappa = 1 is the real model)")
    ax.set_ylabel("planning share S, %")
    ax.set_title("(b) Real coupling (catch-up on accepted tokens) is policy-invariant in total")
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    # (c) arms vs the validation-tuned plain rule on the 246 unused traces
    ax = axes[1, 0]
    arms = [("dp_clairvoyant", "DP clairvoyant (upper bound)", INK, "D"),
            ("myopic_clairvoyant", "one-cycle myopic clairvoyant", GRAY, "s"),
            ("ppo_selected", "PPO gamma=1, carry-over in state (val-selected)", VIOLET, "o"),
            ("aware_rule", "carry-over-aware rule (tau, beta, phi)", BLUE, "o"),
            ("slope_aware_rule", "aware rule + per-level threshold slope", AQUA, "^"),
            ("cem_linear", "CEM search in PPO's linear class (no RL)", YELLOW, "v"),
            ("supervised_one_cycle", "supervised one-cycle policy", ORANGE, "o")]
    settings = [s for s in SETTINGS if s in evals]

    def paired_of(s, arm):
        if arm in ("slope_aware_rule", "cem_linear"):
            src = searches.get(s)
            return None if src is None else src["paired_sealed246"].get(f"{arm}__vs__plain_rule")
        return evals[s]["groups"]["sealed246"]["paired"].get(f"{arm}__vs__plain_rule")

    for j, (arm, label, color, marker) in enumerate(arms):
        xs, ys, lo, hi = [], [], [], []
        for i, s in enumerate(settings):
            p = paired_of(s, arm)
            if p is None:
                continue
            xs.append(i + (j - (len(arms) - 1) / 2) * 0.11)
            ys.append(p["pct"])
            lo.append(max(0.0, p["pct"] - p["ci95"][0]))
            hi.append(max(0.0, p["ci95"][1] - p["pct"]))
        ys, lo, hi, xs = np.array(ys), np.array(lo), np.array(hi), np.array(xs)
        inside = ys >= -11.0
        ax.errorbar(xs[inside], ys[inside], yerr=[lo[inside], hi[inside]], fmt=marker, color=color, ms=5, lw=1.2,
                    capsize=0, label=label)
        for xo, yo in zip(xs[~inside], ys[~inside]):  # off-scale values: arrow at the floor with the value
            ax.annotate(f"{yo:.0f}%", (xo, -11.6), xytext=(xo, -9.6), fontsize=6.5, color=color, ha="center",
                        arrowprops={"arrowstyle": "->", "color": color, "lw": 1})
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_ylim(-12, 23)
    ax.set_xticks(range(len(settings)))
    ax.set_xticklabels([f"{SETTING_LABEL[s]}\nS={evals[s]['groups']['sealed246']['S_full_pct']:.1f}%" for s in settings],
                       fontsize=7.5)
    ax.set_ylabel("tok/s vs validation-tuned plain confidence rule, % (95% CI)")
    ax.set_title("(c) 246 unused traces: every arm relative to the plain rule (0 = plain rule; arrows = off-scale)")
    ax.legend(fontsize=6.5, frameon=False, loc="upper right", ncol=2)
    # (d) PPO validation curves (cold start, random init), relative to the plain rule on validation
    ax = axes[1, 1]
    for name, color in (("real", AQUA), ("hidden_S5", ORANGE), ("backlog_S10", VIOLET)):
        for kind, ls in (("oracle", "-"), ("gain", "--")):
            cs = curves(name, kind, "cold")
            if not cs:
                continue
            u = cs[0][0]
            y = np.mean([100 * (c[1] / c[2] - 1) for c in cs], axis=0)
            ax.plot(u, y, color=color, lw=1.6, ls=ls, label=f"{name}, {kind} reward (mean of {len(cs)} seeds)")
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_ylim(-25, 5)
    ax.set_xlabel("PPO update (1024 depth decisions each), cold start from random init")
    ax.set_ylabel("validation tok/s vs plain rule, %")
    ax.set_title("(d) PPO validation curves, cold start (0 = validation-tuned plain rule)")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)


def main():
    sweeps = {}
    for v in ("real", "additive", "hidden", "backlog", "additive_ver", "hidden_ver"):
        p = os.path.join(HERE, f"s_sweep_{v}.json")
        if os.path.exists(p):
            sweeps[v] = load(p)
    evals = {}
    for s in SETTINGS:
        p = os.path.join(HERE, f"eval_{s}.json")
        if os.path.exists(p):
            evals[s] = load(p)
    searches, searches_first, longs = {}, {}, {}
    for s in SETTINGS:
        p, pe, pl = (os.path.join(HERE, f"search_{s}.json"), os.path.join(HERE, f"search_ext_{s}.json"),
                     os.path.join(HERE, f"long_{s}.json"))
        if os.path.exists(p):
            searches_first[s] = load(p)
            searches[s] = load(pe) if os.path.exists(pe) else searches_first[s]
        if os.path.exists(pl):
            longs[s] = load(pl)
    summary = {"metric": "% change of the 11-25 tok/s metric vs the validation-tuned plain rule on the 246 unused traces "
                          "[95% paired bootstrap CI, 4000 resamples, dataset strata]; S = planning share of full request time",
               "targets_trainval": {v: sw.get("targets") and {k: t.get("strength") for k, t in sw["targets"].items()}
                                    for v, sw in sweeps.items()},
               "settings": {}}
    for s_, e in evals.items():
        g = e["groups"]["sealed246"]
        P = g["paired"]
        row = {"coupling": e["coupling"], "S_full_pct": g["S_full_pct"], "S_full_ci95": g["S_full_ci95"],
               "S_decode_pct": g["S_decode_pct"], "S_fold_full_pct": g["S_fold_full_pct"],
               "plain_rule_tau": e["selection"]["plain_rule_tau"], "aware_rule": e["selection"]["aware_rule"],
               "ppo_selected": {k: e["selection"]["ppo"]["ppo_selected"][k] for k in ("kind", "init", "seed", "update", "val")}}
        for a in ("dp_clairvoyant", "myopic_clairvoyant", "ppo_selected", "aware_rule", "supervised_one_cycle",
                  "supervised_imitate_dp", "fixed_d3"):
            row[f"{a}_vs_plain"] = P[f"{a}__vs__plain_rule"]
        row["ppo_vs_aware"] = P["ppo_selected__vs__aware_rule"]
        if s_ in searches:
            for k in ("slope_aware_rule__vs__plain_rule", "cem_linear__vs__plain_rule", "ppo_selected__vs__slope_aware_rule",
                      "ppo_selected__vs__cem_linear"):
                row[k] = searches[s_]["paired_sealed246"][k]
            row["slope_aware_rule"] = searches[s_]["slope_aware_rule"]
        if s_ in longs:
            row["ppo_1000_updates"] = longs[s_]["paired_sealed246"]
        summary["settings"][s_] = row
    res = {"experiment": "E2b inter-cycle cost coupling positive control (ViSpec depth-only traces, CPU)",
           "summary": summary, "s_sweeps": sweeps, "evaluations": evals,
           "policy_class_checks": {"final (wider slope grid where run)": searches, "first_grid": searches_first},
           "ppo_1000_updates": longs}
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(res, f, indent=1)
    fig(sweeps, evals, searches, longs, os.path.join(HERE, "fig_coupling.png"))
    print("| setting | slope rule (tau, beta, delta) | slope rule vs plain | CEM vs plain | PPO vs plain | PPO vs slope rule | PPO vs CEM | val: plain / aware / slope / CEM / PPO |")
    for s, se in searches.items():
        P = se["paired_sealed246"]
        f = lambda k: f"{P[k]['pct']:+.2f} [{P[k]['ci95'][0]:+.2f}, {P[k]['ci95'][1]:+.2f}]"
        sr = se["slope_aware_rule"]
        print(f"| {s} | ({sr['tau']}, {sr['beta']}, {sr['delta']}) | {f('slope_aware_rule__vs__plain_rule')} | "
              f"{f('cem_linear__vs__plain_rule')} | {f('ppo_selected__vs__plain_rule')} | {f('ppo_selected__vs__slope_aware_rule')} | "
              f"{f('ppo_selected__vs__cem_linear')} | {se['plain_rule_val']:.4f} / {se['aware_rule_val']:.4f} / {sr['val']:.4f} / "
              f"{se['cem_selected']['val']:.4f} / {se['ppo_selected_val']:.4f} |")
    for s, lg in longs.items():
        print(f"long {s}: " + json.dumps({k: [round(v['pct'], 2), [round(x, 2) for x in v['ci95']]] for k, v in lg['paired_sealed246'].items()})
              + " val " + json.dumps({k: round(v, 4) for k, v in lg["val_scores"].items()}))
    print("| variant | strength | S full train+val | S_fold full train+val | S full 246 [95% CI] | S decode 246 | carry-over share of DP time (train+val) | mean depth DP / myopic |")
    for v, sw in sweeps.items():
        rows = list(sw["grid"])
        for t in sw.get("targets", {}).values():
            if t.get("reachable") and "trainval" in t:
                rows.append({"strength": t["strength"], "trainval": t["trainval"], "sealed246": t["sealed246"], "target": True})
        for r in sorted(rows, key=lambda r: r["strength"]):
            tv, se = r["trainval"], r["sealed246"]
            ci = se.get("S_full_ci95", [float("nan")] * 2)
            print(f"| {v} | {r['strength']:g}{' (target)' if r.get('target') else ''} | {tv['S_full_pct']:.2f} | {tv['S_fold_full_pct']:.2f} | "
                  f"{se['S_full_pct']:.2f} [{ci[0]:.2f}, {ci[1]:.2f}] | {se['S_decode_pct']:.2f} | {tv['carry_share_of_time_dp_pct']:.1f} | "
                  f"{tv['mean_depth_dp']:.2f} / {tv['mean_depth_myopic']:.2f} |")
    print()
    print("| setting | S full / decode, 246 [95% CI of S full] | DP vs plain | myopic vs plain | PPO vs plain | aware vs plain | PPO vs aware | supervised one-cycle vs plain | plain tau | mean depth plain / DP / PPO |")
    for s, e in evals.items():
        g = e["groups"]["sealed246"]
        P = g["paired"]
        f = lambda k: f"{P[k]['pct']:+.2f} [{P[k]['ci95'][0]:+.2f}, {P[k]['ci95'][1]:+.2f}]"
        print(f"| {s} | {g['S_full_pct']:.2f} / {g['S_decode_pct']:.2f} [{g['S_full_ci95'][0]:.2f}, {g['S_full_ci95'][1]:.2f}] | "
              f"{f('dp_clairvoyant__vs__plain_rule')} | {f('myopic_clairvoyant__vs__plain_rule')} | "
              f"{f('ppo_selected__vs__plain_rule')} | {f('aware_rule__vs__plain_rule')} | {f('ppo_selected__vs__aware_rule')} | "
              f"{f('supervised_one_cycle__vs__plain_rule')} | {e['selection']['plain_rule_tau']} | "
              f"{g['arms']['plain_rule']['mean_depth']:.2f} / {g['arms']['dp_clairvoyant']['mean_depth']:.2f} / "
              f"{g['arms']['ppo_selected']['mean_depth']:.2f} |")


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    sys.exit(main())
