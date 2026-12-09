"""E1 figures.

fig_coldstart_curve.png       Main figure: validation/fixed20 against PPO update. Shows 16 runs (2 rewards x 8 seeds).
fig_coldstart_curve_u1000.png Post hoc check of the 1000-update runs (Addendum A1), zoomed in.
fig_heldout_forest.png        Held-out R - 1 against the rule, with 90% CIs and the +-1% TOST band.

Colours are the reference palette's categorical slots 1 and 2. Text uses ink tokens, never series colours.
"""
import json
from pathlib import Path

import numpy as np

OUT = Path("/ceph_data/jsh030809/SD-RL/results/2026-12-08_vispec_rl_review/e1_coldstart")
KINDS = ("oracle", "gain")
SEEDS = tuple(range(8))
HUE = {"oracle": "#257de0", "gain": "#f47230"}
NAME = {"oracle": "Oracle-cost reward", "gain": "Token-time (gain) reward"}
INK, INK2, GRID, AXIS, BAND = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#efefef"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=8, length=3, width=0.6)
    ax.grid(axis="y", color=GRID, linewidth=0.6, linestyle="-")
    ax.set_axisbelow(True)


def curves(run_dir):
    out = {}
    for kind in KINDS:
        rows = []
        for seed in SEEDS:
            r = json.loads((OUT / run_dir / f"{kind}_s{seed}.json").read_text())
            ck = {int(u): c["validation_vs_fixed20"] for u, c in r["checkpoints"].items()}
            ups = sorted(ck)
            rows.append((np.array(ups), np.array([ck[u] for u in ups]), r["best"]["update"], r["best"]["validation_vs_fixed20"]))
        out[kind] = rows
    return out


def ref_line(ax, y, label, xmax, style_kw, above=True):
    ax.axhline(y, **style_kw, zorder=1)
    ax.text(xmax, y + (0.0025 if above else -0.0025), label, ha="right", va="bottom" if above else "top",
            fontsize=7.5, color=INK2, zorder=5)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    raw = json.loads((OUT / "eval_raw.json").read_text())
    add = json.loads((OUT / "eval_addendum.json").read_text())
    lv = raw["validation_levels"]
    rule, d6, myo, dp = lv["rule_tau_0.1"], lv["always_depth6"], lv["myopic_clairvoyant"], lv["dp_clairvoyant"]

    # ------------------------------------------------------------- main curve figure
    cv = curves("runs")
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.4), dpi=200, sharex=True,
                             gridspec_kw={"height_ratios": [1.15, 1], "hspace": 0.28, "wspace": 0.12})
    for j, kind in enumerate(KINDS):
        for i in range(2):
            ax = axes[i, j]
            style(ax)
            for ups, vals, bu, bv in cv[kind]:
                ax.plot(ups, vals, color=HUE[kind], lw=0.9, alpha=0.45, solid_capstyle="round", zorder=2)
            ups = cv[kind][0][0]
            med = np.median(np.stack([v for _, v, _, _ in cv[kind]]), axis=0)
            ax.plot(ups, med, color=HUE[kind], lw=2.2, solid_capstyle="round", solid_joinstyle="round", zorder=3)
            ax.axvline(20, color=AXIS, lw=0.8, zorder=1)
            if i == 0:
                ax.set_ylim(0.855, 1.15)
                ref_line(ax, dp, f"DP clairvoyant (oracle depth) {dp:.4f}", 300, dict(color=INK2, lw=0.9, ls=(0, (4, 3))), above=True)
                ref_line(ax, myo, f"one-cycle (myopic) clairvoyant {myo:.4f}", 300, dict(color=INK2, lw=0.9, ls=(0, (1.5, 2))), above=False)
                ax.axhline(rule, color=INK, lw=1.1, zorder=1)
                ref_line(ax, d6, f"always depth 6 {d6:.3f}", 300, dict(color=INK2, lw=0.9, ls=(0, (1, 2))), above=False)
                ax.text(22, 0.862, "11-25 run stopped\nat update 20", fontsize=7, color=INK2, va="bottom", ha="left")
                ax.set_title(f"{NAME[kind]}: 8 seeds, cold start", fontsize=10, color=INK, loc="left", pad=6)
            else:
                ax.set_ylim(1.000, 1.0415)
                ax.axhline(rule, color=INK, lw=1.1, zorder=1)
                ax.text(24, rule + 0.0004, f"rule {rule:.4f}", ha="left", va="bottom", fontsize=7.5, color=INK2)
                for ups_s, vals, bu, bv in cv[kind]:
                    ax.plot([bu], [bv], marker="o", ms=5.2, color=HUE[kind], mec="white", mew=1.4, zorder=4, ls="none")
                ax.set_title("Zoom (y 1.000-1.042); dot = a seed's validation-selected checkpoint",
                             fontsize=8.5, color=INK2, loc="left", pad=5)
                ax.set_xlabel("PPO update (1024 depth decisions per update)", fontsize=8.5, color=INK2)
            if j == 0:
                ax.set_ylabel("Validation tok/s / fixed depth 3 (budget 20)", fontsize=8.5, color=INK2)
            ax.set_xlim(0, 300)
    handles = [Line2D([0], [0], color=INK2, lw=0.9, alpha=0.6, label="one seed"),
               Line2D([0], [0], color=INK2, lw=2.2, label="median over 8 seeds"),
               Line2D([0], [0], color=INK, lw=1.1, label=f"validation-selected confidence rule (tau = 0.1): {rule:.4f}")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.055, 0.945), ncol=3, frameon=False, fontsize=8,
               labelcolor=INK2)
    fig.suptitle("Cold-start trace PPO leaves the always-depth-6 plateau after 40-110 updates and levels off at the confidence rule",
                 x=0.06, y=0.985, ha="left", fontsize=11.5, color=INK)
    fig.text(0.06, 0.952, "ViSpec (LLaVA-1.6-7B), T=0, simulated replay; validation split = 53 prompts (11-25 splits). "
             "Rule and checkpoints are both selected on this split.", fontsize=8, color=INK2, ha="left")
    fig.subplots_adjust(left=0.07, right=0.985, top=0.865, bottom=0.075)
    fig.savefig(OUT / "fig_coldstart_curve.png", facecolor="white")
    plt.close(fig)

    # ------------------------------------------------------------- 1000-update check (post hoc)
    cl = curves("runs_u1000")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), dpi=200, sharey=True, gridspec_kw={"wspace": 0.08})
    for j, kind in enumerate(KINDS):
        ax = axes[j]
        style(ax)
        for ups, vals, bu, bv in cl[kind]:
            ax.plot(ups, vals, color=HUE[kind], lw=0.8, alpha=0.4, zorder=2)
            ax.plot([bu], [bv], marker="o", ms=4.8, color=HUE[kind], mec="white", mew=1.2, zorder=4, ls="none")
        ups = cl[kind][0][0]
        med = np.median(np.stack([v for _, v, _, _ in cl[kind]]), axis=0)
        ax.plot(ups, med, color=HUE[kind], lw=2.0, zorder=3)
        ax.axhline(rule, color=INK, lw=1.1, zorder=1)
        ax.text(8, rule + 0.0004, f"rule {rule:.4f}", ha="left", va="bottom", fontsize=7.5, color=INK2)
        ax.axvline(300, color=AXIS, lw=0.8, zorder=1)
        ax.text(305, 1.0015, "pre-registered\nbudget (300)", fontsize=7, color=INK2, va="bottom")
        ax.set_xlim(0, 1000)
        ax.set_ylim(1.000, 1.0425)
        ax.set_title(f"{NAME[kind]} (zoom)", fontsize=9.5, color=INK, loc="left")
        ax.set_xlabel("PPO update", fontsize=8.5, color=INK2)
        if j == 0:
            ax.set_ylabel("Validation tok/s / fixed depth 3", fontsize=8.5, color=INK2)
    fig.suptitle("Post hoc check: training to 1000 updates. Validation keeps creeping up, "
                 "held-out stays at the rule (see notes.md, A1)", x=0.06, ha="left", fontsize=10, color=INK, y=0.99)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.83, bottom=0.14)
    fig.savefig(OUT / "fig_coldstart_curve_u1000.png", facecolor="white")
    plt.close(fig)

    # ------------------------------------------------------------- held-out forest plot
    h = raw["trace_sets"]["heldout246"]
    a1 = add["A1_u1000"]
    rows = []
    for kind in KINDS:
        for s in SEEDS:
            key = f"{kind}_s{s}"
            p = h["primary_selected"][key]
            q = a1["runs"][key]["selected_heldout"]
            rows.append((f"{kind} seed {s}  (sel. u{p['update']} | u{a1['runs'][key]['selected_update']})", kind, p, q))
    fig, ax = plt.subplots(figsize=(8.2, 7.6), dpi=200)
    style(ax)
    ax.grid(False)
    ax.axvspan(-1, 1, color=BAND, zorder=0)
    ax.axvline(0, color=AXIS, lw=0.8, zorder=1)
    y = 0
    ticks, labels = [], []
    for lab, kind, p, q in rows:
        ax.plot(p["ci90_pct"], [y + 0.14] * 2, color=HUE[kind], lw=2, solid_capstyle="round", zorder=2)
        ax.plot([p["pct"]], [y + 0.14], marker="o", ms=6, color=HUE[kind], mec="white", mew=1.5, zorder=3)
        ax.plot(q["ci90_pct"], [y - 0.16] * 2, color=HUE[kind], lw=1, alpha=0.7, zorder=2)
        ax.plot([q["pct"]], [y - 0.16], marker="o", ms=5.5, mfc="white", mec=HUE[kind], mew=1.4, zorder=3)
        ticks.append(y)
        labels.append(lab)
        y -= 1
    y -= 0.5
    pooled = [("seed mean, all 16 (300 upd.)", h["pooled"]["all16_selected"]["seed_averaged"], INK),
              ("seed mean, all 16 (1000 upd., post hoc)", a1["pooled_all16_selected"]["seed_averaged"], INK2),
              ("11-25 warm-start PPO, oracle", h["references_vs_rule"]["warm1125_oracle"], INK2),
              ("11-25 warm-start PPO, gain", h["references_vs_rule"]["warm1125_gain"], INK2),
              ("fixed depth 3 (budget 20)", h["references_vs_rule"]["fixed20_depth3"], INK2)]
    for lab, s, col in pooled:
        lo, hi = s["ci90_pct"]
        ax.plot([max(lo, -3.0), min(hi, 3.0)], [y, y], color=col, lw=2, solid_capstyle="round", zorder=2)
        if -3.0 <= s["pct"] <= 3.0:
            ax.plot([s["pct"]], [y], marker="D", ms=5.5, color=col, mec="white", mew=1.4, zorder=3)
        else:
            ax.annotate(f"{s['pct']:+.2f}% (off scale)", xy=(-2.95, y), fontsize=7, color=INK2, va="center")
        ticks.append(y)
        labels.append(lab)
        y -= 1
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=7.5, color=INK2)
    ax.set_xlim(-3.0, 3.0)
    ax.set_xlabel("Held-out tok/s vs validation-selected confidence rule (%), 90% CI", fontsize=8.5, color=INK2)
    ax.text(0, ticks[0] + 0.9, "\u00b11% equivalence margin (TOST)", ha="center", fontsize=7.5, color=INK2)
    handles = [Line2D([0], [0], marker="o", color=INK2, ms=6, mec="white", lw=2, label="selected checkpoint, 300-update budget (primary)"),
               Line2D([0], [0], marker="o", color=INK2, mfc="white", ms=5.5, lw=1, label="selected checkpoint, 1000-update budget (post hoc)")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.02, 0.955), ncol=2, frameon=False, fontsize=7.5,
               labelcolor=INK2)
    fig.text(0.02, 0.012, "Row labels give the validation-selected update under the 300 | 1000-update budgets. "
             "Blue = oracle-cost reward, orange = token-time (gain) reward.", fontsize=7, color=INK2)
    ax.set_ylim(y + 0.3, ticks[0] + 1.6)
    fig.suptitle("Cold-start PPO on 246 held-out traces (unused for training/selection, already scored once by the review)",
                 fontsize=9.5, color=INK, x=0.02, ha="left")
    fig.subplots_adjust(left=0.36, right=0.98, top=0.90, bottom=0.085)
    fig.savefig(OUT / "fig_heldout_forest.png", facecolor="white")
    plt.close(fig)
    print("wrote figures")


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
