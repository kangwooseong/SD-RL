"""Step 4 of E2a: score the selected policies on the 246 sealed traces; paired bootstrap CIs; figures.

Reads planning_share.json, rules_s<sigma>.json, supervised.json (+ supervised_model.pt) and ppo_runs/*.json
(all selections were made on the train / validation splits). Writes results.json, fig_switch.png,
fig_ppo_curves.png and main_table.md.
"""

import glob
import json
import sys
import time

import numpy as np

sys.path.insert(0, "/ceph_data/jsh030809/SD-RL")
sys.path.insert(0, "/ceph_data/jsh030809/SD-RL/results/2026-12-08_vispec_rl_review/e2a_switch")

SIGMAS = (0, 1.75, 4, 12, 52, 128)
B = 5000
RIVALS = ("fixed", "rule", "hysteresis", "supervised")
PPO_INITS = ("cold", "warm", "warmhys", "warmfix")
MYOPIC = ("rule", "supervised")
PPO_KINDS = ("oracle", "gain")


def load_supervised(L):
    import torch
    from torch import nn
    import e2a_supervised as S
    saved = torch.load(L.OUT / "supervised_model.pt", weights_only=False)
    models = []
    for k, (state, mu, sd) in enumerate(saved):
        d_in = 3 * (k + 1) + 1
        net = nn.Sequential(nn.Linear(d_in, S.HIDDEN), nn.ReLU(), nn.Linear(S.HIDDEN, S.HIDDEN), nn.ReLU(),
                            nn.Linear(S.HIDDEN, 12))
        net.load_state_dict(state)
        net.eval()
        models.append((net, mu, sd))
    return models, S


def ppo_selection(L, s_ms):
    runs = [json.load(open(f)) for f in sorted(glob.glob(str(L.OUT / "ppo_runs" / f"s{s_ms:g}_*.json")))]
    groups = {}
    for r in runs:
        groups.setdefault((r.get("recipe", "base"), r["init"], r["kind"]), []).append(r)
    sel = {}
    for (recipe, init, kind), rs in sorted(groups.items()):
        best = max(rs, key=lambda r: r["best"]["validation_vs_fixed20"])
        sel[f"ppo_{recipe}_{init}_{kind}"] = {"policy": best["best"]["policy"], "val": best["best"]["validation_vs_fixed20"],
                                     "recipe": recipe, "lr": best["lr"], "rollout": best["rollout_decisions"],
                                     "updates": best["updates"],
                                     "seed": best["seed"], "update": best["best"]["update"],
                                     "n_seeds": len(rs),
                                     "seed_best_vals": sorted(r["best"]["validation_vs_fixed20"] for r in rs),
                                     "seed_best_updates": [r["best"]["update"] for r in rs],
                                     "init_val": rs[0]["log"][0]["validation_vs_fixed20"]}
    return runs, sel


def cem_selection(L, s_ms):
    runs = [json.load(open(f)) for f in sorted(glob.glob(str(L.OUT / "cem_runs" / f"s{s_ms:g}_*.json")))]
    if not runs:
        return None, []
    best = max(runs, key=lambda r: r["selected"]["val"])
    return {"policy": {"weights": best["selected"]["weights"], "bias": best["selected"]["bias"]},
            "val": best["selected"]["val"], "train": best["selected"]["train"], "start": best["start"],
            "seed": best["seed"], "runs": [{"start": r["start"], "seed": r["seed"], "init_train": r["init_train"],
                                            "train": r["selected"]["train"], "val": r["selected"]["val"]}
                                           for r in runs]}, runs


def main():
    import e2a_lib as L
    t0 = time.time()
    sets = L.load_sets(("train", "val", "sealed", "test"))
    packs = {k: L.Pack(v) for k, v in sets.items()}
    L.log(f"loaded {[(k, p.N) for k, p in packs.items()]} in {time.time() - t0:.0f}s")
    ps = json.load(open(L.OUT / "planning_share.json"))
    sup = json.load(open(L.OUT / "supervised.json"))
    models, S = load_supervised(L)
    preds = {k: S.predict(models, p) for k, p in packs.items()}
    results = {"protocol": {}, "per_sigma": {}, "planning_share_selection": ps["selection"],
               "verify_ms_mean": ps["verify_ms_mean"]}
    curves = {}
    for s_ms in SIGMAS:
        s = s_ms / 1000
        rules = json.load(open(L.OUT / f"rules_s{s_ms:g}.json"))
        sp = sup["per_sigma"][f"{s_ms:g}"]
        runs, ppo_sel = ppo_selection(L, s_ms)
        curves[s_ms] = runs
        h = rules["hysteresis"]
        sc = rules["schmitt"]
        arms = {
            "fixed_d3": lambda p, k: L.decide_fixed([2]),
            "fixed": lambda p, k: L.decide_fixed([rules["fixed"]["depth_index"]]),
            "rule": lambda p, k: L.decide_rule(p, [rules["rule"]["tau"]]),
            "hysteresis": lambda p, k: L.decide_hysteresis(p, [h["tau"]], [h["h"]], [h["dd"]], [h["du"]], [h["init"]]),
            "schmitt": lambda p, k: L.decide_hysteresis(p, [sc["tau"]], [1], [sc["dd"]], [sc["du"]], [-1]),
            "supervised": lambda p, k: L.decide_supervised(
                p, *preds[k], [sup["reference_rate_tok_per_s"] * sp["rate_multiplier"]], [sp["margin_ms"] / 1000],
                [sp["criterion"] == "ratio"], s),
        }
        val_score = {"fixed_d3": 1.0, "fixed": rules["fixed"]["val"], "rule": rules["rule"]["val"],
                     "hysteresis": h["val"], "schmitt": sc["val"], "supervised": sp["val"]}
        cem, _ = cem_selection(L, s_ms)
        if cem is not None:
            arms["cem"] = (lambda pol: (lambda p, k: L.decide_linear(p, np.asarray(pol["weights"])[None],
                                                                     [pol["bias"]])))(cem["policy"])
            val_score["cem"] = cem["val"]
        for name, info in ppo_sel.items():
            pol = info["policy"]
            arms[name] = (lambda pol: (lambda p, k: L.decide_linear(p, np.asarray(pol["weights"])[None], [pol["bias"]])))(pol)
            val_score[name] = info["val"]
        # the RL arm: best PPO checkpoint over seeds, reward kinds and inits (validation); and per init
        ppo_names = [n for n in ppo_sel]
        best_ppo = max(ppo_names, key=lambda n: ppo_sel[n]["val"]) if ppo_names else None
        per_init = {}
        for init in PPO_INITS:
            cand = [n for n in ppo_names if f"_{init}_" in n]
            if cand:
                per_init[init] = max(cand, key=lambda n: ppo_sel[n]["val"])
        per_recipe = {}
        for recipe in ("base", "tuned"):
            cand = [n for n in ppo_names if n.startswith(f"ppo_{recipe}_")]
            if cand:
                per_recipe[recipe] = max(cand, key=lambda n: ppo_sel[n]["val"])
        best_rival = max(RIVALS, key=lambda n: val_score[n])
        best_myopic = max(MYOPIC, key=lambda n: val_score[n])
        out = {"sigma_ms": s_ms, "sigma_over_verify": s_ms / ps["verify_ms_mean"], "val_score": val_score,
               "best_rival": best_rival, "best_myopic": best_myopic, "ppo_selected": best_ppo,
               "ppo_per_init": per_init, "cem": cem,
               "ppo_per_recipe": per_recipe,
               "params": {"fixed": rules["fixed"], "rule": {k: rules["rule"][k] for k in ("tau", "train", "val")},
                          "hysteresis": {k: v for k, v in h.items() if k != "top10"}, "hysteresis_top10": h["top10"],
                          "schmitt": sc, "supervised": {k: v for k, v in sp.items() if k != "all"},
                          "ppo": ppo_sel},
               "sets": {}}
        S_curve = {c["sigma_ms"]: c for c in ps["curves"]["depth/sealed"]}
        out["planning_share_sealed_depth"] = S_curve.get(s_ms)
        out["planning_share_train_depth"] = {c["sigma_ms"]: c for c in ps["curves"]["depth/train"]}.get(s_ms)
        for set_name in ("sealed", "test", "val", "train"):
            p = packs[set_name]
            res = {}
            for name, mk in arms.items():
                st = L.hysteresis_state(1, p.N)
                r = L.simulate(p, mk(p, set_name), 1, s, st)
                res[name] = {"decode": r["decode"][0], "switches": r["switches"][0], "cycles": r["cycles"][0]}
            # clairvoyant references
            dp, my, bf = [], [], []
            fx = L.simulate(p, L.decide_fixed(range(6)), 6, s)["decode"]  # [6,N]
            for ds, src, sid, ep in sets[set_name]:
                dp.append(L.dp_rollout(ep.next_roots, ep.cycle_times, s))
                my.append(L.myopic_rollout(ep.next_roots, ep.cycle_times, s))
            res["dp_clairvoyant"] = {"decode": np.array([x[0] for x in dp]), "switches": np.array([x[1] for x in dp]),
                                     "cycles": np.array([x[2] for x in dp])}
            res["myopic_clairvoyant"] = {"decode": np.array([x[0] for x in my]),
                                         "switches": np.array([x[1] for x in my]),
                                         "cycles": np.array([x[2] for x in my])}
            res["best_fixed_per_prompt"] = {"decode": fx.min(0), "switches": np.zeros(p.N), "cycles": np.ones(p.N)}
            speed = {n: p.n_out / (p.prefix + v["decode"]) for n, v in res.items()}
            arm_rows = {}
            for n, v in res.items():
                arm_rows[n] = {"score_vs_fixed_d3": float(L.rel_score(p, v["decode"][None])[0]),
                               "switch_per_cycle": float(v["switches"].sum() / max(v["cycles"].sum(), 1)),
                               "mean_wall_s": float((p.prefix + v["decode"]).mean())}
            block = {"n": int(p.N), "arms": arm_rows}
            if set_name in ("sealed", "test"):
                comps = {}
                pairs = [(n, best_rival) for n in res if n != best_rival]
                pairs += [(n, "rule") for n in res if n not in ("rule",)]
                pairs += [(n, "hysteresis") for n in ppo_names + ["supervised", "schmitt", "fixed"]]
                pairs += [(n, "fixed_d3") for n in res if n != "fixed_d3"]
                pairs += [(n, "supervised") for n in ppo_names]
                pairs += [(n, best_myopic) for n in ppo_names + ["cem", "hysteresis", "fixed"]]
                pairs += [("cem", "hysteresis"), ("cem", best_rival), ("cem", best_ppo), ("hysteresis", "fixed")]
                pairs += [("dp_clairvoyant", "myopic_clairvoyant"), ("dp_clairvoyant", "best_fixed_per_prompt"),
                          ("dp_clairvoyant", best_rival), ("best_fixed_per_prompt", "fixed")]
                seen = set()
                for a, b in pairs:
                    if (a, b) in seen or a == b or a not in speed or b not in speed:
                        continue
                    seen.add((a, b))
                    comps[f"{a}|vs|{b}"] = L.paired_ci(speed[a], speed[b], p.ds, B=B, seed=17)
                block["comparisons"] = comps
            out["sets"][set_name] = block
        results["per_sigma"][f"{s_ms:g}"] = out
        sealed = out["sets"]["sealed"]
        c = sealed["comparisons"]
        msg = f"sigma {s_ms} ms | best rival {best_rival} | best myopic {best_myopic} | PPO {best_ppo}: "
        if best_ppo:
            g = c[f"{best_ppo}|vs|{best_rival}"] if best_ppo != best_rival else None
            gh = c[f"{best_ppo}|vs|hysteresis"]
            gm = c[f"{best_ppo}|vs|{best_myopic}"]
            msg += (f"vs rival {g['gain_pct']:+.2f}% [{g['ci95'][0]:+.2f},{g['ci95'][1]:+.2f}] "
                    f"vs hysteresis {gh['gain_pct']:+.2f}% [{gh['ci95'][0]:+.2f},{gh['ci95'][1]:+.2f}] "
                    f"vs best myopic {gm['gain_pct']:+.2f}% [{gm['ci95'][0]:+.2f},{gm['ci95'][1]:+.2f}]")
            if "cem|vs|hysteresis" in c:
                gc = c["cem|vs|hysteresis"]
                msg += f" | CEM vs hysteresis {gc['gain_pct']:+.2f}% [{gc['ci95'][0]:+.2f},{gc['ci95'][1]:+.2f}]"
        L.log(msg)
    results["protocol"] = {
        "environment": "oracle_train depth-only trace simulator (depth 1..6 at total_token 20, cost model fitted "
                       "on train profiles per dataset, common token cap); a switch (final depth differs from the "
                       "previous cycle's) costs sigma; the first cycle is free",
        "sigmas_ms": list(SIGMAS), "selection": "all parameters, checkpoints and the best rival chosen on the 11-25 "
                                                 "train (tuning) and validation (selection) splits",
        "evaluation": "246 sealed traces (46 unused TextVQA motivation + 200 A0 V-set replays); 71-prompt 11-25 "
                      "test split as a secondary check",
        "metric": "mean over the four datasets of (mean prompt tok/s of A) / (mean prompt tok/s of B)",
        "ci": f"paired, prompt-level bootstrap stratified by dataset, B = {B}, percentile 95%",
    }
    L.jdump(results, L.OUT / "results.json")
    L.log("wrote results.json")
    make_figures(L, results, ps, curves)
    write_table(L, results)
    L.log(f"done in {time.time() - t0:.0f}s")


# fixed categorical slots (reference palette order), one per entity; clairvoyant references in neutral inks
COLORS = {"ppo": "#257de0", "hysteresis": "#f47230", "supervised": "#00b894", "fixed": "#f2a600",
          "rule": "#ee7fac", "cem": "#008a17", "dp_clairvoyant": "#191919", "myopic_clairvoyant": "#666666"}
LABELS = {"ppo": "PPO (validation-selected)", "hysteresis": "Hysteresis rule", "supervised": "One-cycle supervised",
          "fixed": "Best fixed depth", "rule": "Confidence rule (tau tuned per sigma)",
          "cem": "Linear policy, direct search (CEM, diagnostic)", "dp_clairvoyant": "DP clairvoyant",
          "myopic_clairvoyant": "Myopic clairvoyant"}
INK, INK2 = "#191919", "#666666"


def _style(plt):
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#b3b3b3", "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlecolor": INK, "legend.labelcolor": INK})


def _gain(results, s_ms, arm, ref):
    r = results["per_sigma"][f"{s_ms:g}"]
    name = r["ppo_selected"] if arm == "ppo" else arm
    rival = {"best_rival": r["best_rival"], "best_myopic": r["best_myopic"]}.get(ref, ref)
    if name == rival:
        return 0.0, 0.0, 0.0
    c = r["sets"]["sealed"]["comparisons"].get(f"{name}|vs|{rival}")
    if c is None:
        return np.nan, np.nan, np.nan
    return c["gain_pct"], c["ci95"][0], c["ci95"][1]


def make_figures(L, results, ps, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    xs = np.array(SIGMAS, dtype=float)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), gridspec_kw={"wspace": 0.28})
    # (a) planning share
    ax = axes[0]
    for key, col, lab, ls in (("depth/train", "#257de0", "depth only, train split (picks sigma)", "-"),
                              ("depth/sealed", "#f47230", "depth only, sealed traces", "-"),
                              ("joint/sealed", "#00b894", "depth x size (36 budgets), sealed", "--")):
        cv = [c for c in ps["curves"][key] if c["sigma_ms"] <= 1000]
        ax.plot([c["sigma_ms"] for c in cv], [c["S_full_pct"] for c in cv], ls, color=col, lw=2, label=lab)
    for v in SIGMAS:
        ax.axvline(v, color="#e3e3e3", lw=1, zorder=0)
    ax.axhline(10, color="#999999", lw=1, ls=":")
    ax.text(0.15, 10.25, "10% bar", color=INK2, fontsize=8)
    ax.set_xscale("symlog", linthresh=2)
    ax.set_xlim(0, 1000)
    ax.set_xticks([0, 1.75, 4, 12, 52, 128, 1000])
    ax.set_xticklabels(["0", "1.75", "4", "12", "52", "128", "1000"])
    ax.set_xlabel(f"switch cost sigma (ms)   [one verify pass = {ps['verify_ms_mean']:.0f} ms]")
    ax.set_ylabel("planning share S = 1 - T_DP / T_myopic (%, request time)")
    ax.set_title("(a) How much of the clairvoyant gain needs planning", loc="left", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    # (b) every policy vs fixed depth 3; (c) vs the best non-RL rival chosen on validation
    panels = ((axes[1], "fixed_d3", "(b) Throughput vs fixed depth 3 (sealed, n = 246, 95% CI)", (-12, 14),
               ("ppo", "hysteresis", "supervised", "fixed", "rule", "cem", "myopic_clairvoyant", "dp_clairvoyant")),
              (axes[2], "best_rival", "(c) Gain vs the best non-RL rival (chosen on validation)", (-4, 1.5),
               ("ppo", "hysteresis", "supervised", "fixed", "rule", "cem")))
    for ax, ref, title, ylim, arms in panels:
        off = []
        for arm in arms:
            g = np.array([_gain(results, v, arm, ref) for v in SIGMAS])
            if np.all(np.isnan(g[:, 0])):
                continue
            ys, lo, hi = g[:, 0], g[:, 1], g[:, 2]
            dashed = arm.endswith("clairvoyant")
            ax.errorbar(xs, ys, yerr=[ys - lo, hi - ys], color=COLORS[arm], lw=2.4 if arm == "ppo" else 1.8,
                        ls="--" if dashed else "-", marker="s" if arm == "ppo" else "o", ms=5.5, capsize=3,
                        label=LABELS[arm], zorder=3 if arm == "ppo" else 2)
            for v, y in zip(SIGMAS, ys):
                if y < ylim[0]:
                    off.append((v, arm, y))
        ax.axhline(0, color="#999999", lw=1)
        ax.set_xscale("symlog", linthresh=2)
        ax.set_xlim(-0.8, 170)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{v:g}" for v in xs])
        ax.set_ylim(*ylim)
        ax.set_xlabel("switch cost sigma (ms)")
        ax.set_ylabel("throughput gain (%)")
        ax.set_title(title, loc="left", fontsize=10.5)
        if off:
            names = sorted({a for _, a, _ in off})
            txt = "; ".join("off scale, " + LABELS[a].split(" (")[0].lower() + ": " +
                            ", ".join(f"{y:+.1f}% at {v:g} ms" for v, aa, y in off if aa == a) for a in names)
            ax.text(0.02, 0.015, txt, transform=ax.transAxes, fontsize=7, color=INK2, va="bottom")
    hd, lb = axes[1].get_legend_handles_labels()
    fig.legend(hd, lb, loc="upper center", bbox_to_anchor=(0.64, 0.02), ncol=4, frameon=False, fontsize=8.5)
    fig.savefig(L.OUT / "fig_switch.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    # PPO learning curves on validation (base recipe; mean over seeds), with the rules' validation levels
    init_col = {"cold": "#257de0", "warm": "#f47230", "warmhys": "#00b894", "warmfix": "#f2a600"}
    init_lab = {"cold": "cold start", "warm": "start = confidence rule", "warmhys": "start = Schmitt hysteresis",
                "warmfix": "start = best fixed depth"}
    fig, axes = plt.subplots(1, len(SIGMAS), figsize=(22, 4.3), gridspec_kw={"wspace": 0.3})
    handles = {}
    for ax, s_ms in zip(axes, SIGMAS):
        r = results["per_sigma"][f"{s_ms:g}"]
        for init in PPO_INITS:
            for kind, ls in (("oracle", "-"), ("gain", ":")):
                rs = [x for x in curves[s_ms] if x["init"] == init and x["kind"] == kind
                      and x.get("recipe", "base") == "base"]
                if not rs:
                    continue
                ups = [e["update"] for e in rs[0]["log"] if "validation_vs_fixed20" in e]
                vals = np.array([[e["validation_vs_fixed20"] for e in x["log"] if "validation_vs_fixed20" in e]
                                 for x in rs])
                h, = ax.plot(ups, vals.mean(0), ls, color=init_col[init], lw=1.7)
                handles[f"PPO, {init_lab[init]}, {kind} reward"] = h
        for arm, ls in (("hysteresis", "--"), ("fixed", "-."), ("rule", (0, (1, 2)))):
            h = ax.axhline(r["val_score"][arm], color=INK if arm == "hysteresis" else INK2, lw=1.2, ls=ls)
            handles[{"hysteresis": "hysteresis rule (validation)", "fixed": "best fixed depth (validation)",
                     "rule": "confidence rule (validation)"}[arm]] = h
        ax.set_title(f"sigma = {s_ms:g} ms  (S = {r['planning_share_train_depth']['S_full_pct']:.1f}%)", loc="left",
                     fontsize=10)
        ax.set_xlabel("PPO update")
        ax.set_ylim(0.94, 1.05)
        if r["val_score"]["rule"] < 0.94:
            ax.text(0.98, 0.02, f"rule {r['val_score']['rule']:.3f} (off scale)", transform=ax.transAxes,
                    ha="right", fontsize=7, color=INK2)
    axes[0].set_ylabel("validation throughput / fixed depth 3")
    fig.legend(list(handles.values()), list(handles.keys()), loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.subplots_adjust(bottom=0.33)
    fig.savefig(L.OUT / "fig_ppo_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_table(L, results):
    head = ("| sigma ms (x verify) | S train / sealed | rule | hysteresis | one-cycle sup. | best fixed | PPO | "
            "CEM (diag.) | DP clairv. | best rival (val) | PPO vs best rival | PPO vs hysteresis | PPO vs best myopic |")
    lines = [head, "|" + "---|" * 13]
    for s_ms in SIGMAS:
        r = results["per_sigma"][f"{s_ms:g}"]
        a = r["sets"]["sealed"]["arms"]
        c = r["sets"]["sealed"]["comparisons"]
        pp = r["ppo_selected"]
        g = lambda n: (f"{100 * (a[n]['score_vs_fixed_d3'] - 1):+.2f}%" if n in a else "n/a")

        def ci(key):
            if key not in c:
                return "0 (is rival)" if key.split("|vs|")[0] == key.split("|vs|")[1] else "n/a"
            return f"{c[key]['gain_pct']:+.2f}% [{c[key]['ci95'][0]:+.2f}, {c[key]['ci95'][1]:+.2f}]"
        k_rival = pp + "|vs|" + r["best_rival"]
        k_hys = pp + "|vs|hysteresis"
        k_my = pp + "|vs|" + r["best_myopic"]
        lines.append(
            f"| {s_ms:g} ({r['sigma_over_verify']:.2f}) | {r['planning_share_train_depth']['S_full_pct']:.1f}% / "
            f"{r['planning_share_sealed_depth']['S_full_pct']:.1f}% | {g('rule')} | {g('hysteresis')} | "
            f"{g('supervised')} | {g('fixed')} | {g(pp)} | {g('cem')} | {g('dp_clairvoyant')} | {r['best_rival']} | "
            f"{ci(k_rival)} | {ci(k_hys)} | {ci(k_my)} ({r['best_myopic']}) |")
    open(L.OUT / "main_table.md", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
