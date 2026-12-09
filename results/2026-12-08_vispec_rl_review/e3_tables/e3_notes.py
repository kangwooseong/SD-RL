"""E3: write notes.md (protocol, deviations, main table, caveats) from tables.json / computed.json.

Usage: python e3_notes.py
"""
import json

ROOT = "/ceph_data/jsh030809/SD-RL"
REL = "results/2026-12-08_vispec_rl_review/e3_tables"
OUT = f"{ROOT}/{REL}"


def short(source):
    return source.replace(f"{REL}/computed.json", "computed.json")


def main():
    T = json.load(open(f"{OUT}/tables.json"))
    C = json.load(open(f"{OUT}/computed.json"))
    a1, a2, a3 = (T["a1_ladder_motivation_sim"]["rows"], T["a2_learned_policies_rlsim_test71"]["rows"], T["a3_live"]["rows"])
    b, c, d = T["b_planning_share"]["rows"], T["c_sim_vs_live"]["rows"], T["d_t1_bound"]["rows"]

    def g(cell, nd=2):
        lo, hi = cell["ci95"] if cell.get("ci95") else (None, None)
        s = f"{cell['value']:+.{nd}f}"
        if lo is not None:
            s += f" [{lo:+.{nd}f}, {hi:+.{nd}f}]"
        return s

    def u(cell, nd=2):
        lo, hi = cell["ci95"]
        return f"{cell['value']:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"

    def rng(cells, nd=2):
        vals = [x["value"] for x in cells]
        return f"{min(vals):.{nd}f}-{max(vals):.{nd}f}"

    ds = ("coco_caption", "sqa", "textvqa", "docvqa")
    md = []
    w = md.append
    w("# E3 notes: consolidated ViSpec tables (2026-12-08)")
    w("")
    w("Experiment E3 of the 12-08 ViSpec RL review: re-run the review's CPU evidence scripts, then consolidate the "
      "tree-budget results (simulated ladder, learned policies, live measurements, planning share, simulator bias, T=1 "
      "bound) into citable tables, and check whether the 11-27 value policy and the 11-30 bypass policy are RL. "
      "Tables with every number's `file:line` source: `tables.md` / `tables.json`; all numbers: `results.json`; "
      "figure: `fig_ladder.png`.")
    w("")
    w("## Protocol")
    w("")
    w("- CPU only: every process ran with `CUDA_VISIBLE_DEVICES=`, `nice -n 10`, `OMP/MKL/OPENBLAS_NUM_THREADS=2`, "
      "`python -B` (no bytecode written into `vispec/` or `evidence/`), at most 2 concurrent processes. No GPU was used. "
      "Nothing outside this folder was written.")
    w("- Data: recorded T=0 traces `vispec_data/motivation/main/<ds>/trace` (100 prompts per dataset), the 11-25 splits "
      "`results/2026-11-25_oracle_rl/splits.json` (train 230 / val 53 / test 71; TextVQA 35/8/11), stored policies "
      "(`vispec_data/oracle_rl/20261125/{train,train_warm}/policies.json`, `vispec_data/value_rl/20261127/train/policies.json`), "
      "stored live runs (`vispec_data/oracle_rl/20261125/eval`, result JSONs of 11-24/11-25/11-27, "
      "`vispec_data/bypass_rl/20261130/eval/results.json`) and the checklist logs for T=1.")
    w("- Two simulators, kept apart: (a1) the motivation simulator of `vispec/motivation/headroom.py` (cost model fit on "
      "each dataset's profiled prompts, 100 prompts per dataset; identical call to `ladder_by_draft.py`); (a2) the "
      "RL-episode simulator of `vispec/rl/oracle_train.py` / `value_train.py` (cost model fit on the train split, common "
      "token cap, 71 test prompts). Learned policies exist only in (a2).")
    w("- No selection here: every threshold, checkpoint and margin is the one selected on the 11-25 validation split "
      "(rule tau 0.1, warm PPO seed 1 update 20, value margins), or on that validation split inside the re-run "
      "cold-start probe (update 90). The 246 sealed traces are only used to report the depth-only planning share.")
    w("- Intervals: 95% percentile bootstrap, prompt-level paired resampling, 10,000 resamples (seeded) for numbers "
      "computed here; the stored live comparisons use their own 2,000-resample intervals. \"Mean over datasets\" = "
      "unweighted mean of per-dataset gains, datasets resampled independently. \"Pooled\" = ratio of mean prompt "
      "tok/s over all prompts (the memo definition).")
    w("- Scripts: `e3_compute.py` (numbers -> `computed.json`, log `e3_compute.stdout.txt`, 52 s), `e3_build.py` "
      "(tables, figure, `results.json`), `e3_notes.py` (this file). Reruns of the evidence scripts are in `reruns/`.")
    w("")
    w("## Reproduction of the evidence scripts")
    w("")
    w("| Script | Status | Detail |")
    w("|---|---|---|")
    for r in T["reproduction"]:
        w(f"| `{r['script']}` | {r['status']} | {r['detail']} |")
    w("")
    w("All six reproduce: four exactly, and the two scripts that had no saved output give the numbers quoted in "
      "`review_workflow_result.json` verbatim.")
    w("")
    w("## Main table")
    w("")
    w("Throughput gain vs default ViSpec (depth 3, 30 candidates) and vs the confidence rule, %, [95% CI].")
    w("")
    w("| Rung | Setting | vs default | vs rule | Source |")
    w("|---|---|---|---|---|")
    m1 = "Sim (a1), 100 prompts x 4 datasets, mean over datasets"
    for key, label in (("fixed_cv", "Best fixed budget, cross-validated"), ("rule_cv", "Confidence rule, cross-validated"),
                       ("one_cycle_clairvoyant_36", "One-cycle clairvoyant, 36 budgets"),
                       ("dp_oracle_36", "DP hindsight oracle, 36 budgets"), ("dp_oracle_extended", "DP hindsight oracle, 64 budgets")):
        cell = a1[key]["mean_over_datasets"]
        w(f"| {label} | {m1} | {g(cell)} | | {short(cell['source'])} |")
    m2 = "Sim (a2), 71 test prompts, pooled"
    for key, label in (("rule_tau0.1_b20", "Confidence rule (tau 0.1, budget 20)"),
                       ("warm_oracle_ppo", "PPO warm-started at the rule, oracle-cost reward"),
                       ("warm_gain_ppo", "PPO warm-started at the rule, token-time reward"),
                       ("cold1125_oracle_ppo", "PPO random init, 11-25 run (update 4)"),
                       ("cold_probe_oracle_ppo_u90", "PPO random init, re-run to update 90"),
                       ("value_one_cycle", "One-cycle value policy (regression, not RL)"),
                       ("value_sequential", "Sequential value policy (regression, not RL)"),
                       ("dp_clairvoyant_depth_b20", "DP clairvoyant, depth at budget 20")):
        r = a2[key]
        w(f"| {label} | {m2} | {g(r['pooled_vs_default'])} | {g(r['pooled_vs_rule'])} | "
          f"{short(r['pooled_vs_default']['source'])}; {short(r['pooled_vs_rule']['source'])} |")
    sw = a3["sweep_fixed_cv_live"]
    w(f"| Best fixed budget, cross-validated | Live sweep (11-23), 4 x 100 prompts, mean over datasets | "
      f"{sw['mean_over_datasets']['value']:+.2f} (per dataset " + " / ".join(f"{sw[x]['value']:+.2f}" for x in ds)
      + ", no CI stored) | | " + "; ".join(sw[x]["source"] for x in ds) + " |")
    for key, label, col in (("rule_vs_default_71", "Confidence rule", "d"), ("warm_oracle_ppo_vs_rule_71", "PPO warm-start, oracle reward", "r"),
                            ("warm_gain_ppo_vs_rule_71", "PPO warm-start, token-time reward", "r"),
                            ("ppo1124_vs_default", "PPO random init (11-24)", "d"),
                            ("history_seq_ppo_vs_one_cycle_60", "Sequential PPO / one-cycle PPO (gamma 1 vs 0)", "x"),
                            ("value_one_cycle_vs_rule_90", "One-cycle value policy (regression)", "r"),
                            ("value_sequential_vs_rule_90", "Sequential value policy (regression)", "r"),
                            ("bypass_sequential_vs_rule_60", "Draft-bypass regression (never bypassed)", "r")):
        r = a3[key]
        cell = r["pooled_over_prompts"]
        setting = f"Live, {r['prompts']} prompts, pooled"
        if col == "d":
            w(f"| {label} | {setting} | {g(cell)} | | {cell['source']} |")
        elif col == "r":
            w(f"| {label} | {setting} | | {g(cell)} | {cell['source']} |")
        else:
            w(f"| {label} | {setting} | | {g(cell)} (vs one-cycle PPO) | {cell['source']} |")
    w("")
    w("Planning share (DP oracle vs one-cycle clairvoyant, same action space; mean over datasets [range over datasets]):")
    w("")
    p36 = [b[f"motivation_{x}"]["36_full_request"] for x in ds]
    p36t = [b[f"motivation_{x}"]["36_decode_per_token"] for x in ds]
    pd30 = [b[f"motivation_{x}"]["depth_only_size30_full_request"] for x in ds]
    pb20 = [b[f"depth_b20_{x}"]["split_full"] for x in ds]
    pb20d = [b[f"depth_b20_{x}"]["split_decode"] for x in ds]
    w(f"- 36 budgets: {u(b['motivation_mean']['36_full_request'])} % of request time (per dataset {rng(p36)}), "
      f"{u(b['motivation_mean']['36_decode_per_token'])} % of decode time per token ({rng(p36t)}) "
      f"[{short(b['motivation_mean']['36_full_request']['source'])}, {short(b['motivation_mean']['36_decode_per_token']['source'])}].")
    w(f"- Depth only, size 30: {u(b['motivation_mean']['depth_only_size30_full_request'])} % of request time ({rng(pd30)}) "
      f"[{short(b['motivation_mean']['depth_only_size30_full_request']['source'])}].")
    w(f"- Depth only, budget 20 (the trained PPO's action space), 354 split traces: {u(b['depth_b20_mean']['split_full'])} % "
      f"of request time ({rng(pb20)}), {u(b['depth_b20_mean']['split_decode'])} % of decode time ({rng(pb20d)}); 246 sealed "
      f"traces pooled {b['depth_b20_mean']['sealed_pooled_full']['value']:.2f} % / {b['depth_b20_mean']['sealed_pooled_decode']['value']:.2f} % "
      f"[{short(b['depth_b20_mean']['split_full']['source'])}, {short(b['depth_b20_mean']['sealed_pooled_full']['source'])}].")
    cap = a1["one_cycle_share_of_dp_minus_rule_gap_pct"]
    w(f"- The one-cycle clairvoyant already reaches {u(cap['mean_over_datasets'], 1)} % of the gap between the CV rule and "
      f"the DP oracle (per dataset {rng([cap[x] for x in ds], 1)} %) [{short(cap['mean_over_datasets']['source'])}]. The "
      "LLaDA-V gate used a 10 % planning bar (results/README.md:49).")
    w("")
    p = c["pooled"]
    w(f"Simulator vs live, rule / default on the same 71 prompts: live {g(p['live_nout'])} (n_out definition; official "
      f"{g(p['live_official'])}), motivation simulator {g(p['motsim'])}, difference {g(p['motsim_minus_live_nout_pp'])} pp "
      f"[{short(p['motsim']['source'])}, {short(p['motsim_minus_live_nout_pp']['source'])}]. Warm-start PPO / rule: live "
      f"{g(c['pooled_oracle_ppo_vs_confidence']['live_official'])}, RL-episode simulator {g(c['pooled_oracle_ppo_vs_confidence']['rlsim'])}, "
      f"difference {g(c['pooled_oracle_ppo_vs_confidence']['rlsim_minus_live_official_pp'])} pp "
      f"[{short(c['pooled_oracle_ppo_vs_confidence']['rlsim']['source'])}]. Fixed (3, 20) / default: live "
      f"{g(c['pooled_fixed20_vs_default']['live_official'])}, simulated {g(c['pooled_fixed20_vs_default']['rlsim'])} "
      f"[{short(c['pooled_fixed20_vs_default']['rlsim']['source'])}]. Verification cycles of the rule: live "
      f"{p['cycles']['value']['live_confidence']:.0f}, simulated {p['cycles']['value']['motsim_confidence']:.0f} "
      f"[{short(p['cycles']['source'])}].")
    w("")
    w("T=1 clairvoyant depth-shrink saving, % of decode-cycle time (COCO / ScienceQA / TextVQA): T=0 "
      + " / ".join(f"{d[f'{x}_T0']['shrink_saving']['value']:.2f}" for x in ("coco_caption", "sqa", "textvqa"))
      + ", T=1 " + " / ".join(f"{d[f'{x}_T1']['shrink_saving']['value']:.2f}" for x in ("coco_caption", "sqa", "textvqa"))
      + ", difference " + " / ".join(g(d[f"{x}_T1_minus_T0_pp"]) for x in ("coco_caption", "sqa", "textvqa"))
      + f" pp [{short(d['coco_caption_T0']['source'])} ff.]. The bound assumes a shallower tree would still accept "
        "`min(a, levels)` tokens; that is exact only at T=0, so the T=1 figure is an approximation.")
    w("")
    w("## Part 3: RL or regression?")
    w("")
    w("- 11-27 value policy: **not RL.** It is an MSE regression (`vispec/rl/value_train.py:192-193`) on exact "
      "per-action costs computed from the trace by the simulator, for all 16 actions at every visited root "
      "(`:112-119`). The one-cycle target is the one-cycle saving vs the rule; the sequential target is V_rule(s) - "
      "Q_rule(s, a), where V_rule is the rule's exact cost-to-go from a backward pass (`:35-40`, `:94-101`). No "
      "sampled rewards, no bootstrapping from the learned network, no policy-gradient update. In RL terms it is one "
      "policy-improvement step over the rule with full-information labels.")
    w("- 11-30 draft-bypass policy: **not RL.** Same construction: exact cost differences of bypass vs draft, each followed by "
      "the rule (`bypass_train.py:165-170`, `:296-307`), and an MSE fit (`:321-322`). Validation picked the never-switch "
      "margin, 1e6 ms, for both arms (`vispec_data/bypass_rl/20261130/train/policies.json:529`, `:1050`; "
      "`logs/training.log:7-8`). Live, it bypassed 0 cycles, gave the same outputs as the rule on 60/60 prompts, and ran "
      "0.09 % slower (`eval/results.json:773`). No memo exists for this run.")
    w("- Genuinely RL-trained: 11-24 PPO, 11-25 PPO (random init and warm start; `oracle_train.py:204-218, 273`), "
      "11-25 history PPO (gamma 0 and 1; `history_train.py:24, 208, 221-237`), and the 12-02 drafter policy gradient "
      "R2. Code quotes are in `tables.md`, Part 3.")
    w("")
    w("## Deviations from the requested protocol")
    w("")
    w("- `ladder_by_draft.py` defaults to the sources `motivation,A0,S2,S4`, while the saved `ladder_all.json` also has `R2`. "
      "I re-ran it with `motivation,A0,S2,S4,R2` for the comparison. The 4-source rerun is kept as "
      "`reruns/ladder_all_4src.json`.")
    w("- `planning_share_v2.py` and `t1_bound.py` have no saved stdout in `evidence/`. Their reruns were checked against the "
      "numbers the review quotes in `review_workflow_result.json`.")
    w("- Extra, not requested: I re-ran `evidence/c2_coldstart/cold_probe.py oracle 0 120`. It reproduces exactly, and its "
      "validation-selected update-90 policy is evaluated on the test split in (a2). I also computed the depth-only planning "
      "share per dataset on the 246 sealed traces. That is a measurement only; nothing was selected on them.")
    w("- Learned policies have simulated numbers only in the RL-episode simulator on the 71 test prompts. They are "
      "reported as a separate block (a2) and not merged into the 100-prompt ladder (a1), because the prompts and the "
      "cost-model fit differ.")
    w("- CIs of the cross-validated rows hold the held-out picks fixed, so selection variability is not included. The "
      "picks are stable: the fixed budget is a single configuration in 3 of 4 datasets (ScienceQA d3_n20 61% / d3_n30 39%), "
      "and the rule is a single configuration in 3 of 4 (TextVQA tau 0.1 59% / 0.2 41%) (computed.json `meta`). The "
      "cross-fitted values equal `headroom._cross_fit` exactly.")
    w("- The palette validator of the dataviz guide could not run (no `node`). The figure uses the guide's first two "
      "reference categorical slots (blue, orange), which the guide documents as a validated adjacent pair. It adds "
      "hatching and hollow markers so that simulation vs live never depends on color alone, and labels every bar.")
    w("")
    w("## Caveats")
    w("")
    w("- Simulated numbers come from a linear cost model. On the same 71 prompts the simulator overstated the rule's gain "
      "over default by about 2.6 pp and the fixed (3, 20) gain by about 1.3 pp. It did not overstate the PPO-vs-rule "
      "difference (about 0.0 pp). [inference] Simulated and live cycle counts agree within 0.2%, so the bias sits in "
      "the time per cycle, not in the acceptance replay. Part of it is the cost model's size term, since the "
      "non-adaptive fixed (3, 20) budget is overstated too.")
    w("- Oracle and clairvoyant rows use future acceptances and are not reachable by any causal policy. The planning "
      "share compares two clairvoyant policies. It shows that look-ahead adds little once the current cycle's outcome "
      "is known. It is not an upper bound on what a causal RL policy could gain by planning under uncertainty.")
    w("- Live rows come from different prompt sets and days: 71 test prompts (11-25), 60 new prompts (11-25 history), 90 "
      "(11-27), 60 (11-30) and 400 (11-24). Compare within a row group, not across groups. The 11-25 test set has only "
      "11 TextVQA prompts.")
    w("- The warm-start token-time PPO's live +0.54% [+0.06, +1.13] vs the rule excludes 0, but it was the secondary arm. "
      "No multiplicity correction was applied, its simulated advantage is +0.22%, and the memo's primary arm (oracle "
      "reward) is +0.23% [-0.40, +0.87].")
    w("- The re-run random-init PPO matches the rule on the test split (pooled -0.05% [-0.59, +0.49]). The 11-25 run had "
      "stopped at 20 updates, with its best validation score at update 4. This is one seed; the review's extra seeds "
      "are not in `evidence/`.")
    w("- The T=1 bound uses a fixed 3x30 cycle time at context 2400 and the 11-23 cost model. DocVQA is not in the checklist "
      "logs. Under T=1 the `min(a, levels)` assumption is only approximate.")
    w("- In the motivation simulator the DP and one-cycle rollouts can stop at different lengths (identical n_out on 99%, 100%, "
      "78% and 62% of prompts for COCO, ScienceQA, TextVQA and DocVQA). Hence the separate `per token` column.")
    w("")
    w("## Files")
    w("")
    for f, what in (("tables.md", "all tables with file:line sources, code quotes for part 3, reproduction table"),
                    ("tables.json", "every table cell: value, ci95, source"), ("results.json", "computed.json + tables.json"),
                    ("computed.json", "numbers computed here (with CIs)"), ("fig_ladder.png", "ladder figure"),
                    ("e3_compute.py / e3_build.py / e3_notes.py", "scripts"), ("e3_compute.stdout.txt", "compute log"),
                    ("reruns/", "stdout / outputs of the evidence-script reruns")):
        w(f"- `{REL}/{f}`: {what}")
    open(f"{OUT}/notes.md", "w").write("\n".join(md) + "\n")
    print("wrote notes.md")


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
