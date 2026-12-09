"""Analysis of the live G2 run (eval_live.py rows.jsonl). CPU only, one command:

  CUDA_VISIBLE_DEVICES= .venv/bin/python results/2026-12-08_vispec_rl_review/g2_raptor/code/analyze_live.py \\
      --run vispec_data/review_20261208/g2_raptor/live_t0 --out results/2026-12-08_vispec_rl_review/g2_raptor/live

Speeds are per-prompt tok/s averaged over prompts (as on 11-25), compared as ratios of means with a
paired bootstrap over prompts (10,000 resamples):
  request-level  tokens / request wall time (vision encoding + prefill + decode)
  decode-only    tokens / specgenerate decode timer (first cycle to the end)
Tokens = output cut at the first EOS and at max_new_tokens + 1 (same for every arm).
Output identity: token sequences of rule / raptor vs default; for every difference the run did a
teacher-forced target check at the first differing position (tie_check).
"""

import argparse
import json
import os
from collections import Counter, defaultdict

import numpy as np

DATASETS = ("coco_caption", "sqa", "textvqa", "docvqa")
PAIRS = (("raptor", "rule"), ("raptor", "default"), ("rule", "default"))
SPLITS = "/ceph_data/jsh030809/SD-RL/results/2026-11-25_oracle_rl/splits.json"


def boot(a, b, n_boot=10000, seed=0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    r = a[idx].mean(1) / b[idx].mean(1)
    lo, hi = np.quantile(r, [0.025, 0.975])
    return {"ratio": float(a.mean() / b.mean()), "ci95": [float(lo), float(hi)], "n": int(len(a))}


def fmt(x):
    return f"{100 * (x['ratio'] - 1):+.2f}% [{100 * (x['ci95'][0] - 1):+.2f}, {100 * (x['ci95'][1] - 1):+.2f}]"


def load_rows(run):
    rows = []
    with open(os.path.join(run, "rows.jsonl")) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    seen, out = set(), []
    for r in rows:  # keep the first measurement of a prompt (resumed runs never repeat one)
        key = (r["dataset"], r["index"])
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def speeds(rows, arm, kind):
    if kind == "request":
        return np.array([r["runs"][arm]["n_kept"] / r["runs"][arm]["wall"] for r in rows])
    return np.array([r["runs"][arm]["n_kept"] / r["runs"][arm]["decode_time"] for r in rows])


def compare(rows, label):
    out = {}
    for kind in ("decode", "request"):
        for left, right in PAIRS:
            key = f"{left}/{right} {kind}"
            out[key] = {}
            for ds in DATASETS:
                rs = [r for r in rows if r["dataset"] == ds]
                if rs:
                    out[key][ds] = boot(speeds(rs, left, kind), speeds(rs, right, kind))
            if rows:
                out[key]["pooled"] = boot(speeds(rows, left, kind), speeds(rows, right, kind))
    return out


def tie_summary(rows, arm):
    kinds = Counter()
    gaps = []
    top2_match = 0
    for r in rows:
        t = r.get("tie_check", {}).get(arm)
        if not t:
            continue
        kinds[t["kind"]] += 1
        if t["kind"] == "flip":
            gaps.append(t["top2_logit_gap"])
            top2_match += set(t["top2_ids"]) == {t["tok_ref"], t["tok_other"]}
    gaps = np.array(gaps)
    return {"different_outputs": int(sum(r["runs"][arm]["tokens"] != r["runs"]["default"]["tokens"] for r in rows)),
            "kinds": dict(kinds), "flips_where_the_two_tokens_are_the_target_top2": int(top2_match),
            "flip_top2_logit_gap": {"n": int(gaps.size), "median": float(np.median(gaps)) if gaps.size else None,
                                    "max": float(gaps.max()) if gaps.size else None,
                                    "share_below_0.25": float((gaps < 0.25).mean()) if gaps.size else None}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sim", default="/ceph_data/jsh030809/SD-RL/vispec_data/review_20261208/g2_raptor/screen/"
                                     "sim_all_prompts_live_config.json",
                    help="raptor_sim.py --mode all output (simulated twin of every bench prompt)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows = load_rows(args.run)
    meta = json.load(open(os.path.join(args.run, "run_meta.json")))
    splits = json.load(open(SPLITS))["datasets"]
    train_ids = {(ds, str(s)) for ds in splits for s in splits[ds]["train"]}
    heldout = [r for r in rows if (r["dataset"], str(r["sample_id"])) not in train_ids]

    res = {"prompts": {ds: sum(r["dataset"] == ds for r in rows) for ds in DATASETS},
           "prompts_not_in_train_split": len(heldout),
           "all": compare(rows, "all"), "not_train": compare(heldout, "not_train")}
    # same-output subset (prompts whose three outputs are identical)
    same = [r for r in rows if r["runs"]["rule"]["tokens"] == r["runs"]["default"]["tokens"] ==
            r["runs"]["raptor"]["tokens"]]
    res["same_output_prompts"] = len(same)
    res["same_output"] = compare(same, "same")
    res["identity"] = {arm: tie_summary(rows, arm) for arm in ("rule", "raptor")}
    # behaviour
    beh = {}
    for arm in ("default", "rule", "raptor"):
        acc = [np.mean(r["runs"][arm]["accept"]) for r in rows]
        beh[arm] = {"accepted_per_cycle_mean_of_prompts": float(np.mean(acc)),
                    "accepted_per_cycle_pooled": float(sum(sum(r["runs"][arm]["accept"]) for r in rows) /
                                                       sum(len(r["runs"][arm]["accept"]) for r in rows)),
                    "cycles_per_prompt": float(np.mean([r["runs"][arm]["cycles"] for r in rows])),
                    "mean_request_s": float(np.mean([r["runs"][arm]["wall"] for r in rows])),
                    "mean_decode_s": float(np.mean([r["runs"][arm]["decode_time"] for r in rows])),
                    "mean_tokens": float(np.mean([r["runs"][arm]["n_kept"] for r in rows]))}
    cyc = [c for r in rows for c in r["runs"]["raptor"].get("raptor_cycles", [])]
    if cyc:
        c = np.array(cyc, dtype=float)
        beh["raptor"]["config"] = {
            "cycles": int(len(c)), "mean_width": float(c[:, 0].mean()), "mean_expansions": float(c[:, 1].mean()),
            "mean_verified_nodes": float(c[:, 2].mean()), "mean_gap": float(c[:, 4].mean()),
            "mean_waste": float(c[:, 5].mean()), "exhausted_share": float(c[:, 6].mean()),
            "width_hist": {int(k): int(v) for k, v in sorted(Counter(c[:, 0].astype(int)).items())},
            "expansions_hist": {int(k): int(v) for k, v in sorted(Counter(c[:, 1].astype(int)).items())},
            "distinct_configs_per_prompt_mean": float(np.mean([len({(x[0], x[1], x[2]) for x in
                                                                     r["runs"]["raptor"]["raptor_cycles"]})
                                                               for r in rows]))}
        beh["raptor"]["hook_ms_per_cycle_mean"] = float(np.mean([r["runs"]["raptor"]["raptor_hook_ms_mean"] for r in rows]))
    res["behaviour"] = beh
    # drift: speed relative to the prompt mean by position in the arm order
    pos = defaultdict(list)
    for r in rows:
        m = np.mean([r["runs"][a]["n_kept"] / r["runs"][a]["wall"] for a in r["order"]])
        for j, a in enumerate(r["order"]):
            pos[(a, j)].append(r["runs"][a]["n_kept"] / r["runs"][a]["wall"] / m)
    res["order_effect"] = {f"{a}@{j}": float(np.mean(v)) for (a, j), v in sorted(pos.items())}
    res["sessions"] = [{k: s.get(k) for k in ("started_utc", "ended_utc", "loadavg_start", "loadavg_end",
                                               "gpu_start", "gpu_end", "canary_start", "canary_end", "previous_rows")}
                       for s in meta.get("sessions", [])]
    res["loadavg_per_prompt"] = {"min": float(min(r["loadavg"][0] for r in rows)),
                                 "median": float(np.median([r["loadavg"][0] for r in rows])),
                                 "max": float(max(r["loadavg"][0] for r in rows))}
    # simulated twin of the same prompts (request-level: the simulator models the whole request)
    if args.sim and os.path.exists(args.sim):
        sim = {(r["ds"], str(r["sid"])): r for r in json.load(open(args.sim))["results"]}
        both = [r for r in rows if (r["dataset"], str(r["sample_id"])) in sim]
        if both:
            s = {"default": np.array([sim[(r["dataset"], str(r["sample_id"]))]["base"]["d3_n30"][0] for r in both]),
                 "rule": np.array([sim[(r["dataset"], str(r["sample_id"]))]["base"]["rule"][0] for r in both]),
                 "raptor": np.array([sim[(r["dataset"], str(r["sample_id"]))]["raptor"][0]["speed"] for r in both])}
            res["sim_vs_live_request"] = {
                f"{a}/{b}": {"sim": boot(s[a], s[b]), "live": boot(speeds(both, a, "request"), speeds(both, b, "request"))}
                for a, b in PAIRS}
    with open(os.path.join(args.out, "analysis.json"), "w") as f:
        json.dump(res, f, indent=1)

    L = ["# G2 live result: Raptor vs confidence rule vs ViSpec default (T = 0, one A6000)", ""]
    L.append(f"Prompts: " + ", ".join(f"{ds} {res['prompts'][ds]}" for ds in DATASETS) +
             f" (total {len(rows)}; {len(heldout)} not in the 11-25 train split).")
    L.append("Ratios of mean per-prompt tok/s with paired bootstrap 95% CI over prompts.")
    for scope in ("all", "not_train", "same_output"):
        title = {"all": "All prompts", "not_train": "Prompts outside the 11-25 train split (Raptor constants were "
                 "calibrated on train traces)", "same_output": f"Prompts whose three outputs are identical "
                 f"({res['same_output_prompts']})"}[scope]
        L += ["", f"## {title}", "", "| comparison | " + " | ".join(DATASETS) + " | pooled |",
              "|---|" + "---|" * (len(DATASETS) + 1)]
        for key, row in res[scope].items():
            L.append(f"| {key} | " + " | ".join(fmt(row[ds]) if ds in row else "-" for ds in (*DATASETS, "pooled")) + " |")
    L += ["", "## Output identity vs default (tokens cut at the first EOS)", ""]
    for arm, t in res["identity"].items():
        L.append(f"- {arm}: {t['different_outputs']}/{len(rows)} prompts differ; tie checks {t['kinds']}; "
                 f"flips where both tokens are the target's top-2: {t['flips_where_the_two_tokens_are_the_target_top2']}; "
                 f"top-2 logit gap median {t['flip_top2_logit_gap']['median']}, max {t['flip_top2_logit_gap']['max']}")
    L += ["", "## Behaviour", ""]
    for arm, b in beh.items():
        L.append(f"- {arm}: accepted/cycle {b['accepted_per_cycle_pooled']:.3f}, cycles/prompt {b['cycles_per_prompt']:.1f}, "
                 f"request {b['mean_request_s']:.3f} s, decode {b['mean_decode_s']:.3f} s, tokens {b['mean_tokens']:.1f}")
    if "config" in beh.get("raptor", {}):
        cfg = beh["raptor"]["config"]
        L.append(f"- raptor config: width {cfg['mean_width']:.2f}, expansions {cfg['mean_expansions']:.2f}, verified nodes "
                 f"{cfg['mean_verified_nodes']:.1f}, gap {cfg['mean_gap']:.3f}, waste {cfg['mean_waste']:.3f}, exhausted "
                 f"{cfg['exhausted_share']:.3f}, distinct configs/prompt {cfg['distinct_configs_per_prompt_mean']:.1f}, "
                 f"hook {beh['raptor']['hook_ms_per_cycle_mean']:.3f} ms/cycle")
    if "sim_vs_live_request" in res:
        L += ["", "## Simulator vs live on the same prompts (request level, pooled)", ""]
        for k, v in res["sim_vs_live_request"].items():
            L.append(f"- {k}: simulated {fmt(v['sim'])}, live {fmt(v['live'])}")
    L += ["", f"Order effect (speed / prompt mean by arm@position): {res['order_effect']}",
          f"Load average (1 min) per prompt: {res['loadavg_per_prompt']}", f"Sessions: {res['sessions']}"]
    with open(os.path.join(args.out, "analysis.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
