"""Verifier check (measurement only, nothing selected): simulated PPO vs rule on the 246 sealed traces,
with 95% intervals, to compare with E3's 'PPO ties the rule in simulation' (71 test prompts only).
Loading as in evidence/c2_coldstart/sealed_probe.py; policies as selected on the 11-25 validation split.
Usage: python -B sealed_ppo_vs_rule.py <out_json>
"""
import glob
import json
import sys

ROOT = "/ceph_data/jsh030809/SD-RL"
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

DATASETS = ("coco_caption", "sqa", "textvqa", "docvqa")


def main():
    from vispec.motivation.headroom import fit_cost
    from vispec.motivation.simulate import prefix_base
    from vispec.motivation.store import read_jsonl
    from vispec.rl import oracle_train as ot

    split = json.load(open(f"{ROOT}/results/2026-11-25_oracle_rl/splits.json"))["datasets"]
    mot = f"{ROOT}/vispec_data/motivation/main"
    vdir = f"{ROOT}/vispec_data/drafter_rl/runs/replay/A0_v_seq/trace"
    vrows = [json.loads(line) for line in open(f"{vdir}/index.jsonl")]
    pmap = {"coco": "coco_caption", "sqa": "sqa", "textvqa": "textvqa", "docvqa": "docvqa"}
    warm = json.load(open(f"{ROOT}/vispec_data/oracle_rl/20261125/train_warm/policies.json"))
    ev = f"{ROOT}/results/2026-12-08_vispec_rl_review/evidence/c2_coldstart/cold_oracle_s0.txt"
    probe = json.loads([x for x in open(ev) if x.startswith("train ")][0].split("best ", 1)[1])["policy"]
    thr = warm["confidence_threshold"]
    arms = {"rule": lambda ep: ot.confidence_actions(ep, thr),
            "warm_oracle_ppo": lambda ep: ot.policy_actions(ep, warm["policies"]["oracle"]),
            "warm_gain_ppo": lambda ep: ot.policy_actions(ep, warm["policies"]["gain"]),
            "cold_probe_u90": lambda ep: ot.policy_actions(ep, probe)}
    sp = {a: [] for a in arms}
    dsid = []
    for ds in DATASETS:
        train_ids = set(map(str, split[ds]["train"]))
        profile = [r for r in read_jsonl(f"{mot}/{ds}/cycles.jsonl") if str(r["sample_id"]) in train_ids]
        cost = fit_cost(profile)
        prefixes, fallback = prefix_base(profile, cost)
        pf = lambda t, prefixes=prefixes, fallback=fallback: max(0.0, prefixes.get(t.sample_id, fallback(t.prompt_len)))
        eps = []
        if ds == "textvqa":
            used = {str(x) for key in ("train", "val", "test") for x in split[ds][key]}
            index = {}
            for f in sorted(glob.glob(f"{mot}/{ds}/trace/index*.jsonl")):
                index.update({str(r["sample_id"]): r for r in read_jsonl(f)})
            eps += [ot.load_episode(f"{mot}/{ds}/trace/{info['file']}", info, cost, pf)
                    for sid, info in sorted(index.items()) if sid not in used]
        eps += [ot.load_episode(f"{vdir}/{info['file']}", info, cost, pf)
                for info in vrows if pmap[info["file"].split("_")[0]] == ds]
        for ep in eps:
            dsid.append(ds)
            for a, fn in arms.items():
                sp[a].append(ep.n_out / ot.simulate(ep, fn(ep))[0])
    sp = {a: np.array(v) for a, v in sp.items()}
    dsid = np.array(dsid)
    strata = [np.flatnonzero(dsid == d) for d in DATASETS]
    rng = np.random.default_rng(31337)
    nb = 4000
    strat_idx = [np.concatenate([rng.choice(s, len(s)) for s in strata]) for _ in range(nb)]
    flat_idx = rng.integers(0, len(dsid), size=(nb, len(dsid)))
    out = {"n": int(len(dsid)), "per_dataset_n": {d: int((dsid == d).sum()) for d in DATASETS}}
    for a in ("warm_oracle_ppo", "warm_gain_ppo", "cold_probe_u90"):
        def mean_ds(idx):
            return 100 * (np.mean([sp[a][idx[dsid[idx] == d]].mean() / sp["rule"][idx[dsid[idx] == d]].mean() for d in DATASETS]) - 1)

        point_ds = mean_ds(np.arange(len(dsid)))
        reps_ds = np.array([mean_ds(i) for i in strat_idx])
        point_pool = 100 * (sp[a].mean() / sp["rule"].mean() - 1)
        reps_pool = 100 * (sp[a][flat_idx].mean(1) / sp["rule"][flat_idx].mean(1) - 1)
        out[a] = {"mean_over_datasets_pct": float(point_ds),
                  "mean_over_datasets_ci95": [float(x) for x in np.percentile(reps_ds, [2.5, 97.5])],
                  "mean_over_datasets_ci90": [float(x) for x in np.percentile(reps_ds, [5, 95])],
                  "pooled_pct": float(point_pool), "pooled_ci95": [float(x) for x in np.percentile(reps_pool, [2.5, 97.5])]}
        print(f"{a:16s} vs rule (sim, 246 sealed): mean-over-ds {point_ds:+.3f} 95% {out[a]['mean_over_datasets_ci95']} "
              f"90% {out[a]['mean_over_datasets_ci90']} | pooled {point_pool:+.3f} 95% {out[a]['pooled_ci95']}", flush=True)
    json.dump(out, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
