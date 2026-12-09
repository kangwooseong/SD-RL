"""Scratch probe: score frozen depth policies, the rule, and DP vs myopic clairvoyant on the
246 'sealed' traces (46 unused motivation TextVQA + 200 A0 V-set replays). Read-only on the project."""
import sys, json, glob, os, time
sys.path.insert(0, "/ceph_data/jsh030809/SD-RL")
import numpy as np

ROOT = "/ceph_data/jsh030809/SD-RL"


def main():
    from vispec.rl import oracle_train as ot
    from vispec.motivation.headroom import fit_cost
    from vispec.motivation.simulate import prefix_base
    from vispec.motivation.store import read_jsonl
    t0 = time.time()
    split = json.load(open(f"{ROOT}/results/2026-11-25_oracle_rl/splits.json"))["datasets"]
    mot = f"{ROOT}/vispec_data/motivation/main"
    vdir = f"{ROOT}/vispec_data/drafter_rl/runs/replay/A0_v_seq/trace"
    vrows = [json.loads(l) for l in open(f"{vdir}/index.jsonl")]
    prefix_map = {"coco": "coco_caption", "sqa": "sqa", "textvqa": "textvqa", "docvqa": "docvqa"}
    sealed = {}
    for ds in ("coco_caption", "sqa", "textvqa", "docvqa"):
        train_ids = set(map(str, split[ds]["train"]))
        profile = [r for r in read_jsonl(f"{mot}/{ds}/cycles.jsonl") if str(r["sample_id"]) in train_ids]
        cost = fit_cost(profile)
        prefixes, fallback = prefix_base(profile, cost)
        pf = lambda t: max(0.0, prefixes.get(t.sample_id, fallback(t.prompt_len)))
        eps = []
        if ds == "textvqa":
            used = {str(x) for k in ("train", "val", "test") for x in split[ds][k]}
            idx = {}
            for f in sorted(glob.glob(f"{mot}/{ds}/trace/index*.jsonl")):
                idx.update({str(r["sample_id"]): r for r in read_jsonl(f)})
            for sid, info in sorted(idx.items()):
                if sid not in used:
                    eps.append(("mot", ot.load_episode(f"{mot}/{ds}/trace/{info['file']}", info, cost, pf)))
        for info in vrows:
            if prefix_map[info["file"].split("_")[0]] == ds:
                eps.append(("vset", ot.load_episode(f"{vdir}/{info['file']}", info, cost, pf)))
        sealed[ds] = eps
    print(f"loaded in {time.time()-t0:.1f}s:", {k: len(v) for k, v in sealed.items()}, flush=True)

    warm = json.load(open(f"{ROOT}/vispec_data/oracle_rl/20261125/train_warm/policies.json"))
    cold = json.load(open(f"{ROOT}/vispec_data/oracle_rl/20261125/train/policies.json"))
    thr = warm["confidence_threshold"]
    probe90 = {"weights": [-0.5072166919708252, 1.683090329170227, 2.137833833694458, -2.461679697036743, 0.9029390811920166], "bias": 0.4401339888572693}
    arms = {
        "rule": lambda ep: ot.confidence_actions(ep, thr),
        "warm_oracle_ppo": lambda ep: ot.policy_actions(ep, warm["policies"]["oracle"]),
        "warm_gain_ppo": lambda ep: ot.policy_actions(ep, warm["policies"]["gain"]),
        "cold1125_oracle": lambda ep: ot.policy_actions(ep, cold["policies"]["oracle"]),
        "cold_probe_u90": lambda ep: ot.policy_actions(ep, probe90),
        "fixed20_d3": lambda ep: np.full(len(ep.next_roots), ot.DEFAULT_DEPTH - 1),
        "dp_clairvoyant": lambda ep: ep.optimal_actions,
        "myopic_clairvoyant": lambda ep: np.argmax((ep.n_accepted + 1) / ep.cycle_times, axis=1),
    }
    print("threshold", thr, flush=True)
    rows = {a: [] for a in arms}
    dsid, src, nout, pre = [], [], [], []
    agree = {a: [0, 0] for a in arms}
    for ds, eps in sealed.items():
        for s, ep in eps:
            dsid.append(ds); src.append(s); nout.append(ep.n_out); pre.append(ep.prefix)
            ra = arms["rule"](ep)
            for a, fn in arms.items():
                act = fn(ep)
                wall, depth = ot.simulate(ep, act)
                rows[a].append(wall)
                agree[a][0] += int(np.sum(act == ra)); agree[a][1] += len(act)
    dsid = np.array(dsid); src = np.array(src); nout = np.array(nout, float); pre = np.array(pre)
    W = {a: np.array(v) for a, v in rows.items()}
    speed = {a: nout / W[a] for a in W}
    dss = ["coco_caption", "sqa", "textvqa", "docvqa"]

    def pooled_ratio(a, b, idx):
        # mean over datasets of (mean prompt tok/s of a / of b) within the index set
        r = []
        for d in dss:
            m = idx[dsid[idx] == d]
            if len(m):
                r.append(speed[a][m].mean() / speed[b][m].mean())
        return float(np.mean(r))

    rng = np.random.default_rng(0)
    allidx = np.arange(len(nout))
    strata = [np.flatnonzero(dsid == d) for d in dss]
    boots = []
    for _ in range(2000):
        boots.append(np.concatenate([rng.choice(s, len(s)) for s in strata]))
    print(f"N={len(nout)}  (position-level decision agreement with rule shown as share)")
    for a in arms:
        if a == "rule":
            continue
        pt = pooled_ratio(a, "rule", allidx)
        bs = [pooled_ratio(a, "rule", b) for b in boots]
        lo, hi = np.percentile(bs, [5, 95])
        per = {d[:6]: round(100 * (speed[a][dsid == d].mean() / speed["rule"][dsid == d].mean() - 1), 2) for d in dss}
        tost = "TOST(+-1%) PASS" if lo > 0.99 and hi < 1.01 else "TOST fail"
        print(f"{a:20s} vs rule: {100*(pt-1):+.2f}%  90%CI [{100*(lo-1):+.2f}, {100*(hi-1):+.2f}]  {tost}  per-ds {per}  agree {agree[a][0]/agree[a][1]:.3f}")
    # planning share: myopic clairvoyant vs DP, full request and decode-only
    for name, idx in (("all", allidx), ("vset", np.flatnonzero(src == "vset")), ("mot_textvqa", np.flatnonzero(src == "mot"))):
        tg, td = W["myopic_clairvoyant"][idx], W["dp_clairvoyant"][idx]
        s_full = 100 * (tg.sum() - td.sum()) / tg.sum()
        s_dec = 100 * ((tg - pre[idx]).sum() - (td - pre[idx]).sum()) / (tg - pre[idx]).sum()
        gap = 100 * (pooled_ratio("dp_clairvoyant", "rule", idx) - 1)
        mg = 100 * (pooled_ratio("myopic_clairvoyant", "rule", idx) - 1)
        print(f"planning share [{name}, n={len(idx)}]: full {s_full:.2f}%  decode-only {s_dec:.2f}%   DP vs rule {gap:+.2f}%  myopic-clairvoyant vs rule {mg:+.2f}%")
    print(f"total {time.time()-t0:.1f}s")


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
