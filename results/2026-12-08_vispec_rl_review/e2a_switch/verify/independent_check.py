"""Verifier: independent re-implementation (CPU only) of the E2a headline numbers.

Own loader (follows evidence/c2_coldstart/sealed_probe.py), own per-prompt sequential simulator with the switch
cost, own DP (closed form V[p, prev] = min(cont[prev], min cont + sigma)) and myopic clairvoyant, own rule /
hysteresis / linear / one-cycle supervised decisions written from the notes' description, and own stratified
paired bootstrap with a different seed. Selected parameters are read from results.json; nothing is selected here.
Writes verify/independent_check.json.
"""

import glob
import json
import math
import sys
import time

import numpy as np

ROOT = "/ceph_data/jsh030809/SD-RL"
E2A = ROOT + "/results/2026-12-08_vispec_rl_review/e2a_switch"
DATASETS = ("coco_caption", "sqa", "textvqa", "docvqa")
SIGMAS = (0, 1.75, 4, 12, 52, 128)
B = 5000


def load():
    from vispec.rl import oracle_train as ot
    from vispec.motivation.headroom import fit_cost
    from vispec.motivation.simulate import prefix_base
    from vispec.motivation.store import read_jsonl
    split = json.load(open(f"{ROOT}/results/2026-11-25_oracle_rl/splits.json"))["datasets"]
    mot = f"{ROOT}/vispec_data/motivation/main"
    vdir = f"{ROOT}/vispec_data/drafter_rl/runs/replay/A0_v_seq/trace"
    vrows = [json.loads(line) for line in open(f"{vdir}/index.jsonl")]
    pm = {"coco": "coco_caption", "sqa": "sqa", "textvqa": "textvqa", "docvqa": "docvqa"}
    sets = {k: [] for k in ("train", "val", "test", "sealed")}
    for ds in DATASETS:
        tr_ids = set(map(str, split[ds]["train"]))
        prof = [r for r in read_jsonl(f"{mot}/{ds}/cycles.jsonl") if str(r["sample_id"]) in tr_ids]
        cost = fit_cost(prof)
        prefixes, fallback = prefix_base(prof, cost)

        def pf(t, prefixes=prefixes, fallback=fallback):
            return max(0.0, prefixes.get(t.sample_id, fallback(t.prompt_len)))
        idx = {}
        for f in sorted(glob.glob(f"{mot}/{ds}/trace/index*.jsonl")):
            idx.update({str(r["sample_id"]): r for r in read_jsonl(f)})
        for s in ("train", "val", "test"):
            for sid in map(str, split[ds][s]):
                sets[s].append((ds, ot.load_episode(f"{mot}/{ds}/trace/{idx[sid]['file']}", idx[sid], cost, pf)))
        used = {str(x) for k in ("train", "val", "test") for x in split[ds][k]}
        for sid in sorted(idx):
            if sid not in used:
                sets["sealed"].append((ds, ot.load_episode(f"{mot}/{ds}/trace/{idx[sid]['file']}", idx[sid], cost, pf)))
        for info in vrows:
            if pm[info["file"].split("_")[0]] == ds:
                sets["sealed"].append((ds, ot.load_episode(f"{vdir}/{info['file']}", info, cost, pf)))
    return sets


# ------------------------------------------------------------------ per-prompt sequential simulator
def run(ep, choose, sigma):
    nr, ct = ep.next_roots, ep.cycle_times
    P = len(nr)
    pos, prev, T, nsw, nc = 0, -1, 0.0, 0, 0
    st = {"cd": 0, "cu": 0}
    while pos < P:
        d = int(choose(ep, pos, prev, st))
        sw = prev >= 0 and d != prev
        T += float(ct[pos, d]) + (sigma if sw else 0.0)
        nsw += int(sw)
        nc += 1
        prev = d
        pos = int(nr[pos, d])
    return T, nsw, nc


def fixed(d):
    return lambda ep, pos, prev, st: d


def rule(tau):
    lt = math.log(tau)

    def choose(ep, pos, prev, st):
        c = ep.confidence[pos]
        for k in range(5):
            if c[k] < lt:
                return k
        return 5
    return choose


def hysteresis(tau, h, dd, du, init):
    """Written from the notes: switch down at the first level below the current budget whose confidence is below
    log(tau) - dd; else switch up if the confidence at the budget level is >= log(tau) + du (then the plain rule);
    a switch executes only after h consecutive same-direction disagreements; first cycle = rule or fixed init."""
    lt = math.log(tau)

    def choose(ep, pos, prev, st):
        c = ep.confidence[pos]
        if prev < 0:
            st["cd"], st["cu"] = 0, 0
            if init >= 0:
                return init
            for k in range(5):
                if c[k] < lt:
                    return k
            return 5
        b = prev
        down = None
        for k in range(min(b, 5)):
            if c[k] < lt - dd:
                down = k
                break
        if down is not None:
            st["cu"] = 0
            st["cd"] += 1
            if st["cd"] >= h:
                st["cd"] = 0
                return down
            return b
        st["cd"] = 0
        if b < 5 and c[b] >= lt + du:
            st["cu"] += 1
            if st["cu"] >= h:
                st["cu"] = 0
                for k in range(b + 1, 5):
                    if c[k] < lt:
                        return k
                return 5
            return b
        st["cu"] = 0
        return b
    return choose


def linear(w, bias):
    w = np.asarray(w, dtype=np.float64)

    def choose(ep, pos, prev, st):
        f = ep.features[pos].astype(np.float64)  # [5 levels, 5]
        base = f @ w[:5] + bias
        for k in range(5):
            if prev >= 0:
                extra = w[5] + w[6] * (prev + 1) / 6.0 + w[7] * (k < prev) + w[8] * (k == prev)
            else:
                extra = 0.0
            if not (base[k] + extra > 0):
                return k
        return 5
    return choose


def supervised(ref, margin, ratio, sigma):
    def choose(ep, pos, prev, st):
        pc, pr = ep.sup
        for k in range(5):
            best, bv = None, math.inf
            for d in range(k, 6):
                extra = (sigma + margin) if (prev >= 0 and d != prev) else 0.0
                v = -pr[pos, k, d] / (pc[pos, k, d] + extra) if ratio else pc[pos, k, d] + extra - pr[pos, k, d] / ref
                if v < bv:
                    bv, best = v, d
            if best == k:
                return k
        return 5
    return choose


def attach_supervised(items, models):
    import torch
    for _, ep in items:
        F = ep.features
        P = F.shape[0]
        pc = np.zeros((P, 5, 6))
        pr = np.zeros((P, 5, 6))
        for k, (net, mu, sd) in enumerate(models):
            X = np.concatenate([F[:, :k + 1, 1:4].reshape(P, 3 * (k + 1)), F[:, 0, 4:5]], axis=1).astype(np.float32)
            with torch.no_grad():
                y = net(torch.from_numpy((X - mu) / sd)).numpy()
            pc[:, k] = np.maximum(y[:, :6], 1e-3) / 100
            pr[:, k] = np.maximum(y[:, 6:] * 4, 1e-3)
        ep.sup = (pc, pr)


def dp_time(ep, sigma):
    nr, ct = ep.next_roots, ep.cycle_times
    P, A = ct.shape
    V = np.zeros((P + 1, A))
    ar = np.arange(A)
    for p in range(P - 1, -1, -1):
        cont = ct[p] + V[nr[p], ar]
        V[p] = np.minimum(cont, cont.min() + sigma)
    return float((ct[0] + V[nr[0], ar]).min())


def myopic_time(ep, sigma, cred_kind="capped"):
    nr, ct = ep.next_roots, ep.cycle_times
    P, A = ct.shape
    pos, prev, T = 0, -1, 0.0
    ar = np.arange(A)
    while pos < P:
        c = ct[pos] + (sigma * (ar != prev) if prev >= 0 else 0.0)
        cred = (nr[pos] - pos) if cred_kind == "capped" else (ep.n_accepted[pos] + 1)
        a = int(np.argmax(cred / c))
        T += float(c[a])
        prev = a
        pos = int(nr[pos, a])
    return T


# ------------------------------------------------------------------ metrics
def arrays(items):
    ds = np.array([DATASETS.index(d) for d, _ in items])
    n_out = np.array([ep.n_out for _, ep in items], dtype=np.float64)
    pre = np.array([ep.prefix for _, ep in items])
    ref = n_out / np.array([ep.fixed20[0] for _, ep in items])
    return ds, n_out, pre, ref


def speeds(items, T):
    _, n_out, pre, _ = arrays(items)
    return n_out / (pre + np.asarray(T))


def rel(items, T):
    ds, _, _, ref = arrays(items)
    sp = speeds(items, T)
    return float(np.mean([sp[ds == d].mean() / ref[ds == d].mean() for d in np.unique(ds)]))


def boot(sa, sb, ds, seed=2026):
    rng = np.random.default_rng(seed)
    strata = [np.flatnonzero(ds == d) for d in np.unique(ds)]
    pt = 100 * (np.mean([sa[m].mean() / sb[m].mean() for m in strata]) - 1)
    stats = np.zeros(B)
    for m in strata:
        ix = m[rng.integers(0, len(m), size=(B, len(m)))]
        stats += sa[ix].mean(1) / sb[ix].mean(1)
    stats = 100 * (stats / len(strata) - 1)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return {"gain_pct": float(pt), "ci95": [float(lo), float(hi)], "p_le_0": float(np.mean(stats <= 0))}


def main():
    import torch
    torch.set_num_threads(2)
    t0 = time.time()
    sets = load()
    print(f"loaded {[(k, len(v)) for k, v in sets.items()]} in {time.time() - t0:.0f}s", flush=True)
    res = json.load(open(f"{E2A}/results.json"))
    sup = json.load(open(f"{E2A}/supervised.json"))
    S_mod = torch.load(f"{E2A}/supervised_model.pt", weights_only=False)
    from torch import nn
    models = []
    for k, (state, mu, sd) in enumerate(S_mod):
        net = nn.Sequential(nn.Linear(3 * (k + 1) + 1, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 12))
        net.load_state_dict(state)
        net.eval()
        models.append((net, mu, sd))
    for k in ("val", "test", "sealed"):
        attach_supervised(sets[k], models)
    out = {"sanity": {}, "per_sigma": {}, "planning_share": {}}
    # sanity: my fixed depth 3 equals oracle_train's fixed20 wall
    for k in ("val", "sealed"):
        T = [run(ep, fixed(2), 0.0)[0] for _, ep in sets[k]]
        _, _, pre, _ = arrays(sets[k])
        f20 = np.array([ep.fixed20[0] for _, ep in sets[k]])
        out["sanity"][f"fixed_d3_wall_max_abs_diff_{k}"] = float(np.max(np.abs(pre + np.array(T) - f20)))
    # sealed composition
    out["sanity"]["sealed_by_dataset"] = {d: sum(1 for x, _ in sets["sealed"] if x == d) for d in DATASETS}
    # cost spread between depths (train)
    spread = np.concatenate([ep.cycle_times[:, 5] - ep.cycle_times[:, 0] for _, ep in sets["train"]])
    out["sanity"]["train_mean_cycle_time_depth6_minus_depth1_ms"] = float(1000 * spread.mean())
    # planning share, own DP / myopic
    for setname, sig_list in (("sealed", SIGMAS), ("train", (0, 1.75, 4, 12, 44, 48, 52, 56, 64, 128))):
        items = sets[setname]
        _, _, pre, _ = arrays(items)
        for s_ms in sig_list:
            s = s_ms / 1000
            td = np.array([dp_time(ep, s) for _, ep in items])
            tm = np.array([myopic_time(ep, s) for _, ep in items])
            out["planning_share"][f"{setname}/{s_ms:g}"] = {
                "S_full_pct": float(100 * (1 - (pre + td).sum() / (pre + tm).sum())),
                "S_decode_pct": float(100 * (1 - td.sum() / tm.sum()))}
            print(f"S {setname} {s_ms:g} ms: {out['planning_share'][f'{setname}/{s_ms:g}']}", flush=True)
    # sealed_probe's myopic variant (n_accepted + 1, uncapped) at sigma 0
    items = sets["sealed"]
    _, _, pre, _ = arrays(items)
    td = np.array([dp_time(ep, 0.0) for _, ep in items])
    tm = np.array([myopic_time(ep, 0.0, "uncapped") for _, ep in items])
    out["planning_share"]["sealed/0/sealed_probe_myopic_variant"] = float(100 * (1 - (pre + td).sum() / (pre + tm).sum()))
    # implied sigma check: rule tau 0.1 pooled gain vs default (3, 30) on test-71
    items = sets["test"]
    _, n_out, pre, _ = arrays(items)
    dflt = n_out / np.array([ep.default[0] for _, ep in items])
    for s_ms in (0, 1.75):
        T = np.array([run(ep, rule(0.1), s_ms / 1000)[0] for _, ep in items])
        sp = n_out / (pre + T)
        out["sanity"][f"implied_sigma_rule_pooled_gain_vs_default_at_{s_ms:g}ms"] = float(100 * (sp.mean() / dflt.mean() - 1))
    # policies per sigma
    for s_ms in SIGMAS:
        s = s_ms / 1000
        r = res["per_sigma"][f"{s_ms:g}"]
        P = r["params"]
        h = P["hysteresis"]
        sp_ = sup["per_sigma"][f"{s_ms:g}"]
        pp = r["ppo_selected"]
        arms = {
            "fixed_d3": fixed(2),
            "fixed": fixed(P["fixed"]["depth_index"]),
            "rule": rule(P["rule"]["tau"]),
            "hysteresis": hysteresis(h["tau"], h["h"], h["dd"], h["du"], h["init"]),
            "supervised": supervised(sup["reference_rate_tok_per_s"] * sp_["rate_multiplier"], sp_["margin_ms"] / 1000,
                                     sp_["criterion"] == "ratio", s),
            "ppo": linear(P["ppo"][pp]["policy"]["weights"], P["ppo"][pp]["policy"]["bias"]),
            "cem": linear(r["cem"]["policy"]["weights"], r["cem"]["policy"]["bias"]),
        }
        o = {"ppo_selected": pp, "best_rival": r["best_rival"], "best_myopic": r["best_myopic"], "val": {}, "sets": {}}
        # validation scores (selection inputs) recomputed independently
        for name, ch in arms.items():
            if name == "fixed_d3":
                continue
            T = [run(ep, ch, s)[0] for _, ep in sets["val"]]
            o["val"][name] = {"mine": rel(sets["val"], T),
                              "recorded": r["val_score"][pp if name == "ppo" else name]}
        for setname in ("sealed", "test"):
            items = sets[setname]
            ds = arrays(items)[0]
            T = {}
            sw = {}
            for name, ch in arms.items():
                rr = [run(ep, ch, s) for _, ep in items]
                T[name] = np.array([x[0] for x in rr])
                sw[name] = sum(x[1] for x in rr) / sum(x[2] for x in rr)
            T["dp"] = np.array([dp_time(ep, s) for _, ep in items])
            spd = {k: speeds(items, v) for k, v in T.items()}
            g = {k: 100 * (rel(items, v) - 1) for k, v in T.items()}
            br = "ppo" if r["best_rival"] == pp else r["best_rival"]
            bm = r["best_myopic"]
            comps = {"ppo_vs_hysteresis": boot(spd["ppo"], spd["hysteresis"], ds),
                     "ppo_vs_best_rival": boot(spd["ppo"], spd[br], ds),
                     "ppo_vs_best_myopic": boot(spd["ppo"], spd[bm], ds),
                     "cem_vs_hysteresis": boot(spd["cem"], spd["hysteresis"], ds),
                     "cem_vs_ppo": boot(spd["cem"], spd["ppo"], ds),
                     "fixed_vs_best_myopic": boot(spd["fixed"], spd[bm], ds),
                     "hysteresis_vs_rule": boot(spd["hysteresis"], spd["rule"], ds),
                     "dp_vs_best_rival": boot(spd["dp"], spd[br], ds)}
            o["sets"][setname] = {"gain_vs_fixed_d3_pct": g, "switch_per_cycle": sw, "comparisons": comps}
        out["per_sigma"][f"{s_ms:g}"] = o
        c = o["sets"]["sealed"]["comparisons"]
        print(f"sigma {s_ms:g}: PPO vs hys {c['ppo_vs_hysteresis']} | vs myopic {c['ppo_vs_best_myopic']} | "
              f"CEM vs hys {c['cem_vs_hysteresis']}", flush=True)
        print("   val mine vs recorded:", {k: (round(v['mine'], 5), round(v['recorded'], 5)) for k, v in o["val"].items()},
              flush=True)
    with open(f"{E2A}/verify/independent_check.json", "w") as f:
        json.dump(out, f, indent=1)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    sys.path.insert(0, ROOT)
    main()
