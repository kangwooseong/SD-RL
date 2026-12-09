"""Verifier for E2b-coupling (CPU only, read-only on the experiment files).

1. Re-computes the headline S at kappa = 1 (and kappa = 1e4) on the 246 unused traces with the E2b code, and
   independently with the oracle_train accounting (review definition).
2. Re-simulates the backlog S10 / S20 arms on the 246 with an independent per-cycle loop (not coupling.rollout_tables)
   and recomputes the paired stratified bootstrap CIs with an independent implementation.
3. Checks that the DP clairvoyant is a per-prompt lower bound for every arm, and checks the backlog DP against an
   independent loop DP on a few prompts.
4. Checks overlap between the 246 'unused' traces and the 11-25 train/val/test prompts.
Writes verify_e2b.json next to this file.
"""
import glob
import json
import math
import sys
import time

import numpy as np

ROOT = "/ceph_data/jsh030809/SD-RL"
HERE = ROOT + "/results/2026-12-08_vispec_rl_review/e2b_coupling"
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
DSS = ("coco_caption", "sqa", "textvqa", "docvqa")


# ----------------------------------------------------------------------------- independent pieces
def pooled(sa, sb, dsid, idx=None):
    idx = np.arange(len(dsid)) if idx is None else idx
    out = []
    for d in DSS:
        m = idx[dsid[idx] == d]
        if len(m):
            out.append(sa[m].mean() / sb[m].mean())
    return float(np.mean(out))


def boot_ci(sa, sb, dsid, n_boot=4000, seed=12345):
    rng = np.random.default_rng(seed)
    strata = [np.flatnonzero(dsid == d) for d in DSS]
    pt = pooled(sa, sb, dsid)
    bs = np.empty(n_boot)
    for i in range(n_boot):
        idx = np.concatenate([rng.choice(s, len(s), replace=True) for s in strata])
        bs[i] = pooled(sa, sb, dsid, idx)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return [round(100 * (pt - 1), 3), round(100 * (lo - 1), 3), round(100 * (hi - 1), 3)]


def first_stop(cont):
    """cont: list of 5 bools (continue after expansion k = 1..5) -> depth index 0..5."""
    for k, c in enumerate(cont):
        if not c:
            return k
    return 5


def backlog_wall(ce, lam, decide):
    """Independent per-cycle replay of the backlog variant. decide(p, B) -> depth index."""
    unit = lam * 0.02e-3
    base = ce.base0 + ce.catch
    p, B = 0, 0
    total = ce.prefix
    while True:
        a = decide(p, B)
        total += base[p, a] + unit * B
        d = a + 1
        garbage = 8 * d - min(int(ce.acc[p, a]), 8 * d)
        if ce.terminal[p, a]:
            return total
        B = min(max(B + garbage - 16, 0), 511)
        p = int(ce.next_roots[p, a])


def backlog_dp_loop(ce, lam, p_max_states=512):
    """Independent loop DP for the backlog variant: returns V(0, 0) (no prefix)."""
    unit = lam * 0.02e-3
    base = ce.base0 + ce.catch
    P = ce.P
    V = np.zeros((P + 1, p_max_states))
    Bs = np.arange(p_max_states)
    for p in range(P - 1, -1, -1):
        best = np.full(p_max_states, np.inf)
        for a in range(6):
            d = a + 1
            garbage = 8 * d - min(int(ce.acc[p, a]), 8 * d)
            nb = np.clip(Bs + garbage - 16, 0, 511)
            fut = 0.0 if ce.terminal[p, a] else V[int(ce.next_roots[p, a]), nb]
            tot = base[p, a] + unit * Bs + fut
            best = np.minimum(best, tot)
        V[p] = best
    return V[0, 0]


def rule_decider(ce, tau, beta=0.0, delta=0.0):
    lt = math.log(tau) if tau < 1 else 1e9

    def f(p, B):
        x = min(B / 32.0, 8.0)
        return first_stop([ce.confidence[p, k] >= lt + beta * x + delta * k for k in range(5)])
    return f


def linear_decider(ce, pol, lam):
    w = np.asarray(pol["weights"], dtype=np.float64)
    b = float(pol["bias"])
    unit = lam * 0.02e-3

    def f(p, B):
        s = np.array([min(B / 32.0, 8.0), min(unit * B / 10e-3, 5.0)])
        return first_stop([float(ce.features[p, k] @ w[:5] + b + s @ w[5:7]) > 0 for k in range(5)])
    return f


def main():
    import coupling as C
    from vispec.rl import oracle_train as ot
    t0 = time.time()
    out = {}
    sets = C.load_split_sets(("train", "val", "test"))
    sealed = C.load_sealed()
    dsid = np.array([ce.ds for ce in sealed])
    nout = np.array([ce.n_out for ce in sealed], dtype=np.float64)
    pre = np.array([ce.prefix for ce in sealed])
    out["sealed_counts"] = {d: int((dsid == d).sum()) for d in DSS}
    out["sealed_src_counts"] = {s: int(sum(ce.src == s for ce in sealed)) for s in ("mot", "vset")}
    print("loaded", out["sealed_counts"], out["sealed_src_counts"], f"{time.time()-t0:.0f}s", flush=True)

    # ---- 4. overlap of the 246 with the 11-25 split prompts
    split = json.load(open(ROOT + "/results/2026-11-25_oracle_rl/splits.json"))["datasets"]
    meta = {}
    for ds in DSS:
        for f in sorted(glob.glob(f"{ROOT}/vispec_data/motivation/main/{ds}/trace/index*.jsonl")):
            for line in open(f):
                r = json.loads(line)
                meta[(ds, str(r["sample_id"]))] = r["meta"]
    used = {ds: {str(x) for k in ("train", "val", "test") for x in split[ds][k]} for ds in DSS}
    used_keys = {}
    for ds in DSS:
        ks = set()
        for sid in used[ds]:
            m = meta[(ds, sid)]
            ks.add(str(sid))
            for k in ("cocoid", "imgid", "question_id", "questionId", "image_id", "docId"):
                if k in m:
                    ks.add(str(m[k]))
        used_keys[ds] = ks
    overlap = {}
    img_overlap_textvqa = 0
    used_imgs_textvqa = {str(meta[("textvqa", s)].get("image_id")) for s in used["textvqa"]}
    for ce in sealed:
        if ce.src == "vset":
            raw = ce.sid.split(":", 1)[1]
            if raw in used_keys[ce.ds]:
                overlap.setdefault(ce.ds, []).append(ce.sid)
        else:
            if ce.sid in used[ce.ds]:
                overlap.setdefault(ce.ds, []).append(ce.sid)
            if str(meta[(ce.ds, ce.sid)].get("image_id")) in used_imgs_textvqa:
                img_overlap_textvqa += 1
    out["overlap_sealed_with_splits"] = overlap
    out["textvqa_unused_sharing_image_with_split"] = img_overlap_textvqa
    print("overlap", overlap, "textvqa image overlap", img_overlap_textvqa, flush=True)

    # ---- 1. headline S at kappa = 1 and 1e4 (E2b code), and review-style S (oracle_train accounting)
    for kappa in (1.0, 1e4):
        cp = C.Coupling("real", kappa, 0.0)
        t_dp, t_my = [], []
        for ce in sealed:
            _, A = C.dp(ce, cp)
            tot = C.rollout_tables(ce, cp, np.stack([A, C.myopic_table(ce, cp)]))[0]
            t_dp.append(tot[0]); t_my.append(tot[1])
        t_dp, t_my = np.array(t_dp), np.array(t_my)
        full, dec = C.share(t_my, t_dp, pre)
        rng = np.random.default_rng(7)
        strata = [np.flatnonzero(dsid == d) for d in DSS]
        bs = []
        for _ in range(2000):
            idx = np.concatenate([rng.choice(s, len(s)) for s in strata])
            bs.append(C.share(t_my, t_dp, pre, idx)[0])
        out[f"S_real_kappa{kappa:g}"] = {"full": full, "decode": dec, "ci95_indep_boot": list(np.percentile(bs, [2.5, 97.5]))}
        print(f"S real kappa={kappa:g}: full {full:.3f} dec {dec:.3f} CI {np.round(np.percentile(bs, [2.5, 97.5]), 3)}", flush=True)
    # review definition: myopic = argmax (acc+1)/cycle_time with catch-up folded; DP = oracle_train oracle_values
    t_dp, t_my, dpv_err = [], [], []
    for ce in sealed:
        ct = ce.base0 + ce.catch
        vals, acts = ot.oracle_values(ce.next_roots, ct)
        my = np.argmax((ce.acc + 1) / ct, axis=1)

        def sim(actions):
            p, w = 0, ce.prefix
            while p < ce.P:
                a = int(actions[p]); w += ct[p, a]; p = int(ce.next_roots[p, a])
            return w
        t_dp.append(sim(acts)); t_my.append(sim(my))
        V, _ = C.dp(ce, C.Coupling("real", 1.0, 0.0))
        dpv_err.append(abs(V[0, 0] - vals[0]))
    t_dp, t_my = np.array(t_dp), np.array(t_my)
    out["S_review_definition"] = {"full": C.share(t_my, t_dp, pre)[0], "decode": C.share(t_my, t_dp, pre)[1],
                                  "max_abs_err_coupledDP_vs_oracle_train_V0_s": float(max(dpv_err))}
    print("S review def", out["S_review_definition"], flush=True)

    # cycle-time scale for the 'more than a whole cycle' claim: mean depth-3 cycle time (base0 + catch-up), all 246
    ct3 = np.concatenate([(ce.base0 + ce.catch)[:, 2][~ce.terminal[:, 2]] for ce in sealed])
    acc3 = np.concatenate([ce.acc[:, 2] for ce in sealed])
    out["depth3_cycle_ms_mean"] = float(1e3 * ct3.mean())
    out["depth3_mean_garbage_entries"] = float(np.mean(24 - acc3))
    print(f"depth-3 cycle {1e3*ct3.mean():.2f} ms, garbage {np.mean(24-acc3):.1f} entries", flush=True)

    # ---- 2. backlog arms with an independent replay and independent bootstrap
    for name, lam in (("backlog_S10", 6.1743), ("backlog_S20", 12.168)):
        cp = C.Coupling("backlog", 1.0, lam)
        ev = json.load(open(f"{HERE}/eval_{name}.json"))["selection"]
        sx = json.load(open(f"{HERE}/search_ext_{name}.json"))
        lg = json.load(open(f"{HERE}/long_{name}.json"))
        aw, sr = ev["aware_rule"], sx["slope_aware_rule"]
        pols = {
            "plain_rule": lambda ce: rule_decider(ce, ev["plain_rule_tau"]),
            "aware_rule": lambda ce: rule_decider(ce, aw["tau"], aw["beta"]),
            "slope_rule": lambda ce: rule_decider(ce, sr["tau"], sr["beta"], sr["delta"]),
            "cem": lambda ce: linear_decider(ce, sx["cem_selected"], lam),
            "ppo": lambda ce: linear_decider(ce, ev["ppo"]["ppo_selected"]["policy"], lam),
            "ppo_long": lambda ce: linear_decider(ce, lg["long_selected"]["policy"], lam),
            "fixed_d3": lambda ce: (lambda p, B: 2),
        }
        W = {k: np.array([backlog_wall(ce, lam, f(ce)) for ce in sealed]) for k, f in pols.items()}
        # E2b code for the same arms (consistency of the independent replay)
        W_e2b = {
            "plain_rule": np.array([C.rollout_tables(ce, cp, C.rule_tables(ce, cp, (ev["plain_rule_tau"],)))[0][0] for ce in sealed]),
            "ppo": np.array([C.rollout_tables(ce, cp, C.linear_table(ce, cp, ev["ppo"]["ppo_selected"]["policy"])[None])[0][0] for ce in sealed]),
            "cem": np.array([C.rollout_tables(ce, cp, C.linear_table(ce, cp, sx["cem_selected"])[None])[0][0] for ce in sealed]),
            "aware_rule": np.array([C.rollout_tables(ce, cp, C.rule_tables(ce, cp, (aw["tau"],), (aw["beta"],), (0.0,)))[0][0] for ce in sealed]),
        }
        W_dp = np.array([C.rollout_tables(ce, cp, C.dp(ce, cp)[1][None])[0][0] for ce in sealed])
        cons = {k: float(np.max(np.abs(W[k] - W_e2b[k]))) for k in W_e2b}
        dp_viol = {k: int(np.sum(W_dp > W[k] + 1e-9)) for k in W}
        sp = {k: nout / v for k, v in W.items()}
        sp["dp"] = nout / W_dp
        res = {"max_abs_wall_diff_indep_vs_e2b_s": cons, "prompts_where_DP_slower_than_arm": dp_viol}
        for a, b in (("ppo", "plain_rule"), ("aware_rule", "plain_rule"), ("slope_rule", "plain_rule"), ("cem", "plain_rule"),
                     ("ppo", "aware_rule"), ("ppo", "slope_rule"), ("ppo", "cem"), ("ppo_long", "plain_rule"),
                     ("ppo_long", "slope_rule"), ("ppo_long", "cem"), ("dp", "plain_rule"), ("fixed_d3", "plain_rule")):
            res[f"{a}__vs__{b}"] = boot_ci(sp[a], sp[b], dsid)
        # independent loop DP on a few prompts
        res["dp_loop_check_abs_err_s"] = float(max(abs(backlog_dp_loop(ce, lam) - C.dp(ce, cp)[0][0, 0]) for ce in sealed[:: 41]))
        out[name] = res
        print(name, json.dumps(res), f"{time.time()-t0:.0f}s", flush=True)

    # ---- 3. DP lower bound in the degenerate settings and at kappa = 1 (E2b arms from eval files)
    for name, kind, kappa, lam in (("real", "real", 1.0, 0.0), ("additive_S10", "additive", 1.0, 15.0488),
                                   ("hidden_S10", "hidden", 1.0, 10.6738), ("hidden_S5", "hidden", 1.0, 5.0)):
        cp = C.Coupling(kind, kappa, lam)
        ev = json.load(open(f"{HERE}/eval_{name}.json"))["selection"]
        aw = ev["aware_rule"]
        viol = 0
        walls = {"plain": [], "aware": [], "ppo": [], "dp": [], "depth1": []}
        for ce in sealed:
            V, A = C.dp(ce, cp)
            tabs = np.stack([A,
                             C.rule_tables(ce, cp, (ev["plain_rule_tau"],))[0].astype(np.int64),
                             C.rule_tables(ce, cp, (aw["tau"],), (aw["beta"],), (aw["phi"],))[0].astype(np.int64),
                             C.linear_table(ce, cp, ev["ppo"]["ppo_selected"]["policy"]),
                             C.fixed_table(ce, 0, cp)])
            tot = C.rollout_tables(ce, cp, tabs)[0]
            viol += int(np.any(tot[0] > tot[1:] + 1e-9))
            for k, v in zip(("dp", "plain", "aware", "ppo", "depth1"), tot):
                walls[k].append(v)
        sp = {k: nout / np.array(v) for k, v in walls.items()}
        out[f"{name}_check"] = {"prompts_DP_not_lower_bound": viol,
                                "ppo_vs_plain": boot_ci(sp["ppo"], sp["plain"], dsid),
                                "aware_vs_plain": boot_ci(sp["aware"], sp["plain"], dsid),
                                "dp_vs_plain": boot_ci(sp["dp"], sp["plain"], dsid),
                                "depth1_vs_plain": boot_ci(sp["depth1"], sp["plain"], dsid)}
        print(name, out[f"{name}_check"], f"{time.time()-t0:.0f}s", flush=True)

    with open(HERE + "/verify/verify_e2b.json", "w") as f:
        json.dump(out, f, indent=1, default=float)
    print(f"done {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
