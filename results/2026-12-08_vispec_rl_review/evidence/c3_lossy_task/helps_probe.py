"""C3 verifier quick probe (CPU only, read-only on the project).

Task-level 'lossy helps' label per (prompt, lossy config) on the wave-1 dev sweeps, against exact@5x40:
  sqa_lea  helps = accuracy wrong->right, hurts = right->wrong
  docvqa   helps = ANLS up, hurts = ANLS down
  coco17   helps = fewer hallucinated objects and no correct object lost, hurts = not metrics.harmless
Ex-ante features (routing_r0 common.exante_features) + config one-hot, stacked rows, 5-fold CV grouped by
image/document, GB (and LR for helps). Reports OOF AUROC with group-bootstrap CI, the direction AUROC among
changed rows, and an OOF router (argmax of p_helps - p_hurts over the 15 lossy configs, fallback
ratio0.1@5x40) vs ratio0.1@5x40: task points and per-request wall time; plus a permuted-feature null.
Thresholds are not nested (optimistic). Census 'helps' counts per set.
"""
import os
import sys
import time


def main():
    import numpy as np

    sys.dont_write_bytecode = True
    sys.path.insert(0, "/ceph_data/jsh030809/SD-RL/vispec_data/lossy/kt/routing_r0")
    import common as cm

    t0 = time.time()
    rng = np.random.default_rng(0)

    def pboot(d, reps=2000):
        d = np.asarray(d, float)
        B = rng.integers(0, len(d), size=(reps, len(d)))
        m = np.sort(d[B].mean(1))
        return [round(float(m[int(0.025 * (reps - 1))]), 2), round(float(m[int(0.975 * (reps - 1))]), 2)]

    for s in cm.SETS:
        S = cm.SetData(s)
        X, names = cm.exante_features(S)
        N = S.N
        b, r, rule = S.ci["exact@5x40"], S.ci["exact@3x30"], S.ci["ratio0.1@5x40"]
        cfgs = [c for c in S.cfgs if cm.is_lossy_candidate(c)]
        ci_c = [S.ci[c] for c in cfgs]
        K = len(ci_c)
        T = S.Q["accuracy"] if S.fam == "sqa_lea" else (S.Q["anls"] if S.fam == "docvqa" else None)
        H = np.zeros((K, N), int)
        U = np.zeros((K, N), int)
        for k, i in enumerate(ci_c):
            for x in range(N):
                if T is not None:
                    H[k, x] = T[i, x] > T[b, x] + 1e-9
                    U[k, x] = T[i, x] < T[b, x] - 1e-9
                else:
                    ref, new = S.score[b][x], S.score[i][x]
                    rh, nh = set(ref["hallucinated"]), set(new["hallucinated"])
                    rok, nok = set(ref["mentioned"]) - rh, set(new["mentioned"]) - nh
                    H[k, x] = int(len(nh) < len(rh) and rok <= nok)
                    U[k, x] = int(not (nh <= rh and rok <= nok))
        Xs = np.vstack([np.hstack([X, np.tile(np.eye(K)[k], (N, 1))]) for k in range(K)])
        groups = [g for k in range(K) for g in S.groups]
        yH, yU = H.ravel(), U.ravel()

        def oof(Xm, y, model="gb", seed=0):
            fid = cm.fold_ids(groups, 5, seed)
            q = np.zeros(len(y))
            for f in range(5):
                tr, te = fid != f, fid == f
                q[te] = cm.fit_predict(model, Xm[tr], y[tr], Xm[te], seed=seed, lam=3.0)
            return q

        pH, pU = oof(Xs, yH), oof(Xs, yU)
        pH_lr = oof(Xs, yH, "lr")
        aH = cm.group_boot_auroc(pH, yH, groups, reps=500)
        aH_lr = cm.group_boot_auroc(pH_lr, yH, groups, reps=500)
        aU = cm.group_boot_auroc(pU, yU, groups, reps=500)
        # config one-hot only (no prompt information): how much AUROC is just 'which config'
        Xc = np.vstack([np.tile(np.eye(K)[k], (N, 1)) for k in range(K)])
        aH_cfg = cm.auroc(oof(Xc, yH, "lr"), yH)
        corr = float(np.corrcoef(pH, pU)[0, 1])
        ch = (yH + yU) > 0
        g_ch = [g for g, m in zip(groups, ch) if m]
        aDir = cm.group_boot_auroc((pH - pU)[ch], yH[ch], g_ch, reps=500)
        # lossless correctness predictability (prompt level)
        lossless_wrong = None
        if T is not None:
            yW = (T[b] < (50 if S.fam == "sqa_lea" else 50)).astype(int)
            fid = cm.fold_ids(S.groups, 5, 0)
            q = np.zeros(N)
            for f in range(5):
                tr, te = fid != f, fid == f
                q[te] = cm.fit_predict("gb", X[tr], yW[tr], X[te], seed=0)
            lossless_wrong = cm.group_boot_auroc(q, yW, S.groups, reps=500)
        print(f"## {s}  N={N}  lossy configs={K}  rows={K * N}  ({time.time() - t0:.0f}s)")
        print(f"  helps rate {yH.mean():.3f} (rows {yH.sum()}), hurts rate {yU.mean():.3f} (rows {yU.sum()}); "
              f"prompts with >=1 helping config {int((H.sum(0) > 0).sum())}")
        print(f"  AUROC helps GB {aH['auroc']:.3f} {[round(v, 3) for v in aH['ci']]} | LR {aH_lr['auroc']:.3f} "
              f"{[round(v, 3) for v in aH_lr['ci']]} | config-only {aH_cfg:.3f}")
        print(f"  AUROC hurts GB {aU['auroc']:.3f} {[round(v, 3) for v in aU['ci']]};  corr(p_helps, p_hurts) {corr:.2f}")
        print(f"  direction AUROC among changed rows (helps vs hurts, score p_helps-p_hurts) {aDir['auroc']:.3f} "
              f"{[round(v, 3) for v in aDir['ci']]} n={aDir['n']} pos={aDir['pos']}")
        if lossless_wrong is not None:
            print(f"  lossless exact@5x40 wrong/below-50 predictable ex ante: AUROC {lossless_wrong['auroc']:.3f} "
                  f"{[round(v, 3) for v in lossless_wrong['ci']]} (rate {float((T[b] < 50).mean()):.3f})")

        # OOF router vs ratio0.1@5x40
        def router(pHm, pUm, th):
            net = (pHm - pUm).reshape(K, N)
            kbest = net.argmax(0)
            choose = np.where(net[kbest, np.arange(N)] > th, np.array(ci_c)[kbest], rule)
            return choose

        idx = np.arange(N)
        perm = rng.permutation(N)
        Xp = np.vstack([np.hstack([X[perm], np.tile(np.eye(K)[k], (N, 1))]) for k in range(K)])
        pHn, pUn = oof(Xp, yH), oof(Xp, yU)
        wall_rule = S.wall[rule].sum()
        for tag, (a, c) in (("router", (pH, pU)), ("null", (pHn, pUn))):
            for th in (0.0, 0.05, 0.1, 0.2):
                chv = router(a, c, th)
                moved = float((chv != rule).mean())
                req_vs_rule = 100 * (wall_rule / S.wall[chv, idx].sum() - 1)
                if T is not None:
                    d = T[chv, idx] - T[rule, idx]
                    q = f"task {d.mean():+.2f} pts {pboot(d)}"
                else:
                    d1 = S.D["chair_i"][chv, idx] - S.D["chair_i"][rule, idx]
                    d2 = S.D["recall"][chv, idx] - S.D["recall"][rule, idx]
                    q = f"CHAIR_i {np.nanmean(d1):+.2f} {pboot(np.nan_to_num(d1))} recall {np.nanmean(d2):+.2f} {pboot(np.nan_to_num(d2))}"
                print(f"  {tag:6s} th {th:.2f}: moved {moved:.2f}, {q}, per-request wall vs rule {req_vs_rule:+.2f}%")
        # census single swaps: task-level helps counts
        nsw, nh_, nu_ = 0, 0, 0
        for line in S.census:
            ref = line["ref"]
            for sw in line["swaps"]:
                if not sw.get("as_recorded") or sw.get("fired") is None:
                    continue
                nsw += 1
                if S.fam == "sqa_lea":
                    t0_, t1_ = ref["score"]["correct"], sw["score"]["correct"]
                    nh_ += int(t1_ > t0_)
                    nu_ += int(t1_ < t0_)
                elif S.fam == "docvqa":
                    t0_, t1_ = ref["score"].get("anls", 0.0), sw["score"].get("anls", 0.0)
                    nh_ += int(t1_ > t0_ + 1e-9)
                    nu_ += int(t1_ < t0_ - 1e-9)
                else:
                    rh, nh = set(ref["score"]["hallucinated"]), set(sw["score"]["hallucinated"])
                    rok, nok = set(ref["score"]["mentioned"]) - rh, set(sw["score"]["mentioned"]) - nh
                    nh_ += int(len(nh) < len(rh) and rok <= nok)
                    nu_ += int(not (nh <= rh and rok <= nok))
        print(f"  census single swaps {nsw}: helps {nh_}, hurts {nu_}")
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[_v] = "4"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import setproctitle

    setproctitle.setproctitle("JSH")
    main()
