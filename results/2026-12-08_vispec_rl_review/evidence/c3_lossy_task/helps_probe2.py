"""C3 verifier quick probe 2 (CPU only, read-only on the project): (a) router thresholding on predicted
'helps' alone (the candidate's wording), quantile thresholds, fallback ratio0.1@5x40; (b) helps AUROC with
exante + first-k (k=16, 32) features on the census prompts (as the candidate's kill test specifies)."""
import os
import sys
import time


def main():
    import numpy as np

    sys.dont_write_bytecode = True
    sys.path.insert(0, "/ceph_data/jsh030809/SD-RL/vispec_data/lossy/kt/routing_r0")
    import common as cm

    t0 = time.time()
    rng = np.random.default_rng(1)

    def pboot(d, reps=2000):
        d = np.asarray(d, float)
        B = rng.integers(0, len(d), size=(reps, len(d)))
        m = np.sort(d[B].mean(1))
        return [round(float(m[int(0.025 * (reps - 1))]), 2), round(float(m[int(0.975 * (reps - 1))]), 2)]

    for s in cm.SETS:
        S = cm.SetData(s)
        X, names = cm.exante_features(S)
        N = S.N
        b, rule = S.ci["exact@5x40"], S.ci["ratio0.1@5x40"]
        cfgs = [c for c in S.cfgs if cm.is_lossy_candidate(c)]
        ci_c = np.array([S.ci[c] for c in cfgs])
        K = len(ci_c)
        T = S.Q["accuracy"] if S.fam == "sqa_lea" else (S.Q["anls"] if S.fam == "docvqa" else None)
        H = np.zeros((K, N), int)
        for k, i in enumerate(ci_c):
            for x in range(N):
                if T is not None:
                    H[k, x] = T[i, x] > T[b, x] + 1e-9
                else:
                    ref, new = S.score[b][x], S.score[i][x]
                    rh, nh = set(ref["hallucinated"]), set(new["hallucinated"])
                    rok, nok = set(ref["mentioned"]) - rh, set(new["mentioned"]) - nh
                    H[k, x] = int(len(nh) < len(rh) and rok <= nok)

        def stack(Xp, rows):
            return np.vstack([np.hstack([Xp[rows], np.tile(np.eye(K)[k], (len(rows), 1))]) for k in range(K)])

        def oof(Xm, y, groups, model="gb"):
            fid = cm.fold_ids(groups, 5, 0)
            q = np.zeros(len(y))
            for f in range(5):
                tr, te = fid != f, fid == f
                q[te] = cm.fit_predict(model, Xm[tr], y[tr], Xm[te], seed=0, lam=3.0)
            return q

        allr = np.arange(N)
        groups = [S.groups[x] for k in range(K) for x in allr]
        pH = oof(stack(X, allr), H.ravel(), groups).reshape(K, N)
        print(f"## {s} ({time.time() - t0:.0f}s)")
        idx = np.arange(N)
        wall_rule = S.wall[rule].sum()
        for qtile in (0.99, 0.95, 0.90, 0.80):
            th = float(np.quantile(pH, qtile))
            kb = pH.argmax(0)
            chv = np.where(pH[kb, idx] > th, ci_c[kb], rule)
            moved = float((chv != rule).mean())
            req = 100 * (wall_rule / S.wall[chv, idx].sum() - 1)
            if T is not None:
                d = T[chv, idx] - T[rule, idx]
                q = f"task {d.mean():+.2f} pts {pboot(d)}"
            else:
                d1 = np.nan_to_num(S.D["chair_i"][chv, idx] - S.D["chair_i"][rule, idx])
                d2 = np.nan_to_num(S.D["recall"][chv, idx] - S.D["recall"][rule, idx])
                q = f"CHAIR_i {d1.mean():+.2f} {pboot(d1)} recall {d2.mean():+.2f} {pboot(d2)}"
            print(f"  helps-only router, row-quantile {qtile:.2f}: moved {moved:.2f}, {q}, per-request wall vs rule {req:+.2f}%")
        # first-k on census prompts
        Xk16, _ = cm.firstk_features(S, 16)
        rows = np.flatnonzero(~np.isnan(Xk16).any(1))
        g2 = [S.groups[x] for k in range(K) for x in rows]
        y2 = H[:, rows].ravel()
        res = {}
        for nm, Xf in (("exante", X[rows]),
                       ("exante+first16", np.hstack([X[rows], Xk16[rows]])),
                       ("exante+first32", np.hstack([X[rows], cm.firstk_features(S, 32)[0][rows]]))):
            p = oof(stack(Xf, np.arange(len(rows))), y2, g2)
            a = cm.group_boot_auroc(p, y2, g2, reps=500)
            res[nm] = (round(a["auroc"], 3), [round(v, 3) for v in a["ci"]])
        print(f"  census prompts N={len(rows)}, helps rows {int(y2.sum())}/{len(y2)}: GB AUROC {res}")
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[_v] = "4"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import setproctitle

    setproctitle.setproctitle("JSH")
    main()
