"""Step 3 (iii) of E2a: one-cycle supervised policy (value_train-style regression), tuned under sigma.

For every decision point k (after expansion k + 1) a small MLP regresses, from the causal features seen so
far (best, runner-up gap and drop of levels 1..k+1, context length), the cycle time and the credited tokens
of every final depth 1..6 at this root (all-action labels from the traces, train split only). The policy
then acts one cycle ahead: at level k it compares stopping now with every deeper final depth, using the
one-cycle objective (time - tokens / rate, or tokens / time) plus (sigma + margin) when the depth differs
from the previous cycle's depth, and stops at the first level whose best candidate is the current level.
sigma is added analytically (it is known), so one regression serves all sigma values. The criterion and
the margin are tuned per sigma: train top-10 -> best on validation.
Usage: e2a_supervised.py SIGMA_MS [SIGMA_MS ...]. Writes supervised.json and supervised_model.pt.
"""

import sys
import time

import numpy as np

sys.path.insert(0, "/ceph_data/jsh030809/SD-RL")
sys.path.insert(0, "/ceph_data/jsh030809/SD-RL/results/2026-12-08_vispec_rl_review/e2a_switch")

MARGINS_MS = (0, 1, 2, 4, 8, 16, 32, 64, 128)
CRITERIA = (("ratio", 1.0), ("linear", 0.85), ("linear", 1.0), ("linear", 1.15), ("linear", 1.3), ("linear", 1.5), ("linear", 1.75))
HIDDEN = 64
EPOCHS = 40
PATIENCE = 5


def level_inputs(feat, k):
    """feat [..., 5 levels, 5]: inputs known after expansion k + 1."""
    x = feat[..., :k + 1, 1:4].reshape(feat.shape[:-2] + (3 * (k + 1),))
    return np.concatenate([x, feat[..., 0, 4:5]], axis=-1)


def flat_positions(pack):
    rows = [(n, p) for n in range(pack.N) for p in range(pack.Pn[n])]
    n_i, p_i = map(np.array, zip(*rows))
    return n_i, p_i


def fit_models(tr, va, seed=0):
    import torch
    from torch import nn
    torch.manual_seed(seed)
    n_t, p_t = flat_positions(tr)
    n_v, p_v = flat_positions(va)
    Yt = np.concatenate([tr.cyc[n_t, p_t] * 100, tr.cred[n_t, p_t] / 4], axis=1).astype(np.float32)  # 10 ms, 4 tok
    Yv = np.concatenate([va.cyc[n_v, p_v] * 100, va.cred[n_v, p_v] / 4], axis=1).astype(np.float32)
    models, report = [], []
    for k in range(5):
        Xt = level_inputs(tr.feat[n_t, p_t], k).astype(np.float32)
        Xv = level_inputs(va.feat[n_v, p_v], k).astype(np.float32)
        mu, sd = Xt.mean(0), Xt.std(0) + 1e-3
        net = nn.Sequential(nn.Linear(Xt.shape[1], HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, HIDDEN), nn.ReLU(),
                            nn.Linear(HIDDEN, 12))
        opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-5)
        xt, yt = torch.from_numpy((Xt - mu) / sd), torch.from_numpy(Yt)
        xv, yv = torch.from_numpy((Xv - mu) / sd), torch.from_numpy(Yv)
        best, best_state, bad = np.inf, None, 0
        for epoch in range(EPOCHS):
            net.train()
            for idx in torch.randperm(len(xt)).split(1024):
                loss = nn.functional.mse_loss(net(xt[idx]), yt[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                vl = float(nn.functional.mse_loss(net(xv), yv))
            if vl < best - 1e-6:
                best, bad = vl, 0
                best_state = {kk: v.clone() for kk, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
        net.load_state_dict(best_state)
        with torch.no_grad():
            pv = net(xv).numpy()
        cred_mae = float(np.abs(pv[:, 6:] - Yv[:, 6:]).mean() * 4)
        base_mae = float(np.abs(Yt[:, 6:].mean(0) - Yv[:, 6:]).mean() * 4)
        report.append({"level": k + 1, "epochs": epoch + 1, "val_mse": best, "val_cred_mae_tokens": cred_mae,
                       "val_cred_mae_constant_baseline": base_mae})
        models.append((net, mu, sd))
    return models, report


def predict(models, pack):
    import torch
    N, P1 = pack.N, pack.Pm + 1
    pc = np.zeros((N, P1, 5, 6))
    pr = np.zeros((N, P1, 5, 6))
    for k, (net, mu, sd) in enumerate(models):
        X = level_inputs(pack.feat.reshape(N * P1, 5, 5), k).astype(np.float32)
        with torch.no_grad():
            y = net(torch.from_numpy((X - mu) / sd)).numpy().reshape(N, P1, 12)
        pc[:, :, k] = np.maximum(y[..., :6], 1e-3) / 100  # seconds
        pr[:, :, k] = np.maximum(y[..., 6:] * 4, 1e-3)  # tokens
    return pc, pr


def main():
    import torch
    import e2a_lib as L
    torch.set_num_threads(2)
    t0 = time.time()
    sets = L.load_sets(("train", "val"))
    tr, va = L.Pack(sets["train"]), L.Pack(sets["val"])
    models, report = fit_models(tr, va)
    L.log(f"fitted level models in {time.time() - t0:.0f}s: {report}")
    torch.save([(net.state_dict(), mu, sd) for net, mu, sd in models], L.OUT / "supervised_model.pt")
    pt = predict(models, tr)
    pv = predict(models, va)
    # reference rate for the linear criterion: train decode rate of the best fixed depth (never switches)
    ft = L.simulate(tr, L.decide_fixed(range(6)), 6, 0.0)
    jf = int(np.argmax(L.rel_score(tr, ft["decode"])))
    rate = float(tr.n_out.sum() / ft["decode"][jf].sum())
    combos = [(c, m, mg) for c, m in CRITERIA for mg in MARGINS_MS]
    ratio = [c == "ratio" for c, _, _ in combos]
    refs = [rate * m for _, m, _ in combos]
    margins = [mg / 1000 for _, _, mg in combos]
    out = {"regression": report, "hidden": HIDDEN, "reference_rate_tok_per_s": rate, "reference_fixed_depth": jf + 1,
           "criteria": [list(c) for c in CRITERIA], "margins_ms": list(MARGINS_MS), "per_sigma": {}}
    for s_ms in map(float, sys.argv[1:]):
        s = s_ms / 1000
        C = len(combos)
        rt = L.simulate(tr, L.decide_supervised(tr, *pt, refs, margins, ratio, s), C, s)
        rv = L.simulate(va, L.decide_supervised(va, *pv, refs, margins, ratio, s), C, s)
        st, sv = L.rel_score(tr, rt["decode"]), L.rel_score(va, rv["decode"])
        j = L.select_two_stage(st, sv)
        c, m, mg = combos[j]
        out["per_sigma"][f"{s_ms:g}"] = {
            "criterion": c, "rate_multiplier": m, "margin_ms": mg, "train": float(st[j]), "val": float(sv[j]),
            "val_switch_per_cycle": float(rv["switches"][j].sum() / rv["cycles"][j].sum()),
            "all": [{"criterion": cc, "mult": mm, "margin_ms": gg, "train": float(a), "val": float(b)}
                    for (cc, mm, gg), a, b in zip(combos, st, sv)]}
        L.log(f"sigma {s_ms:g}: supervised {c} x{m} margin {mg} ms train {st[j]:.4f} val {sv[j]:.4f}")
    L.jdump(out, L.OUT / "supervised.json")
    L.log(f"wrote supervised.json in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
