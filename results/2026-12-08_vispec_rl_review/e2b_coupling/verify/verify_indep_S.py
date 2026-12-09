"""Independent re-implementation of S (DP vs one-cycle myopic clairvoyant) for the synthetic couplings on the 246.

Only the per-episode arrays (base0, catch, acc, next_roots, terminal, draft_dur, prefix) are taken from coupling.py's
loader; the cost model, DP, myopic rule and replay are written here from the notes.md definitions.
"""
import json
import sys

import numpy as np

ROOT = "/ceph_data/jsh030809/SD-RL"
HERE = ROOT + "/results/2026-12-08_vispec_rl_review/e2b_coupling"
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)


def model(ce, kind, lam):
    """Returns per-(p, a) base, increment, unit, plus state size and helpers."""
    d = np.arange(1, 7)[None, :]
    if kind == "backlog":
        return ce.base0 + ce.catch, 8 * d - np.minimum(ce.acc, 8 * d), lam * 0.02e-3, 512
    return ce.base0 + ce.catch, np.minimum(8 * d - np.minimum(ce.acc, 8 * d), 63), lam * 0.2e-3, 64


def extra(kind, unit, g, a, D):
    X = unit * g
    return max(0.0, X - D[a]) if kind == "hidden" else X


def nxt(kind, g, inc):
    return min(max(g + inc - 16, 0), 511) if kind == "backlog" else inc


def dp_policy(ce, kind, lam):
    base, inc, unit, G = model(ce, kind, lam)
    P = ce.P
    V = np.zeros((P + 1, G))
    A = np.zeros((P, G), dtype=np.int64)
    gs = np.arange(G)
    for p in range(P - 1, -1, -1):
        tot = np.empty((G, 6))
        for a in range(6):
            X = unit * gs
            ex = np.maximum(0.0, X - ce.draft_dur[a]) if kind == "hidden" else X
            if kind == "backlog":
                gn = np.clip(gs + inc[p, a] - 16, 0, 511)
                fut = 0.0 if ce.terminal[p, a] else V[ce.next_roots[p, a], gn]
            else:
                fut = unit * inc[p, a] if ce.terminal[p, a] else V[ce.next_roots[p, a], inc[p, a]]
            tot[:, a] = base[p, a] + ex + fut
        A[p] = tot.argmin(axis=1)
        V[p] = tot.min(axis=1)
    return lambda p, g: int(A[p, g])


def myopic_policy(ce, kind, lam):
    base, inc, unit, G = model(ce, kind, lam)

    def f(p, g):
        c = np.array([base[p, a] + extra(kind, unit, g, a, ce.draft_dur) for a in range(6)])
        return int(np.argmax((ce.acc[p] + 1) / c))
    return f


def replay(ce, kind, lam, pol):
    base, inc, unit, G = model(ce, kind, lam)
    p, g, t = 0, 0, ce.prefix
    while True:
        a = pol(p, g)
        t += base[p, a] + extra(kind, unit, g, a, ce.draft_dur)
        if ce.terminal[p, a]:
            if kind != "backlog":
                t += unit * inc[p, a]
            return t
        g = nxt(kind, g, int(inc[p, a]))
        p = int(ce.next_roots[p, a])


def main():
    import coupling as C
    sealed = C.load_sealed()
    pre = np.array([ce.prefix for ce in sealed])
    out = {}
    for name, kind, lam in (("additive_S10", "additive", 15.0488), ("hidden_S10", "hidden", 10.6738),
                            ("additive_S20", "additive", 27.3242), ("hidden_S20", "hidden", 18.7988),
                            ("hidden_S5", "hidden", 5.0), ("backlog_S10", "backlog", 6.1743),
                            ("backlog_S20", "backlog", 12.168)):
        t_dp = np.array([replay(ce, kind, lam, dp_policy(ce, kind, lam)) for ce in sealed])
        t_my = np.array([replay(ce, kind, lam, myopic_policy(ce, kind, lam)) for ce in sealed])
        full = 100 * (t_my.sum() - t_dp.sum()) / t_my.sum()
        dec = 100 * ((t_my - pre).sum() - (t_dp - pre).sum()) / (t_my - pre).sum()
        rep = json.load(open(f"{HERE}/eval_{name}.json"))["groups"]["sealed246"]
        out[name] = {"S_full_indep": full, "S_decode_indep": dec, "S_full_reported": rep["S_full_pct"],
                     "S_decode_reported": rep["S_decode_pct"]}
        print(name, {k: round(v, 3) for k, v in out[name].items()}, flush=True)
    with open(HERE + "/verify/verify_indep_S.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
