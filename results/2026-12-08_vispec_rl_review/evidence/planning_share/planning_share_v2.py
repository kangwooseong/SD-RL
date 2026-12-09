"""Planning share on ViSpec (T=0 traces, cost model): DP clairvoyant vs myopic clairvoyant vs causal rule.
Times are taken from each policy's own rollouts (n_out / speed); decode-only removes the per-prompt prefix."""
if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
import os, sys
import numpy as np
ROOT = "/ceph_data/jsh030809/SD-RL"
sys.path.insert(0, ROOT)
from vispec.motivation.headroom import build_sim
from vispec.motivation.store import read_jsonl
RUN = os.path.join(ROOT, "vispec_data/motivation/main")

def greedy_tables(sim, allowed):
    b, c = sim.budgets, sim.cost
    d, m = b.depth[allowed], b.size[allowed]
    out = []
    for t, acc in zip(sim.traces, sim.acc):
        a = acc[:, allowed]
        p = np.arange(acc.shape[0])[:, None]
        cyc = c.tree_part(d, m)[None, :] + c.verify(m[None, :], t.prompt_len + p) + c.draft(0, 0, a + 1)
        out.append(allowed[np.argmax((a + 1) / cyc, axis=1)])
    return out

def times(speed, ros):
    n = np.array([r.n_out for r in ros], dtype=float)
    return n / speed, n

rng = np.random.default_rng(1)
for ds in ("coco_caption", "sqa", "textvqa", "docvqa"):
    rows = read_jsonl(os.path.join(RUN, ds, "cycles.jsonl"))
    sim = build_sim(ds, os.path.join(RUN, ds), rows, list(range(1, 7)), list(range(10, 61, 10)),
                    list(range(1, 7)), list(range(10, 61, 10)), (3, 30), None, None)
    act = np.flatnonzero(sim.action)
    final = float(sim.cost.tree_part(sim.budgets.depth[act], sim.budgets.size[act]).min())
    sp_dp, ro_dp = sim.oracle(act)
    sp_gr, ro_gr = sim._dynamic(greedy_tables(sim, act), final)
    t_dp, n_dp = times(sp_dp, ro_dp)
    t_gr, n_gr = times(sp_gr, ro_gr)
    same_n = np.mean(n_dp == n_gr)
    pre = sim.prefix
    def share(a, b):  # (a - b) / a summed
        return 100 * (a.sum() - b.sum()) / a.sum()
    s_full = share(t_gr, t_dp)
    tpt = lambda T, n, idx: (T[idx] - pre[idx]).sum() / n[idx].sum()
    allidx = np.arange(len(t_dp))
    s_tok = 100 * (1 - tpt(t_dp, n_dp, allidx) / tpt(t_gr, n_gr, allidx))
    bt = []
    for _ in range(2000):
        i = rng.integers(0, len(t_dp), len(t_dp))
        bt.append(100 * (1 - tpt(t_dp, n_dp, i) / tpt(t_gr, n_gr, i)))
    tlo, thi = np.percentile(bt, [2.5, 97.5])
    print(f"   {ds}: S(decode time per output token) {s_tok:.2f}% [{tlo:.2f}, {thi:.2f}]")
    s_dec = share(t_gr - pre, t_dp - pre)
    bs = []
    for _ in range(2000):
        i = rng.integers(0, len(t_dp), len(t_dp))
        bs.append(share((t_gr - pre)[i], (t_dp - pre)[i]))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    # cycles: same output, fewer cycles?
    cyc_dp = np.mean([r.cycles for r in ro_dp]); cyc_gr = np.mean([r.cycles for r in ro_gr])
    print(f"{ds:13s} same n_out {same_n:.2f} | S(full request) {s_full:.2f}% | S(decode only) {s_dec:.2f}% [{lo:.2f}, {hi:.2f}] "
          f"| cycles/prompt DP {cyc_dp:.1f} greedy {cyc_gr:.1f} default {sim.cycles[:, sim.default].mean():.1f}", flush=True)
