"""Verifier check: how often does the live Raptor config sit at a bound in the simulator?

Runs the live config on the screen prompts (val + unused) with the per-round log and reports the
share of rounds at W = w_max (8, the trace cap), D = d_max (8), n = n_max (59), the share of
rounds whose continuous width state is clipped at the cap, and how many rounds carry a "lost"
frontier node at a level whose children would be in the verified pool. CPU only.
"""

import json
import os
import sys
from collections import Counter

import numpy as np

REPO = "/ceph_data/jsh030809/SD-RL"
CODE = os.path.join(REPO, "results/2026-12-08_vispec_rl_review/g2_raptor/code")
for _p in (REPO, CODE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import raptor_sim as rs  # noqa: E402
from raptor_core import RaptorConfig, RaptorCore  # noqa: E402


def rollout_with_bounds(pr, cfg):
    trace, prefix = rs._materialise(pr)
    tp = rs._load_tp(pr.tp_path)
    wt = rs.WidthTrees(pr.npz, trace.greedy, trace.top_k, trace.dmax)
    core = RaptorCore(cfg)
    eos, limit = trace.eos_pos, trace.limit
    p = 0
    c = Counter()
    while True:
        E, W, n, c_eff = core.plan()
        e_exec = core.executed_expansions()
        tree = wt.get(p, W)
        a, g, w, exh, tdepth, n_sel, trunc = rs.eval_cycle(tree, e_exec, n, p, tp)
        c["rounds"] += 1
        c["W_at_cap"] += W == cfg.w_max
        c["W_at_min"] += W == cfg.w_min
        c["D_at_cap"] += core.D == cfg.d_max
        c["n_at_cap"] += n == cfg.n_max
        c["Wf_clipped_at_cap"] += core.Bf[1] >= cfg.w_max - 1e-9
        c["exhausted"] += bool(exh)
        c["limit_set"] += c_eff is not None
        c["reduced"] += bool(core.round["reduced"])
        c["lost_in_pool"] += bool(np.any(tree["lost"] & (tree["level"] <= e_exec) & (tree["parent"] != -2)))
        c["n_sel_below_n"] += n_sel < n
        hit_eos = eos is not None and p + a >= eos
        if hit_eos or p + a + 1 > limit:
            break
        core.update(a, g, w, exh, tdepth)
        p += a + 1
    return c


def main():
    live = json.load(open(os.path.join(REPO, "results/2026-12-08_vispec_rl_review/g2_raptor/raptor_config_live.json")))
    cfg = RaptorConfig(**{**RaptorConfig().to_dict(), **live})
    prompts, _ = rs.load_prompts()
    screen = [p for p in prompts if p.split in ("val", "unused")]
    tot = Counter()
    per_ds = {}
    for pr in screen:
        c = rollout_with_bounds(pr, cfg)
        tot.update(c)
        per_ds.setdefault(pr.ds, Counter()).update(c)
    def shares(c):
        r = c["rounds"]
        return {k: round(v / r, 4) for k, v in sorted(c.items()) if k != "rounds"} | {"rounds": r}
    out = {"pooled": shares(tot), "per_dataset": {ds: shares(c) for ds, c in per_ds.items()}}
    print(json.dumps(out, indent=1))
    with open(os.path.join(REPO, "results/2026-12-08_vispec_rl_review/g2_raptor/verify/bound_usage.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
