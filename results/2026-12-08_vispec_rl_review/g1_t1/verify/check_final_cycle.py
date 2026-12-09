"""Verifier scratch (CPU): how much of the sim-vs-live zero-accept gap comes from the final cycle
(sim: a cycle rooted at EOS gets 0 accepted because the trace has no post-EOS continuation)."""
import json, os, sys
import numpy as np
G1 = "/ceph_data/jsh030809/SD-RL/results/2026-12-08_vispec_rl_review/g1_t1"
sys.path.insert(0, "/ceph_data/jsh030809/SD-RL")
sys.path.insert(0, G1)


def boot(sim, live, ids, fn, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    ids = np.asarray(ids)
    v = []
    for _ in range(n):
        pk = ids[rng.integers(0, len(ids), len(ids))]
        v.append(fn(sim, pk) - fn(live, pk))
    return np.percentile(v, [2.5, 97.5])


def main():
    import sim_t1 as S
    from vispec.motivation.simulate import Budgets
    b = Budgets.from_pairs([(3, 30)], 8)
    zc = S.CostT1("base", S.FORMS["base"][0], np.zeros(4), S.FORMS["base"][1], np.zeros(3))
    for run_name, run, cond, fname in (("T1 main", os.path.join(S.ROOT, "vispec_data/review_20261208/g1_t1/main"), "s1_vispec_t1", "test-temperature-1.0.jsonl"),
                                       ("T0", S.T0_RUN, "s0_vispec_r1", "test-temperature-0.0.jsonl")):
        for ds in ("coco_caption", "sqa", "textvqa"):
            live = {}
            for l in open(os.path.join(S.LIVE, ds, cond, fname)):
                r = json.loads(l)
                live[str(r["question_id"])] = np.asarray(r["choices"][0]["acceptance_length"])
            sim = {}
            eos_root_final = 0
            for t in S.load_traces(run, ds):
                ro, _ = S.SimTrace(t, b, zc, 0.0).fixed(0)
                sim[str(t.trace.sample_id)] = ro.accepted
                if t.trace.eos_pos is not None and ro.positions[-1] == t.trace.eos_pos:
                    eos_root_final += 1
            ids = sorted(set(sim) & set(live))
            z_all = lambda R, I: float(np.mean(np.concatenate([R[i] for i in I]) == 0))
            z_nofinal = lambda R, I: float(np.mean(np.concatenate([R[i][:-1] for i in I if len(R[i]) > 1]) == 0))
            m_nofinal = lambda R, I: float(np.mean(np.concatenate([R[i][:-1] for i in I if len(R[i]) > 1])))
            lastz_sim = np.mean([sim[i][-1] == 0 for i in ids])
            lastz_live = np.mean([live[i][-1] == 0 for i in ids])
            print(f"{run_name:7s} {ds:12s} n={len(ids):3d} final cycle rooted at EOS in sim: {eos_root_final} | "
                  f"zero-accept all: sim {100*z_all(sim, ids):.1f}% live {100*z_all(live, ids):.1f}% CI {np.round(100*boot(sim, live, ids, z_all),1)} | "
                  f"excl. final cycle: sim {100*z_nofinal(sim, ids):.1f}% live {100*z_nofinal(live, ids):.1f}% CI {np.round(100*boot(sim, live, ids, z_nofinal),1)} "
                  f"mean acc sim {m_nofinal(sim, ids):.3f} live {m_nofinal(live, ids):.3f} | final-cycle zero share sim {lastz_sim:.2f} live {lastz_live:.2f}", flush=True)


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
