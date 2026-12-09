"""Verifier scratch (CPU): checks on the main-run T=1 traces written so far."""
import json, os, sys
import numpy as np

G1 = "/ceph_data/jsh030809/SD-RL/results/2026-12-08_vispec_rl_review/g1_t1"
sys.path.insert(0, "/ceph_data/jsh030809/SD-RL")
sys.path.insert(0, G1)


def main():
    import sim_t1 as S
    from trace_t1 import prompt_seed
    from vispec.motivation.simulate import Budgets
    run = os.path.join(S.ROOT, "vispec_data/review_20261208/g1_t1/main")
    b = Budgets.from_pairs([(3, 30)], 8)
    for ds in S.DATASETS:
        trs = S.load_traces(run, ds)
        if not trs:
            continue
        idx = S.trace_index(run, ds)
        bad_seed = bad_roots = bad_align = 0
        n_child = 0
        real, exp = [], []
        acc_all = []
        lens = []
        for t in trs:
            sid = str(t.trace.sample_id)
            with np.load(t.path) as z:
                f = {k: z[k] for k in z.files}
            if int(f["seed"]) != prompt_seed(20261208, ds, sid, 0) or int(idx[sid]["seed"]) != int(f["seed"]):
                bad_seed += 1
            if float(f["temperature"]) != 1.0:
                bad_seed += 1
            n = len(f["out_tokens"])
            lens.append(n)
            if not np.array_equal(f["roots"][:-1], f["out_tokens"]):
                bad_roots += 1
            child_tok = f["node_tokens"][:, :8]
            cp = f["tgt_child_p"]
            nxt = f["tgt_next_p"]
            for p in range(n):
                y = f["roots"][p + 1]
                hit = np.flatnonzero(child_tok[p] == y)
                real.append(float(hit.size > 0))
                exp.append(float(cp[p].sum()))
                if hit.size:
                    n_child += 1
                    if abs(cp[p, hit[0]] - nxt[p]) > 1e-6 + 1e-3 * nxt[p]:
                        bad_align += 1
            sim = S.SimTrace(t, b, S.CostT1("base", S.FORMS["base"][0], np.zeros(4), S.FORMS["base"][1], np.zeros(3)), 0.0)
            ro, _ = sim.fixed(0)
            acc_all.append(ro.accepted)
        real, exp = np.array(real), np.array(exp)
        se = np.sqrt((exp * (1 - exp)).sum()) / len(exp)
        a = np.concatenate(acc_all)
        line = (f"{ds:12s} traces={len(trs)} splits={sorted(set(t.split for t in trs))} mean_len={np.mean(lens):.0f} "
                f"bad_seed={bad_seed} bad_roots={bad_roots} p_next/child misaligned={bad_align}/{n_child} | "
                f"level-1 realised {real.mean():.4f} vs expected {exp.mean():.4f} (z={(real.mean()-exp.mean())/se:+.2f}, n={len(real)}) | "
                f"sim3x30 zero-accept {100*(a==0).mean():.1f}% mean acc {a.mean():.3f} cycles={len(a)}")
        live_path = os.path.join(S.LIVE, ds, "s1_vispec_t1/test-temperature-1.0.jsonl")
        if os.path.exists(live_path):
            live = {}
            for l in open(live_path):
                r = json.loads(l)
                live[str(r["question_id"])] = np.asarray(r["choices"][0]["acceptance_length"])
            ids = [str(t.trace.sample_id) for t in trs if str(t.trace.sample_id) in live]
            la = np.concatenate([live[i] for i in ids]) if ids else np.zeros(0)
            line += (f" || live same {len(ids)} prompts: zero-accept {100*(la==0).mean():.1f}% mean {la.mean():.3f} cycles={len(la)}"
                     f"; live all-100: zero {100*(np.concatenate(list(live.values()))==0).mean():.1f}%")
        print(line, flush=True)


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
