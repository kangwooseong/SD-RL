"""Verifier scratch (CPU): per-prompt SQA T=1 trace vs live T=1 vs T=0 output lengths and acceptance."""
import json, os, sys
import numpy as np
G1 = "/ceph_data/jsh030809/SD-RL/results/2026-12-08_vispec_rl_review/g1_t1"
sys.path.insert(0, "/ceph_data/jsh030809/SD-RL")
sys.path.insert(0, G1)


def main():
    import sim_t1 as S
    from vispec.motivation.simulate import Budgets
    ds = sys.argv[1] if len(sys.argv) > 1 else "sqa"
    run = os.path.join(S.ROOT, "vispec_data/review_20261208/g1_t1/main")
    b = Budgets.from_pairs([(3, 30)], 8)
    zc = S.CostT1("base", S.FORMS["base"][0], np.zeros(4), S.FORMS["base"][1], np.zeros(3))
    live = {}
    for l in open(os.path.join(S.LIVE, ds, "s1_vispec_t1/test-temperature-1.0.jsonl")):
        r = json.loads(l)
        c = r["choices"][0]
        live[str(r["question_id"])] = (np.asarray(c["acceptance_length"]), c["new_tokens"][0], c["turns"][0])
    t0 = {str(t.trace.sample_id): t for t in S.load_traces(S.T0_RUN, ds)}
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("llava-hf/llava-v1.6-vicuna-7b-hf")
    for t in S.load_traces(run, ds):
        sid = str(t.trace.sample_id)
        ro, _ = S.SimTrace(t, b, zc, 0.0).fixed(0)
        a = ro.accepted
        la, lnt, ltxt = live.get(sid, (np.zeros(0), 0, ""))
        g0 = t0[sid].trace
        txt = tok.decode(t.trace.greedy[: t.trace.eos_pos if t.trace.eos_pos is not None else len(t.trace.greedy)])
        print(f"{sid:>6s} {t.split:5s} trace n_out={ro.n_out:4d} cyc={len(a):3d} zero={100*(a==0).mean():5.1f}% mean={a.mean():.2f} eos={'y' if t.trace.eos_pos is not None else 'n'} "
              f"| live new={lnt:4d} cyc={len(la):3d} zero={100*(la==0).mean() if len(la) else float('nan'):5.1f}% mean={la.mean() if len(la) else float('nan'):.2f} "
              f"| T0 len={len(g0.greedy):4d} | trace: {txt[:70]!r} | live: {ltxt[:50]!r}")


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
