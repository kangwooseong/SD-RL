"""CPU checks of the G1 smoke traces (run after the smoke GPU jobs).

  1. every npz has the T = 1 fields; roots[:-1] == out_tokens; seeds are the documented hash;
     no NaN in the target summaries except the last (never verified) tree
  2. same base seed in a second process (--rep) -> identical sampled tokens; another base seed
     (--other) -> different tokens (sampling is active)
  3. leaves_table agrees with ViSpec's own selection code (cnets_ours.topK_genrate lines
     1205-1253 re-run on CPU) for every depth 1-6 x total_token 10-60 at sampled positions;
     disagreements are counted together with score ties
  4. token statistics of the sampled outputs vs the greedy T = 0 traces of the same prompts

Usage: smoke_checks.py <smoke run dir> [--rep <dir>] [--other <dir>]
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import sim_t1 as S  # noqa: E402
from trace_t1 import prompt_seed  # noqa: E402


def vispec_leaves(scores, parents, top_k, d, total_token):
    """Selection part of cnets_ours.topK_genrate, verbatim logic, on one recorded tree."""
    n = top_k + d * top_k * top_k
    scores_list = torch.tensor(scores[:n])
    total_tokens = min(total_token - 1, n)
    top_scores_index = torch.sort(torch.topk(scores_list, total_tokens, dim=-1).indices).values
    draft_parents = torch.tensor(parents[:n].astype(np.int64))[top_scores_index]
    mask_index = torch.searchsorted(top_scores_index, draft_parents - 1, right=False)
    mask_index[draft_parents == 0] = -1
    mask_index = mask_index + 1
    return total_tokens - (len(torch.unique(mask_index).tolist()) - 1), bool(
        torch.unique(scores_list).numel() < scores_list.numel())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--rep", default="")
    p.add_argument("--other", default="")
    args = p.parse_args()
    ok = True
    report = []
    for ds in S.DATASETS:
        idx = S.trace_index(args.run, ds)
        if not idx:
            continue
        traces = S.load_traces(args.run, ds)
        t0 = {str(t.trace.sample_id): t for t in S.load_traces(S.T0_RUN, ds)}
        for t1 in traces:
            sid = str(t1.trace.sample_id)
            row = idx[sid]
            with np.load(t1.path) as z:
                f = {k: z[k] for k in z.files}
            need = ("seed", "base_seed", "seed_index", "temperature", "tgt_child_p", "tgt_entropy", "tgt_top1_p", "tgt_next_p")
            miss = [k for k in need if k not in f]
            seed_ok = int(f["seed"]) == prompt_seed(int(f["base_seed"]), ds, sid, int(f["seed_index"])) == int(row["seed"])
            roots_ok = np.array_equal(f["roots"][:-1], f["out_tokens"])
            n_tok = len(f["out_tokens"])
            nan_ok = (np.isfinite(f["tgt_child_p"][:n_tok]).all() and np.isfinite(f["tgt_next_p"][:n_tok]).all()
                      and np.isnan(f["tgt_child_p"][n_tok:]).all())
            nextp = f["tgt_next_p"][:n_tok]
            g0 = t0.get(sid)
            same0 = None if g0 is None else int(np.argmax(np.r_[g0.trace.greedy[: min(len(g0.trace.greedy), n_tok)]
                                                               != f["out_tokens"][: min(len(g0.trace.greedy), n_tok)], True]))
            line = (f"{ds:12s} {t1.split:6s} id={sid:>6s} seed={int(f['seed'])} T={float(f['temperature'])} "
                    f"tokens={n_tok} eos={'yes' if t1.trace.eos_pos is not None else 'no'} fields={'ok' if not miss else miss} "
                    f"seed_ok={seed_ok} roots_ok={roots_ok} tgt_ok={bool(nan_ok)} mean p(sampled)={nextp.mean():.3f} "
                    f"mean entropy={np.nanmean(f['tgt_entropy']):.3f} first divergence from greedy at {same0}")
            report.append(line)
            ok &= (not miss) and seed_ok and roots_ok and bool(nan_ok)
            # leaves vs ViSpec code
            S.attach_leaves(t1, list(range(1, 7)), list(range(10, 61, 10)))
            rng = np.random.default_rng(0)
            agree = tot = tie_dis = 0
            for pp in rng.choice(f["node_scores"].shape[0], size=min(10, f["node_scores"].shape[0]), replace=False):
                for di, d in enumerate(range(1, 7)):
                    for si, n in enumerate(range(10, 61, 10)):
                        ref, tie = vispec_leaves(f["node_scores"][pp], f["node_parent"][pp], 8, d, n)
                        tot += 1
                        good = ref == t1.leaves[pp, di, si]
                        agree += good
                        tie_dis += (not good) and tie
            report.append(f"    leaves vs ViSpec selection: {agree}/{tot} agree; {tie_dis} of the "
                          f"{tot - agree} disagreements are trees with tied scores")
    for label, other, expect_same in (("rep", args.rep, True), ("other", args.other, False)):
        if not other:
            continue
        for ds in S.DATASETS:
            a, b = S.trace_index(args.run, ds), S.trace_index(other, ds)
            for sid in sorted(set(a) & set(b)):
                za = np.load(os.path.join(args.run, ds, "trace", a[sid]["file"]))
                zb = np.load(os.path.join(other, ds, "trace", b[sid]["file"]))
                same = np.array_equal(za["out_tokens"], zb["out_tokens"])
                ka, kb = za["out_tokens"], zb["out_tokens"]
                m = min(len(ka), len(kb))
                first = int(np.argmax(np.r_[ka[:m] != kb[:m], True]))
                report.append(f"{label}: {ds} {sid} seeds {int(za['seed'])}/{int(zb['seed'])} identical={same} "
                              f"(lengths {len(ka)}/{len(kb)}, first difference at {first})")
                ok &= same == expect_same
    print("\n".join(report))
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
