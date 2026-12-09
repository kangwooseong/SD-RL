"""T13: EOS bookkeeping of the registered root-token rule (PREREG v2 section 2.3). On live T=0 runs of
the tiny model whose output contains EOS (forced by pointing eos_token_id at a token of the greedy
output), including a case where EOS is the bonus token and a case where it is an accepted draft token,
the root-token-rule (accepted, cycles) equals simulate.rollout on the replayed trace exactly, and the
same-cycle-bonus cut differs on the bonus case. A second test re-derives A0's registered live/replay
numbers on the motivation sweep when that data is present (critique_checks.json, eos_live).

Run from the repository root (CPU, about a minute):
    CUDA_VISIBLE_DEVICES="" .venv/bin/python tests/drafter_rl/test_t13_eos.py
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import glob  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from tests.drafter_rl import common  # noqa: E402
from tests.motivation import tiny  # noqa: E402
from vispec.drafter_rl import eval_tau, features, replay  # noqa: E402
from vispec.motivation import simulate as sim  # noqa: E402

MAX_NEW = 40
DMAX = 8
BUDGET = (3, 30)


def _rollout(model, prompt, tokens, eos):
    """Replay the drafter on the EOS-cut trajectory and roll out 3x30 (the registered endpoint path)."""
    layer, head = model.spec_layer, model.base_model.lm_head
    sample = features.teacher_forced(model, {"input_ids": prompt}, tokens, store_dtype=torch.float32)
    cap = replay.sequential_capture(layer, head, sample, DMAX)
    z = replay.trace_arrays(cap, sample, eos, MAX_NEW, layer.top_k, DMAX)
    tr = sim.make_trace("x", z["out_tokens"], z["roots"], z["node_tokens"], z["node_scores"], z["node_parent"],
                        int(z["prompt_len"]), 0, layer.top_k, DMAX, eos, MAX_NEW)
    bud = sim.Budgets.from_pairs([BUDGET], layer.top_k)
    acc = sim.accept_table(tr, bud)
    ro = sim.rollout(tr, acc, np.zeros(tr.n_trees, np.int64))
    return int(ro.accepted.sum()), int(ro.cycles), int(ro.n_out), tr


def test_root_token_rule_equals_rollout():
    model = common.tiny_model(0)
    saved = model.tokenizer.eos_token_id
    found = {"bonus": 0, "draft": 0, "prefill": 0, "bonus_naive_differs": 0}
    checked = 0
    pooled_rule, pooled_naive = [0, 0], [0, 0]
    try:
        for seed in range(6):
            prompt = tiny.random_prompt(seed, 16, model.vocab_size, saved)
            out, _, _ = tiny.run_spec(model, prompt, MAX_NEW, *BUDGET)
            firsts = [k for k in range(len(out)) if out.index(out[k]) == k]
            for k in firsts:
                eos = out[k]
                model.tokenizer.eos_token_id = eos
                live_tokens, accept, cycles = tiny.run_spec(model, prompt, MAX_NEW, *BUDGET)
                assert live_tokens[: k + 1] == out[: k + 1] and eos in live_tokens
                acc, cyc, last, zero = eval_tau.root_token_rule(live_tokens, accept, eos)
                assert cyc == len(accept) == cycles, "the rule counts every live cycle up to the EOS stop"
                r_acc, r_cyc, r_n_out, tr = _rollout(model, prompt, out[: k + 1], eos)
                assert (acc, cyc) == (r_acc, r_cyc), f"seed {seed} eos@{k}: rule {(acc, cyc)} != rollout {(r_acc, r_cyc)}"
                assert r_n_out == k + 1 and tr.eos_pos == k
                naive = eval_tau.same_cycle_bonus_cut(live_tokens, accept, eos)
                stop = eval_tau.bonus_stop_cut(live_tokens, accept, eos)
                if zero:
                    case = "prefill" if k == 0 else "bonus"
                    assert last == 0 and tr.eos_pos is not None
                    # the zero-accept cycle rooted at EOS is the live cycle whose accept list entry is the last one;
                    # the same-cycle-bonus cut counts one of its post-EOS drafts, so it differs whenever it accepted any
                    # (when EOS is o_0 from prefill there is no cycle whose bonus is EOS: the first cycle is the zero cycle)
                    assert stop == ((acc, cyc) if case == "prefill" else (acc, cyc - 1)), "dropping the zero cycle must remove exactly one cycle"
                    if accept[-1] >= 1:
                        assert naive == (acc + 1, cyc), (naive, acc, cyc)
                        found["bonus_naive_differs"] += 1
                    else:
                        assert naive == (acc, cyc)
                    pooled_rule[0] += acc
                    pooled_rule[1] += cyc
                    pooled_naive[0] += naive[0]
                    pooled_naive[1] += naive[1]
                else:
                    case = "draft"
                    assert last >= 1
                found[case] += 1
                checked += 1
    finally:
        model.tokenizer.eos_token_id = saved
    assert found["bonus"] >= 1 and found["draft"] >= 1 and found["bonus_naive_differs"] >= 1, found
    assert pooled_naive[0] > pooled_rule[0] and pooled_naive[1] == pooled_rule[1], "the same-cycle-bonus cut must over-count accepted tokens on the bonus cases"
    # no EOS: nothing is cut, every cycle and accept counts
    prompt = tiny.random_prompt(7, 16, model.vocab_size, saved)
    out, accept, cycles = tiny.run_spec(model, prompt, MAX_NEW, *BUDGET)
    acc, cyc, last, zero = eval_tau.root_token_rule(out, accept, saved)
    assert (acc, cyc, last, zero) == (sum(accept), cycles, accept[-1], False)
    print(f"  {checked} live EOS runs: rule == rollout exactly; cases bonus {found['bonus']} (same-cycle cut differs on "
          f"{found['bonus_naive_differs']}, pooled accepted {pooled_naive[0]} vs {pooled_rule[0]} over {pooled_rule[1]} cycles), "
          f"accepted draft {found['draft']}, EOS from prefill {found['prefill']}; the zero-cycle drop differs on every bonus case")


def test_a0_motivation_sweep_reference():
    """A0's registered live/replay numbers (critique_checks.json -> eos_live) from the motivation data."""
    root = os.path.join(common.REPO_ROOT, "vispec_data", "motivation", "main")
    ref_path = os.path.join(common.REPO_ROOT, "vispec_data", "drafter_rl", "design", "critique_checks.json")
    if not os.path.isdir(os.path.join(root, "sqa", "trace")) or not os.path.exists(ref_path):
        print("  motivation data absent: skipped")
        return
    ref = json.load(open(ref_path))["eos_live"]
    for name in ("sqa", "coco_caption"):
        traces = {b.sample_id: b for b in eval_tau.load_replay_dir(os.path.join(root, name))}
        rows = eval_tau.read_live_rows(os.path.join(root, name, "sweep.jsonl"))
        bud = sim.Budgets.from_pairs([BUDGET], 8)
        A = C = la = lc = same = 0
        for sid, b in traces.items():
            acc = sim.accept_table(b.trace, bud)
            ro = sim.rollout(b.trace, acc, np.zeros(b.trace.n_trees, np.int64))
            A += int(ro.accepted.sum())
            C += int(ro.cycles)
            run = rows[sid]["3x30"]
            a1, c1, _, _ = eval_tau.root_token_rule(run["tokens"], run["accept"], 2)
            la += a1
            lc += c1
            g = [int(t) for t in b.trace.greedy]
            toks = run["tokens"]
            st = toks[: len(g)] == g[: len(toks)] and len(toks) >= min(len(g), 513)
            same += st and (a1, c1) == (int(ro.accepted.sum()), int(ro.cycles))
        r = ref[name]["d3_n30"]
        assert abs(A / C - r["replay_tau"]) < 1e-6 and abs(la / lc - r["live_tau_cut"]) < 1e-6, (name, A / C, la / lc, r)
        assert same == r["same_trajectory_prompts_with_same_cycles_and_accepted"], (name, same)
        print(f"  {name}: replay tau {A / C:.4f}, live tau (root-token rule) {la / lc:.4f}, {same} prompts with identical (accepted, cycles): registered values reproduced")


TESTS = [
    ("T13.root_token_rule_equals_rollout", test_root_token_rule_equals_rollout),
    ("T13.a0_motivation_sweep_reference", test_a0_motivation_sweep_reference),
]

if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(common.run_tests(TESTS, sys.argv[1:]))
