"""End-to-end CPU test of the motivation pipeline on a tiny random model.

The real stage code (sweep -> profile -> trace) drives the repository's own
specgenerate on CPU; the offline simulator must then reproduce every measured run
(accepted tokens per cycle, number of cycles, tokens), the oracle must be consistent
with the replay, and the report must build.

  CUDA_VISIBLE_DEVICES="" python tests/motivation/test_pipeline.py [--keep]
"""

import json
import os
import shutil
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tests.motivation.tiny import build_tiny_spec_model, greedy_reference, random_prompt  # noqa: E402
from vispec.motivation import headroom as H  # noqa: E402
from vispec.motivation import simulate as S  # noqa: E402
from vispec.motivation.cycle_profile import run_profile  # noqa: E402
from vispec.motivation.store import parse_config_key, read_jsonl  # noqa: E402
from vispec.motivation.sweep import BASELINE, run_sweep  # noqa: E402
from vispec.motivation.trace import run_trace  # noqa: E402

VOCAB = 24
DMAX = 6


class TinyPrompts:
    """Stand-in for data.PromptSet: random token prompts, no image tokens."""

    def __init__(self, name, n, seed):
        self.name, self.n, self.seed = name, n, seed

    def __len__(self):
        return self.n

    def sample_id(self, i):
        return f"{self.name}-{i}"

    def meta(self, i):
        return {"dataset": self.name, "sample_id": self.sample_id(i), "question": "", "image_size": [32, 24]}

    def image(self, i):
        from PIL import Image

        rng = np.random.default_rng(self.seed * 1000 + i)
        return Image.fromarray(rng.integers(0, 255, (24, 32, 3), dtype=np.uint8))

    def build_inputs(self, i, model_path, device="cpu"):
        return {"input_ids": random_prompt(self.seed * 1000 + i, 10 + i % 7, VOCAB)}


def make_args():
    return SimpleNamespace(
        base_model_path="tiny", depths="1-4", sizes="4,10,20,30", extra_configs="6x60", aa_repeats=1,
        no_baseline=False, temperature=0.0, max_new_tokens=40, warmup=1, seed=0,
        profile_passes=3, profile_depths="1-6", profile_sizes="4,10,20,30,60",
        dmax=DMAX, num_shards=1, shard=0,
    )


def run_dataset(root, name, seed, n_prompts=6, with_eos=False):
    model = build_tiny_spec_model(seed=seed, vocab_size=VOCAB)
    prompts = TinyPrompts(name, n_prompts, seed)
    args = make_args()
    if with_eos:
        # the tiny target never emits its EOS; declare a token of one greedy output to be
        # the EOS instead, so that some generations end early (inside or after a draft)
        greedy = greedy_reference(model, prompts.build_inputs(0, "tiny")["input_ids"], 16)
        model.tokenizer.eos_token_id = int(greedy[11])
    out_dir = os.path.join(root, name)
    os.makedirs(out_dir, exist_ok=True)
    run_sweep(model, prompts, args, out_dir)
    run_profile(model, prompts, args, out_dir)
    run_trace(model, prompts, args, out_dir)
    # every stage resumes: a second call must not add rows
    n_rows = len(read_jsonl(os.path.join(out_dir, "sweep.jsonl")))
    run_sweep(model, prompts, args, out_dir)
    run_profile(model, prompts, args, out_dir)
    run_trace(model, prompts, args, out_dir)
    assert len(read_jsonl(os.path.join(out_dir, "sweep.jsonl"))) == n_rows == n_prompts
    assert len(read_jsonl(os.path.join(out_dir, "cycles.jsonl"))) == n_prompts * args.profile_passes
    assert not hasattr(model.spec_layer, "rl_controller"), "a recorder stayed attached"
    assert "topK_genrate" not in model.spec_layer.__dict__, "the trace wrapper stayed installed"
    return out_dir, model


def check_sweep(out_dir):
    rows = read_jsonl(os.path.join(out_dir, "sweep.jsonl"))
    for row in rows:
        assert len(row["outputs"]) == 1, f"{row['sample_id']}: configurations disagree at temperature 0"
        assert set(row["order"]) == set(row["runs"])
        for key, run in row["runs"].items():
            assert run["wall"] > 0 and run["n_out"] > 0
            if key != BASELINE:
                assert len(run["accept"]) == run["cycles"]
                assert sum(run["accept"]) + run["cycles"] == run["new_token"]
    orders = {tuple(r["order"]) for r in rows}
    assert len(orders) > 1, "configurations were not shuffled per prompt"
    return rows


def check_profile(out_dir):
    rows = read_jsonl(os.path.join(out_dir, "cycles.jsonl"))
    seen = set()
    for row in rows:
        cyc = np.asarray(row["cycles"], dtype=float)
        assert cyc[0, 7] == 1 and not cyc[1:, 7].any(), "only the first cycle is flagged"
        assert cyc[:, 4].sum() >= row["n_out"] - 1e-9, "committed tokens are missing"
        assert (cyc[1:, 2] == cyc[:-1, 4]).all(), "prev_tokens must be the tokens of the previous cycle"
        assert (np.diff(cyc[:, 3]) == cyc[:-1, 4]).all(), "ctx_len must grow by the committed tokens"
        if row["mode"] == "fixed":
            assert (cyc[:, 0] == 3).all() and (cyc[:, 1] == 29).all()
        seen.update((int(a), int(b)) for a, b in cyc[:, :2])
        # prefix + verifications + every tree after the first = the generation
        parts = row["prefix"] + cyc[:, 6].sum() + cyc[1:, 5].sum() + row["last_draft"][3]
        assert 0.85 < parts / row["wall"] < 1.02, f"time parts do not add up: {parts / row['wall']:.3f}"
    assert len(seen) > 10, "random passes should cover many (depth, size) pairs"
    return rows


def check_simulator(out_dir, sweep_rows):
    """The offline replay must reproduce every measured run of the sweep."""
    traces = H.load_traces(out_dir)
    assert len(traces) == len(sweep_rows)
    by_id = {r["sample_id"]: r for r in sweep_rows}
    keys = [k for k in sweep_rows[0]["runs"] if k != BASELINE and "#" not in k]
    pairs = [parse_config_key(k)[:2] for k in keys]
    budgets = S.Budgets.from_pairs(pairs, traces[0].top_k)
    n_runs = 0
    for t in traces:
        row = by_id[t.sample_id]
        out = np.asarray(row["outputs"][0])
        m = min(len(out), len(t.greedy))
        assert np.array_equal(out[:m], t.greedy[:m]), f"{t.sample_id}: trace output differs from the sweep"
        acc = S.accept_table(t, budgets)
        for j, key in enumerate(keys):
            run = row["runs"][key]
            ro = S.rollout(t, acc, np.full(acc.shape[0], j))
            sim, meas = ro.accepted.tolist(), run["accept"]
            if t.eos_pos is not None:
                # a real run may also accept draft tokens that follow the EOS in its last
                # cycle; they are not part of the answer and the simulator does not count them
                assert sim[:-1] == meas[:-1] and sim[-1] <= meas[-1], f"{t.sample_id} {key}: {sim} != {meas}"
            else:
                assert sim == meas, f"{t.sample_id} {key}: simulated accepts {sim} != measured {meas}"
            assert ro.cycles == run["cycles"] and ro.n_out == run["n_out"]
            n_runs += 1
    return traces, budgets, n_runs


def check_oracle(traces, profile_rows):
    cost = H.fit_cost(profile_rows)
    assert cost.draft_w[1] > 0 and cost.verify_w[0] > 0, "cost model has implausible signs"
    budgets = S.Budgets.grid(range(1, DMAX + 1), [4, 10, 20, 30, 60], traces[0].top_k)
    final = float(cost.tree_part(budgets.depth, budgets.size).min())
    for t in traces:
        acc = S.accept_table(t, budgets)
        table, value = S.oracle(t, acc, budgets, cost)
        ro = S.rollout(t, acc, table)
        joint = S.rollout_time(t, ro, budgets, cost, 0.0, final)
        assert abs(joint - value) < 1e-9, "oracle value and its replay disagree"
        fixed = [S.rollout_time(t, S.rollout(t, acc, np.full(acc.shape[0], j)), budgets, cost, 0.0)
                 for j in range(len(budgets))]
        assert joint <= min(fixed) + 1e-12, "the oracle is slower than a fixed budget"
        depth3 = np.flatnonzero(budgets.depth == 3)
        _, restricted = S.oracle(t, acc, budgets, cost, depth3)
        assert restricted >= value - 1e-12, "a restricted oracle beats the joint oracle"
        rule = S.confidence_rule(t, budgets, 30, np.log(0.3), DMAX)
        ro_rule = S.rollout(t, acc, rule)
        assert S.rollout_time(t, ro_rule, budgets, cost, 0.0, final) >= value - 1e-12
        assert set(budgets.depth[rule]) <= set(range(1, DMAX + 1))
    return cost


def check_report(root):
    from vispec.motivation import report

    argv = sys.argv
    sys.argv = ["report", "--run-root", root, "--sim-depths", "1-6", "--sim-sizes", "4,10,20,30,60",
                "--action-depths", "1-4", "--action-sizes", "4,10,20,30", "--bootstrap", "200",
                "--permutations", "20"]
    try:
        report.main()
    finally:
        sys.argv = argv
    out = os.path.join(root, "report")
    with open(os.path.join(out, "results.json")) as f:
        res = json.load(f)
    for ds, sim in res["simulated"].items():
        v = sim["validation"]
        assert v["accept_sequence_match"] == 1.0 and v["cycle_count_match"] == 1.0, (ds, v)
        gains = {r["name"]: r["gain_vs_default_pct"] for r in sim["ladder"]}
        assert gains["per-cycle oracle, depth and size"] >= gains["best fixed budget per prompt (oracle)"] - 1e-9
        assert gains["per-cycle oracle, depth and size"] >= gains["per-cycle oracle, depth only (size 30)"] - 1e-9
    assert os.path.getsize(os.path.join(out, "summary.md")) > 500
    figs = sorted(os.listdir(os.path.join(out, "figures")))
    assert {"sweep_heatmap.png", "headroom_ladder.png", "simulator_check.png"} <= set(figs), figs
    return out, figs


def main():
    keep = "--keep" in sys.argv
    root = tempfile.mkdtemp(prefix="motivation_test_", dir=os.environ.get("MOTIVATION_TEST_DIR"))
    try:
        n_runs = 0
        for name, seed, eos in (("tiny_a", 0, False), ("tiny_b", 1, False), ("tiny_eos", 2, True)):
            out_dir, _ = run_dataset(root, name, seed, with_eos=eos)
            sweep_rows = check_sweep(out_dir)
            profile_rows = check_profile(out_dir)
            traces, _, n = check_simulator(out_dir, sweep_rows)
            check_oracle(traces, profile_rows)
            n_runs += n
            n_eos = sum(t.eos_pos is not None for t in traces)
            assert (n_eos > 0) == eos, f"{name}: expected EOS endings: {eos}, got {n_eos}"
            print(f"PASS {name}: {n} measured runs reproduced by the simulator "
                  f"({n_eos}/{len(traces)} prompts end with EOS)")
        out, figs = check_report(root)
        print(f"PASS report: {len(figs)} figures in {out}")
        print(f"ALL PASS ({n_runs} runs)")
    finally:
        if keep:
            print("kept", root)
        else:
            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
