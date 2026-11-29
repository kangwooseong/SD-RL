"""CPU checks of the repository's speculative decoding code on the tiny model of tiny.py.

Everything below runs the real SpecModel.specgenerate / Model.topK_genrate / utils.* code.

Run all tests (about one minute, CPU only), from the repository root:
    CUDA_VISIBLE_DEVICES="" .venv/bin/python -m tests.motivation.test_tiny_spec
Run some of them (substring match on the function name):
    CUDA_VISIBLE_DEVICES="" .venv/bin/python -m tests.motivation.test_tiny_spec test_D test_E
"""

import os

# CPU-only by construction; hide the GPUs even if the caller forgot the variable.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import collections  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

import torch  # noqa: E402

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tests.motivation import tiny  # noqa: E402

DEPTHS = (1, 2, 3, 4, 5, 6)
TOTAL_TOKENS = (4, 10, 20, 30, 60)
DMAX = max(DEPTHS)
MAX_NEW = 40
MODEL_SEEDS = (0, 1)
PROMPTS = ((0, 16), (1, 5), (2, 33))  # (prompt seed, prompt length)

_models = {}
_plain_runs = {}


def _model(seed=0):
    """Shared model per seed, back at ViSpec's default budget, nothing attached or patched."""
    tiny.limit_threads()
    if seed not in _models:
        _models[seed] = tiny.build_tiny_spec_model(seed=seed)
    model = _models[seed]
    layer = model.spec_layer
    assert getattr(layer, "rl_controller", None) is None and "topK_genrate" not in layer.__dict__
    tiny.set_budget(model, 3, 30)
    return model


def _prompt(model, prompt_seed, prompt_len):
    return tiny.random_prompt(prompt_seed, prompt_len, model.vocab_size)


def _plain(seed, prompt_seed, prompt_len, depth, total_token):
    """Memoised plain ViSpec run on the shared model: (tokens, accept_lengths, n_cycles)."""
    key = (seed, prompt_seed, prompt_len, depth, total_token)
    if key not in _plain_runs:
        model = _model(seed)
        _plain_runs[key] = tiny.run_spec(model, _prompt(model, prompt_seed, prompt_len), MAX_NEW, depth, total_token)
    return _plain_runs[key]


def _check_run(tokens, accept, n_cycles, reference, depth, total_token, max_new=MAX_NEW, where=""):
    """Invariants of one specgenerate run that did not hit EOS."""
    assert tokens == reference[: len(tokens)], f"{where}: output differs from greedy decoding"
    assert n_cycles == len(accept) and len(tokens) == sum(accept) + len(accept), where
    # a tree has depth + 1 levels below the root and total_token - 1 draft nodes
    assert all(0 <= a <= min(depth + 1, total_token - 1) for a in accept), f"{where}: {accept}"
    # the loop stops after the first cycle that leaves more than max_new tokens
    assert max_new < len(tokens) <= max_new + depth + 2, f"{where}: {len(tokens)} tokens"
    assert len(tokens) - (accept[-1] + 1) <= max_new, where


def _histogram(values):
    counts = collections.Counter(values)
    total = sum(counts.values())
    return " ".join(f"{k}:{counts[k] / total:.2f}" for k in sorted(counts))


# --------------------------------------------------------------------------- A
def test_A_lossless_grid():
    """specgenerate == greedy decoding for every (depth, total_token), seed and prompt."""
    n_runs, min_margin = 0, float("inf")
    default_budget = []
    for seed in MODEL_SEEDS:
        model = _model(seed)
        for prompt_seed, prompt_len in PROMPTS:
            prompt = _prompt(model, prompt_seed, prompt_len)
            n_ref = MAX_NEW + DMAX + 2
            reference, margins = tiny.greedy_reference(model, prompt, n_ref, return_margins=True)
            assert reference == tiny.greedy_reference(model, prompt, n_ref, impl="kv_full")
            assert model.tokenizer.eos_token_id not in reference
            min_margin = min(min_margin, min(margins))
            for depth in DEPTHS:
                for total_token in TOTAL_TOKENS:
                    tokens, accept, n_cycles = _plain(seed, prompt_seed, prompt_len, depth, total_token)
                    where = f"seed={seed} prompt={prompt_seed} depth={depth} total_token={total_token}"
                    _check_run(tokens, accept, n_cycles, reference, depth, total_token, where=where)
                    n_runs += 1
                    if (depth, total_token) == (3, 30):
                        default_budget += accept
    share1 = sum(a >= 1 for a in default_budget) / len(default_budget)
    share3 = sum(a >= 3 for a in default_budget) / len(default_budget)
    print(f"  {n_runs} runs lossless; smallest top-1/top-2 logit margin of the references: {min_margin:.4f}")
    print(f"  accept lengths at (depth 3, total_token 30): {_histogram(default_budget)}  "
          f"(>=1: {share1:.2f}, >=3: {share3:.2f}, {len(default_budget)} cycles)")
    assert share1 > 0.5 and share3 > 0.05, "the tiny draft should be clearly better than chance"


def test_A2_eos_stop():
    """EOS ends the generation in the cycle that commits it; later tokens of that cycle are kept."""
    n_runs = n_after_eos = 0
    for seed in MODEL_SEEDS:
        model = _model(seed)
        saved = model.tokenizer.eos_token_id
        for prompt_seed, prompt_len in PROMPTS:
            prompt = _prompt(model, prompt_seed, prompt_len)
            reference = tiny.greedy_reference(model, prompt, MAX_NEW + DMAX + 2)
            # stand-in EOS: the token of the greedy output whose first occurrence is latest
            first = max(i for i in range(MAX_NEW - 2) if reference.index(reference[i]) == i)
            try:
                model.tokenizer.eos_token_id = reference[first]
                assert tiny.greedy_reference(model, prompt, MAX_NEW, stop_at_eos=True) == reference[: first + 1]
                for depth, total_token in ((1, 4), (3, 30), (6, 60)):
                    tokens, accept, _ = tiny.run_spec(model, prompt, MAX_NEW, depth, total_token)
                    assert tokens == reference[: len(tokens)]
                    assert tokens.index(reference[first]) == first
                    assert len(tokens) - (accept[-1] + 1) <= first  # the last cycle committed the EOS
                    n_runs += 1
                    n_after_eos += len(tokens) > first + 1
            finally:
                model.tokenizer.eos_token_id = saved
    print(f"  {n_runs} runs stopped in the EOS cycle; {n_after_eos} of them committed tokens after the EOS")


# --------------------------------------------------------------------------- B
def test_B_runtime_switching():
    """Switching spec_layer.depth / total_tokens between calls == a freshly built model."""
    schedule = [(3, 30), (6, 60), (1, 4), (5, 20), (2, 10), (3, 30), (6, 4), (1, 60), (4, 30)]
    shared = tiny.build_tiny_spec_model(seed=0)
    seen = {}
    for i, (depth, total_token) in enumerate(schedule):
        prompt_seed, prompt_len = PROMPTS[i % len(PROMPTS)]
        prompt = _prompt(shared, prompt_seed, prompt_len)
        shared.spec_layer.depth = depth
        shared.spec_layer.total_tokens = total_token - 1
        got = tiny.run_spec(shared, prompt, MAX_NEW)
        fresh = tiny.build_tiny_spec_model(seed=0, depth=depth, total_token=total_token)
        assert (fresh.spec_layer.depth, fresh.spec_layer.total_tokens) == (depth, total_token - 1)
        want = tiny.run_spec(fresh, prompt, MAX_NEW)
        assert got == want, f"call {i}: depth={depth} total_token={total_token}"
        seen[(prompt_seed, depth, total_token)] = got
    # the history of earlier calls does not matter either: replay the schedule backwards
    for (prompt_seed, depth, total_token), want in reversed(list(seen.items())):
        prompt_len = dict(PROMPTS)[prompt_seed]
        got = tiny.run_spec(shared, _prompt(shared, prompt_seed, prompt_len), MAX_NEW, depth, total_token)
        assert got == want
    print(f"  {len(schedule)} switches on one instance match fresh models (tokens and accept lengths)")


# --------------------------------------------------------------------------- C
def _controller(model):
    from vispec.rl.controller import DraftController, RLConfig

    return DraftController(RLConfig(top_k=model.spec_layer.top_k, hidden_size=model.hidden_size), "cpu")


def _check_cycle_log(rows, accept, prompt_len, top_k):
    """cycle_log rows are (levels, size, prev_tokens, ctx, n_tokens, t_draft, t_verify), one per
    cycle except the first one of a generation."""
    assert len(rows) == len(accept) - 1
    for i, (levels, size, prev_tokens, ctx, n_tokens, t_draft, t_verify) in enumerate(rows, start=1):
        assert n_tokens == accept[i] + 1 and prev_tokens == accept[i - 1] + 1
        assert ctx == prompt_len + sum(a + 1 for a in accept[:i])
        assert size <= top_k + levels * top_k**2 and accept[i] <= min(levels + 1, size)
        assert t_draft > 0 and t_verify > 0


def test_C_controller_fixed_is_noop():
    """DraftController attached with its default ("fixed", "fixed") modes changes nothing."""
    model = _model(0)
    layer = model.spec_layer
    cases = [(ps, pl, d, n) for ps, pl in PROMPTS[:2] for d, n in ((3, 30), (1, 4), (6, 60), (5, 20))]
    plain = {case: _plain(0, *case) for case in cases}
    ctrl = _controller(model)
    assert (ctrl.depth_mode, ctrl.size_mode, ctrl.measure) == ("fixed", "fixed", False)
    ctrl.attach(layer)
    try:
        for ps, pl, depth, total_token in cases:
            got = tiny.run_spec(model, _prompt(model, ps, pl), MAX_NEW, depth, total_token)
            assert got == plain[(ps, pl, depth, total_token)], (ps, depth, total_token)
        ctrl.measure, ctrl.log_cycles = True, True  # timing on: still the same tokens
        for ps, pl, depth, total_token in cases:
            ctrl.cycle_log = []
            tokens, accept, n_cycles = tiny.run_spec(model, _prompt(model, ps, pl), MAX_NEW, depth, total_token)
            assert (tokens, accept, n_cycles) == plain[(ps, pl, depth, total_token)]
            _check_cycle_log(ctrl.cycle_log, accept, pl, layer.top_k)
            size = min(total_token - 1, layer.top_k + depth * layer.top_k**2)
            assert all(row[0] == depth and row[1] == size for row in ctrl.cycle_log)
        summary = ctrl.summary()
        assert summary["cycles"] > 0 and summary["tokens_per_sec"] > 0
    finally:
        del layer.rl_controller
    print(f"  {len(cases)} cases identical with the controller attached (also with measure/log_cycles)")
    print(f"  summary(): {json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in summary.items()})}")


def test_C2_controller_random_modes():
    """depth_mode / size_mode "random" with measure and log_cycles, as train_ppo.calibrate uses them."""
    model = _model(0)
    layer = model.spec_layer
    ctrl = _controller(model)
    ctrl.attach(layer)
    random.seed(1234)  # the controller draws from the global `random`
    rows_all = []
    try:
        ctrl.set_modes(depth_mode="random", size_mode="random")
        ctrl.measure, ctrl.log_cycles = True, True
        for calib_policy_cost in (False, True):  # True also evaluates the (untrained) policy nets
            ctrl.calib_policy_cost = calib_policy_cost
            for prompt_seed, prompt_len in PROMPTS:
                prompt = _prompt(model, prompt_seed, prompt_len)
                reference = tiny.greedy_reference(model, prompt, MAX_NEW + ctrl.cfg.max_depth + 2)
                ctrl.cycle_log = []
                tokens, accept, _ = tiny.run_spec(model, prompt, MAX_NEW)
                assert tokens == reference[: len(tokens)]
                _check_cycle_log(ctrl.cycle_log, accept, prompt_len, layer.top_k)
                for levels, size, *_ in ctrl.cycle_log:
                    assert ctrl.cfg.min_depth <= levels <= ctrl.cfg.max_depth
                    assert size in {c - 1 for c in ctrl.cfg.size_choices}
                rows_all += ctrl.cycle_log
        fit = ctrl.cost.fit(rows_all)  # CostModel.fit on the logged cycles
        summary = ctrl.summary()
    finally:
        del layer.rl_controller
    budgets = {(row[0], row[1]) for row in rows_all}
    assert len(budgets) > 6, "random mode should spread over (depth, size)"
    print(f"  {len(rows_all)} logged cycles, {len(budgets)} distinct (levels, size); first rows "
          "(levels, size, prev_tokens, ctx, n_tokens, t_draft, t_verify):")
    for row in rows_all[:4]:
        print("   ", tuple(round(v, 5) if isinstance(v, float) else v for v in row))
    print(f"  CostModel.fit: {json.dumps({k: round(v, 3) for k, v in fit.items()})}")
    print(f"  summary(): {json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in summary.items()})}")


# --------------------------------------------------------------------------- D
def test_D_root_only_tree():
    """A root-only tree from a patched topK_genrate: one target token per cycle, exact greedy output."""
    n_runs = 0
    for seed in MODEL_SEEDS:
        model = _model(seed)
        layer = model.spec_layer
        for prompt_seed, prompt_len in PROMPTS:
            prompt = _prompt(model, prompt_seed, prompt_len)
            reference = tiny.greedy_reference(model, prompt, MAX_NEW + 1)
            for depth, total_token in ((3, 30), (6, 60), (1, 4)):
                for inference_mode in (True, False):
                    built = []
                    tiny.set_budget(model, depth, total_token)
                    with tiny.root_only_trees(model, on_tree=lambda *tree: built.append(tree[0].shape[1])):
                        tokens, accept, n_cycles = tiny.run_spec(model, prompt, MAX_NEW, inference_mode=inference_mode)
                    assert "topK_genrate" not in layer.__dict__
                    assert accept == [0] * (MAX_NEW + 1) and n_cycles == MAX_NEW + 1
                    assert tokens == reference
                    # one real tree per cycle plus the first one; each had the configured size
                    assert built == [min(total_token, 1 + layer.top_k + depth * layer.top_k**2)] * (MAX_NEW + 2)
                    n_runs += 1
            # with the patch gone the model drafts as before
            assert tiny.run_spec(model, prompt, MAX_NEW, 3, 30) == _plain(seed, prompt_seed, prompt_len, 3, 30)

    # other spellings of the root-only tree that work as well
    model = _model(0)
    layer = model.spec_layer
    prompt = _prompt(model, *PROMPTS[0])
    reference = tiny.greedy_reference(model, prompt, MAX_NEW + 1)
    original = layer.topK_genrate
    variants = {
        "bool tree_mask": lambda out: (out[0][:, :1], torch.zeros(1, 1, dtype=torch.long),
                                       torch.ones(1, 1, 1, 1, dtype=torch.bool), out[3][:1]),
        "fresh position ids": lambda out: (out[0][:, :1], torch.zeros(1, 1, dtype=torch.long),
                                           torch.ones(1, 1, 1, 1), torch.zeros(1, dtype=torch.long)),
        "sliced real tree": lambda out: (out[0][:, :1], out[1][:1, :1], out[2][:, :, :1, :1], out[3][:1]),
    }
    for name, shrink in variants.items():
        layer.topK_genrate = lambda *args, _shrink=shrink, **kwargs: _shrink(original(*args, **kwargs))
        try:
            tokens, accept, _ = tiny.run_spec(model, prompt, MAX_NEW)
        finally:
            del layer.topK_genrate
        assert tokens == reference and not any(accept), name
    print(f"  {n_runs} root-only runs: {MAX_NEW + 1} cycles, all accept lengths 0, exact greedy output; "
          f"variants that also work: {', '.join(variants)}")


# --------------------------------------------------------------------------- E
class _Tap(torch.nn.Module):
    """Wraps spec_layer.logsoftmax and keeps every output (the draft's next-token log-probs)."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.calls = []

    def forward(self, x):
        y = self.inner(x)
        self.calls.append(y.detach().clone())
        return y


def _formula_parents(scores, top_k, levels):
    """Parents as topK_genrate computes them (cnets_ours.py:1147-1151 and 1194), recomputed
    from the flattened scores: node index (0 = root, k >= 1 = candidate k - 1) per candidate."""
    table = [0]
    frontier = torch.arange(top_k)  # positions of the expanded nodes inside the previous block
    for i in range(levels):
        bias = 1 + top_k**2 * max(0, i - 1) + (top_k if i > 0 else 0)
        table += (frontier + bias).tolist()
        block = scores[top_k + i * top_k**2 : top_k + (i + 1) * top_k**2]
        frontier = torch.topk(block, top_k, dim=-1).indices
    return torch.tensor([table[c // top_k] for c in range(scores.shape[0])])


def test_E_full_tree_capture():
    """loop_depth -> dmax and choose_size -> all candidates: layout and parents of the full tree."""
    model = _model(0)
    layer = model.spec_layer
    top_k, vocab = layer.top_k, model.vocab_size
    n_cand = top_k + DMAX * top_k**2
    hooks = tiny.FullTreeHooks(top_k, DMAX, keep_dists=True)
    tap = _Tap(layer.logsoftmax)
    checked = []

    def on_tree(draft_tokens, retrieve_indices, tree_mask, tree_position_ids):
        scores, dists, calls = hooks.scores, hooks.dists, tap.calls[:]
        tap.calls.clear()
        # sizes: every candidate is in the tree, root first
        assert hooks.levels == DMAX and scores.shape == (n_cand,)
        assert draft_tokens.shape == (1, n_cand + 1) and tree_mask.shape == (1, 1, n_cand + 1, n_cand + 1)
        assert tree_position_ids.shape == (n_cand + 1,)
        tokens = draft_tokens[0, 1:]
        # flattened order: [top_k children of the root] + one [top_k * top_k] block per expansion.
        # calls[0] is the root's distribution, calls[i + 1] those of the nodes expanded in step i.
        assert len(calls) == DMAX + 1 and calls[0].shape == (1, vocab)
        top = torch.topk(calls[0][0], top_k)
        assert torch.equal(tokens[:top_k], top.indices) and torch.equal(scores[:top_k], top.values)
        frontier_scores = scores[:top_k]
        for i in range(DMAX):
            block = slice(top_k + i * top_k**2, top_k + (i + 1) * top_k**2)
            assert torch.equal(calls[i + 1], dists["last_p"][i])
            top = torch.topk(dists["last_p"][i], top_k, dim=-1)
            assert torch.equal(top.values, dists["topk_p"][i])
            assert torch.equal(tokens[block], top.indices.reshape(-1))
            assert torch.equal(scores[block], (top.values + frontier_scores[:, None]).reshape(-1))
            frontier_scores = torch.topk(scores[block], top_k).values
            assert torch.equal(frontier_scores, dists["frontier_scores"][i])
        # depth of every node
        want_depth = [0] + [1] * top_k + [2 + i for i in range(DMAX) for _ in range(top_k**2)]
        assert tree_position_ids.tolist() == want_depth
        # parents: mask + depth recipe == largest-index recipe == topK_genrate's formula
        parents = tiny.tree_parents(tree_mask, tree_position_ids)
        ancestors = tree_mask[0, 0] > 0
        ancestors.fill_diagonal_(False)
        by_index = (ancestors.long() * torch.arange(n_cand + 1)[None]).max(dim=1).values[1:]
        assert torch.equal(parents, by_index)
        assert torch.equal(parents, _formula_parents(scores, top_k, DMAX))
        # a mask row holds the root, the ancestors and the node itself
        assert torch.equal(tree_mask[0, 0].sum(1).long() - 1, tree_position_ids)
        chain = torch.zeros(n_cand + 1, n_cand + 1, dtype=torch.bool)
        chain[:, 0] = True
        for node in range(1, n_cand + 1):
            chain[node] = chain[int(parents[node - 1])]
            chain[node, node] = True
        assert torch.equal(chain, tree_mask[0, 0] > 0)
        # retrieve_indices: one root-to-leaf path per leaf, padded with -1
        leaves = sorted(set(range(1, n_cand + 1)) - set(parents.tolist()))
        assert retrieve_indices.shape == (len(leaves), DMAX + 2)
        for row, leaf in zip(retrieve_indices.tolist(), leaves):
            path = [node for node in row if node >= 0]
            assert row == path + [-1] * (len(row) - len(path)) and path[0] == 0 and path[-1] == leaf
            assert all(int(parents[b - 1]) == a for a, b in zip(path[:-1], path[1:]))
        checked.append(n_cand)

    prompt = _prompt(model, *PROMPTS[0])
    reference = tiny.greedy_reference(model, prompt, MAX_NEW + DMAX + 2)
    layer.logsoftmax = tap
    try:
        with tiny.attached(model, hooks), tiny.root_only_trees(model, on_tree):
            tokens, accept, _ = tiny.run_spec(model, prompt, MAX_NEW)
        assert tokens == reference[: MAX_NEW + 1] and not any(accept)
    finally:
        layer.logsoftmax = tap.inner
    assert len(checked) == MAX_NEW + 2

    # the target can also verify the whole tree (393 nodes); nothing smaller accepts more
    with tiny.attached(model, tiny.FullTreeHooks(top_k, DMAX)):
        tokens, accept_full, _ = tiny.run_spec(model, prompt, MAX_NEW)
    assert tokens == reference[: len(tokens)] and max(accept_full) <= DMAX + 1
    trace = tiny.capture_full_trees(model, prompt, MAX_NEW + DMAX + 1, DMAX)
    assert trace["out_tokens"] == reference
    assert tiny.replay_trace(trace, DMAX, n_cand + 1, MAX_NEW)[0] == accept_full
    for depth in DEPTHS:
        for total_token in TOTAL_TOKENS:
            assert accept_full[0] >= _plain(0, *PROMPTS[0], depth, total_token)[1][0]
    print(f"  {len(checked)} full trees checked: {n_cand} candidates in flattened order, tokens and scores "
          "aligned, parents from tree_mask + tree_position_ids == topK_genrate's formula")
    print(f"  full tree verified by the target: accept lengths {_histogram(accept_full)}")


def test_E2_subtree_rule():
    """The tree of any (depth, total_token) is derive_tree(full capture) at every cycle of real runs."""
    model = _model(0)
    layer = model.spec_layer
    top_k = layer.top_k
    original = layer.topK_genrate
    full_hooks, passive = tiny.FullTreeHooks(top_k, DMAX), tiny.PassiveHooks()
    n_trees = [0]

    def build_twice(*args, **kwargs):
        stable_kv = layer.stable_kv  # topK_genrate's only state that matters here
        layer.rl_controller = full_hooks
        full = original(*args, **kwargs)
        layer.stable_kv = stable_kv
        layer.rl_controller = passive
        real = original(*args, **kwargs)
        n_cand = top_k + layer.depth * top_k**2
        assert torch.equal(passive.scores, full_hooks.scores[:n_cand])
        derived = tiny.derive_tree(
            int(full[0][0, 0]), full[0][0, 1:], full_hooks.scores, tiny.tree_parents(full[2], full[3]),
            top_k, layer.depth, layer.total_tokens + 1,
        )
        for name, got, want in zip(("draft_tokens", "retrieve_indices", "tree_mask", "tree_position_ids"), derived, real):
            assert got.shape == want.shape and got.dtype == want.dtype and torch.equal(got, want), name
        n_trees[0] += 1
        return real

    budgets = [(d, n) for d in DEPTHS for n in TOTAL_TOKENS]
    layer.topK_genrate = build_twice
    layer.rl_controller = passive
    try:
        for i, (depth, total_token) in enumerate(budgets):
            prompt_seed, prompt_len = PROMPTS[i % len(PROMPTS)]
            got = tiny.run_spec(model, _prompt(model, prompt_seed, prompt_len), MAX_NEW, depth, total_token)
            want = _plain_runs.get((0, prompt_seed, prompt_len, depth, total_token))
            assert want is None or got == want
    finally:
        del layer.topK_genrate
        del layer.rl_controller
    print(f"  {n_trees[0]} real trees over {len(budgets)} budgets equal derive_tree(full depth-{DMAX} capture)")


# --------------------------------------------------------------------------- F
def test_F_accept_length_grid():
    """accept_length_grid: reference data (real runs) for comparing an offline simulator."""
    grid = tiny.accept_length_grid(seed=0, prompt_seeds=(0, 1), depths=(1, 3, 6), total_tokens=(4, 30, 60),
                                   max_new_tokens=MAX_NEW, model=_model(0))
    json.dumps(grid)  # JSON-serialisable
    assert len(grid["runs"]) == 2 * 3 * 3 and len(grid["prompts"]) == 2
    reference = {p["prompt_seed"]: p["reference"] for p in grid["prompts"]}
    model = _model(0)
    for p in grid["prompts"]:
        assert p["input_ids"] == _prompt(model, p["prompt_seed"], grid["meta"]["prompt_len"])[0].tolist()
    mean = collections.defaultdict(list)
    for run in grid["runs"]:
        _check_run(run["tokens"], run["accept_lengths"], run["n_cycles"], reference[run["prompt_seed"]],
                   run["depth"], run["total_token"])
        mean[(run["depth"], run["total_token"])] += run["accept_lengths"]
    # the same call on a fresh model returns the same data
    again = tiny.accept_length_grid(seed=0, prompt_seeds=(1,), depths=(3,), total_tokens=(30,), max_new_tokens=MAX_NEW)
    assert again["runs"][0] in grid["runs"]
    print("  mean accept length / cycles per run, by (depth, total_token):")
    for (depth, total_token), values in sorted(mean.items()):
        print(f"    depth={depth} total_token={total_token:>2}: {sum(values) / len(values):.2f} / {len(values) / 2:.1f}")


# --------------------------------------------------------------------------- G
def test_G_replay_matches_real_runs():
    """One root-only full-tree trace per prompt reproduces the accept lengths of every real run."""
    n_runs = n_cycles = 0
    for seed in MODEL_SEEDS:
        model = _model(seed)
        saved_eos = model.tokenizer.eos_token_id
        for prompt_seed, prompt_len in PROMPTS:
            prompt = _prompt(model, prompt_seed, prompt_len)
            trace = tiny.capture_full_trees(model, prompt, MAX_NEW + DMAX + 1, DMAX)
            assert len(trace["out_tokens"]) == MAX_NEW + DMAX + 2
            for depth in DEPTHS:
                for total_token in TOTAL_TOKENS:
                    tokens, accept, _ = _plain(seed, prompt_seed, prompt_len, depth, total_token)
                    replayed, n_new = tiny.replay_trace(trace, depth, total_token, MAX_NEW)
                    assert replayed == accept, f"seed={seed} prompt={prompt_seed} depth={depth} total_token={total_token}"
                    assert n_new == len(tokens)
                    n_runs += 1
                    n_cycles += len(accept)
            # the EOS stop rule, with a token of the output standing in for EOS
            out = trace["out_tokens"]
            first = max(i for i in range(MAX_NEW - 2) if out.index(out[i]) == i)
            try:
                model.tokenizer.eos_token_id = out[first]
                for depth, total_token in ((1, 4), (3, 30), (6, 60)):
                    tokens, accept, _ = tiny.run_spec(model, prompt, MAX_NEW, depth, total_token)
                    replayed, n_new = tiny.replay_trace(trace, depth, total_token, MAX_NEW, eos_token_id=out[first])
                    assert (replayed, n_new) == (accept, len(tokens))
                    n_runs += 1
            finally:
                model.tokenizer.eos_token_id = saved_eos
    print(f"  {n_runs} real runs ({n_cycles} cycles in the grid) reproduced exactly by replay_trace")


# --------------------------------------------------------------------------- runner
def _run(argv):
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_") and callable(fn)]
    if argv:
        tests = [(name, fn) for name, fn in tests if any(arg in name for arg in argv)]
    failed = []
    t_start = time.time()
    for name, fn in tests:
        t0 = time.time()
        print(f"[ RUN  ] {name}", flush=True)
        try:
            fn()
        except Exception:
            traceback.print_exc()
            failed.append(name)
            print(f"[ FAIL ] {name} ({time.time() - t0:.1f}s)", flush=True)
        else:
            print(f"[ PASS ] {name} ({time.time() - t0:.1f}s)", flush=True)
    print(f"{len(tests) - len(failed)} passed, {len(failed)} failed in {time.time() - t_start:.1f}s "
          f"(torch {torch.__version__}, {torch.get_num_threads()} thread(s), CUDA initialised: "
          f"{torch.cuda.is_initialized()})")
    if failed:
        print("FAILED: " + ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(_run(sys.argv[1:]))
