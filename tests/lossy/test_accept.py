"""CPU checks of vispec/lossy/accept.py (synthetic trees + the tiny model of tests/motivation).

Run from the repository root (about half a minute, CPU only):
    CUDA_VISIBLE_DEVICES="" .venv/bin/python -m tests.lossy.test_accept
Some tests only (substring match):
    CUDA_VISIBLE_DEVICES="" .venv/bin/python -m tests.lossy.test_accept synthetic
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import math  # noqa: E402
import sys  # noqa: E402
import traceback  # noqa: E402

import torch  # noqa: E402

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tests.motivation import tiny  # noqa: E402
from vispec.lossy import accept as la  # noqa: E402

V = 12
EOS = 11
MAX_NEW = 40
PROMPTS = ((0, 16), (1, 5), (2, 33))
BUDGETS = ((3, 30), (1, 4), (5, 40))
_models = {}


def _model(seed=0):
    tiny.limit_threads()
    if seed not in _models:
        _models[seed] = tiny.build_tiny_spec_model(seed=seed)
    model = _models[seed]
    tiny.set_budget(model, 3, 30)
    return model


def _run(model, prompt, judge=None, max_new=MAX_NEW, mode="frontier", guard=None):
    """(tokens, accept, state) of one specgenerate call, optionally under a judge."""
    if judge is None:
        tokens, accept, _ = tiny.run_spec(model, prompt, max_new)
        return tokens, accept, None
    with la.lossy_acceptance(model, judge, prompt.shape[1], mode=mode, guard=guard) as state:
        tokens, accept, _ = tiny.run_spec(model, prompt, max_new)
    return tokens, accept, state


# --------------------------------------------------------------------------- synthetic trees
def _synthetic(argmax, close=None, eos_parent=None):
    """Tree: root 0 -> 1 (tok 5), 2 (tok 6); 1 -> 3 (tok 7) -> 5 (tok 9); 2 -> 4 (tok 8).
    ``argmax[n]`` = the target's argmax at node n (logit 5.0). ``close[(n, tok)]`` gives tok a
    logit just below (4.9) at node n. Returns logits [paths, 4, V], candidates, retrieve_indices."""
    ri = torch.tensor([[0, 1, 3, 5], [0, 2, 4, -1]])
    tok = {0: 4, 1: 5, 2: 6, 3: 7, 4: 8, 5: 9}
    node_logits = torch.zeros(6, V)
    for n in range(6):
        node_logits[n, argmax[n]] = 5.0
    for (n, t), value in (close or {}).items():
        node_logits[n, t] = value
    cand = torch.tensor([[tok[int(n)] if n >= 0 else -1 for n in row] for row in ri])
    logits = node_logits[ri.clamp(min=0)]
    return logits, cand, ri


def _evaluate(judge, logits, cand, ri, root_pos=10, mode="frontier", guard=None, tokenizer=None, locked=False):
    state = la._State(judge, EOS, 0, mode, guard, tokenizer)
    state.locked = locked
    state.retrieve_indices = ri
    state.hidden = torch.zeros(1, int(ri.max()) + 1, 4)
    state.root_pos = root_pos
    best, acc, sample_p = la._make_evaluate(state)(logits, cand, None)
    return int(best), int(acc), sample_p, state


def test_synthetic_exact_matches_upstream():
    argmax = {0: 6, 1: 7, 2: 3, 3: 9, 4: 0, 5: 0}
    logits, cand, ri = _synthetic(argmax, close={(0, 5): 4.9})
    for judge in (la.ExactJudge(), la.EventRecorder(), la.NeverJudge()):
        best, acc, sample_p, _ = _evaluate(judge, logits, cand, ri)
        ub, ua, up = la._UPSTREAM_EVALUATE(logits, cand, None)
        assert (best, acc) == (int(ub), int(ua)) == (1, 1), (judge.name, best, acc)
        assert torch.equal(sample_p, up)


def test_synthetic_lossy_path_and_guards():
    argmax = {0: 6, 1: 7, 2: 3, 3: 9, 4: 0, 5: 0}
    logits, cand, ri = _synthetic(argmax, close={(0, 5): 4.9})
    # free mode: ratio 0.5 accepts tok 5 at the root (ratio e^-0.1), then 7 and 9 are exact -> length 3
    # on path 0, although it throws away the exact 6 of path 1 (branch switching)
    best, acc, sample_p, state = _evaluate(la.RatioJudge(0.5), logits, cand, ri, mode="free")
    assert (best, acc) == (0, 3), (best, acc)
    assert torch.equal(sample_p, logits[0, 3])
    assert state.cycles == [(1, 3, 1)] and state.lossy_tokens[0]["pos"] == 11 and state.lossy_tokens[0]["token"] == 5
    # frontier mode: the exact 6 is kept; below it only 8 (rank > 0, ratio tiny) could extend -> upstream
    best, acc, _, state = _evaluate(la.RatioJudge(0.5), logits, cand, ri)
    assert (best, acc) == (1, 1) and state.cycles == [(1, 1, 0)], (best, acc)
    # a stricter ratio rejects it in free mode too -> upstream result
    best, acc, _, state = _evaluate(la.RatioJudge(0.95), logits, cand, ri, mode="free")
    assert (best, acc) == (1, 1) and state.cycles == [(1, 1, 0)]
    # guard: the swapped-in token is EOS
    logits_e, cand_e, ri_e = _synthetic(argmax, close={(0, 5): 4.9})
    cand_e[0, 1] = EOS
    logits_e[0, 0, EOS] = 4.9
    best, acc, _, _ = _evaluate(la.TopKJudge(V), logits_e, cand_e, ri_e, mode="free")
    assert (best, acc) == (1, 2), (best, acc)  # path 1: 6 exact, 8 lossy (allowed), no EOS swap
    # guard: the target wants EOS at the root -> nothing below the root may replace it
    argmax_e = {**argmax, 0: EOS}
    logits_e, cand_e, ri_e = _synthetic(argmax_e)
    best, acc, _, _ = _evaluate(la.TopKJudge(V), logits_e, cand_e, ri_e, mode="free")
    assert acc == 0, acc


class _FakeTok:
    """convert_ids_to_tokens for the synthetic vocabulary: id 8 is a digit piece, id 5 a capital letter."""

    def __len__(self):
        return V

    def convert_ids_to_tokens(self, ids):
        names = {5: "\u2581A", 8: "7th"}
        return [names.get(i, f"\u2581w{chr(97 + i)}") for i in ids]


def test_synthetic_guards():
    argmax = {0: 6, 1: 7, 2: 3, 3: 9, 4: 0, 5: 0}
    logits, cand, ri = _synthetic(argmax)
    # frontier = node 2; its child 8 is accepted by top-V without guards
    best, acc, _, _ = _evaluate(la.TopKJudge(V), logits, cand, ri)
    assert (best, acc) == (1, 2)
    # critical-token guard: 8 is a digit piece -> strict
    g = la.Guard(critical=True)
    best, acc, _, _ = _evaluate(la.TopKJudge(V), logits, cand, ri, guard=g, tokenizer=_FakeTok())
    assert (best, acc) == (1, 1), (best, acc)
    # position guard: node 4 sits at output position 12 (root at 10) -> min_pos 13 forbids it
    best, acc, _, _ = _evaluate(la.TopKJudge(V), logits, cand, ri, guard=la.Guard(min_pos=13, critical=False))
    assert (best, acc) == (1, 1)
    best, acc, _, _ = _evaluate(la.TopKJudge(V), logits, cand, ri, guard=la.Guard(min_pos=12, critical=False))
    assert (best, acc) == (1, 2)
    # answer-region lock: nothing lossy while locked
    best, acc, _, _ = _evaluate(la.TopKJudge(V), logits, cand, ri, guard=la.Guard(critical=False, answer_region=True),
                                locked=True)
    assert (best, acc) == (1, 1)
    # the critical mask itself
    mask = g.critical_mask(_FakeTok(), V, "cpu")
    assert bool(mask[5]) and bool(mask[8]) and int(mask.sum()) == 2


def test_synthetic_anti_judge():
    argmax = {0: 6, 1: 7, 2: 3, 3: 9, 4: 0, 5: 0}
    logits, cand, ri = _synthetic(argmax)  # tok 8 at node 2: logit 0 vs 5 -> ratio e^-5 < 0.05
    anti = la.AntiJudge(1)
    best, acc, _, state = _evaluate(anti, logits, cand, ri)
    assert (best, acc) == (1, 2) and state.lossy_tokens[0]["token"] == 8
    best, acc, _, _ = _evaluate(anti, logits, cand, ri)  # its one swap is used up
    assert (best, acc) == (1, 1)
    # a child that is only mildly worse is not "bad"
    logits2, cand2, ri2 = _synthetic(argmax, close={(2, 8): 4.9})
    best, acc, _, _ = _evaluate(la.AntiJudge(1), logits2, cand2, ri2)
    assert (best, acc) == (1, 1)


def test_synthetic_force_and_events():
    argmax = {0: 6, 1: 7, 2: 3, 3: 9, 4: 0, 5: 0}
    logits, cand, ri = _synthetic(argmax)
    rec = la.EventRecorder()
    _evaluate(rec, logits, cand, ri)
    # exact path ends at node 2 (6 accepted); its only child is node 4 (tok 8) -> event
    assert len(rec.events) == 1 and rec.events[0]["token"] == 8 and rec.events[0]["pos"] == 12 and rec.events[0]["children"][0][0] == 8
    force = la.ForceJudge(0)
    best, acc, _, state = _evaluate(force, logits, cand, ri)
    assert (best, acc) == (1, 2) and force.fired["token"] == 8 and state.cycles == [(1, 2, 1)]
    # the next tree is not touched any more
    best, acc, _, state = _evaluate(force, logits, cand, ri)
    assert (best, acc) == (1, 1)


# --------------------------------------------------------------------------- tiny model
def test_tiny_exact_and_recorder_bitwise():
    n = 0
    for seed in (0, 1):
        model = _model(seed)
        for prompt_seed, prompt_len in PROMPTS:
            prompt = tiny.random_prompt(prompt_seed, prompt_len, model.vocab_size)
            for depth, total in BUDGETS:
                tiny.set_budget(model, depth, total)
                ref = _run(model, prompt)
                for judge in (la.ExactJudge(), la.EventRecorder(), la.NeverJudge(), la.KLJudge(-1.0)):
                    got = _run(model, prompt, judge)
                    assert got[0] == ref[0] and got[1] == ref[1], (seed, prompt_seed, depth, total, judge.name)
                    n += 1
    print(f"  {n} judged runs bitwise equal to plain ViSpec")


class _AcceptAll(la.TopKJudge):
    """Accept everything allowed; records the deepest path of each tree and the frontier checks."""

    def reset(self):
        self.longest = []
        self.below_frontier = []

    def decide(self, view):
        self._frontier = view.cpu.frontier
        self._parents = view.cpu.parent
        return super().decide(view)

    def on_cycle(self, view, info):
        if view is None:  # frontier fast path: no decision in this tree
            self.longest.append(None)
            return
        self.longest.append(int(view.valid.sum(dim=1).max()) - 1)
        for m in info["lossy_nodes"]:  # every lossy node must hang below the exact frontier
            node = m
            while node not in (self._frontier, 0, -1):
                node = self._parents[node]
            self.below_frontier.append(node == self._frontier)


def test_tiny_lenient_accepts_more():
    model = _model(0)
    gains = []
    for prompt_seed, prompt_len in PROMPTS:
        prompt = tiny.random_prompt(prompt_seed, prompt_len, model.vocab_size)
        ref_tokens, ref_acc, _ = _run(model, prompt)
        # free mode: accept everything allowed -> every cycle takes a deepest path of its tree
        judge = _AcceptAll(model.vocab_size)
        tokens, acc, state = _run(model, prompt, judge, mode="free")
        assert judge.longest == acc and max(acc) <= 4, (judge.longest, acc)
        assert len(state.lossy_tokens) > 0
        assert all(t["token"] != model.tokenizer.eos_token_id for t in state.lossy_tokens)
        assert sum(n for _, _, n in state.cycles) == len(state.lossy_tokens)
        gains.append(sum(acc) / len(acc) - sum(ref_acc) / len(ref_acc))
        # frontier mode: never switches branch, never shorter than the exact length of its tree
        judge = _AcceptAll(model.vocab_size)
        tokens, acc, state = _run(model, prompt, judge)
        assert all(judge.below_frontier) and judge.below_frontier, "lossy node outside the exact frontier"
        assert all(c >= e for e, c, _ in state.cycles)
        mid, _, _ = _run(model, prompt, la.RatioJudge(0.3))
        assert len(mid) >= MAX_NEW
    print(f"  mean accept gain of accept-all over exact (free mode): {sum(gains) / len(gains):+.2f}")
    assert min(gains) > 0


def test_tiny_force_is_a_single_swap():
    model = _model(0)
    n = 0
    for prompt_seed, prompt_len in PROMPTS:
        prompt = tiny.random_prompt(prompt_seed, prompt_len, model.vocab_size)
        ref, _, _ = _run(model, prompt)
        rec = la.EventRecorder()
        _run(model, prompt, rec)
        assert rec.events, "the tiny draft should be rejected sometimes"
        assert len(rec.hidden_child) == len(rec.events) == len(rec.hidden_parent)
        for e in sorted({0, len(rec.events) // 2, len(rec.events) - 1}):
            ev = rec.events[e]
            if ev["pos"] >= MAX_NEW:
                continue
            force = la.ForceJudge(e)
            tokens, _, state = _run(model, prompt, force)
            assert force.fired is not None and force.fired["pos"] == ev["pos"], (e, force.fired, ev)
            p = ev["pos"]
            assert tokens[:p] == ref[:p], "prefix must be the reference"
            assert tokens[p] == ev["token"] != ref[p] == ev["target_token"]
            assert len(state.lossy_tokens) == 1 and state.lossy_tokens[0]["pos"] == p
            # the continuation is plain ViSpec from the swapped prefix
            prefix = torch.cat((prompt, torch.tensor([tokens[: p + 1]])), dim=1)
            cont, _, _ = _run(model, prefix, max_new=MAX_NEW)
            m = min(len(cont), len(tokens) - p - 1, 20)
            assert tokens[p + 1 : p + 1 + m] == cont[:m], (e, tokens[p + 1 : p + 1 + m], cont[:m])
            n += 1
    print(f"  {n} forced swaps checked")


def test_synthetic_new_judges():
    argmax = {0: 6, 1: 7, 2: 3, 3: 9, 4: 0, 5: 0}
    logits, cand, ri = _synthetic(argmax, close={(0, 5): 4.9, (2, 8): 1.0})
    view = la.NodeView(logits, cand, ri, None, 0, EOS, False)
    # nucleus: mass above token 5 at the root = p(6); accepted iff p(6) < p
    p6 = float(torch.softmax(logits[0, 0].float(), -1)[6])
    assert bool(la.NucleusJudge(p6 + 1e-4).decide(view)[1]) and not bool(la.NucleusJudge(p6 - 1e-4).decide(view)[1])
    # entropy gate follows the parent's entropy
    ent_root = float(view.entropy[1])
    assert bool(la.EntropyJudge(ent_root - 1e-3).decide(view)[1]) and not bool(la.EntropyJudge(ent_root + 1e-3).decide(view)[1])
    # random judge is reproducible per generation (reset) and roughly q
    rj = la.RandomJudge(0.5, seed=3)
    a = rj.decide(view).clone(); rj.reset(); b = rj.decide(view)
    assert torch.equal(a, b)
    # registry
    for spec in ("nucleus0.9", "entropy1.5", "random0.25", "force3"):
        la.make_judge(spec)


def test_tiny_cumulative_force_equals_sequential():
    """ForceJudge({e1, e2}) == swap e1, then in THAT trajectory swap its event e2."""
    model = _model(0)
    prompt = tiny.random_prompt(0, 16, model.vocab_size)
    rec = la.EventRecorder()
    _run(model, prompt, rec)
    e1 = 0
    f1 = la.ForceJudge(e1)
    t1, _, _ = _run(model, prompt, f1)
    assert f1.count >= 2, f1.count
    e2 = f1.count - 1  # last event of the swapped trajectory
    f12 = la.ForceJudge({e1, e2})
    t12, _, st = _run(model, prompt, f12)
    assert [s["event"] for s in f12.swaps] == [e1, e2] and len(st.lossy_tokens) == 2
    p1, p2 = f12.swaps[0]["pos"], f12.swaps[1]["pos"]
    assert t12[: p2] == t1[: p2], "shares the first-swap trajectory up to the second swap"
    assert t12[p1] == f1.fired["token"]


def test_probe_judge_features():
    """ProbeJudge computes exactly train_probe's feature vector for every node."""
    import math
    import tempfile

    argmax = {0: 6, 1: 7, 2: 3, 3: 9, 4: 0, 5: 0}
    logits, cand, ri = _synthetic(argmax, close={(0, 5): 4.9})
    H = 4
    hidden = torch.randn(1, 6, H)
    view = la.NodeView(logits, cand, ri, hidden, 7, EOS, True)
    k = 3
    ckpt = {"mean": torch.randn(2 * H), "proj": torch.randn(2 * H, k), "mu": torch.randn(k + 7),
            "sd": torch.rand(k + 7) + 0.5, "w": torch.randn(k + 7), "b": 0.3}
    with tempfile.NamedTemporaryFile(suffix=".pt") as f:
        torch.save(ckpt, f.name)
        judge = la.make_judge(f"probe{f.name}:0.5")
        got = judge.scores(view)
    m = 4  # node 4: parent 2
    h = torch.cat([hidden[0, m], hidden[0, 2]])
    z = (h - ckpt["mean"]) @ ckpt["proj"]
    from vispec.lossy.train_probe import scalar_row
    f = {"logp": float(view.logp[m]), "top_logp": float(view.top_logp[m]), "entropy": float(view.entropy[m]),
         "rank": int(view.rank[m]), "depth": int(view.depth[m]), "pos": int(view.pos[m])}
    x = (torch.cat([z, torch.tensor(scalar_row(f))]) - ckpt["mu"]) / ckpt["sd"]
    want = torch.sigmoid(x @ ckpt["w"] + ckpt["b"])
    assert math.isclose(float(got[m]), float(want), rel_tol=1e-4, abs_tol=1e-6), (float(got[m]), float(want))
    assert int(view.pos[m]) == 9  # root at output position 7, node 4 at depth 2


class _DraftCheck(la.KLJudge):
    """Never accepts; checks every captured draft row against the tree it belongs to."""

    def __init__(self, top_k):
        super().__init__(-1.0)
        self.top_k = top_k
        self.checked = 0

    def decide(self, view):
        rows, cpu = view.draft, view.cpu
        assert rows is not None and rows.shape[0] == view.n_nodes
        for node, kids in enumerate(cpu.children):
            if not kids:
                continue
            assert not torch.isnan(rows[node, 0]), f"expanded node {node} has no draft row"
            top = set(torch.topk(rows[node], self.top_k).indices.tolist())
            assert {cpu.token[k] for k in kids} <= top, "children must be among the draft's top-k"
            self.checked += 1
        return super().decide(view)


def test_tiny_draft_capture():
    """Captured draft distributions match the tree (children = draft top-k) and change nothing."""
    model = _model(0)
    for depth, total in BUDGETS:
        tiny.set_budget(model, depth, total)
        prompt = tiny.random_prompt(1, 16, model.vocab_size)
        ref = _run(model, prompt)
        judge = _DraftCheck(int(model.spec_layer.top_k))
        got = _run(model, prompt, judge)
        assert got[0] == ref[0] and got[1] == ref[1]
        assert judge.checked > 0
        assert getattr(model.spec_layer, "rl_controller", None) is None and "logsoftmax" not in model.spec_layer.__dict__
    tiny.set_budget(model, 3, 30)


def test_tiny_anti_and_guard_runs():
    model = _model(0)
    prompt = tiny.random_prompt(0, 16, model.vocab_size)
    ref, _, _ = _run(model, prompt)
    tokens, _, state = _run(model, prompt, la.AntiJudge(2))
    assert 1 <= len(state.lossy_tokens) <= 2
    assert all(t["logp"] - t["top_logp"] < math.log(0.05) for t in state.lossy_tokens)
    assert tokens != ref
    # a position guard beyond the output makes any judge lossless
    tokens, _, state = _run(model, prompt, la.TopKJudge(model.vocab_size), guard=la.Guard(min_pos=10**6, critical=False))
    assert tokens == ref and not state.lossy_tokens


# --------------------------------------------------------------------------- driver
def main(argv):
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    if argv:
        tests = [(k, v) for k, v in tests if any(a in k for a in argv)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}")
            traceback.print_exc()
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
