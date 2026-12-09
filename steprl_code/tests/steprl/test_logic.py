"""CPU checks of the step-acceptance logic with scripted stand-ins for the two models."""

import random
from types import SimpleNamespace

from vispec.steprl import cost, report
from vispec.steprl.data import relaxed_match, score
from vispec.steprl.deciders import make_decider
from vispec.steprl.runner import FEAT_DIM, EpisodeCfg, features, EpState, run_episode, run_single
from vispec.steprl.steps import extract_answer, format_ok, step_type


class Fake:
    """Writes the next line of a scripted solution, depending on what was adopted so far."""

    def __init__(self, name, read_value):
        self.name, self.read_value = name, read_value
        self.calls, self.ctx = [], ""

    def _sync(self):
        return 0.0

    def start(self, image, prompt):
        self.ctx, self.calls = "", []

    def _next(self):
        if "Step 1" not in self.ctx:
            return f"Step 1: The bar for 2019 shows {self.read_value}.\n"
        v = 50 if "shows 50" in self.ctx else 40
        if "Step 2" not in self.ctx:
            return f"Step 2: {v} + 5 = {v + 5}.\n"
        return f"Answer: {v + 5}"

    def _out(self, text, kind):
        self.calls.append({"m": self.name, "kind": kind, "prefill": 3, "new": len(text), "cold": False, "t": 0.01})
        eos = not text.endswith("\n")
        return SimpleNamespace(ids=list(text), text=text, eos=eos, logprobs=[-0.1] * len(text), time=0.01)

    def draft_step(self, n):
        return self._out(self._next(), "step")

    def generate_rest(self, n):
        text = ""
        while True:
            line = self._next()
            text += line
            self.ctx += line
            if line.startswith("Answer"):
                return self._out(text, "rest")

    def commit(self, ids):
        self.ctx += "".join(ids)

    def append_text(self, text):
        self.ctx += text

    def score(self, text):
        self.calls.append({"m": self.name, "kind": "score", "prefill": 5, "new": 1, "cold": False, "t": 0.005})
        return 2.0 if "40" in text else 9.0


ITEM = SimpleNamespace(id="q1", dataset="chartqa", prompt="?", answers=["55"], image=None, meta={})
CFG = EpisodeCfg()


def _run(spec):
    return run_episode(Fake("S", 40), Fake("L", 50), ITEM, make_decider(spec), CFG)


def test_episode_actions():
    assert not _run("accept_all")["correct"]
    r = _run("fixed:7")
    assert r["correct"] and [s["by"] for s in r["steps"]] == ["L", "S", "S"]
    assert r["steps"][0]["score"] == 2.0 and r["steps"][1]["score"] == 9.0
    assert _run("rewrite_all")["correct"]
    assert _run("cf:0")["correct"] and not _run("cf:1")["correct"]
    s = _run("score_all")
    assert not s["correct"] and all(st["by"] == "S" and st["score"] is not None for st in s["steps"])
    assert _run("router:0")["correct"] and not _run("router:-1")["correct"]
    assert _run("type_rule:8:1")["correct"]
    assert run_single(Fake("L", 50), ITEM, CFG, "l_only")["correct"]
    assert r["l_new"] > 0 and _run("accept_all")["l_new"] == 0


def test_features_and_parsing():
    d = SimpleNamespace(text="Step 1: The chart shows 40%.\n", ids=[0] * 9, logprobs=[-0.2] * 9)
    assert len(features(d, EpState())) == FEAT_DIM
    assert step_type("Step 1: The y-axis label reads 40 million.") == "read"
    assert step_type("Step 2: 40 + 5 = 45.") == "arith"
    assert step_type("Step 2: From 2010-2015 the line rises.") == "read"
    assert step_type("Answer: 45") == "conclude"
    assert extract_answer("Step 1: x\n**Answer:** 45.\n") == "45"
    assert extract_answer("no final line") is None
    assert format_ok("Step 1: a\nAnswer: 3") and not format_ok("Answer: 3")
    assert relaxed_match("47", "45") and not relaxed_match("48", "45")
    assert relaxed_match("about 1,000 units", "1000") and relaxed_match("Blue.", "blue")
    sqa = SimpleNamespace(dataset="scienceqa", answers=["B"], meta={"choices": ["cat", "dog"]})
    assert score(sqa, "Answer: (B)")[0] and score(sqa, "Answer: dog")[0] and not score(sqa, "Answer: A")[0]


def test_report_and_cost():
    rng = random.Random(0)
    recs = []
    for q in range(200):
        s_ok = rng.random() < 0.6
        l_ok = s_ok or rng.random() < 0.6
        bad = rng.randrange(3)  # the step S gets wrong, if any
        steps = []
        for i in range(3):
            fatal = (not s_ok) and i == bad
            feat = [0.0] * FEAT_DIM
            feat[1] = float(i == 0)
            feat[5] = -1.0 - rng.random() if fatal else -rng.random()
            steps.append({"i": i, "type": "read" if i == 0 else "arith", "by": "S", "feat": feat,
                          "score": rng.uniform(0, 6) if fatal else rng.uniform(3, 9)})
        call = lambda m, t: [{"m": m, "kind": "rest", "prefill": 900, "new": 60, "cold": True, "t": t}]  # noqa: E731
        base = {"id": f"q{q}", "dataset": "chartqa", "pred": "1", "no_answer": False, "text": "Step 1: a\nAnswer: 1"}
        recs.append({**base, "method": "s_only", "correct": s_ok, "wall": 1.0, "steps": [], "calls": call("S", 1.0), "l_new": 0})
        recs.append({**base, "method": "l_only", "correct": l_ok, "wall": 4.0, "steps": [], "calls": call("L", 4.0), "l_new": 60})
        recs.append({**base, "method": "accept_all", "correct": s_ok, "wall": 1.1, "steps": steps, "calls": [], "l_new": 0})
        recs.append({**base, "method": "score_all", "correct": s_ok, "wall": 2.0, "steps": steps, "calls": [], "l_new": 0})
        for tau, t in ((1, 1.6), (5, 2.4), (9, 3.9)):
            ok = s_ok if tau == 1 else l_ok
            recs.append({**base, "method": f"fixed:{tau}", "correct": ok, "wall": t, "steps": steps, "calls": [], "l_new": 20})
        if not s_ok and l_ok:
            for k in range(bad + 1):
                recs.append({**base, "method": f"cf:{k}", "correct": k == bad, "wall": 2.0, "steps": steps, "calls": [], "l_new": 20})
    by = {}
    for r in recs:
        by.setdefault(r["method"], {})[r["id"]] = r
    res = report.build(by, ref="fixed:5", tol=0.01)
    assert res["gate0"]["verdict"] == "pass" and res["gate1"]["verdict"] == "pass"
    assert res["gate2"]["verdict"] == "pass" and res["gate5"]["best_fixed"] == "fixed:5"
    assert res["gate3"]["n_fixed"] > 20
    auc = res["gate4"]["auroc"]
    assert auc["b_features"] > 0.8 and auc["c_both"] >= auc["a_l_score"] - 0.02
    assert res["main"]["fastest_within_tol"] == "fixed:5"
    assert "main table" in report.to_markdown(res)
    assert abs(report._auroc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) - 1.0) < 1e-9
    assert abs(report._auroc([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5]) - 0.5) < 1e-9

    calls = [{"m": "L", "kind": "step", "prefill": p, "new": n, "cold": c, "t": 0.02 + 0.001 * p + 0.03 * n + 0.2 * c}
             for p in range(1, 40, 3) for n in range(1, 30, 4) for c in (False, True)]
    model = cost.fit([{"calls": calls}])
    assert model["r2"]["L"] > 0.999 and abs(cost.predict(model, calls[:1]) - calls[0]["t"]) < 1e-6
