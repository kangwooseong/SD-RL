"""tests/dvlm/test_metrics.py: harmless for the four families, ANLS pass-through, VQA accuracy, SQA letter
accuracy, the section-3.4 margins (every check of non_inferior, point and ci modes), the harmless-rate
margin rule, group keys and bootstrap determinism. CPU only, no model, no annotation files (the coco
scorer is a duck-typed stub). Plain script: prints PASS/FAIL lines, exit code 1 on failure.

Run from the repository root:
    CUDA_VISIBLE_DEVICES="" vispec_data/dvlm/venv/bin/python tests/dvlm/test_metrics.py
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import copy  # noqa: E402

import numpy as np  # noqa: E402

from tests.dvlm import analysis_common as common  # noqa: E402
from vispec.dvlm import metrics as M  # noqa: E402
from vispec.lossy import metrics as lossy  # noqa: E402


class StubChair:
    """Duck-typed chair.ChairEvaluator: ground truth {dog, person} for every image; mentions = the
    words of the text that are CHAIR categories."""

    GT = frozenset({"dog", "person"})
    CATS = ("dog", "person", "cat", "car", "bench")

    def score(self, image_id, text):
        words = [w.strip(".,").lower() for w in text.split()]
        found = [w for w in words if w in self.CATS]
        mentioned = sorted(set(found))
        hallucinated = [c for c in mentioned if c not in self.GT]
        return {"mentioned": mentioned, "hallucinated": hallucinated, "gt": sorted(self.GT),
                "chair_i": len(hallucinated) / len(mentioned) if mentioned else 0.0, "chair_s": int(bool(hallucinated)),
                "recall": len(set(mentioned) & self.GT) / len(self.GT), "mentions": len(found),
                "hallucinated_mentions": sum(1 for w in found if w not in self.GT)}


CHAIR = StubChair()
COCO_META = {"cocoid": 348669, "sample_id": "12797"}


def test_sqa_score_and_harmless():
    meta = {"answer": "B", "choices": ["red", "blue", "green"]}
    ref = M.score("sqa", "The answer is (B). Blue because...", meta)
    assert ref["key"] == "B" and ref["accuracy"] == 100.0 and ref["correct"] == 1, ref
    same = M.score("sqa", "The answer is B. A different explanation.", meta)
    assert M.harmless("sqa", ref, same)
    other = M.score("sqa", "The answer is (A).", meta)
    assert other["accuracy"] == 0.0 and not M.harmless("sqa", ref, other)
    fallback = M.score("sqa", "blue", meta)  # option-text fallback through meta["choices"]
    assert fallback["key"] == "B", fallback
    none = M.score("sqa", "no idea", meta)
    assert none["key"] is None and none["parse_ok"] == 0 and none["accuracy"] == 0.0


def test_docvqa_anls_pass_through():
    meta = {"answers": ["parsley, raw", "Parsley, raw"]}
    exact = M.score("docvqa", "Parsley, raw.\n", meta)
    assert exact["short"] == "Parsley, raw" and exact["anls"] == 100.0 and exact["key"] == "parsley raw", exact
    assert exact["anls"] == 100.0 * lossy.anls("Parsley, raw", meta["answers"])
    near = M.score("docvqa", "parsley raw", meta)
    assert abs(near["anls"] - 100.0 * (1 - 1 / 12)) < 1e-9, near
    assert M.harmless("docvqa", exact, near), "the normalised key ignores punctuation"
    wrong = M.score("docvqa", "basil", meta)
    assert wrong["anls"] == 0.0 and not M.harmless("docvqa", exact, wrong)
    assert M.score("docvqa", "The answer is 12\nmore text", {"answers": ["12"]})["short"] == "The answer is 12"
    assert M.short_answer("  3.5% .  ") == "3.5%" and M.short_answer("") == ""


def test_textvqa_accuracy_and_normalisation():
    answers = ["10:10"] * 7 + ["ten ten"] * 3
    assert M.score("textvqa", "10:10", {"answers": answers})["accuracy"] == 100.0
    assert abs(M.vqa_accuracy("10:10", ["10:10", "10:10", "x"]) - 2 / 3) < 1e-12
    assert abs(M.vqa_accuracy("10:10", ["10:10", "x", "y"]) - 1 / 3) < 1e-12
    assert M.vqa_accuracy("10:10", ["x"]) == 0.0 and M.vqa_accuracy("10:10", []) == 0.0
    assert M.vqa_normalize("The Two Dogs") == "2 dogs"
    assert M.vqa_normalize("dont") == "don't" and M.vqa_normalize("a cat.") == "cat"
    assert M.vqa_accuracy("two dogs", ["2 dogs"] * 3) == 1.0
    ref = M.score("textvqa", "Two dogs", {"answers": ["2 dogs"] * 3})
    new = M.score("textvqa", "the 2 dogs.", {"answers": ["2 dogs"] * 3})
    assert ref["key"] == new["key"] == "2 dogs" and M.harmless("textvqa", ref, new)
    assert not M.harmless("textvqa", ref, M.score("textvqa", "three dogs", {"answers": ["2 dogs"] * 3}))


def test_coco_harmless():
    ref = M.score("coco", "A dog next to a person on a bench.", COCO_META, chair=CHAIR)
    assert ref["key"] == ("bench",) and ref["chair_s"] == 100.0 and abs(ref["chair_i"] - 100 / 3) < 1e-9, ref
    assert ref["recall"] == 100.0
    same = M.score("coco", "A person and a dog near a bench.", COCO_META, chair=CHAIR)
    assert M.harmless("coco", ref, same)
    fewer_halluc = M.score("coco", "A dog and a person.", COCO_META, chair=CHAIR)
    assert M.harmless("coco", ref, fewer_halluc), "removing a hallucination is harmless"
    new_halluc = M.score("coco", "A dog, a person, a bench and a cat.", COCO_META, chair=CHAIR)
    assert not M.harmless("coco", ref, new_halluc), "a new hallucinated object is harm"
    lost = M.score("coco", "A person on a bench.", COCO_META, chair=CHAIR)
    assert not M.harmless("coco", ref, lost), "losing a correctly mentioned object is harm"
    try:
        M.score("coco", "x", COCO_META)
    except ValueError:
        pass
    else:
        raise AssertionError("coco without a chair evaluator must raise")
    assert M.coco_image_id({"image_file": "images/COCO_val2014_000000348669.jpg"}) == 348669


def _rows(family, n=40, seed=0, values=None, harmless_flags=None, n_tokens=None, window_full=None, groups=None):
    rng = np.random.default_rng(seed)
    rows = {}
    for k in range(n):
        sid = f"p{k:03d}"
        if family == "sqa":
            sc = {"key": "B", "correct": 1, "accuracy": 100.0 if values is None else values[k]}
        elif family == "docvqa":
            sc = {"key": "x", "anls": 100.0 if values is None else values[k]}
        elif family == "textvqa":
            sc = {"key": "x", "accuracy": 100.0 if values is None else values[k]}
        else:
            sc = {"key": (), "chair_i": 0.0, "chair_s": 0.0, "recall": 50.0, "mentioned": ["dog"], "hallucinated": []}
            if values is not None:
                sc.update(values[k])
        rows[sid] = {"sample_id": sid, "group": f"g{k // 2}" if groups is None else groups[k], "score": sc,
                     "harmless": True if harmless_flags is None else bool(harmless_flags[k]),
                     "n_tokens": 20 + int(rng.integers(0, 10)) if n_tokens is None else int(n_tokens[k]),
                     "window_full": False if window_full is None else bool(window_full[k])}
    return rows


def test_non_inferior_identity_and_margins():
    for family in M.FAMILIES:
        b0 = _rows(family)
        res = M.non_inferior(family, copy.deepcopy(b0), b0, reps=200)
        assert res["pass"] and res["n"] == 40, (family, res)
        for name, chk in res["checks"].items():
            assert chk["pass_"], (family, name, chk)
        assert res["checks"]["harmless_pts"]["point"] == 100.0
        assert abs(res["checks"]["length_gm"]["point"] - 1.0) < 1e-12
    # sqa accuracy: -2.5 pts passes, -5 pts fails (margin -3)
    b0 = _rows("sqa")
    arm = _rows("sqa", values=[100.0] * 39 + [0.0])  # -2.5 pts
    res = M.non_inferior("sqa", arm, b0, reps=200)
    assert res["checks"]["accuracy"]["point"] == -2.5 and res["checks"]["accuracy"]["pass_"] and res["pass"]
    arm = _rows("sqa", values=[100.0] * 38 + [0.0, 0.0])  # -5 pts
    res = M.non_inferior("sqa", arm, b0, reps=200)
    assert res["checks"]["accuracy"]["point"] == -5.0 and not res["checks"]["accuracy"]["pass_"] and not res["pass"]
    # docvqa anls -4 passes on the boundary, -4.5 fails; textvqa the same margin
    for family, field in (("docvqa", "anls"), ("textvqa", "accuracy")):
        b0 = _rows(family)
        res = M.non_inferior(family, _rows(family, values=[96.0] * 40), b0, reps=100)
        assert res["checks"][field]["pass_"], (family, res["checks"][field])
        res = M.non_inferior(family, _rows(family, values=[95.5] * 40), b0, reps=100)
        assert not res["checks"][field]["pass_"] and not res["pass"], (family, res["checks"][field])
    # coco: chair_i +1 ok / +1.5 fail; chair_s +3 ok / +5 fail; recall -2 ok / -3 fail
    b0 = _rows("coco")
    for field, ok_val, bad_val in (("chair_i", 1.0, 1.5), ("chair_s", 3.0, 5.0), ("recall", 48.0, 47.0)):
        base = {"chair_i": 0.0, "chair_s": 0.0, "recall": 50.0}
        res = M.non_inferior("coco", _rows("coco", values=[dict(base, **{field: ok_val})] * 40), b0, reps=100)
        assert res["checks"][field]["pass_"] and res["pass"], (field, res["checks"][field])
        res = M.non_inferior("coco", _rows("coco", values=[dict(base, **{field: bad_val})] * 40), b0, reps=100)
        assert not res["checks"][field]["pass_"] and not res["pass"], (field, res["checks"][field])
    # recall None on some prompts is skipped, not a crash
    vals = [{"chair_i": 0.0, "chair_s": 0.0, "recall": None if k % 5 == 0 else 50.0} for k in range(40)]
    res = M.non_inferior("coco", _rows("coco", values=vals), b0, reps=100)
    assert res["checks"]["recall"]["n"] == 32 and res["checks"]["recall"]["pass_"], res["checks"]["recall"]


def test_length_window_full_and_harmless_rate_rules():
    b0 = _rows("sqa", n_tokens=[40] * 40)
    res = M.non_inferior("sqa", _rows("sqa", n_tokens=[40] * 40), b0, reps=100)
    assert res["checks"]["length_gm"]["pass_"]
    res = M.non_inferior("sqa", _rows("sqa", n_tokens=[42] * 40), b0, reps=100)  # +5 %
    assert not res["checks"]["length_gm"]["pass_"] and abs(res["checks"]["length_gm"]["point"] - 1.05) < 1e-9
    res = M.non_inferior("sqa", _rows("sqa", n_tokens=[39] * 40), b0, reps=100)  # -2.5 %
    assert res["checks"]["length_gm"]["pass_"]
    res = M.non_inferior("sqa", _rows("sqa", n_tokens=[41] * 40), b0, reps=100)  # +2.5 %
    assert res["checks"]["length_gm"]["pass_"]
    # window-full rate: +2.5 pts (1 of 40) fails, 0 passes
    res = M.non_inferior("sqa", _rows("sqa", window_full=[True] + [False] * 39), b0, reps=100)
    assert res["checks"]["window_full_pts"]["point"] == 2.5 and not res["checks"]["window_full_pts"]["pass_"]
    # harmless-rate margin: sqa floor 97 (95 % fails), coco floor 90 (95 % passes, 87.5 % fails)
    flags = [False, False] + [True] * 38  # 95 %
    res = M.non_inferior("sqa", _rows("sqa", harmless_flags=flags), _rows("sqa"), reps=100)
    assert res["checks"]["harmless_pts"]["point"] == 95.0 and res["checks"]["harmless_pts"]["margin"] == 97.0
    assert not res["checks"]["harmless_pts"]["pass_"] and not res["pass"]
    res = M.non_inferior("coco", _rows("coco", harmless_flags=flags), _rows("coco"), reps=100)
    assert res["checks"]["harmless_pts"]["pass_"] and res["checks"]["harmless_pts"]["margin"] == 90.0 and res["pass"]
    flags = [False] * 5 + [True] * 35  # 87.5 %
    res = M.non_inferior("coco", _rows("coco", harmless_flags=flags), _rows("coco"), reps=100)
    assert not res["checks"]["harmless_pts"]["pass_"]
    assert M.HARMLESS_MARGIN == {"sqa": 3.0, "docvqa": 3.0, "textvqa": 3.0, "coco": 10.0}
    assert M.MARGINS["coco"] == {"chair_i": 1.0, "chair_s": 3.0, "recall": -2.0}
    assert M.MARGINS["sqa"] == {"accuracy": -3.0} and M.MARGINS["docvqa"] == {"anls": -4.0}
    assert M.MARGINS["textvqa"] == {"accuracy": -4.0} and M.LENGTH_GM == 0.03 and M.WINDOW_FULL_PTS == 2.0
    assert M.BOOT == 2000 and M.SEED == 0


def test_ci_mode_and_bootstrap_determinism():
    rng = np.random.default_rng(1)
    vals = list(100.0 * (rng.random(40) > 0.05))
    b0 = _rows("sqa")
    a = M.non_inferior("sqa", _rows("sqa", values=vals), b0, mode="ci", reps=300)
    b = M.non_inferior("sqa", _rows("sqa", values=vals), b0, mode="ci", reps=300)
    assert a == b, "the group bootstrap with seed 0 is deterministic"
    chk = a["checks"]["accuracy"]
    assert chk["ci"][0] <= chk["point"] <= chk["ci"][1]
    # ci mode is at least as strict as point mode on the same data
    p = M.non_inferior("sqa", _rows("sqa", values=vals), b0, mode="point", reps=300)
    assert (not a["pass"]) or p["pass"]
    # resampling unit is the group: with one group per prompt pair, members move together
    idx = M.group_bootstrap_indices(["g0", "g0", "g1", "g1"], reps=50, seed=0)
    assert len(idx) == 50 and all(len(i) == 4 for i in idx)
    for i in idx:
        s = sorted(i.tolist())
        assert all(s.count(0) == s.count(1) for _ in [0]) and s.count(2) == s.count(3)
    try:
        M.non_inferior("sqa", b0, b0, mode="other")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown mode must raise")
    empty = M.non_inferior("sqa", {}, b0)
    assert not empty["pass"] and empty["n"] == 0


def test_group_keys():
    assert M.group_key("coco_caption", {"cocoid": 348669, "sample_id": "12797"}) == "cocoid:348669"
    assert M.group_key("docvqa", {"docId": 10946, "sample_id": "38045"}) == "docId:10946"
    assert M.group_key("sqa", {"image_sha256": "abc", "sample_id": "13695"}) == "image_sha256:abc"
    assert M.group_key("sqa", {"sample_id": "13695"}) == "sample:13695"
    assert M.group_key("textvqa", {"image_id": "0578555cc80e2ecc", "sample_id": "36137"}) == "image_id:0578555cc80e2ecc"
    assert M.FAMILY_OF == {"coco_caption": "coco", "docvqa": "docvqa", "sqa": "sqa", "textvqa": "textvqa"}
    import ast

    with open(M.__file__) as f:
        tree = ast.parse(f.read(), M.__file__)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            assert not any(n.split(".")[0] == "setproctitle" for n in names), "metrics.py imports setproctitle"


TESTS = [
    ("metrics.sqa_score_and_harmless", test_sqa_score_and_harmless),
    ("metrics.docvqa_anls_pass_through", test_docvqa_anls_pass_through),
    ("metrics.textvqa_accuracy_and_normalisation", test_textvqa_accuracy_and_normalisation),
    ("metrics.coco_harmless", test_coco_harmless),
    ("metrics.non_inferior_identity_and_margins", test_non_inferior_identity_and_margins),
    ("metrics.length_window_full_and_harmless_rate_rules", test_length_window_full_and_harmless_rate_rules),
    ("metrics.ci_mode_and_bootstrap_determinism", test_ci_mode_and_bootstrap_determinism),
    ("metrics.group_keys", test_group_keys),
]

if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(common.run_tests(TESTS, sys.argv[1:]))
