"""killtest.py on synthetic logs (PREREG_draft.md section 10 test_killtest.py): every leaf of the section-6
decision tree is reached (INCOMPLETE, INCONCLUSIVE via G0 and via R8, (i), GRAY-1 and its point decision,
(ii), STAGE-3 PENDING, (iii-a), GRAY-3, (iv), (iii-b) monotone and revisable), the bootstrap is deterministic
with seed 0, the screening selection follows section 4.2, the H_q cross-fit picks on one half and applies to
the other, and the DAgger training rounds run end to end on the tiny model.

    CUDA_VISIBLE_DEVICES="" vispec_data/dvlm/venv/bin/python tests/dvlm/test_killtest.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from tests.dvlm import common  # noqa: E402

import json  # noqa: E402

import numpy as np  # noqa: E402

from vispec.dvlm import killtest as K  # noqa: E402
from vispec.dvlm import run as R  # noqa: E402
from vispec.dvlm import train_clf as TC  # noqa: E402

REPS = 200  # bootstrap resamples in the synthetic tests (2000 in the registered config)
FIELD = {"sqa": "image_sha256", "docvqa": "docId", "textvqa": "image_id", "coco_caption": "cocoid"}
GOOD = {"sqa": "The answer is (A).", "docvqa": "cat", "textvqa": "cat", "coco_caption": "a dog on the grass"}
BAD = {"sqa": "The answer is (B).", "docvqa": "dog", "textvqa": "dog", "coco_caption": "a cat on the grass"}


class FakeChair:
    """CHAIR stand-in: objects {dog, cat, grass}; ground truth {dog, grass} for every image."""

    def score(self, image_id, text):
        words = set(text.lower().replace(".", " ").split())
        mentioned = sorted(words & {"dog", "cat", "grass"})
        gt = {"dog", "grass"}
        hall = [c for c in mentioned if c not in gt]
        return {"mentioned": mentioned, "hallucinated": hall, "gt": sorted(gt), "mentions": len(mentioned),
                "hallucinated_mentions": len(hall), "chair_i": len(hall) / len(mentioned) if mentioned else 0.0,
                "chair_s": int(bool(hall)), "recall": len(set(mentioned) & gt) / len(gt)}


def meta_of(s, i):
    return {"sqa": {"answer": "A", "choices": ["x", "y", "z"]}, "docvqa": {"answers": ["cat"]},
            "textvqa": {"answers": ["cat"] * 10}, "coco_caption": {"cocoid": i}}[s]


def write_arm(runs, s, arm, nfes, bad=None, n_tokens=None, extra=None, n_commits=None):
    """One jsonl of synthetic rows: per prompt i the nfe nfes[i] and a harmful output where bad[i]."""
    rows = []
    for i, nfe in enumerate(nfes):
        if nfe is None:
            continue
        g = f"{FIELD[s]}:{i}"
        r = {"sample_id": f"{s}-{i:03d}", "index": i, "set": s, "arm": arm, "group": g, "half": TC.group_half(g),
             "nfe": float(nfe), "n_tokens": int(n_tokens if n_tokens is not None else 20), "eos_committed": True,
             "window_full": False, "output_text": BAD[s] if (bad is not None and bad[i]) else GOOD[s],
             "score_meta": meta_of(s, i), "n_commits": int(n_commits[i]) if n_commits is not None else int(nfe),
             "forced_steps": 0, "forced_commits": 0}
        if extra:
            r.update(extra(i))
        rows.append(r)
    os.makedirs(R.arm_dir(runs, s, arm), exist_ok=True)
    with open(R.shard_path(runs, s, arm, (0, 1)), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def frac_mask(n, frac, offset=0):
    return [((i + offset) % 10) < round(10 * frac) for i in range(n)]


BASE = {  # set -> parameters (constant NFE per prompt unless a list is given)
    "sqa": {"b0": 100, "o1": 20, "x": {"factor1": (60, 0.0), "thr0.9": (50, 0.0), "topk2": (40, 1.0)}, "anti": (25, 0.5),
            "random": (50, 0.3), "o1plus": 15, "clf": {"a": (18, 0.0), "b": (25, 0.0)}, "o4": {"o4_all_same": (30, 1.0), "o4_c_after": (28, 1.0), "o4_all_after": (40, 1.0)}},
    "docvqa": {"b0": 10, "o1": 3, "x": {"factor1": (8, 0.0), "thr0.9": (6, 0.0), "topk2": (4, 1.0)}, "anti": (3, 0.5),
               "random": (5, 0.3), "clf": {"a": (3.2, 0.0), "b": (4, 0.0)}},
}


def make_world(runs, params, n=20, stage3=True, rounds=(1,), r8_tps=1.2, repeat_bad=None, skip=(), anchor=True):
    for s, p in params.items():
        val = lambda v: v if isinstance(v, list) else [v] * n  # noqa: E731

        def rep(i, s=s):
            out = {"repeat": {"output_identical": not (repeat_bad is not None and i == repeat_bad), "trajectory_identical": True}} if i < 10 else {}
            if anchor and s == "coco_caption" and i == 0:  # the G0(f) anchor (run.py: coco_caption index 0 vs the smoke JSON)
                out["smoke_plain_loop_equal"] = True
            return out

        write_arm(runs, s, "b0", val(p["b0"]), extra=rep)
        if "o1" not in skip:
            write_arm(runs, s, "o1", val(p["o1"]), extra=lambda i: {"replay": {"output_equal": True, "equal_ystar": True, "mismatches": 0}})
        for name, (nfe, bf) in p["x"].items():
            write_arm(runs, s, "x_" + name, val(nfe), bad=frac_mask(n, bf))
        write_arm(runs, s, "anti4", val(p["anti"][0]), bad=frac_mask(n, p["anti"][1]))
        write_arm(runs, s, "random2", val(p["random"][0]), bad=frac_mask(n, p["random"][1], 3))
        if s == "coco_caption":
            nf = val(p["b0"])
            write_arm(runs, s, "c_factor1", nf, n_commits=[int(round(r8_tps * x)) for x in nf])
        if not stage3:
            continue
        for k in rounds:
            for w, (nfe, bf) in p["clf"].items():
                write_arm(runs, s, f"clf_r{k}{w}", val(nfe), bad=frac_mask(n, bf))
        if "o1plus" in p:
            write_arm(runs, s, "o1plus", val(p["o1plus"]))
            for a, (nfe, conv) in p["o4"].items():
                write_arm(runs, s, a, val(nfe), extra=lambda i, c=conv: {"converged": (i % 10) < round(10 * c), "remask_events": 3,
                                                                         "context_value": {"steps_after_wrong_commit": 2, "raised": 1, "fraction": 0.5}})


def analyse(runs, params, n=20, gray1=False, gray3=False, sets=None, long_sets=("sqa",), report_dir=None):
    cfg = K.load_config(overrides={"sets": list(sets or params), "long_sets": list(long_sets),
                                   "n": {"main": n, "controls": n, "repeats": 10, "o1plus": n, "o4": n, "r8": 20},
                                   "boot": {"reps": REPS}})
    cfg["_report_dir"] = report_dir or os.path.join(runs, "no_report")
    data = K.Data(runs, cfg, scorer=K.Scorer(chair=FakeChair()))
    return K.analyse(data, gray1=gray1, gray3=gray3)


def _world(d, params, **kw):
    runs = os.path.join(d, "runs")
    make_world(runs, params, **{k: v for k, v in kw.items() if k in ("n", "stage3", "rounds", "r8_tps", "repeat_bad", "skip", "anchor")})
    return runs


def _copy(p):
    return json.loads(json.dumps(p))


def test_leaf_incomplete_and_stage3_pending():
    with common.tmp_dir() as d:
        rep = analyse(_world(d, BASE, skip=("o1",)), BASE)
        assert rep["decision"]["outcome"] == "INCOMPLETE" and any("o1" in m for m in rep["missing_stage12"]), rep["decision"]
    with common.tmp_dir() as d:
        rep = analyse(_world(d, BASE, stage3=False), BASE)
        assert rep["decision"]["outcome"] == "STAGE-3 PENDING", rep["decision"]
        assert rep["G3"]["refused"] and rep["G1"]["verdict"] == "PASS" and not rep["G2"]["kill"]
        hq = rep["sets"]["sqa"]["Hq"]
        assert hq["choice"] == {"0": "x_thr0.9", "1": "x_thr0.9"}, hq["choice"]  # topk2 is harmful, thr0.9 the cheapest NI


def test_g0d_forced_token_share():
    """PREREG section 12 entry 3: G0(d) uses the share of y*'s tokens that O1 forced (step share reported). sqa O1:
    20 steps per prompt with 2 forced steps (10 % of steps) but 2 of 100 tokens (2 %) keeps O1 in O3; 8 of 100
    tokens (8 %) drops it (recorded, not INCONCLUSIVE)."""
    for forced, n_tok, keep in ((2, 100, True), (8, 100, False)):
        with common.tmp_dir() as d:
            runs = _world(d, BASE)
            path = R.shard_path(runs, "sqa", "o1", (0, 1))
            rows = [json.loads(x) for x in open(path)]
            for r in rows:
                r.update({"forced_steps": 2, "forced_commits": forced, "n_tokens": n_tok})
            with open(path, "w") as f:
                f.write("".join(json.dumps(r) + "\n" for r in rows))
            rep = analyse(runs, BASE)
            g = rep["sets"]["sqa"]["G0"]["d_forced"]
            assert abs(g["frac_steps"] - 0.10) < 1e-9 and abs(g["frac_tokens"] - forced / n_tok) < 1e-9, g
            assert g["pass"] is keep and g["o3_uses_o1"] is keep and rep["sets"]["sqa"]["O3"]["o1_included"] is keep, g
            assert not any("d_forced" in x for x in rep["G0"]["failed"]), rep["G0"]["failed"]


def test_leaf_inconclusive():
    with common.tmp_dir() as d:
        rep = analyse(_world(d, BASE, repeat_bad=3), BASE)
        assert rep["decision"]["outcome"] == "INCONCLUSIVE" and "a_repeat_identical" in " ".join(rep["G0"]["failed"])
    p = _copy(BASE)
    p["docvqa"]["anti"] = (3, 0.0)  # the anti-rule passes non-inferiority -> the criterion does not see harm
    with common.tmp_dir() as d:
        rep = analyse(_world(d, p), p)
        assert rep["decision"]["outcome"] == "INCONCLUSIVE" and "docvqa:c_anti" in rep["G0"]["failed"]
    with common.tmp_dir() as d:  # an O1 replay that ran out of logged steps (review defect 6) fails G0(b)
        runs = _world(d, BASE)
        path = R.shard_path(runs, "sqa", "o1", (0, 1))
        rows = R.read_rows(path)
        rows[4]["replay"] = {"output_equal": False, "equal_ystar": False, "mismatches": 1, "ran_out": True}
        with open(path, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        rep = analyse(runs, BASE)
        assert rep["decision"]["outcome"] == "INCONCLUSIVE" and rep["G0"]["failed"] == ["sqa:b_replay"], rep["G0"]


def test_leaf_kill_i():
    p = _copy(BASE)
    p["sqa"]["o1"], p["docvqa"]["o1"] = 50, 6
    del p["sqa"]["o1plus"]
    with common.tmp_dir() as d:
        rep = analyse(_world(d, p, stage3=False), p)
        assert rep["G1"]["verdict"] == "KILL" and rep["decision"]["outcome"] == "(i)", rep["G1"]


def test_leaf_gray1_and_point_decision():
    p = _copy(BASE)
    p["sqa"]["o1"], p["docvqa"]["o1"] = 40, 5  # Delta_1 20 % and 16.7 %: neither kill nor pass
    del p["sqa"]["o1plus"]
    with common.tmp_dir() as d:
        runs = _world(d, p, stage3=False)
        rep = analyse(runs, p)
        assert rep["decision"]["outcome"] == "GRAY-1", rep["G1"]
        rep = analyse(runs, p, gray1=True)
        assert rep["decision"]["outcome"] == "(i)", rep["G1"]  # decided on the point after the extension
    q = _copy(BASE)  # point >= 30 % on sqa but the lower bound < 15 %: GRAY, then PASS on the point
    q["sqa"]["o1"] = [1, 50, 50, 1, 50, 1, 50, 50, 1, 50]  # 4 of 10 prompts carry the whole saving
    del q["sqa"]["o1plus"]
    with common.tmp_dir() as d:
        runs = _world(d, q, n=10, stage3=False)
        rep = analyse(runs, q, n=10)
        d1 = rep["G1"]["delta1"]["sqa"]
        assert d1["point"] >= 0.30 and d1["ci"][0] < 0.15 and rep["decision"]["outcome"] == "GRAY-1", d1
        rep = analyse(runs, q, n=10, gray1=True)
        assert rep["G1"]["verdict"] == "PASS" and rep["decision"]["outcome"] == "STAGE-3 PENDING", rep["decision"]


def test_leaf_ii_rule_suffices():
    p = _copy(BASE)
    p["sqa"]["x"]["thr0.9"], p["sqa"]["o1"] = (20, 0.0), 10
    p["docvqa"]["x"]["thr0.9"], p["docvqa"]["o1"] = (4, 0.0), 2
    del p["sqa"]["o1plus"]
    with common.tmp_dir() as d:
        rep = analyse(_world(d, p, stage3=False), p)
        assert rep["G1"]["verdict"] == "PASS" and rep["G2"]["capture_H"]["point"] >= 0.85, rep["G2"]
        assert rep["decision"]["outcome"] == "(ii)"


def test_leaf_iiia_gray3_iv():
    with common.tmp_dir() as d:
        rep = analyse(_world(d, BASE), BASE)
        assert rep["G3"]["capture_clf"]["point"] >= 0.85 and rep["decision"]["outcome"] == "(iii-a)", rep["G3"]["capture_clf"]
        assert rep["clf_choice"]["sets"]["sqa"]["choice"] == {"0": "a", "1": "a"}
        # review defect 12 readout: capture without the cross-fit choice (theta fixed to a / b) brackets the chosen one
        fx = rep["G3"]["capture_clf_fixed_theta"]
        assert abs(fx["a"] - rep["G3"]["capture_clf"]["point"]) < 1e-12 and fx["b"] < fx["a"], fx
        assert rep["G3"]["clf"]["sqa"]["nfe_fixed_theta"] == {"a": 18.0, "b": 25.0}
    p = _copy(BASE)
    p["sqa"]["clf"], p["docvqa"]["clf"] = {"a": (28, 0.0), "b": (35, 0.0)}, {"a": (4.2, 0.0), "b": (5, 0.0)}
    with common.tmp_dir() as d:
        runs = _world(d, p, rounds=(1, 2))
        rep = analyse(runs, p)
        c = rep["G3"]["capture_clf"]["point"]
        assert 0.60 <= c < 0.85 and rep["decision"]["outcome"] == "GRAY-3", c
        rep = analyse(runs, p, gray3=True)
        assert rep["G3"]["round"] == 2 and rep["decision"]["outcome"] == "(iv)", rep["G3"]["verdict"]


def test_leaf_iiib_monotone_and_revisable():
    p = _copy(BASE)
    p["sqa"]["clf"], p["docvqa"]["clf"] = {"a": (50, 0.0), "b": (55, 0.0)}, {"a": (6, 0.0), "b": (7, 0.0)}
    with common.tmp_dir() as d:
        rep = analyse(_world(d, p), p)
        S = rep["G3"]["S"]["sqa"]
        assert abs(S["point"] - 0.25) < 1e-9 and S["ci"][0] > 0 and rep["G3"]["verdict"] == "RL", rep["G3"]
        assert rep["decision"]["outcome"] == "(iii-b)" and rep["decision"]["branch"] == "monotone", rep["decision"]
    q = _copy(p)
    q["sqa"]["o4"]["o4_c_after"] = (10, 0.95)
    with common.tmp_dir() as d:
        rep = analyse(_world(d, q), q)
        assert rep["decision"]["outcome"] == "(iii-b)" and rep["decision"]["branch"] == "revisable", rep["G4"]
    q["sqa"]["o4"]["o4_c_after"] = (10, 0.8)  # fast but converges on < 90 %: stays monotone
    with common.tmp_dir() as d:
        assert analyse(_world(d, q), q)["decision"]["branch"] == "monotone"
    # review defect 2 / PREREG section 12 entry 2 amendment A: only the deciding arm (g4.arms = o4_c_after) sets the
    # branch; the report-only O4-all arms (same_forward, after_next_forward) that would pass the thresholds do not
    r = _copy(p)
    r["sqa"]["o4"]["o4_all_same"] = (10, 1.0)
    r["sqa"]["o4"]["o4_all_after"] = (10, 1.0)
    with common.tmp_dir() as d:
        rep = analyse(_world(d, r), r)
        g4 = rep["G4"]
        assert g4["decided_by"] == ["o4_c_after"], g4
        for a in ("o4_all_same", "o4_all_after"):
            assert g4["arms"][f"sqa/{a}"]["registered"] is False, g4
            assert g4["arms"][f"sqa/{a}"]["ratio_o4_o1plus"]["point"] <= 0.8, g4
        assert rep["decision"]["branch"] == "monotone", g4
        assert "cycle_rate_nonconverged" in g4["arms"]["sqa/o4_c_after"] and "forwards_mean" in g4["arms"]["sqa/o4_c_after"]


def test_four_sets_with_coco_and_r8():
    p = _copy(BASE)
    p["sqa"]["clf"], p["docvqa"]["clf"] = {"a": (50, 0.0), "b": (55, 0.0)}, {"a": (6, 0.0), "b": (7, 0.0)}
    p["textvqa"] = _copy(p["docvqa"])
    p["coco_caption"] = _copy(p["sqa"])
    p["coco_caption"]["x"]["topk2"] = (40, 0.3)  # 30 % new hallucinations: beyond the 10-point coco margin
    p["coco_caption"]["x"]["factor1"] = (45, 0.1)  # 10 % harmful (prompts 0 and 10): CHAIR_s / recall margins fail
    order = ["coco_caption", "sqa", "docvqa", "textvqa"]
    p = {s: p[s] for s in order}
    with common.tmp_dir() as d:
        rep = analyse(_world(d, p), p, sets=order, long_sets=("coco_caption", "sqa"))
        assert rep["R8"]["applicable"] and rep["R8"]["pass"] and abs(rep["R8"]["tokens_per_step"] - 1.2) < 0.01, rep["R8"]
        hq = rep["sets"]["coco_caption"]["Hq"]
        # the two harmful factor1 prompts (0, 10) both fall in group half 1: factor1 is non-inferior on half 0
        # only, so each half's choice differs and is applied to the other half (cross-fit)
        assert hq["choice"] == {"0": "x_factor1", "1": "x_thr0.9"} and rep["decision"]["outcome"] == "(iii-b)", hq["choice"]
        det = hq["detail"]["1"]["x_factor1"]["checks"]
        assert not det["chair_s"]["pass"] and not det["recall"]["pass"] and det["length_gm"]["pass"], det
        md = K.render(rep)
        assert "decision: (iii-b)" in md and "coco_caption" in md
    with common.tmp_dir() as d:
        rep = analyse(_world(d, p, r8_tps=3.0), p, sets=order, long_sets=("coco_caption", "sqa"))
        assert rep["decision"]["outcome"] == "INCONCLUSIVE" and "R8 calibration" in rep["G0"]["failed"]
    with common.tmp_dir() as d:  # B0 differs from the released plain loop on the smoke prompt (G0 anchor, S7)
        runs = _world(d, p)
        path = R.shard_path(runs, "coco_caption", "b0", (0, 1))
        rows = R.read_rows(path)
        rows[0]["smoke_plain_loop_equal"] = False
        with open(path, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        rep = analyse(runs, p, sets=order, long_sets=("coco_caption", "sqa"))
        assert rep["decision"]["outcome"] == "INCONCLUSIVE" and "coco_caption:f_released_loop" in rep["G0"]["failed"]
    with common.tmp_dir() as d:  # no anchor row at all (smoke JSON missing / coco index 0 not run): review defect 11
        rep = analyse(_world(d, p, anchor=False), p, sets=order, long_sets=("coco_caption", "sqa"))
        f = rep["sets"]["coco_caption"]["G0"]["f_released_loop"]
        assert f["n"] == 0 and f["required"] and not f["pass"], f
        assert rep["decision"]["outcome"] == "INCONCLUSIVE" and rep["G0"]["failed"] == ["coco_caption:f_released_loop"], rep["G0"]
        assert rep["sets"]["sqa"]["G0"]["f_released_loop"] == {"n": 0, "required": False, "pass": True}  # not the anchor set
        assert "| coco_caption |" in K.render(rep)


def test_r8_word_jaccard_alphabetic():
    """Review defect 10: R8's exact-vs-cached word Jaccard is computed over lowercased alphabetic word sets
    (2607.29079), so punctuation does not split words ("bear," == "bear")."""
    a, b = "The bear, with brown fur, walks.", "The bear with brown fur walks"
    assert K._word_jaccard(a, b) == 1.0
    assert abs(K._word_jaccard("A dog on 2 mats.", "a cat on mats") - 3 / 5) < 1e-12  # {a, on, mats} / {a, dog, on, mats, cat}
    assert K._word_jaccard("", "...") == 1.0 and K._word_jaccard("x", "") == 0.0


def test_bootstrap_determinism_seed0():
    q = _copy(BASE)
    q["sqa"]["o1"] = [5 + 2 * i for i in range(20)]
    with common.tmp_dir() as d:
        runs = _world(d, q)
        a = json.dumps(analyse(runs, q), sort_keys=True, default=float)
        b = json.dumps(analyse(runs, q), sort_keys=True, default=float)
        assert a == b
        cfg = K.load_config(overrides={"sets": ["sqa", "docvqa"], "long_sets": ["sqa"], "boot": {"reps": REPS, "seed": 1},
                                       "n": {"main": 20, "controls": 20, "o1plus": 20, "o4": 20}})
        cfg["_report_dir"] = os.path.join(d, "none")
        c = K.analyse(K.Data(runs, cfg, scorer=K.Scorer(chair=FakeChair())))
        assert c["sets"]["sqa"]["delta1"]["ci"] != json.loads(a)["sets"]["sqa"]["delta1"]["ci"]  # the seed is used


def test_screen_selection():
    with common.tmp_dir() as d:
        runs = os.path.join(d, "runs")
        n = 20
        write_arm(runs, "sqa", "b0", [100] * n)
        write_arm(runs, "sqa", "b0_cached", [100] * n, bad=frac_mask(n, 0.1))  # the cache alone: 90 % harmless
        spec = {r: (90 - 3 * k, 0.1) for k, r in enumerate(R.SCREEN_RULES)}
        spec["eb0.1"] = (10, 0.3)  # cheapest but adds harm beyond the 3-point slack
        spec["margin0.5"] = (20, 0.1)
        spec["l2r0.9"] = (25, 0.2)  # 80 % < 87 %: inadmissible
        spec["thr0.95"] = (30, 0.1)
        for r, (nfe, bf) in spec.items():
            write_arm(runs, "sqa", "c_" + r, [nfe] * n, bad=frac_mask(n, bf))
        cfg = K.load_config(overrides={"sets": ["sqa"]})
        sel = K.screen_selection(K.Data(runs, cfg))["sets"]["sqa"]
        assert sel["selected"] == ["factor1", "margin0.5", "thr0.95"], sel["selected"]
        assert not sel["table"]["eb0.1"]["admissible"] and not sel["table"]["l2r0.9"]["admissible"]


def test_config_freeze_roundtrip():
    with common.tmp_dir() as d:
        out = os.path.join(d, "gate_config.json")
        assert K.main(["config", "--out", out]) == 0
        cfg = K.load_config(out)
        assert cfg["g1"]["kill"] == 0.15 and cfg["g3"]["capture_rl"] == 0.60 and cfg["boot"]["reps"] == 2000
        try:
            K.main(["config", "--out", out])
            raise AssertionError("overwrote a frozen config")
        except SystemExit:
            pass
        bad = json.load(open(out))
        bad["margins"]["sqa"]["accuracy"] = -5.0
        json.dump(bad, open(out, "w"))
        try:
            K.load_config(out)
            raise AssertionError("a config that disagrees with metrics.py was accepted")
        except SystemExit:
            pass


def _no_eos_l2r():
    """A legal deployed policy (decode.CommitPolicy): the leftmost eligible position, one per step, never EOS
    (an EOS argmax is replaced by token 5). On a prompt whose y* stops early it commits a non-EOS token at
    y*'s EOS position and goes on, so its later states lie beyond y*'s support (review defect 1)."""
    import torch

    from tests.dvlm import tiny
    from vispec.dvlm import decode as D

    class NoEosL2R(D.CommitPolicy):
        name = "noeos_l2r"

        def select(self, st):
            sel = torch.zeros_like(st.eligible)
            pos = st.eligible.nonzero().flatten()
            sel[pos[0]] = True
            toks = st.x0.clone()
            if int(toks[pos[0]]) == tiny.EOS_ID:
                toks[pos[0]] = 5
            return D.Decision(sel, toks)

    return NoEosL2R()


def _append_clf_row(ctx, arm, i, policy, train_half):
    """A clf-arm row written as run.run_arm writes it (p_ystar logged), produced by ``policy`` on prompt i."""
    src = ctx.src
    b0row, _ = ctx.b0(src.sample_id(i))
    ys = R.ystar_window(b0row, ctx.mask_id, ctx.eos_id)
    res, pol, arrays = R._run_decode(ctx, src.build(i), policy, "exact", ystar=ys)
    row = res.to_json()
    row.update(R._base_fields(ctx, R.arm_info(arm), i, "clf", (0, 1), 0.0))
    row.update(R._decode_summary(res, ctx, pol))
    row["clf"] = {"round": 0, "which": "0", "train_half": int(train_half), "theta": 0.5, "weights": "test", "kind": "test"}
    R.append_row(R.shard_path(ctx.runs, src.set_name, arm, (0, 1)), row, arrays)
    return row


def test_train_rounds_on_tiny_model():
    """DAgger rounds end to end; a deployment that does not stop where y* stops no longer aborts round 1 (its
    beyond-support states are dropped and counted, review defect 1); round 2 (GRAY-3) adds the O1-relabelled
    clf_r1a / clf_r1b states of half-h prompts to the half-h classifier (review defect 4)."""
    from tests.dvlm import tiny
    from tests.dvlm.test_resume import TinySource
    from vispec.dvlm import features as F
    from vispec.dvlm import labels as LB
    from vispec.dvlm import policies as P

    with common.tmp_dir() as d:
        runs = os.path.join(d, "runs")
        model = tiny.tiny_model()
        vc = F.vocab_classes(None, tiny.EOS_ID, vocab_size=64, mask_id=model.mask_id)

        def ctx():
            return R.RunContext(model, TinySource(model, n=8), runs_dir=runs, eos_id=tiny.EOS_ID, stop_sequences=[[tiny.EOS_ID]], vocab_class=vc)

        R.run_stage(ctx(), "b0", ["b0"], n=8, repeats=0)
        R.run_stage(ctx(), "o1", ["o1"], n=8, replay=False)
        R.run_stage(ctx(), "o1plus", ["o1plus"], n=4)
        # the review's pipeline check: legal deployed policies through run._run_decode never make the relabel raise
        c, n_undef = ctx(), 0
        b0rows = R.load_arm_rows(runs, "sqa", "b0")
        for mk in (_no_eos_l2r, lambda: P.RandomKPolicy(2, seed=0), lambda: P.AntiPolicy(4)):
            for i in range(8):
                ys = R.ystar_window(b0rows[c.src.sample_id(i)], model.mask_id, tiny.EOS_ID)
                res, _, arrays = R._run_decode(c, c.src.build(i), mk(), "exact", ystar=ys)
                tr = F.from_decode_log(res.to_json(), arrays, model.mask_id)
                _, keep, st = LB.dagger_relabel(tr, ys.numpy(), mask_id=model.mask_id)
                n_undef += st["n_undefined_states"]
        assert n_undef > 0, "no deployment left y*'s support; the defect-1 path is not exercised"
        cfg = K.load_config(overrides={"sets": ["sqa"], "long_sets": ["sqa"], "mask_id": 63, "eos_id": 62, "clf": {"kind": "logistic"}})
        data = K.Data(runs, cfg)
        s0 = K.train_round(data, 0, vocab_class=vc)
        assert set(s0["sets"]["sqa"]) == {"0", "1"} and all(v["n_units_dagger"] == 0 for v in s0["sets"]["sqa"].values())
        assert K.dagger_arms(0) == [] and K.dagger_arms(1) == ["clf_r0"] and K.dagger_arms(2) == ["clf_r0", "clf_r1a", "clf_r1b"]
        R.run_stage(ctx(), "clf", ["clf_r0"], n=8)
        # prompt 2 is the one whose y* stops early (EOS at 2): its round-0 deployment overshoots y*'s EOS
        c = ctx()
        stopped = [i for i in range(8) if b0rows[c.src.sample_id(i)]["found_stop"]]
        assert stopped, "need a prompt whose y* ends before the window"
        i2 = stopped[0]
        row = _append_clf_row(c, "clf_r0", i2, _no_eos_l2r(), c.src.half(i2))
        assert not row["found_stop"] and row["nfe"] == c.L
        s1 = K.train_round(K.Data(runs, cfg), 1, vocab_class=vc)  # raised ValueError before FIX-1
        assert all(v["n_units_dagger"] > 0 for v in s1["sets"]["sqa"].values()), s1
        h2 = str(c.src.half(i2))
        assert s1["sets"]["sqa"][h2]["n_dagger_undefined_states"] >= c.L - 1 - b0rows[c.src.sample_id(i2)]["stop_position"], s1
        R.run_stage(ctx(), "clf", ["clf_r1a", "clf_r1b"], n=8)
        s2 = K.train_round(K.Data(runs, cfg), 2, vocab_class=vc)
        assert all(v["hidden"] for v in s2["sets"]["sqa"].values()) and s2["dagger_arms"] == K.dagger_arms(2)
        for h in ("0", "1"):
            a, b = s1["sets"]["sqa"][h], s2["sets"]["sqa"][h]
            by = b["n_dagger_trajectories_by_arm"]
            for arm in ("clf_r0", "clf_r1a", "clf_r1b"):  # only half-h prompts, whatever classifier decoded them
                want = sum(1 for r in R.load_arm_rows(runs, "sqa", arm).values() if int(r["half"]) == int(h))
                assert by[arm] == want, (h, arm, by, want)
            assert by["clf_r1a"] > 0 and b["n_units_dagger"] > a["n_units_dagger"], (h, a["n_units_dagger"], b["n_units_dagger"])
            assert b["n_dagger_trajectories"] == sum(by.values()) and b["n_units_oracle"] == a["n_units_oracle"]
        w = TC.ClassifierWeights.load(os.path.join(runs, "clf", "sqa", "r2_h0.npz"))
        assert len(w.feature_names) == F.feature_dim(True, False) and w.theta_a <= w.theta_0 <= w.theta_b
        assert len(R.load_arm_rows(runs, "sqa", "clf_r1a")) == 8


def test_report_readouts_tiny():
    from tests.dvlm import tiny
    from tests.dvlm.test_resume import TinySource
    from vispec.dvlm import census as CEN
    from vispec.dvlm import features as F
    from vispec.dvlm import report as RP

    with common.tmp_dir() as d:
        runs, rdir = os.path.join(d, "runs"), os.path.join(d, "report")
        model = tiny.tiny_model()
        vc = F.vocab_classes(None, tiny.EOS_ID, vocab_size=64, mask_id=model.mask_id)
        os.makedirs(runs, exist_ok=True)
        np.savez_compressed(os.path.join(runs, "vocab_class.npz"), vocab_class=vc)

        def ctx():
            return R.RunContext(model, TinySource(model, n=8), runs_dir=runs, eos_id=tiny.EOS_ID, stop_sequences=[[tiny.EOS_ID]], vocab_class=vc)

        R.run_stage(ctx(), "b0", ["b0"], n=8, repeats=0)
        R.run_stage(ctx(), "o1", ["o1", "x_factor1", "t_b0"], n=8, replay=False)
        R.run_stage(ctx(), "o1plus", ["o1plus", "census"], n=6)
        cfg = K.load_config(overrides={"sets": ["sqa"], "long_sets": ["sqa"], "mask_id": 63, "eos_id": 62})
        ro = RP.readouts(runs, rdir, cfg, r1_on=True, r1_full_hidden=True, max_units=5000)
        d0 = ro["sets"]["sqa"]
        assert {"contraction", "safe"} <= set(d0["R1"]) and "scalars+full_hidden_8steps" in d0["R1"]["contraction"], d0["R1"]
        assert 0.0 <= d0["R1"]["contraction"]["scalars"]["auroc"] <= 1.0
        assert d0["R3"]["n_prompts"] == 6 and set(d0["R3"]["harmless_rate"]) <= set(CEN.RUNS)
        assert d0["R4"]["tokens_per_step"]["o1"] >= 1.0 and d0["R7"]["t_b0"]["mode"] == "cached"
        assert d0["R7"]["t_b0"]["loop_overhead_ms_per_step"] is not None  # review nit 14: logging cost shown apart
        assert d0["R3"]["runs"]["placebo"]["equals_b0_rate"] is not None and "placebo_other" in d0["R3"]["runs"]
        md = RP.render(ro)
        assert "R3 census" in md and "R7 arm" in md


if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    common.limit_threads(1)
    sys.exit(common.run_tests(globals(), sys.argv[1:]))
