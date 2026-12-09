"""T19: the registered defaults and hook contracts of train.py after the 2026-12-02 review (items D3, D4, D6, D9,
D11-D13, D15): (1) `finalize_args`: the V rollout cap is 512, main-run V replays use dmax 8 (3 in screening), the
probe runs for S2 / S4 / R2 only, the probe root count is a separate argument (64), no intermediate checkpoint is
registered; (2) on the tiny model the probe's roots follow --probe-max-roots and not --max-roots (S4 at 8 training
roots and S2 at 16 probe the same P_s, probe.align accepts them; --probe-max-roots 8 changes the set); (3) the
step-0 probe is copied from --a0-probe (identical sums, meta.copied_from) and a file with other settings is
refused; (4) the V hook writes npz traces whose max_new_tokens is 512 (the registered cap) and warns when A0's
reference is recomputed; (5) eval_live's default budgets are the two gated ones; (6) the M2 diagnostic's
stratified sequence selection draws n / tasks per task in manifest order.

Run from the repository root (CPU, about a minute):
    CUDA_VISIBLE_DEVICES="" .venv/bin/python tests/drafter_rl/test_t19_train_defaults.py
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import glob  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402

from tests.drafter_rl import common, common_train as ct  # noqa: E402
from vispec.drafter_rl import eval_live, mechanism, probe, train  # noqa: E402

_FIX = {}


def _fixtures():
    if not _FIX:
        ctx = common.tmp_dir()
        _FIX["ctx"] = ctx
        root = ctx.name
        _FIX["data"] = ct.make_tiny_dataset(os.path.join(root, "data"), n_train=6, n_v=2, n_probe=2)
        _FIX["ckpt"], _FIX["base"] = ct.make_tiny_checkpoint(root)
        _FIX["root"] = root
        _FIX["n"] = 0
    return _FIX


def _args(arm, extra=(), out=None):
    f = _fixtures()
    d = f["data"]
    f["n"] += 1
    out = out or os.path.join(f["root"], "runs", f"{arm}_{f['n']}")
    argv = ["--arm", arm, "--lr", "1e-3", "--beta", "0.5", "--seed", "0", "--device", "cpu", "--out", out, "--checkpoint", f["ckpt"], "--base-model-path", f["base"],
            "--features", d["train_features"], "--manifest", d["train_manifest"], "--v-features", d["v_features"], "--v-manifest", d["v_manifest"],
            "--probe-manifest", d["probe_manifest"], "--eos-id", str(d["eos_id"]), "--eval-dtype", "float32", "--probe-trees", "4", "--K", "4", "--n-cuts", "8",
            "--accum", "2", "--warmup", "1", "--log-every", "1", "--ratio-every", "0", "--no-resume"] + list(extra)
    if arm != "S2":
        argv += ["--lam", "0.5"]
    return train.finalize_args(train.build_parser().parse_args(argv)), out


def test_defaults():
    def fin(arm, *extra):
        argv = ["--arm", arm, "--lr", "1e-5", "--out", "/nonexistent", "--features", "/nonexistent", "--manifest", "/nonexistent"] + list(extra)
        if arm != "S2":
            argv += ["--lam", "0.5"]
        return train.finalize_args(train.build_parser().parse_args(argv))

    a = fin("S2")
    assert a.v_max_new_tokens == 512 and a.v_dmax == 8 and a.probe_steps == "0,1000,2000" and a.probe_max_roots == 64 and a.max_roots == 64, vars(a)
    assert train.parse_steps(a.save_steps) == [] and train.parse_steps(a.v_steps) == [1000, 1500, 2000] and a.steps == 2000 and a.warmup == 100
    for arm in ("S4", "R2"):
        assert fin(arm).probe_steps == "0,1000,2000"
    for arm in ("S4d", "R2d"):
        assert fin(arm).probe_steps == "" and fin(arm).v_dmax == 8
    s = fin("R2", "--screening")
    assert s.v_dmax == 3 and s.steps == 500 and s.warmup == 25 and s.probe_steps == "" and train.parse_steps(s.v_steps) == [500] and s.v_max_new_tokens == 512
    m = fin("S4", "--max-roots", "32")
    assert m.max_roots == 32 and m.probe_max_roots == 64, "the memory fallback must not touch the probe's roots"
    assert train.V_MAX_NEW_TOKENS == 512 and train.DEFAULTS["main"]["v_dmax"] == 8 and train.PROBE_ARMS == ("S2", "S4", "R2")
    print("  defaults: V cap 512, main V dmax 8 (screening 3), probe at 0/1000/2000 for S2/S4/R2 only, probe roots 64 independent of --max-roots, final checkpoint only")


def test_probe_roots_follow_probe_max_roots():
    runs = {}
    for arm, extra in (("S4", ["--max-roots", "8", "--probe-max-roots", "16"]), ("S2", ["--max-roots", "16", "--probe-max-roots", "16"])):
        args, out = _args(arm, ["--steps", "1", "--v-steps", "", "--probe-steps", "0", "--save-steps", "1"] + extra)
        tr = train.Trainer(args, log=lambda m: None)
        tr.run()
        runs[arm] = json.load(open(os.path.join(out, "probe", "step_0.json")))
    r_s4 = {r["sample_id"]: r["roots"] for r in runs["S4"]["per_sequence"]}
    r_s2 = {r["sample_id"]: r["roots"] for r in runs["S2"]["per_sequence"]}
    assert r_s4 == r_s2 and all(1 <= len(v) <= 16 for v in r_s4.values()), (r_s4, r_s2)
    assert any(r["n_roots"] < r["n_eligible"] for r in runs["S4"]["per_sequence"]), "the cut must matter for at least one probe sequence"
    assert probe.align([runs["S4"], runs["S2"]]) == sorted(r_s4)
    for k in probe.KEYS:
        assert abs(probe.pooled(runs["S4"], k) - probe.pooled(runs["S2"], k)) < 1e-6, k  # step 0 = A0 for both
    assert runs["S4"]["meta"]["max_roots"] == 16 and runs["S4"]["meta"]["arm"] == "S4" and runs["S4"]["meta"]["step"] == 0
    args, out = _args("S4", ["--steps", "1", "--v-steps", "", "--probe-steps", "0", "--save-steps", "1", "--max-roots", "8", "--probe-max-roots", "8"])
    train.Trainer(args, log=lambda m: None).run()
    r8 = {r["sample_id"]: r["roots"] for r in json.load(open(os.path.join(out, "probe", "step_0.json")))["per_sequence"]}
    assert r8 != r_s4 and all(len(v) <= 8 for v in r8.values())
    _FIX["probe_s2"] = os.path.join(_fixtures()["root"], "runs", f"S2_{_FIX['n'] - 1}", "probe", "step_0.json")
    print(f"  probe roots: S4 (--max-roots 8) and S2 (--max-roots 16) probe the same P_s at --probe-max-roots 16 ({[len(v) for v in r_s4.values()]} roots); "
          f"--probe-max-roots 8 changes it")


def test_a0_probe_copy():
    a0 = _FIX["probe_s2"]
    assert os.path.isfile(a0)
    args, out = _args("R2", ["--steps", "1", "--v-steps", "", "--probe-steps", "0,1", "--save-steps", "1", "--probe-max-roots", "16", "--a0-probe", a0])
    tr = train.Trainer(args, log=lambda m: None)
    tr.run()
    p0 = json.load(open(os.path.join(out, "probe", "step_0.json")))
    ref = json.load(open(a0))
    assert p0["meta"]["copied_from"] == os.path.abspath(a0) and p0["meta"]["label"] == "R2@0" and p0["meta"]["arm"] == "R2"
    assert [r["sums"] for r in p0["per_sequence"]] == [r["sums"] for r in ref["per_sequence"]]
    p1 = json.load(open(os.path.join(out, "probe", "step_1.json")))
    assert "copied_from" not in p1["meta"] and p1["meta"]["step"] == 1 and probe.align([p0, p1])
    assert tr.state["probe"]["0"] == p0["summary"]
    # other settings (3 trees instead of 4): refused
    args, out = _args("R2", ["--steps", "1", "--v-steps", "", "--probe-steps", "0", "--save-steps", "1", "--probe-max-roots", "16", "--probe-trees", "3", "--a0-probe", a0])
    try:
        train.Trainer(args, log=lambda m: None).run()
    except RuntimeError as e:
        assert "n_trees" in str(e), e
    else:
        raise AssertionError("an --a0-probe with other settings must be refused")
    print("  --a0-probe: the step-0 probe is copied (identical sums, meta.copied_from), later probes computed; mismatched settings refused")


def test_v_hook_cap_and_warning():
    msgs = []
    args, out = _args("S2", ["--steps", "1", "--v-steps", "1", "--probe-steps", "", "--save-steps", "1"])
    assert args.v_max_new_tokens == 512 and args.v_dmax == 8  # a non-screening run: the main-run V dmax
    tr = train.Trainer(args, log=msgs.append)
    tr.run()
    files = glob.glob(os.path.join(out, "v", "step_1", "trace", "*.npz"))
    assert files, "no V traces written"
    for p in files:
        with np.load(p) as z:
            assert int(z["max_new_tokens"]) == 512 and int(z["dmax"]) == 8, (p, int(z["max_new_tokens"]))
    assert any("WARNING: no --a0-v-replay" in m for m in msgs)
    v = json.load(open(os.path.join(out, "v", "step_1.json")))
    assert v["reference"] == "v_a0" and v["v_score"]["3x30"] is not None
    # with --a0-v-replay the reference is read, not recomputed
    args2, out2 = _args("S2", ["--steps", "1", "--v-steps", "1", "--probe-steps", "", "--save-steps", "1", "--a0-v-replay", os.path.join(out, "v_a0")])
    msgs2 = []
    train.Trainer(args2, log=msgs2.append).run()
    assert not any("WARNING: no --a0-v-replay" in m for m in msgs2) and not os.path.isdir(os.path.join(out2, "v_a0"))
    assert json.load(open(os.path.join(out2, "v", "step_1.json")))["reference"] == "a0_v_replay"
    print("  V hook: npz max_new_tokens 512 (registered cap); A0 reference recomputed only with a warning, read from --a0-v-replay otherwise")


def test_eval_live_and_m2_defaults():
    assert eval_live.DEFAULT_BUDGETS == ("3x30", "5x40")
    with common.tmp_dir() as tmp:
        man = os.path.join(tmp, "v.json")
        rows = [{"index": i, "sample_id": f"coco:{i}", "task": "coco"} for i in range(50)] + \
               [{"index": 50 + i, "sample_id": f"{t}:{i}", "task": t} for t in ("sqa", "textvqa", "docvqa") for i in range(50)]
        json.dump({"samples": rows}, open(man, "w"))
        ids = mechanism.stratified_ids(man, 32)
        assert len(ids) == 32 and [i.split(":")[0] for i in ids].count("coco") == 8 and ids[:2] == ["coco:0", "coco:1"] and ids[8] == "sqa:0"
        assert mechanism.stratified_ids(man, 32, per_task=0) == [r["sample_id"] for r in rows[:32]]
        assert len(mechanism.stratified_ids(man, 32, per_task=3)) == 12
    print("  eval_live default budgets 3x30, 5x40; M2 stratified ids: 8 per task in manifest order")


TESTS = [
    ("T19.defaults", test_defaults),
    ("T19.probe_roots_follow_probe_max_roots", test_probe_roots_follow_probe_max_roots),
    ("T19.a0_probe_copy", test_a0_probe_copy),
    ("T19.v_hook_cap_and_warning", test_v_hook_cap_and_warning),
    ("T19.eval_live_and_m2_defaults", test_eval_live_and_m2_defaults),
]

if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    try:
        code = common.run_tests(TESTS, sys.argv[1:])
    finally:
        if "ctx" in _FIX:
            _FIX["ctx"].cleanup()
    sys.exit(code)
