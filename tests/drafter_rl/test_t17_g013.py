"""T17: the G0.13 check (vispec.drafter_rl.g013) on the tiny model (CPU). (1) A control construction whose
numerics equal the deployed builder's (the fp32 tiny drafter with the deployed score rounding, which is a no-op in
fp32) agrees with the deployed topK_genrate trees on 100 % of the eligible roots at 3x30 and 5x40: the per-root
accept comparison (root indexing, simulate.accept_table reading of the dmax capture) is the right one (T3 gives
equal trees). (2) The bf16-autocast training construction and the fp32/TF32 fallback construction run and report
shares in [0, 1] over the same roots; the bf16 share is compared against the registered 98 % threshold through
gate.g0_13 on the written file. (3) The --deployed-replay path (an A0 sequential V replay directory) gives the same
counts as the inline sequential capture; a replay with dmax 3 is refused for 5x40. (4) append_check accumulates the
fallback sequence in gate.py's schema and the command line (--tiny) writes it.

Run from the repository root (CPU, under a minute):
    CUDA_VISIBLE_DEVICES="" .venv/bin/python tests/drafter_rl/test_t17_g013.py
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import json  # noqa: E402
import subprocess  # noqa: E402

import numpy as np  # noqa: E402

from tests.drafter_rl import common, common_train as ct  # noqa: E402
from vispec.drafter_rl import eval_tau, g013, gate, replay, tree  # noqa: E402

CONFIG = os.path.join(common.REPO_ROOT, "vispec_data", "drafter_rl", "gate_config.draft.json")
BUDGETS = [(3, 30), (5, 40)]
_FIX = {}


def _setup():
    if not _FIX:
        layer, head, samples, eos = g013._tiny_setup(3)
        _FIX.update(layer=layer, head=head, W=head.weight.detach(), samples=samples, eos=eos)
    return _FIX


def test_control_construction_equals_deployed():
    f = _setup()
    chk = g013.check(f["layer"], f["W"], f["samples"], BUDGETS, "fp16", model16=f["layer"], W16=f["W"], drafter16=f["layer"], head16=f["head"],
                     eos_id=f["eos"], log=None)
    n_el = sum(int(tree.eligible_roots(s).numel()) for _, s in f["samples"])
    assert n_el > 50, n_el
    for k in ("3x30", "5x40"):
        b = chk["budgets"][k]
        assert b["roots"] == n_el and b["agree"] == b["roots"] and b["share"] == 1.0, (k, b)
    assert chk["construction"] == "fp16" and len(chk["per_sequence"]) == 3
    _FIX["control"] = chk
    print(f"  control (fp32 drafter, rounding a no-op) vs deployed topK_genrate: {n_el}/{n_el} roots agree at 3x30 and 5x40")


def test_bf16_and_fp32_constructions():
    f = _setup()
    out = {}
    for construction in ("bf16", "fp32_tf32"):
        chk = g013.check(f["layer"], f["W"], f["samples"], BUDGETS, construction, drafter16=f["layer"], head16=f["head"], eos_id=f["eos"], log=None)
        for k in ("3x30", "5x40"):
            b = chk["budgets"][k]
            assert b["roots"] == _FIX["control"]["budgets"][k]["roots"] and 0.0 <= b["share"] <= 1.0 and b["agree"] <= b["roots"], (construction, k, b)
            assert all(np.isfinite([r[k]["mean_training"], r[k]["mean_deployed"]]).all() for r in chk["per_sequence"] if r["roots"])
        out[construction] = chk
    _FIX["bf16"], _FIX["fp32_tf32"] = out["bf16"], out["fp32_tf32"]
    cfg = gate.load_config(CONFIG)
    g = gate.g0_13(cfg, {"checks": [out["bf16"]]})
    share_min = min(out["bf16"]["budgets"][k]["share"] for k in ("3x30", "5x40"))
    assert g["status"] == ("PASS" if share_min >= 0.98 else "FAIL"), (g, share_min)
    print("  " + "; ".join(f"{c}: " + ", ".join(f"{k} {out[c]['budgets'][k]['agree']}/{out[c]['budgets'][k]['roots']}" for k in ("3x30", "5x40")) for c in out)
          + f"; gate.g0_13 on the bf16 check: {g['status']}")


def test_deployed_replay_dir_path():
    f = _setup()
    with common.tmp_dir() as tmp:
        feat = os.path.join(tmp, "features")
        ct._write_features(f["samples"], feat)
        rep = os.path.join(tmp, "replay_dmax5")
        replay.replay_set(f["layer"], f["head"], feat, rep, dmax=5, eos_id=f["eos"], max_new_tokens=512, log=None)
        deployed = {b.sample_id: b for b in eval_tau.load_replay_dir(rep)}
        assert set(deployed) == {s for s, _ in f["samples"]}
        chk = g013.check(f["layer"], f["W"], f["samples"], BUDGETS, "bf16", deployed=deployed, eos_id=f["eos"], log=None)
        for k in ("3x30", "5x40"):
            assert chk["budgets"][k] == _FIX["bf16"]["budgets"][k], (k, chk["budgets"][k], _FIX["bf16"]["budgets"][k])
        assert chk["meta"]["deployed"] == "replay dir"
        rep3 = os.path.join(tmp, "replay_dmax3")
        replay.replay_set(f["layer"], f["head"], feat, rep3, dmax=3, eos_id=f["eos"], max_new_tokens=512, log=None)
        dep3 = {b.sample_id: b for b in eval_tau.load_replay_dir(rep3)}
        try:
            g013.check(f["layer"], f["W"], f["samples"], BUDGETS, "bf16", deployed=dep3, eos_id=f["eos"], log=None)
        except ValueError as e:
            assert "dmax" in str(e)
        else:
            raise AssertionError("a dmax-3 replay must be refused for the 5x40 budget")
        chk3 = g013.check(f["layer"], f["W"], f["samples"], [(3, 30)], "bf16", deployed=dep3, eos_id=f["eos"], log=None)
        assert chk3["budgets"]["3x30"] == _FIX["bf16"]["budgets"]["3x30"]
    print("  --deployed-replay (sequential V replay dir, dmax 5) reproduces the inline counts; dmax 3 refused for 5x40, accepted for 3x30")


def test_append_schema_and_cli():
    with common.tmp_dir() as tmp:
        path = os.path.join(tmp, "g013.json")
        g013.append_check(path, _FIX["bf16"])
        data = g013.append_check(path, _FIX["fp32_tf32"])
        assert [c["construction"] for c in data["checks"]] == ["bf16", "fp32_tf32"] and json.load(open(path)) == data
        cfg = gate.load_config(CONFIG)
        g = gate.g0_13(cfg, data)
        assert g["status"] in ("PASS", "FAIL", gate.FALLBACK) and len(g["checks"]) == 2
        # a passing bf16 check first -> PASS with construction bf16; the control check stands in for a passing one
        g2 = gate.g0_13(cfg, {"checks": [dict(_FIX["control"], construction="bf16")]})
        assert g2["status"] == "PASS" and g2["construction"] == "bf16"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=common.REPO_ROOT)
        out = os.path.join(tmp, "cli.json")
        cmd = [sys.executable, "-m", "vispec.drafter_rl.g013", "--tiny", "--out", out, "--construction", "bf16", "--limit", "2"]
        res = subprocess.run(cmd, cwd=common.REPO_ROOT, env=env, capture_output=True, text=True, timeout=900)
        if res.returncode != 0:
            print(res.stdout[-3000:])
            print(res.stderr[-3000:])
            raise AssertionError("g013 --tiny failed")
        d = json.load(open(out))
        assert d["checks"][0]["construction"] == "bf16" and d["checks"][0]["meta"]["n_sequences"] == 2 and "3x30" in d["checks"][0]["budgets"]
    print("  append_check accumulates the fallback sequence in gate.py's schema; `g013 --tiny` command line writes it")


TESTS = [
    ("T17.control_construction_equals_deployed", test_control_construction_equals_deployed),
    ("T17.bf16_and_fp32_constructions", test_bf16_and_fp32_constructions),
    ("T17.deployed_replay_dir_path", test_deployed_replay_dir_path),
    ("T17.append_schema_and_cli", test_append_schema_and_cli),
]

if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(common.run_tests(TESTS, sys.argv[1:]))
