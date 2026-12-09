"""Smoke test of vispec.drafter_rl.probe and vispec.drafter_rl.mechanism on the tiny model (CPU):
the probe's common random numbers (the same checkpoint twice gives identical J_beta; a perturbed
checkpoint differs), the rise / bootstrap machinery of the mechanics check (zero difference and zero SE
for identical arms; finite values otherwise), root sampling (P_s rule), the M2 diagnostic's outputs
(finite cosines in [-1, 1], SNR > 0, advantage share in [0, 1]), and both command lines with --tiny.

Run from the repository root (CPU, a couple of minutes):
    CUDA_VISIBLE_DEVICES="" .venv/bin/python tests/drafter_rl/test_probe_mechanism_tiny.py
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import copy  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from tests.drafter_rl import common  # noqa: E402
from vispec.drafter_rl import mechanism, probe, tree  # noqa: E402


def _samples(n=4):
    model = common.tiny_model(0)
    out = []
    for i in range(n):
        seq = common.make_sequence(model, prompt_seed=i, prompt_len=20 + i, n_new=30 + 3 * i, image_span=(5, 12) if i % 2 == 0 else None)
        seq.sample.meta["sample_id"] = f"tiny-{i}"
        out.append((f"tiny-{i}", seq.sample))
    return model, out


def test_root_sampling_rule():
    el = list(range(100, 100 + 70))
    r = tree.sample_roots(el, "coco:1", seed=0, epoch=0, max_roots=64, block=8)
    assert len(r) in (64, 62) and r == sorted(r) and set(r) <= set(el)  # 8 of 9 blocks (the last block holds 6 roots)
    assert tree.sample_roots(el[:64], "coco:1") == el[:64] and tree.sample_roots([], "x") == []
    assert tree.sample_roots(el, "coco:1", 0, 0) == r, "deterministic"
    assert tree.sample_roots(el, "coco:1", 0, 1) != r or tree.sample_roots(el, "coco:2", 0, 0) != r
    assert tree.hash64("coco:1") == tree.hash64("coco:1") and tree.hash64("coco:1") != tree.hash64("coco:2")
    model, samples = _samples(1)
    sid, s = samples[0]
    el = tree.eligible_roots(s)
    assert el.tolist() == list(range(s.n, s.N - 1)) if not bool(s.loop_mask.any()) else bool((el < s.N - 1).all())
    print(f"  P_s rule: 70 eligible roots -> {len(r)} sampled in {len(r) // 8 + (len(r) % 8 > 0)} blocks; eligible roots of a tiny sequence: {int(el.numel())}")


def test_probe_crn_and_mechanics():
    model, samples = _samples(4)
    layer, W = model.spec_layer, model.base_model.lm_head.weight.detach()
    kw = dict(D=3, T=30, beta=0.5, n_trees=4, seed=20261130, log=None)
    a0 = probe.run_probe(layer, W, samples, **kw)
    again = probe.run_probe(layer, W, samples, **kw)
    assert a0["summary"]["n_roots"] > 0 and a0["summary"]["n_sequences"] == 4
    for k in probe.KEYS:
        assert probe.pooled(a0, k) == probe.pooled(again, k), f"{k}: not reproducible with common random numbers"
    assert all(np.isfinite(v) for r in a0["per_sequence"] for v in r["J_beta"] + r["A_tilde"] + r["A_det"])
    # a perturbed drafter (a stand-in for a trained checkpoint) sees the same Gumbel draws and the same roots
    pert = copy.deepcopy(layer)
    with torch.no_grad():
        pert.fc.weight.add_(0.05 * torch.randn(pert.fc.weight.shape, generator=torch.Generator().manual_seed(1)))
    arm = probe.run_probe(pert, W, samples, **kw)
    assert probe.align([a0, arm]) == [s for s, _ in samples]
    mech = probe.mechanics(a0, {"S2": again, "R2": arm, "S4": arm}, n_boot=200, seed=1)
    v = mech["verdicts"]
    assert set(v) == {"M-R2", "M-S4"}
    bk = mech["by_key"]["J_beta"]
    assert abs(bk["rise_points"]["S2"]) < 1e-9 and bk["rise_se_points"]["S2"] < 1e-9, "identical arms must have a zero rise and zero SE"
    assert np.isfinite(bk["rise_points"]["R2"]) and bk["rise_se_points"]["R2"] >= 0
    pair = bk["pairs"]["R2-S2"]
    assert abs(pair["diff_points"] - bk["rise_points"]["R2"]) < 1e-9 and np.isfinite(pair["se_points"])
    assert v["M-R2"]["status"] in ("PASS (advantage share not provided)", "FAIL") and v["M-S4"]["status"] in ("PASS", "FAIL")
    mech2 = probe.mechanics(a0, {"S2": again, "R2": arm}, n_boot=50, seed=1, advantage_share={"R2": 0.5})
    assert mech2["verdicts"]["M-S4"]["status"] == "NOT RUN" and mech2["verdicts"]["M-R2"]["advantage_share_ok"] is True
    s = a0["summary"]
    print(f"  probe: {s['n_roots']} roots: A_det {s['A_det']:.3f} J_beta {s['J_beta']:.3f} A_tilde {s['A_tilde']:.3f}; "
          f"perturbed arm rise on J_beta {bk['rise_points']['R2']:+.1f} +- {bk['rise_se_points']['R2']:.1f} points; stop shares {s['stop_shares']}")


def test_m2_diagnostic():
    model, samples = _samples(2)
    layer, W = model.spec_layer, model.base_model.lm_head.weight.detach()
    res = mechanism.run_m2(layer, W, samples, D=3, T=30, beta=0.5, K=16, group=4, seed=3, log=None)
    for k in ("cos_raw", "rho_half", "cos_disatt", "snr8_batch", "norm_soft", "norm_reinforce"):
        assert k in res and np.isfinite(res[k]), f"{k} missing or not finite"
    assert -1 <= res["cos_raw"] <= 1 and -1 <= res["cos_disatt"] <= 1 and res["norm_soft"] > 0 and res["norm_reinforce"] > 0
    assert res["n_groups"] == 4 and res["snr8_batch"] > 0
    assert 0 <= res["stats"]["advantage_share_K8"] <= 1 and res["stats"]["roots"] > 0
    assert res["meta"]["n_params"] == sum(p.numel() for p in layer.parameters() if p.requires_grad)
    print(f"  M2 (tiny, K=16, groups of 4): cos_raw {res['cos_raw']:.3f}, rho_half {res['rho_half']:.3f}, cos_disatt {res['cos_disatt']:.3f}, "
          f"snr {res['snr8_batch']:.3f}, A_det {res['stats']['A_det_mean']:.3f}, A_sampled {res['stats']['A_sampled_mean']:.3f}, "
          f"advantage share {res['stats']['advantage_share_K8']:.2f}")


def test_command_lines_tiny():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=common.REPO_ROOT)
    with common.tmp_dir() as d:
        a0 = os.path.join(d, "a0.json")
        arm = os.path.join(d, "arm.json")
        mech = os.path.join(d, "mech.json")
        m2 = os.path.join(d, "m2.json")
        cmds = [
            [sys.executable, "-m", "vispec.drafter_rl.probe", "run", "--tiny", "--out", a0, "--n-trees", "3", "--label", "A0"],
            [sys.executable, "-m", "vispec.drafter_rl.probe", "run", "--tiny", "--tiny-perturb", "0.05", "--out", arm, "--n-trees", "3", "--label", "R2@2000"],
            [sys.executable, "-m", "vispec.drafter_rl.probe", "compare", "--a0", a0, "--arm", f"S2={a0}", "--arm", f"R2={arm}", "--arm", f"S4={arm}", "--out", mech, "--n-boot", "100"],
            [sys.executable, "-m", "vispec.drafter_rl.mechanism", "--tiny", "--out", m2, "--K", "8", "--group", "4", "--n-sequences", "2"],
        ]
        for cmd in cmds:
            res = subprocess.run(cmd, cwd=common.REPO_ROOT, env=env, capture_output=True, text=True, timeout=900)
            if res.returncode != 0:
                print(res.stdout[-3000:])
                print(res.stderr[-3000:])
                raise AssertionError(f"command failed: {' '.join(cmd[2:5])}")
        with open(mech) as f:
            m = json.load(f)
        assert "verdicts" in m and "M-R2" in m["verdicts"]
        with open(m2) as f:
            r = json.load(f)
        assert np.isfinite(r["cos_raw"]) and r["meta"]["checkpoint"] == "tiny"
        print(f"  probe run/compare and mechanism --tiny command lines ran; M-R2 {m['verdicts']['M-R2']['status']}, m2 cos_raw {r['cos_raw']:.3f}")


TESTS = [
    ("probe.root_sampling_rule", test_root_sampling_rule),
    ("probe.crn_and_mechanics", test_probe_crn_and_mechanics),
    ("mechanism.m2_tiny", test_m2_diagnostic),
    ("probe_mechanism.command_lines", test_command_lines_tiny),
]

if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(common.run_tests(TESTS, sys.argv[1:]))
