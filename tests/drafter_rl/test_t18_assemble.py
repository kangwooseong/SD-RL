"""T18: vispec.drafter_rl.assemble_gate_inputs on synthetic run directories (no model). (1) `mechanics` turns the
runs' probe/step_N.json files and summary.json into gate.py's `quantities` schema (A0 + <arm>@<step>, per-sequence
sums and root counts, R2's advantage share) and gate.mechanics_check computes M-R2 / M-S4 from it (PASS on a
3-point J_beta rise with share 0.3, FAIL on share 0.1); a run whose probe used other roots (the --max-roots
fallback leaking into the probe) or whose step-0 probe differs from A0 is refused. probe.py's own `compare` output
is accepted by gate.py as well. (2) `selection` applies the registered rules: argmax V-score with the 0.3 % tie
rule (smaller LR for S2, smaller lambda for S4 / R2), X* / XD*, the "tree term flat" flag, the beta-fallback
readout, the G0.5 sequential override. (3) `cost` reproduces the prereg's 38.4 GPU-h for stages 2-4 from the
v3 section 11 per-sequence costs and switches to 1,500 / 375 steps above 50 GPU-h.

Run from the repository root (CPU, seconds):
    CUDA_VISIBLE_DEVICES="" .venv/bin/python tests/drafter_rl/test_t18_assemble.py
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import copy  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402

from tests.drafter_rl import common  # noqa: E402
from vispec.drafter_rl import assemble_gate_inputs as agi, gate, probe  # noqa: E402

CONFIG = os.path.join(common.REPO_ROOT, "vispec_data", "drafter_rl", "gate_config.draft.json")
N_SEQ = 64


def _roots(i, k=40, offset=0):
    return list(range(100 + offset + 8 * (i % 3), 100 + offset + 8 * (i % 3) + k))


def make_probe(arm, step, rise, share_noise=0.004, seed=0, roots_offset=0, n_seq=N_SEQ):
    rng = np.random.default_rng(seed + step)
    per = []
    for i in range(n_seq):
        roots = _roots(i, offset=roots_offset)
        base = 2.8 * (1 + 0.1 * np.random.default_rng(i).standard_normal())
        vals = {}
        for k, r in (("A_det", 0.0 if step == 0 else rise / 3), ("J_beta", 0.0 if step == 0 else rise), ("A_tilde", 0.0 if step == 0 else rise * 0.7)):
            v = base * (1 + r + (share_noise * rng.standard_normal() if step else 0.0))
            vals[k] = [float(v)] * len(roots)
        per.append({"sample_id": f"coco:{i}", "n": 50, "m": 120, "roots": roots, "n_roots": len(roots), "A_det": vals["A_det"], "J_beta": vals["J_beta"],
                    "A_tilde": vals["A_tilde"], "causes": [0] * len(roots), "sums": {k: float(sum(v)) for k, v in vals.items()}, "n_eligible": 100})
    res = {"meta": {"label": f"{arm}@{step}", "arm": arm, "step": step, "budget": "3x30", "D": 3, "T": 30, "beta": 0.5, "n_trees": 16, "seed": 20261130,
                    "root_seed": 0, "epoch": 0, "max_roots": 64, "n_sequences": n_seq}, "per_sequence": per}
    res["summary"] = probe.summary(res)
    return res


def make_run(root, arm, rise, share=None, v_scores=None, lr=1e-5, lam=None, steps=(0, 1000, 2000), screening=False, rescued=False, ratio0=0.4):
    d = os.path.join(root, arm if not screening else f"{arm}_{lr}_{lam}")
    os.makedirs(os.path.join(d, "probe"), exist_ok=True)
    for st in steps:
        with open(os.path.join(d, "probe", f"step_{st}.json"), "w") as f:
            json.dump(make_probe(arm, st, rise * (st / 2000.0)), f)
    summary = {"arm": arm, "lr": lr, "lam": lam, "beta": 0.5, "steps": 500 if screening else 2000, "screening": screening, "attempt": 2 if rescued else 1,
               "rescued": rescued, "advantage_share_first_100": share, "v_scores": {str(k): v for k, v in (v_scores or {}).items()},
               "final_fingerprint": f"fp-{arm}-{lr}-{lam}", "seed_variance": "not estimated"}
    with open(os.path.join(d, "summary.json"), "w") as f:
        json.dump(summary, f)
    with open(os.path.join(d, "train_log.jsonl"), "w") as f:
        f.write(json.dumps({"step": 1, "loss": 1.0, "ratio": {"term_over_s2": ratio0}}) + "\n")
    os.makedirs(os.path.join(d, "ckpt", "final"), exist_ok=True)
    return d


def test_mechanics_assembly():
    cfg = gate.load_config(CONFIG)
    with common.tmp_dir() as tmp:
        runs = {"S2": make_run(tmp, "S2", 0.0), "S4": make_run(tmp, "S4", 0.02), "R2": make_run(tmp, "R2", 0.03, share=0.3)}
        out = agi.assemble_mechanics(runs, log=None)
        q = out["quantities"]
        assert set(q) == {"A_det", "J_beta", "A_tilde"} and set(q["J_beta"]) == {"A0", "S2@1000", "S2@2000", "S4@1000", "S4@2000", "R2@1000", "R2@2000"}
        assert len(q["J_beta"]["A0"]["sum"]) == N_SEQ and q["J_beta"]["A0"]["n_roots"] == [40] * N_SEQ and out["advantage_share_first_100"] == {"R2": 0.3}
        assert all(v["equal"] for v in out["step0_checks"].values()) and out["preview"]["verdicts"]["M-R2"]["status"] == "PASS"
        m = gate.mechanics_check(cfg, out)
        d = m["diffs"]["J_beta"]
        assert d["status"] == "COMPUTED" and d["pair"] == "R2@2000 - S2@2000" and abs(d["diff_points"] - 3.0) < 0.6 and d["n_boot"] == 2000, d
        assert m["status"] == "PASS" and m["m_s4"]["status"] == "PASS", m
        # share below 15 %: FAIL
        with open(os.path.join(runs["R2"], "summary.json")) as f:
            s = json.load(f)
        s["advantage_share_first_100"] = 0.1
        with open(os.path.join(runs["R2"], "summary.json"), "w") as f:
            json.dump(s, f)
        m = gate.mechanics_check(cfg, agi.assemble_mechanics(runs, log=None))
        assert m["status"] == "FAIL" and m["m_r2"]["share_ok"] is False
        # --steps restricts the checkpoints; --a0 from a probe.py run of A0 (identical content) is accepted
        a0_path = os.path.join(tmp, "a0.json")
        with open(a0_path, "w") as f:
            json.dump(dict(make_probe("A0", 0, 0.0), meta={"label": "A0", "step": 0, "budget": "3x30", "beta": 0.5}), f)
        out2 = agi.assemble_mechanics(runs, a0_path=a0_path, steps=[2000], log=None)
        assert set(out2["quantities"]["A_tilde"]) == {"A0", "S2@2000", "S4@2000", "R2@2000"} and out2["sources"]["A0"] == a0_path
        # the probe of R2 ran with other roots (the --max-roots 32 fallback leaking into the probe): refused
        bad = copy.deepcopy(runs)
        bad["R2"] = make_run(os.path.join(tmp, "bad"), "R2", 0.03, share=0.3)
        for st in (0, 1000, 2000):
            with open(os.path.join(bad["R2"], "probe", f"step_{st}.json"), "w") as f:
                json.dump(make_probe("R2", st, 0.03 * st / 2000, roots_offset=4), f)
        try:
            agi.assemble_mechanics(bad, log=None)
        except ValueError as e:
            assert "roots" in str(e) or "step-0" in str(e), e
        else:
            raise AssertionError("different probe roots must be refused")
        # a step-0 probe that does not equal A0's (other beta / trees): refused
        bad2 = copy.deepcopy(runs)
        bad2["S4"] = make_run(os.path.join(tmp, "bad2"), "S4", 0.02)
        with open(os.path.join(bad2["S4"], "probe", "step_0.json"), "w") as f:
            json.dump(make_probe("S4", 0, 0.0, seed=7, share_noise=0.1), f)
        p0 = json.load(open(os.path.join(bad2["S4"], "probe", "step_0.json")))
        p0["per_sequence"][0]["sums"]["J_beta"] += 1.0
        with open(os.path.join(bad2["S4"], "probe", "step_0.json"), "w") as f:
            json.dump(p0, f)
        try:
            agi.assemble_mechanics(bad2, log=None)
        except ValueError as e:
            assert "step-0" in str(e)
        else:
            raise AssertionError("a step-0 probe that differs from A0 must be refused")
        # probe.py compare output (with the quantities block) is accepted by gate.py directly
        a0 = make_probe("A0", 0, 0.0)
        arms = {"S2@2000": make_probe("S2", 2000, 0.0), "S4@2000": make_probe("S4", 2000, 0.02), "R2@2000": make_probe("R2", 2000, 0.03)}
        cmp_out = probe.mechanics(a0, arms, n_boot=200, advantage_share={"R2": 0.3})
        assert "quantities" in cmp_out and set(cmp_out["quantities"]["J_beta"]) == {"A0", "S2@2000", "S4@2000", "R2@2000"}
        assert cmp_out["verdicts"]["M-R2"]["pair"] == "R2@2000-S2@2000" and cmp_out["verdicts"]["M-R2"]["status"] == "PASS"
        m = gate.mechanics_check(cfg, cmp_out)
        assert m["status"] == "PASS" and m["diffs"]["J_beta"]["status"] == "COMPUTED"
        # the command line
        out_path = os.path.join(tmp, "mech.json")
        argv = ["mechanics", "--out", out_path] + [f"--run={a}={d}" for a, d in runs.items()]
        assert agi.main(argv) == 0 and set(json.load(open(out_path))["quantities"]["J_beta"]) == set(q["J_beta"])
    print("  mechanics: quantities schema from run dirs -> gate M-R2 PASS / FAIL; root and step-0 mismatches refused; probe compare output accepted; CLI")


def test_selection_rules():
    with common.tmp_dir() as tmp:
        scr = {"S2": [agi.run_record(make_run(tmp, "S2", 0, v_scores={500: {"3x30": 1.010}}, lr=3e-6, screening=True), "lr3e-6"),
                      agi.run_record(make_run(tmp, "S2", 0, v_scores={500: {"3x30": 1.012}}, lr=1e-5, screening=True), "lr1e-5")],
               "S4": [agi.run_record(make_run(tmp, "S4", 0, v_scores={500: {"3x30": 1.020}}, lr=3e-6, lam=0.5, screening=True), "lam0.5"),
                      agi.run_record(make_run(tmp, "S4", 0, v_scores={500: {"3x30": 1.030}}, lr=3e-6, lam=2.0, screening=True), "lam2")],
               "R2": [agi.run_record(make_run(tmp, "R2", 0, share=0.12, v_scores={500: {"3x30": 1.011}}, lr=3e-6, lam=0.5, screening=True), "lam0.5"),
                      agi.run_record(make_run(tmp, "R2", 0, share=0.4, v_scores={500: {"3x30": 1.005}}, lr=3e-6, lam=2.0, screening=True), "lam2")]}
        main = {"S2": agi.run_record(make_run(tmp, "S2", 0, v_scores={1000: {"3x30": 1.0, "5x40": 1.0}, 2000: {"3x30": 1.02, "5x40": 1.02}}, lr=3e-6), "S2"),
                "S4": agi.run_record(make_run(tmp, "S4", 0, v_scores={2000: {"3x30": 1.03, "5x40": 1.03}}, lr=3e-6, lam=2.0), "S4"),
                "R2": agi.run_record(make_run(tmp, "R2", 0, share=0.3, v_scores={2000: {"3x30": 1.025, "5x40": 1.02}}, lr=3e-6, lam=0.5), "R2"),
                "S4d": agi.run_record(make_run(tmp, "S4d", 0, v_scores={2000: {"3x30": 1.0, "5x40": 1.04}}, lr=3e-6, lam=2.0), "S4d"),
                "R2d": agi.run_record(make_run(tmp, "R2d", 0, share=0.3, v_scores={2000: {"3x30": 1.0, "5x40": 1.035}}, lr=3e-6, lam=0.5), "R2d")}
        sel = agi.assemble_selection(scr, main, log=None)
        assert sel["screening"]["S2"]["selected"] == "lr3e-6", sel["screening"]["S2"]["rule"]  # 1.012 vs 1.010: within 0.3 % -> the smaller LR
        assert sel["screening"]["S4"]["selected"] == "lam2"  # 1.030 vs 1.020: 1 % apart -> the argmax
        assert sel["screening"]["R2"]["selected"] == "lam0.5" and sel["screening"]["R2"]["flat_flag"] is True and sel["screening"]["S4"]["flat_flag"] is False
        assert sel["flat_flags"] == {"S4": False, "R2": True} and sel["screening"]["R2"]["label"] == "tree term flat at this lambda"
        assert sel["beta_fallback"]["triggered"] is True and sel["beta_fallback"]["first_r2_trial"] == "lam0.5" and sel["beta_fallback"]["advantage_share_first_100"] == 0.12
        assert sel["x_star"] == "S4" and sel["xd_star"] == "S4d" and sel["v_scores"] == {"S2": 1.02, "S4": 1.03, "R2": 1.025, "S4d": 1.0, "R2d": 1.0}
        assert sel["v_scores_5x40"]["R2d"] == 1.035 and sel["checkpoint_hashes"]["R2"] == "fp-R2-3e-06-0.5" and sel["g05_sequential_vscore"] == []
        assert main["S2"]["v_step"] == 2000 and main["S2"]["ratio_step0"] == 0.4 and main["S2"]["final_checkpoint"]
        sel2 = agi.assemble_selection(scr, main, g05_sequential={"R2": 1.035}, log=None)
        assert sel2["x_star"] == "R2" and sel2["g05_sequential_vscore"] == ["R2"] and sel2["main"]["R2"]["v_score_batched"] == 1.025
        # the tie rule is relative and one-sided: a trial 0.31 % below the best is not a tie
        pick, _ = agi.select_trial([{"label": "a", "lr": 1e-5, "v_score": 1.0131}, {"label": "b", "lr": 3e-6, "v_score": 1.010}], "S2")
        assert pick["label"] == "a"
        # the gate reads the file
        out = os.path.join(tmp, "selection.json")
        argv = ["selection", "--out", out] + [f"--screening={a}:{t['label']}={t['out']}" for a, ts in scr.items() for t in ts] + [f"--main={a}={r['out']}" for a, r in main.items()]
        assert agi.main(argv) == 0
        cfg = gate.load_config(CONFIG)
        g = gate.g0_5(cfg, {"compare": {"g05:R2": {"budgets": {"3x30": {"share": 0.95}}}}}, json.load(open(out)), ["R2"])
        assert g["per_arm"]["R2"]["status"] == "FAIL"
    print("  selection: tie rule (0.3 %, smaller LR / lambda), flat flag, beta fallback readout, X* / XD*, G0.5 override, CLI")


def test_cost_projection():
    per = {"S2": 0.35, "S4": 0.70, "R2": 2.30, "S4d": 0.90, "R2d": 3.61}  # v3 section 11 per-sequence costs
    c = agi.cost_projection(per)
    assert abs(c["total_stages_2_to_4_gpu_h"] - 38.4) < 0.3, c["total_stages_2_to_4_gpu_h"]
    assert abs(c["stage3_gpu_h"] - 27.7) < 0.3 and abs(c["stage2_gpu_h"] - 6.1) < 0.2 and not c["overrun"] and c["steps_to_use"] == {"main": 2000, "screening": 500}
    c2 = agi.cost_projection({k: 2 * v for k, v in per.items()})
    assert c2["overrun"] and c2["steps_to_use"] == {"main": 1500, "screening": 375} and c2["if_overrun"]["projected_total_gpu_h"] < c2["total_stages_2_to_4_gpu_h"]
    c3 = agi.cost_projection({"S2": 0.35})
    assert c3["measured_arms"] == ["S2"] and c3["per_arm"]["R2"]["seconds_per_sequence"] is None
    with common.tmp_dir() as tmp:
        d = os.path.join(tmp, "smoke_S2")
        os.makedirs(d)
        json.dump({"seconds_per_step": 2.1, "effective_batch": 6}, open(os.path.join(d, "summary.json"), "w"))
        out = os.path.join(tmp, "cost.json")
        assert agi.main(["cost", f"--smoke=S2={d}", "--out", out]) == 0 and abs(json.load(open(out))["per_arm"]["S2"]["seconds_per_sequence"] - 0.35) < 1e-9
    print(f"  cost: v3 section 11 costs -> {c['total_stages_2_to_4_gpu_h']:.1f} GPU-h (registered 38.4); 2x costs -> overrun, 1,500 / 375 steps")


TESTS = [
    ("T18.mechanics_assembly", test_mechanics_assembly),
    ("T18.selection_rules", test_selection_rules),
    ("T18.cost_projection", test_cost_projection),
]

if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(common.run_tests(TESTS, sys.argv[1:]))
