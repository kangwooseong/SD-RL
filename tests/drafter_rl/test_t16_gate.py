"""T16: gate.py dry run on synthetic inputs (no model). Builds eval_tau-shaped results with chosen per-set
effects and checks that the mechanical rules of PREREG v3 sections 8.1-8.5 (gate_config.draft.json) give
GO-candidate, GRAY, KILL (with KILL-strong), GRAY 'tree PG not effective', NO-HEADROOM, INCONCLUSIVE, the
live endpoint after a G0.8 failure, the depth route (GO-D with the speed qualifier, KILL-D), the mechanism
signature, the tau^-last sensitivity flags, the mechanics check from per-sequence probe values (bootstrap
SE) and from precomputed rises, INCONCLUSIVE on a missing or schema-less mechanics input (review D1) and the
acceptance of probe.py's compare output, pair inversion, G0.6 / G0.13 / hygiene / losslessness readers, the code
hash, the test runner (on T12) and the three output files.

Run from the repository root (CPU, seconds):
    CUDA_VISIBLE_DEVICES="" .venv/bin/python tests/drafter_rl/test_t16_gate.py
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import copy  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402

import numpy as np  # noqa: E402

from tests.drafter_rl import common  # noqa: E402
from vispec.drafter_rl import gate  # noqa: E402
from vispec.motivation.store import read_json, write_json  # noqa: E402

CONFIG = os.path.join(common.REPO_ROOT, "vispec_data", "drafter_rl", "gate_config.draft.json")
SETS = ["coco_caption", "sqa", "textvqa", "docvqa"]
BUDGETS = ["3x30", "4x30", "5x40", "6x40", "7x50"]
ARMS = ["A0", "S2", "S4", "R2", "S4d", "R2d"]


def _pooled(ds):
    return math.exp(sum(math.log1p(d) for d in ds) / len(ds)) - 1


def pair_entry(deltas, lb_off=0.02, nolast=None):
    """deltas: {set: delta} (every budget) or {set: {budget: delta}}; nolast: {set: delta} overrides tau^-last."""
    entry = {"per_set": {}, "pool": {}, "holm": {}}
    for s in SETS:
        entry["per_set"][s] = {}
        for k in BUDGETS:
            d = deltas[s][k] if isinstance(deltas[s], dict) else deltas[s]
            dn = (nolast or {}).get(s, d)
            entry["per_set"][s][k] = {"delta": d, "lb": d - lb_off, "ub": d + lb_off, "G": d / 2, "bca_lb": d - lb_off, "bca_ub": d + lb_off,
                                      "nolast": {"delta": dn, "lb": dn - lb_off, "ub": dn + lb_off}}
    for k in BUDGETS:
        ds = [entry["per_set"][s][k]["delta"] for s in SETS]
        dn = [entry["per_set"][s][k]["nolast"]["delta"] for s in SETS]
        entry["pool"][k] = {"delta_pool": _pooled(ds), "lb": _pooled(ds) - lb_off / 2, "ub": _pooled(ds) + lb_off / 2, "sets": 4,
                            "nolast": {"delta_pool": _pooled(dn), "lb": _pooled(dn) - lb_off / 2, "ub": _pooled(dn) + lb_off / 2}}
    return entry


def synth(pairs, taus=None, live_ratio=None, live_pairs=None, c_diff_points=0.3, hygiene_fail=(), msel=(0.75, 0.55, 0.05), shift=((-0.05, -0.08, -0.02), (0.03, 0.0, 0.06)),
          speed=(0.05, 0.02, 0.08), compare_ok=True):
    ev = {"meta": {"sets": SETS, "arms": ARMS, "budgets": BUDGETS}, "tau": {}, "pairs": {}, "live": {}, "live_pairs": {}, "compare": {}, "hygiene": {},
          "mechanism": {}, "stop_shift": {}, "speed": {"pairs": {}}}
    base = {"coco_caption": 3.29, "sqa": 2.78, "textvqa": 2.94, "docvqa": 2.78}
    for a in ARMS:
        ev["tau"][a] = {}
        for s in SETS:
            t = (taus or {}).get(a, {}).get(s, base[s] * (1.0 if a == "A0" else 1.03))
            ev["tau"][a][s] = {k: {"tau": t * (1 + 0.05 * i), "tau_nolast": t * (1 + 0.05 * i) * 1.01, "zero_cycle_prompts": 20} for i, k in enumerate(BUDGETS)}
    for label, d in pairs.items():
        ev["pairs"][label] = pair_entry(d["deltas"], d.get("lb_off", 0.02), d.get("nolast"))
    for a, per in (live_ratio or {}).items():
        ev["live"][a] = {s: {k: {"replay_over_live": per[s] if not isinstance(per[s], dict) else per[s][k], "tau_live": 3.0, "prompts": 100} for k in ("3x30", "5x40", "7x50")} for s in SETS}
    for label, d in (live_pairs or {}).items():
        e = pair_entry(d["deltas"], d.get("lb_off", 0.02))
        for s in SETS:
            for k in BUDGETS:
                e["per_set"][s][k].pop("nolast")
        for k in BUDGETS:
            e["pool"][k].pop("nolast")
            rep = ev["pairs"].get(label, {}).get("pool", {}).get(k)
            if rep:
                e["pool"][k]["delta_pool_replay"] = rep["delta_pool"]
                e["pool"][k]["abs_diff_points"] = c_diff_points if k == "3x30" else abs(e["pool"][k]["delta_pool"] - rep["delta_pool"]) * 100
        ev["live_pairs"][label] = e
    share = 0.995 if compare_ok else 0.97
    for s in SETS:
        ev["compare"][f"g03:{s}"] = {"common": 100, "trajectory_mismatch": 0, "budgets": {k: {"share": share, "ratio_a_over_b": 1.001, "roots": 5000, "agree": int(5000 * share)} for k in BUDGETS}}
    for a in ARMS:
        ev["compare"][f"g05:{a}"] = {"common": 200, "trajectory_mismatch": 0, "budgets": {k: {"share": 0.999, "ratio_a_over_b": 1.0} for k in BUDGETS}}
        ev["hygiene"][a] = {s: dict({k: {"orphans": 0, "ties": 3 if a in hygiene_fail else 0, "trees": 100} for k in BUDGETS}, trees=100, nonfinite_trees=0) for s in SETS}
    M, N, lb = msel
    ev["mechanism"]["R2:S4@3x30"] = {s: {"M_sel": M, "N_sel": N, "diff": M - N, "lb": lb, "ub": M - N + 0.2, "denominator": 100.0, "denominator_positive": True} for s in SETS}
    ev["mechanism"]["R2:S4@3x30"]["_pooled"] = {"M_sel": M, "N_sel": N, "diff": M - N, "lb": lb, "ub": M - N + 0.2, "denominator": 400.0, "denominator_positive": True, "sets": 4}
    (cd, clb, cub), (md, mlb, mub) = shift
    ev["stop_shift"]["R2:S4@3x30"] = {s: {"cut_or_beam": {"share_x": 0.5 + cd, "share_y": 0.5, "diff": cd, "lb": clb, "ub": cub}, "miss": {"share_x": 0.3 + md, "share_y": 0.3, "diff": md, "lb": mlb, "ub": mub}} for s in SETS}
    ev["stop_shift"]["R2:S4@3x30"]["_pooled"] = dict(ev["stop_shift"]["R2:S4@3x30"][SETS[0]], sets=4)
    sd, slb, sub = speed
    ev["speed"]["pairs"]["R2d@5x40:S4d@5x40"] = {"pool": {"delta_pool": sd, "lb": slb, "ub": sub}, "budgets": {"R2d": "5x40", "S4d": "5x40"}, "per_set": {}}
    return ev


def mech_inputs(r2_rise=0.03, s2_rise=0.0, s4_rise=0.02, noise=0.004, share=0.3, n=64, seed=0):
    """Per-sequence probe sums: 64 sequences, 40 roots each, J_beta / A_tilde / A_det of A0 around 2.8."""
    rng = np.random.default_rng(seed)
    n_roots = [40] * n
    base = 2.8 * 40 * (1 + 0.1 * rng.standard_normal(n))
    q = {}
    for name, rises in (("J_beta", {"S2": s2_rise, "S4": s4_rise, "R2": r2_rise}), ("A_tilde", {"S2": s2_rise, "S4": s4_rise, "R2": r2_rise}), ("A_det", {"S2": 0.01, "S4": 0.01, "R2": 0.01})):
        q[name] = {"A0": {"sum": base.tolist(), "n_roots": n_roots}}
        for arm, r in rises.items():
            for step in (1000, 2000):
                f = r if step == 2000 else r / 2
                q[name][f"{arm}@{step}"] = {"sum": (base * (1 + f + noise * rng.standard_normal(n))).tolist(), "n_roots": n_roots}
    return {"quantities": q, "advantage_share_first_100": {"R2": share}, "n_boot": 500, "seed": 20261130}


def base_inputs(tmp, ev, x_star="S4", xd_star="S4d", mech=None, tests_ok=True, g06=True, g013=True, live=True):
    tests = {"results": {t: {"status": "PASS" if tests_ok or t != "T2" else "FAIL"} for t in list(read_json(CONFIG)["g0"]["g0_1"]["required_tests"]) + list(read_json(CONFIG)["g0"]["g0_1"]["tree_path_tests"])}}
    inputs = {"eval_tau": ev, "tests": tests, "selection": {"x_star": x_star, "xd_star": xd_star, "v_scores": {"S2": 1.02, "S4": 1.03, "R2": 1.025}},
              "mechanics": mech if mech is not None else mech_inputs(), "config_sha256": "deadbeef", "paths": {}}
    if g06:
        d = os.path.join(tmp, "feat_train")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "index.jsonl"), "w") as f:
            for i in range(10):
                f.write(json.dumps({"sample_id": f"t{i}", "m": 300, "mismatch": 1}) + "\n")
        write_json(os.path.join(tmp, "v.json"), {"mismatch": 0, "positions": 20000})
        write_json(os.path.join(tmp, "b1.json"), {"mismatch": 2, "positions": 10000})
        write_json(os.path.join(tmp, "b2.json"), {"mismatch": 1, "positions": 10000})
        inputs["g06"] = {"train": d, "v": os.path.join(tmp, "v.json"), "b": os.path.join(tmp, "b1.json") + "," + os.path.join(tmp, "b2.json")}
    if g013:
        inputs["g013"] = {"checks": [{"construction": "bf16", "budgets": {"3x30": {"agree": 990, "roots": 1000}, "5x40": {"agree": 985, "roots": 1000}}}]}
    if live:
        inputs["live_summaries"] = {a: {"sets": {s: {"3x30": {"lossless": {"compared": 100, "references_disagree": 1, "no_reference": 0,
                                                                                 "divergences": [{"sample_id": "x", "index": 10, "gap": 0.03}] if a == "A0" else []}}} for s in SETS}} for a in ("A0", "S4", "R2")}
    return inputs


GO = {"coco_caption": 0.06, "sqa": 0.07, "textvqa": 0.01, "docvqa": 0.03}
GRAY = {"coco_caption": 0.03, "sqa": 0.025, "textvqa": 0.01, "docvqa": 0.04}
KILL = {"coco_caption": 0.005, "sqa": -0.003, "textvqa": 0.01, "docvqa": 0.008}
A0_PAIRS = {"S4:A0": {"deltas": {s: 0.04 for s in SETS}}, "R2:A0": {"deltas": {s: 0.09 for s in SETS}}, "S2:A0": {"deltas": {s: 0.03 for s in SETS}},
            "S4d:A0": {"deltas": {s: 0.05 for s in SETS}}, "R2d:A0": {"deltas": {s: 0.1 for s in SETS}}, "R2:S2": {"deltas": {s: 0.05 for s in SETS}}, "S4:S2": {"deltas": {s: 0.01 for s in SETS}}}
LIVE_OK = {a: {s: 1.002 for s in SETS} for a in ("A0", "S4", "R2")}


def run(cfg, inputs):
    g = gate.evaluate(cfg, copy.deepcopy(inputs))
    json.dumps(gate._jsonable(g))
    return g


def test_outcomes():
    cfg = gate.load_config(CONFIG)
    with common.tmp_dir() as tmp:
        # GO-candidate (two sets >= +5 % with LB > 0, none < -1 %); G1 PASS; mechanics PASS; depth GO-D + speed-relevant
        ev = synth(dict(A0_PAIRS, **{"R2:S4": {"deltas": GO}, "R2d:S4d": {"deltas": GO}}), live_ratio=LIVE_OK, live_pairs={"R2:S4": {"deltas": GO}})
        g = run(cfg, base_inputs(tmp, ev, x_star="R2", xd_star="R2d"))
        assert g["g0"]["status"] == "PASS" and g["g0"]["required_failed_or_missing"] == [], g["g0"]["required_failed_or_missing"]
        assert g["g0"]["g0_8"]["status"] == "PASS" and g["g0"]["g0_8"]["endpoint"] == {"3x30": "replay", "5x40": "replay"}
        assert g["g0"]["g0_6"]["status"] == "PASS" and abs(g["g0"]["g0_6"]["per_set"]["b"]["rate"] - 3 / 20000) < 1e-12
        assert g["g0"]["g0_13"]["status"] == "PASS" and g["g0"]["lossless"]["status"] == "PASS" and g["g0"]["lossless"]["delta"] == 0.05
        assert g["mechanics"]["status"] == "PASS" and g["mechanics"]["m_s4"]["status"] == "PASS"
        assert g["g1"]["status"] == "PASS" and g["g1"]["arm"] == "R2" and abs(g["g1"]["delta_pool"] - 0.09) < 1e-9
        assert g["g2"]["outcome"] == "GO-candidate" and g["g2"]["sets_go"] == 2 and not g["g2"]["labels"]["strong_go"]
        assert g["depth"]["outcome"] == "GO-D" and g["depth"]["speed_qualifier"]["status"] == "PASS" and g["depth"]["speed_qualifier"]["label"] == "speed-relevant"
        assert g["outcome"]["outcome"] == "GO-candidate" and "depth route: speed-relevant" in g["outcome"]["labels"]
        assert g["signature"]["status"] == "PASS" and g["signature"]["claim_allowed"]
        assert g["sensitivity"]["flags"] == []
        paths = gate.write_outputs(g, os.path.join(tmp, "go"))
        md = open(paths["md"]).read()
        assert "**Outcome: GO-candidate**" in md and gate.INTERVAL_NOTE in md and os.path.exists(paths["decision"])
        assert read_json(paths["decision"])["outcome"] == "GO-candidate" and read_json(paths["json"])["g2"]["outcome"] == "GO-candidate"
        # STRONG-GO label
        ev2 = synth(dict(A0_PAIRS, **{"R2:S4": {"deltas": dict(GO, coco_caption=0.09, sqa=0.085)}, "R2d:S4d": {"deltas": GO}}), live_ratio=LIVE_OK, live_pairs={"R2:S4": {"deltas": GO}})
        g = run(cfg, base_inputs(tmp, ev2, x_star="R2", xd_star="R2d"))
        assert g["outcome"]["outcome"] == "GO-candidate" and "STRONG-GO" in g["outcome"]["labels"]
        # GRAY (no set >= 5 % with LB > 0 twice; not all below 2 %)
        ev = synth(dict(A0_PAIRS, **{"R2:S4": {"deltas": GRAY}, "R2d:S4d": {"deltas": GRAY}}), live_ratio=LIVE_OK, live_pairs={"R2:S4": {"deltas": GRAY}})
        g = run(cfg, base_inputs(tmp, ev))
        assert g["g2"]["outcome"] == "GRAY" and g["outcome"]["outcome"] == "GRAY" and g["depth"]["outcome"] == "GRAY-D" and g["outcome"]["labels"] == []
        assert g["signature"]["conditions"]["depth_margin"]["status"] == "PASS"
        # KILL (+ KILL-strong: pooled UB < +2 %) with G1 PASS and mechanics PASS; depth KILL-D needs G1-D PASS
        ev = synth(dict(A0_PAIRS, **{"R2:S4": {"deltas": KILL, "lb_off": 0.01}, "R2d:S4d": {"deltas": KILL, "lb_off": 0.01}}), live_ratio=LIVE_OK, live_pairs={"R2:S4": {"deltas": KILL}})
        g = run(cfg, base_inputs(tmp, ev))
        assert g["g2"]["outcome"] == "KILL" and g["g2"]["labels"]["kill_strong"] and g["outcome"]["outcome"] == "KILL" and "KILL-strong" in g["outcome"]["labels"]
        assert g["depth"]["outcome"] == "KILL-D" and g["g1_d"]["status"] == "PASS"
        assert "scope" in (g["outcome"]["scope_note"] or "").lower()
        # KILL (a) holds but the mechanics check fails (advantage share 10 %): GRAY 'tree PG not effective'
        g = run(cfg, base_inputs(tmp, ev, mech=mech_inputs(share=0.10)))
        assert g["mechanics"]["status"] == "FAIL" and g["mechanics"]["m_r2"]["share_ok"] is False
        assert g["g2"]["outcome"] == "GRAY" and g["g2"]["kill_blocked_by"] == ["mechanics (M-R2)"] and g["g2"]["labels"]["tree_pg_not_effective"]
        assert g["outcome"]["outcome"] == "GRAY" and "tree PG not effective" in g["outcome"]["labels"] and g["depth"]["outcome"] == "GRAY-D"
        # the mechanics also fail when R2's J_beta rise over S2 is below 1 point / 2 SE
        g = run(cfg, base_inputs(tmp, ev, mech=mech_inputs(r2_rise=0.004)))
        assert g["mechanics"]["m_r2"]["rise_ok"] is False and g["mechanics"]["m_r2"]["share_ok"] is True and g["g2"]["outcome"] == "GRAY"
        # precomputed rises
        g = run(cfg, base_inputs(tmp, ev, mech={"rise_diff": {"J_beta": {"R2@2000 - S2@2000": {"diff_points": 2.5, "se_points": 0.8}}, "A_tilde": {"S4@2000 - S2@2000": {"diff_points": 0.5, "se_points": 0.3}}}, "advantage_share_first_100": {"R2": 0.4}}))
        assert g["mechanics"]["status"] == "PASS" and g["mechanics"]["m_s4"]["status"] == "FAIL" and g["g2"]["outcome"] == "KILL"
        # mechanics missing (review D1): an absent M-R2 is not a failed M-R2, so a KILL-shaped result is neither declared a
        # KILL nor turned into the terminal GRAY: the gate is INCONCLUSIVE until the mechanics file is assembled
        g = run(cfg, base_inputs(tmp, ev, mech={"rise_diff": {"J_beta": {"R2@2000 - S2@2000": {"diff_points": 2.5, "se_points": 0.8}}}}))
        assert g["mechanics"]["m_r2"]["status"] == "MISSING" and g["mechanics"]["status"] == "MISSING" and g["g2"]["outcome"] == "GRAY"
        assert g["outcome"]["outcome"] == "INCONCLUSIVE" and any("mechanics check missing" in r for r in g["outcome"]["inconclusive_reasons"])
        inp = base_inputs(tmp, ev)
        inp["mechanics"] = None
        g = run(cfg, inp)
        assert g["outcome"]["outcome"] == "INCONCLUSIVE" and g["g2"]["kill_blocked_by"] == ["mechanics (M-R2)"] and not g["g2"]["labels"]["tree_pg_not_effective"]
        inp["mechanics"] = {"by_key": {}, "verdicts": {}}  # an old compare output without the quantities block
        g = run(cfg, inp)
        assert g["outcome"]["outcome"] == "INCONCLUSIVE" and "quantities" in g["mechanics"]["detail"]
        # ... also for a GRAY-shaped and a GO-shaped pair: the mechanics input is required by the registered pipeline
        for deltas, g2_out in ((GRAY, "GRAY"), (GO, "GO-candidate")):
            ev_x = synth(dict(A0_PAIRS, **{"R2:S4": {"deltas": deltas}, "R2d:S4d": {"deltas": deltas}}), live_ratio=LIVE_OK, live_pairs={"R2:S4": {"deltas": deltas}})
            inp = base_inputs(tmp, ev_x)
            inp["mechanics"] = None
            g = run(cfg, inp)
            assert g["g2"]["outcome"] == g2_out and g["outcome"]["outcome"] == "INCONCLUSIVE"
        # probe.py's own `compare` output (quantities block, arms keyed <arm>@<step>) is accepted: KILL with a real rise
        from vispec.drafter_rl import probe as probe_mod

        def _probe(rise, seed):
            rng = np.random.default_rng(seed)
            per = []
            for i in range(16):
                roots = list(range(100, 140))
                v = 2.8 * (1 + 0.1 * np.random.default_rng(i).standard_normal()) * (1 + rise + 0.004 * rng.standard_normal())
                per.append({"sample_id": f"s{i}", "roots": roots, "n_roots": 40, "sums": {k: 40 * float(v) for k in probe_mod.KEYS}})
            return {"per_sequence": per, "meta": {}}

        cmp_out = probe_mod.mechanics(_probe(0.0, 0), {"S2@2000": _probe(0.0, 1), "S4@2000": _probe(0.02, 2), "R2@2000": _probe(0.05, 3)}, n_boot=300,
                                      advantage_share={"R2": 0.4})
        g = run(cfg, base_inputs(tmp, ev, mech=cmp_out))
        assert g["mechanics"]["status"] == "PASS" and g["mechanics"]["diffs"]["J_beta"]["pair"] == "R2@2000 - S2@2000" and g["outcome"]["outcome"] == "KILL"
        # NO-HEADROOM: X* = S2 with +1 % (G1 FAIL) and a GRAY pair; with a GO pair the GO-candidate is acted on
        pairs = dict(A0_PAIRS, **{"S2:A0": {"deltas": {s: 0.01 for s in SETS}}, "R2:S4": {"deltas": GRAY}, "R2d:S4d": {"deltas": GRAY}})
        ev = synth(pairs, live_ratio=LIVE_OK, live_pairs={"R2:S4": {"deltas": GRAY}})
        g = run(cfg, base_inputs(tmp, ev, x_star="S2"))
        assert g["g1"]["status"] == "FAIL" and g["outcome"]["outcome"] == "NO-HEADROOM" and g["g2"]["outcome"] == "GRAY"
        ev = synth(dict(pairs, **{"R2:S4": {"deltas": GO}}), live_ratio=LIVE_OK, live_pairs={"R2:S4": {"deltas": GO}})
        g = run(cfg, base_inputs(tmp, ev, x_star="S2"))
        assert g["outcome"]["outcome"] == "GO-candidate" and any("despite NO-HEADROOM" in l for l in g["outcome"]["labels"])
        # KILL (a) with G1 FAIL: no KILL (NO-HEADROOM), KILL blocked by G1
        ev = synth(dict(pairs, **{"R2:S4": {"deltas": KILL}}), live_ratio=LIVE_OK, live_pairs={"R2:S4": {"deltas": KILL}})
        g = run(cfg, base_inputs(tmp, ev, x_star="S2"))
        assert g["outcome"]["outcome"] == "NO-HEADROOM" and g["g2"]["outcome"] == "GRAY" and g["g2"]["kill_blocked_by"] == ["G1"] and not g["g2"]["labels"]["tree_pg_not_effective"]
    print("  GO-candidate / STRONG-GO / GRAY / KILL + KILL-strong / GRAY 'tree PG not effective' / NO-HEADROOM: as registered; "
          "missing mechanics -> INCONCLUSIVE; probe compare output accepted")


def test_g0_endpoints_and_inconclusive():
    cfg = gate.load_config(CONFIG)
    with common.tmp_dir() as tmp:
        pairs = dict(A0_PAIRS, **{"R2:S4": {"deltas": GRAY}, "R2d:S4d": {"deltas": GRAY}})
        # a failed test -> INCONCLUSIVE
        ev = synth(pairs, live_ratio=LIVE_OK, live_pairs={"R2:S4": {"deltas": GRAY}})
        g = run(cfg, base_inputs(tmp, ev, tests_ok=False))
        assert g["g0"]["g0_1"]["status"] == "FAIL" and g["outcome"]["outcome"] == "INCONCLUSIVE" and "g0_1" in g["outcome"]["inconclusive_reasons"]
        # missing G0.6 / G0.13 / live (G0.8) -> INCONCLUSIVE with the reasons listed; the G2 statistics are still computed
        g = run(cfg, base_inputs(tmp, synth(pairs), g06=False, g013=False, live=False))
        assert set(g["outcome"]["inconclusive_reasons"]) >= {"g0_6", "g0_8", "g0_13"} and g["g2"]["outcome"] == "GRAY"
        # G0.3 fails, the trace-mode fallback passes -> PASS (fallback); fails too -> INCONCLUSIVE
        ev = synth(pairs, live_ratio=LIVE_OK, live_pairs={"R2:S4": {"deltas": GRAY}}, compare_ok=False)
        g = run(cfg, base_inputs(tmp, ev))
        assert g["g0"]["g0_3"]["status"] == "FAIL" and g["outcome"]["outcome"] == "INCONCLUSIVE"
        for s in SETS:
            ev["compare"][f"g03trace:{s}"] = {"budgets": {k: {"share": 0.999, "ratio_a_over_b": 1.0005} for k in BUDGETS}}
        g = run(cfg, base_inputs(tmp, ev))
        assert g["g0"]["g0_3"]["status"] == gate.FALLBACK and g["outcome"]["outcome"] == "GRAY"
        # G0.5 failure for an arm -> INCONCLUSIVE unless selection.json records the sequential V-score
        ev = synth(pairs, live_ratio=LIVE_OK, live_pairs={"R2:S4": {"deltas": GRAY}})
        ev["compare"]["g05:R2"]["budgets"]["3x30"]["share"] = 0.95
        g = run(cfg, base_inputs(tmp, ev))
        assert g["g0"]["g0_5"]["status"] == "FAIL" and g["outcome"]["outcome"] == "INCONCLUSIVE"
        inp = base_inputs(tmp, ev)
        inp["selection"]["g05_sequential_vscore"] = ["R2"]
        g = run(cfg, inp)
        assert g["g0"]["g0_5"]["per_arm"]["R2"]["status"] == gate.FALLBACK and g["outcome"]["outcome"] == "GRAY"
        # G0.8 (a) fails at 3x30 (A0 ratio 1.02): live tau is the endpoint; the live pair decides (GO here) while replay says GRAY
        ratio = {a: {s: 1.002 for s in SETS} for a in ("A0", "S4", "R2")}
        ratio["A0"]["sqa"] = {"3x30": 1.02, "5x40": 1.002, "7x50": 1.0}
        ev = synth(pairs, live_ratio=ratio, live_pairs={"R2:S4": {"deltas": GO}, "S4:A0": {"deltas": {s: 0.04 for s in SETS}}})
        g = run(cfg, base_inputs(tmp, ev))
        assert g["g0"]["g0_8"]["budgets"]["3x30"]["status"] == "FAIL" and g["g0"]["g0_8"]["budgets"]["5x40"]["status"] == "PASS"
        assert g["g0"]["g0_8"]["endpoint"] == {"3x30": "live", "5x40": "replay"} and g["outcome"]["outcome"] != "INCONCLUSIVE"
        assert g["g2"]["endpoint"] == "live" and g["g2"]["outcome"] == "GO-candidate" and g["g1"]["endpoint"] == "live" and g["g1"]["status"] == "PASS"
        assert g["depth"]["endpoint"] == "replay" and g["depth"]["outcome"] == "GRAY-D"
        assert "g2_nolast" not in g["sensitivity"]  # no tau^-last for live pairs
        # ... and a live divergence not at a near-tie then makes the (live) gate INCONCLUSIVE
        inp = base_inputs(tmp, ev)
        inp["live_summaries"]["R2"]["sets"]["sqa"]["3x30"]["lossless"]["divergences"] = [{"sample_id": "y", "index": 3, "gap": 0.5}]
        g = run(cfg, inp)
        assert g["g0"]["lossless"]["status"] == "FAIL" and g["g0"]["lossless"]["failing_arms"] == ["R2"] and g["outcome"]["outcome"] == "INCONCLUSIVE"
        # G0.8 (b) fails at 5x40 only (R2's ratio 1.5 % away from A0's): depth route uses live 5x40, missing -> depth INCONCLUSIVE, G2 unaffected
        ratio = {a: {s: 1.002 for s in SETS} for a in ("A0", "S4", "R2")}
        ratio["R2"]["docvqa"] = {"3x30": 1.002, "5x40": 1.017, "7x50": 1.0}
        ev = synth(pairs, live_ratio=ratio, live_pairs={"R2:S4": {"deltas": GRAY}})
        g = run(cfg, base_inputs(tmp, ev))
        assert g["g0"]["g0_8"]["endpoint"] == {"3x30": "replay", "5x40": "live"} and g["g2"]["endpoint"] == "replay" and g["g2"]["outcome"] == "GRAY"
        assert g["depth"]["endpoint"] == "live" and g["depth"]["outcome"] == "INCONCLUSIVE" and g["outcome"]["outcome"] == "GRAY"
        # (c) fails: |Delta_pool live - replay| > 1 point at 3x30
        ev = synth(pairs, live_ratio=LIVE_OK, live_pairs={"R2:S4": {"deltas": GRAY}}, c_diff_points=1.4)
        g = run(cfg, base_inputs(tmp, ev))
        assert g["g0"]["g0_8"]["budgets"]["3x30"]["c"]["status"] == "FAIL" and g["g2"]["endpoint"] == "live"
        # a hygiene failure of S4 routes the G2 pair to live tau; missing live pair -> INCONCLUSIVE
        ev = synth(pairs, live_ratio=LIVE_OK, live_pairs={"R2:S4": {"deltas": GRAY}}, hygiene_fail=("S4",))
        g = run(cfg, base_inputs(tmp, ev))
        assert g["g0"]["hygiene"]["failing_arms"] == ["S4"] and g["g2"]["endpoint"] == "live" and "S4 failed the tree hygiene check" in g["g2"]["endpoint_reasons"]
        assert g["g2"]["outcome"] == "GRAY" and g["depth"]["endpoint"] == "replay"
        ev = synth(pairs, live_ratio=LIVE_OK, hygiene_fail=("S4",))
        g = run(cfg, base_inputs(tmp, ev))
        assert g["g2"]["outcome"] == "INCONCLUSIVE" and g["outcome"]["outcome"] == "INCONCLUSIVE"
        # G0.13: a failing bf16 check followed by a passing fp32/TF32 check -> PASS (fallback); fp16 as the last resort
        inp = base_inputs(tmp, synth(pairs, live_ratio=LIVE_OK, live_pairs={"R2:S4": {"deltas": GRAY}}))
        inp["g013"] = {"checks": [{"construction": "bf16", "budgets": {"3x30": {"agree": 970, "roots": 1000}, "5x40": {"agree": 990, "roots": 1000}}},
                                  {"construction": "fp32_tf32", "budgets": {"3x30": {"agree": 990, "roots": 1000}, "5x40": {"agree": 990, "roots": 1000}}}]}
        g = run(cfg, inp)
        assert g["g0"]["g0_13"]["status"] == gate.FALLBACK and g["g0"]["g0_13"]["construction"] == "fp32_tf32" and g["outcome"]["outcome"] == "GRAY"
        inp["g013"]["checks"][1]["budgets"]["3x30"]["agree"] = 900
        g = run(cfg, inp)
        assert g["g0"]["g0_13"]["status"] == "FAIL" and g["outcome"]["outcome"] == "INCONCLUSIVE"
        inp["g013"]["checks"].append({"construction": "fp16", "budgets": {"3x30": {"agree": 900, "roots": 1000}, "5x40": {"agree": 990, "roots": 1000}}})
        g = run(cfg, inp)
        assert g["g0"]["g0_13"]["status"] == gate.FALLBACK and g["g0"]["g0_13"]["construction"] == "fp16"
        # G0.6 above 0.5 % -> INCONCLUSIVE
        inp = base_inputs(tmp, synth(pairs, live_ratio=LIVE_OK, live_pairs={"R2:S4": {"deltas": GRAY}}))
        write_json(os.path.join(tmp, "v.json"), {"mismatch": 200, "positions": 20000})
        g = run(cfg, inp)
        assert g["g0"]["g0_6"]["per_set"]["v"]["status"] == "FAIL" and g["outcome"]["outcome"] == "INCONCLUSIVE"
        # missing X*: G1 MISSING -> INCONCLUSIVE unless G2 is a GO-candidate
        inp = base_inputs(tmp, synth(pairs, live_ratio=LIVE_OK, live_pairs={"R2:S4": {"deltas": GRAY}}))
        inp["selection"] = None
        g = run(cfg, inp)
        assert g["g1"]["status"] == "MISSING" and g["outcome"]["outcome"] == "INCONCLUSIVE"
        inp["x_star"], inp["xd_star"] = "S4", "S4d"
        g = run(cfg, inp)
        assert g["g1"]["status"] == "PASS" and g["selection"]["source"] == "cli" and g["outcome"]["outcome"] == "GRAY"
    print("  INCONCLUSIVE reasons, G0.3 / G0.5 / G0.13 fallbacks, G0.8 endpoint switches (3x30 live, 5x40 live), hygiene and losslessness routing: as registered")


def test_sensitivity_signature_inversion():
    cfg = gate.load_config(CONFIG)
    with common.tmp_dir() as tmp:
        # tau^-last changes the class of one set and the G2 outcome (GO -> GRAY): flagged, the registered outcome stands
        nol = dict(GO, sqa=0.03)
        pairs = dict(A0_PAIRS, **{"R2:S4": {"deltas": GO, "nolast": nol}, "R2d:S4d": {"deltas": GO}})
        g = run(cfg, base_inputs(tmp, synth(pairs, live_ratio=LIVE_OK, live_pairs={"R2:S4": {"deltas": GO}}), x_star="R2", xd_star="R2d"))
        assert g["outcome"]["outcome"] == "GO-candidate" and g["sensitivity"]["g2_nolast"]["outcome"] == "GRAY"
        assert any("sqa: class 'go' changes" in f for f in g["sensitivity"]["flags"]) and any("would be GRAY" in f for f in g["sensitivity"]["flags"])
        # signature fails on a small M_sel - N_sel, on a stop-cause shift in the wrong direction, and on a smaller depth margin
        ev = synth(pairs, live_ratio=LIVE_OK, live_pairs={"R2:S4": {"deltas": GO}}, msel=(0.60, 0.55, -0.02))
        g = run(cfg, base_inputs(tmp, ev, x_star="R2", xd_star="R2d"))
        assert g["signature"]["conditions"]["msel_minus_nsel"]["status"] == "FAIL" and g["signature"]["status"] == "FAIL" and not g["signature"]["claim_allowed"]
        ev = synth(pairs, live_ratio=LIVE_OK, live_pairs={"R2:S4": {"deltas": GO}}, shift=((0.02, -0.01, 0.05), (0.03, 0.0, 0.06)))
        g = run(cfg, base_inputs(tmp, ev, x_star="R2", xd_star="R2d"))
        assert g["signature"]["conditions"]["stop_cause_shift"]["status"] == "FAIL"
        ev = synth(dict(pairs, **{"R2d:S4d": {"deltas": GRAY}}), live_ratio=LIVE_OK, live_pairs={"R2:S4": {"deltas": GO}})
        g = run(cfg, base_inputs(tmp, ev, x_star="R2", xd_star="R2d"))
        assert g["signature"]["conditions"]["depth_margin"]["status"] == "FAIL" and g["outcome"]["outcome"] == "GO-candidate"
        # pair inversion: only "A0:S4" present -> Delta(S4, A0) = 1/(1+d) - 1 with the bounds swapped
        ev = synth(dict(pairs, **{"A0:S4": {"deltas": {s: -0.05 for s in SETS}}}), live_ratio=LIVE_OK, live_pairs={"R2:S4": {"deltas": GO}})
        ev["pairs"].pop("S4:A0")
        ps = gate.pair_stats(ev, "S4", "A0", "3x30")
        assert ps["inverted"] and abs(ps["pool"]["delta"] - (1 / 0.95 - 1)) < 1e-9 and ps["pool"]["lb"] < ps["pool"]["delta"] < ps["pool"]["ub"]
        assert abs(ps["per_set"]["sqa"]["lb"] - (1 / (1 - 0.05 + 0.02) - 1)) < 1e-9
        g = run(cfg, base_inputs(tmp, ev, x_star="S4"))
        assert g["g1"]["status"] == "PASS" and abs(g["g1"]["delta_pool"] - (1 / 0.95 - 1)) < 1e-9
        assert gate.pair_stats(ev, "S4", "S4d", "3x30") is None
        # supervised flag: S2's pooled bench tau above S4's
        taus = {"S2": {s: 3.3 for s in SETS}, "S4": {s: 3.2 for s in SETS}}
        g = run(cfg, base_inputs(tmp, synth(pairs, taus=taus, live_ratio=LIVE_OK, live_pairs={"R2:S4": {"deltas": GO}}), x_star="R2", xd_star="R2d"))
        assert g["g2"]["labels"]["supervised_flag"] and abs(g["g2"]["labels"]["delta_pool_R2_vs_S2"] - 0.05) < 1e-9 and any("supervised flag" in l for l in g["outcome"]["labels"])
    print("  tau^-last sensitivity flags, signature conditions, pair inversion and the supervised flag behave as registered")


def test_mechanics_bootstrap_hash_and_runner():
    cfg = gate.load_config(CONFIG)
    # the sequence-cluster bootstrap SE of r_R2 - r_S2 shrinks with less noise and is reproducible
    m1 = gate.mechanics_check(cfg, mech_inputs(noise=0.004))
    m2 = gate.mechanics_check(cfg, mech_inputs(r2_rise=0.0, noise=0.15))
    m3 = gate.mechanics_check(cfg, mech_inputs(noise=0.004))
    d1, d2 = m1["diffs"]["J_beta"], m2["diffs"]["J_beta"]
    assert d1["pair"] == "R2@2000 - S2@2000" and abs(d1["diff_points"] - 3.0) < 0.5 and d1["se_points"] < d2["se_points"] / 3
    assert d1["lb_points"] <= d1["diff_points"] <= d1["ub_points"] and d1["n_sequences"] == 64 and d1["n_boot"] == 500
    assert m1["diffs"] == m3["diffs"] and m1["rises"]["J_beta"]["A0"]["rise"] == 0.0 and abs(m1["rises"]["J_beta"]["R2@2000"]["rise"] - 0.03) < 0.01
    assert m1["m_r2"]["status"] == "PASS" and m2["m_r2"]["status"] == "FAIL", (m1["m_r2"], m2["m_r2"])  # no true rise, SE ~2.5 points at noise 0.15
    try:
        gate.mechanics_check(cfg, {"quantities": {"J_beta": {"A0": {"sum": [1.0] * 64, "n_roots": [1] * 64}, "S2@2000": {"sum": [1.0] * 63, "n_roots": [1] * 63}}}})
    except ValueError as e:
        assert "sequences" in str(e)
    else:
        raise AssertionError("a sequence-count mismatch must raise")
    # code hash: deterministic, sensitive to a file change, and includes the manifest digests
    with common.tmp_dir() as tmp:
        root = os.path.join(tmp, "repo")
        for sub in ("vispec/drafter_rl", "tests/drafter_rl"):
            os.makedirs(os.path.join(root, sub))
        with open(os.path.join(root, "vispec", "drafter_rl", "a.py"), "w") as f:
            f.write("x = 1\n")
        with open(os.path.join(root, "tests", "drafter_rl", "t.py"), "w") as f:
            f.write("y = 2\n")
        h1, files = gate.code_hash(root, [CONFIG], ["train:abc"])
        h2, _ = gate.code_hash(root, [CONFIG], ["train:abc"])
        h3, _ = gate.code_hash(root, [CONFIG], ["train:abd"])
        with open(os.path.join(root, "vispec", "drafter_rl", "a.py"), "w") as f:
            f.write("x = 2\n")
        h4, _ = gate.code_hash(root, [CONFIG], ["train:abc"])
        assert h1 == h2 and h1 != h3 and h1 != h4 and len(files) == 3 and len(h1) == 64
        # the test runner on T12 (fast): PASS lines recorded, exit 0
        out = gate.run_tests(cfg, common.REPO_ROOT, os.path.join(tmp, "tests.json"), only=["T12"], python=sys.executable, log=lambda m: None)
        r = out["results"]["T12"]
        assert r["status"] == "PASS" and r["exit"] == 0 and len(r["pass_lines"]) >= 2 and not r["fail_lines"], r
        tests = read_json(os.path.join(tmp, "tests.json"))
        g = gate.g0_tests(cfg, tests)
        assert g["status"] == "FAIL" and "T12" not in g["failed_or_missing"] and "T2" in g["failed_or_missing"]
        # the command line, end to end, on a GO scenario
        ev = synth(dict(A0_PAIRS, **{"R2:S4": {"deltas": GO}, "R2d:S4d": {"deltas": GO}}), live_ratio=LIVE_OK, live_pairs={"R2:S4": {"deltas": GO}})
        inp = base_inputs(tmp, ev, x_star="R2", xd_star="R2d")
        write_json(os.path.join(tmp, "eval_tau.json"), ev)
        write_json(os.path.join(tmp, "selection.json"), inp["selection"])
        write_json(os.path.join(tmp, "mech.json"), inp["mechanics"])
        write_json(os.path.join(tmp, "tests_all.json"), inp["tests"])
        write_json(os.path.join(tmp, "g013.json"), inp["g013"])
        for a, s in inp["live_summaries"].items():
            write_json(os.path.join(tmp, f"live_{a}.json"), s)
        argv = ["run", "--config", CONFIG, "--eval-tau", os.path.join(tmp, "eval_tau.json"), "--out-dir", os.path.join(tmp, "gate"),
                "--selection", os.path.join(tmp, "selection.json"), "--mechanics", os.path.join(tmp, "mech.json"), "--tests", os.path.join(tmp, "tests_all.json"),
                "--g06", f"train={inp['g06']['train']}", "--g06", f"v={inp['g06']['v']}", "--g06", f"b={inp['g06']['b']}", "--g013", os.path.join(tmp, "g013.json")]
        for a in inp["live_summaries"]:
            argv += ["--live-summary", f"{a}={os.path.join(tmp, f'live_{a}.json')}"]
        assert gate.main(argv) == 0
        dec = read_json(os.path.join(tmp, "gate", "g2_decision.json"))
        assert dec["outcome"] == "GO-candidate" and dec["interval_note"] == gate.INTERVAL_NOTE and os.path.exists(os.path.join(tmp, "gate", "gate.md"))
        # the freeze check refuses a changed hash unless overridden with a logged reason
        with open(os.path.join(tmp, "CODE_HASH.txt"), "w") as f:
            f.write("0" * 64 + "\n")
        try:
            gate.main(argv + ["--code-hash", os.path.join(tmp, "CODE_HASH.txt")])
        except SystemExit as e:
            assert "code hash" in str(e)
        else:
            raise AssertionError("a code-hash mismatch must refuse to run")
        assert gate.main(argv + ["--code-hash", os.path.join(tmp, "CODE_HASH.txt"), "--allow-hash-mismatch", "T16 synthetic run"]) == 0
        gj = read_json(os.path.join(tmp, "gate", "gate.json"))
        assert gj["meta"]["code_hash"]["match"] is False and any("overridden" in w for w in gj["warnings"])
    print(f"  mechanics bootstrap (SE {100 * d1['se_points'] / 100:.2f} vs {d2['se_points']:.2f} points), code hash, test runner on T12, command line with the freeze check")


TESTS = [
    ("T16.outcomes", test_outcomes),
    ("T16.g0_endpoints_and_inconclusive", test_g0_endpoints_and_inconclusive),
    ("T16.sensitivity_signature_inversion", test_sensitivity_signature_inversion),
    ("T16.mechanics_bootstrap_hash_and_runner", test_mechanics_bootstrap_hash_and_runner),
]

if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(common.run_tests(TESTS, sys.argv[1:]))
