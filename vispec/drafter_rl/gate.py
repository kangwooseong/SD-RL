"""Mechanical gate of the drafter-RL experiment (PREREG v2 sections 8 and 12 with the 2026-12-01 reduced
scope = PREREG_v3_reduced.md sections 8.1-8.5): reads ``gate_config.json`` and the evaluation outputs,
computes the kept G0 subset, G1, G2, the depth route, the mechanics check, the mechanism signature and the
tau^-last sensitivity, and writes ``gate.json``, ``gate.md`` and ``g2_decision.json``. CPU, numpy only.

Inputs (every path is given on the command line; a missing input makes the checks that need it MISSING)
  --config gate_config.json        thresholds (this file's "g0", "g1", "g2", "depth_route", "mechanics", "signature")
  --eval-tau eval_tau.json         eval_tau.analyse output for the B replays of A0, S2, S4, R2, S4d, R2d; read keys:
                                   tau[arm][set][budget].{tau, tau_nolast, zero_cycle_prompts};
                                   pairs["X:Y"].per_set[set][budget].{delta, lb, ub, G, nolast.{delta, lb, ub}} and
                                   .pool[budget].{delta_pool, lb, ub, nolast.{delta_pool, lb, ub}};
                                   live[arm][set][budget].replay_over_live; live_pairs["X:Y"].{per_set, pool};
                                   compare["g03:<set>" | "g03trace:<set>" | "g05:<arm>"].budgets[budget].{share, ratio_a_over_b};
                                   hygiene[arm][set]; mechanism["R2:S4@3x30"][set | "_pooled"]; stop_shift[...];
                                   speed.pairs["R2d@<k>:S4d@<k>"].pool
  --selection selection.json       {"x_star": arm, "xd_star": arm, ...} written after the main runs (section 5) by
                                   ``assemble_gate_inputs.py selection``; --x-star / --xd-star override it
  --mechanics mechanics.json       the tree-pair mechanics probe, written by ``assemble_gate_inputs.py mechanics`` from
                                   the runs' <out>/probe/step_N.json files (or by ``probe.py compare``). Either per-sequence sums
                                   {"quantities": {"J_beta": {"A0": {"sum": [64], "n_roots": [64]}, "S2@2000": {...},
                                   "R2@2000": {...}, "S4@2000": {...}, "S2@1000": ...}, "A_tilde": {...}, "A_det": {...}},
                                   "advantage_share_first_100": {"R2": share}} (the rises and their sequence-cluster
                                   bootstrap SE are computed here: 2,000 replicates, seed 20261130, the same draw for
                                   every arm), or precomputed {"rise_diff": {"J_beta": {"R2-S2": {"diff_points", "se_points"}},
                                   "A_tilde": {"S4-S2": {...}}}, "advantage_share_first_100": {...}}
  --tests tests.json               written by ``gate.py run-tests`` (G0.1)
  --g06 NAME=<features dir | json>  label mismatches of train / v / b (b: several dirs separated by commas); a dir holds
                                   index.jsonl rows with "mismatch" and "m"; a json holds {"mismatch": k, "positions": m}
  --g013 g013.json                 written by ``g013.py`` (one check appended per construction):
                                   {"checks": [{"construction": "bf16"|"fp32_tf32"|"fp16", "budgets": {"3x30": {"agree", "roots"}, ...}}]}
  --live-summary ARM=summary.json  eval_live.summarise outputs (losslessness readout; A0 sets delta)
  --code-hash CODE_HASH.txt        freeze check (section 12.4): refuse to run on a mismatch unless --allow-hash-mismatch REASON
  --out-dir <dir>                  gate.json, gate.md, g2_decision.json

Rules (reduced scope; thresholds from the config)
  G0.1 all required CPU tests pass. G0.3 A0 fp16 replay vs the motivation traces: accept agreement >= 99 % at 3x30,
  5x40, 7x50 and |tau ratio - 1| <= 0.3 % per set and budget (else the trace-mode fallback "g03trace:*" must pass,
  else INCONCLUSIVE). G0.5 batched vs sequential on V >= 99 % per arm (a failure needs the sequential V-score:
  INCONCLUSIVE until selection.json records "g05_sequential_vscore" for that arm). G0.6 mismatch rate <= 0.5 % in
  train, v and b. G0.8 (a) A0 |tau_replay/tau_live - 1| <= 1 % per set at 3x30 and 5x40; (b) S4 and R2: their
  ratio within +-1 % of A0's per set; (c) |Delta_pool,live(R2,S4) - Delta_pool,replay| <= 1 point at 3x30. A failure
  at 3x30 makes live tau the G1/G2 endpoint; at 5x40 the depth route uses live 5x40 tau. G0.13 bf16 vs fp16 trees
  >= 98 % per budget, else the recorded fallback construction (fp32/TF32 re-checked, or fp16 as deployed).
  Hygiene (orphans <= 0.1 % of roots, ties <= 1 % of trees, no non-finite trees): a failing arm's tau comes from
  live runs. Losslessness: delta = the largest top-2 gap among A0's own divergences clipped to [0.05, 0.10]; a
  divergence above delta makes that arm's live numbers INCONCLUSIVE (a gate when live is the endpoint).
  G1: Delta_pool(X*, A0) at 3x30 >= +2.0 % (NO-HEADROOM otherwise); G1-D the same for XD* at 5x40.
  Mechanics (M-R2): r_R2(J_beta) - r_S2(J_beta) >= 1.0 point and >= 2 SE, and >= 15 % of R2's roots had a non-zero
  advantage over its first 100 steps; M-S4 (reported): r_S4(A_tilde) - r_S2(A_tilde) >= 1.0 point and >= 2 SE.
  G2 (R2 vs S4 at 3x30): GO-candidate = Delta_s >= +5 % with LB > 0 on >= 2 sets and no set < -1 %; KILL = every
  set < +2 % and G1 PASS and M-R2 PASS; GRAY otherwise (label "tree PG not effective" when only M-R2 blocked a KILL).
  Labels: KILL-strong (pool UB < +2 %), STRONG-GO (>= +8 % on >= 2 sets), supervised flag (S2's pooled B tau above
  S4's). Depth route (R2d vs S4d at 5x40): GO-D, KILL-D (needs G1-D and the 3x30 mechanics), GRAY-D; speed qualifier
  >= +3.5 % with LB > 0. Signature: M_sel - N_sel >= +10 points with LB > 0 (pooled over B), the stop-cause shift
  (cut+beam UB < 0, miss UB >= 0), depth margin >= 3x30 margin. Sensitivity: every class recomputed with tau^-last.
  Outcome: INCONCLUSIVE (a required G0 check failed or is missing, or the mechanics input is missing: an absent
  M-R2 is not a failed M-R2, so it may neither turn a KILL into the terminal GRAY nor be skipped), else GO-candidate
  if G2 says so (acted on even without headroom), else NO-HEADROOM if G1 failed, else the G2 outcome. Seed variance
  is never estimated (one training seed per arm) and every table says so.

Public API
  load_config(path) -> dict;  code_hash(repo_root, extra_files, manifest_digests) -> hex;  run_tests(cfg, repo_root, out) -> dict
  check_g0(cfg, inputs) -> dict;  mechanics_check(cfg, mech) -> dict;  pair_stats(ev, x, y, budget, source) -> dict | None
  evaluate(cfg, inputs) -> gate dict;  write_outputs(gate, out_dir);  main(argv)
Command line
  python -m vispec.drafter_rl.gate run --config ... --eval-tau ... --out-dir ... [inputs above]
  python -m vispec.drafter_rl.gate run-tests --config gate_config.json --out tests.json [--only T2,T13]
  python -m vispec.drafter_rl.gate hash --config gate_config.json [--prereg PREREG.md] [--write CODE_HASH.txt]
Importing this module never imports setproctitle or torch.
"""

import argparse
import glob
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from vispec.motivation.store import read_json, read_jsonl, write_json  # noqa: E402

PASS, FAIL, MISSING, NA, FALLBACK = "PASS", "FAIL", "MISSING", "NA", "PASS (fallback)"
INTERVAL_NOTE = ("95 % paired prompt-cluster bootstrap interval (10,000 replicates); one training seed per arm; "
                 "seed variance not estimated.")
SETS = ("coco_caption", "sqa", "textvqa", "docvqa")
PRIMARY, DEPTH = "3x30", "5x40"


def log(message):
    print(f"[gate] {message}", flush=True)


def _fin(x) -> bool:
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


def _pct(x, nd=2):
    return "–" if not _fin(x) else f"{100 * x:+.{nd}f} %"


def _num(x, nd=3):
    return "–" if not _fin(x) else f"{x:.{nd}f}"


# --------------------------------------------------------------------------- config, hash, tests
def load_config(path: str) -> dict:
    cfg = read_json(path)
    if not cfg:
        raise FileNotFoundError(path)
    for key in ("g0", "g1", "g2", "depth_route", "mechanics", "signature", "statistics"):
        if key not in cfg:
            raise ValueError(f"gate config lacks the '{key}' section")
    return cfg


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_hash(repo_root: str = _REPO_ROOT, extra_files: Sequence[str] = (), manifest_digests: Sequence[str] = ()) -> Tuple[str, List[str]]:
    """sha256 over the sorted files of vispec/drafter_rl/** and tests/drafter_rl/** (.py, .md, .json; no caches),
    the extra files (PREREG.md, gate_config.json) and the manifest ids_digests. Returns (hex, file list)."""
    files = []
    for sub in ("vispec/drafter_rl", "tests/drafter_rl"):
        for p in sorted(glob.glob(os.path.join(repo_root, sub, "**", "*"), recursive=True)):
            if os.path.isfile(p) and "__pycache__" not in p and os.path.splitext(p)[1] in (".py", ".md", ".json"):
                files.append(p)
    files += [os.path.abspath(p) for p in extra_files if p and os.path.isfile(p)]
    h = hashlib.sha256()
    for p in files:
        rel = os.path.relpath(p, repo_root)
        h.update(rel.encode())
        h.update(b"\0")
        h.update(_sha256_file(p).encode())
        h.update(b"\n")
    for d in manifest_digests:
        h.update(f"manifest:{d}\n".encode())
    return h.hexdigest(), [os.path.relpath(p, repo_root) for p in files]


def manifest_digests(manifest_dir: str) -> List[str]:
    out = []
    for name in ("train", "v", "probe"):
        m = read_json(os.path.join(manifest_dir, f"{name}.json"))
        if m and m.get("ids_digest"):
            out.append(f"{name}:{m['ids_digest']}")
    return out


def run_tests(cfg: dict, repo_root: str = _REPO_ROOT, out_path: Optional[str] = None, only: Optional[Sequence[str]] = None,
              python: Optional[str] = None, log=log) -> dict:
    """Run every required CPU test script (G0.1) one at a time under nice -n 10 with CUDA hidden and 4 threads;
    record the exit code and the PASS / FAIL lines. Writes ``out_path`` when given."""
    tests = dict(cfg["g0"]["g0_1"].get("required_tests", {}))
    tests.update(cfg["g0"]["g0_1"].get("tree_path_tests", {}))
    if only:
        tests = {k: v for k, v in tests.items() if k in set(only)}
    python = python or sys.executable
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
    results = {}
    for tid, name in tests.items():
        script = os.path.join(repo_root, "tests", "drafter_rl", f"{name}.py")
        if not os.path.exists(script):
            results[tid] = {"script": script, "exit": None, "status": MISSING, "pass_lines": [], "fail_lines": []}
            log(f"{tid}: {script} missing")
            continue
        t0 = time.time()
        proc = subprocess.run(["nice", "-n", "10", python, script], cwd=repo_root, env=env, capture_output=True, text=True)
        lines = proc.stdout.splitlines()
        res = {"script": os.path.relpath(script, repo_root), "exit": proc.returncode,
               "status": PASS if proc.returncode == 0 else FAIL,
               "pass_lines": [l for l in lines if l.startswith("PASS ")], "fail_lines": [l for l in lines if l.startswith("FAIL ")],
               "seconds": round(time.time() - t0, 1), "stderr_tail": proc.stderr[-2000:] if proc.returncode else ""}
        results[tid] = res
        log(f"{tid} {name}: {res['status']} ({len(res['pass_lines'])} pass, {len(res['fail_lines'])} fail, {res['seconds']} s)")
    out = {"created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "python": python, "results": results}
    if out_path:
        write_json(out_path, out)
    return out


# --------------------------------------------------------------------------- G0
def _compare_block(ev: dict, prefix: str) -> Dict[str, dict]:
    return {k[len(prefix):]: v for k, v in (ev.get("compare") or {}).items() if k.startswith(prefix)}


def g0_tests(cfg: dict, tests: Optional[dict]) -> dict:
    need = dict(cfg["g0"]["g0_1"].get("required_tests", {}))
    need.update(cfg["g0"]["g0_1"].get("tree_path_tests", {}))
    if not tests:
        return {"status": MISSING, "required": sorted(need), "detail": "no tests.json (run `gate.py run-tests`)"}
    res = tests.get("results", {})
    per = {t: res.get(t, {}).get("status", MISSING) for t in need}
    bad = [t for t, s in per.items() if s != PASS]
    return {"status": PASS if not bad else FAIL, "per_test": per, "failed_or_missing": bad}


def g0_3(cfg: dict, ev: dict) -> dict:
    c = cfg["g0"]["g0_3"]
    budgets, min_share, max_dev = c["budgets"], float(c["min_agreement"]), float(c["max_abs_tau_ratio_dev"])
    out = {"budgets": budgets, "min_agreement": min_share, "max_abs_tau_ratio_dev": max_dev, "per_set": {}, "status": MISSING}

    def check(blocks):
        per, ok_all = {}, True
        for set_name, blk in blocks.items():
            rows = {}
            for k in budgets:
                b = (blk.get("budgets") or {}).get(k)
                if b is None:
                    rows[k] = {"status": MISSING}
                    ok_all = False
                    continue
                ok = b["share"] >= min_share and abs(b["ratio_a_over_b"] - 1) <= max_dev
                rows[k] = {"share": b["share"], "ratio": b["ratio_a_over_b"], "status": PASS if ok else FAIL}
                ok_all &= ok
            per[set_name] = rows
        return per, ok_all

    direct = _compare_block(ev, "g03:")
    if direct:
        out["per_set"], ok = check(direct)
        out["sets"] = sorted(direct)
        out["status"] = PASS if ok and len(direct) >= 1 else FAIL
    fallback = _compare_block(ev, "g03trace:")
    if fallback:
        out["fallback_per_set"], ok_fb = check(fallback)
        if out["status"] != PASS:
            out["status"] = FALLBACK if ok_fb else FAIL
            out["detail"] = "drafter-only replay disagreed with the traces; B replays come from the trace-mode fallback" if ok_fb else "both the drafter-only replay and the trace-mode fallback disagree with the traces"
    if out["status"] == MISSING:
        out["detail"] = "no compare label g03:<set> (or g03trace:<set>) in eval_tau.json"
    return out


def g0_5(cfg: dict, ev: dict, selection: Optional[dict], arms: Sequence[str]) -> dict:
    c = cfg["g0"]["g0_5"]
    min_share = float(c["min_agreement"])
    blocks = _compare_block(ev, c.get("compare_label_prefix", "g05:"))
    out = {"min_agreement": min_share, "per_arm": {}, "status": MISSING}
    if not blocks:
        out["detail"] = "no compare label g05:<arm> in eval_tau.json"
        return out
    seq_ok = set((selection or {}).get("g05_sequential_vscore", []) or [])
    bad = []
    for arm, blk in blocks.items():
        shares = {k: b["share"] for k, b in (blk.get("budgets") or {}).items()}
        ok = bool(shares) and all(s >= min_share for s in shares.values())
        status = PASS if ok else (FALLBACK if arm in seq_ok else FAIL)
        out["per_arm"][arm] = {"shares": shares, "status": status}
        if status == FAIL:
            bad.append(arm)
    missing = [a for a in arms if a not in blocks]
    out["missing_arms"] = missing
    out["status"] = FAIL if bad else (MISSING if missing else PASS)
    if bad:
        out["detail"] = f"V-score of {bad} must be recomputed with the sequential replay (selection.json: g05_sequential_vscore)"
    return out


def _mismatch_from(path: str) -> Optional[Tuple[int, int]]:
    tot_mis, tot_pos = 0, 0
    found = False
    for part in str(path).split(","):
        part = part.strip()
        if not part:
            continue
        if os.path.isdir(part):
            rows = read_jsonl(os.path.join(part, "index.jsonl"))
            for r in rows:
                tot_mis += int(r.get("mismatch", 0))
                tot_pos += int(r.get("m", 0))
                found = True
        elif os.path.isfile(part):
            d = read_json(part) or {}
            if "mismatch" in d and ("positions" in d or "m" in d):
                tot_mis += int(d["mismatch"])
                tot_pos += int(d.get("positions", d.get("m")))
                found = True
    return (tot_mis, tot_pos) if found else None


def g0_6(cfg: dict, g06: Optional[Dict[str, str]]) -> dict:
    c = cfg["g0"]["g0_6"]
    limit = float(c["max_mismatch_rate"])
    out = {"max_mismatch_rate": limit, "per_set": {}, "status": MISSING}
    if not g06:
        out["detail"] = "no --g06 inputs"
        return out
    ok_all = True
    for name in c.get("sets", ["train", "v", "b"]):
        src = g06.get(name)
        v = _mismatch_from(src) if src else None
        if v is None:
            out["per_set"][name] = {"status": MISSING}
            ok_all = False
            continue
        mis, pos = v
        rate = mis / pos if pos else float("nan")
        ok = pos > 0 and rate <= limit
        out["per_set"][name] = {"mismatch": mis, "positions": pos, "rate": rate, "status": PASS if ok else FAIL}
        ok_all &= ok
    if all(v.get("status") == MISSING for v in out["per_set"].values()):
        out["status"] = MISSING
    else:
        out["status"] = PASS if ok_all else FAIL
    return out


def g0_8(cfg: dict, ev: dict, g2_pair: Tuple[str, str]) -> dict:
    c = cfg["g0"]["g0_8"]
    a_max, b_max, c_max = float(c["a_max_abs_ratio_dev"]), float(c["b_max_abs_ratio_diff_vs_a0"]), float(c["c_max_abs_pool_diff_points"])
    arms = list(c.get("arms", ["A0", "S4", "R2"]))
    live = ev.get("live") or {}
    out = {"budgets": {}, "report_only": {}, "status": MISSING, "arms": arms}
    sets = list(ev.get("meta", {}).get("sets") or SETS)
    for k in list(c["budgets"]) + list(c.get("report_only", [])):
        blk = {"a": {}, "b": {}, "status": MISSING}
        ratios = {arm: {s: (live.get(arm, {}).get(s, {}).get(k) or {}).get("replay_over_live") for s in sets} for arm in arms}
        a0 = ratios.get("A0", {})
        a_ok, a_seen = True, False
        for s in sets:
            r = a0.get(s)
            if r is None:
                blk["a"][s] = {"status": MISSING}
                continue
            a_seen = True
            ok = abs(r - 1) <= a_max
            blk["a"][s] = {"ratio": r, "status": PASS if ok else FAIL}
            a_ok &= ok
        b_ok, b_seen = True, False
        for arm in arms:
            if arm == "A0":
                continue
            blk["b"][arm] = {}
            for s in sets:
                r, r0 = ratios[arm].get(s), a0.get(s)
                if r is None or r0 is None:
                    blk["b"][arm][s] = {"status": MISSING}
                    continue
                b_seen = True
                ok = abs(r - r0) <= b_max
                blk["b"][arm][s] = {"ratio": r, "a0_ratio": r0, "status": PASS if ok else FAIL}
                b_ok &= ok
        complete_a = all(v.get("status") != MISSING for v in blk["a"].values()) and a_seen
        complete_b = all(v.get("status") != MISSING for arm in blk["b"] for v in blk["b"][arm].values()) and b_seen
        if k in c.get("report_only", []):
            blk["status"] = "REPORTED" if (a_seen or b_seen) else MISSING
            out["report_only"][k] = blk
            continue
        if k == PRIMARY:
            lp = (ev.get("live_pairs") or {}).get(f"{g2_pair[0]}:{g2_pair[1]}", {}).get("pool", {}).get(k)
            if lp is None or lp.get("abs_diff_points") is None:
                blk["c"] = {"status": MISSING}
                complete_c = False
            else:
                ok = lp["abs_diff_points"] <= c_max
                blk["c"] = {"delta_pool_live": lp["delta_pool"], "delta_pool_replay": lp.get("delta_pool_replay"), "abs_diff_points": lp["abs_diff_points"], "status": PASS if ok else FAIL}
                complete_c = True
            passed = a_ok and b_ok and blk["c"].get("status") == PASS
            complete = complete_a and complete_b and complete_c
        else:
            passed = a_ok and b_ok
            complete = complete_a and complete_b
        blk["status"] = PASS if (complete and passed) else (FAIL if (a_seen or b_seen) else MISSING)
        if blk["status"] == FAIL and not complete:
            blk["detail"] = "incomplete live data counts as a failure of the replay endpoint for the missing arms"
        out["budgets"][k] = blk
    st = [b["status"] for b in out["budgets"].values()]
    out["status"] = MISSING if (not st or all(s == MISSING for s in st)) else (PASS if all(s == PASS for s in st) else FAIL)
    # a failed (or incomplete) G0.8 switches the endpoint to live tau; a missing check leaves the replay endpoint
    # (the gate is INCONCLUSIVE then anyway, and the G2 statistics are still reported on the replay)
    out["endpoint"] = {k: ("live" if out["budgets"].get(k, {}).get("status") == FAIL else "replay") for k in c["budgets"]}
    return out


def g0_13(cfg: dict, data: Optional[dict]) -> dict:
    c = cfg["g0"]["g0_13"]
    min_share = float(c["min_agreement"])
    out = {"min_agreement": min_share, "budgets": list(c["budgets"]), "checks": [], "status": MISSING}
    if not data or not data.get("checks"):
        out["detail"] = "no --g013 input"
        return out
    final = None
    for chk in data["checks"]:
        per = {}
        ok = True
        for k in c["budgets"]:
            b = (chk.get("budgets") or {}).get(k)
            if not b or not b.get("roots"):
                per[k] = {"status": MISSING}
                ok = False
                continue
            share = b["agree"] / b["roots"]
            per[k] = {"agree": b["agree"], "roots": b["roots"], "share": share, "status": PASS if share >= min_share else FAIL}
            ok &= share >= min_share
        row = {"construction": chk.get("construction", "bf16"), "per_budget": per, "status": PASS if ok else FAIL}
        out["checks"].append(row)
        final = row
    if final["status"] == PASS:
        out["status"] = PASS if final["construction"] == "bf16" else FALLBACK
        out["construction"] = final["construction"]
    elif final["construction"] == "fp16":
        out["status"] = FALLBACK  # the last fallback runs the construction pass as deployed; no further check is registered
        out["construction"] = "fp16"
        out["detail"] = "fp32/TF32 construction still disagreed; the construction pass runs in fp16 as deployed"
    else:
        out["status"] = FAIL
        out["detail"] = f"{final['construction']} construction disagrees with the fp16 deployed trees; apply the next fallback ({c['fallbacks']})"
    return out


def hygiene_check(cfg: dict, ev: dict, arms: Sequence[str]) -> dict:
    c = cfg["g0"]["hygiene"]
    max_orphan, max_tie, nonfinite = float(c["max_orphan_share_of_roots"]), float(c["max_tie_share_of_trees"]), int(c.get("nonfinite_allowed", 0))
    out = {"per_arm": {}, "failing_arms": [], "status": MISSING}
    hyg = ev.get("hygiene") or {}
    for arm in arms:
        per = {}
        ok = True
        if arm not in hyg or not hyg[arm]:
            out["per_arm"][arm] = {"status": MISSING}
            continue
        for set_name, h in hyg[arm].items():
            trees = int(h.get("trees", 0))
            nf = int(h.get("nonfinite_trees", 0))
            worst_o = max((float(v["orphans"]) / trees if trees else 0.0) for k, v in h.items() if isinstance(v, dict)) if trees else 0.0
            worst_t = max((float(v["ties"]) / trees if trees else 0.0) for k, v in h.items() if isinstance(v, dict)) if trees else 0.0
            s_ok = trees > 0 and worst_o <= max_orphan and worst_t <= max_tie and nf <= nonfinite
            per[set_name] = {"trees": trees, "max_orphan_share": worst_o, "max_tie_share": worst_t, "nonfinite_trees": nf, "status": PASS if s_ok else FAIL}
            ok &= s_ok
        out["per_arm"][arm] = {"per_set": per, "status": PASS if ok else FAIL}
        if not ok:
            out["failing_arms"].append(arm)
    seen = [v["status"] for v in out["per_arm"].values() if v["status"] != MISSING]
    out["status"] = MISSING if not seen else (FAIL if out["failing_arms"] else PASS)
    if out["failing_arms"]:
        out["detail"] = f"tau of {out['failing_arms']} comes from live runs (hygiene failure)"
    return out


def lossless_check(cfg: dict, summaries: Optional[Dict[str, dict]]) -> dict:
    c = cfg["g0"]["lossless"]
    lo, hi = c["delta_clip"]
    out = {"delta_clip": [lo, hi], "per_arm": {}, "status": MISSING}
    if not summaries:
        out["detail"] = "no --live-summary inputs"
        return out

    def divergences(summary):
        divs, compared, disagree, no_ref = [], 0, 0, 0
        for set_name, per in (summary.get("sets") or {}).items():
            for k, blk in per.items():
                ll = blk.get("lossless") or {}
                compared += int(ll.get("compared", 0))
                disagree += int(ll.get("references_disagree", 0))
                no_ref += int(ll.get("no_reference", 0))
                for d in ll.get("divergences", []):
                    divs.append(dict(d, set=set_name, budget=k))
        return divs, compared, disagree, no_ref

    a0 = summaries.get("A0")
    gaps0 = [d["gap"] for d in divergences(a0)[0] if _fin(d.get("gap"))] if a0 else []
    delta = min(hi, max(lo, max(gaps0))) if gaps0 else lo
    out["delta"] = delta
    out["a0_divergence_gaps"] = gaps0
    out["delta_source"] = "largest gap among A0's divergences, clipped" if gaps0 else ("no A0 divergence: lower clip" if a0 else "A0 summary missing: lower clip")
    bad_arms = []
    for arm, summary in summaries.items():
        divs, compared, disagree, no_ref = divergences(summary)
        not_tie = [d for d in divs if not _fin(d.get("gap")) or d["gap"] > delta]
        status = PASS if compared and not not_tie else (FAIL if not_tie else MISSING)
        out["per_arm"][arm] = {"compared_runs": compared, "references_disagree_runs": disagree, "no_reference_runs": no_ref,
                               "divergences": len(divs), "not_at_near_tie": not_tie, "status": status}
        if status == FAIL:
            bad_arms.append(arm)
    out["failing_arms"] = bad_arms
    seen = [v["status"] for v in out["per_arm"].values() if v["status"] != MISSING]
    out["status"] = MISSING if not seen else (FAIL if bad_arms else PASS)
    if bad_arms:
        out["detail"] = f"live numbers of {bad_arms} are INCONCLUSIVE: a divergence not at a near-tie (gap > {delta:.3f})"
    return out


def check_g0(cfg: dict, inputs: dict) -> dict:
    ev = inputs.get("eval_tau") or {}
    arms = list(ev.get("meta", {}).get("arms") or ["A0", "S2", "S4", "R2", "S4d", "R2d"])
    g2_pair = tuple(cfg["g2"]["pair"])
    out = {
        "g0_1": g0_tests(cfg, inputs.get("tests")),
        "g0_3": g0_3(cfg, ev),
        "g0_5": g0_5(cfg, ev, inputs.get("selection"), [a for a in arms if a != "A0"] + ["A0"]),
        "g0_6": g0_6(cfg, inputs.get("g06")),
        "g0_8": g0_8(cfg, ev, g2_pair),
        "g0_13": g0_13(cfg, inputs.get("g013")),
        "hygiene": hygiene_check(cfg, ev, arms),
        "lossless": lossless_check(cfg, inputs.get("live_summaries")),
    }
    required = ["g0_1", "g0_3", "g0_5", "g0_6", "g0_8", "g0_13"]
    out["required"] = required
    out["required_failed_or_missing"] = [k for k in required if out[k]["status"] not in (PASS, FALLBACK) and not (k == "g0_8" and out[k]["status"] == FAIL)]
    out["status"] = PASS if not out["required_failed_or_missing"] else "INCONCLUSIVE"
    return out


# --------------------------------------------------------------------------- mechanics
def mechanics_check(cfg: dict, mech: Optional[dict]) -> dict:
    c = cfg["mechanics"]
    m_r2, m_s4 = c["m_r2"], c["m_s4"]
    out = {"status": MISSING, "m_r2": {"status": MISSING}, "m_s4": {"status": MISSING}, "rises": {}, "diffs": {}}
    if not mech:
        out["detail"] = "no --mechanics input (probe.py output)"
        return out
    q = mech.get("quantities") or {}
    boot = c.get("se", {}) if isinstance(c.get("se"), dict) else {}
    n_boot = int(mech.get("n_boot", cfg["statistics"].get("mechanics_boot", {}).get("n_boot", 2000)))
    seed = int(mech.get("seed", cfg["statistics"].get("mechanics_boot", {}).get("seed", 20261130)))
    diffs = {}
    if q:
        n_seq = None
        for name, per in q.items():
            if "A0" not in per:
                continue
            base = np.asarray(per["A0"]["sum"], np.float64)
            n_seq = base.size
            out["rises"][name] = {}
            for key, v in per.items():
                if key == "A0":
                    continue
                s = np.asarray(v["sum"], np.float64)
                if s.size != base.size:
                    raise ValueError(f"mechanics: {name}/{key} has {s.size} sequences, A0 has {base.size}")
                out["rises"][name][key] = {"value": float(s.sum() / np.asarray(v["n_roots"], np.float64).sum()) if "n_roots" in v else None,
                                           "rise": float(s.sum() / base.sum() - 1) if base.sum() > 0 else float("nan")}
            out["rises"][name]["A0"] = {"value": float(base.sum() / np.asarray(per["A0"]["n_roots"], np.float64).sum()) if "n_roots" in per["A0"] else None, "rise": 0.0}
        if n_seq:
            rng = np.random.default_rng(seed)
            draws = rng.integers(0, n_seq, size=(n_boot, n_seq))
            W = np.zeros((n_boot, n_seq), np.float64)
            np.add.at(W, (np.repeat(np.arange(n_boot), n_seq), draws.ravel()), 1.0)
            for name, rule, final in (("J_beta", m_r2, f"R2@{c['steps'][-1]}"), ("A_tilde", m_s4, f"S4@{c['steps'][-1]}")):
                qn = rule.get("quantity", name)
                per = q.get(qn)
                other = f"{rule.get('against', 'S2')}@{c['steps'][-1]}"
                if not per or "A0" not in per or final not in per or other not in per:
                    diffs[qn] = {"status": MISSING, "needs": ["A0", final, other]}
                    continue
                base = np.asarray(per["A0"]["sum"], np.float64)
                x, y = np.asarray(per[final]["sum"], np.float64), np.asarray(per[other]["sum"], np.float64)
                point = (x.sum() - y.sum()) / base.sum()  # r_X - r_Y = (sum_X - sum_Y) / sum_A0
                b = ((W @ x) - (W @ y)) / (W @ base)
                ok = np.isfinite(b)
                diffs[qn] = {"pair": f"{final} - {other}", "diff_points": 100 * float(point), "se_points": 100 * float(np.std(b[ok])) if ok.any() else float("nan"),
                             "lb_points": 100 * float(np.quantile(b[ok], 0.025)) if ok.any() else float("nan"),
                             "ub_points": 100 * float(np.quantile(b[ok], 0.975)) if ok.any() else float("nan"),
                             "n_sequences": int(n_seq), "n_boot": n_boot, "seed": seed, "status": "COMPUTED"}
    else:
        for qn, blk in (mech.get("rise_diff") or {}).items():
            for pair, v in blk.items():
                diffs[qn] = dict(v, pair=pair, status="GIVEN")
        if not diffs:
            out["detail"] = ("mechanics input carries neither 'quantities' nor 'rise_diff' (write it with "
                             "`assemble_gate_inputs.py mechanics` or `probe.py compare`, which emit 'quantities')")
    out["diffs"] = diffs
    share = (mech.get("advantage_share_first_100") or {}).get("R2")
    out["advantage_share_first_100"] = share
    # M-R2
    d = diffs.get(m_r2.get("quantity", "J_beta"))
    if d is not None and d.get("status") == MISSING:
        out["m_r2"] = {"status": MISSING, "reason": f"quantities lack {d.get('needs')}"}
    if d and d.get("status") in ("COMPUTED", "GIVEN") and _fin(d.get("diff_points")) and _fin(d.get("se_points")):
        rise_ok = d["diff_points"] >= float(m_r2["min_rise_diff_points"]) and d["diff_points"] >= float(m_r2["min_se_multiple"]) * d["se_points"]
        share_ok = share is not None and float(share) >= float(m_r2["min_advantage_share"])
        out["m_r2"] = {"rise_ok": bool(rise_ok), "share_ok": bool(share_ok), "share": share, "diff_points": d["diff_points"], "se_points": d["se_points"],
                       "status": PASS if (rise_ok and share_ok) else FAIL,
                       "reason": "" if (rise_ok and share_ok) else ("advantage share below 15 %" if not share_ok else "J_beta rise of R2 over S2 below 1 point or 2 SE")}
        if share is None:
            out["m_r2"]["status"] = MISSING
            out["m_r2"]["reason"] = "advantage share of R2's first 100 steps missing"
    d = diffs.get(m_s4.get("quantity", "A_tilde"))
    if d and d.get("status") in ("COMPUTED", "GIVEN") and _fin(d.get("diff_points")) and _fin(d.get("se_points")):
        ok = d["diff_points"] >= float(m_s4["min_rise_diff_points"]) and d["diff_points"] >= float(m_s4["min_se_multiple"]) * d["se_points"]
        out["m_s4"] = {"diff_points": d["diff_points"], "se_points": d["se_points"], "status": PASS if ok else FAIL,
                       "note": "" if ok else "the S4-R2 pair is uninformative about the relaxation (does not block KILL)"}
    out["status"] = out["m_r2"]["status"]
    return out


# --------------------------------------------------------------------------- pair statistics
def _invert(block: dict) -> dict:
    """Delta(Y, X) from Delta(X, Y): 1/(1+d) - 1 with the bounds swapped."""
    def inv(v):
        return (1.0 / (1.0 + v) - 1.0) if _fin(v) and v > -1 else float("nan")
    out = {"delta": inv(block.get("delta", block.get("delta_pool"))), "lb": inv(block.get("ub")), "ub": inv(block.get("lb"))}
    nol = block.get("nolast") or {}
    out["nolast"] = {"delta": inv(nol.get("delta", nol.get("delta_pool"))), "lb": inv(nol.get("ub")), "ub": inv(nol.get("lb"))}
    return out


def pair_stats(ev: dict, x: str, y: str, budget: str, source: str = "replay") -> Optional[dict]:
    """Per-set and pooled Delta(x, y) at ``budget`` with the interval bounds and the tau^-last values, from
    eval_tau's replay pairs (``source='replay'``) or live pairs (``'live'``; no tau^-last). The reverse label is
    inverted when only it exists. None when the pair is absent."""
    table = ev.get("pairs" if source == "replay" else "live_pairs") or {}
    label, rev = f"{x}:{y}", f"{y}:{x}"
    if label in table:
        entry, flip = table[label], False
    elif rev in table:
        entry, flip = table[rev], True
    else:
        return None
    out = {"source": source, "label": label, "inverted": flip, "per_set": {}, "pool": None}
    for s, per in (entry.get("per_set") or {}).items():
        b = per.get(budget)
        if not b:
            continue
        if flip:
            v = _invert(b)
            out["per_set"][s] = {"delta": v["delta"], "lb": v["lb"], "ub": v["ub"], "nolast_delta": v["nolast"]["delta"], "nolast_lb": v["nolast"]["lb"], "nolast_ub": v["nolast"]["ub"], "G": float("nan")}
        else:
            nol = b.get("nolast") or {}
            out["per_set"][s] = {"delta": b.get("delta"), "lb": b.get("lb"), "ub": b.get("ub"), "nolast_delta": nol.get("delta"), "nolast_lb": nol.get("lb"), "nolast_ub": nol.get("ub"), "G": b.get("G", float("nan"))}
    pool = (entry.get("pool") or {}).get(budget)
    if pool:
        if flip:
            v = _invert(pool)
            out["pool"] = {"delta": v["delta"], "lb": v["lb"], "ub": v["ub"], "nolast_delta": v["nolast"]["delta"], "nolast_lb": v["nolast"]["lb"], "nolast_ub": v["nolast"]["ub"]}
        else:
            nol = pool.get("nolast") or {}
            out["pool"] = {"delta": pool.get("delta_pool"), "lb": pool.get("lb"), "ub": pool.get("ub"), "nolast_delta": nol.get("delta_pool"), "nolast_lb": nol.get("lb"), "nolast_ub": nol.get("ub")}
    if not out["per_set"] and out["pool"] is None:
        return None
    return out


def _tau(ev: dict, arm: str, set_name: str, budget: str, field: str = "tau"):
    return ((ev.get("tau") or {}).get(arm, {}).get(set_name, {}).get(budget) or {}).get(field)


def _headroom(ev: dict, x: str, y: str, budget: str) -> Dict[str, float]:
    d = int(budget.split("x")[0])
    out = {}
    for s in (ev.get("meta", {}).get("sets") or SETS):
        tx, ty = _tau(ev, x, s, budget), _tau(ev, y, s, budget)
        if _fin(tx) and _fin(ty) and d + 1 - ty > 0:
            out[s] = (tx - ty) / (d + 1 - ty)
    return out


# --------------------------------------------------------------------------- G1 / G2 / depth / signature
def _endpoint_for(pair: Tuple[str, str], budget: str, g0: dict) -> Tuple[str, List[str]]:
    reasons = []
    ep = (g0["g0_8"].get("endpoint") or {}).get(budget, "replay")
    if ep == "live":
        reasons.append(f"G0.8 failed or incomplete at {budget}")
    for arm in pair:
        if arm in g0["hygiene"].get("failing_arms", []):
            ep = "live"
            reasons.append(f"{arm} failed the tree hygiene check")
    return ep, reasons


def _classes(per_set: Dict[str, dict], c2: dict, nolast: bool = False) -> Dict[str, dict]:
    go_min, neg_min, kill_max = float(c2["go_candidate"]["min_delta_set_pct"]) / 100, float(c2["go_candidate"]["min_every_set_pct"]) / 100, float(c2["kill"]["max_delta_set_pct"]) / 100
    lb_gt = float(c2["go_candidate"]["lb_gt"])
    out = {}
    for s, v in per_set.items():
        d, lb = (v.get("nolast_delta"), v.get("nolast_lb")) if nolast else (v.get("delta"), v.get("lb"))
        out[s] = {"delta": d, "lb": lb, "go": bool(_fin(d) and _fin(lb) and d >= go_min and lb > lb_gt),
                  "neg": bool(_fin(d) and d < neg_min), "kill": bool(_fin(d) and d < kill_max), "defined": bool(_fin(d))}
    return out


def _g2_outcome(classes: Dict[str, dict], c2: dict, g1_pass: Optional[bool], mech_pass: Optional[bool], n_sets_total: int) -> dict:
    n_go = sum(v["go"] for v in classes.values())
    any_neg = any(v["neg"] for v in classes.values())
    all_kill = len(classes) == n_sets_total and all(v["kill"] for v in classes.values()) and n_sets_total > 0
    complete = len(classes) == n_sets_total and all(v["defined"] for v in classes.values())
    go = complete and n_go >= int(c2["go_candidate"]["min_sets"]) and not any_neg
    kill = complete and all_kill and bool(g1_pass) and bool(mech_pass)
    if go:
        outcome = "GO-candidate"
    elif kill:
        outcome = "KILL"
    elif not complete:
        outcome = "INCONCLUSIVE"
    else:
        outcome = "GRAY"
    return {"outcome": outcome, "sets_go": n_go, "any_set_below_min": any_neg, "all_sets_below_kill": all_kill, "complete": complete,
            "kill_blocked_by": ([] if all_kill is False else [r for r, ok in (("G1", g1_pass), ("mechanics (M-R2)", mech_pass)) if not ok]) if (all_kill and not kill) else []}


def evaluate(cfg: dict, inputs: dict) -> dict:
    ev = inputs.get("eval_tau") or {}
    sets = list(ev.get("meta", {}).get("sets") or SETS)
    c1, c2, cd, cs = cfg["g1"], cfg["g2"], cfg["depth_route"], cfg["signature"]
    g2_pair, d_pair = tuple(c2["pair"]), tuple(cd["pair"])
    gate = {"meta": {"created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "interval_note": INTERVAL_NOTE,
                     "config_status": cfg.get("status"), "config_sha256": inputs.get("config_sha256"), "inputs": inputs.get("paths", {}),
                     "sets": sets, "arms": list(ev.get("meta", {}).get("arms") or [])},
            "warnings": []}
    g0 = check_g0(cfg, inputs)
    gate["g0"] = g0
    mech = mechanics_check(cfg, inputs.get("mechanics"))
    gate["mechanics"] = mech
    sel = inputs.get("selection") or {}
    x_star, xd_star = inputs.get("x_star") or sel.get("x_star"), inputs.get("xd_star") or sel.get("xd_star")
    gate["selection"] = {"x_star": x_star, "xd_star": xd_star, "source": "cli" if inputs.get("x_star") else ("selection.json" if sel else None),
                         "v_scores": sel.get("v_scores"), "flat_flags": sel.get("flat_flags"), "beta": sel.get("beta")}

    # ---- G1 (3x30) and G1-D (5x40)
    def g1_block(x, budget, min_pct, name):
        if not x:
            return {"status": MISSING, "detail": f"{name}: no X* (selection.json / --x-star)", "endpoint": None}
        ep, reasons = _endpoint_for((x, "A0"), budget, g0)
        ps = pair_stats(ev, x, "A0", budget, ep)
        blk = {"arm": x, "budget": budget, "endpoint": ep, "endpoint_reasons": reasons, "min_delta_pool_pct": min_pct}
        if ps is None or ps["pool"] is None:
            blk.update(status=MISSING, detail=f"no {ep} pair {x}:A0 at {budget} in eval_tau.json")
            return blk
        d = ps["pool"]["delta"]
        blk.update(delta_pool=d, lb=ps["pool"]["lb"], ub=ps["pool"]["ub"], per_set=ps["per_set"],
                   nolast_delta_pool=ps["pool"].get("nolast_delta"), nolast_lb=ps["pool"].get("nolast_lb"),
                   headroom_gain=_headroom(ev, x, "A0", budget),
                   zero_cycle_prompts={a: {s: _tau(ev, a, s, budget, "zero_cycle_prompts") for s in sets} for a in (x, "A0")},
                   tau_nolast={a: {s: _tau(ev, a, s, budget, "tau_nolast") for s in sets} for a in (x, "A0")},
                   status=(PASS if _fin(d) and d >= min_pct / 100 else (FAIL if _fin(d) else MISSING)))
        if ep == "live":
            blk["note"] = "live endpoint: the pair is paired by prompt, trajectories may differ; tau^-last not available for live pairs"
        return blk

    gate["g1"] = g1_block(x_star, c1["budget"], float(c1["min_delta_pool_pct"]), "G1")
    gate["g1_d"] = g1_block(xd_star, c1["depth"]["budget"], float(c1["depth"]["min_delta_pool_pct"]), "G1-D")
    g1_pass = gate["g1"]["status"] == PASS if gate["g1"]["status"] in (PASS, FAIL) else None
    g1d_pass = gate["g1_d"]["status"] == PASS if gate["g1_d"]["status"] in (PASS, FAIL) else None
    mech_pass = mech["status"] == PASS if mech["status"] in (PASS, FAIL) else None

    # ---- G2 (R2 vs S4 at 3x30)
    ep2, reasons2 = _endpoint_for(g2_pair, c2["budget"], g0)
    ps2 = pair_stats(ev, g2_pair[0], g2_pair[1], c2["budget"], ep2)
    g2 = {"pair": list(g2_pair), "budget": c2["budget"], "endpoint": ep2, "endpoint_reasons": reasons2, "rules": dict(c2["go_candidate"], kill_max_delta_set_pct=c2["kill"]["max_delta_set_pct"])}
    if ps2 is None:
        g2.update(outcome="INCONCLUSIVE", status=MISSING, detail=f"no {ep2} pair {g2_pair[0]}:{g2_pair[1]} at {c2['budget']}")
    else:
        classes = _classes(ps2["per_set"], c2)
        res = _g2_outcome(classes, c2, g1_pass, mech_pass, len(sets))
        g2.update(per_set=ps2["per_set"], pool=ps2["pool"], classes=classes, headroom_gain=_headroom(ev, g2_pair[0], g2_pair[1], c2["budget"]), **res)
        labels = {}
        pool = ps2["pool"] or {}
        labels["kill_strong"] = bool(res["outcome"] == "KILL" and _fin(pool.get("ub")) and pool["ub"] < float(c2["labels"]["kill_strong"]["max_pool_ub_pct"]) / 100)
        strong = sum(1 for v in classes.values() if v["go"] and _fin(v["delta"]) and v["delta"] >= float(c2["labels"]["strong_go"]["min_delta_set_pct"]) / 100)
        labels["strong_go"] = bool(res["outcome"] == "GO-candidate" and strong >= int(c2["labels"]["strong_go"]["min_sets"]))
        labels["tree_pg_not_effective"] = bool(res["outcome"] == "GRAY" and res["all_sets_below_kill"] and mech_pass is False and (g1_pass is True))
        # supervised flag: S2's pooled B tau above S4's (geometric mean of the per-set ratios)
        ratios = [(_tau(ev, "S2", s, c2["budget"]) or float("nan")) / (_tau(ev, "S4", s, c2["budget"]) or float("nan")) for s in sets]
        ratios = [r for r in ratios if _fin(r)]
        d_s2_s4 = (math.exp(sum(math.log(r) for r in ratios) / len(ratios)) - 1) if len(ratios) == len(sets) and ratios else float("nan")
        labels["supervised_flag"] = bool(_fin(d_s2_s4) and d_s2_s4 > 0)
        labels["delta_pool_S2_vs_S4"] = d_s2_s4
        if labels["supervised_flag"]:
            alt = pair_stats(ev, g2_pair[0], "S2", c2["budget"], ep2)
            labels["delta_pool_R2_vs_S2"] = alt["pool"]["delta"] if alt and alt["pool"] else float("nan")
        g2["labels"] = labels
        g2["status"] = "DECIDED" if res["complete"] else MISSING
        if ep2 == "live":
            g2["note"] = "live endpoint (G0.8 failed at 3x30 or a hygiene failure): paired by prompt, trajectories may differ"
    gate["g2"] = g2

    # ---- depth route (R2d vs S4d at 5x40)
    epd, reasonsd = _endpoint_for(d_pair, cd["budget"], g0)
    psd = pair_stats(ev, d_pair[0], d_pair[1], cd["budget"], epd)
    depth = {"pair": list(d_pair), "budget": cd["budget"], "endpoint": epd, "endpoint_reasons": reasonsd}
    if psd is None:
        depth.update(outcome="INCONCLUSIVE", status=MISSING, detail=f"no {epd} pair {d_pair[0]}:{d_pair[1]} at {cd['budget']}")
    else:
        cl = _classes(psd["per_set"], c2)
        res = _g2_outcome(cl, c2, g1d_pass, mech_pass, len(sets))
        name = {"GO-candidate": "GO-D", "KILL": "KILL-D", "GRAY": "GRAY-D", "INCONCLUSIVE": "INCONCLUSIVE"}[res["outcome"]]
        depth.update(per_set=psd["per_set"], pool=psd["pool"], classes=cl, outcome=name, status="DECIDED" if res["complete"] else MISSING,
                     headroom_gain=_headroom(ev, d_pair[0], d_pair[1], cd["budget"]), **{k: v for k, v in res.items() if k != "outcome"})
        # speed qualifier
        sq = cd["speed_qualifier"]
        sp_pairs = (ev.get("speed") or {}).get("pairs") or {}
        hit = [v for k, v in sp_pairs.items() if k.startswith(f"{d_pair[0]}@") and f":{d_pair[1]}@" in k]
        if hit:
            pool = hit[0]["pool"]
            ok = _fin(pool.get("delta_pool")) and pool["delta_pool"] >= float(sq["min_delta_pool_pct"]) / 100 and _fin(pool.get("lb")) and pool["lb"] > float(sq["lb_gt"])
            depth["speed_qualifier"] = {"delta_pool": pool.get("delta_pool"), "lb": pool.get("lb"), "ub": pool.get("ub"), "budgets": hit[0].get("budgets"),
                                        "status": PASS if ok else FAIL, "label": "speed-relevant" if (ok and name == "GO-D") else None}
        else:
            depth["speed_qualifier"] = {"status": MISSING, "detail": "no speed pair R2d@*:S4d@* in eval_tau.json (needs --v-replay for the best budgets and the cost model)"}
        # also reported: the 3x30 pair replayed at 5x40 and 7x50
        depth["g2_pair_deeper"] = {k: (lambda p: {"pool": p["pool"], "per_set": {s: {"delta": v["delta"], "lb": v["lb"], "ub": v["ub"]} for s, v in p["per_set"].items()}} if p else None)(pair_stats(ev, g2_pair[0], g2_pair[1], k, "replay")) for k in ("5x40", "7x50")}
    gate["depth"] = depth

    # ---- mechanism signature (framing rule)
    sig = {"applies_to_outcome": False, "conditions": {}}
    sig["conditions"]["margin_by_rl_arm"] = {"status": PASS, "note": "R2 / R2d are the only RL arms in the reduced scope"}
    mech_lbl = f"{g2_pair[0]}:{g2_pair[1]}@{c2['budget']}"
    mp = ((ev.get("mechanism") or {}).get(mech_lbl) or {}).get("_pooled")
    if mp and _fin(mp.get("diff")):
        ok = 100 * mp["diff"] >= float(cs["min_msel_minus_nsel_points"]) and _fin(mp.get("lb")) and mp["lb"] > float(cs["lb_gt"])
        sig["conditions"]["msel_minus_nsel"] = {"M_sel": mp["M_sel"], "N_sel": mp["N_sel"], "diff_points": 100 * mp["diff"], "lb_points": 100 * mp["lb"] if _fin(mp.get("lb")) else None,
                                                "ub_points": 100 * mp["ub"] if _fin(mp.get("ub")) else None, "status": PASS if ok else FAIL,
                                                "per_set": {s: {"M_sel": v["M_sel"], "N_sel": v["N_sel"], "diff_points": 100 * v["diff"] if _fin(v.get("diff")) else None} for s, v in (ev["mechanism"][mech_lbl]).items() if s != "_pooled"}}
    else:
        sig["conditions"]["msel_minus_nsel"] = {"status": MISSING, "detail": "no pooled mechanism block (denominator not positive, or eval_tau run without --g2-pair)"}
    ss = ((ev.get("stop_shift") or {}).get(mech_lbl) or {}).get("_pooled")
    if ss:
        cb, mi = ss["cut_or_beam"], ss["miss"]
        ok = _fin(cb.get("ub")) and cb["ub"] < 0 and _fin(mi.get("ub")) and mi["ub"] >= 0
        sig["conditions"]["stop_cause_shift"] = {"cut_or_beam": cb, "miss": mi, "status": PASS if ok else FAIL}
    else:
        sig["conditions"]["stop_cause_shift"] = {"status": MISSING}
    d3 = (gate["g2"].get("pool") or {}).get("delta") if gate["g2"].get("pool") else None
    d5 = (gate["depth"].get("pool") or {}).get("delta") if gate["depth"].get("pool") else None
    if _fin(d3) and _fin(d5):
        sig["conditions"]["depth_margin"] = {"delta_pool_3x30": d3, "delta_pool_5x40": d5, "status": PASS if d5 >= d3 else FAIL}
    else:
        sig["conditions"]["depth_margin"] = {"status": MISSING}
    sig["status"] = PASS if all(v.get("status") == PASS for v in sig["conditions"].values()) else (MISSING if any(v.get("status") == MISSING for v in sig["conditions"].values()) else FAIL)
    sig["claim_allowed"] = sig["status"] == PASS
    gate["signature"] = sig

    # ---- end-of-text sensitivity (tau^-last)
    sens = {"note": "every class recomputed with tau^-last (each prompt's final cycle removed); the registered outcome stands", "flags": []}
    if gate["g1"].get("status") in (PASS, FAIL) and _fin(gate["g1"].get("nolast_delta_pool")):
        nl = gate["g1"]["nolast_delta_pool"] >= float(c1["min_delta_pool_pct"]) / 100
        sens["g1_nolast"] = {"delta_pool": gate["g1"]["nolast_delta_pool"], "status": PASS if nl else FAIL}
        if (gate["g1"]["status"] == PASS) != nl:
            sens["flags"].append(f"G1 changes to {sens['g1_nolast']['status']} with tau^-last")
    if gate["g2"].get("classes") and gate["g2"]["endpoint"] == "replay":
        cl_n = _classes(gate["g2"]["per_set"], c2, nolast=True)
        g1n = sens.get("g1_nolast", {}).get("status") == PASS if "g1_nolast" in sens else g1_pass
        res_n = _g2_outcome(cl_n, c2, g1n, mech_pass, len(sets))
        sens["g2_nolast"] = {"classes": cl_n, "outcome": res_n["outcome"]}
        for s in gate["g2"]["classes"]:
            for cls in ("go", "neg", "kill"):
                if s in cl_n and gate["g2"]["classes"][s][cls] != cl_n[s][cls]:
                    sens["flags"].append(f"G2 {s}: class '{cls}' changes with tau^-last")
        if res_n["outcome"] != gate["g2"]["outcome"]:
            sens["flags"].append(f"G2 outcome would be {res_n['outcome']} with tau^-last (registered: {gate['g2']['outcome']})")
    if gate["depth"].get("classes") and gate["depth"]["endpoint"] == "replay":
        cl_n = _classes(gate["depth"]["per_set"], c2, nolast=True)
        res_n = _g2_outcome(cl_n, c2, g1d_pass, mech_pass, len(sets))
        name = {"GO-candidate": "GO-D", "KILL": "KILL-D", "GRAY": "GRAY-D", "INCONCLUSIVE": "INCONCLUSIVE"}[res_n["outcome"]]
        sens["depth_nolast"] = {"outcome": name}
        if name != gate["depth"]["outcome"]:
            sens["flags"].append(f"depth route would be {name} with tau^-last (registered: {gate['depth']['outcome']})")
    gate["sensitivity"] = sens

    # ---- outcome
    inconclusive = list(g0["required_failed_or_missing"])
    if mech["status"] == MISSING:
        # the mechanics check is a registered input of the decision (v3 section 8.3: "checked on the probe before B
        # is opened"); an absent or unreadable input is not a failed check, so it can neither block a KILL silently
        # (GRAY is terminal) nor be ignored: the gate is INCONCLUSIVE until the file is assembled
        inconclusive.append("mechanics check missing: " + str(mech.get("detail") or mech["m_r2"].get("reason") or "no M-R2 input"))
    if gate["g2"].get("endpoint") == "live" and "lossless" in g0 and g0["lossless"]["status"] == FAIL and any(a in g0["lossless"]["failing_arms"] for a in g2_pair + ("A0",)):
        inconclusive.append("lossless (live is the endpoint and a divergence is not at a near-tie)")
    if gate["g2"].get("outcome") == "INCONCLUSIVE":
        inconclusive.append("G2 pair missing or incomplete")
    if gate["g1"]["status"] == MISSING and gate["g2"].get("outcome") != "GO-candidate":
        inconclusive.append("G1 missing (X* or its pair)")
    if inconclusive:
        outcome = "INCONCLUSIVE"
    elif gate["g2"].get("outcome") == "GO-candidate":
        outcome = "GO-candidate"
    elif g1_pass is False:
        outcome = "NO-HEADROOM"
    else:
        outcome = gate["g2"]["outcome"]
    labels = []
    if outcome == "GO-candidate":
        if gate["g2"].get("labels", {}).get("strong_go"):
            labels.append("STRONG-GO")
        if g1_pass is False:
            labels.append("acted on despite NO-HEADROOM (G1 failed)")
    if outcome == "KILL" and gate["g2"].get("labels", {}).get("kill_strong"):
        labels.append("KILL-strong")
    if outcome == "GRAY" and gate["g2"].get("labels", {}).get("tree_pg_not_effective"):
        labels.append("tree PG not effective")
    if gate["g2"].get("labels", {}).get("supervised_flag"):
        labels.append("supervised flag: S2 is the bench-best supervised arm")
    if gate["depth"].get("speed_qualifier", {}).get("label"):
        labels.append("depth route: speed-relevant")
    gate["outcome"] = {"outcome": outcome, "labels": labels, "inconclusive_reasons": inconclusive,
                       "g1": gate["g1"]["status"], "g2": gate["g2"].get("outcome"), "depth": gate["depth"].get("outcome"),
                       "mechanics": mech["status"], "signature": sig["status"], "sensitivity_flags": sens["flags"],
                       "scope_note": cfg.get("outcomes", {}).get("KILL") if outcome == "KILL" else cfg.get("outcomes", {}).get(outcome)}
    return gate


# --------------------------------------------------------------------------- outputs
def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> List[str]:
    return ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def write_markdown(gate: dict, path: str) -> None:
    o = gate["outcome"]
    L = [f"# Drafter-RL gate ({gate['meta']['created']})", "", f"> {INTERVAL_NOTE}", "",
         f"**Outcome: {o['outcome']}**" + (f" — labels: {', '.join(o['labels'])}" if o["labels"] else ""), ""]
    if o["inconclusive_reasons"]:
        L += ["INCONCLUSIVE because: " + "; ".join(o["inconclusive_reasons"]), ""]
    if o.get("scope_note"):
        L += [f"Scope: {o['scope_note']}", ""]
    L += ["## G0 (kept subset)", ""]
    rows = []
    for k in ("g0_1", "g0_3", "g0_5", "g0_6", "g0_8", "g0_13", "hygiene", "lossless"):
        b = gate["g0"][k]
        rows.append([k, b["status"], b.get("detail", "")])
    L += _table(["check", "status", "detail"], rows) + [""]
    g8 = gate["g0"]["g0_8"]
    if g8.get("budgets"):
        L += ["G0.8 per budget (A0 replay/live ratio per set; S4 and R2 ratios vs A0's; (c) at 3x30):", ""]
        rows = []
        for k, blk in g8["budgets"].items():
            a = ", ".join(f"{s} {_num(v.get('ratio'), 4)}" for s, v in blk["a"].items())
            rows.append([k, blk["status"], a, "; ".join(f"{arm}: " + ", ".join(f"{s} {_num(v.get('ratio'), 4)}" for s, v in per.items()) for arm, per in blk["b"].items()),
                         _num(blk.get("c", {}).get("abs_diff_points"), 2) if "c" in blk else "–"])
        L += _table(["budget", "status", "(a) A0", "(b) arms", "(c) |diff| points"], rows) + [""]
        L += [f"Endpoints: {g8.get('endpoint')}", ""]
    m = gate["mechanics"]
    L += ["## Mechanics check (tree-pair probe)", "", f"M-R2: {m['m_r2'].get('status')} ({m['m_r2'].get('reason', '')}); M-S4: {m['m_s4'].get('status')}", ""]
    if m.get("diffs"):
        L += _table(["quantity", "pair", "rise diff (points)", "SE (points)", "LB", "UB"],
                    [[q, d.get("pair", ""), _num(d.get("diff_points"), 2), _num(d.get("se_points"), 2), _num(d.get("lb_points"), 2), _num(d.get("ub_points"), 2)] for q, d in m["diffs"].items()]) + [""]
    if m.get("rises"):
        for q, per in m["rises"].items():
            L.append(f"- {q}: " + ", ".join(f"{k} {_num(v.get('value'), 4)} (rise {_pct(v.get('rise'))})" for k, v in per.items()))
        L.append("")
    for name, blk in (("G1", gate["g1"]), ("G1-D", gate["g1_d"])):
        L += [f"## {name}: Delta_pool({blk.get('arm')}, A0) at {blk.get('budget')} — {blk['status']}", ""]
        if "delta_pool" in blk:
            L += [f"pooled {_pct(blk['delta_pool'])} [{_pct(blk['lb'])}, {_pct(blk['ub'])}] (endpoint {blk['endpoint']}); tau^-last pooled {_pct(blk.get('nolast_delta_pool'))}", ""]
            L += _table(["set", "Delta", "LB", "UB", "G", "zero-cycle X*/A0"],
                        [[s, _pct(v["delta"]), _pct(v["lb"]), _pct(v["ub"]), _num(blk["headroom_gain"].get(s)), f"{blk['zero_cycle_prompts'][blk['arm']].get(s)} / {blk['zero_cycle_prompts']['A0'].get(s)}"] for s, v in blk["per_set"].items()]) + [""]
        elif blk.get("detail"):
            L += [blk["detail"], ""]
    for name, blk in (("G2", gate["g2"]), ("Depth route", gate["depth"])):
        L += [f"## {name}: {blk['pair'][0]} vs {blk['pair'][1]} at {blk['budget']} — {blk.get('outcome')} (endpoint {blk['endpoint']})", ""]
        if blk.get("per_set"):
            pool = blk.get("pool") or {}
            L += [f"pooled {_pct(pool.get('delta'))} [{_pct(pool.get('lb'))}, {_pct(pool.get('ub'))}]; tau^-last pooled {_pct(pool.get('nolast_delta'))}", ""]
            L += _table(["set", "Delta", "LB", "UB", "G", "GO class", "< -1 %", "< +2 %", "Delta^-last"],
                        [[s, _pct(v["delta"]), _pct(v["lb"]), _pct(v["ub"]), _num(blk["headroom_gain"].get(s)), blk["classes"][s]["go"], blk["classes"][s]["neg"], blk["classes"][s]["kill"], _pct(v.get("nolast_delta"))] for s, v in blk["per_set"].items()]) + [""]
            if blk.get("kill_blocked_by"):
                L += [f"KILL blocked by: {', '.join(blk['kill_blocked_by'])}", ""]
            if blk.get("labels"):
                L += ["labels: " + json.dumps({k: v for k, v in blk["labels"].items()}, default=str), ""]
            if blk.get("speed_qualifier"):
                sq = blk["speed_qualifier"]
                L += [f"speed qualifier: {sq['status']} (pooled {_pct(sq.get('delta_pool'))} [{_pct(sq.get('lb'))}, {_pct(sq.get('ub'))}] at budgets {sq.get('budgets')})", ""]
            if blk.get("g2_pair_deeper"):
                for k, v in blk["g2_pair_deeper"].items():
                    L.append(f"- R2 vs S4 replayed at {k}: pooled {_pct((v or {}).get('pool', {}).get('delta')) if v else '–'}")
                L.append("")
        elif blk.get("detail"):
            L += [blk["detail"], ""]
    sig = gate["signature"]
    L += [f"## Mechanism signature (framing rule, does not change the outcome): {sig['status']}", ""]
    for k, v in sig["conditions"].items():
        L.append(f"- {k}: {v.get('status')} " + json.dumps({kk: vv for kk, vv in v.items() if kk not in ('status', 'per_set', 'cut_or_beam', 'miss')}, default=str))
    L.append("")
    L += ["## End-of-text sensitivity (tau^-last)", ""] + ([f"- {f}" for f in gate["sensitivity"]["flags"]] or ["- no class change"]) + [""]
    if gate.get("warnings"):
        L += ["## warnings", ""] + [f"- {w}" for w in gate["warnings"]]
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


def write_outputs(gate: dict, out_dir: str) -> Dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    paths = {"json": os.path.join(out_dir, "gate.json"), "md": os.path.join(out_dir, "gate.md"), "decision": os.path.join(out_dir, "g2_decision.json")}
    write_json(paths["json"], _jsonable(gate))
    write_markdown(gate, paths["md"])
    o = gate["outcome"]
    write_json(paths["decision"], {"outcome": o["outcome"], "labels": o["labels"], "inconclusive_reasons": o["inconclusive_reasons"],
                                   "g1": o["g1"], "g2": o["g2"], "depth": o["depth"], "mechanics": o["mechanics"], "signature": o["signature"],
                                   "endpoint_g2": gate["g2"].get("endpoint"), "endpoint_depth": gate["depth"].get("endpoint"),
                                   "created": gate["meta"]["created"], "config_sha256": gate["meta"].get("config_sha256"),
                                   "code_hash": gate["meta"].get("code_hash"), "interval_note": INTERVAL_NOTE})
    return paths


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


# --------------------------------------------------------------------------- command line
def _kv(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="compute the gate")
    r.add_argument("--config", required=True)
    r.add_argument("--eval-tau", required=True)
    r.add_argument("--out-dir", required=True)
    r.add_argument("--selection", default=None)
    r.add_argument("--x-star", default=None)
    r.add_argument("--xd-star", default=None)
    r.add_argument("--mechanics", default=None)
    r.add_argument("--tests", default=None)
    r.add_argument("--g06", action="append", default=[], help="NAME=<features dir | json> (train, v, b)")
    r.add_argument("--g013", default=None)
    r.add_argument("--live-summary", action="append", default=[], help="ARM=<eval_live summary.json>")
    r.add_argument("--code-hash", default=None, help="CODE_HASH.txt of the freeze")
    r.add_argument("--prereg", default=None, help="PREREG.md included in the code hash")
    r.add_argument("--manifest-dir", default="vispec_data/drafter_rl/data/manifests")
    r.add_argument("--allow-hash-mismatch", default=None, metavar="REASON", help="run despite a code-hash mismatch; the reason is logged")
    t = sub.add_parser("run-tests", help="run the required CPU tests (G0.1) and record the result")
    t.add_argument("--config", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--only", default=None, help="comma-separated test ids")
    h = sub.add_parser("hash", help="code hash of the freeze (section 12.4)")
    h.add_argument("--config", required=True)
    h.add_argument("--prereg", default=None)
    h.add_argument("--manifest-dir", default="vispec_data/drafter_rl/data/manifests")
    h.add_argument("--write", default=None, help="write CODE_HASH.txt")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.command == "run-tests":
        cfg = load_config(args.config)
        res = run_tests(cfg, _REPO_ROOT, args.out, only=[x for x in (args.only or "").split(",") if x] or None)
        bad = [k for k, v in res["results"].items() if v["status"] != PASS]
        log(f"{len(res['results']) - len(bad)} test scripts pass, failed/missing: {bad or 'none'}; wrote {args.out}")
        return 1 if bad else 0
    if args.command == "hash":
        cfg_path = os.path.abspath(args.config)
        digest, files = code_hash(_REPO_ROOT, [args.prereg, cfg_path], manifest_digests(args.manifest_dir))
        if args.write:
            with open(args.write, "w") as f:
                f.write(digest + "\n")
            log(f"wrote {args.write}")
        print(digest)
        return 0
    cfg = load_config(args.config)
    inputs = {"paths": {k: v for k, v in vars(args).items() if k not in ("command",)}}
    inputs["config_sha256"] = _sha256_file(args.config)
    inputs["eval_tau"] = read_json(args.eval_tau)
    if inputs["eval_tau"] is None:
        raise SystemExit(f"eval_tau.json not found: {args.eval_tau}")
    inputs["selection"] = read_json(args.selection) if args.selection else None
    inputs["x_star"], inputs["xd_star"] = args.x_star, args.xd_star
    inputs["mechanics"] = read_json(args.mechanics) if args.mechanics else None
    inputs["tests"] = read_json(args.tests) if args.tests else None
    inputs["g06"] = _kv(args.g06) or None
    inputs["g013"] = read_json(args.g013) if args.g013 else None
    inputs["live_summaries"] = {k: read_json(v) for k, v in _kv(args.live_summary).items()} or None
    hash_info = None
    if args.code_hash:
        want = open(args.code_hash).read().strip()
        digest, _ = code_hash(_REPO_ROOT, [args.prereg, os.path.abspath(args.config)], manifest_digests(args.manifest_dir))
        hash_info = {"expected": want, "actual": digest, "match": want == digest, "override_reason": args.allow_hash_mismatch}
        if want != digest and not args.allow_hash_mismatch:
            raise SystemExit(f"code hash {digest[:12]} differs from CODE_HASH.txt {want[:12]}: log the change in PREREG section 15 and pass --allow-hash-mismatch REASON")
    gate = evaluate(cfg, inputs)
    gate["meta"]["code_hash"] = hash_info
    if hash_info and not hash_info["match"]:
        gate["warnings"].append(f"code hash mismatch overridden: {args.allow_hash_mismatch}")
    paths = write_outputs(gate, args.out_dir)
    log(f"outcome {gate['outcome']['outcome']} {gate['outcome']['labels']}; wrote {paths['json']}, {paths['md']}, {paths['decision']}")
    return 0


if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(main())
