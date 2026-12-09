"""Assembles the hand-free inputs of gate.py from run directories (PREREG v3 sections 5, 8.3, 8.6; the
2026-12-02 review items D1 / D7): the mechanics file, selection.json and the cost-overrun projection. CPU, no
torch. Every rule below is the registered one; the gate recomputes the mechanics statistics itself from the
per-sequence sums written here.

mechanics  <out>/probe/step_<N>.json of the runs (train.py's probe hook; probe.py's schema) + summary.json ->
           {"quantities": {J_beta | A_tilde | A_det: {"A0": {"sum": [per sequence], "n_roots": [...]}, "<arm>@<step>": {...}}},
            "advantage_share_first_100": {"R2": share}, "sequence_ids", "n_boot", "seed", "sources", "preview"}
           A0 = --a0 (probe.py run on A0) or the step-0 probe of the first --run; every run's step-0 probe must
           equal it (same roots, same sums: "the step-0 values equal A0's by construction"; a copied --a0-probe
           satisfies this trivially). probe.align raises when the roots differ between runs (the probe's P_s is
           fixed: --probe-max-roots, not --max-roots).
selection  screening trials and main runs -> selection.json {"x_star", "xd_star", "v_scores", "v_scores_5x40",
           "flat_flags", "beta", "beta_fallback", "screening", "main", "checkpoint_hashes", "g05_sequential_vscore"}:
           per arm the argmax V-score over its trials, within --tie-pct (0.3 %, relative) the smaller LR (S2) or
           the smaller lambda (S4, R2); X* = argmax 3x30 V-score over {S2, S4, R2} main runs; XD* = argmax 5x40
           V-score over {S2, S4, R2, S4d, R2d}; "tree term flat at this lambda" when the selected S4 / R2 trial is
           within --flat-pct of the selected S2 trial; the beta fallback readout from the first R2 trial's
           advantage share over its first 100 steps (< 15 % -> beta 1.0 for every tree arm; reported, the
           operator restarts the trial); --g05-sequential ARM=<V-score> replaces an arm's batched V-score by its
           sequential one (G0.5 failure) and lists the arm under g05_sequential_vscore.
cost       stage-1 smoke summaries (seconds_per_step, effective_batch) -> cost_projection.json: GPU-h of stages
           2-4 with the registered run lengths; above --max-gpu-h (50) the fallback lengths (1,500 / 375 steps).

Public API
  read_probe(path) -> dict;  probe_steps(run_dir) -> {step: path}
  assemble_mechanics(runs: {arm: run_dir}, a0_path=None, steps=None, n_boot=2000, seed=20261130, atol=0.0) -> dict
  select_trial(trials, arm, tie_pct=0.3) -> (selected trial dict, rule text)
  assemble_selection(screening: {arm: [trial dicts]}, main: {arm: run dict}, *, beta, tie_pct, flat_pct, min_share, g05_sequential) -> dict
  run_record(run_dir, label="") -> dict  (lr, lam, beta, V-scores, advantage share, fingerprint, ratio at step 0)
  cost_projection(per_seq_seconds: {arm: s}, *, max_gpu_h=50.0, ...) -> dict
  main(argv) -> int
Command line
  python -m vispec.drafter_rl.assemble_gate_inputs mechanics --run S2=<out> --run S4=<out> --run R2=<out> [--a0 <A0 probe json>] \
      --out mechanics.json [--steps 1000,2000] [--n-boot 2000] [--boot-seed 20261130]
  python -m vispec.drafter_rl.assemble_gate_inputs selection --screening S2:lr3e-6=<out> --screening S2:lr1e-5=<out> \
      --screening S4:lam0.5=<out> ... --main S2=<out> --main S4=<out> --main R2=<out> --main S4d=<out> --main R2d=<out> \
      --out selection.json [--beta 0.5] [--tie-pct 0.3] [--flat-pct 0.3] [--g05-sequential R2=1.021]
  python -m vispec.drafter_rl.assemble_gate_inputs cost --smoke S2=<out> --smoke S4=<out> --smoke R2=<out> --smoke S4d=<out> --smoke R2d=<out> \
      --out cost_projection.json [--max-gpu-h 50]
Importing this module never imports setproctitle; the title is set in the __main__ guard only.
"""

import argparse
import glob
import json
import os
import re
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from vispec.drafter_rl import probe as probe_mod  # noqa: E402

KEYS = ("A_det", "J_beta", "A_tilde")
PRIMARY, DEPTH = "3x30", "5x40"
X_STAR_ARMS = ("S2", "S4", "R2")
XD_STAR_ARMS = ("S2", "S4", "R2", "S4d", "R2d")
TREE_ARMS = ("S4", "R2", "S4d", "R2d")
MAIN_STEPS, SCREEN_STEPS, SEQ_PER_STEP = 2000, 500, 6
MAIN_ARMS = ("S2", "S4", "R2", "S4d", "R2d")
SCREEN_TRIALS = {"S2": 2, "S4": 2, "R2": 2}
FIXED_GPU_H = {"screening_v_replays": 6 * 0.08, "main_v_curves": 15 * 0.07, "probe": 0.5, "b_replays": 6 * 0.4, "live": 6 * 0.36}
FALLBACK_STEPS = {"main": 1500, "screening": 375}


def log(message):
    print(f"[assemble] {message}", flush=True)


def _kv(items: Sequence[str]) -> Dict[str, str]:
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _read_json(path: str):
    with open(path) as f:
        return json.load(f)


# --------------------------------------------------------------------------- mechanics
def read_probe(path: str) -> dict:
    res = _read_json(path)
    if "per_sequence" not in res:
        raise ValueError(f"{path}: not a probe.py output (no per_sequence)")
    return res


def probe_steps(run_dir: str) -> Dict[int, str]:
    out = {}
    for p in glob.glob(os.path.join(run_dir, "probe", "step_*.json")):
        m = re.match(r"step_(\d+)\.json$", os.path.basename(p))
        if m:
            out[int(m.group(1))] = p
    return dict(sorted(out.items()))


def _same_probe(a: dict, b: dict, atol: float = 0.0) -> Tuple[bool, str]:
    ta = {r["sample_id"]: r for r in a["per_sequence"]}
    tb = {r["sample_id"]: r for r in b["per_sequence"]}
    if set(ta) != set(tb):
        return False, f"sequence sets differ ({len(ta)} vs {len(tb)})"
    worst = 0.0
    for sid, ra in ta.items():
        rb = tb[sid]
        if list(ra["roots"]) != list(rb["roots"]):
            return False, f"{sid}: roots differ"
        for k in KEYS:
            worst = max(worst, abs(float(ra["sums"][k]) - float(rb["sums"][k])))
    return worst <= atol, f"max |sum difference| {worst:g}"


def assemble_mechanics(runs: Dict[str, str], a0_path: Optional[str] = None, steps: Optional[Sequence[int]] = None, n_boot: int = 2000,
                       seed: int = 20261130, atol: float = 0.0, log=log) -> dict:
    """The gate's mechanics input from the runs' probe files (see the module docstring)."""
    if not runs:
        raise ValueError("no runs")
    found = {arm: probe_steps(d) for arm, d in runs.items()}
    for arm, st in found.items():
        if not st:
            raise FileNotFoundError(f"{arm}: no probe/step_*.json in {runs[arm]}")
    sources = {}
    if a0_path:
        a0 = read_probe(a0_path)
        sources["A0"] = os.path.abspath(a0_path)
    else:
        first = next(iter(runs))
        if 0 not in found[first]:
            raise FileNotFoundError(f"{first}: no probe/step_0.json (pass --a0)")
        a0 = read_probe(found[first][0])
        sources["A0"] = os.path.abspath(found[first][0])
    # every run's step-0 probe equals A0 by construction (same code, seeds and roots)
    step0_checks = {}
    for arm, st in found.items():
        if 0 in st:
            same, why = _same_probe(a0, read_probe(st[0]), atol)
            step0_checks[arm] = {"path": st[0], "equal": bool(same), "detail": why}
            if not same:
                raise ValueError(f"{arm}: its step-0 probe differs from A0's ({why}); the probes were not run with the same settings "
                                 f"(--probe-max-roots, --beta, --probe-trees, --seed) or --a0 is not this A0")
    arms = {}
    for arm, st in found.items():
        for step, path in st.items():
            if step == 0 or (steps is not None and step not in set(int(s) for s in steps)):
                continue
            res = read_probe(path)
            label = f"{arm}@{step}"
            meta = res.get("meta") or {}
            if meta.get("arm") not in (None, arm):
                raise ValueError(f"{path}: written by arm {meta.get('arm')}, listed as {arm}")
            arms[label] = res
            sources[label] = os.path.abspath(path)
    if not arms:
        raise ValueError("no probe beyond step 0 found")
    ids = probe_mod.align([a0] + list(arms.values()))  # raises when the roots differ between checkpoints
    if not ids:
        raise ValueError("no sequence is shared by every probe")
    shares = {}
    for arm, d in runs.items():
        sp = os.path.join(d, "summary.json")
        if os.path.isfile(sp):
            s = _read_json(sp)
            if s.get("advantage_share_first_100") is not None:
                shares[arm] = float(s["advantage_share_first_100"])
    out = {"created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "n_boot": int(n_boot), "seed": int(seed), "cluster": "probe sequence",
           "sequence_ids": ids, "n_sequences": len(ids), "quantities": probe_mod.quantities(a0, arms, ids), "advantage_share_first_100": shares,
           "sources": sources, "step0_checks": step0_checks, "a0_meta": a0.get("meta"),
           "seed_variance": "not estimated (one training seed per arm)"}
    # a preview of the registered pairs at the last step (gate.py recomputes everything from `quantities`)
    try:
        last = {}
        for label in arms:
            base, step = probe_mod.arm_base(label), probe_mod.arm_step(label)
            if base not in last or (step or 0) > (probe_mod.arm_step(last[base]) or 0):
                last[base] = label
        prev = probe_mod.mechanics(a0, {label: arms[label] for label in last.values()}, n_boot=min(int(n_boot), 500), seed=int(seed),
                                   advantage_share=shares or None)
        out["preview"] = {"verdicts": prev["verdicts"], "note": "preview with <= 500 replicates; the gate recomputes M-R2 / M-S4 with its own bootstrap"}
    except ValueError as e:  # a missing pair is not an assembly error
        out["preview"] = {"error": str(e)}
    if log is not None:
        log(f"mechanics: A0 + {sorted(arms)} on {len(ids)} sequences; advantage shares {shares}")
    return out


# --------------------------------------------------------------------------- selection
def run_record(run_dir: str, label: str = "") -> dict:
    """What selection needs from one run: lr, lambda, beta, the V-scores of the last V step, the advantage share,
    the final fingerprint, the step-0 gradient-norm ratio."""
    s = _read_json(os.path.join(run_dir, "summary.json"))
    vs = s.get("v_scores") or {}
    steps = sorted(int(k) for k in vs if vs[k])
    last = vs[str(steps[-1])] if steps else {}
    ratio0 = None
    log_path = os.path.join(run_dir, "train_log.jsonl")
    if os.path.isfile(log_path):
        with open(log_path) as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    if row.get("step") == 1 and row.get("ratio"):
                        ratio0 = row["ratio"].get("term_over_s2")
                    break
    fp = s.get("final_fingerprint")
    final_dir = os.path.join(run_dir, "ckpt", "final")
    return {"label": label, "out": os.path.abspath(run_dir), "arm": s.get("arm"), "lr": s.get("lr"), "lam": s.get("lam"), "beta": s.get("beta"),
            "steps": s.get("steps"), "screening": s.get("screening"), "v_step": steps[-1] if steps else None,
            "v_score": (last or {}).get(PRIMARY), "v_score_5x40": (last or {}).get(DEPTH), "v_scores_all": vs,
            "attempt": s.get("attempt"), "rescued": s.get("rescued"), "advantage_share_first_100": s.get("advantage_share_first_100"),
            "ratio_step0": ratio0, "final_fingerprint": fp, "final_checkpoint": final_dir if os.path.isdir(final_dir) else None}


def select_trial(trials: Sequence[dict], arm: str, tie_pct: float = 0.3) -> Tuple[dict, str]:
    """argmax V-score; within ``tie_pct`` (relative) of the best, the smaller LR (S2) or the smaller lambda."""
    scored = [t for t in trials if t.get("v_score") is not None]
    if not scored:
        raise ValueError(f"{arm}: no trial has a V-score")
    best = max(t["v_score"] for t in scored)
    tol = float(tie_pct) / 100.0
    near = [t for t in scored if best - t["v_score"] <= tol * best]
    key = (lambda t: float(t["lr"])) if arm == "S2" else (lambda t: float(t["lam"]) if t.get("lam") is not None else float("inf"))
    pick = min(near, key=key)
    rule = f"argmax V-score ({best:.5f}); {len(near)} trial(s) within {tie_pct} %: the smallest {'LR' if arm == 'S2' else 'lambda'} ({pick['label']})"
    return pick, rule


def assemble_selection(screening: Dict[str, List[dict]], main: Dict[str, dict], *, beta: float = 0.5, tie_pct: float = 0.3, flat_pct: float = 0.3,
                       min_share: float = 0.15, g05_sequential: Optional[Dict[str, float]] = None, log=log) -> dict:
    out = {"created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "beta": float(beta), "rules": {"tie_pct": tie_pct, "flat_pct": flat_pct, "beta_fallback_min_share": min_share},
           "screening": {}, "main": {}, "seed_variance": "not estimated (one training seed per arm)"}
    sel = {}
    for arm, trials in screening.items():
        pick, rule = select_trial(trials, arm, tie_pct)
        sel[arm] = pick
        out["screening"][arm] = {"trials": trials, "selected": pick["label"], "selected_lr": pick["lr"], "selected_lam": pick["lam"], "rule": rule}
    flat = {}
    if "S2" in sel:
        for arm in ("S4", "R2"):
            if arm in sel:
                d = abs(sel[arm]["v_score"] / sel["S2"]["v_score"] - 1.0) if sel["S2"]["v_score"] else float("nan")
                flat[arm] = bool(d <= float(flat_pct) / 100.0)
                out["screening"][arm]["vs_selected_s2_pct"] = 100.0 * d
                out["screening"][arm]["flat_flag"] = flat[arm]
                if flat[arm]:
                    out["screening"][arm]["label"] = "tree term flat at this lambda"
    # beta fallback readout: the first R2 trial (smallest lambda, the registered order) over its first 100 steps
    r2 = screening.get("R2") or []
    if r2:
        first = min(r2, key=lambda t: float(t["lam"]) if t.get("lam") is not None else float("inf"))
        share = first.get("advantage_share_first_100")
        trig = (share is not None) and float(share) < float(min_share)
        out["beta_fallback"] = {"first_r2_trial": first["label"], "advantage_share_first_100": share, "triggered": bool(trig),
                                "beta_registered": 0.5, "beta_if_triggered": 1.0, "applies_to": list(TREE_ARMS),
                                "note": "when triggered, the first R2 trial restarts at beta 1.0 and every tree arm uses beta 1.0 (v3 section 5)"}
        if share is not None and trig and abs(float(beta) - 1.0) > 1e-12:
            out["warnings"] = [f"the beta fallback is triggered (share {share:.3f} < {min_share}) but --beta is {beta}"]
    # main runs: X*, XD*
    v3, v5, fps = {}, {}, {}
    for arm, rec in main.items():
        v = rec.get("v_score")
        if g05_sequential and arm in g05_sequential:
            rec = dict(rec, v_score_batched=v, v_score=float(g05_sequential[arm]), v_score_source="sequential replay (G0.5 fallback)")
            v = rec["v_score"]
        out["main"][arm] = rec
        if v is not None:
            v3[arm] = float(v)
        if rec.get("v_score_5x40") is not None:
            v5[arm] = float(rec["v_score_5x40"])
        if rec.get("final_fingerprint"):
            fps[arm] = rec["final_fingerprint"]
    x_cands = {a: v3[a] for a in X_STAR_ARMS if a in v3}
    xd_cands = {a: v5[a] for a in XD_STAR_ARMS if a in v5}
    out["x_star"] = max(x_cands, key=x_cands.get) if x_cands else None
    out["xd_star"] = max(xd_cands, key=xd_cands.get) if xd_cands else None
    out["x_star_rule"] = f"argmax 3x30 V-score over {list(X_STAR_ARMS)}: {x_cands}"
    out["xd_star_rule"] = f"argmax 5x40 V-score over {list(XD_STAR_ARMS)}: {xd_cands}"
    out["v_scores"] = v3
    out["v_scores_5x40"] = v5
    out["flat_flags"] = flat
    out["checkpoint_hashes"] = fps
    out["g05_sequential_vscore"] = sorted(g05_sequential) if g05_sequential else []
    missing = [a for a in MAIN_ARMS if a not in main]
    if missing:
        out.setdefault("warnings", []).append(f"main runs missing: {missing} (X*/XD* chosen over the present ones only)")
    if log is not None:
        log(f"selection: X* = {out['x_star']} {x_cands}; XD* = {out['xd_star']} {xd_cands}; flat {flat}; beta fallback {out.get('beta_fallback', {}).get('triggered')}")
    return out


# --------------------------------------------------------------------------- cost
def cost_projection(per_seq_seconds: Dict[str, float], *, max_gpu_h: float = 50.0, main_steps: int = MAIN_STEPS, screen_steps: int = SCREEN_STEPS,
                    seq_per_step: int = SEQ_PER_STEP, fixed: Optional[Dict[str, float]] = None) -> dict:
    """GPU-hours of stages 2-4 from the measured seconds per sequence (v3 section 11 accounting) and the
    cost-overrun rule (section 8.6)."""
    fixed = dict(FIXED_GPU_H if fixed is None else fixed)
    rows = {}
    screening_h = main_h = 0.0
    for arm in MAIN_ARMS:
        s = per_seq_seconds.get(arm)
        if s is None:
            rows[arm] = {"seconds_per_sequence": None, "note": "no smoke measurement"}
            continue
        m_h = main_steps * seq_per_step * float(s) / 3600.0
        t = SCREEN_TRIALS.get(arm, 0)
        s_h = t * screen_steps * seq_per_step * float(s) / 3600.0
        rows[arm] = {"seconds_per_sequence": float(s), "main_gpu_h": m_h, "screening_trials": t, "screening_gpu_h": s_h}
        main_h += m_h
        screening_h += s_h
    stage2 = screening_h + fixed["screening_v_replays"]
    stage3 = main_h + fixed["main_v_curves"] + fixed["probe"]
    stage4 = fixed["b_replays"] + fixed["live"]
    total = stage2 + stage3 + stage4
    over = total > float(max_gpu_h)
    scale = FALLBACK_STEPS["main"] / main_steps
    return {"per_arm": rows, "fixed_gpu_h": fixed, "stage2_gpu_h": stage2, "stage3_gpu_h": stage3, "stage4_gpu_h": stage4, "total_stages_2_to_4_gpu_h": total,
            "max_gpu_h": float(max_gpu_h), "overrun": bool(over), "measured_arms": [a for a in MAIN_ARMS if per_seq_seconds.get(a) is not None],
            "if_overrun": {"main_steps": FALLBACK_STEPS["main"], "screening_steps": FALLBACK_STEPS["screening"],
                           "projected_total_gpu_h": (screening_h + main_h) * scale + fixed["screening_v_replays"] + fixed["main_v_curves"] + fixed["probe"] + stage4},
            "steps_to_use": {"main": FALLBACK_STEPS["main"] if over else main_steps, "screening": FALLBACK_STEPS["screening"] if over else screen_steps},
            "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


# --------------------------------------------------------------------------- command line
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    m = sub.add_parser("mechanics")
    m.add_argument("--run", action="append", default=[], help="ARM=<run dir> (repeat: S2, S4, R2)")
    m.add_argument("--a0", default=None, help="A0's probe json (probe.py run); default: the first run's step-0 probe")
    m.add_argument("--steps", default=None, help="comma-separated steps to include (default: every step > 0 found)")
    m.add_argument("--n-boot", type=int, default=2000)
    m.add_argument("--boot-seed", type=int, default=20261130)
    m.add_argument("--atol", type=float, default=0.0, help="tolerance of the step-0 = A0 check on the per-sequence sums")
    m.add_argument("--out", required=True)
    s = sub.add_parser("selection")
    s.add_argument("--screening", action="append", default=[], help="ARM:LABEL=<run dir> (repeat)")
    s.add_argument("--main", action="append", default=[], help="ARM=<run dir> (repeat)")
    s.add_argument("--beta", type=float, default=0.5)
    s.add_argument("--tie-pct", type=float, default=0.3)
    s.add_argument("--flat-pct", type=float, default=0.3)
    s.add_argument("--min-advantage-share", type=float, default=0.15)
    s.add_argument("--g05-sequential", action="append", default=[], help="ARM=<sequential V-score> (G0.5 fallback)")
    s.add_argument("--out", required=True)
    c = sub.add_parser("cost")
    c.add_argument("--smoke", action="append", default=[], help="ARM=<smoke run dir> (summary.json with seconds_per_step and effective_batch)")
    c.add_argument("--max-gpu-h", type=float, default=50.0)
    c.add_argument("--out", required=True)
    return p.parse_args(argv)


def _write(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=str)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.command == "mechanics":
        runs = _kv(args.run)
        steps = [int(x) for x in args.steps.split(",") if x.strip()] if args.steps else None
        out = assemble_mechanics(runs, args.a0, steps, n_boot=args.n_boot, seed=args.boot_seed, atol=args.atol)
        _write(args.out, out)
        log(f"wrote {args.out}")
        return 0
    if args.command == "selection":
        screening: Dict[str, List[dict]] = {}
        for spec in args.screening:
            name, d = spec.split("=", 1)
            arm, label = (name.split(":", 1) + [""])[:2]
            screening.setdefault(arm, []).append(run_record(d, label or os.path.basename(os.path.normpath(d))))
        main_runs = {arm: run_record(d, arm) for arm, d in _kv(args.main).items()}
        g05 = {k: float(v) for k, v in _kv(args.g05_sequential).items()} or None
        out = assemble_selection(screening, main_runs, beta=args.beta, tie_pct=args.tie_pct, flat_pct=args.flat_pct, min_share=args.min_advantage_share,
                                 g05_sequential=g05)
        _write(args.out, out)
        log(f"wrote {args.out}")
        return 0
    per_seq = {}
    for arm, d in _kv(args.smoke).items():
        s = _read_json(os.path.join(d, "summary.json"))
        per_seq[arm] = float(s["seconds_per_step"]) / float(s.get("effective_batch", SEQ_PER_STEP))
    out = cost_projection(per_seq, max_gpu_h=args.max_gpu_h)
    _write(args.out, out)
    log(f"stages 2-4: {out['total_stages_2_to_4_gpu_h']:.1f} GPU-h (limit {args.max_gpu_h}); overrun {out['overrun']}; steps {out['steps_to_use']}; wrote {args.out}")
    return 0


if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(main())
