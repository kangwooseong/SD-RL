"""Readout tables of PREREG_draft.md section 5 (R1-R8) from the run logs and report/killtest.json (CPU).

    python -m vispec.dvlm.report [--runs-dir ...] [--report-dir ...] [--r1] [--r1-full-hidden] [--max-units 20000]
    -> <report>/readouts.json and readouts.md

  R1  out-of-fold (5 group folds) AUROC / log-loss of the contraction label (O1 trajectories, O1+ on its prompts)
      and the safe label with: c_i alone; all scalars; scalars + 64-d hidden; scalars + full hidden on the 8
      sampled steps of the O1 runs (logistic probe; --r1-full-hidden). Readout only (critique B3a).
  R2  classifier capture and choice (killtest G3)                R5  planning share S (killtest G3)
  R3  census: per run positions_differing / divergence / harmless rate / forwards, compounding, horizon slope
      (census.summarize); the literal placebo's B0-equality rate and placebo_other (review defect 3)
  R4  mean |S_t| (tokens per step) of O1, O1+, H_q's exact arms, classifier arms; argmax-flip fraction between
      consecutive forwards (B0, O1 traces); share of O1 commits below H_q's threshold (threshold configs);
      Spearman correlation of the O1+ commit order with the first-step confidence order
  R6  O4 / O1+ and convergence (killtest G4)                      R7  wall-clock: cached t_b0 / t_hq / t_clf,
      exact arms, prefill (prompt build), policy overhead and our loop's own per-step overhead (logging; nit 14)
  R8  calibration (killtest G0(e)) + docvqa B0 ANLS
Public API: readouts(runs_dir, report_dir, cfg=None, r1=False, r1_full_hidden=False, max_units=20000) -> dict;
render(dict) -> markdown; main(argv=None). Importing this module neither imports setproctitle nor touches a GPU.
"""

import argparse
import json
import os
import sys

if __name__ == "__main__":
    for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(_v, "4")

import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from vispec.dvlm import census as CEN  # noqa: E402
from vispec.dvlm import features as F  # noqa: E402
from vispec.dvlm import killtest as K  # noqa: E402
from vispec.dvlm import labels as LB  # noqa: E402
from vispec.dvlm import metrics as MET  # noqa: E402
from vispec.dvlm import run as R  # noqa: E402
from vispec.dvlm import train_clf as TC  # noqa: E402


def _mean(x):
    x = [v for v in x if v is not None and not (isinstance(v, float) and np.isnan(v))]
    return float(np.mean(x)) if x else None


def _trajs(runs, s, arm, mask_id):
    out = {}
    for path in R._jsonl_files(runs, s, arm):
        for row, tr in F.run_trajectories(path, mask_id=mask_id):
            out[str(row["sample_id"])] = (row, tr)
    return out


def _spearman(a, b):
    if len(a) < 3:
        return None
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


# --------------------------------------------------------------------------- R1
def _full_hidden_units(row, tr, ystar, vc, max_units, rng):
    """Units of the 8 sampled steps of a decode.py log with the full hidden state (fullh{t}_*)."""
    with np.load(row["npz"]) as z:
        steps = sorted(int(k[5:-4]) for k in z.files if k.startswith("fullh") and k.endswith("_pos"))
        Xs, ys, ss = [], [], []
        for t in steps:
            if t >= tr["masked"].shape[0]:
                continue
            idx, X = F.state_features(tr["masked"][t], tr["x0"][t], tr["conf"][t], tr["entropy"][t], tr["margin"][t], t,
                                      tr["L"], tr["stop_position"][t], tr["block_end"][t], vc)
            if not len(idx):
                continue
            pos = np.asarray(z[f"fullh{t}_pos"], dtype=np.int64)
            H = np.asarray(z[f"fullh{t}_hidden"], dtype=np.float32)[np.searchsorted(pos, idx)]
            Xs.append(np.concatenate([X, H], axis=1))
            ys.append(tr["commit"][t][idx])
            ss.append(ystar[idx] == tr["x0"][t][idx])
    if not Xs:
        return None
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(ss)


def r1(runs, cfg, s, vc, full_hidden=False, max_units=20000):
    mask_id, eos_id = cfg["mask_id"], cfg["eos_id"]
    b0 = R.load_arm_rows(runs, s, "b0")
    ystar = {sid: R.ystar_window(r, mask_id, eos_id).numpy() for sid, r in b0.items()}
    o1, o1p = _trajs(runs, s, "o1", mask_id), _trajs(runs, s, "o1plus", mask_id)
    items = [(o1p.get(k, o1[k])[0], o1p.get(k, o1[k])[1], ystar[k]) for k in sorted(o1) if k in ystar]
    out = {}
    for label in ("contraction", "safe"):
        res = {}
        for name, hid in (("scalars", False), ("scalars+hidden64", True)):
            ds = TC.build_dataset(items, vc, label=label, use_hidden=hid, mask_id=mask_id)
            if len(np.unique(ds["y"])) < 2:
                continue
            sel = np.arange(len(ds["y"]))
            if len(sel) > max_units:
                sel = np.sort(np.random.default_rng(0).choice(len(sel), max_units, replace=False))
            if name == "scalars":
                res["c_only"] = {"auroc": TC.auroc(ds["X"][sel, 0], ds["y"][sel])}
            cv = TC.cross_validate("logistic", ds["X"][sel], ds["y"][sel], ds["groups"][sel], ds["feature_names"], folds=5, seed=0)
            res[name] = {"auroc": cv["auroc"], "log_loss": cv["log_loss"], "n": int(len(sel)), "pos_rate": float(ds["y"][sel].mean())}
        out[label] = res
    if full_hidden:
        rng = np.random.default_rng(0)
        Xs, yc, ysafe, groups = [], [], [], []
        for k in sorted(o1):
            if k not in ystar:
                continue
            row, tr = o1[k]
            u = _full_hidden_units(row, tr, ystar[k], vc, max_units, rng)
            if u is None:
                continue
            Xs.append(u[0])
            yc.append(u[1])
            ysafe.append(u[2])
            groups += [str(row["group"])] * len(u[1])
        if Xs:
            X, groups = np.concatenate(Xs), np.array(groups, dtype=object)
            names = F.feature_names(False, False) + [f"H{j}" for j in range(X.shape[1] - len(F.feature_names(False, False)))]
            sel = np.arange(len(X))
            if len(sel) > max_units:
                sel = np.sort(rng.choice(len(sel), max_units, replace=False))
            for label, y in (("contraction", np.concatenate(yc)), ("safe", np.concatenate(ysafe))):
                if len(np.unique(y[sel])) < 2:
                    continue
                cv = TC.cross_validate("logistic", X[sel], y[sel], groups[sel], names, folds=5, seed=0)
                out[label]["scalars+full_hidden_8steps"] = {"auroc": cv["auroc"], "log_loss": cv["log_loss"], "n": int(len(sel))}
    return out


# --------------------------------------------------------------------------- R3, R4, R7
def r3(data, s):
    rows = data.rows(s, "census")
    if not rows:
        return None
    fam, prs, harm = data.family(s), [], {}
    for sid, r in sorted(rows.items()):
        ref = data.b0_score(s, sid)
        prs.append(r["census"])
        for run, v in r["census"]["runs"].items():
            if "output_text" in v and ref is not None:
                sc = data.scorer.score(s, fam, v["output_text"], r.get("score_meta") or {})
                harm.setdefault(run, []).append(bool(MET.harmless(fam, ref, sc)))
    summ = CEN.summarize(prs)
    summ.pop("horizon_pairs", None)
    summ.pop("compounding_values", None)
    summ["harmless_rate"] = {run: float(np.mean(v)) for run, v in harm.items()}
    summ["b0_trace_check_failures"] = int(sum(1 for r in rows.values() if not r.get("b0_trace_check", True)))
    return summ


def r4(runs, data, s, kt, mask_id):
    out = {"tokens_per_step": {}}
    for arm in ["o1", "o1plus"] + K.exact_arms(data, s) + [a for a in data.arms(s) if a.startswith("clf_")]:
        rows = data.rows(s, arm)
        if rows:
            out["tokens_per_step"][arm] = sum(int(r.get("n_commits", 0)) for r in rows.values()) / max(1, sum(int(r["nfe"]) for r in rows.values()))
    flips = {}
    for arm in ("b0", "o1"):
        fr = []
        for row, tr in _trajs(runs, s, arm, mask_id).values():
            for t in range(tr["masked"].shape[0] - 1):
                both = tr["masked"][t] & tr["masked"][t + 1]
                if both.any():
                    fr.append(float(np.mean(tr["x0"][t][both] != tr["x0"][t + 1][both])))
        flips[arm] = _mean(fr)
    out["argmax_flip_fraction"] = flips
    sets = (kt or {}).get("sets", {})
    ch = sets.get(s, {}).get("Hq", {}).get("choice", {})
    below = {}
    o1t = _trajs(runs, s, "o1", mask_id)
    for arm in sorted(set(ch.values())):
        if arm.startswith("x_thr"):
            tau = float(arm[5:])
            c = [tr["conf"][t][tr["commit"][t] & ~tr.get("forced", np.zeros_like(tr["commit"]))[t]] for _, tr in o1t.values() for t in range(tr["masked"].shape[0])]
            c = np.concatenate(c) if c else np.zeros(0)
            below[arm] = float(np.mean(c < tau)) if len(c) else None
        else:
            below[arm] = "n/a (not a fixed-threshold rule)"
    out["o1_commits_below_hq_threshold"] = below
    sp = []
    for row, tr in _trajs(runs, s, "o1plus", mask_id).values():
        T = tr["masked"].shape[0]
        when = np.full(tr["L"], -1)
        for t in range(T):
            when[tr["commit"][t] & (when < 0)] = t
        pos = np.flatnonzero(when >= 0)
        if T and len(pos) >= 3:
            c0 = np.nan_to_num(tr["conf"][0][pos], nan=0.0)
            sp.append(_spearman(when[pos], -c0))
    out["spearman_o1plus_order_vs_confidence"] = _mean(sp)
    return out


def r7(data, s):
    out = {}
    for arm in ["t_b0", "t_hq", "t_clf", "b0", "o1"] + K.exact_arms(data, s):
        rows = list(data.rows(s, arm).values())
        if rows:
            out[arm] = {"wall_s": _mean([r.get("wall_s") for r in rows]), "prompt_s": _mean([r.get("prompt_s") for r in rows]),
                        "policy_ms_per_step": _mean([r.get("policy_ms_per_step") for r in rows]),
                        "ms_per_forward": _mean([1000.0 * r["forward_s"] / max(1, r["nfe"]) for r in rows if "forward_s" in r]),
                        # our loop's own per-step cost (state building incl. float64 entropy / margin / projection,
                        # logging) = wall - forwards - policy; the released hook has no such logging (review nit 14)
                        "loop_overhead_ms_per_step": _mean([1000.0 * (r["wall_s"] - r["forward_s"] - r.get("policy_ms", 0.0) / 1000.0) / max(1, r["nfe"])
                                                            for r in rows if "forward_s" in r and r.get("wall_s") is not None]),
                        "mode": rows[0].get("mode"), "n": len(rows)}
    return out


def readouts(runs_dir, report_dir, cfg=None, r1_on=False, r1_full_hidden=False, max_units=20000, scorer=None):
    cfg = cfg or K.load_config()
    cfg["_report_dir"] = report_dir
    data = K.Data(runs_dir, cfg, scorer=scorer)
    kt_path = os.path.join(report_dir, "killtest.json")
    kt = json.load(open(kt_path)) if os.path.exists(kt_path) else None
    out = {"killtest": None if kt is None else {"decision": kt.get("decision"), "R2_R5": kt.get("G3"), "R6": kt.get("G4"),
                                                "R8": kt.get("R8")}, "sets": {}}
    vc = None
    if r1_on:
        vc = K._vocab_class(cfg, runs_dir)
    for s in cfg["sets"]:
        d = {"R4": r4(runs_dir, data, s, kt, cfg["mask_id"]), "R7": r7(data, s)}
        if s in cfg["long_sets"]:
            d["R3"] = r3(data, s)
        if s == "docvqa":
            q = data.quality(s, "b0")
            d["R8_docvqa_b0_anls"] = _mean([v["score"].get("anls") for v in q.values()])
        if r1_on:
            d["R1"] = r1(runs_dir, cfg, s, vc, full_hidden=r1_full_hidden, max_units=max_units)
        out["sets"][s] = d
    return out


def _f(x, nd=3):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, (int, float)) else str(x))


def render(ro):
    L = ["# dVLM kill test — readouts (PREREG_draft.md section 5)", ""]
    kt = ro.get("killtest") or {}
    if kt.get("decision"):
        L += [f"decision (killtest.json): **{kt['decision']['outcome']}**", ""]
    for s, d in ro["sets"].items():
        L += [f"## {s}", ""]
        if d.get("R1"):
            L += ["R1 OOF AUROC (log-loss):", ""]
            for label, res in d["R1"].items():
                L.append(f"- {label}: " + "; ".join(f"{k} {_f(v.get('auroc'))} ({_f(v.get('log_loss'))})" for k, v in res.items()))
            L.append("")
        if d.get("R3"):
            r = d["R3"]
            L += [f"R3 census: {r['n_prompts']} prompts; compounding {_f(r['compounding_mean'])} (n {r['compounding_n']}); "
                  f"horizon slope {_f(r['horizon'].get('slope'))}", ""]
            for run, v in r["runs"].items():
                eq = v.get("equals_b0_rate")
                L.append(f"- {run}: differing {_f(v['positions_differing_mean'], 2)}, divergence {_f(v['divergence_len_mean'], 2)}, "
                         f"applied {_f(v['applied_rate'], 2)}, skipped {v['skipped']}, harmless {_f(r['harmless_rate'].get(run), 2)}, "
                         f"forwards {_f(v.get('forwards_total'), 0)}" + ("" if eq is None or eq != eq else f", equals B0 {_f(eq, 2)}"))
            L.append("")
        r4 = d["R4"]
        L += ["R4 tokens per step: " + ", ".join(f"{a} {_f(v, 2)}" for a, v in r4["tokens_per_step"].items()),
              f"R4 argmax flips between consecutive forwards: B0 {_f(r4['argmax_flip_fraction'].get('b0'))}, O1 {_f(r4['argmax_flip_fraction'].get('o1'))}; "
              f"O1 commits below H_q threshold: {r4['o1_commits_below_hq_threshold']}; Spearman O1+ order vs confidence "
              f"{_f(r4['spearman_o1plus_order_vs_confidence'])}", ""]
        L += ["| R7 arm | mode | n | wall s | prompt s | ms/forward | policy ms/step | loop overhead ms/step |", "|---|---|---|---|---|---|---|---|"]
        for a, v in d["R7"].items():
            L.append(f"| {a} | {v['mode']} | {v['n']} | {_f(v['wall_s'], 2)} | {_f(v['prompt_s'], 2)} | {_f(v['ms_per_forward'], 1)} | "
                     f"{_f(v['policy_ms_per_step'], 2)} | {_f(v.get('loop_overhead_ms_per_step'), 2)} |")
        if "R8_docvqa_b0_anls" in d:
            L += ["", f"R8 docvqa B0 ANLS {_f(d['R8_docvqa_b0_anls'], 1)} (paper 83.9 on the full val set; 100-document sample here)"]
        L.append("")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description="section-5 readouts")
    ap.add_argument("--runs-dir", default=R.RUNS)
    ap.add_argument("--report-dir", default=R.REPORT)
    ap.add_argument("--config", default=None)
    ap.add_argument("--r1", action="store_true", help="R1 probes (CPU; needs runs/vocab_class.npz)")
    ap.add_argument("--r1-full-hidden", action="store_true", help="R1 with the full hidden state of the 8 sampled O1 steps")
    ap.add_argument("--max-units", type=int, default=20000)
    args = ap.parse_args(argv)
    ro = readouts(args.runs_dir, args.report_dir, K.load_config(args.config), r1_on=args.r1 or args.r1_full_hidden,
                  r1_full_hidden=args.r1_full_hidden, max_units=args.max_units)
    os.makedirs(args.report_dir, exist_ok=True)
    with open(os.path.join(args.report_dir, "readouts.json"), "w") as f:
        json.dump(ro, f, indent=1, sort_keys=True, default=float)
    with open(os.path.join(args.report_dir, "readouts.md"), "w") as f:
        f.write(render(ro))
    print(f"wrote {os.path.join(args.report_dir, 'readouts.md')}")
    return 0


if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(main())
