"""CPU gates of the dVLM kill test (PREREG_draft.md sections 4.2-4.5, 6, 7): reads the run logs of run.py,
scores every output (vispec/dvlm/metrics.py), and computes G0-G4 with the section-7 group bootstrap and the
decision tree; writes <report>/killtest.{json,md}, hq_choice.json and clf_choice.json (read by run.py's
timing stage). Also the two CPU steps between GPU stages: the screening selection (section 4.2) and the
DAgger classifier training rounds (section 4.4).

    python -m vispec.dvlm.killtest screen                 # -> report/screen_selection.json (before stage exact)
    python -m vispec.dvlm.killtest train --round 0|1|2    # -> runs/clf/<set>/r<k>_h<h>.{npz,json}
    python -m vispec.dvlm.killtest gates [--gray1] [--gray3]   # (default command) -> report/killtest.{json,md}
    python -m vispec.dvlm.killtest config --out vispec_data/dvlm/gate_config.json   # freeze the thresholds

Definitions (literal PREREG readings; deviations in IMPLEMENTATION_NOTES.md, DRIVERS section)
  y*            B0 exact output; window = oracle.reference_window(window_final) (cut at the first EOS)
  NFE           forwards (row "nfe") for every arm incl. B0 (section 2.2; config "nfe_definition")
  halves        train_clf.group_half(group) (sha1 parity of the section-3.1 group key)
  H_q           per half h: among {B0} + the exact configs (x_<rule>), the non-inferior one (point,
                section 3.4) with the lowest mean NFE on half h; applied to the prompts of the other half
  O3            per prompt min NFE over harmless members: O1 (unless G0(d) fails on the set), O1+ (where run),
                the exact configs harmless on the prompt, B0 (fallback); O3-matched = oracle.o3_matched with
                H_q's non-harmless fraction
  NFE_clf       the H_q rule over {theta_a, theta_b, B0} of the final DAgger round (r1; r2 after GRAY-3)
  bootstrap     metrics.group_bootstrap_indices per set (2000, seed 0); pooled quantities = ratios of sums
                of per-set means, the same replicate r taken in every set
Decision: INCOMPLETE (stage 1-2 logs missing) | INCONCLUSIVE (G0) | (i) | GRAY-1 | (ii) | STAGE-3 PENDING |
(iii-a) | GRAY-3 | (iv) | (iii-b) RL stage (G4 branch: revisable | monotone).

Public API
  DEFAULT_CONFIG; load_config(path=None, overrides=None) -> dict; config_check(cfg)
  Scorer(chair=None, chair_factory=metrics.make_chair).score(set_name, text, meta) -> score dict
  Data(runs_dir, cfg, scorer=None): rows(set, arm), quality(set, arm), family(set), b0_score(set, sid)
  screen_selection(data) -> dict;  crossfit(data, set, cands, sids) -> dict;  o3(data, set, sids, use_o1)
  analyse(data, gray1=False, gray3=False) -> report dict;  decide(report) -> outcome dict;  render(report) -> md
  dagger_arms(round_) -> [arm]   deployments whose O1-relabelled states enter round round_ (FIX-4)
  train_round(data, round_, kind=None, hidden=None, cv=False, out_dir=None) -> summary
  main(argv=None)
Importing this module neither imports setproctitle nor touches a GPU.
"""

import argparse
import copy
import json
import math
import os
import re
import sys
import time

if __name__ == "__main__":  # small CPU work: few BLAS threads (set before numpy / torch load)
    for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(_v, "4")

import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from vispec.dvlm import features as F  # noqa: E402
from vispec.dvlm import metrics as MET  # noqa: E402
from vispec.dvlm import oracle as OR  # noqa: E402
from vispec.dvlm import run as R  # noqa: E402
from vispec.dvlm import train_clf as TC  # noqa: E402

DVLM = R.DVLM
GATE_CONFIG = os.path.join(DVLM, "gate_config.json")

DEFAULT_CONFIG = {
    "prereg": "vispec_data/dvlm/PREREG_draft.md (v1, 2026-12-07)",
    "sets": ["coco_caption", "sqa", "docvqa", "textvqa"],
    "long_sets": ["coco_caption", "sqa"],
    "family": {"coco_caption": "coco", "sqa": "sqa", "docvqa": "docvqa", "textvqa": "textvqa", "coco17_dev": "coco"},
    "mask_id": 126336, "eos_id": 126348,
    "n": {"main": 100, "controls": 50, "repeats": 10, "o1plus": 60, "clf_r0": 50, "o4": 60, "census": 40, "r8": 20},
    "nfe_definition": "forwards",
    "noninf_mode": "point",
    "margins": copy.deepcopy(MET.MARGINS), "length_gm": MET.LENGTH_GM, "window_full_pts": MET.WINDOW_FULL_PTS,
    "harmless_margin": copy.deepcopy(MET.HARMLESS_MARGIN),
    "boot": {"reps": MET.BOOT, "seed": MET.SEED, "ci": [0.025, 0.975]},
    "screen": {"rules": list(R.SCREEN_RULES), "harm_slack_pts": 3.0, "n_best": 2, "always": "factor1"},
    "g0": {"repeat_identical_min": 0.99, "replay_min": 1.0, "forced_token_max": 0.05, "anchor_set": "coco_caption",
           "r8_set": "coco_caption", "r8_arm": "c_factor1", "r8_repeat_arm": "r8_bf16", "r8_tps_published": [1.055, 1.254], "r8_factor": 2.0},
    "g1": {"kill": 0.15, "pass": 0.30, "pass_lb": 0.15, "min_sets": 2, "min_long_sets": 1},
    "g2": {"capture_kill": 0.85, "gap_min": 0.10},
    "g3": {"capture_iiia": 0.85, "capture_rl": 0.60, "S_min": 0.10, "S_lb_gt": 0.0, "round": 1, "round_gray3": 2},
    # G4 is decided by O4-c (after_next_forward) only (PREREG section 12 entry 2, amendment A): O4-all same_forward
    # revises a token from logits at its own visible position, which LLaDA's masked-token loss never trains, and
    # O4-all after_next_forward costs 2 NFE_O1 - 1 by construction; both O4-all arms are reported, not deciding.
    "g4": {"ratio": 0.80, "convergence": 0.90, "arms": ["o4_c_after"],
           "report_arms": ["o4_all_same", "o4_all_after", "o4_c_after"]},
    "clf": {"kind": "mlp", "hidden_round": 2, "candidates": ["a", "b", "b0"]},
    "gray1": {"extra_set": "coco17_dev", "into": "coco_caption"},
    "d5_stage3": "if_g1_g2_pass",
}


G0_KEYS = ("a_repeat_identical", "b_replay", "c_anti", "c_random", "f_released_loop")


def log(msg):
    print(f"[killtest {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- config
def _merge(a, b):
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def config_check(cfg):
    """The non-inferiority code reads metrics.py's constants: a frozen config must agree with them."""
    want = {"margins": MET.MARGINS, "length_gm": MET.LENGTH_GM, "window_full_pts": MET.WINDOW_FULL_PTS,
            "harmless_margin": MET.HARMLESS_MARGIN}
    for k, v in want.items():
        if json.loads(json.dumps(cfg[k])) != json.loads(json.dumps(v)):
            raise SystemExit(f"gate config {k} = {cfg[k]} differs from vispec/dvlm/metrics.py ({v})")
    if cfg["noninf_mode"] not in ("point", "ci"):
        raise SystemExit("noninf_mode must be point or ci")


def load_config(path=None, overrides=None):
    """The frozen gate_config.json when present (or ``path``), else DEFAULT_CONFIG; ``overrides`` merged on top."""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    path = path or (GATE_CONFIG if os.path.exists(GATE_CONFIG) else None)
    if path:
        with open(path) as f:
            cfg = _merge(cfg, json.load(f))
        cfg["_source"] = path
    else:
        cfg["_source"] = "DEFAULT_CONFIG (not frozen)"
    cfg = _merge(cfg, overrides)
    config_check(cfg)
    return cfg


# --------------------------------------------------------------------------- data and scoring
class Scorer:
    """metrics.score with a lazily built CHAIR evaluator (val2014; val2017 for coco17_dev) and a cache."""

    def __init__(self, chair=None, chair_factory=None):
        self._chair = {"val2014": chair, "val2017": chair} if chair is not None else {}
        self._factory = chair_factory or MET.make_chair
        self._cache = {}

    def chair(self, split):
        if split not in self._chair:
            self._chair[split] = self._factory(split=split)
        return self._chair[split]

    def score(self, set_name, family, text, meta):
        key = (set_name, json.dumps(meta, sort_keys=True, default=str), text)
        if key not in self._cache:
            ch = self.chair("val2017" if set_name == "coco17_dev" else "val2014") if family == "coco" else None
            self._cache[key] = MET.score(family, text, meta, chair=ch)
        return self._cache[key]


class Data:
    """Rows of every (set, arm) of a runs directory and their section-3.4 quality records."""

    def __init__(self, runs_dir, cfg, scorer=None):
        self.runs, self.cfg = runs_dir, cfg
        self.scorer = scorer or Scorer()
        self._rows, self._q = {}, {}

    def family(self, set_name):
        return self.cfg["family"].get(set_name) or MET.FAMILY_OF[set_name]

    def rows(self, set_name, arm):
        key = (set_name, arm)
        if key not in self._rows:
            rows = R.load_arm_rows(self.runs, set_name, arm)
            ex = self.cfg["gray1"]
            if self.cfg.get("_gray1") and set_name == ex["into"]:
                for sid, r in R.load_arm_rows(self.runs, ex["extra_set"], arm).items():
                    rows["x:" + sid] = dict(r, sample_id="x:" + sid, _set=ex["extra_set"])
            self._rows[key] = rows
        return self._rows[key]

    def arms(self, set_name):
        d = os.path.join(self.runs, set_name)
        return sorted(os.listdir(d)) if os.path.isdir(d) else []

    def score_of(self, set_name, row):
        return self.scorer.score(row.get("_set", set_name), self.family(set_name), row.get("output_text", ""),
                                 row.get("score_meta") or {})

    def b0_score(self, set_name, sid):
        r = self.rows(set_name, "b0").get(sid)
        return None if r is None else self.score_of(set_name, r)

    def quality(self, set_name, arm):
        """{sid: {"score", "harmless" vs y*, "n_tokens", "window_full", "group"}} on prompts that have a B0 row."""
        key = (set_name, arm)
        if key not in self._q:
            fam, out = self.family(set_name), {}
            for sid, r in self.rows(set_name, arm).items():
                ref = self.b0_score(set_name, sid)
                if ref is None:
                    continue
                s = self.score_of(set_name, r)
                out[sid] = {"sample_id": sid, "group": str(r["group"]), "score": s,
                            "harmless": True if arm == "b0" else MET.harmless(fam, ref, s),
                            "n_tokens": int(r["n_tokens"]), "window_full": bool(r["window_full"])}
            self._q[key] = out
        return self._q[key]


# --------------------------------------------------------------------------- statistics helpers
def _ci(vals, cfg):
    lo, hi = cfg["boot"]["ci"]
    return MET.ci(vals, lo, hi)


def _boot(groups, cfg):
    return MET.group_bootstrap_indices(groups, reps=cfg["boot"]["reps"], seed=cfg["boot"]["seed"])


def _stat(fn, n, boot, cfg):
    """{"point": fn(all), "ci": percentile interval of fn over the bootstrap index arrays}."""
    allidx = np.arange(n)
    pt = fn(allidx)
    vals = []
    for idx in boot:
        v = fn(idx)
        vals.append(np.nan if v is None else v)
    return {"point": pt, "ci": _ci(vals, cfg), "n": int(n)}


def _ratio(a, b):
    return None if b == 0 else float(a / b)


def _mean(xs):
    return float(np.mean(xs)) if len(xs) else None


def _long(cfg):
    """The long sets among the analysed sets."""
    return [s for s in cfg["long_sets"] if s in cfg["sets"]]


def _half(row):
    return TC.group_half(str(row["group"]))


def _ni(data, set_name, arm_q, b0_q):
    return MET.non_inferior(data.family(set_name), arm_q, b0_q, mode=data.cfg["noninf_mode"],
                            reps=data.cfg["boot"]["reps"], seed=data.cfg["boot"]["seed"])


def _ni_brief(ni):
    return {"pass": bool(ni["pass"]), "n": ni["n"], "checks": {k: {"point": v["point"], "ci": v["ci"], "margin": v["margin"],
                                                                  "pass": v["pass_"]} for k, v in ni["checks"].items()}}


# --------------------------------------------------------------------------- section 4.2 screening
def screen_selection(data):
    """Per set: harmless rate vs y* and mean NFE of cached B0 and the 12 cached configs on the prompts all of
    them share with B0; admissible = harmless rate >= cached-B0's - slack; selected = the official default plus
    the n_best admissible others with the lowest mean NFE (section 4.2)."""
    cfg, sc = data.cfg, data.cfg["screen"]
    out = {"sets": {}, "config": sc}
    for s in cfg["sets"]:
        b0 = data.rows(s, "b0")
        arms = {"b0_cached": data.quality(s, "b0_cached")}
        for r in sc["rules"]:
            arms[r] = data.quality(s, "c_" + r)
        sids = sorted(set(b0).intersection(*[set(q) for q in arms.values()]))
        if not sids:
            out["sets"][s] = {"error": "no prompt with B0 + cached B0 + all 12 configs", "selected": []}
            continue
        table = {}
        for name, q in arms.items():
            rows = data.rows(s, "b0_cached" if name == "b0_cached" else "c_" + name)
            table[name] = {"harmless_pts": 100.0 * float(np.mean([q[x]["harmless"] for x in sids])),
                           "nfe": float(np.mean([rows[x]["nfe"] for x in sids]))}
        floor = table["b0_cached"]["harmless_pts"] - sc["harm_slack_pts"]
        for r in sc["rules"]:
            table[r]["admissible"] = bool(table[r]["harmless_pts"] >= floor)
        ranked = sorted([r for r in sc["rules"] if table[r]["admissible"] and r != sc["always"]],
                        key=lambda r: (table[r]["nfe"], sc["rules"].index(r)))
        sel = [sc["always"]] + ranked[: sc["n_best"]]
        out["sets"][s] = {"n": len(sids), "floor_pts": floor, "table": table, "ranked_admissible": ranked, "selected": sel}
    return out


# --------------------------------------------------------------------------- H_q, O3, classifier choice
def crossfit(data, s, cands, sids):
    """The H_q rule (section 4.2): per half h choose among B0 + ``cands`` (arm -> rows) the non-inferior arm with
    the lowest mean NFE on the half-h prompts; every prompt of the other half uses that choice."""
    b0, b0q = data.rows(s, "b0"), data.quality(s, "b0")
    halves = {x: _half(b0[x]) for x in sids}
    choice, detail = {}, {}
    for h in (0, 1):
        hs = [x for x in sids if halves[x] == h]
        best = ("b0", _mean([b0[x]["nfe"] for x in hs]) if hs else float("inf"))
        det = {"b0": {"nfe": best[1], "pass": True}}
        for arm, rows in cands.items():
            if not hs or any(x not in rows for x in hs):
                det[arm] = {"missing": True}
                continue
            q = data.quality(s, arm) if arm.startswith(("x_", "clf_", "c_")) else rows
            ni = _ni(data, s, {x: q[x] for x in hs}, {x: b0q[x] for x in hs})
            m = _mean([rows[x]["nfe"] for x in hs])
            det[arm] = {"nfe": m, "pass": bool(ni["pass"]), "checks": _ni_brief(ni)["checks"]}
            if ni["pass"] and m < best[1]:
                best = (arm, m)
        choice[str(h)], detail[str(h)] = best[0], det
    per = {}
    for x in sids:
        arm = choice[str(1 - halves[x])]
        rows = b0 if arm == "b0" else cands[arm]
        harmless = True if arm == "b0" else bool(data.quality(s, arm)[x]["harmless"])
        per[x] = {"arm": arm, "nfe": float(rows[x]["nfe"]), "harmless": harmless}
    return {"choice": choice, "detail": detail, "per_prompt": per}


def o3(data, s, sids, use_o1=True):
    """Per prompt O3 member list and minimum (section 4.3)."""
    b0, o1, o1p = data.rows(s, "b0"), data.rows(s, "o1"), data.rows(s, "o1plus")
    xs = [a for a in exact_arms(data, s)]
    members = {}
    for x in sids:
        m = []
        if use_o1 and x in o1:
            m.append(("o1", float(o1[x]["nfe"]), bool(data.quality(s, "o1")[x]["harmless"])))
        if x in o1p:
            m.append(("o1plus", float(o1p[x]["nfe"]), bool(data.quality(s, "o1plus")[x]["harmless"])))
        for a in xs:
            q = data.quality(s, a)
            if x in q:
                m.append((a, float(data.rows(s, a)[x]["nfe"]), bool(q[x]["harmless"])))
        m.append(("b0", float(b0[x]["nfe"]), True))
        members[x] = m
    table = {x: OR.o3_min_nfe(m) for x, m in members.items()}
    return members, table


def exact_arms(data, s):
    """The exact rule configs of a set: report/screen_selection.json when present, else every x_* arm logged."""
    sel = data.cfg.get("_selection", {}).get("sets", {}).get(s)
    if sel and sel.get("selected"):
        return ["x_" + r for r in sel["selected"]]
    return [a for a in data.arms(s) if a.startswith("x_")]


# --------------------------------------------------------------------------- coverage
def coverage(data):
    """Missing logs for the stage 1-2 gates (G0-G2) and the stage-3 gates (G3, G4)."""
    cfg, n = data.cfg, data.cfg["n"]
    miss2, miss3 = [], []

    def need(lst, s, arm, k, pred=None):
        rows = data.rows(s, arm)
        have = sum(1 for r in rows.values() if pred is None or pred(r))
        if have < k:
            lst.append(f"{s}/{arm}: {have}/{k}")

    for s in cfg["sets"]:
        need(miss2, s, "b0", n["main"])
        need(miss2, s, "b0", n["repeats"], lambda r: "repeat" in r)
        need(miss2, s, "o1", n["main"])
        need(miss2, s, "anti4", n["controls"])
        need(miss2, s, "random2", n["controls"])
        xs = exact_arms(data, s)
        if not xs:
            miss2.append(f"{s}/x_*: no exact rule config logged (stage exact)")
        for a in xs:
            need(miss2, s, a, n["main"])
        rnd = cfg["g3"]["round_gray3"] if cfg.get("_gray3") else cfg["g3"]["round"]
        for w in ("a", "b"):
            need(miss3, s, f"clf_r{rnd}{w}", n["main"])
    r8 = cfg["g0"]
    if r8["r8_set"] in cfg["sets"]:
        need(miss2, r8["r8_set"], r8["r8_arm"], n["r8"], lambda r: int(r["index"]) < n["r8"])
    for s in _long(cfg):
        need(miss3, s, "o1plus", n["o1plus"])
        for a in cfg["g4"]["arms"]:
            need(miss3, s, a, n["o4"])
    return miss2, miss3


# --------------------------------------------------------------------------- the analysis
def _word_jaccard(a, b):
    """Jaccard similarity of the lowercased alphabetic word sets (2607.29079's R8 measure; punctuation and digits
    do not split or form words: "bear," == "bear"; review defect 10)."""
    wa, wb = set(re.findall(r"[a-z]+", a.lower())), set(re.findall(r"[a-z]+", b.lower()))
    return 1.0 if not wa and not wb else len(wa & wb) / len(wa | wb)


def analyse(data, gray1=False, gray3=False):
    cfg = data.cfg
    cfg["_gray1"], cfg["_gray3"] = bool(gray1), bool(gray3)
    sel_path = os.path.join(cfg.get("_report_dir", R.REPORT), "screen_selection.json")
    if os.path.exists(sel_path) and "_selection" not in cfg:
        with open(sel_path) as f:
            cfg["_selection"] = json.load(f)
    miss2, miss3 = coverage(data)
    rep = {"config_source": cfg["_source"], "gray1": gray1, "gray3": gray3, "missing_stage12": miss2,
           "missing_stage3": miss3, "sets": {}}
    if miss2:
        rep["decision"] = decide(rep)
        return rep
    g0c = cfg["g0"]
    per = {}
    for s in cfg["sets"]:
        fam = data.family(s)
        b0, o1, b0q = data.rows(s, "b0"), data.rows(s, "o1"), data.quality(s, "b0")
        sids = sorted(x for x in b0 if x in o1)
        groups = [str(b0[x]["group"]) for x in sids]
        boot = _boot(groups, cfg)
        d = {"family": fam, "n": len(sids), "exact_configs": exact_arms(data, s)}
        # ---- G0
        reps = [r["repeat"] for r in b0.values() if "repeat" in r]
        a_frac = _mean([bool(r["output_identical"]) for r in reps])
        o1rows = [o1[x] for x in sids]
        b_frac = _mean([bool(r.get("replay", {}).get("output_equal")) and bool(r.get("replay", {}).get("equal_ystar")) for r in o1rows])
        anti = _ni(data, s, data.quality(s, "anti4"), b0q)
        forced = _ratio(sum(int(r["forced_steps"]) for r in o1rows), sum(int(r["nfe"]) for r in o1rows))
        # G0(d) on the share of y*'s tokens that O1 wrote in hindsight (PREREG section 12 entry 3; was the share of O1's
        # steps, which one forced write per prompt already pushes past 5 % at NFE_O1 4-13); the step share is reported
        forced_tok = _ratio(sum(int(r["forced_commits"]) for r in o1rows), sum(int(r["n_tokens"]) for r in o1rows))
        use_o1 = forced_tok is not None and forced_tok <= g0c["forced_token_max"]
        # ---- H_q (exact, cross-fit) and O3
        xs = exact_arms(data, s)
        hq = crossfit(data, s, {a: data.rows(s, a) for a in xs}, sids)
        members, o3t = o3(data, s, sids, use_o1=use_o1)
        hq_nfe = np.array([hq["per_prompt"][x]["nfe"] for x in sids])
        o3_nfe = np.array([o3t[x][0] for x in sids])
        b0_nfe = np.array([float(b0[x]["nfe"]) for x in sids])
        nonharm = 1.0 - _mean([hq["per_prompt"][x]["harmless"] for x in sids])
        o3m = OR.o3_matched([(x, members[x]) for x in sids], nonharm)
        o3m_nfe = np.array([o3m[x][0] for x in sids])
        rnd = data.rows(s, "random2")
        rq = data.quality(s, "random2")
        r_sids = [x for x in sids if x in rnd]
        rni = _ni(data, s, {x: rq[x] for x in r_sids if x in rq}, b0q)
        r_lower = bool(r_sids) and _mean([rnd[x]["nfe"] for x in r_sids]) < _mean([hq["per_prompt"][x]["nfe"] for x in r_sids])
        d["G0"] = {"a_repeat_identical": {"frac": a_frac, "n": len(reps), "pass": a_frac is not None and a_frac >= g0c["repeat_identical_min"]},
                   "b_replay": {"frac": b_frac, "n": len(o1rows), "pass": b_frac is not None and b_frac >= g0c["replay_min"]},
                   "c_anti": {"noninferior": bool(anti["pass"]), "pass": not anti["pass"], "checks": _ni_brief(anti)["checks"]},
                   "c_random": {"noninferior": bool(rni["pass"]), "lower_nfe_than_hq": r_lower, "pass": not (rni["pass"] and r_lower)},
                   "d_forced": {"frac_tokens": forced_tok, "frac_steps": forced, "pass": use_o1, "o3_uses_o1": use_o1}}
        anchor = [bool(r["smoke_plain_loop_equal"]) for r in b0.values() if "smoke_plain_loop_equal" in r]
        need_anchor = s == g0c.get("anchor_set", "coco_caption")  # the smoke prompt is coco_caption index 0
        # PREREG section 12 entry 1 (S7); on the anchor set the check needs >= 1 row (review defect 11: all([]) passed)
        d["G0"]["f_released_loop"] = {"n": len(anchor), "required": need_anchor, "pass": all(anchor) and (len(anchor) >= 1 or not need_anchor)}
        d["G0"]["pass"] = all(d["G0"][k]["pass"] for k in G0_KEYS)
        d["Hq"] = {"choice": hq["choice"], "detail": hq["detail"], "nonharmless_frac": nonharm,
                   "arms_used": {a: sum(1 for x in sids if hq["per_prompt"][x]["arm"] == a) for a in ["b0"] + xs}}
        d["O3"] = {"arms_used": {}, "o1_included": use_o1}
        for x in sids:
            d["O3"]["arms_used"][o3t[x][1]] = d["O3"]["arms_used"].get(o3t[x][1], 0) + 1
        d["nfe"] = {"b0": _stat(lambda i: float(b0_nfe[i].mean()), len(sids), boot, cfg),
                    "hq": _stat(lambda i: float(hq_nfe[i].mean()), len(sids), boot, cfg),
                    "o3": _stat(lambda i: float(o3_nfe[i].mean()), len(sids), boot, cfg),
                    "o3_matched": _stat(lambda i: float(o3m_nfe[i].mean()), len(sids), boot, cfg),
                    "o1": _stat(lambda i: float(np.mean([o1[sids[k]]["nfe"] for k in i])), len(sids), boot, cfg),
                    "b0_n_tokens": float(np.mean([b0[x]["n_tokens"] for x in sids])),
                    "b0_forwards_ne_tokens": int(sum(1 for x in sids if int(b0[x]["nfe"]) != int(b0[x]["n_tokens"])))}
        d["delta1"] = _stat(lambda i: _ratio(hq_nfe[i].mean() - o3_nfe[i].mean(), hq_nfe[i].mean()), len(sids), boot, cfg)
        d["delta1_o3_matched"] = _stat(lambda i: _ratio(hq_nfe[i].mean() - o3m_nfe[i].mean(), hq_nfe[i].mean()), len(sids), boot, cfg)
        d["_vec"] = {"sids": sids, "boot": boot, "b0": b0_nfe, "hq": hq_nfe, "o3": o3_nfe}
        per[s] = d
    # ---- G0(e) R8 calibration (cached f = 1, refresh 32, first 20 coco prompts)
    r8 = {"applicable": g0c["r8_set"] in cfg["sets"]}
    if r8["applicable"]:
        s = g0c["r8_set"]
        rows = [r for r in data.rows(s, g0c["r8_arm"]).values() if int(r["index"]) < cfg["n"]["r8"]]
        tps = _ratio(sum(int(r["n_commits"]) for r in rows), sum(int(r["nfe"]) for r in rows))
        lo, hi = g0c["r8_tps_published"]
        b0 = data.rows(s, "b0")
        jac = [_word_jaccard(r["output_text"], b0[str(r["sample_id"])]["output_text"]) for r in rows if str(r["sample_id"]) in b0]
        r8.update({"n": len(rows), "tokens_per_step": tps, "n_tokens_per_nfe": _ratio(sum(int(r["n_tokens"]) for r in rows), sum(int(r["nfe"]) for r in rows)),
                   "band": [lo / g0c["r8_factor"], hi * g0c["r8_factor"]], "jaccard_vs_ystar": _mean(jac),
                   "pass": tps is not None and lo / g0c["r8_factor"] <= tps <= hi * g0c["r8_factor"]})
        fp = [r for r in data.rows(s, g0c["r8_repeat_arm"]).values()]
        if fp:
            r8["repeat"] = {"arm": g0c["r8_repeat_arm"], "n": len(fp), "tokens_per_step": _ratio(sum(int(r["n_commits"]) for r in fp), sum(int(r["nfe"]) for r in fp)),
                          "jaccard_vs_ystar": _mean([_word_jaccard(r["output_text"], b0[str(r["sample_id"])]["output_text"]) for r in fp if str(r["sample_id"]) in b0])}
    rep["R8"] = r8
    g0_pass = all(per[s]["G0"]["pass"] for s in per) and (r8["pass"] if r8["applicable"] else True)
    rep["G0"] = {"pass": bool(g0_pass), "failed": [f"{s}:{k}" for s in per for k in G0_KEYS
                                                   if not per[s]["G0"][k]["pass"]] + ([] if not r8["applicable"] or r8["pass"] else ["R8 calibration"])}
    # ---- G1
    g1c = cfg["g1"]
    d1 = {s: per[s]["delta1"] for s in per}
    kill = all(v["point"] is not None and v["point"] < g1c["kill"] for v in d1.values())
    lb_ok = lambda v: (not gray1) or True  # noqa: E731
    passing = [s for s, v in d1.items() if v["point"] is not None and v["point"] >= g1c["pass"]
               and (gray1 or (v["ci"][0] is not None and v["ci"][0] >= g1c["pass_lb"]))]
    del lb_ok
    pass_ok = len(passing) >= g1c["min_sets"] and sum(1 for s in passing if s in cfg["long_sets"]) >= g1c["min_long_sets"]
    if kill:
        verdict = "KILL"
    elif pass_ok:
        verdict = "PASS"
    else:
        verdict = "KILL" if gray1 else "GRAY"  # after the GRAY-1 extension the point decides (DRV-10)
    rep["G1"] = {"verdict": verdict, "delta1": {s: {"point": v["point"], "ci": v["ci"]} for s, v in d1.items()},
                 "passing_sets": passing, "after_gray1": gray1}
    # ---- G2 (pooled over sets: ratios of sums of per-set means; stratified bootstrap)
    reps_n = cfg["boot"]["reps"]

    def pooled(fn_num, fn_den, r=None):
        num = den = 0.0
        for s in per:
            v = per[s]["_vec"]
            idx = np.arange(len(v["sids"])) if r is None else v["boot"][r]
            num += fn_num(v, idx)
            den += fn_den(v, idx)
        return None if den == 0 else num / den

    cap_fn = (lambda v, i: v["b0"][i].mean() - v["hq"][i].mean(), lambda v, i: v["b0"][i].mean() - v["o3"][i].mean())
    cap_h = {"point": pooled(*cap_fn), "ci": _ci([pooled(*cap_fn, r=r) for r in range(reps_n)], cfg),
             "per_set": {s: _ratio(per[s]["_vec"]["b0"].mean() - per[s]["_vec"]["hq"].mean(), per[s]["_vec"]["b0"].mean() - per[s]["_vec"]["o3"].mean()) for s in per}}
    g2c = cfg["g2"]
    gap_sets = passing or []
    gap_small = bool(gap_sets) and all((d1[s]["point"] or 0.0) < g2c["gap_min"] for s in gap_sets)
    rep["G2"] = {"capture_H": cap_h, "kill": bool((cap_h["point"] is None) or cap_h["point"] >= g2c["capture_kill"] or gap_small),
                 "gap_small_on_all_g1_sets": gap_small}
    # ---- stage 3: G3 and G4 (refused without complete logs)
    rep["stage3_complete"] = not miss3
    if not miss3:
        rep["G3"] = _g3(data, per, cfg, gray3)
        rep["G4"] = _g4(data, cfg)
    else:
        rep["G3"] = rep["G4"] = {"refused": "stage-3 logs missing", "missing": miss3}
    for s in per:
        per[s].pop("_vec")
    rep["sets"] = per
    rep["decision"] = decide(rep)
    rep["hq_choice"] = {"sets": {s: {"choice": per[s]["Hq"]["choice"]} for s in per}}
    if "clf_choice" in rep.get("G3", {}):
        rep["clf_choice"] = rep["G3"]["clf_choice"]
    return rep


def _g3(data, per, cfg, gray3):
    g3c = cfg["g3"]
    rnd = g3c["round_gray3"] if gray3 else g3c["round"]
    out = {"round": rnd, "S": {}, "clf": {}}
    for s in _long(cfg):
        o1, o1p, b0 = data.rows(s, "o1"), data.rows(s, "o1plus"), data.rows(s, "b0")
        sids = sorted(x for x in o1p if x in o1)
        a = np.array([float(o1[x]["nfe"]) for x in sids])
        b = np.array([float(o1p[x]["nfe"]) for x in sids])
        boot = _boot([str(b0[x]["group"]) for x in sids], cfg)
        st = _stat(lambda i: _ratio(a[i].mean() - b[i].mean(), a[i].mean()), len(sids), boot, cfg)
        out["S"][s] = dict(st, nfe_o1=float(a.mean()) if len(a) else None, nfe_o1plus=float(b.mean()) if len(b) else None)
    vec, fixed = {}, {}
    for s in per:
        v = per[s]["_vec"]
        cands = {f"clf_r{rnd}{w}": data.rows(s, f"clf_r{rnd}{w}") for w in ("a", "b")}
        cf = crossfit(data, s, cands, v["sids"])
        clf_nfe = np.array([cf["per_prompt"][x]["nfe"] for x in v["sids"]])
        vec[s] = (v, clf_nfe)
        # review defect 12 (readout): the a / b / B0 choice applied to half-h prompts is made on half-(1-h) rows,
        # decoded by the classifier trained on half h; NFE under a FIXED theta (no choice; each prompt decoded by
        # the other half's classifier) brackets what that choice can move
        fixed[s] = {w: np.array([float(rows[x]["nfe"]) for x in v["sids"]]) for w, rows in
                    (("a", cands[f"clf_r{rnd}a"]), ("b", cands[f"clf_r{rnd}b"])) if all(x in rows for x in v["sids"])}
        name = {"b0": "b0", f"clf_r{rnd}a": "a", f"clf_r{rnd}b": "b"}
        out["clf"][s] = {"choice": {h: name[c] for h, c in cf["choice"].items()}, "detail": cf["detail"],
                         "nfe": _stat(lambda i: float(clf_nfe[i].mean()), len(v["sids"]), v["boot"], cfg),
                         "nfe_fixed_theta": {w: float(a.mean()) for w, a in fixed[s].items()}}

    def cap(r=None, which=None):
        num = den = 0.0
        for s, (v, c) in vec.items():
            if which is not None:
                if which not in fixed[s]:
                    return None
                c = fixed[s][which]
            i = np.arange(len(v["sids"])) if r is None else v["boot"][r]
            gap = v["hq"][i].mean() - v["o3"][i].mean()
            if gap <= 0:
                continue
            num += v["hq"][i].mean() - c[i].mean()
            den += gap
        return None if den == 0 else num / den

    capc = {"point": cap(), "ci": _ci([cap(r) for r in range(cfg["boot"]["reps"])], cfg)}
    out["capture_clf"] = capc
    out["capture_clf_fixed_theta"] = {w: cap(which=w) for w in ("a", "b")}  # readout only (defect 12); not gated
    S_ok_ci = [s for s, v in out["S"].items() if v["point"] is not None and v["point"] >= g3c["S_min"] and v["ci"][0] is not None and v["ci"][0] > g3c["S_lb_gt"]]
    S_ok_pt = [s for s, v in out["S"].items() if v["point"] is not None and v["point"] >= g3c["S_min"]]
    c = capc["point"]
    if c is not None and c >= g3c["capture_iiia"]:
        verdict = "iii-a"
    elif c is not None and c < g3c["capture_rl"] and (S_ok_pt if gray3 else S_ok_ci):
        verdict = "RL"
    else:
        verdict = "iv" if gray3 else "GRAY"
    out.update({"verdict": verdict, "S_sets_ci": S_ok_ci, "S_sets_point": S_ok_pt, "after_gray3": gray3,
                "clf_choice": {"sets": {s: {"round": rnd, "choice": out["clf"][s]["choice"]} for s in out["clf"]}}})
    return out


def _g4(data, cfg):
    """Section 6 G4: revisable iff a REGISTERED arm (cfg g4.arms) has NFE_O4 / NFE_O1+ <= 0.8 with convergence
    >= 90 % on a long set; report-only arms (g4.report_arms minus g4.arms) never set the branch."""
    g4c = cfg["g4"]
    out = {"arms": {}, "branch": "monotone", "decided_by": list(g4c["arms"])}
    for s in _long(cfg):
        o1p, b0 = data.rows(s, "o1plus"), data.rows(s, "b0")
        for a in list(g4c["report_arms"]) + [x for x in g4c["arms"] if x not in g4c["report_arms"]]:
            rows = data.rows(s, a)
            sids = sorted(x for x in rows if x in o1p)
            if not sids:
                continue
            n4 = np.array([float(rows[x]["nfe"]) for x in sids])
            n1 = np.array([float(o1p[x]["nfe"]) for x in sids])
            conv = float(np.mean([bool(rows[x]["converged"]) for x in sids]))
            boot = _boot([str(b0[x]["group"]) for x in sids if x in b0], cfg) if all(x in b0 for x in sids) else []
            st = _stat(lambda i: _ratio(n4[i].mean(), n1[i].mean()), len(sids), boot, cfg)
            cv = [rows[x].get("context_value") or {} for x in sids]
            frac = [c["fraction"] for c in cv if c.get("steps_after_wrong_commit")]
            registered = a in g4c["arms"]
            ok = registered and st["point"] is not None and st["point"] <= g4c["ratio"] and conv >= g4c["convergence"]
            nonconv = [x for x in sids if not bool(rows[x]["converged"])]
            out["arms"][f"{s}/{a}"] = {"ratio_o4_o1plus": st, "convergence": conv, "registered": registered, "revisable": bool(ok),
                                       "remask_events_mean": _mean([rows[x]["remask_events"] for x in sids]),
                                       "context_value_mean": _mean(frac),
                                       # FIX-5: share of non-converged runs that ended in a repeated window (provably
                                       # never converging), and the forwards actually spent (cycle stop)
                                       "cycle_rate_nonconverged": _mean([rows[x].get("cycle_at") is not None for x in nonconv]),
                                       "forwards_mean": _mean([rows[x].get("forwards", rows[x]["nfe"]) for x in sids])}
            if ok:
                out["branch"] = "revisable"
    return out


def decide(rep):
    """Section 6 decision tree; the first failing gate names the outcome."""
    if rep.get("missing_stage12"):
        return {"outcome": "INCOMPLETE", "next": "finish the stage 1-2 logs: " + "; ".join(rep["missing_stage12"][:12])}
    if not rep["G0"]["pass"]:
        return {"outcome": "INCONCLUSIVE", "next": "G0 failed (" + ", ".join(rep["G0"]["failed"]) + "): fix and re-run"}
    v1 = rep["G1"]["verdict"]
    if v1 == "KILL":
        return {"outcome": "(i)", "next": "no headroom on this dVLM: stop, report (R1, R3 with every outcome)"}
    if v1 == "GRAY":
        return {"outcome": "GRAY-1", "next": "extend O1+ to 100 long-set prompts and add 60 coco17_dev prompts "
                "(B0 / exact configs / O1), then killtest gates --gray1 (decides on the point)"}
    if rep["G2"]["kill"]:
        return {"outcome": "(ii)", "next": "a rule is enough: stop, report"}
    if not rep.get("stage3_complete"):
        return {"outcome": "STAGE-3 PENDING", "next": "G0-G2 passed: run stage 3 (O1+, classifier rounds, O4, census, "
                "timing); G3/G4 refused until its logs are complete"}
    v3 = rep["G3"]["verdict"]
    if v3 == "iii-a":
        return {"outcome": "(iii-a)", "next": "the DAgger classifier is the method"}
    if v3 == "GRAY":
        return {"outcome": "GRAY-3", "next": "one more DAgger round with +hidden (killtest train --round 2 --hidden; run.py "
                "--stage clf --round 2), then killtest gates --gray3"}
    if v3 == "iv":
        return {"outcome": "(iv)", "next": "hindsight-only headroom: stop, report"}
    return {"outcome": "(iii-b)", "branch": rep["G4"]["branch"],
            "next": f"RL training stage (section 6.3), {rep['G4']['branch']} commits"}


# --------------------------------------------------------------------------- report rendering
def _f(x, pct=False, nd=1):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    return f"{100 * x:.{nd}f}%" if pct else f"{x:.{nd}f}"


def _ci_s(st, pct=False):
    lo, hi = (st or {}).get("ci", [None, None])
    return f"{_f(st.get('point'), pct)} [{_f(lo, pct)}, {_f(hi, pct)}]" if st else "-"


def render(rep):
    dec = rep["decision"]
    L = ["# dVLM kill test — gates (PREREG_draft.md section 6)", "",
         f"- config: `{rep['config_source']}`; GRAY-1 extension: {rep['gray1']}; GRAY-3 round: {rep['gray3']}",
         f"- **decision: {dec['outcome']}**" + (f" (branch {dec['branch']})" if dec.get("branch") else ""),
         f"- next: {dec['next']}", ""]
    if rep.get("missing_stage12"):
        L += ["## missing stage 1-2 logs", ""] + [f"- {m}" for m in rep["missing_stage12"]]
        return "\n".join(L) + "\n"
    L += ["## G0 validity", "", f"pass: {rep['G0']['pass']}; failed: {rep['G0']['failed'] or 'none'}", "",
          "| set | (a) repeats identical | (b) O1 replay = y* | (c) anti4 non-inferior | (c) random2 NI & < H_q | (d) O1 forced tokens (steps) | O3 uses O1 | B0 = released loop |",
          "|---|---|---|---|---|---|---|---|"]
    for s, d in rep["sets"].items():
        g = d["G0"]
        L.append(f"| {s} | {_f(g['a_repeat_identical']['frac'], True)} (n {g['a_repeat_identical']['n']}) | {_f(g['b_replay']['frac'], True)} | "
                 f"{g['c_anti']['noninferior']} | {g['c_random']['noninferior'] and g['c_random']['lower_nfe_than_hq']} | "
                 f"{_f(g['d_forced']['frac_tokens'], True)} ({_f(g['d_forced']['frac_steps'], True)}) | {g['d_forced']['o3_uses_o1']} | "
                 f"{g['f_released_loop']['pass'] if (g['f_released_loop']['n'] or g['f_released_loop'].get('required')) else 'n/a'} |")
    r8 = rep.get("R8", {})
    if r8.get("applicable"):
        L += ["", f"(e) R8: cached f = 1 refresh 32, {r8['n']} coco prompts: {_f(r8['tokens_per_step'], nd=3)} committed tokens/step "
              f"(band {_f(r8['band'][0], nd=3)}-{_f(r8['band'][1], nd=3)}; published 1.055-1.254), word Jaccard vs y* "
              f"{_f(r8['jaccard_vs_ystar'], nd=3)}; pass {r8['pass']}" + (f"; {r8['repeat']['arm']} repeat {_f(r8['repeat']['tokens_per_step'], nd=3)} tok/step, "
              f"Jaccard {_f(r8['repeat']['jaccard_vs_ystar'], nd=3)}" if r8.get("repeat") else "")]
    L += ["", "## G1 headroom and G2 rule capture (exact-mode NFE, group-bootstrap 95 % CI)", "",
          "| set | n | NFE_B0 | NFE_Hq | NFE_O3 | Delta_1 | Delta_1 (O3-matched) | H_q choice (half0/half1) | H_q non-harmless |",
          "|---|---|---|---|---|---|---|---|---|"]
    for s, d in rep["sets"].items():
        n = d["nfe"]
        L.append(f"| {s} | {d['n']} | {_ci_s(n['b0'])} | {_ci_s(n['hq'])} | {_ci_s(n['o3'])} | {_ci_s(d['delta1'], True)} | "
                 f"{_ci_s(d['delta1_o3_matched'], True)} | {d['Hq']['choice']['0']} / {d['Hq']['choice']['1']} | {_f(d['Hq']['nonharmless_frac'], True)} |")
    L += ["", f"G1: {rep['G1']['verdict']} (passing sets {rep['G1']['passing_sets']}); G2: capture_H {_ci_s(rep['G2']['capture_H'])} "
          f"-> kill {rep['G2']['kill']}", ""]
    g3, g4 = rep.get("G3", {}), rep.get("G4", {})
    L += ["## G3 supervised capture and planning share; G4 action space", ""]
    if "refused" in g3:
        L += [f"refused: {g3['refused']}", ""] + [f"- {m}" for m in g3["missing"][:20]]
    else:
        fx = g3.get("capture_clf_fixed_theta") or {}
        L += [f"round {g3['round']}: capture_clf {_ci_s(g3['capture_clf'])} -> {g3['verdict']} (readout, fixed theta without the "
              f"cross-fit choice: a {_f(fx.get('a'), nd=3)}, b {_f(fx.get('b'), nd=3)})", "",
              "| long set | NFE_O1 | NFE_O1+ | S |", "|---|---|---|---|"]
        for s, v in g3["S"].items():
            L.append(f"| {s} | {_f(v['nfe_o1'])} | {_f(v['nfe_o1plus'])} | {_ci_s(v, True)} |")
        L += ["", "| set | NFE_clf | choice (half0/half1) |", "|---|---|---|"]
        for s, v in g3["clf"].items():
            L.append(f"| {s} | {_ci_s(v['nfe'])} | {v['choice']['0']} / {v['choice']['1']} |")
        L += ["", f"G4 branch: {g4['branch']} (decided by the registered arms {g4.get('decided_by')})", "",
              "| arm | NFE_O4/NFE_O1+ | convergence | non-converged in a cycle | remask/prompt | context value | forwards/prompt | registered |",
              "|---|---|---|---|---|---|---|---|"]
        for a, v in g4["arms"].items():
            L.append(f"| {a} | {_ci_s(v['ratio_o4_o1plus'])} | {_f(v['convergence'], True)} | {_f(v.get('cycle_rate_nonconverged'), True)} | "
                     f"{_f(v['remask_events_mean'])} | {_f(v['context_value_mean'], True)} | {_f(v.get('forwards_mean'))} | {v['registered']} |")
    return "\n".join(L) + "\n"


# --------------------------------------------------------------------------- classifier training (section 4.4)
def _vocab_class(cfg, runs):
    path = os.path.join(runs, "vocab_class.npz")
    if os.path.exists(path):
        with np.load(path) as z:
            return np.asarray(z["vocab_class"], dtype=np.int8)
    raise SystemExit(f"{path} missing (written by run.py at its first GPU stage)")


def dagger_arms(round_):
    """Deployment arms whose visited states (O1-relabelled) enter the training data of DAgger round ``round_``:
    none for round 0; clf_r0 (each half's round-0 classifier on its own half) for round 1; for round k >= 2
    (GRAY-3: "one more DAgger round") additionally the round-1 .. k-1 evaluation deployments clf_r<j>a|b."""
    if round_ < 1:
        return []
    return ["clf_r0"] + [f"clf_r{j}{w}" for j in range(1, round_) for w in ("a", "b")]


def train_round(data, round_, kind=None, hidden=None, cv=False, out_dir=None, vocab_class=None, sets=None):
    """Per set and cross-fit half h: contraction labels of the half-h O1 trajectories (O1+ on its prompts);
    rounds >= 1 add the visited states of the earlier deployments (dagger_arms) on half-h PROMPTS, relabelled
    by the O1 rule with y* (labels.dagger_relabel; states where O1 is undefined are dropped and counted):
    round 1 = clf_r0 (the half-h classifier on its own half); round 2 (GRAY-3) = round-1 data + the clf_r1a /
    clf_r1b states on half-h prompts (decoded by the half-(1-h) round-1 classifier, so no half-(1-h) prompt
    enters the half-h classifier: cross-fitting by prompt is kept; FIX-4, review defect 4) with the 64-d
    hidden features. theta_0 / theta_a / theta_b on the half-h oracle states (train_clf.select_thetas)."""
    cfg = data.cfg
    kind = kind or cfg["clf"]["kind"]
    hidden = bool(hidden) if hidden is not None else round_ >= cfg["clf"]["hidden_round"]
    out_dir = out_dir or os.path.join(data.runs, "clf")
    vc = vocab_class if vocab_class is not None else _vocab_class(cfg, data.runs)
    mask_id, eos_id = cfg["mask_id"], cfg["eos_id"]
    arms_d = dagger_arms(round_)
    summary = {"round": round_, "kind": kind, "hidden": hidden, "dagger_arms": arms_d, "sets": {}}

    def trajs(s, arm):
        out = {}
        for path in R._jsonl_files(data.runs, s, arm):
            for row, tr in F.run_trajectories(path, mask_id=mask_id):
                out[str(row["sample_id"])] = (row, tr)
        return out

    for s in sets or cfg["sets"]:
        b0 = data.rows(s, "b0")
        ystar = {sid: R.ystar_window(r, mask_id, eos_id).numpy() for sid, r in b0.items()}
        o1, o1p = trajs(s, "o1"), trajs(s, "o1plus")
        items = [(o1p.get(sid, o1[sid])[0], o1p.get(sid, o1[sid])[1], ystar.get(sid)) for sid in sorted(o1) if sid in ystar]
        dag = {arm: trajs(s, arm) for arm in arms_d}
        os.makedirs(os.path.join(out_dir, s), exist_ok=True)
        for h in (0, 1):
            it = [x for x in items if _half(x[0]) == h]
            ds = TC.build_dataset(it, vc, label="contraction", use_hidden=hidden, mask_id=mask_id)
            if not len(ds["y"]):
                raise SystemExit(f"{s} half {h}: no oracle units")
            X, y, groups = ds["X"], ds["y"], ds["groups"]
            # the visited states on half-h prompts (by the prompt's group half, never the evaluation half)
            dit = [(r, tr, ystar[sid]) for arm in arms_d for sid, (r, tr) in sorted(dag[arm].items())
                   if sid in ystar and _half(r) == h]
            n_dag, n_undef_states, n_undef_units, by_arm = 0, 0, 0, {}
            if dit:
                d2 = TC.build_dataset(dit, vc, label="dagger", use_hidden=hidden, mask_id=mask_id)
                X, y, groups = np.concatenate([X, d2["X"]]), np.concatenate([y, d2["y"]]), np.concatenate([groups, d2["groups"]])
                n_dag = int(len(d2["y"]))
                n_undef_states, n_undef_units = int(d2["n_undefined_states"]), int(d2["n_undefined_units"])
                for arm in arms_d:
                    by_arm[arm] = sum(1 for r, _, _ in dit if r.get("arm") == arm)
            w = TC.fit(kind, X, y, ds["feature_names"], seed=0)
            p = w.predict_proba(ds["X"])
            ocps = TC.oracle_cps_of(ds)
            th = TC.select_thetas(p, ds["step_ids"], ocps)
            w.theta, w.theta_0, w.theta_a, w.theta_b, w.oracle_cps = th["theta_0"], th["theta_0"], th["theta_a"], th["theta_b"], ocps
            info = {"set": s, "half": h, "round": round_, "kind": kind, "hidden": hidden, "n_prompts": len(it),
                    "n_units_oracle": int(len(ds["y"])), "n_units_dagger": n_dag,
                    "n_dagger_prompts": len({str(r["sample_id"]) for r, _, _ in dit}), "n_dagger_trajectories": len(dit),
                    "n_dagger_trajectories_by_arm": by_arm, "n_dagger_undefined_states": n_undef_states,
                    "n_dagger_undefined_units": n_undef_units,
                    "pos_rate": float(y.mean()), "thetas": th, "n_params": w.n_params, "train_auroc": TC.auroc(p, ds["y"])}
            if cv:
                c = TC.cross_validate(kind, X, y, groups, ds["feature_names"], folds=5, seed=0)
                info["cv"] = {"auroc": c["auroc"], "log_loss": c["log_loss"]}
            w.meta = info
            base = os.path.join(out_dir, s, f"r{round_}_h{h}")
            w.save(base + ".npz")
            with open(base + ".json", "w") as f:
                json.dump(info, f, indent=1, default=float)
            summary["sets"].setdefault(s, {})[str(h)] = info
            log(f"train r{round_} {s} half {h}: {info['n_units_oracle']} oracle + {n_dag} DAgger units ({len(dit)} trajectories "
                f"{by_arm}; {n_undef_states} states without an O1 label dropped), theta_0 {th['theta_0']:.4f} "
                f"(a {th['theta_a']:.4f}, b {th['theta_b']:.4f}), oracle |S| {ocps:.2f}")
    return summary


# --------------------------------------------------------------------------- CLI
def _write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True, default=float)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cmds = ("gates", "screen", "train", "config")
    cmd = argv.pop(0) if argv and argv[0] in cmds else "gates"
    ap = argparse.ArgumentParser(prog=f"python -m vispec.dvlm.killtest {cmd}")
    ap.add_argument("--runs-dir", default=R.RUNS)
    ap.add_argument("--report-dir", default=R.REPORT)
    ap.add_argument("--config", default=None, help="gate config json (default: the frozen vispec_data/dvlm/gate_config.json)")
    ap.add_argument("--sets", default=None, help="comma list (default: the config's)")
    if cmd == "gates":
        ap.add_argument("--gray1", action="store_true", help="the GRAY-1 extension has run: decide G1 on the point")
        ap.add_argument("--gray3", action="store_true", help="the GRAY-3 round has run: G3 on round 2")
    if cmd == "train":
        ap.add_argument("--round", type=int, required=True)
        ap.add_argument("--kind", choices=TC.KINDS, default=None)
        ap.add_argument("--hidden", action="store_true", default=None)
        ap.add_argument("--cv", action="store_true")
    if cmd == "config":
        ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    over = {"sets": args.sets.split(",")} if args.sets else None
    if cmd == "config":
        cfg = load_config(args.config, over)
        cfg.pop("_source", None)
        if os.path.exists(args.out):
            raise SystemExit(f"{args.out} exists (frozen); refusing to overwrite")
        _write_json(args.out, cfg)
        log(f"wrote {args.out}")
        return 0
    cfg = load_config(args.config, over)
    cfg["_report_dir"] = args.report_dir
    data = Data(args.runs_dir, cfg)
    if cmd == "screen":
        sel = screen_selection(data)
        _write_json(os.path.join(args.report_dir, "screen_selection.json"), sel)
        for s, v in sel["sets"].items():
            log(f"screen {s}: selected {v.get('selected')} ({v.get('error', '')})")
        return 0
    if cmd == "train":
        summ = train_round(data, args.round, kind=args.kind, hidden=args.hidden, cv=args.cv)
        _write_json(os.path.join(args.runs_dir, "clf", f"train_r{args.round}.json"), summ)
        return 0
    rep = analyse(data, gray1=args.gray1, gray3=args.gray3)
    _write_json(os.path.join(args.report_dir, "killtest.json"), rep)
    with open(os.path.join(args.report_dir, "killtest.md"), "w") as f:
        f.write(render(rep))
    if "hq_choice" in rep:
        _write_json(os.path.join(args.report_dir, "hq_choice.json"), rep["hq_choice"])
    if "clf_choice" in rep:
        _write_json(os.path.join(args.report_dir, "clf_choice.json"), rep["clf_choice"])
    log(f"decision: {rep['decision']['outcome']} — {rep['decision']['next']}")
    return 0


if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(main())
