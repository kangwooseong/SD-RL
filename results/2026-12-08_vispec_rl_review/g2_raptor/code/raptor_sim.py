"""Offline (trace) simulation of Raptor next to the 11-25 baselines, T=0, CPU only.

Inputs
  traces       vispec_data/motivation/main/<ds>/trace/*.npz   (width-8, depth-8 draft trees at
               every greedy position; see vispec/motivation/trace.py)
  target probs vispec_data/review_20261208/g2_raptor/target_probs/<ds>/*.npz (target_probs.py)
  profiles     vispec_data/motivation/main/<ds>/cycles.jsonl  (cost model, train split only)
  splits       results/2026-11-25_oracle_rl/splits.json        (train / val / test; traces not
               listed there are "unused": the 46 TextVQA traces recorded after 11-25)

What is exact and what is approximated (details in raptor_spec.md, "Simulator")
  * depth / node budget at width 8: exact up to score ties (same as vispec/motivation/simulate.py)
  * width W < 8: the width-W tree is rebuilt from the stored width-8 tree. It is exact as long as
    every frontier node chosen by the width-W beam was also expanded by the width-8 beam;
    otherwise that node's children are missing (counted in "missing_expansions").
    W > 8 cannot be represented, so the simulator caps W at 8 (the live policy uses the same cap).
  * frontier gap: target top-32 probabilities from a teacher-forced pass (mass outside the
    top 32 counts as uncovered).
  * time: per-dataset linear cost model of 11-25 (fitted on the train split); it has no width
    term and no controller overhead.

Baselines use vispec/motivation/simulate.py unchanged: default 3x30, fixed (depth, total)
grids, the confidence rule (tau = 0.1, total 20, max depth 6) selected on validation on 11-25.
"""

import argparse
import glob
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

REPO = "/ceph_data/jsh030809/SD-RL"
HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (REPO, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from raptor_core import RaptorConfig, RaptorCore  # noqa: E402
from vispec.motivation.headroom import fit_cost  # noqa: E402
from vispec.motivation.simulate import (Budgets, accept_table, confidence_rule, load_trace,  # noqa: E402
                                        prefix_base, rollout, rollout_time)
from vispec.motivation.store import read_jsonl, safe_name  # noqa: E402

DATASETS = ("coco_caption", "sqa", "textvqa", "docvqa")
RUN_ROOT = os.path.join(REPO, "vispec_data/motivation/main")
TP_ROOT = os.path.join(REPO, "vispec_data/review_20261208/g2_raptor/target_probs")
SPLITS = os.path.join(REPO, "results/2026-11-25_oracle_rl/splits.json")
RULE_TAU, RULE_TOTAL, RULE_MAX_DEPTH = 0.1, 20, 6  # 11-25 validation-selected confidence rule
FIXED_DEPTHS = tuple(range(1, 9))
FIXED_SIZES = (10, 20, 30, 40, 50, 60)


# --------------------------------------------------------------------------- width-W trees
class WidthTrees:
    """Width-W ViSpec trees rebuilt from the stored width-8 tree of one trace (cached)."""

    def __init__(self, npz_path, greedy, top_k=8, dmax=8):
        with np.load(npz_path) as z:
            self.tok = z["node_tokens"]
            self.sc = z["node_scores"]
            self.par = z["node_parent"].astype(np.int64)
        self.greedy = np.asarray(greedy)
        self.K, self.dmax = int(top_k), int(dmax)
        self.cache = {}
        self.missing = 0
        self.built = 0

    def get(self, p, W):
        key = (p, W)
        t = self.cache.get(key)
        if t is None:
            t = self._build(p, W)
            self.cache[key] = t
        return t

    def _build(self, p, W):
        K, dmax = self.K, self.dmax
        tok, sc, par = self.tok[p], self.sc[p], self.par[p]
        n_tot = W + dmax * W * W
        token = np.full(n_tot, -1, np.int64)
        score = np.full(n_tot, -np.inf, np.float64)
        parent = np.full(n_tot, -2, np.int64)          # -1 = root, -2 = absent
        level = np.zeros(n_tot, np.int64)
        tnode = np.full(n_tot, -1, np.int64)
        child_start = np.full(n_tot, -1, np.int64)     # first child slot of an expanded node
        lost = np.zeros(n_tot, bool)                    # frontier node whose children the trace lacks
        token[:W], score[:W], parent[:W], level[:W], tnode[:W] = tok[:W], sc[:W], -1, 1, np.arange(W)
        frontier = np.arange(W)
        missing = 0
        for k in range(1, dmax + 1):
            bs_t = K + (k - 1) * K * K
            exp_nodes = par[bs_t:bs_t + K * K:K] - 1      # trace node expanded in each slot
            slot_of = {int(t): s for s, t in enumerate(exp_nodes)}
            bs_w = W + (k - 1) * W * W
            for s, f in enumerate(frontier):
                tf = int(tnode[f])
                s_t = slot_of.get(tf)
                if s_t is None:
                    missing += 1
                    lost[f] = True
                    continue
                cs = bs_t + s_t * K
                j0 = bs_w + s * W
                token[j0:j0 + W] = tok[cs:cs + W]
                score[j0:j0 + W] = sc[cs:cs + W]
                parent[j0:j0 + W] = f
                level[j0:j0 + W] = k + 1
                tnode[j0:j0 + W] = np.arange(cs, cs + W)
                child_start[f] = j0
            blk = np.arange(bs_w, bs_w + W * W)
            blk = blk[parent[blk] != -2]
            if blk.size == 0:
                break
            frontier = blk[np.lexsort((blk, -score[blk]))][:W]
        exists = np.flatnonzero(parent != -2)
        order = exists[np.lexsort((exists, -score[exists]))]   # best first, ties by index
        # greedy path inside this width-W tree
        path = []
        children = np.arange(W)
        j = 1
        while children is not None and p + j < len(self.greedy):
            hit = children[(parent[children] != -2) & (token[children] == self.greedy[p + j])]
            if hit.size == 0:
                break
            node = int(hit[0])
            path.append(node)
            cs = child_start[node]
            children = np.arange(cs, cs + W) if cs >= 0 else None
            j += 1
        self.missing += missing
        self.built += 1
        return {"W": W, "token": token, "level": level, "parent": parent, "child_start": child_start,
                "order": order, "order_level": level[order], "path": np.array(path, np.int64),
                "missing": missing, "lost": lost}


def eval_cycle(tree, expansions, n, p, tp):
    """Accepted length, frontier gap, deep waste, exhaustion, tree depth, verified size."""
    W = tree["W"]
    pool = tree["order"][tree["order_level"] <= expansions + 1]
    sel = pool[:n]
    n_sel = int(sel.size)
    selected = np.zeros(tree["token"].shape[0], bool)
    selected[sel] = True
    path = tree["path"]
    a = 0
    for node in path:
        if selected[node]:
            a += 1
        else:
            break
    if a == 0:
        ch = np.arange(W)
    else:
        cs = tree["child_start"][path[a - 1]]
        ch = np.arange(cs, cs + W) if cs >= 0 else np.zeros(0, np.int64)
    ch = ch[selected[ch]] if ch.size else ch
    exhausted = ch.size == 0
    g = 0.0
    if not exhausted:
        k = p + a + 1
        ids, probs = tp
        if k < ids.shape[0]:
            covered = probs[k][np.isin(ids[k], tree["token"][ch])].sum()
            g = float(max(0.0, 1.0 - covered))
    lv = tree["level"][sel]
    w = float((lv > a).sum()) / max(n_sel, 1)
    depth = int(lv.max()) if n_sel else 0
    # acceptance may be underestimated: the last accepted node should have children in this
    # tree (expanded by the width-W beam) but the width-8 trace never expanded it
    last = path[a - 1] if a > 0 else -1
    truncated = bool(last >= 0 and tree["lost"][last] and tree["level"][last] <= expansions)
    return a, g, w, exhausted, depth, n_sel, truncated


def raptor_rollout(trace, wt, tp, cost, prefix, cfg, keep_log=False, overhead=0.0):
    """Simulated wall time and output length of Raptor on one prompt.

    overhead: extra seconds per cycle for the controller (0 = cost model only)."""
    core = RaptorCore(cfg)
    eos, limit = trace.eos_pos, trace.limit
    p, wall = 0, float(prefix)
    acc, widths, depths, sizes = [], [], [], []
    sig = []
    truncated = 0
    last_tree = (1, 1)
    while True:
        expansions, W, n, _ = core.plan()
        e_exec = core.executed_expansions()
        tree = wt.get(p, W)
        a, g, w, exh, tdepth, n_sel, trunc = eval_cycle(tree, e_exec, n, p, tp)
        truncated += trunc
        sig.append((a, g, w, exh))
        wall += (cost.tree_part(e_exec, n_sel) + cost.verify(n_sel, trace.prompt_len + p)
                 + cost.draft(0, 0, a + 1) + overhead)
        last_tree = (e_exec, n_sel)
        acc.append(a)
        widths.append(W)
        depths.append(e_exec)
        sizes.append(n_sel)
        hit_eos = eos is not None and p + a >= eos
        if hit_eos or p + a + 1 > limit:
            break
        core.update(a, g, w, exh, tdepth, keep_log=keep_log)
        p += a + 1
    n_out = eos + 1 if hit_eos else p + a + 1
    wall += cost.tree_part(*last_tree)
    sig = np.array(sig, dtype=float)
    return {"wall": wall, "n_out": int(n_out), "speed": n_out / wall, "cycles": len(acc),
            "accept": acc, "W": widths, "E": depths, "n": sizes, "log": core.log if keep_log else None,
            "truncated_cycles": int(truncated), "mean_g": float(sig[:, 1].mean()), "mean_w": float(sig[:, 2].mean()),
            "exhausted_share": float(sig[:, 3].mean())}


# --------------------------------------------------------------------------- data
class Prompt:
    __slots__ = ("ds", "sid", "split", "trace", "npz", "tp_path", "prefix", "cost")


def load_splits():
    with open(SPLITS) as f:
        spec = json.load(f)["datasets"]
    return {ds: {split: [str(s) for s in spec[ds][split]] for split in ("train", "val", "test")} for ds in spec}


def load_prompts(datasets=DATASETS):
    splits = load_splits()
    prompts, costs = [], {}
    for ds in datasets:
        folder = os.path.join(RUN_ROOT, ds)
        rows = {}
        for path in sorted(glob.glob(os.path.join(folder, "trace", "index*.jsonl"))):
            for row in read_jsonl(path):
                rows[str(row["sample_id"])] = row
        split_of = {sid: split for split, ids in splits[ds].items() for sid in ids}
        train = set(splits[ds]["train"])
        profile = [r for r in read_jsonl(os.path.join(folder, "cycles.jsonl")) if str(r["sample_id"]) in train]
        cost = fit_cost(profile)
        per_sample, fallback = prefix_base(profile, cost)
        costs[ds] = cost
        for sid, row in sorted(rows.items(), key=lambda kv: kv[1].get("index", 0)):
            pr = Prompt()
            pr.ds, pr.sid = ds, sid
            pr.split = split_of.get(sid, "unused")
            pr.npz = os.path.join(folder, "trace", row["file"])
            pr.tp_path = os.path.join(TP_ROOT, ds, safe_name(sid) + ".npz")
            pr.trace = row
            pr.cost = cost
            pr.prefix = max(0.0, per_sample.get(sid, fallback(int(row["prompt_len"]))))
            prompts.append(pr)
    return prompts, costs


def _materialise(pr):
    return load_trace(pr.npz, pr.trace), pr.prefix


def _load_tp(path):
    with np.load(path) as z:
        return z["top_ids"].astype(np.int64), z["top_p"].astype(np.float64)


# --------------------------------------------------------------------------- per-prompt work
def baseline_arms(trace, cost, prefix):
    budgets = Budgets.grid(FIXED_DEPTHS, FIXED_SIZES, trace.top_k)
    acc = accept_table(trace, budgets)
    out = {}
    for j, key in enumerate(budgets.keys()):
        ro = rollout(trace, acc, np.full(acc.shape[0], j))
        wall = rollout_time(trace, ro, budgets, cost, prefix)
        out[key] = (ro.n_out / wall, wall, ro.n_out, ro.cycles, float(ro.accepted.mean()))
    table = confidence_rule(trace, budgets, RULE_TOTAL, math.log(RULE_TAU), RULE_MAX_DEPTH)
    ro = rollout(trace, acc, table)
    wall = rollout_time(trace, ro, budgets, cost, prefix)
    out["rule"] = (ro.n_out / wall, wall, ro.n_out, ro.cycles, float(ro.accepted.mean()))
    return out


def prompt_job(args):
    """Simulate every Raptor config (and the baselines) on one prompt."""
    pr, configs, with_baselines, keep_log, overhead = args
    trace, prefix = _materialise(pr)
    tp = _load_tp(pr.tp_path)
    wt = WidthTrees(pr.npz, trace.greedy, trace.top_k, trace.dmax)
    res = {"ds": pr.ds, "sid": pr.sid, "split": pr.split, "n_greedy": int(len(trace.greedy))}
    if with_baselines:
        res["base"] = baseline_arms(trace, pr.cost, prefix)
    res["raptor"] = []
    for cfg in configs:
        r = raptor_rollout(trace, wt, tp, pr.cost, prefix, cfg, keep_log=keep_log, overhead=overhead)
        if not keep_log:
            r = {k: r[k] for k in ("wall", "n_out", "speed", "cycles", "truncated_cycles", "mean_g", "mean_w",
                                   "exhausted_share")} | {
                "mean_accept": float(np.mean(r["accept"])), "mean_W": float(np.mean(r["W"])),
                "mean_E": float(np.mean(r["E"])), "mean_n": float(np.mean(r["n"]))}
        res["raptor"].append(r)
    res["missing_expansions"] = wt.missing
    res["trees_built"] = wt.built
    return res


def run_jobs(prompts, configs, with_baselines=True, keep_log=False, workers=16, overhead=0.0):
    jobs = [(pr, configs, with_baselines, keep_log, overhead) for pr in prompts]
    if workers <= 1:
        return [prompt_job(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(prompt_job, jobs, chunksize=1))


# --------------------------------------------------------------------------- statistics
def boot_ratio(a, b, n_boot=10000, seed=0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    r = a[idx].mean(1) / b[idx].mean(1)
    lo, hi = np.quantile(r, [0.025, 0.975])
    return float(a.mean() / b.mean()), float(lo), float(hi)


def dataset_mean_gain(results, arm_speed, ref_speed):
    """Mean over datasets of (mean per-prompt speed of arm / mean of reference)."""
    gains = []
    for ds in DATASETS:
        rs = [r for r in results if r["ds"] == ds]
        if rs:
            gains.append(np.mean([arm_speed(r) for r in rs]) / np.mean([ref_speed(r) for r in rs]))
    return float(np.mean(gains))


def config_grid(stage):
    base = RaptorConfig()
    grid = []
    if stage == "ops":
        for a_ref in (2.0, 2.5, 3.0, 3.5, 4.0, 5.0):
            for g_ref in (0.3, 0.5, 0.7, 0.9):
                for w_ref in (0.3, 0.5, 0.7, 0.85):
                    grid.append(RaptorConfig(**{**base.to_dict(), "a_ref": a_ref, "g_ref": g_ref, "w_ref": w_ref}))
    return grid


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("check", "calibrate", "screen", "all"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--configs", help="json list of RaptorConfig overrides (calibrate/screen)")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    prompts, _ = load_prompts()
    t0 = time.time()
    if args.mode == "check":
        _check(prompts[: args.limit or 8], args.out)
        return
    overrides = json.load(open(args.configs)) if args.configs else [{}]
    configs = [RaptorConfig(**{**RaptorConfig().to_dict(), **o}) for o in overrides]
    if args.mode == "calibrate":
        sel = [p for p in prompts if p.split == "train"]
    elif args.mode == "all":
        sel = list(prompts)  # every trace (= every bench prompt): simulated twin of the live run
    else:
        sel = [p for p in prompts if p.split in ("val", "unused")]
    if args.limit:
        sel = sel[: args.limit]
    results = run_jobs(sel, configs, with_baselines=True, workers=args.workers)
    with open(args.out, "w") as f:
        json.dump({"mode": args.mode, "configs": [c.to_dict() for c in configs], "results": results}, f)
    print(f"[raptor_sim] {args.mode}: {len(sel)} prompts x {len(configs)} configs in {time.time() - t0:.0f} s "
          f"-> {args.out}", flush=True)


def _check(prompts, out):
    """W=8 rebuilt trees + fixed budgets must reproduce simulate.py's accept table."""
    rows = []
    for pr in prompts:
        trace, prefix = _materialise(pr)
        wt = WidthTrees(pr.npz, trace.greedy, trace.top_k, trace.dmax)
        tp = _load_tp(pr.tp_path)
        budgets = Budgets.grid(FIXED_DEPTHS, FIXED_SIZES, trace.top_k)
        acc = accept_table(trace, budgets)
        bad = tot = 0
        for p in range(0, trace.last_position + 1):
            tree = wt.get(p, 8)
            for j in range(len(budgets)):
                a = eval_cycle(tree, int(budgets.depth[j]), int(budgets.size[j]), p, tp)[0]
                tot += 1
                bad += a != acc[p, j]
        rows.append({"ds": pr.ds, "sid": pr.sid, "cells": int(tot), "mismatch": int(bad), "missing_w8": int(wt.missing)})
        print(rows[-1], flush=True)
    with open(out, "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
