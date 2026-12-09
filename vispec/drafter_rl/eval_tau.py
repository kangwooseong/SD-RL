"""tau tables, intervals and readouts of the drafter-RL gate from replayed trees (PREREG v2 sections 2.3,
6.1, 6.4 and 7, reduced scope 2026-12-01). CPU only, numpy only (no torch).

Inputs are replay directories in the ``trace.py`` format (``<root>/<set>/trace/*.npz`` + ``index*.jsonl``),
written by ``replay.py`` or by ``vispec/motivation/trace.py``; every arm must be replayed on the same
fixed T=0 trajectories. Live runs (``eval_live.py`` ``live.jsonl`` or the motivation ``sweep.jsonl``) give
the live tau of the root-token rule, the tok/s conventions and the replay-vs-live ratios (G0.8).

Registered definitions implemented here (v2 section 2.3)
  tau_s = sum_i sum_c a_ic / sum_i C_i over ``simulate.rollout`` (bonus excluded; the zero-accept cycle rooted
  at EOS is kept; tokens after the first EOS never count; the rollout stops at max_new_tokens 512).
  Live tau: the root-token rule ``root_token_rule``. tau^{-last}: each prompt's final cycle removed.
  Delta_s(X, Y) = tau_s(X) / tau_s(Y) - 1; Delta_pool = (prod_s (1 + Delta_s))^(1/4) - 1.
  Headroom-normalised gain G_s = (tau_X - tau_Y) / (D + 1 - tau_Y).
  Interval: paired prompt-cluster bootstrap (clusters = prompts sharing an image SHA-256 within a set),
  10,000 replicates, numpy.random.default_rng(20261130), the same draws for every arm; percentile interval
  of d = log(1 + Delta) back-transformed; BCa as a sensitivity. Seed variance is NOT estimated (one
  training seed per arm): INTERVAL_NOTE is attached to every table.
  Stop causes (design_b_selection_headroom.walk): full (depth cap), miss (top-8 miss), beam (beam cut),
  cut (final cut), end (EOS or trajectory end), with near-miss gaps in nats.
  M_sel / N_sel (v2 section 6.4) on the cycles visited by the supervised arm's rollout; stop-cause shift; both
  per set and pooled over B ("_pooled": sums over the sets, every set keeping its own cluster draw).
  Per-arm tau is reported per set and pooled over every prompt of B ("_pooled" in the tau table).
  Live rows: eval_live.py rows carry their run's eos_id; motivation sweep rows use --eos-id (2 for Vicuna).
  Speed: simulated decode tok/s = sum n_out / sum rollout_time (prefix excluded) with the per-set cost
  model of results/2026-11-23_motivation/results.json; frontier over {3x30, 4x30, 5x40, 6x40, 7x50}; the
  best budget of an arm is chosen on its V replay (ratio of sums over V prompts).

Public API
  SETS, BUDGETS, BUDGET_KEYS, TASK_TO_SET, CAUSES, B_BOOT, BOOT_SEED, INTERVAL_NOTE
  first_eos(tokens, eos_id) -> int | None
  root_token_rule(tokens, accepts, eos_id) -> (accepted, cycles, last_counted_accept, zero_cycle_at_eos)
  same_cycle_bonus_cut(tokens, accepts, eos_id) -> (accepted, cycles)      the wrong cut (T13 contrast only)
  hygiene(node_scores, node_parent, top_k, budgets) -> orphans / ties / non-finite counters per budget
  walk(tok, score, parent, greedy, p, depth, total, top_k) -> (accepted, cause, gap, j)
  load_replay_dir(path, max_prompts=None) -> [Bundle]   (path = <...>/<set> or <...>/<set>/trace)
  Bundle: sample_id, trace (simulate.Trace), tok / score / parent arrays, row (index row), loop_start
  prompt_stats(bundle, budgets, cost=None) -> (accept_table [P, C], {budget_key: per-prompt stats})
  own_feature_accuracy(bundle, max_depth) -> counts by path depth
  norm_cdf(x), norm_ppf(p)                                 (no scipy)
  ClusterBootstrap(n_boot, seed).weights(sample_ids, cluster_of) -> W [B, n] (cluster counts per prompt)
  ratio_stats(W, ax, cx, ay, cy, jack=True) -> point / percentile / BCa of log(tau_x / tau_y)
  pooled_delta(deltas), holm(pvalues)
  read_live_rows(path, max_new_tokens) -> {sample_id: {budget_key: {tokens, accept, wall, decode, n_out}}}
  compare_replays(dir_a, dir_b, budgets, max_prompts=None) -> agreement per budget (G0.3 / G0.5)
  analyse(cfg) -> result dict;  write_markdown(result, path);  main(argv)

Command line
  python -m vispec.drafter_rl.eval_tau --replay A0=<root> --replay S4=<root> --replay R2=<root> ... \
      --out-dir <dir> [--sets coco_caption,sqa,textvqa,docvqa] [--budgets 3x30,4x30,5x40,6x40,7x50] \
      [--pairs R2:S4,R2d:S4d,S4:S2,R2:S2,S2:A0,S4:A0,R2:A0] [--g2-pair R2:S4] [--depth-pair R2d:S4d] \
      [--cost-model results/2026-11-23_motivation/results.json] [--bench-root vispec_data/bench_data] \
      [--live A0=<root>] [--v-replay R2d=<dir>] [--compare g03=<dirA>,<dirB>] [--n-boot 10000] [--seed 20261130]
  <root>/<set>/trace/*.npz for replays; <root>/<set>/live.jsonl or sweep.jsonl for live runs.
Importing this module never imports setproctitle or torch.
"""

import argparse
import glob
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from vispec.drafter_rl.gen_greedy import loop_start as _loop_start  # noqa: E402  (stdlib-only module)
from vispec.motivation import simulate as sim  # noqa: E402
from vispec.motivation.store import read_json, read_jsonl, write_json  # noqa: E402

SETS = ("coco_caption", "sqa", "textvqa", "docvqa")
BUDGETS = ((3, 30), (4, 30), (5, 40), (6, 40), (7, 50))
BUDGET_KEYS = tuple(f"{d}x{t}" for d, t in BUDGETS)
PRIMARY = "3x30"
DEPTH_BUDGET = "5x40"
TASK_TO_SET = {"coco": "coco_caption", "sqa": "sqa", "textvqa": "textvqa", "docvqa": "docvqa"}
CAUSES = ("full", "miss", "beam", "cut", "end")
CAUSE_ID = {c: i for i, c in enumerate(CAUSES)}
B_BOOT = 10_000
BOOT_SEED = 20261130
DEFAULT_EOS = 2
DEFAULT_MAX_NEW_TOKENS = 512
DEFAULT_COST_MODEL = "results/2026-11-23_motivation/results.json"
INTERVAL_NOTE = ("95 % paired prompt-cluster bootstrap interval (10,000 replicates); one training seed per arm; "
                 "seed variance not estimated.")


def budget_key(d, t):
    return f"{int(d)}x{int(t)}"


def parse_budget(key):
    d, t = key.lower().split("x")
    return int(d), int(t)


# --------------------------------------------------------------------------- EOS bookkeeping (v2 section 2.3)
def first_eos(tokens, eos_id) -> Optional[int]:
    if eos_id is None or eos_id < 0:
        return None
    for i, t in enumerate(tokens):
        if int(t) == int(eos_id):
            return i
    return None


def root_token_rule(tokens, accepts, eos_id) -> Tuple[int, int, int, bool]:
    """Live tau by the registered root-token rule.

    r_1 = 0. In cycle c, count the cycle. If r_c >= e: count 0 accepted tokens and stop (the zero-accept
    cycle rooted at EOS, which live ViSpec runs because a bonus token is appended only in the next cycle).
    If r_c + a_c >= e: count e - r_c and stop. Otherwise count a_c and set r_{c+1} = r_c + a_c + 1.
    Without an EOS nothing is cut. Returns (accepted, cycles, last counted accept, zero_cycle_at_eos).
    """
    e = first_eos(tokens, eos_id)
    r, acc, cyc, last, zero = 0, 0, 0, 0, False
    for a in accepts:
        a = int(a)
        cyc += 1
        if e is not None and r >= e:
            last, zero = 0, True
            break
        if e is not None and r + a >= e:
            last = e - r
            acc += last
            break
        acc += a
        last = a
        r += a + 1
    return acc, cyc, last, zero


def same_cycle_bonus_cut(tokens, accepts, eos_id) -> Tuple[int, int]:
    """A plausible but WRONG cut (critique_checks.live_cut_naive, the one that gives ScienceQA 2.812) that
    treats the bonus token as appended in the same cycle: when EOS is the bonus, the next cycle (rooted at
    EOS) is still counted but up to one of its post-EOS accepted drafts is counted as well. Kept only so
    that T13 can show it differs from the rule whenever that post-EOS cycle accepted a draft token."""
    e = first_eos(tokens, eos_id)
    n_eos = None if e is None else e + 1
    done, acc, cyc = 0, 0, 0
    for a in accepts:
        a = int(a)
        cyc += 1
        if n_eos is not None and done + a + 1 >= n_eos:
            acc += min(a, n_eos - done)
            break
        acc += a
        done += a + 1
    return acc, cyc


def bonus_stop_cut(tokens, accepts, eos_id) -> Tuple[int, int]:
    """The other WRONG cut: stop in the cycle whose bonus token is EOS, dropping the zero-accept cycle
    rooted at EOS (v2 section 2.4 "dropping the zero cycle"). Differs from the rule on every bonus case by
    exactly one cycle. Kept only for T13."""
    e = first_eos(tokens, eos_id)
    r, acc, cyc = 0, 0, 0
    for a in accepts:
        a = int(a)
        cyc += 1
        if e is not None and r + a + 1 >= e:
            acc += max(0, min(a, e - r))
            break
        acc += a
        r += a + 1
    return acc, cyc


# --------------------------------------------------------------------------- tree hygiene (G0.7 / G0.10)
def hygiene(node_scores, node_parent, top_k, budgets=BUDGETS) -> dict:
    """Per budget: orphans (a selected candidate whose parent is not selected) and exact ties at the
    final cut (the (T-1)-th and T-th largest cumulative scores equal) over the given trees, plus the
    number of trees with a non-finite score. Ties are broken by candidate index as ``simulate.path_ranks``
    does (torch.topk promises no order at an exact tie, which is why ties are counted)."""
    sc = np.asarray(node_scores, np.float32)
    par = np.asarray(node_parent).astype(np.int64)
    P = sc.shape[0]
    out = {"nonfinite_trees": int((~np.isfinite(sc)).any(axis=1).sum()) if P else 0, "trees": int(P)}
    for d, T in budgets:
        n_cand = top_k + d * top_k * top_k
        size = min(T - 1, n_cand)
        if n_cand > sc.shape[1] or P == 0:
            continue
        s = sc[:, :n_cand]
        order = np.argsort(-s, axis=1, kind="stable")
        selected = np.zeros((P, n_cand), bool)
        np.put_along_axis(selected, order[:, :size], True, axis=1)
        parents = par[:, :n_cand]
        parent_selected = np.take_along_axis(selected, np.clip(parents - 1, 0, n_cand - 1), axis=1)
        orphan = (selected & (parents >= 1) & ~parent_selected).any(axis=1)
        if size < n_cand:
            kth = np.take_along_axis(s, order[:, size - 1 : size], axis=1)[:, 0]
            nxt = np.take_along_axis(s, order[:, size : size + 1], axis=1)[:, 0]
            tie = kth == nxt
        else:
            tie = np.zeros(P, bool)
        out[budget_key(d, T)] = {"orphans": int(orphan.sum()), "ties": int(tie.sum()), "trees": int(P)}
    return out


# --------------------------------------------------------------------------- traces
@dataclass
class Bundle:
    sample_id: str
    trace: sim.Trace
    tok: np.ndarray
    score: np.ndarray
    parent: np.ndarray
    row: dict = field(default_factory=dict)
    n_real: int = 0  # trees that are not the placeholder pending tree

    @property
    def loop_start(self) -> Optional[int]:
        return _loop_start([int(t) for t in self.trace.greedy if t >= 0])


def _trace_dir(path: str) -> str:
    return path if os.path.basename(os.path.normpath(path)) == "trace" else os.path.join(path, "trace")


def load_replay_dir(path: str, max_prompts: Optional[int] = None) -> List[Bundle]:
    """Every trace of ``<path>/trace`` (index order when index files exist, else file order)."""
    tdir = _trace_dir(path)
    rows = {}
    for p in sorted(glob.glob(os.path.join(tdir, "index*.jsonl"))):
        for row in read_jsonl(p):
            rows[row["file"]] = row
    files = sorted(glob.glob(os.path.join(tdir, "*.npz")))
    files = sorted(files, key=lambda f: (rows.get(os.path.basename(f), {}).get("index", 10**9), f))
    if max_prompts is not None:
        files = files[: int(max_prompts)]
    out = []
    for f in files:
        row = rows.get(os.path.basename(f), {})
        sid = str(row.get("sample_id", os.path.basename(f)[: -len(".npz")]))
        with np.load(f) as z:
            tr = sim.make_trace(sid, z["out_tokens"], z["roots"], z["node_tokens"], z["node_scores"], z["node_parent"],
                                int(z["prompt_len"]), int(z["n_img"]), int(z["top_k"]), int(z["dmax"]), int(z["eos_id"]),
                                int(z["max_new_tokens"]), z["gv"] if "gv" in z.files else None, row)
            tok, score, parent = z["node_tokens"], z["node_scores"], z["node_parent"]
            n_real = int(z["n_real_trees"]) if "n_real_trees" in z.files else int(tok.shape[0]) - 1
        out.append(Bundle(sid, tr, tok, score, parent, row, n_real))
    return out


def walk(tok, score, parent, greedy, p, depth, total, top_k):
    """Follow the greedy path from root p in the (depth, total) tree. Returns (accepted, cause, gap, j):
    full = all depth+1 levels accepted; miss = greedy token not among the top-8 children; beam = the path
    node is a candidate but not one of its level's 8 beams; cut = the path node ranks >= T-1 at the final
    cut; end = the trajectory ends (EOS). gap: nats between the binding cutoff and the node (beam / cut)."""
    n_cand = top_k + depth * top_k * top_k
    size = min(total - 1, n_cand)
    sc = score[:n_cand]
    par = parent[:n_cand]
    index = np.arange(n_cand)
    node = -1
    for j in range(depth + 1):
        if p + j + 1 >= len(greedy):
            return j, "end", None, j
        if j == 0:
            kids = index[:top_k]
        else:
            kids = np.flatnonzero(par == node + 1)
            if kids.size == 0:
                lo = top_k + (j - 2) * top_k * top_k
                level = sc[lo : lo + top_k * top_k]
                cutoff = np.sort(level)[::-1][top_k - 1]
                return j, "beam", float(cutoff - sc[node]), j
        hit = kids[tok[kids] == greedy[p + j + 1]]
        if hit.size == 0:
            return j, "miss", None, j
        h = int(hit[0])
        better = (sc > sc[h]) | ((sc == sc[h]) & (index < h))
        if int(better.sum()) >= size:
            cutoff = np.sort(sc)[::-1][size - 1]
            return j, "cut", float(cutoff - sc[h]), j
        node = h
    return depth + 1, "full", None, depth + 1


def prompt_stats(b: Bundle, budgets: sim.Budgets, cost: Optional[sim.CostModel] = None) -> Tuple[np.ndarray, Dict[str, dict]]:
    """Rollout of every budget on one trace: accepted, cycles, last-cycle accept, n_out, the zero cycle
    at EOS, pre-loop accepted / cycles, simulated decode time (prefix excluded), the visited positions
    with their stop causes and gaps."""
    tr = b.trace
    acc_tab = sim.accept_table(tr, budgets)
    ls = b.loop_start
    out = {}
    for c in range(len(budgets)):
        d, T = int(budgets.depth[c]), int(budgets.total_token[c])
        ro = sim.rollout(tr, acc_tab, np.full(tr.n_trees, c, dtype=np.int64))
        pos, got = ro.positions, ro.accepted
        causes = np.zeros(len(pos), np.int8)
        gaps = {"beam": [], "cut": []}
        mismatch = 0
        for k, (p, a) in enumerate(zip(pos, got)):
            acc, cause, gap, _ = walk(b.tok[p], b.score[p], b.parent[p], tr.greedy, int(p), d, T, tr.top_k)
            if acc != a:
                mismatch += 1
            causes[k] = CAUSE_ID[cause]
            if gap is not None:
                gaps[cause].append(gap)
        pre = pos < ls if ls is not None else np.ones(len(pos), bool)
        out[budget_key(d, T)] = {
            "acc": int(got.sum()), "cycles": int(len(pos)), "last": int(got[-1]), "n_out": int(ro.n_out),
            "zero": int(tr.eos_pos is not None and pos[-1] == tr.eos_pos and got[-1] == 0),
            "pre_acc": int(got[pre].sum()), "pre_cycles": int(pre.sum()),
            "time": float(sim.rollout_time(tr, ro, budgets, cost, 0.0)) if cost is not None else float("nan"),
            "positions": pos.astype(np.int64), "accepted": got.astype(np.int64), "causes": causes,
            "gaps": gaps, "walk_mismatch": mismatch,
        }
    return acc_tab, out


def own_feature_accuracy(b: Bundle, max_depth: int) -> Dict[str, np.ndarray]:
    """draft_decay-style counts by path depth j over the real trees: n, stale1 (the best child of the
    path node is the greedy token), stale8 (the greedy token is among its children), not_expanded."""
    tr = b.trace
    greedy = tr.greedy
    tok, score, parent = b.tok, b.score, b.parent
    n_pos = min(b.n_real, tok.shape[0])
    index = np.arange(tok.shape[1])
    K = max_depth + 1
    n, s1, s8, ne = np.zeros(K, np.int64), np.zeros(K, np.int64), np.zeros(K, np.int64), np.zeros(K, np.int64)
    for p in range(n_pos):
        node = -1
        for j in range(K):
            if p + j + 1 >= len(greedy):
                break
            kids = index[: tr.top_k] if j == 0 else np.flatnonzero(parent[p] == node + 1)
            if kids.size == 0:
                ne[j] += 1
                break
            best = kids[np.argmax(score[p, kids])]
            hit = kids[tok[p, kids] == greedy[p + j + 1]]
            n[j] += 1
            s1[j] += int(tok[p, best] == greedy[p + j + 1])
            s8[j] += int(hit.size > 0)
            if hit.size == 0:
                break
            node = int(hit[0])
    return {"n": n, "top1": s1, "top8": s8, "not_expanded": ne}


# --------------------------------------------------------------------------- statistics
def norm_cdf(x):
    x = np.asarray(x, dtype=np.float64)
    return 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def norm_ppf(p):
    """Inverse normal CDF (Acklam's rational approximation, |error| < 1.2e-9), vectorised."""
    p = np.asarray(p, dtype=np.float64)
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
    out = np.full(p.shape, np.nan)
    lo, hi = 0.02425, 1 - 0.02425
    m = (p > 0) & (p < lo)
    q = np.sqrt(-2 * np.log(p[m]))
    out[m] = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    m = (p >= lo) & (p <= hi)
    q = p[m] - 0.5
    r = q * q
    out[m] = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    m = (p > hi) & (p < 1)
    q = np.sqrt(-2 * np.log(1 - p[m]))
    out[m] = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    out[p == 0] = -np.inf
    out[p == 1] = np.inf
    return out


class ClusterBootstrap:
    """Paired prompt-cluster bootstrap weights: ``weights(sample_ids, cluster_of)`` draws clusters with
    replacement B times and returns W [B, n] = how often each prompt's cluster was drawn. The same W is
    applied to every arm (paired). Also the leave-one-cluster-out jackknife matrix J [K, n] (0/1)."""

    def __init__(self, n_boot: int = B_BOOT, seed: int = BOOT_SEED):
        self.n_boot = int(n_boot)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

    def weights(self, sample_ids: Sequence[str], cluster_of: Optional[Dict[str, str]] = None):
        keys = [str(cluster_of.get(s, s)) if cluster_of else str(s) for s in sample_ids]
        uniq = sorted(set(keys))
        kid = np.array([uniq.index(k) for k in keys], dtype=np.int64)
        K, n = len(uniq), len(keys)
        draws = self.rng.integers(0, K, size=(self.n_boot, K))
        counts = np.zeros((self.n_boot, K), np.float64)
        np.add.at(counts, (np.repeat(np.arange(self.n_boot), K), draws.ravel()), 1.0)
        W = counts[:, kid]
        J = np.ones((K, n), np.float64)
        J[kid[None, :] == np.arange(K)[:, None]] = 0.0
        return W, J, kid


def _ratio(num, den):
    num, den = np.asarray(num, np.float64), np.asarray(den, np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / np.maximum(den, 1e-300), np.nan)


def _bca(theta_hat, boots, jacks, alpha=0.05):
    boots = boots[np.isfinite(boots)]
    jacks = jacks[np.isfinite(jacks)]
    if boots.size < 10 or jacks.size < 3:
        return float("nan"), float("nan")
    z0 = norm_ppf(np.clip((boots < theta_hat).mean(), 1e-6, 1 - 1e-6))
    jm = jacks.mean()
    num = ((jm - jacks) ** 3).sum()
    den = 6.0 * (((jm - jacks) ** 2).sum()) ** 1.5
    a = num / den if den > 0 else 0.0
    zl, zu = norm_ppf(alpha / 2), norm_ppf(1 - alpha / 2)
    def adj(z):
        return norm_cdf(z0 + (z0 + z) / (1 - a * (z0 + z)))
    lo, hi = float(np.quantile(boots, float(adj(zl)))), float(np.quantile(boots, float(adj(zu))))
    return lo, hi


def ratio_stats(W, J, ax, cx, ay, cy, alpha=0.05, null_log=math.log(1.02)):
    """Point / percentile / BCa statistics of d = log(sum ax / sum cx) - log(sum ay / sum cy) under paired
    cluster resampling (W) and the jackknife (J). Returns a dict with d, delta (exp(d)-1), lb / ub,
    bca_lb / bca_ub, se, p_one_sided (bootstrap share of d* <= null_log, +1 smoothed) and the replicate
    vector ``boots`` (for pooling)."""
    ax, cx, ay, cy = (np.asarray(v, np.float64) for v in (ax, cx, ay, cy))
    d_hat = math.log(ax.sum() / cx.sum()) - math.log(ay.sum() / cy.sum())
    boots = np.log(_ratio(W @ ax, W @ cx)) - np.log(_ratio(W @ ay, W @ cy))
    jacks = np.log(_ratio(J @ ax, J @ cx)) - np.log(_ratio(J @ ay, J @ cy))
    ok = np.isfinite(boots)
    lo, hi = (float(np.quantile(boots[ok], alpha / 2)), float(np.quantile(boots[ok], 1 - alpha / 2))) if ok.any() else (float("nan"),) * 2
    blo, bhi = _bca(d_hat, boots, jacks, alpha)
    p = float((1 + (boots[ok] <= null_log).sum()) / (ok.sum() + 1)) if ok.any() else float("nan")
    return {"d": d_hat, "delta": math.exp(d_hat) - 1, "lb": math.exp(lo) - 1, "ub": math.exp(hi) - 1,
            "bca_lb": math.exp(blo) - 1 if np.isfinite(blo) else float("nan"),
            "bca_ub": math.exp(bhi) - 1 if np.isfinite(bhi) else float("nan"),
            "se": float(np.std(boots[ok])) if ok.any() else float("nan"), "p_one_sided_vs_2pct": p,
            "n_replicates_finite": int(ok.sum()), "boots": boots, "jacks": jacks}


def pooled_delta(deltas: Sequence[float]) -> float:
    ds = [math.log1p(x) for x in deltas if x is not None and np.isfinite(x)]
    return math.exp(sum(ds) / len(ds)) - 1 if ds else float("nan")


def holm(pvalues: Dict[str, float]) -> Dict[str, float]:
    items = [(k, v) for k, v in pvalues.items() if v is not None and np.isfinite(v)]
    m = len(items)
    order = sorted(items, key=lambda kv: kv[1])
    out, running = {}, 0.0
    for i, (k, p) in enumerate(order):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def headroom_gain(tau_x: float, tau_y: float, depth: int) -> float:
    den = depth + 1 - tau_y
    return (tau_x - tau_y) / den if den > 0 else float("nan")


# --------------------------------------------------------------------------- live rows
def read_live_rows(path: str, max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS) -> Dict[str, Dict[str, dict]]:
    """``eval_live.py`` rows (runs[key] = {tokens_raw, accept, wall, decode, ...}) or motivation ``sweep.jsonl``
    rows (runs[key] = {wall, n_out, out, accept, ...}; tokens = outputs[out]). Returns
    {sample_id: {budget_key: {tokens, accept, wall, decode, n_out}}} (baseline / A-A keys dropped)."""
    out = {}
    for row in read_jsonl(path):
        sid = str(row["sample_id"])
        runs = {}
        for key, run in row.get("runs", {}).items():
            if key == "baseline" or "#" in key or "accept" not in run or run["accept"] is None:
                continue
            if "tokens_raw" in run:
                tokens = list(run["tokens_raw"])
            elif "outputs" in row and "out" in run:
                tokens = list(row["outputs"][run["out"]])
            else:
                continue
            k = key[1:].replace("_n", "x") if key.startswith("d") and "_n" in key else key
            runs[k] = {"tokens": tokens, "accept": [int(a) for a in run["accept"]], "wall": run.get("wall"),
                       "decode": run.get("decode", run.get("decode_time")), "n_out": run.get("n_out"),
                       "eos_id": run.get("eos_id")}  # the run's own EOS id when recorded (eval_live rows), else the set's
        if runs:
            out[sid] = runs
    return out


def _live_detect(root: str, set_name: str) -> Optional[str]:
    for name in ("live.jsonl", "sweep.jsonl"):
        p = os.path.join(root, set_name, name)
        if os.path.exists(p):
            return p
    return None


# --------------------------------------------------------------------------- compare (G0.3 / G0.5)
def compare_replays(dir_a: str, dir_b: str, budgets=BUDGETS, max_prompts: Optional[int] = None) -> dict:
    """Accept-value agreement of two replays of the same trajectories: per budget the share of reachable
    roots (0..min(last_position), the roots a rollout can visit; the pending tree and the roots past the
    cap are excluded, see IMPLEMENTATION_NOTES) with identical accepted lengths, and tau_a / tau_b from
    the rollouts. Prompts whose trajectories differ are skipped and counted. Budgets deeper than either
    dmax are skipped."""
    A = {b.sample_id: b for b in load_replay_dir(dir_a, max_prompts)}
    Bd = {b.sample_id: b for b in load_replay_dir(dir_b, max_prompts)}
    common = [s for s in A if s in Bd]
    dmax = min(min(b.trace.dmax for b in A.values()), min(b.trace.dmax for b in Bd.values())) if common else 0
    use = [(d, t) for d, t in budgets if d <= dmax]
    bud = sim.Budgets.from_pairs(use, 8) if use else None
    out = {"prompts_a": len(A), "prompts_b": len(Bd), "common": len(common), "trajectory_mismatch": 0, "budgets": {}}
    agree = {budget_key(d, t): [0, 0] for d, t in use}
    taus = {budget_key(d, t): [0, 0, 0, 0] for d, t in use}
    for s in common:
        a, b = A[s], Bd[s]
        ga, gb = a.trace.greedy, b.trace.greedy
        la = len(ga) if a.trace.eos_pos is not None else len(ga) - 1
        lb = len(gb) if b.trace.eos_pos is not None else len(gb) - 1
        n = min(la, lb)
        if not np.array_equal(ga[:n], gb[:n]) or (a.trace.eos_pos is not None) != (b.trace.eos_pos is not None):
            out["trajectory_mismatch"] += 1
            continue
        if bud is None:
            continue
        ta, tb = sim.accept_table(a.trace, bud), sim.accept_table(b.trace, bud)
        roots = min(a.n_real, b.n_real, a.trace.last_position + 1, b.trace.last_position + 1)
        for c, (d, t) in enumerate(use):
            k = budget_key(d, t)
            agree[k][0] += int((ta[:roots, c] == tb[:roots, c]).sum())
            agree[k][1] += roots
            for j, (tr, tab) in enumerate(((a.trace, ta), (b.trace, tb))):
                ro = sim.rollout(tr, tab, np.full(tr.n_trees, c, dtype=np.int64))
                taus[k][2 * j] += int(ro.accepted.sum())
                taus[k][2 * j + 1] += int(ro.cycles)
    for k in agree:
        ta = taus[k][0] / taus[k][1] if taus[k][1] else float("nan")
        tb = taus[k][2] / taus[k][3] if taus[k][3] else float("nan")
        out["budgets"][k] = {"roots": agree[k][1], "agree": agree[k][0],
                             "share": agree[k][0] / agree[k][1] if agree[k][1] else float("nan"),
                             "tau_a": ta, "tau_b": tb, "ratio_a_over_b": ta / tb if tb else float("nan")}
    return out


# --------------------------------------------------------------------------- analysis
def load_cost_models(path: Optional[str]) -> Dict[str, sim.CostModel]:
    if not path or not os.path.exists(path):
        return {}
    data = read_json(path)
    out = {}
    for name, prof in (data.get("profile") or {}).items():
        cm = prof.get("cost_model")
        if cm:
            out[name] = sim.CostModel(np.asarray(cm["draft_w"], np.float64), np.asarray(cm["verify_w"], np.float64), cm.get("stats", {}))
    return out


def cluster_map_from_manifest(path: str) -> Tuple[Dict[str, str], Dict[str, dict]]:
    """{sample_id: image_sha256} and {sample_id: info} of a bench / drafter_rl manifest."""
    m = read_json(path)
    if not m or "samples" not in m:
        return {}, {}
    clusters, info = {}, {}
    for s in m["samples"]:
        sid = str(s.get("sample_id"))
        clusters[sid] = str(s.get("image_sha256", sid))
        info[sid] = s.get("info", {}) or {}
    return clusters, info


@dataclass
class ArmSet:
    """One arm on one set: per-prompt statistics in a fixed prompt order."""
    arm: str
    set_name: str
    sample_ids: List[str]
    stats: Dict[str, Dict[str, list]]  # budget -> field -> per-prompt list / arrays
    acc_tables: Dict[str, np.ndarray]  # sample_id -> [P, C]
    hygiene: dict
    accuracy: dict
    greedy: Dict[str, np.ndarray]
    tokens: int
    n_real: Dict[str, int]


def _arm_set(arm: str, set_name: str, bundles: List[Bundle], budgets: sim.Budgets, cost: Optional[sim.CostModel], dmax_acc: int = 8) -> ArmSet:
    keys = [budget_key(int(d), int(t)) for d, t in zip(budgets.depth, budgets.total_token)]
    stats = {k: {f: [] for f in ("acc", "cycles", "last", "n_out", "zero", "pre_acc", "pre_cycles", "time", "positions", "accepted", "causes", "gaps", "walk_mismatch")} for k in keys}
    acc_tables, greedy, n_real = {}, {}, {}
    hyg_tot = {"nonfinite_trees": 0, "trees": 0}
    accs = {"n": np.zeros(dmax_acc + 1, np.int64), "top1": np.zeros(dmax_acc + 1, np.int64), "top8": np.zeros(dmax_acc + 1, np.int64), "not_expanded": np.zeros(dmax_acc + 1, np.int64)}
    tokens = 0
    for b in bundles:
        tab, ps = prompt_stats(b, budgets, cost)
        acc_tables[b.sample_id] = tab
        greedy[b.sample_id] = b.trace.greedy
        n_real[b.sample_id] = b.n_real
        tokens += len(b.trace.greedy) if b.trace.eos_pos is not None else len(b.trace.greedy) - 1
        for k in keys:
            for f, v in ps[k].items():
                stats[k][f].append(v)
        hrow = (b.row or {}).get("hygiene") if isinstance(b.row, dict) else None
        h = hrow if hrow else hygiene(b.score[: b.n_real], b.parent[: b.n_real], b.trace.top_k)
        for kk, vv in h.items():
            if isinstance(vv, dict):
                acc_h = hyg_tot.setdefault(kk, {"orphans": 0, "ties": 0, "trees": 0})
                for f in acc_h:
                    acc_h[f] += int(vv.get(f, 0))
            else:
                hyg_tot[kk] += int(vv)
        a = own_feature_accuracy(b, min(dmax_acc, b.trace.dmax))
        for f in accs:
            n = min(len(accs[f]), len(a[f]))
            accs[f][:n] += a[f][:n]
    return ArmSet(arm, set_name, [b.sample_id for b in bundles], stats, acc_tables, hyg_tot, {f: v.tolist() for f, v in accs.items()}, greedy, tokens, n_real)


def _tau_block(st: dict, prompts: int) -> dict:
    acc, cyc = np.asarray(st["acc"], np.float64), np.asarray(st["cycles"], np.float64)
    last = np.asarray(st["last"], np.float64)
    n_out = np.asarray(st["n_out"], np.float64)
    pre_a, pre_c = np.asarray(st["pre_acc"], np.float64), np.asarray(st["pre_cycles"], np.float64)
    causes = np.concatenate(st["causes"]) if st["causes"] else np.zeros(0, np.int8)
    shares = {c: float((causes == CAUSE_ID[c]).mean()) if causes.size else float("nan") for c in CAUSES}
    gaps = {}
    for c in ("beam", "cut"):
        v = np.asarray([g for gl in st["gaps"] for g in gl[c]], np.float64)
        gaps[c] = {"n": int(v.size)} if v.size == 0 else {"n": int(v.size), "median_nats": float(np.median(v)),
                                                           "share_le_0.5": float((v <= 0.5).mean()), "share_le_1.0": float((v <= 1.0).mean()),
                                                           "share_le_2.0": float((v <= 2.0).mean())}
    time_s = np.asarray(st["time"], np.float64)
    return {
        "tau": float(acc.sum() / cyc.sum()), "acc": int(acc.sum()), "cycles": int(cyc.sum()), "prompts": prompts,
        "tau_nolast": float((acc - last).sum() / (cyc - 1).sum()) if (cyc - 1).sum() > 0 else float("nan"),
        "tau_per_prompt_mean": float(np.mean(acc / cyc)), "tau_preloop": float(pre_a.sum() / pre_c.sum()) if pre_c.sum() > 0 else float("nan"),
        "preloop_cycles": int(pre_c.sum()), "tokens_per_cycle": float(n_out.sum() / cyc.sum()), "n_out": int(n_out.sum()),
        "cycles_per_prompt": float(cyc.sum() / prompts), "zero_cycle_prompts": int(np.sum(st["zero"])),
        "stop_share": shares, "selection_stop_share": shares["beam"] + shares["cut"], "gaps": gaps,
        "walk_vs_accept_table_mismatch": int(np.sum(st["walk_mismatch"])),
        "sim_decode_s": float(time_s.sum()) if np.isfinite(time_s).all() else None,
        "sim_decode_tok_s": float(n_out.sum() / time_s.sum()) if np.isfinite(time_s).all() and time_s.sum() > 0 else None,
    }


def _pair_block(W, J, sx: dict, sy: dict, depth: int, taux: float, tauy: float) -> dict:
    ax, cx = np.asarray(sx["acc"], np.float64), np.asarray(sx["cycles"], np.float64)
    ay, cy = np.asarray(sy["acc"], np.float64), np.asarray(sy["cycles"], np.float64)
    full = ratio_stats(W, J, ax, cx, ay, cy)
    lx, ly = np.asarray(sx["last"], np.float64), np.asarray(sy["last"], np.float64)
    nol = ratio_stats(W, J, ax - lx, cx - 1, ay - ly, cy - 1)
    out = {k: v for k, v in full.items() if k not in ("boots", "jacks")}
    out["G"] = headroom_gain(taux, tauy, depth)
    out["nolast"] = {k: v for k, v in nol.items() if k not in ("boots", "jacks")}
    return out, full, nol


def _mechanism(W, X: ArmSet, Y: ArmSet, key: str) -> dict:
    """M_sel and N_sel of X against Y over the cycles visited by Y's rollout at ``key``; M_sel - N_sel with
    the paired cluster bootstrap (both recomputed per replicate)."""
    c = BUDGET_KEYS.index(key) if key in BUDGET_KEYS else None
    num, den, n_cb, n_fail = [], [], [], []
    for i, sid in enumerate(Y.sample_ids):
        pos = Y.stats[key]["positions"][i]
        causes = Y.stats[key]["causes"][i]
        tabx, taby = X.acc_tables[sid], Y.acc_tables[sid]
        cx = list(X.stats.keys()).index(key)
        cy = list(Y.stats.keys()).index(key)
        dA = tabx[pos, cx].astype(np.float64) - taby[pos, cy].astype(np.float64)
        cb = (causes == CAUSE_ID["beam"]) | (causes == CAUSE_ID["cut"])
        fail = cb | (causes == CAUSE_ID["miss"])
        num.append(float(dA[cb].sum()))
        den.append(float(dA.sum()))
        n_cb.append(int(cb.sum()))
        n_fail.append(int(fail.sum()))
    num, den, n_cb, n_fail = (np.asarray(v, np.float64) for v in (num, den, n_cb, n_fail))
    sums = {"num": float(num.sum()), "den": float(den.sum()), "n_cb": float(n_cb.sum()), "n_fail": float(n_fail.sum())}
    boots = {"num": W @ num, "den": W @ den, "n_cb": W @ n_cb, "n_fail": W @ n_fail}
    out = _mechanism_summary(sums, boots)
    out.update(visited_cycles=int(sum(len(p) for p in Y.stats[key]["positions"])), _sums=sums, _boots=boots)
    return out


def _mechanism_summary(sums: dict, boots: dict) -> dict:
    """M_sel, N_sel and M_sel - N_sel with the percentile interval over the replicate sums (per set, or
    summed over sets for the pooled statistic: every set keeps its own cluster draw)."""
    M = sums["num"] / sums["den"] if sums["den"] > 0 else float("nan")
    N = sums["n_cb"] / sums["n_fail"] if sums["n_fail"] > 0 else float("nan")
    bM = _ratio(boots["num"], boots["den"])
    bM[boots["den"] <= 0] = np.nan
    bN = _ratio(boots["n_cb"], boots["n_fail"])
    diff = bM - bN
    ok = np.isfinite(diff)
    return {"M_sel": M, "N_sel": N, "diff": M - N if np.isfinite(M) else float("nan"),
            "lb": float(np.quantile(diff[ok], 0.025)) if ok.any() else float("nan"),
            "ub": float(np.quantile(diff[ok], 0.975)) if ok.any() else float("nan"),
            "denominator": sums["den"], "denominator_positive": bool(sums["den"] > 0),
            "replicates_defined": int(ok.sum()), "cut_or_beam_cycles": int(sums["n_cb"]), "failing_cycles": int(sums["n_fail"])}


def _pool_mechanism(per_set: Dict[str, dict]) -> Optional[dict]:
    """The pooled (over B) M_sel - N_sel: sums of the per-set numerators / denominators, replicate by
    replicate (the sets' cluster draws are independent, as for d_pool)."""
    parts = [v for v in per_set.values() if "_sums" in v]
    if not parts:
        return None
    sums = {k: float(sum(p["_sums"][k] for p in parts)) for k in parts[0]["_sums"]}
    boots = {k: np.sum(np.stack([p["_boots"][k] for p in parts]), axis=0) for k in parts[0]["_boots"]}
    out = _mechanism_summary(sums, boots)
    out["visited_cycles"] = int(sum(p.get("visited_cycles", 0) for p in parts))
    out["sets"] = len(parts)
    return out


def _strip_private(d: dict) -> dict:
    return {k: v for k, v in d.items() if not str(k).startswith("_")}


def _stop_shift(W, X: ArmSet, Y: ArmSet, key: str) -> dict:
    out = {}
    for name, ids in (("cut_or_beam", (CAUSE_ID["beam"], CAUSE_ID["cut"])), ("miss", (CAUSE_ID["miss"],))):
        def counts(A):
            n, c = [], []
            for causes in A.stats[key]["causes"]:
                n.append(len(causes))
                c.append(int(np.isin(causes, ids).sum()))
            return np.asarray(c, np.float64), np.asarray(n, np.float64)
        cx, nx = counts(X)
        cy, ny = counts(Y)
        sums = {"cx": float(cx.sum()), "nx": float(nx.sum()), "cy": float(cy.sum()), "ny": float(ny.sum())}
        boots = {"cx": W @ cx, "nx": W @ nx, "cy": W @ cy, "ny": W @ ny}
        out[name] = _stop_shift_summary(sums, boots)
        out[name].update(_sums=sums, _boots=boots)
    return out


def _stop_shift_summary(sums: dict, boots: dict) -> dict:
    sx, sy = sums["cx"] / sums["nx"], sums["cy"] / sums["ny"]
    b = _ratio(boots["cx"], boots["nx"]) - _ratio(boots["cy"], boots["ny"])
    ok = np.isfinite(b)
    return {"share_x": float(sx), "share_y": float(sy), "diff": float(sx - sy),
            "lb": float(np.quantile(b[ok], 0.025)) if ok.any() else float("nan"),
            "ub": float(np.quantile(b[ok], 0.975)) if ok.any() else float("nan")}


def _pool_stop_shift(per_set: Dict[str, dict]) -> Optional[dict]:
    """Pooled stop-cause shares (cycles summed over B) with the replicate-wise pooled interval."""
    out = {}
    for name in ("cut_or_beam", "miss"):
        parts = [v[name] for v in per_set.values() if name in v and "_sums" in v[name]]
        if not parts:
            return None
        sums = {k: float(sum(p["_sums"][k] for p in parts)) for k in parts[0]["_sums"]}
        boots = {k: np.sum(np.stack([p["_boots"][k] for p in parts]), axis=0) for k in parts[0]["_boots"]}
        out[name] = _stop_shift_summary(sums, boots)
    out["sets"] = len(per_set)
    return out


def _live_block(rows: Dict[str, Dict[str, dict]], key: str, eos_id: int, sample_ids: Sequence[str]) -> Optional[dict]:
    acc, cyc, n_out, wall, dec, per = [], [], [], [], [], []
    ids = []
    for sid in sample_ids:
        run = rows.get(sid, {}).get(key)
        if run is None:
            continue
        eos_run = eos_id if run.get("eos_id") is None else int(run["eos_id"])
        a, c, _, _ = root_token_rule(run["tokens"], run["accept"], eos_run)
        e = first_eos(run["tokens"], eos_run)
        n = e + 1 if e is not None else len(run["tokens"])
        ids.append(sid)
        acc.append(a)
        cyc.append(c)
        n_out.append(n)
        wall.append(run.get("wall") if run.get("wall") is not None else np.nan)
        dec.append(run.get("decode") if run.get("decode") is not None else np.nan)
    if not ids:
        return None
    acc, cyc, n_out, wall, dec = (np.asarray(v, np.float64) for v in (acc, cyc, n_out, wall, dec))
    out = {"prompts": len(ids), "sample_ids": ids, "acc": acc.tolist(), "cycles": cyc.tolist(), "n_out": n_out.tolist(),
           "tau_live": float(acc.sum() / cyc.sum())}
    if np.isfinite(wall).all():
        out["tok_s_wall_ratio_of_sums"] = float(n_out.sum() / wall.sum())
        out["tok_s_wall_mean_per_prompt"] = float(np.mean(n_out / wall))
        out["wall_s"] = float(wall.sum())
    if np.isfinite(dec).all():
        out["tok_s_decode_ratio_of_sums"] = float(n_out.sum() / dec.sum())
        out["tok_s_decode_mean_per_prompt"] = float(np.mean(n_out / dec))
        out["decode_s"] = float(dec.sum())
    return out


def analyse(cfg: dict) -> dict:
    """cfg keys: replays {arm: root}, sets, budgets [(d, t)], pairs [(x, y)], g2_pair, depth_pair, cost_model
    path, bench_root, live {arm: root}, v_replays {arm: dir}, compare {label: (a, b)}, n_boot, seed, eos_id,
    max_prompts, max_new_tokens."""
    t0 = time.time()
    sets = list(cfg.get("sets") or SETS)
    pairs_bt = [tuple(p) for p in (cfg.get("budgets") or BUDGETS)]
    budgets = sim.Budgets.from_pairs(pairs_bt, 8)
    keys = [budget_key(d, t) for d, t in pairs_bt]
    arms = list(cfg["replays"].keys())
    costs = load_cost_models(cfg.get("cost_model"))
    n_boot, seed = int(cfg.get("n_boot", B_BOOT)), int(cfg.get("seed", BOOT_SEED))
    eos_id = int(cfg.get("eos_id", DEFAULT_EOS))
    max_prompts = cfg.get("max_prompts")
    pairs = [tuple(p) for p in cfg.get("pairs", [])]
    result = {"meta": {"created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "interval_note": INTERVAL_NOTE,
                       "n_boot": n_boot, "seed": seed, "eos_id": eos_id, "arms": arms, "sets": sets, "budgets": keys,
                       "primary_budget": PRIMARY, "depth_budget": DEPTH_BUDGET, "cost_model": cfg.get("cost_model"),
                       "cost_model_sets": sorted(costs), "pairs": [f"{x}:{y}" for x, y in pairs],
                       "g2_pair": cfg.get("g2_pair"), "depth_pair": cfg.get("depth_pair")},
              "tau": {a: {} for a in arms}, "pairs": {}, "hygiene": {a: {} for a in arms}, "accuracy": {a: {} for a in arms},
              "mechanism": {}, "stop_shift": {}, "speed": {a: {} for a in arms}, "live": {}, "live_pairs": {},
              "clusters": {}, "prompts": {}, "subject": {}, "compare": {}, "warnings": []}
    boot = ClusterBootstrap(n_boot, seed)
    arm_sets: Dict[str, Dict[str, ArmSet]] = {a: {} for a in arms}
    W_of, J_of = {}, {}
    for set_name in sets:
        clusters, info = {}, {}
        if cfg.get("bench_root"):
            mp = os.path.join(cfg["bench_root"], set_name, "manifest.json")
            if os.path.exists(mp):
                clusters, info = cluster_map_from_manifest(mp)
        loaded = {}
        for arm, root in cfg["replays"].items():
            d = os.path.join(root, set_name)
            if not os.path.isdir(_trace_dir(d)):
                result["warnings"].append(f"{arm}: no replay for {set_name} under {root}")
                continue
            loaded[arm] = {b.sample_id: b for b in load_replay_dir(d, max_prompts)}
        if not loaded:
            continue
        common = None
        for arm, bs in loaded.items():
            common = set(bs) if common is None else common & set(bs)
        order = [b for b in next(iter(loaded.values())).keys()]
        sample_ids = [s for s in order if s in common]
        # the same trajectory for every arm (pairs need it)
        ref_arm = arms[0] if arms[0] in loaded else next(iter(loaded))
        keep = []
        for sid in sample_ids:
            g0 = loaded[ref_arm][sid].trace.greedy
            same = all(np.array_equal(loaded[a][sid].trace.greedy[: len(g0)], g0[: len(loaded[a][sid].trace.greedy)]) for a in loaded)
            if same:
                keep.append(sid)
            else:
                result["warnings"].append(f"{set_name}/{sid}: trajectories differ between arms; prompt dropped")
        sample_ids = keep
        result["prompts"][set_name] = {"used": len(sample_ids), "per_arm": {a: len(bs) for a, bs in loaded.items()},
                                       "clusters": len({clusters.get(s, s) for s in sample_ids})}
        W, J, kid = boot.weights(sample_ids, clusters)
        W_of[set_name], J_of[set_name] = W, J
        result["clusters"][set_name] = {"n_clusters": int(J.shape[0]), "from_manifest": bool(clusters)}
        for arm, bs in loaded.items():
            A = _arm_set(arm, set_name, [bs[s] for s in sample_ids], budgets, costs.get(set_name))
            arm_sets[arm][set_name] = A
            result["tau"][arm][set_name] = {k: _tau_block(A.stats[k], len(sample_ids)) for k in keys}
            result["tau"][arm][set_name]["response_tokens"] = A.tokens
            result["hygiene"][arm][set_name] = A.hygiene
            result["accuracy"][arm][set_name] = A.accuracy
            result["speed"][arm][set_name] = {k: {"sim_decode_tok_s": result["tau"][arm][set_name][k]["sim_decode_tok_s"],
                                                  "sim_decode_s": result["tau"][arm][set_name][k]["sim_decode_s"],
                                                  "n_out": result["tau"][arm][set_name][k]["n_out"]} for k in keys}
            # ScienceQA tau by subject (readout)
            subj = {}
            for i, sid in enumerate(sample_ids):
                s = (info.get(sid) or {}).get("subject")
                if s is None:
                    s = ((bs[sid].row or {}).get("meta") or {}).get("subject")
                if s is None:
                    continue
                e = subj.setdefault(s, [0, 0, 0])
                e[0] += A.stats[PRIMARY]["acc"][i] if PRIMARY in A.stats else 0
                e[1] += A.stats[PRIMARY]["cycles"][i] if PRIMARY in A.stats else 0
                e[2] += 1
            if subj:
                result["subject"].setdefault(arm, {})[set_name] = {s: {"tau_3x30": e[0] / e[1] if e[1] else None, "prompts": e[2]} for s, e in subj.items()}
        del loaded
    # pooled tau over every prompt of B (ratio of sums over the sets; the gates use Delta_pool, this is a readout)
    for arm in arms:
        per = {s: v for s, v in result["tau"][arm].items() if s in sets}
        if not per:
            continue
        pooled = {}
        for k in keys:
            acc = sum(v[k]["acc"] for v in per.values() if k in v)
            cyc = sum(v[k]["cycles"] for v in per.values() if k in v)
            last = sum(v[k]["acc"] - v[k]["tau_nolast"] * (v[k]["cycles"] - v[k]["prompts"]) for v in per.values() if k in v and np.isfinite(v[k]["tau_nolast"]))
            n_pr = sum(v[k]["prompts"] for v in per.values() if k in v)
            pooled[k] = {"tau": acc / cyc if cyc else float("nan"), "acc": acc, "cycles": cyc, "prompts": n_pr, "sets": len(per),
                         "tau_nolast": (acc - last) / (cyc - n_pr) if cyc - n_pr > 0 else float("nan"),
                         "zero_cycle_prompts": sum(v[k]["zero_cycle_prompts"] for v in per.values() if k in v)}
        result["tau"][arm]["_pooled"] = pooled

    # ---- pairs
    for x, y in pairs:
        if x not in arm_sets or y not in arm_sets:
            result["warnings"].append(f"pair {x}:{y}: arm missing")
            continue
        label = f"{x}:{y}"
        entry = {"per_set": {}, "pool": {}, "holm": {}}
        boots_pool = {k: [] for k in keys}
        boots_pool_nol = {k: [] for k in keys}
        jacks_pool = {k: [] for k in keys}
        deltas = {k: [] for k in keys}
        deltas_nol = {k: [] for k in keys}
        pvals = {k: {} for k in keys}
        for set_name in sets:
            if set_name not in arm_sets[x] or set_name not in arm_sets[y]:
                continue
            X, Y = arm_sets[x][set_name], arm_sets[y][set_name]
            W, J = W_of[set_name], J_of[set_name]
            entry["per_set"][set_name] = {}
            for k in keys:
                d = parse_budget(k)[0]
                blk, full, nol = _pair_block(W, J, X.stats[k], Y.stats[k], d, result["tau"][x][set_name][k]["tau"], result["tau"][y][set_name][k]["tau"])
                entry["per_set"][set_name][k] = blk
                boots_pool[k].append(full["boots"])
                boots_pool_nol[k].append(nol["boots"])
                jacks_pool[k].append((full["jacks"], full["d"]))
                deltas[k].append(blk["delta"])
                deltas_nol[k].append(blk["nolast"]["delta"])
                pvals[k][set_name] = blk["p_one_sided_vs_2pct"]
        for k in keys:
            if not boots_pool[k]:
                continue
            Bm = np.stack(boots_pool[k])  # [S, B]
            dpool_b = np.nanmean(Bm, axis=0)
            ok = np.isfinite(dpool_b)
            d_hat = float(np.mean([math.log1p(v) for v in deltas[k]]))
            # jackknife of the pooled statistic: leave one cluster of one set out
            d_sets = np.array([dh for _, dh in jacks_pool[k]])
            jk = []
            for s_i, (jv, dh) in enumerate(jacks_pool[k]):
                others = d_sets.sum() - dh
                jk.append((others + jv) / len(d_sets))
            jk = np.concatenate(jk) if jk else np.zeros(0)
            blo, bhi = _bca(d_hat, dpool_b, jk)
            nol_b = np.nanmean(np.stack(boots_pool_nol[k]), axis=0)
            okn = np.isfinite(nol_b)
            entry["pool"][k] = {
                "delta_pool": math.exp(d_hat) - 1, "d_pool": d_hat,
                "lb": math.exp(float(np.quantile(dpool_b[ok], 0.025))) - 1 if ok.any() else float("nan"),
                "ub": math.exp(float(np.quantile(dpool_b[ok], 0.975))) - 1 if ok.any() else float("nan"),
                "bca_lb": math.exp(blo) - 1 if np.isfinite(blo) else float("nan"),
                "bca_ub": math.exp(bhi) - 1 if np.isfinite(bhi) else float("nan"),
                "se": float(np.std(dpool_b[ok])) if ok.any() else float("nan"), "sets": len(deltas[k]),
                "nolast": {"delta_pool": pooled_delta(deltas_nol[k]),
                           "lb": math.exp(float(np.quantile(nol_b[okn], 0.025))) - 1 if okn.any() else float("nan"),
                           "ub": math.exp(float(np.quantile(nol_b[okn], 0.975))) - 1 if okn.any() else float("nan")},
            }
            entry["holm"][k] = holm(pvals[k])
        result["pairs"][label] = entry

    # ---- mechanism share and stop-cause shift (g2 pair at 3x30, depth pair at 5x40)
    for pair, key in ((cfg.get("g2_pair"), PRIMARY), (cfg.get("depth_pair"), DEPTH_BUDGET)):
        if not pair:
            continue
        x, y = pair
        if x not in arm_sets or y not in arm_sets or key not in keys:
            continue
        label = f"{x}:{y}@{key}"
        mech, shift = {}, {}
        for set_name in sets:
            if set_name in arm_sets[x] and set_name in arm_sets[y]:
                mech[set_name] = _mechanism(W_of[set_name], arm_sets[x][set_name], arm_sets[y][set_name], key)
                shift[set_name] = _stop_shift(W_of[set_name], arm_sets[x][set_name], arm_sets[y][set_name], key)
        pooled_m, pooled_s = _pool_mechanism(mech), _pool_stop_shift(shift)
        result["mechanism"][label] = {s: _strip_private(v) for s, v in mech.items()}
        result["stop_shift"][label] = {s: {n: _strip_private(v[n]) for n in ("cut_or_beam", "miss")} for s, v in shift.items()}
        if pooled_m is not None:
            result["mechanism"][label]["_pooled"] = pooled_m
        if pooled_s is not None:
            result["stop_shift"][label]["_pooled"] = pooled_s
    # the g2 pair replayed at every budget: stop-cause shift readout per budget (3x30 pair at deeper budgets)
    if cfg.get("g2_pair"):
        x, y = cfg["g2_pair"]
        if x in arm_sets and y in arm_sets:
            for k in keys:
                if k == PRIMARY:
                    continue
                label = f"{x}:{y}@{k}"
                shift = {}
                for set_name in sets:
                    if set_name in arm_sets[x] and set_name in arm_sets[y]:
                        shift[set_name] = _stop_shift(W_of[set_name], arm_sets[x][set_name], arm_sets[y][set_name], k)
                result["stop_shift"][label] = {s: {n: _strip_private(v[n]) for n in ("cut_or_beam", "miss")} for s, v in shift.items()}
                pooled_s = _pool_stop_shift(shift)
                if pooled_s is not None:
                    result["stop_shift"][label]["_pooled"] = pooled_s

    # ---- speed frontier and best budgets (V)
    for arm in arms:
        best, note = None, "no V replay given: best budget not chosen"
        vdir = (cfg.get("v_replays") or {}).get(arm)
        if vdir and os.path.isdir(_trace_dir(vdir)):
            vb = load_replay_dir(vdir, max_prompts)
            tot = {k: [0.0, 0.0] for k in keys}
            n_used = 0
            for b in vb:
                task = (b.row or {}).get("task") or str(b.sample_id).split(":")[0]
                cm = costs.get(TASK_TO_SET.get(task, task))
                if cm is None:
                    continue
                _, ps = prompt_stats(b, budgets, cm)
                n_used += 1
                for k in keys:
                    tot[k][0] += ps[k]["n_out"]
                    tot[k][1] += ps[k]["time"]
            if n_used:
                frontier = {k: tot[k][0] / tot[k][1] for k in keys if tot[k][1] > 0}
                best = max(frontier, key=frontier.get)
                note = f"chosen on V ({n_used} prompts): " + ", ".join(f"{k} {v:.1f}" for k, v in frontier.items())
                result["speed"][arm]["v_frontier_tok_s"] = frontier
        result["speed"][arm]["best_budget"] = best
        result["speed"][arm]["best_budget_note"] = note
    # speed comparison of the depth pair (and the g2 pair) at their best budgets, else at the route budget
    for pair, fallback in ((cfg.get("depth_pair"), DEPTH_BUDGET), (cfg.get("g2_pair"), PRIMARY)):
        if not pair or pair[0] not in arm_sets or pair[1] not in arm_sets:
            continue
        x, y = pair
        kx = result["speed"][x].get("best_budget") or fallback
        ky = result["speed"][y].get("best_budget") or fallback
        if kx not in keys or ky not in keys:
            continue
        label = f"{x}@{kx}:{y}@{ky}"
        per_set, pool_b, ds = {}, [], []
        for set_name in sets:
            if set_name not in arm_sets[x] or set_name not in arm_sets[y] or set_name not in costs:
                continue
            X, Y = arm_sets[x][set_name], arm_sets[y][set_name]
            nx, tx = np.asarray(X.stats[kx]["n_out"], np.float64), np.asarray(X.stats[kx]["time"], np.float64)
            ny, ty = np.asarray(Y.stats[ky]["n_out"], np.float64), np.asarray(Y.stats[ky]["time"], np.float64)
            if not (np.isfinite(tx).all() and np.isfinite(ty).all()):
                continue
            st = ratio_stats(W_of[set_name], J_of[set_name], nx, tx, ny, ty)
            per_set[set_name] = {k: v for k, v in st.items() if k not in ("boots", "jacks")}
            pool_b.append(st["boots"])
            ds.append(st["d"])
        if ds:
            pb = np.nanmean(np.stack(pool_b), axis=0)
            ok = np.isfinite(pb)
            result["speed"].setdefault("pairs", {})[label] = {
                "per_set": per_set, "pool": {"delta_pool": math.exp(float(np.mean(ds))) - 1,
                                             "lb": math.exp(float(np.quantile(pb[ok], 0.025))) - 1 if ok.any() else float("nan"),
                                             "ub": math.exp(float(np.quantile(pb[ok], 0.975))) - 1 if ok.any() else float("nan")},
                "budgets": {x: kx, y: ky}, "best_budget_source": {a: result["speed"][a]["best_budget_note"] for a in (x, y)}}

    # ---- live tau, tok/s, replay-vs-live (G0.8 inputs)
    live_rows: Dict[str, Dict[str, dict]] = {}
    for arm, root in (cfg.get("live") or {}).items():
        result["live"][arm] = {}
        live_rows[arm] = {}
        for set_name in sets:
            path = _live_detect(root, set_name)
            if path is None:
                continue
            rows = read_live_rows(path, int(cfg.get("max_new_tokens", DEFAULT_MAX_NEW_TOKENS)))
            live_rows[arm][set_name] = rows
            ids = arm_sets[arm][set_name].sample_ids if arm in arm_sets and set_name in arm_sets[arm] else sorted(rows)
            result["live"][arm][set_name] = {"source": path}
            lkeys = sorted({k for r in rows.values() for k in r}, key=lambda k: parse_budget(k))
            for k in lkeys:
                blk = _live_block(rows, k, eos_id, ids)
                if blk is None:
                    continue
                if arm in arm_sets and set_name in arm_sets[arm] and k in arm_sets[arm][set_name].stats:
                    A = arm_sets[arm][set_name]
                    idx = [A.sample_ids.index(s) for s in blk["sample_ids"]]
                    ra = np.asarray(A.stats[k]["acc"], np.float64)[idx]
                    rc = np.asarray(A.stats[k]["cycles"], np.float64)[idx]
                    tau_rep = float(ra.sum() / rc.sum())
                    same_traj = same_ac = 0
                    for j, s in enumerate(blk["sample_ids"]):
                        g = [int(t) for t in A.greedy[s] if t >= 0]
                        toks = rows[s][k]["tokens"]
                        n = min(len(g), len(toks))
                        st_ = toks[:n] == g[:n]
                        same_traj += st_
                        same_ac += (blk["acc"][j], blk["cycles"][j]) == (ra[j], rc[j])
                    blk.update(tau_replay_same_prompts=tau_rep, replay_over_live=tau_rep / blk["tau_live"],
                               same_trajectory_prompts=same_traj, same_acc_and_cycles_prompts=same_ac)
                blk.pop("sample_ids")
                blk.pop("acc")
                blk.pop("cycles")
                blk.pop("n_out")
                result["live"][arm][set_name][k] = blk
    # live pairs (paired by prompt; trajectories may differ) for every registered pair with live data on both arms
    for x, y in pairs:
        if x not in live_rows or y not in live_rows:
            continue
        label = f"{x}:{y}"
        entry = {"per_set": {}, "pool": {}}
        for k in (PRIMARY, DEPTH_BUDGET):
            boots_pool, ds = [], []
            for set_name in sets:
                rx, ry = live_rows[x].get(set_name), live_rows[y].get(set_name)
                if not rx or not ry:
                    continue
                ids = [s for s in rx if s in ry and k in rx[s] and k in ry[s]]
                if len(ids) < 2:
                    continue
                clusters = {}
                if cfg.get("bench_root"):
                    mp = os.path.join(cfg["bench_root"], set_name, "manifest.json")
                    if os.path.exists(mp):
                        clusters, _ = cluster_map_from_manifest(mp)
                W, J, _ = ClusterBootstrap(n_boot, seed).weights(ids, clusters)
                def _eos(run):
                    return eos_id if run.get("eos_id") is None else int(run["eos_id"])
                ax, cx = zip(*[root_token_rule(rx[s][k]["tokens"], rx[s][k]["accept"], _eos(rx[s][k]))[:2] for s in ids])
                ay, cy = zip(*[root_token_rule(ry[s][k]["tokens"], ry[s][k]["accept"], _eos(ry[s][k]))[:2] for s in ids])
                st = ratio_stats(W, J, ax, cx, ay, cy)
                entry["per_set"].setdefault(set_name, {})[k] = {kk: v for kk, v in st.items() if kk not in ("boots", "jacks")}
                entry["per_set"][set_name][k]["prompts"] = len(ids)
                boots_pool.append(st["boots"])
                ds.append(st["d"])
            if ds:
                pb = np.nanmean(np.stack(boots_pool), axis=0)
                ok = np.isfinite(pb)
                entry["pool"][k] = {"delta_pool": math.exp(float(np.mean(ds))) - 1,
                                    "lb": math.exp(float(np.quantile(pb[ok], 0.025))) - 1 if ok.any() else float("nan"),
                                    "ub": math.exp(float(np.quantile(pb[ok], 0.975))) - 1 if ok.any() else float("nan"),
                                    "sets": len(ds)}
                rep = result["pairs"].get(label, {}).get("pool", {}).get(k)
                if rep:
                    entry["pool"][k]["delta_pool_replay"] = rep["delta_pool"]
                    entry["pool"][k]["abs_diff_points"] = abs(entry["pool"][k]["delta_pool"] - rep["delta_pool"]) * 100
        if entry["per_set"]:
            result["live_pairs"][label] = entry

    # ---- compare (G0.3 / G0.5)
    for label, (a, b) in (cfg.get("compare") or {}).items():
        result["compare"][label] = compare_replays(a, b, pairs_bt, max_prompts)
    result["meta"]["seconds"] = round(time.time() - t0, 1)
    return result


# --------------------------------------------------------------------------- markdown
def _f(x, nd=3, pct=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    return f"{100 * x:+.{nd}f} %" if pct else f"{x:.{nd}f}"


def write_markdown(result: dict, path: str) -> None:
    sets, arms, keys = result["meta"]["sets"], result["meta"]["arms"], result["meta"]["budgets"]
    L = [f"# eval_tau ({result['meta']['created']})", "", f"> {INTERVAL_NOTE}", "",
         f"Arms: {', '.join(arms)}. Budgets: {', '.join(keys)}. Endpoint: tau at {PRIMARY} (depth route {DEPTH_BUDGET}), T=0, bonus excluded, EOS-cut by the registered root-token rule; the zero-accept cycle rooted at EOS is kept.", ""]
    for k in keys:
        L += [f"## tau at {k} (ratio of sums per set and pooled over B; tau^-last in parentheses; zero-cycle prompts)", "",
              "| arm | " + " | ".join(sets) + " | pooled (B) |", "|---|" + "---|" * (len(sets) + 1)]
        for a in arms:
            cells = []
            for s in sets + ["_pooled"]:
                b = result["tau"].get(a, {}).get(s, {}).get(k)
                cells.append(f"{b['tau']:.4f} ({_f(b['tau_nolast'], 4)}; {b['zero_cycle_prompts']})" if b else "–")
            L.append(f"| {a} | " + " | ".join(cells) + " |")
        L.append("")
    for label, entry in result["pairs"].items():
        L += [f"## pair {label}: Delta_s with 95 % percentile CI [BCa], headroom-normalised gain G, Delta^-last", ""]
        for k in keys:
            if k not in entry["pool"]:
                continue
            pool = entry["pool"][k]
            L += [f"**{k}** pooled Delta {_f(pool['delta_pool'], 2, True)} [{_f(pool['lb'], 2, True)}, {_f(pool['ub'], 2, True)}] "
                  f"(BCa [{_f(pool['bca_lb'], 2, True)}, {_f(pool['bca_ub'], 2, True)}]); tau^-last pooled {_f(pool['nolast']['delta_pool'], 2, True)} "
                  f"[{_f(pool['nolast']['lb'], 2, True)}, {_f(pool['nolast']['ub'], 2, True)}]", "",
                  "| set | Delta | LB | UB | BCa LB | BCa UB | G | Delta^-last | LB^-last | Holm p (H0: Delta <= +2 %) |", "|---|---|---|---|---|---|---|---|---|---|"]
            for s in sets:
                b = entry["per_set"].get(s, {}).get(k)
                if not b:
                    continue
                L.append(f"| {s} | {_f(b['delta'], 2, True)} | {_f(b['lb'], 2, True)} | {_f(b['ub'], 2, True)} | {_f(b['bca_lb'], 2, True)} | {_f(b['bca_ub'], 2, True)} | "
                         f"{_f(b['G'], 3)} | {_f(b['nolast']['delta'], 2, True)} | {_f(b['nolast']['lb'], 2, True)} | {_f(entry['holm'].get(k, {}).get(s), 3)} |")
            L.append("")
    if result["mechanism"]:
        L += ["## mechanism share M_sel vs its null N_sel (over the supervised arm's visited cycles)", "",
              "| pair@budget | set | M_sel | N_sel | M_sel - N_sel | LB | UB | denominator |", "|---|---|---|---|---|---|---|---|"]
        for label, per in result["mechanism"].items():
            for s, m in per.items():
                L.append(f"| {label} | {'pooled (B)' if s == '_pooled' else s} | {_f(m['M_sel'])} | {_f(m['N_sel'])} | {_f(m['diff'])} | {_f(m['lb'])} | {_f(m['ub'])} | {m['denominator']:.0f} |")
        L.append("")
    if result["stop_shift"]:
        L += ["## stop-cause shift (share of cycles ending at a final or beam cut; at a top-8 miss): X - Y with 95 % CI", "",
              "| pair@budget | set | cut+beam X | cut+beam Y | diff | LB | UB | miss X | miss Y | diff | LB | UB |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for label, per in result["stop_shift"].items():
            for s, m in per.items():
                s = "pooled (B)" if s == "_pooled" else s
                c, mi = m["cut_or_beam"], m["miss"]
                L.append(f"| {label} | {s} | {_f(c['share_x'])} | {_f(c['share_y'])} | {_f(c['diff'])} | {_f(c['lb'])} | {_f(c['ub'])} | "
                         f"{_f(mi['share_x'])} | {_f(mi['share_y'])} | {_f(mi['diff'])} | {_f(mi['lb'])} | {_f(mi['ub'])} |")
        L.append("")
    L += [f"## stop causes at {PRIMARY} (shares of cycles: depth cap / top-8 miss / beam cut / final cut / EOS or end)", "",
          "| arm | " + " | ".join(sets) + " |", "|---|" + "---|" * len(sets)]
    for a in arms:
        cells = []
        for s in sets:
            b = result["tau"].get(a, {}).get(s, {}).get(PRIMARY)
            cells.append(" / ".join(f"{b['stop_share'][c]:.3f}" for c in CAUSES) if b else "–")
        L.append(f"| {a} | " + " | ".join(cells) + " |")
    L += ["", "## speed frontier: simulated decode tok/s (cost model, prefix excluded)", "",
          "| arm | set | " + " | ".join(keys) + " | best budget |", "|---|---|" + "---|" * (len(keys) + 1)]
    for a in arms:
        for s in sets:
            sp = result["speed"].get(a, {}).get(s)
            if not sp:
                continue
            L.append(f"| {a} | {s} | " + " | ".join(_f(sp[k]["sim_decode_tok_s"], 1) for k in keys) + f" | {result['speed'][a].get('best_budget') or '–'} |")
    if result["speed"].get("pairs"):
        L.append("")
        for label, sp in result["speed"]["pairs"].items():
            L.append(f"- speed {label}: pooled {_f(sp['pool']['delta_pool'], 2, True)} [{_f(sp['pool']['lb'], 2, True)}, {_f(sp['pool']['ub'], 2, True)}]")
    if result["live"]:
        L += ["", "## live (root-token rule): tau_live, replay/live, tok/s (ratio of sums; mean of per-prompt tok/s in parentheses)", "",
              "| arm | set | budget | prompts | tau_live | replay/live | same trajectory | decode tok/s | wall tok/s |", "|---|---|---|---|---|---|---|---|---|"]
        for a, per in result["live"].items():
            for s, per_k in per.items():
                for k, b in per_k.items():
                    if k == "source":
                        continue
                    dec = f"{b['tok_s_decode_ratio_of_sums']:.1f} ({b['tok_s_decode_mean_per_prompt']:.1f})" if "tok_s_decode_ratio_of_sums" in b else "–"
                    wall = f"{b['tok_s_wall_ratio_of_sums']:.1f} ({b['tok_s_wall_mean_per_prompt']:.1f})" if "tok_s_wall_ratio_of_sums" in b else "–"
                    L.append(f"| {a} | {s} | {k} | {b['prompts']} | {b['tau_live']:.4f} | {_f(b.get('replay_over_live'), 4)} | {b.get('same_trajectory_prompts', '–')} | {dec} | {wall} |")
    for label, lp in result["live_pairs"].items():
        for k, pool in lp["pool"].items():
            L.append(f"- live pair {label} at {k}: pooled Delta_live {_f(pool['delta_pool'], 2, True)} [{_f(pool['lb'], 2, True)}, {_f(pool['ub'], 2, True)}]"
                     + (f"; replay {_f(pool['delta_pool_replay'], 2, True)} (|diff| {pool['abs_diff_points']:.2f} points)" if "delta_pool_replay" in pool else ""))
    if result["compare"]:
        L += ["", "## replay comparisons (accept agreement per budget)", "", "| label | common prompts | trajectory mismatch | budget | roots | agree | share | tau_a | tau_b | ratio |", "|---|---|---|---|---|---|---|---|---|---|"]
        for label, c in result["compare"].items():
            for k, b in c["budgets"].items():
                L.append(f"| {label} | {c['common']} | {c['trajectory_mismatch']} | {k} | {b['roots']} | {b['agree']} | {_f(b['share'], 4)} | {_f(b['tau_a'], 4)} | {_f(b['tau_b'], 4)} | {_f(b['ratio_a_over_b'], 4)} |")
    L += ["", "## hygiene (orphans / exact ties at the final cut / non-finite trees)", "", "| arm | set | trees | " + " | ".join(keys) + " | non-finite |", "|---|---|---|" + "---|" * (len(keys) + 1)]
    for a in arms:
        for s, h in result["hygiene"].get(a, {}).items():
            L.append(f"| {a} | {s} | {h.get('trees', 0)} | " + " | ".join(f"{h[k]['orphans']} / {h[k]['ties']}" if k in h else "–" for k in keys) + f" | {h.get('nonfinite_trees', 0)} |")
    if result["warnings"]:
        L += ["", "## warnings", ""] + [f"- {w}" for w in result["warnings"][:50]]
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


# --------------------------------------------------------------------------- command line
def _kv(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--replay", action="append", default=[], help="ARM=<root> with <root>/<set>/trace/*.npz (repeat)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--sets", default=",".join(SETS))
    p.add_argument("--budgets", default=",".join(BUDGET_KEYS))
    p.add_argument("--pairs", default="R2:S4,R2d:S4d,S4:S2,R2:S2,S2:A0,S4:A0,R2:A0,S4d:A0,R2d:A0")
    p.add_argument("--g2-pair", default="R2:S4")
    p.add_argument("--depth-pair", default="R2d:S4d")
    p.add_argument("--cost-model", default=DEFAULT_COST_MODEL)
    p.add_argument("--bench-root", default="vispec_data/bench_data", help="manifests with image_sha256 (clusters) and info")
    p.add_argument("--live", action="append", default=[], help="ARM=<root> with <root>/<set>/live.jsonl or sweep.jsonl")
    p.add_argument("--v-replay", action="append", default=[], help="ARM=<dir> V replay (best budget for speed)")
    p.add_argument("--compare", action="append", default=[], help="LABEL=<dirA>,<dirB> accept agreement (G0.3 / G0.5)")
    p.add_argument("--n-boot", type=int, default=B_BOOT)
    p.add_argument("--seed", type=int, default=BOOT_SEED)
    p.add_argument("--eos-id", type=int, default=DEFAULT_EOS)
    p.add_argument("--max-prompts", type=int, default=None)
    p.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    return p.parse_args(argv)


def jsonable(x):
    """Plain-Python copy of a result (numpy scalars / arrays / bools converted; NaN kept)."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    return x


def main(argv=None) -> int:
    args = parse_args(argv)
    pairs = [tuple(x.split(":")) for x in args.pairs.split(",") if x.strip()]
    cfg = {
        "replays": _kv(args.replay), "sets": [s for s in args.sets.split(",") if s], "budgets": [parse_budget(k) for k in args.budgets.split(",") if k],
        "pairs": pairs, "g2_pair": tuple(args.g2_pair.split(":")) if args.g2_pair else None,
        "depth_pair": tuple(args.depth_pair.split(":")) if args.depth_pair else None, "cost_model": args.cost_model,
        "bench_root": args.bench_root, "live": _kv(args.live), "v_replays": _kv(args.v_replay),
        "compare": {k: tuple(v.split(",")) for k, v in _kv(args.compare).items()}, "n_boot": args.n_boot, "seed": args.seed,
        "eos_id": args.eos_id, "max_prompts": args.max_prompts, "max_new_tokens": args.max_new_tokens,
    }
    if not cfg["replays"] and not cfg["compare"]:
        raise SystemExit("give at least one --replay ARM=<root> (or --compare)")
    result = jsonable(analyse(cfg))
    os.makedirs(args.out_dir, exist_ok=True)
    write_json(os.path.join(args.out_dir, "eval_tau.json"), result)
    write_markdown(result, os.path.join(args.out_dir, "eval_tau.md"))
    print(f"[eval_tau] wrote {os.path.join(args.out_dir, 'eval_tau.json')} and eval_tau.md in {result['meta']['seconds']} s", flush=True)
    return 0


if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(main())
