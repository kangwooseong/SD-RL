"""Shared CPU helpers for the ANALYSIS tests of tests/dvlm (test_metrics.py, test_labels.py): a PASS/FAIL
runner and a synthetic trajectory generator in the log format of vispec/dvlm/API_ANALYSIS.md. Importing
this module hides the GPUs (CUDA_VISIBLE_DEVICES="") and never imports setproctitle; it is not a test.

Public API
  REPO_ROOT                      repository root (inserted into sys.path)
  run_tests(tests, argv=None)    [(name, fn)] -> prints "PASS name" / "FAIL name"; returns the exit code
  synth_trajectory(L, T, seed, mask_id=63, vocab=64, hidden=True, ystar=None, eos_id=1, policy="random")
                                 one trajectory dict of API_ANALYSIS.md section 1 whose commit sets follow
                                 ``policy`` ("random": random non-empty subsets of M_t; "o1": the O1 rule on
                                 the synthetic state given ``ystar``); ``ystar`` int [L] when given
  write_trajectory(path, traj)   np.savez_compressed of the dict
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

import numpy as np  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def run_tests(tests, argv=None):
    """Run [(name, fn)] (optionally filtered by substrings in argv); one PASS/FAIL line per test."""
    argv = list(argv or [])
    if argv:
        tests = [(name, fn) for name, fn in tests if any(a in name for a in argv)]
    failed = []
    t_all = time.time()
    for name, fn in tests:
        t0 = time.time()
        print(f"[ RUN  ] {name}", flush=True)
        try:
            fn()
        except Exception:
            traceback.print_exc()
            failed.append(name)
            print(f"FAIL {name} ({time.time() - t0:.1f}s)", flush=True)
        else:
            print(f"PASS {name} ({time.time() - t0:.1f}s)", flush=True)
    print(f"{len(tests) - len(failed)} passed, {len(failed)} failed in {time.time() - t_all:.1f}s", flush=True)
    if failed:
        print("FAILED: " + ", ".join(failed), flush=True)
    return 1 if failed else 0


def synth_trajectory(L, T=None, seed=0, mask_id=63, vocab=64, hidden=True, ystar=None, eos_id=1, policy="random"):
    """Synthetic exact-mode trajectory (API_ANALYSIS.md section 1) with internally consistent arrays:
    masked[t+1] = masked[t] & ~commit[t]; x0 is the committed token where not masked; conf / entropy /
    margin / p_ystar are NaN off M_t; stop_position drops to the EOS position once it is committed; the
    loop ends when no masked position remains before the stop position (or after T steps)."""
    rng = np.random.default_rng(seed)
    if ystar is None:
        ystar = rng.integers(2, vocab - 1, size=L).astype(np.int32)
        eos_at = int(rng.integers(L // 2, L))
        ystar[eos_at] = eos_id
        ystar[eos_at + 1:] = mask_id
    ystar = np.asarray(ystar, dtype=np.int32)
    masked = np.ones(L, dtype=bool)
    tokens = np.full(L, mask_id, dtype=np.int32)
    stop = L
    rows = {k: [] for k in ("masked", "commit", "x0", "conf", "entropy", "margin", "p_ystar", "hidden64",
                            "stop_position", "block_end", "refresh", "step_time", "forced")}
    t = 0
    while True:
        pos = np.arange(L)
        M = masked & (pos < stop)
        if not M.any() or (T is not None and t >= T):
            break
        # the synthetic model: at masked positions the argmax equals y* with probability 0.6
        x0 = tokens.copy()
        hit = rng.random(L) < 0.6
        alt = ((ystar.astype(np.int64) + rng.integers(1, vocab - 1, size=L)) % (vocab - 1)).astype(np.int32)
        x0[M] = np.where(hit[M], ystar[M], alt[M])
        x0[M & (ystar == mask_id)] = alt[M & (ystar == mask_id)]
        conf = np.full(L, np.nan, dtype=np.float32)
        conf[M] = rng.uniform(0.2, 1.0, size=int(M.sum()))
        margin = np.full(L, np.nan, dtype=np.float32)
        margin[M] = conf[M] * rng.uniform(0.0, 1.0, size=int(M.sum()))
        entropy = np.full(L, np.nan, dtype=np.float32)
        entropy[M] = -np.log(conf[M]) * rng.uniform(1.0, 3.0, size=int(M.sum()))
        p_ystar = np.full(L, np.nan, dtype=np.float32)
        p_ystar[M] = np.where(x0[M] == ystar[M], conf[M], rng.uniform(0.0, 0.2, size=int(M.sum())) * (1 - conf[M]))
        p_ystar[M & (ystar == mask_id)] = np.nan
        forced = np.zeros(L, dtype=bool)
        if policy == "random":
            idx = np.flatnonzero(M)
            k = int(rng.integers(1, min(4, len(idx)) + 1))
            commit = np.zeros(L, dtype=bool)
            commit[rng.choice(idx, size=k, replace=False)] = True
        elif policy == "o1":
            safe = M & (x0 == ystar) & (ystar != mask_id)
            commit = np.zeros(L, dtype=bool)
            if safe.any():
                commit = safe
            else:
                cand = np.where(M & ~np.isnan(p_ystar), p_ystar, -np.inf)
                i_star = int(np.argmax(cand))
                commit[i_star] = True
                forced[i_star] = True
                x0[i_star] = ystar[i_star]
        else:
            raise ValueError(policy)
        h = np.zeros((L, 64), dtype=np.float32)
        h[M] = rng.standard_normal((int(M.sum()), 64)).astype(np.float32)
        rows["masked"].append(masked.copy())
        rows["commit"].append(commit)
        rows["x0"].append(x0)
        rows["conf"].append(conf)
        rows["entropy"].append(entropy)
        rows["margin"].append(margin)
        rows["p_ystar"].append(p_ystar)
        rows["hidden64"].append(h)
        rows["stop_position"].append(stop)
        rows["block_end"].append(L)
        rows["refresh"].append(True)
        rows["step_time"].append(0.01)
        rows["forced"].append(forced)
        tokens = np.where(commit, x0, tokens)
        masked = masked & ~commit
        eos_pos = np.flatnonzero((tokens == eos_id) & ~masked)
        if len(eos_pos):
            stop = min(stop, int(eos_pos.min()))
        t += 1
    traj = {k: np.array(v) for k, v in rows.items()}
    traj["tokens"] = tokens
    if not hidden:
        del traj["hidden64"]
    traj["ystar"] = ystar
    return traj


def write_trajectory(path, traj):
    np.savez_compressed(path, **{k: v for k, v in traj.items() if k != "ystar"})
    return path
