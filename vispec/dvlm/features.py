"""Per-(step, masked position) features of the dVLM kill test (PREREG_draft.md section 4.4), computed
from decode logs in the format of vispec/dvlm/API_ANALYSIS.md or from one live state at decode time
(the classifier policy). Pure numpy; never imports setproctitle; no model.

Unit: (t, i) with i in M_t = masked[t] & (i < stop_position[t]) & (i < block_end[t]) ("masked positions
before the stop position"). Scalar features, in column order (FEATURE_NAMES):
  conf            c_i = x0_p[i]
  log_conf        log c_i (c clipped to [1e-12, 1])
  entropy         entropy (nats) of the softmax at i
  margin          top-1 minus top-2 probability at i
  rank            rank of c_i in M_t (0 = largest)
  n_masked        |M_t|
  step_frac       t / L
  pos_frac        i / L
  offset_left     i - min(M_t) (offset from the leftmost masked position)
  left_committed  position i-1 is committed (the prompt boundary at i = 0 counts as committed)
  right_committed position i+1 is committed (the window end at i = L-1 counts as committed)
  dist_committed  distance to the nearest committed position (boundaries -1 and L count as committed)
  frac_committed  committed positions / L (whole window)
  tok_digit, tok_punct, tok_eos   token class of x0[i] (one-hot without "other")
  step_max_conf, step_mean_conf  max / mean c over M_t
Variant "+hidden": the 64-d random projection (HIDDEN_NAMES); "+attn": token-to-image attention mass.

Public API
  FEATURE_NAMES, HIDDEN_DIM, HIDDEN_NAMES, ATTN_NAME
  TOKEN_OTHER, TOKEN_DIGIT, TOKEN_PUNCT, TOKEN_EOS           token classes 0..3
  feature_names(use_hidden=False, use_attn=False) -> list;  feature_dim(...) -> int
  vocab_classes(tokenizer, eos_id, vocab_size=None, mask_id=None) -> int8 [V]
  eligible(masked_t, stop_position, block_end) -> bool [L]   M_t
  state_features(masked, x0, conf, entropy, margin, step, L, stop_position, block_end, vocab_class,
                 hidden64=None, attn=None, use_hidden=False, use_attn=False) -> (idx int64 [n], X float32 [n, d])
  REQUIRED_KEYS, OPTIONAL_KEYS
  from_decode_log(row, arrays, mask_id) -> dict    decode.py's per-step layout -> section-1 trajectory
  load_trajectory(npz_path, row=None, mask_id=None) -> dict (validated, window-relative arrays; both layouts)
  load_run(jsonl_path) -> list of rows with an absolute "npz" path (later lines replace earlier ones)
  run_trajectories(jsonl_path, mask_id=None, npz_dir=None) -> list of (row, traj)
  eligible_units(traj) -> (steps int64 [n], idx int64 [n])     every (t, i) with i in M_t, step-major
  trajectory_features(traj, vocab_class, use_hidden=False, use_attn=False) -> (steps, idx, X)
"""

import json
import os
import string

import numpy as np

FEATURE_NAMES = (
    "conf", "log_conf", "entropy", "margin", "rank", "n_masked", "step_frac", "pos_frac", "offset_left",
    "left_committed", "right_committed", "dist_committed", "frac_committed", "tok_digit", "tok_punct", "tok_eos",
    "step_max_conf", "step_mean_conf",
)
HIDDEN_DIM = 64
HIDDEN_NAMES = tuple(f"h{k:02d}" for k in range(HIDDEN_DIM))
ATTN_NAME = "attn"
TOKEN_OTHER, TOKEN_DIGIT, TOKEN_PUNCT, TOKEN_EOS = 0, 1, 2, 3

REQUIRED_KEYS = ("masked", "commit", "x0", "conf", "entropy", "margin", "stop_position", "block_end", "tokens")
OPTIONAL_KEYS = ("hidden64", "p_ystar", "attn", "refresh", "step_time", "forced")


def feature_names(use_hidden=False, use_attn=False):
    names = list(FEATURE_NAMES)
    if use_hidden:
        names += list(HIDDEN_NAMES)
    if use_attn:
        names.append(ATTN_NAME)
    return names


def feature_dim(use_hidden=False, use_attn=False):
    return len(feature_names(use_hidden, use_attn))


def vocab_classes(tokenizer, eos_id, vocab_size=None, mask_id=None):
    """int8 [V] token class per id: TOKEN_EOS for eos_id, TOKEN_DIGIT when the decoded text (whitespace
    stripped) is all digits, TOKEN_PUNCT when it is all punctuation, TOKEN_OTHER otherwise (also for the
    mask id and for ids the tokenizer cannot decode). ``tokenizer`` None -> everything OTHER except EOS
    (the tiny model)."""
    if vocab_size is None:
        vocab_size = len(tokenizer)
    out = np.zeros(int(vocab_size), dtype=np.int8)
    if tokenizer is not None:
        punct = set(string.punctuation) | set("、。，！？；：（）「」『』…—–‘’“”")
        for tid in range(int(vocab_size)):
            if tid == mask_id:
                continue
            try:
                text = tokenizer.decode([tid], skip_special_tokens=False)
            except Exception:
                continue
            text = text.strip()
            if not text:
                continue
            if text.isdigit():
                out[tid] = TOKEN_DIGIT
            elif all(ch in punct for ch in text):
                out[tid] = TOKEN_PUNCT
    if eos_id is not None and 0 <= int(eos_id) < len(out):
        out[int(eos_id)] = TOKEN_EOS
    return out


def eligible(masked_t, stop_position, block_end):
    """M_t: masked positions before the stop position and before the block end."""
    masked_t = np.asarray(masked_t, dtype=bool)
    pos = np.arange(len(masked_t))
    return masked_t & (pos < int(stop_position)) & (pos < int(block_end))


def state_features(masked, x0, conf, entropy, margin, step, L, stop_position, block_end, vocab_class,
                   hidden64=None, attn=None, use_hidden=False, use_attn=False):
    """Features of one state (one forward). Returns (idx, X): the positions of M_t (ascending) and the
    float32 feature matrix [n, d] in feature_names(use_hidden, use_attn) order; n = 0 gives empty arrays."""
    masked = np.asarray(masked, dtype=bool)
    L = int(L)
    M = eligible(masked, stop_position, block_end)
    idx = np.flatnonzero(M).astype(np.int64)
    d = feature_dim(use_hidden, use_attn)
    n = len(idx)
    if n == 0:
        return idx, np.zeros((0, d), dtype=np.float32)
    c = np.nan_to_num(np.asarray(conf, dtype=np.float64)[idx], nan=0.0)
    c = np.clip(c, 1e-12, 1.0)
    ent = np.nan_to_num(np.asarray(entropy, dtype=np.float64)[idx], nan=0.0)
    mar = np.nan_to_num(np.asarray(margin, dtype=np.float64)[idx], nan=0.0)
    order = np.argsort(-c, kind="stable")
    rank = np.empty(n, dtype=np.float64)
    rank[order] = np.arange(n, dtype=np.float64)
    committed = ~masked
    left = np.where(idx == 0, True, committed[np.maximum(idx - 1, 0)])
    right = np.where(idx == L - 1, True, committed[np.minimum(idx + 1, L - 1)])
    C = np.concatenate(([-1], np.flatnonzero(committed), [L])).astype(np.int64)
    k = np.searchsorted(C, idx)  # C[k-1] < idx <= C[k]; idx is masked so C[k] > idx
    dist = np.minimum(idx - C[k - 1], C[k] - idx).astype(np.float64)
    cls = np.asarray(vocab_class, dtype=np.int64)[np.asarray(x0, dtype=np.int64)[idx]]
    cols = [
        c, np.log(c), ent, mar, rank, np.full(n, float(n)), np.full(n, float(step) / L), idx / L,
        (idx - idx.min()).astype(np.float64), left.astype(np.float64), right.astype(np.float64), dist,
        np.full(n, float(committed.sum()) / L), (cls == TOKEN_DIGIT).astype(np.float64),
        (cls == TOKEN_PUNCT).astype(np.float64), (cls == TOKEN_EOS).astype(np.float64),
        np.full(n, float(c.max())), np.full(n, float(c.mean())),
    ]
    X = np.stack(cols, axis=1)
    if use_hidden:
        if hidden64 is None:
            raise ValueError("use_hidden=True but no hidden64 projection was logged")
        X = np.concatenate([X, np.nan_to_num(np.asarray(hidden64, dtype=np.float64)[idx], nan=0.0)], axis=1)
    if use_attn:
        if attn is None:
            raise ValueError("use_attn=True but no attention mass was logged")
        X = np.concatenate([X, np.nan_to_num(np.asarray(attn, dtype=np.float64)[idx], nan=0.0)[:, None]], axis=1)
    return idx, X.astype(np.float32)


# --------------------------------------------------------------------------- logs
def from_decode_log(row, arrays, mask_id):
    """Convert one prompt's log of vispec/dvlm/decode.py (jsonl row with ``steps`` records + the per-step
    npz arrays ``s{t}_pos / s{t}_x0 / s{t}_x0_p / s{t}_entropy / s{t}_margin [/ s{t}_hproj]``) into the
    trajectory dict of API_ANALYSIS.md section 1. The window is replayed from the commit records
    (``commit`` positions, ``commit_tokens``), so ``masked[t]`` and ``x0[t]`` are full [L] arrays; -inf
    x0_p (masked but ineligible) becomes NaN; ``written`` positions become ``forced``; ``stop_position[t]``
    is the value at the start of step t; ``p_ystar`` is absent (decode.py does not log it)."""
    records = row["steps"]
    L = int(row["L"])
    T = len(records)
    block_length = int(row.get("block_length") or L)
    tokens = np.full(L, int(mask_id), dtype=np.int64)
    out = {k: np.zeros((T, L), dtype=dt) for k, dt in (("masked", bool), ("commit", bool), ("forced", bool),
                                                        ("x0", np.int64))}
    for k in ("conf", "entropy", "margin"):
        out[k] = np.full((T, L), np.nan, dtype=np.float32)
    has_h = T > 0 and "s0_hproj" in arrays
    if has_h:
        out["hidden64"] = np.zeros((T, L, HIDDEN_DIM), dtype=np.float32)
    has_p = T > 0 and "s0_p_ystar" in arrays
    if has_p:
        out["p_ystar"] = np.full((T, L), np.nan, dtype=np.float32)
    has_a = T > 0 and "s0_attn" in arrays
    if has_a:
        out["attn"] = np.full((T, L), np.nan, dtype=np.float32)
    out["stop_position"] = np.full(T, L, dtype=np.int64)
    out["block_end"] = np.full(T, L, dtype=np.int64)
    out["refresh"] = np.ones(T, dtype=bool)
    out["step_time"] = np.zeros(T, dtype=np.float32)
    prev_stop = L
    for t, rec in enumerate(records):
        pos = np.asarray(arrays[f"s{t}_pos"], dtype=np.int64)
        masked = tokens == int(mask_id)
        if not np.array_equal(np.flatnonzero(masked), np.sort(pos)):
            raise ValueError(f"step {t}: logged masked positions differ from the replayed window")
        out["masked"][t] = masked
        x0 = tokens.copy()
        x0[pos] = np.asarray(arrays[f"s{t}_x0"], dtype=np.int64)
        out["x0"][t] = x0
        xp = np.asarray(arrays[f"s{t}_x0_p"], dtype=np.float32)
        out["conf"][t, pos] = np.where(np.isfinite(xp), xp, np.nan)
        out["entropy"][t, pos] = np.asarray(arrays[f"s{t}_entropy"], dtype=np.float32)
        out["margin"][t, pos] = np.asarray(arrays[f"s{t}_margin"], dtype=np.float32)
        if has_h:
            out["hidden64"][t, pos] = np.asarray(arrays[f"s{t}_hproj"], dtype=np.float32)
        if has_p:
            pv = np.asarray(arrays[f"s{t}_p_ystar"], dtype=np.float32)
            out["p_ystar"][t, pos] = np.where(np.isfinite(pv), pv, np.nan)
        if has_a:
            out["attn"][t, pos] = np.asarray(arrays[f"s{t}_attn"], dtype=np.float32)
        if rec.get("stop_position_before") is not None and rec.get("found_stop_before"):
            prev_stop = int(rec["stop_position_before"])
        out["stop_position"][t] = prev_stop
        out["block_end"][t] = min(L, (int(rec.get("block", 0)) + 1) * block_length)
        out["refresh"][t] = bool(rec.get("refresh", True))
        out["step_time"][t] = float(rec.get("forward_ms", 0.0)) / 1000.0
        commit = np.asarray(rec["commit"], dtype=np.int64)
        out["commit"][t, commit] = True
        written = np.asarray(rec.get("written", []), dtype=np.int64)
        out["forced"][t, written] = True
        ctoks = rec.get("commit_tokens")
        tokens[commit] = np.asarray(ctoks, dtype=np.int64) if ctoks is not None else x0[commit]
        if rec.get("found_stop") and rec.get("stop_position") is not None:
            prev_stop = int(rec["stop_position"])
    final = row.get("window_final")
    out["tokens"] = np.asarray(final, dtype=np.int64) if final is not None else tokens
    if final is not None and not np.array_equal(out["tokens"], tokens):
        raise ValueError("replayed window differs from the logged window_final")
    return out


def load_trajectory(npz_path, row=None, mask_id=None):
    """One trajectory as a dict of numpy arrays. Two npz layouts are accepted: API_ANALYSIS.md section 1
    (key ``masked``; oracle.Trace.to_npz) and decode.py's per-step layout (keys ``s{t}_*``; needs the
    jsonl ``row`` with its ``steps`` records and the ``mask_id``). Validates the required keys and the
    [T, L] shapes, casts dtypes, and checks commit[t] is a subset of M_t."""
    with np.load(npz_path) as z:
        traj = {k: z[k] for k in z.files}
    if "masked" not in traj and any(k.startswith("s0_") for k in traj):
        if row is None or mask_id is None:
            raise ValueError(f"{npz_path}: decode.py layout needs the jsonl row (steps records) and mask_id")
        traj = from_decode_log(row, traj, mask_id)
    missing = [k for k in REQUIRED_KEYS if k not in traj]
    if missing:
        raise KeyError(f"{npz_path}: missing arrays {missing}")
    masked = np.asarray(traj["masked"], dtype=bool)
    if masked.ndim != 2:
        raise ValueError(f"{npz_path}: masked must be [T, L], got {masked.shape}")
    T, L = masked.shape
    for k in ("commit", "x0", "conf", "entropy", "margin", "p_ystar", "attn", "forced"):
        if k in traj and tuple(traj[k].shape) != (T, L):
            raise ValueError(f"{npz_path}: {k} has shape {traj[k].shape}, expected {(T, L)}")
    if "hidden64" in traj and tuple(traj["hidden64"].shape) != (T, L, HIDDEN_DIM):
        raise ValueError(f"{npz_path}: hidden64 has shape {traj['hidden64'].shape}, expected {(T, L, HIDDEN_DIM)}")
    for k in ("stop_position", "block_end"):
        if traj[k].shape != (T,):
            raise ValueError(f"{npz_path}: {k} has shape {traj[k].shape}, expected {(T,)}")
    if traj["tokens"].shape != (L,):
        raise ValueError(f"{npz_path}: tokens has shape {traj['tokens'].shape}, expected {(L,)}")
    traj["masked"] = masked
    traj["commit"] = np.asarray(traj["commit"], dtype=bool)
    traj["x0"] = np.asarray(traj["x0"], dtype=np.int64)
    traj["tokens"] = np.asarray(traj["tokens"], dtype=np.int64)
    for k in ("conf", "entropy", "margin", "p_ystar", "attn", "hidden64"):
        if k in traj:
            traj[k] = np.asarray(traj[k], dtype=np.float32)
    for k in ("stop_position", "block_end"):
        traj[k] = np.asarray(traj[k], dtype=np.int64)
    if "forced" in traj:
        traj["forced"] = np.asarray(traj["forced"], dtype=bool)
    for t in range(T):
        M = eligible(masked[t], traj["stop_position"][t], traj["block_end"][t])
        if (traj["commit"][t] & ~M).any():
            raise ValueError(f"{npz_path}: commit[{t}] is not a subset of M_t")
    traj["T"], traj["L"] = T, L
    return traj


def load_run(jsonl_path):
    """Records of one run file (API_ANALYSIS.md section 2); a relative "npz" path is resolved against
    the jsonl's directory. Later lines with the same sample_id replace earlier ones (resume)."""
    base = os.path.dirname(os.path.abspath(jsonl_path))
    recs = {}
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("npz") and not os.path.isabs(r["npz"]):
                r["npz"] = os.path.join(base, r["npz"])
            recs[str(r["sample_id"])] = r
    return [recs[k] for k in sorted(recs, key=lambda s: (recs[s].get("index", 0), s))]


def run_trajectories(jsonl_path, mask_id=None, npz_dir=None):
    """(row, trajectory) of every prompt of a run file whose npz exists; ``npz_dir`` overrides the
    directory of relative npz paths (decode.write_log stores the basename next to the jsonl by default)."""
    out = []
    for row in load_run(jsonl_path):
        path = row.get("npz")
        if not path:
            continue
        if npz_dir is not None:
            path = os.path.join(npz_dir, os.path.basename(path))
        if not os.path.exists(path):
            continue
        out.append((row, load_trajectory(path, row=row, mask_id=mask_id)))
    return out


def eligible_units(traj):
    """(steps, idx) of every eligible (t, i), step-major, i ascending inside a step."""
    steps, idx = [], []
    for t in range(traj["masked"].shape[0]):
        ii = np.flatnonzero(eligible(traj["masked"][t], traj["stop_position"][t], traj["block_end"][t]))
        steps.append(np.full(len(ii), t, dtype=np.int64))
        idx.append(ii.astype(np.int64))
    if not steps:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    return np.concatenate(steps), np.concatenate(idx)


def trajectory_features(traj, vocab_class, use_hidden=False, use_attn=False):
    """Features of every eligible unit of a trajectory: (steps [n], idx [n], X [n, d]) aligned with
    eligible_units(traj)."""
    T, L = traj["masked"].shape
    steps, idxs, Xs = [], [], []
    for t in range(T):
        idx, X = state_features(
            traj["masked"][t], traj["x0"][t], traj["conf"][t], traj["entropy"][t], traj["margin"][t], t, L,
            traj["stop_position"][t], traj["block_end"][t], vocab_class,
            hidden64=traj["hidden64"][t] if "hidden64" in traj else None,
            attn=traj["attn"][t] if "attn" in traj else None, use_hidden=use_hidden, use_attn=use_attn)
        steps.append(np.full(len(idx), t, dtype=np.int64))
        idxs.append(idx)
        Xs.append(X)
    d = feature_dim(use_hidden, use_attn)
    if not steps:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros((0, d), dtype=np.float32)
    return np.concatenate(steps), np.concatenate(idxs), np.concatenate(Xs, axis=0)
