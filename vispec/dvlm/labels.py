"""Labels of the per-(step, masked position) commit classifier (PREREG_draft.md section 4.4) and the
DAgger relabel, from decode logs in the format of vispec/dvlm/API_ANALYSIS.md. Pure numpy; never
imports setproctitle; no model.

  contraction label   positive iff i is in the oracle's commit set at that state (the logged ``commit``
                      of an oracle trajectory: O1+ on the O1+ prompts, O1 elsewhere); forced hindsight
                      commits are in the oracle's commit set and therefore positive (literal reading;
                      ``include_forced=False`` drops those units instead)
  safe label          x0[t, i] == y*[i] (permissive; readout R1 only)
  DAgger relabel      the O1 greedy rule applied to every visited state of a deployed trajectory, using
                      only y* and that state's forward (x0, p_ystar): safe set if non-empty, else the
                      single position inside y*'s support with the largest p_i(y*[i]) (forced; counted).
                      O1 is undefined on a state none of whose masked positions before ITS stop lies
                      inside y*'s support (a deployed trajectory that did not stop where y* stops: every
                      remaining masked position is beyond y*'s EOS, where y* has no token); such states
                      get no label and their units are dropped (keep False; counted) — IMPLEMENTATION_NOTES
                      FIX-1 (review defect 1)
Units are aligned with features.eligible_units(traj): (t, i) with i in M_t, step-major.

Public API
  MASK_ID = 126336 (LLaDA mask id; the tiny model uses 63 -> pass mask_id explicitly)
  safe_set(masked_t, x0_t, ystar, stop_position, block_end, mask_id=MASK_ID) -> bool [L]
  o1_select(masked_t, x0_t, p_ystar_t, ystar, stop_position, block_end, mask_id=MASK_ID)
        -> (commit bool [L], forced bool), or (None, False) when O1 is undefined on the state (no masked
        position before the stop inside y*'s support); the one function CORE's oracle may import for O1
  contraction_labels(traj, include_forced=True) -> (y bool [n], keep bool [n])
  safe_labels(traj, ystar, mask_id=MASK_ID) -> y bool [n]
  dagger_relabel(traj, ystar, mask_id=MASK_ID) -> (y bool [n], keep bool [n], stats dict)
        stats = {"n_states", "n_forced" (states labelled by a forced commit), "n_undefined_states",
        "n_undefined_units"}; keep is False exactly on the units of the undefined states
  oracle_arm_for(sample_id, o1plus_ids) -> "o1plus" if sample_id in o1plus_ids else "o1"
  p_ystar_from_logits(logits [L, V], ystar, masked, mask_id=MASK_ID) -> float64 [L]   p_i(y*[i]) for run.py
  commits_per_step(traj) -> float            mean |S_t| of the logged trajectory
  ystar_of(b0_traj) -> int64 [L]             y* = the B0 trajectory's final window tokens
"""

import numpy as np

from . import features as F

MASK_ID = 126336


def ystar_of(b0_traj):
    """y* of a prompt: the final window tokens of its B0 trajectory (mask id where never committed)."""
    return np.asarray(b0_traj["tokens"], dtype=np.int64)


def safe_set(masked_t, x0_t, ystar, stop_position, block_end, mask_id=MASK_ID):
    """{i in M_t : x0[i] == y*[i]}; a y* mask id (beyond the reference's EOS) is never safe."""
    M = F.eligible(masked_t, stop_position, block_end)
    ystar = np.asarray(ystar, dtype=np.int64)
    return M & (np.asarray(x0_t, dtype=np.int64) == ystar) & (ystar != int(mask_id))


def o1_select(masked_t, x0_t, p_ystar_t, ystar, stop_position, block_end, mask_id=MASK_ID):
    """O1 greedy lossless rule on one state (section 4.3): commit the safe set; when it is empty, the
    single masked position (before the stop) inside y*'s support with the largest p_i(y*[i]) (ties: the
    lowest index), flagged forced. Returns (None, False) when O1 is undefined on the state: no masked
    position before the stop lies inside y*'s support (y* is the mask id there: positions after y*'s EOS,
    reached only by a deployed trajectory that did not stop where y* stops; FIX-1). Needs p_ystar only in
    the forced case; raises ValueError when it is then missing or not finite at every masked support
    position (a logging error), or when the state has no masked position before the stop at all."""
    M = F.eligible(masked_t, stop_position, block_end)
    if not M.any():
        raise ValueError("o1_select on a state without masked positions before the stop")
    safe = safe_set(masked_t, x0_t, ystar, stop_position, block_end, mask_id)
    if safe.any():
        return safe, False
    ystar = np.asarray(ystar, dtype=np.int64)
    in_support = M & (ystar != int(mask_id))
    if not in_support.any():
        return None, False  # O1 undefined: every masked position before the stop is beyond y*'s EOS
    if p_ystar_t is None:
        raise ValueError("no safe position: the forced commit needs p_ystar (probability of y*[i])")
    p = np.asarray(p_ystar_t, dtype=np.float64)
    cand = np.where(in_support & np.isfinite(p), p, -np.inf)
    if not np.isfinite(cand).any():
        raise ValueError("no safe position and no finite p_ystar among the masked positions inside y*'s support")
    commit = np.zeros(len(M), dtype=bool)
    commit[int(np.argmax(cand))] = True
    return commit, True


def contraction_labels(traj, include_forced=True):
    """Contraction labels of an oracle trajectory: y[(t, i)] = commit[t, i]. ``keep`` marks the units to
    train on (all, or all but the forced commits when include_forced=False and ``forced`` was logged)."""
    steps, idx = F.eligible_units(traj)
    y = traj["commit"][steps, idx].astype(bool)
    keep = np.ones(len(y), dtype=bool)
    if not include_forced and "forced" in traj:
        keep &= ~traj["forced"][steps, idx].astype(bool)
    return y, keep


def safe_labels(traj, ystar, mask_id=MASK_ID):
    """Permissive safe labels: x0[t, i] == y*[i] (never for a y* mask id)."""
    steps, idx = F.eligible_units(traj)
    ystar = np.asarray(ystar, dtype=np.int64)
    return (traj["x0"][steps, idx] == ystar[idx]) & (ystar[idx] != int(mask_id))


def dagger_relabel(traj, ystar, mask_id=MASK_ID):
    """O1 labels on every visited state of a deployed trajectory (section 4.4 DAgger): uses only y* and
    the state's own forward (masked, x0, p_ystar, stop_position, block_end) — never the logged commits.
    Returns (y [n], keep [n], stats): keep is False on the units of the states where O1 is undefined
    (o1_select -> None; their y is False and must not be trained on); stats = {"n_states",
    "n_forced" (states labelled by a forced commit), "n_undefined_states", "n_undefined_units"}."""
    steps, idx = F.eligible_units(traj)
    y = np.zeros(len(steps), dtype=bool)
    keep = np.ones(len(steps), dtype=bool)
    stats = {"n_states": 0, "n_forced": 0, "n_undefined_states": 0, "n_undefined_units": 0}
    T = traj["masked"].shape[0]
    p_all = traj.get("p_ystar")
    for t in range(T):
        sel = steps == t
        if not sel.any():
            continue
        stats["n_states"] += 1
        commit, forced = o1_select(traj["masked"][t], traj["x0"][t], None if p_all is None else p_all[t], ystar,
                                   traj["stop_position"][t], traj["block_end"][t], mask_id)
        if commit is None:
            keep[sel] = False
            stats["n_undefined_states"] += 1
            stats["n_undefined_units"] += int(sel.sum())
            continue
        y[sel] = commit[idx[sel]]
        stats["n_forced"] += int(forced)
    return y, keep, stats


def oracle_arm_for(sample_id, o1plus_ids):
    """Which oracle labels a prompt: O1+ on the O1+ prompts, O1 elsewhere (section 4.4)."""
    return "o1plus" if str(sample_id) in {str(s) for s in o1plus_ids} else "o1"


def p_ystar_from_logits(logits, ystar, masked, mask_id=MASK_ID):
    """p_i(y*[i]) from one forward's window logits ([L, V], numpy or torch): float64 softmax at masked
    positions whose y* token is real; NaN elsewhere. For run.py to log ``s{t}_p_ystar`` on deployed
    (classifier) trajectories so that dagger_relabel has what the forced commit needs."""
    lg = logits.detach().cpu().numpy() if hasattr(logits, "detach") else np.asarray(logits)
    lg = lg.astype(np.float64)
    ystar = np.asarray(ystar, dtype=np.int64)
    masked = np.asarray(masked, dtype=bool)
    L = lg.shape[0]
    out = np.full(L, np.nan, dtype=np.float64)
    sel = masked & (ystar != int(mask_id))
    if sel.any():
        rows = lg[sel]
        rows = rows - rows.max(axis=1, keepdims=True)
        z = np.exp(rows)
        out[sel] = z[np.arange(len(rows)), ystar[sel]] / z.sum(axis=1)
    return out


def commits_per_step(traj):
    """Mean committed positions per step of a logged trajectory (the oracle's target for theta_0)."""
    c = traj["commit"].sum(axis=1)
    return float(c.mean()) if len(c) else 0.0
