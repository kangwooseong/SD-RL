# API_ANALYSIS.md — log-format contract used by the ANALYSIS modules

Written by the ANALYSIS agent (2026-12-07) because `vispec/dvlm/API.md` did not exist when the analysis
modules (`metrics.py`, `features.py`, `labels.py`, `train_clf.py`) were written. CORE's `decode.py`
should write trajectories in this format (or `API.md` should state the mapping); the single reader is
`features.load_trajectory(npz_path)` / `features.load_run(jsonl_path)`, so a rename costs one function.

## 1. Trajectory of one prompt under one arm (`.npz`, written by `decode.py`)

`T` = number of steps = NFE (every step is one forward in exact mode), `L` = window length
(128 coco, 96 sqa, 32 docvqa/textvqa). All position indices are **window-relative** (0 = first
generated position). Arrays (numpy, `np.savez_compressed`):

| key | dtype/shape | meaning |
|---|---|---|
| `masked` | bool [T, L] | mask map at the start of step t (before its commit) |
| `commit` | bool [T, L] | commit set S_t (subset of `masked[t]`, before `stop_position[t]` and `block_end[t]`) |
| `x0` | int32 [T, L] | argmax token at every position at step t (equal to the committed token where not masked) |
| `conf` | float32 [T, L] | x0_p = softmax(float64)[x0] at masked positions; NaN elsewhere |
| `entropy` | float32 [T, L] | entropy (nats) of the softmax at masked positions; NaN elsewhere |
| `margin` | float32 [T, L] | top-1 minus top-2 probability at masked positions; NaN elsewhere |
| `hidden64` | float32 [T, L, 64] | fixed-seed random projection of the last hidden state at masked positions; 0 elsewhere (optional: absent when not logged) |
| `p_ystar` | float32 [T, L] | probability of y*[i] at position i at step t (softmax, float64 -> float32) at masked positions; NaN elsewhere. Written by every arm that runs after B0 (y* known). **Required by the DAgger relabel (§4.4 forced commit = argmax p_i(y*[i]))**; optional otherwise |
| `attn` | float32 [T, L] | token-to-image attention mass at masked positions (optional, "+attn") |
| `stop_position` | int32 [T] | window-relative stop position at the start of step t; L when no `<\|eot_id\|>` has been committed yet |
| `block_end` | int32 [T] | window-relative block end at step t (L when block_length = gen_length) |
| `refresh` | bool [T] | full-forward (refresh) step flag; all True in exact mode |
| `step_time` | float32 [T] | forward wall time (s) |
| `forced` | bool [T, L] | oracle arms only: positions written by a forced hindsight commit at step t (optional) |
| `tokens` | int32 [L] | final window token ids; mask id (126336; 63 on the tiny model) where never committed |

Conventions: `M_t` ("masked positions before the stop position", PREREG §4) =
`masked[t] & (arange(L) < stop_position[t]) & (arange(L) < block_end[t])`. `commit[t]` is a subset of `M_t`
(forced commits included). The eligible units for features and labels are the (t, i) with `i in M_t`.

## 2. Run file (`.jsonl`, one line per prompt, per (set, arm, shard); written by `decode.py`)

```
{"set": "coco_caption", "arm": "b0", "mode": "exact", "sample_id": "12797", "index": 0,
 "group": "cocoid:348669", "L": 128, "nfe": 117, "n_tokens": 96, "eos_committed": true,
 "output_ids": [...], "output_text": "...", "npz": "<path relative to the jsonl's directory or absolute>",
 "forced_commits": 0, "wall_s": 83.1, "meta": {...PromptSet.meta(i) plus "choices" for sqa...}}
```
`n_tokens` = committed tokens up to and including `<|eot_id|>` (= NFE_B0 for B0, §4.1); `eos_committed`
False = window full. `group` follows PREREG §3.1 (`metrics.group_key(set_name, meta)`:
coco `cocoid`, docvqa `docId`, sqa `image_sha256`, textvqa `image_id`). Arm names used by the analysis
CLI defaults: `b0`, `o1`, `o1plus`, `clf_r0` (DAgger round-0 deployment), `clf_r1`.

## 3. y* (`metrics.py`, `labels.py`)

`ystar` = the `tokens` array of the B0 trajectory of the same prompt (int32 [L], mask id where never
committed). A position whose y* token is the mask id is never "safe" and never a forced-commit target.

## 3b. Reconciliation with CORE's API.md section 7 (decode.py log layout), 2026-12-07

`features.load_trajectory(npz, row=row, mask_id=...)` / `features.run_trajectories(jsonl, mask_id)` accept
decode.py's per-step layout directly (`s{t}_pos / s{t}_x0 / s{t}_x0_p / s{t}_entropy / s{t}_margin /
s{t}_hproj` + the jsonl `steps` records): `from_decode_log` replays the window from the commit records,
so no change to decode.py is needed for B0, rules, controls and classifier deployments. Oracle arms are
written by `oracle.Trace.to_npz()` in the section-1 layout. Conventions when reading CORE rows:
`ystar` = `window_final` of the B0 row (= `tokens` of its trajectory); `n_tokens` = `n_output + found_stop`
(output_ids exclude the eos token at stop_position; PREREG §4.1 counts it); `window_full` = row field;
group = `meta["group"]`.

**Gap:** decode.py does not log `p_ystar`. `labels.dagger_relabel` needs p_i(y*[i]) only on visited states
whose safe set is empty (the forced commit, §4.4). Two ways to close it in run.py for the classifier
deployment arms (`clf_r0`, `clf_r1`): (a) wrap the policy so that each `select(state)` also computes
`labels.p_ystar_from_logits(state.logits, ystar, state.mask, mask_id)` and the decoder stores it as
`s{t}_p_ystar [n]` (masked positions, ascending; `from_decode_log` picks it up when present), or (b) call
`labels.o1_select(...)` online with that vector and store the relabel. Optional `s{t}_attn` is read the
same way ("+attn").

## 4. What the analysis modules expose to CORE

- `features.FEATURE_NAMES` (18 scalars) and `features.state_features(masked, x0, conf, entropy, margin,
  step, L, stop_position, block_end, vocab_class, hidden64=None, attn=None) -> (idx [n], X [n, d])`
  for one live state (used by the classifier policy at decode time; `idx` = the positions of M_t).
- `features.vocab_classes(tokenizer, eos_id, vocab_size) -> int8 [V]` (0 other / 1 digit / 2 punct / 3 eos).
- `labels.o1_select(masked, x0, p_ystar, ystar, stop_position, block_end) -> (commit bool [L], forced bool)`:
  the O1 greedy rule on one state (the same function CORE's `oracle.py` may import to stay consistent).
- `train_clf.ClassifierWeights.load(path).predict_proba(X) -> p [n]` and `.theta`; the deployment rule is
  `commit = {i : p_i >= theta}`, at least one (the argmax of p when empty).
- `metrics.score / harmless / non_inferior / group_key / ci / group_bootstrap_indices`.

Weights file (`.npz`): `kind` ("logistic" | "mlp"), `feature_names` (array of str), `mean`, `std`
(standardisation, [d]), `W1` [d, h], `b1` [h], `W2` [h] (or `W1` [d], `b1` [1] for logistic), `theta`
(float, the deployed threshold), `theta_a`, `theta_b`, `theta_0`, `oracle_commits_per_step`, `meta` (JSON string).
