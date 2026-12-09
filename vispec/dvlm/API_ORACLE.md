# API_ORACLE.md — decode-loop contract used by the ORACLE modules (oracle.py, census.py)

Written by the ORACLE agent (2026-12-07) because `vispec/dvlm/API.md` (CORE) did not exist when
`oracle.py` and `census.py` were written. Everything below is model-agnostic; the real model enters only
through a *window forward* closure built from CORE's `model.py`. Trajectories are emitted in the
ANALYSIS npz format (`API_ANALYSIS.md` §1) so `features.py` / `labels.py` read oracle arms unchanged.
Reconciled with CORE's `decode.py` (StepState / Decision / CommitPolicy) on 2026-12-07: the oracle
policies are duck-typed over `oracle.State` and `decode.StepState` (`mask` or `masked`; `p_ystar` or
`logits`), return `decode.Decision(select, tokens)` for a hindsight write, and implement
`reset(sample_id)` / `config()`, so `decode.decode(model, prompt, O1Policy(...))` and `oracle.run_o1`
produce the same trajectory (test `oracle.o1_through_core_decode`).

## 1. Window forward (what the oracles need from the model)

```
fwd(x: LongTensor[L]) -> (logits: FloatTensor[L, V] float32, hidden: FloatTensor[L, D] | None)
```
`x` = the generation window (window-relative; `mask_id` at masked positions). The prompt + image
embeddings are bound inside the closure; `logits` / `hidden` are the window slice of the full forward.
`oracle.WindowForward(embed_fn, forward_fn, prompt_embeds, mask_id)` builds it from any model that
offers `embed_tokens(ids [1, n]) -> [1, n, D]` and `forward(inputs_embeds [1, n, D]) -> (logits, hidden)`
(the PREREG §10 interface of `model.py` and of the tiny stand-in). Exact mode only (full forward per
call); the cached mode is CORE's and is never used by an oracle (PREREG §2.3).

## 2. Policy protocol (identical to PREREG §2.4 `policy.select(state) -> bool[L]`)

`oracle.State` (one forward, window-relative, CPU or GPU tensors):

| field | type | meaning |
|---|---|---|
| `step` | int | 0-based step index; forwards so far = step + 1 |
| `L`, `V` | int | window length, vocabulary size |
| `x` | long [L] | window before this step's commit (`mask_id` where masked) |
| `masked` | bool [L] | `x == mask_id` |
| `stop_position` | int | first committed `eos_id` in the window, else L (hook :336-348) |
| `block_end` | int | L (block_length = gen_length in every registered setting) |
| `eligible` | bool [L] | `masked & (pos < stop_position) & (pos < block_end)` = M_t of PREREG §4 |
| `x0` | long [L] | argmax token (hook :396); equals `x` where not masked (hook :416) |
| `conf` | float64 [L] | x0_p = softmax(float64)[x0] (hook :399-400); -inf where not eligible (hook :417) |
| `entropy`, `margin` | float64 [L] | softmax entropy (nats) and top-1 minus top-2 probability; NaN where not masked |
| `p_ystar` | float64 [L] or None | probability of y*[i] at i; NaN where y*[i] is the mask id or i not masked; present iff y* was given |
| `hidden` | tensor [L, D] or None | last hidden state (window slice) |
| `logits` | float32 [L, V] or None | kept only with `keep_logits=True` |

Rules a policy must respect, and what the loop guarantees (hook :407-414, :431):
- `select(state)` returns bool [L]; the loop intersects it with `eligible`; if the result is empty the
  loop commits the single eligible position with the largest `conf` ("at least one", hook :432).
- The loop writes `x[i] = state.x0[i]` for every selected i. A hindsight policy performs its only write
  by returning `decode.Decision(select=bool[L], tokens=long[L])` (O1's forced commit, PREREG §4.3): the
  loop writes `tokens[i]` at the selected positions and records `forced = select & (tokens != x0)`;
  the step record keeps `x0` = argmax and `written` = the committed tokens.
- `policy.reset(sample_id=None)` is called before a trajectory; `policy.name` / `config()` as in
  `decode.CommitPolicy`.
- `make_state` forbids the model's forbidden ids at masked positions (the softmax normaliser is the hook's) and
  excludes the mask id from the argmax only, at masked positions (as `decode.Decoder` does; IMPLEMENTATION_NOTES
  MASK-1 as amended by FIX-7, review defect 7). `WindowForward` returns copies of the window slices (FIX-9);
  `run_o4` stops at the first repeated window with unchanged results (`.forwards`, `.cycle_at`; FIX-5).

`oracle.decode_window(fwd, policy, L, mask_id, eos_id, ystar=None, ...) -> Trace` is the reference
exact-mode loop over this protocol (termination, at-least-one, stop-position exclusion, replay). CORE's
`decode.py` is expected to be behaviourally identical on the window; `tests/dvlm/test_oracle.py` checks
the loop invariants on the tiny model, and `Trace.replay` checks G0(b) (replaying logged commit sets
reproduces the output).

## 3. Trace (one prompt, one arm) and the npz mapping

`Trace.steps[t]` = `StepRecord(step, x, masked, eligible, stop_position, block_end, x0, conf, entropy,
margin, p_ystar, commit, forced, written, step_time)`; `Trace.tokens` = final window (mask id where never
committed), `Trace.nfe` = len(steps), `Trace.forced_commits`, `Trace.eos_committed`, `Trace.n_tokens`
(committed tokens up to and including eos, PREREG §4.1), `Trace.to_npz() -> dict` with exactly the keys
of `API_ANALYSIS.md` §1 (`masked, commit, x0, conf, entropy, margin, p_ystar, stop_position, block_end,
refresh, step_time, forced, tokens`; `hidden64` when a projection was supplied), `Trace.output_ids()`
(tokens up to and including eos, or the whole window when no eos).

## 4. y* convention (PREREG §3.3, §4.3)

`ystar` = the B0 *output* as a window: `oracle.reference_window(b0.tokens, mask_id, eos_id)` = the B0
final window with every position after the first eos reset to the mask id (B0 may have committed tokens
there before the eos appeared; the hook truncates them from the output, :355-365; IMPLEMENTATION_NOTES
Y*-1). The *support* = `oracle.support(ystar, mask_id, eos_id=None) -> bool[L]` = positions with a real
y* token up to and including the first eos (= `[0, n_tokens)`). A position outside the support is never
"safe", never a forced-commit target, and never committed by O4 (its stop position is y*'s eos, known in
hindsight).

## 5. Oracle entry points (all exact mode; every forward is one `fwd` call)

- `SequentialB0()` — PREREG §4.1 reference policy (argmax conf, one token per step; CORE's `policies.B0`
  must equal it; used here to build y* on the tiny model and to continue census runs).
- `O1Policy(ystar, mask_id, eos_id=None)` + `run_o1(fwd, ystar, L, mask_id, eos_id)` — §4.3 O1; counts
  forced commits (`Trace.forced_commits`); also a `CommitPolicy` for `decode.decode`.
- `run_o1plus(fwd, ystar, L, mask_id, eos_id, beam=3)` — §4.3 replanning beam; returns `O1PlusResult`
  (`nfe`, `trace` of the winning chain, `nfe_greedy`, `forwards_total`, `beam_sizes`).
- `o3_min_nfe(members)`, `o3_table(per_prompt_members)`, `o3_matched(rows, frac)` — §4.3 O3 / O3-matched
  (offline; input = per-prompt lists of `{"arm", "nfe", "harmless"}`).
- `run_o4(fwd, ystar, L, mask_id, eos_id, variant="all"|"c", c=8, cap=None, timing=None)` — §4.5; `timing`
  in `O4_TIMINGS = ("before_forward", "same_forward", "after_next_forward")`, default per variant
  `O4_DEFAULT_TIMING = {"all": "same_forward", "c": "after_next_forward"}` (IMPLEMENTATION_NOTES O4-1);
  returns `O4Result` (`variant`, `timing`, `nfe`, `converged`, `remask_events`, `safe_sizes`, `wrong_sizes`,
  `tokens`, `steps`, `cap`), and `context_value(o4_result, o1_trace)` for the "context value of a wrong
  token" readout.
- `census.py` (§5.3): `strata`, `choose_step`, `CensusPolicy`, `run_intervention`, `run_census_prompt`,
  `compounding`, `horizon_pairs`, `horizon_slope`, `summarize`, `RUNS = ("early", "mid", "late", "both",
  "placebo")` (IMPLEMENTATION_NOTES CENSUS-1).

## 6. How run.py should call the oracle arms (GPU, exact mode)

```
fwd = oracle.window_forward(model, prompt)                 # model.py ForwardModel + PromptInputs
ystar = oracle.reference_window(torch.tensor(b0_row["window_final"]), model.mask_id, eos_id)
o1 = oracle.run_o1(fwd, ystar, L, model.mask_id, eos_id, forbidden_ids=model.forbidden_ids, hidden_proj=proj)
     # or decode.decode(model, prompt, oracle.O1Policy(ystar, model.mask_id, eos_id), L, ...) for CORE's logging
o1p = oracle.run_o1plus(fwd, ystar, L, model.mask_id, eos_id, beam=3, forbidden_ids=model.forbidden_ids)
o4 = oracle.run_o4(fwd, ystar, L, model.mask_id, eos_id, variant="all" | "c", forbidden_ids=model.forbidden_ids)
cen = census.run_census_prompt(fwd, b0_trace, ystar, model.mask_id, eos_id, seed=index, forbidden_ids=...)
np.savez_compressed(path, **o1.to_npz())                  # API_ANALYSIS.md §1 keys; o1p.trace.to_npz() likewise
```
`b0_trace` for the census is `oracle.decode_window(fwd, oracle.SequentialB0(), ...)` (or a Trace rebuilt
from CORE's B0 log); `eos_id` = the `<|eot_id|>` id (single-token stop sequence; multi-token stop
sequences are not supported by the oracle loop).
