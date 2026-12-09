# vispec/dvlm — core API (decode loop, policies, model, tiny stand-in)

Written 2026-12-07 by the CORE agent for the other agents (oracle.py, census.py, features.py, labels.py,
train_clf.py, metrics.py, run.py, killtest.py, report.py). Source of truth: the module docstrings; this
file explains the objects they share. Python: `vispec_data/dvlm/venv/bin/python`, CPU tests with
`CUDA_VISIBLE_DEVICES=""`.

```
vispec/dvlm/decode.py    ForwardModel, PromptInputs, StepState, Decision, CommitPolicy, Decoder, decode,
                         ReplayPolicy, replay, LogConfig, projection_matrix, write_log, read_jsonl, num_transfer_tokens
vispec/dvlm/policies.py  SequentialPolicy (B0), TopKPolicy, ThresholdPolicy, FactorPolicy, SchedulePolicy,
                         EBSamplerPolicy, MarginPolicy, L2RPrefixPolicy, AntiPolicy, RandomKPolicy,
                         ClassifierPolicy, at_least_one, factor_rule, POLICIES, make_policy
vispec/dvlm/model.py     LLaDAV, SETS, load_prompt_set, user_text, question_text, group_of, prompt_meta, paths/ids
tests/dvlm/tiny.py       TinyDLLM, tiny_model, TinyPrompts (CPU stand-in)
tests/dvlm/common.py     run_tests, limit_threads, tmp_dir, REPO_ROOT
```

## 1. Coordinates and vocabulary

* `P` = number of prompt embeddings (text tokens with the image expanded), `L` = generation window
  (`SETS[name].window`: coco 128, sqa 96, docvqa 32, textvqa 32), `T = P + L + suffix_len`.
* **Everything a policy sees is in window coordinates** `0..L-1` (absolute position = `P + i`).
* `mask_id` = 126336 (tiny: 63). Forbidden ids (126081, 126080, 126346, 126347; tiny: 60, 61) are set to `-inf`
  at masked positions (hook :304-310), so the float64 softmax of `x0_p` uses the hook's normaliser (:399). The
  mask id itself is excluded from the **argmax only**, at masked positions (our addition so that every step
  commits a real token, D1; it stays in the normaliser — review defect 7, 2026-12-07);
  `Decoder(forbid_mask_token=False)` reproduces the hook literally.
* Stop: `stop_sequences = [[126348]]` (`<|eot_id|>`, from `tokenizer.encode`, as the hook); tiny: `[[62]]`.
  `stop_position` (window-relative) is the start of the earliest stop sequence found so far; positions
  `>= stop_position` are never committed again; the output is `window[:stop_position]` (+ suffix).
* NFE = number of forwards = number of `StepState`s = `len(result.records)`.

## 2. The Forward interface (`decode.ForwardModel`)

```
model.mask_id, model.forbidden_ids, model.hidden_size            (+ device, dtype)
model.embed(ids: long [1, n]) -> [1, n, D]
model.forward(x_embeds [1, T, D], cache=None) -> (logits float32 [1, T, V], hidden [1, T, H])
      cache None   plain full forward (exact mode)
      cache []     full forward that fills the list with one (K, V) per layer (cached mode, refresh step)
      cache filled incremental forward over x_embeds[:, block_start:] only (keys/values of the prefix in front,
                   positions offset by the cached length)   — the Fast-dLLM hook semantics, :92-115, :287-301
model.slice_cache(cache, block_start) -> cache restricted to positions < block_start   (:476-481)
model.sync()  (optional; CUDA synchronize for forward timing)
```
`hidden` is the last-layer state after the final norm (`outputs[0]` in the hook, :301). The real model
(`model.LLaDAV`) runs `self.model.model(inputs_embeds=..., fast_dllm_cache=cache)` under autocast (default
**fp16** = the released loops' numerics, IMPLEMENTATION_NOTES S7 / PREREG section 12 entry 1;
`autocast_dtype="bfloat16"` for the D6 sensitivity repeat r8_bf16) with the hook's attention registered in both
modes; weights bf16.

## 3. `PromptInputs`

```
PromptInputs(prompt_embeds [1, P, D], sample_id: str, meta: dict, suffix_ids: list[int] | None)
```
`LLaDAV.build_prompt(set_name, prompt_set, i)` returns one (meta: set, family, sample_id, index, group,
window, question, image_size, image_file, prompt_text, n_text_tokens, n_prompt_embeds, n_image_tokens,
tiles, stop_sequences). Build once per prompt and reuse it across arms (the image encoding is the cost).
`TinyPrompts(n, seed).prompt(i)` returns one for the tiny model.

## 4. `StepState` (what `policy.select` receives)

| field | type | meaning |
|---|---|---|
| `step` | int | i in the hook: step index inside the current block (0 at every block start) |
| `nfe` | int | forwards done before this one (global step index; the `s{nfe}_*` npz keys) |
| `L`, `prompt_len` | int | window length, P |
| `block_index`, `block_start`, `block_end` | int | current block (window-relative); one block of L in every PREREG setting |
| `stop_position` | int | window-relative; `L` (block end) when no stop found |
| `found_stop` | bool | a stop sequence has been committed |
| `refresh` | bool | this step was a full forward (always in exact mode) |
| `mode` | str | "exact" / "cached" |
| `block_initial_masked` | int | masked count of the block at its first step (schedule rule) |
| `x` | long [L] | current window tokens (mask_id at masked positions) |
| `mask` | bool [L] | masked positions (the hook's `mask_index` on the window) |
| `eligible` | bool [L] | **M**: masked & `< stop_position` & inside the block & covered by the forward |
| `covered` | bool [L] | positions the forward produced logits for (all, except positions before `block_start` on incremental steps) |
| `x0` | long [L] | argmax token at masked positions, `x` elsewhere (hook :416) |
| `x0_p` | float64 [L] | probability of `x0` (float64 softmax, :399-400); `-inf` outside M |
| `conf` | float64 [L] | `where(mask, x0_p, -inf)` (:417) = **c_i**; `-inf` outside M. What every rule reads |
| `entropy` | float32 [L] | entropy (nats) of the softmax at covered positions, 0 elsewhere |
| `margin` | float32 [L] | p(x0) minus the runner-up probability other than the mask id (masked positions), at covered positions |
| `logits` | float32 [L, V] | window logits after the forbidden-id masking (mask id not masked; 0 rows where not covered) |
| `hidden` | [L, H] | last-layer hidden state (model dtype; 0 rows where not covered) |
| `hidden_proj` | float32 [L, 64] | `hidden @ projection_matrix(H, 64, seed 0)` |
| `mask_id`, `sample_id`, `forward_ms`, `extras` | | bookkeeping |

Helpers: `state.n_masked`, `state.n_eligible`, `state.argmax_eligible()` (= `topk(conf, 1)`, the hook's
at-least-one fallback). Tensors live on the model's device; move to CPU/numpy yourself for features.

## 5. The policy interface

```python
class CommitPolicy:
    name = "policy"
    def reset(self, sample_id=None): ...          # once per prompt, before the first select (seed RNGs here)
    def select(self, state: StepState): ...       # -> bool[L] (torch / numpy / list)  or  Decision
    def config(self) -> dict: ...                 # written into the jsonl line ("policy")
Decision(select: bool[L], tokens: long[L] | None)  # tokens overrides x0 at selected positions (forced commit)
```
The decoder enforces the guarantees after `select`: positions outside `eligible` are dropped (counted in
`n_dropped`); an empty set becomes `{argmax_eligible}` (`forced_min_one`); selected positions receive
`tokens[i]` if given, else `x0[i]`; positions where `tokens[i] != x0[i]` are logged as `written`
(the oracle's forced commits). Every rule in policies.py applies the same argmax fallback itself, so a
rule's own output is already the PREREG set.

Oracles (O1, O1+, O4) are policies/drivers over the same state: O1's forced commit is
`Decision(select=onehot(i*), tokens=y_star_window)`; O1+'s beam uses `Decoder.clone()` (exact mode) to
evaluate children: `child = dec.clone(); child.step(decision)`; `child.state` is the next state (or None
when finished), `child.nfe` the forwards so far, `child.result()` after it finishes.

## 6. Driving a prompt

```python
from vispec.dvlm import decode as D, policies as P
res = D.decode(model, prompt, P.FactorPolicy(1.0), gen_length=L, mode="exact",            # or mode="cached", refresh_interval=32
               stop_sequences=model.stop_sequences, log=D.LogConfig(), seed=0, sync=model.sync)
# step by step
dec = D.Decoder(model, prompt, L, mode="exact", stop_sequences=...); st = dec.start()
while st is not None: st = dec.step(policy.select(st))
res = dec.result(policy)
```
`DecodeResult`: `output_ids` (window up to the stop, + suffix), `nfe`, `found_stop`, `stop_position`,
`records` (per step), `arrays` (npz), `n_forced_min_one`, `n_written`, `n_dropped`, `elapsed_s`,
`forward_s`, `meta` (prompt meta), `policy` (config), `window_final` (all L tokens, mask_id where never
committed), `commit_sets()`, `to_json()`. y* of a prompt = `decode(..., SequentialPolicy()).output_ids`
in exact mode; `window_final` of that run is the y* window for oracles (positions `>= stop_position`
are mask_id).

Replay (G0(b)): `D.replay(model, prompt, records, L, tokens="written", **kw)`: the logged commit sets are
replayed; logged tokens are written only at the positions the log marks `written` (forced commits), every
other position gets the model's current argmax, so `output_ids == logged output` iff the model reproduces
the argmaxes; `res.policy["mismatches"]` counts disagreements. `tokens="all"` reconstructs byte-exactly,
`tokens="none"` replays positions only. A replay that still has masked positions before its stop when the log
ends (it diverged, e.g. no EOS where the log had one) stops there with `res.policy["ran_out"] = True` and a
partial output that differs from the logged one (review defect 6; it used to raise).

## 7. Log format

`decode.write_log(result, jsonl_path, npz_dir, extra={"set":..., "arm":..., "shard":...})` appends one
JSON line and writes `<npz_dir>/<sample_id>.npz`.

jsonl line = `result.to_json()` + extra:
```
sample_id, nfe, output_ids, n_output, found_stop, stop_position, L, prompt_len, mode, refresh_interval,
block_length, n_forced_min_one, n_written, n_dropped, elapsed_s, forward_s, window_full, meta{...},
policy{name, ...}, window_final[L], npz (file name), steps: [per-step record]
per-step record: step, nfe, block, refresh, n_masked, n_eligible, commit [positions], commit_tokens,
  commit_conf (float64 c_i of each commit), written [positions whose token != x0], forced_min_one,
  n_dropped, max_conf, mean_conf (over M), found_stop_before, stop_position_before, found_stop,
  stop_position (after the step), forward_ms
```
npz (per prompt; `t` = the record's `nfe`, arrays over the **masked** positions `s{t}_pos` (int16), in
ascending order):
```
s{t}_pos int16 [n]      s{t}_x0 int32 [n]      s{t}_x0_p float32 [n]   (-inf after the stop / past the block)
s{t}_entropy f32 [n]    s{t}_margin f32 [n]    s{t}_hproj float32 [n, 64]
fullh{t}_pos int16 [n], fullh{t}_hidden float32 [n, H]   for 8 reservoir-sampled steps per prompt
                                                           (seeded by (seed, sample_id); min(8, NFE) steps)
```
The projection matrix is `decode.projection_matrix(H, 64, seed=0)` (Gaussian / sqrt(64)); the same for
every arm, so projections are comparable across runs.

## 8. The rules (policies.py) in PREREG terms

| id | class | set |
|---|---|---|
| B0 | `SequentialPolicy()` | argmax c_i |
| B1 | `TopKPolicy(k)` | k largest c_i (all of M when smaller) |
| B2 | `ThresholdPolicy(tau)` | {c_i >= tau}, at least one (Fast-dLLM Alg. 1) |
| B2' | `FactorPolicy(f)` | the released (n+1) rule, transcription of fast_dllm_hook.py:427-445 (counts all masked positions; keeps the "+1 at index 0 / last index" quirk) |
| schedule | `SchedulePolicy(steps)` | the hook with threshold=None / plain loop (uniform per-block schedule) |
| B3 | `EBSamplerPolicy(gamma)` | entropy-ascending prefix with sum H - max H <= gamma |
| B5 | `MarginPolicy(m)` | {top1 - top2 >= m} |
| B6 | `L2RPrefixPolicy(tau)` | M left to right, longest prefix with c_i >= tau |
| control | `AntiPolicy(k=4)`, `RandomKPolicy(k=2, seed=0)` | least confident k; k uniform (RNG seeded per prompt in reset) |
| 4.4 | `ClassifierPolicy(score_fn, theta, fallback="conf")` | {p_clf >= theta}; `score_fn(state) -> float[L]` |

## 9. model.py (real LLaDA-V)

```python
from vispec.dvlm import model as M
ps = M.load_prompt_set("coco_caption")           # vispec.motivation.data.PromptSet, absolute data root
llm = M.LLaDAV(device="cuda:0")                  # offline load from raw/, hook attention registered, bf16 weights, fp16 autocast
prompt = llm.build_prompt("coco_caption", ps, i) # PromptInputs (image encoded once)
res = D.decode(llm, prompt, P.SequentialPolicy(), M.SETS["coco_caption"].window, stop_sequences=llm.stop_sequences, sync=llm.sync)
text = llm.decode_text(res.output_ids)
```
Prompt wording (section 3.2): `"<image>\n" + user_text` with user_text = `CAPTION_INSTRUCTION` (coco),
`scienceqa_user_text(problem)` via `PromptSet.examples(i)` (sqa), `question + "\nAnswer the question using a
single word or phrase. /no_think"` (docvqa, textvqa); chat wrapping `conv_templates["llava_llada"]` with
`conv.tokenizer = tokenizer` (offline fix S2). Groups: `M.group_of(set, ps, i)` (coco `cocoid`, docvqa
`docId`, sqa `image_sha256`, textvqa `image_id`). The real path is untested here (no GPU in this workflow).

## 10. Tiny-model recipe (tests)

```python
from tests.dvlm import common, tiny
common.limit_threads(1)
model = tiny.tiny_model()                 # TinyDLLM seed 1: 2 layers, d 32, vocab 64, mask 63, eos 62, forbidden (60, 61)
prompts = tiny.TinyPrompts(n=8, seed=0, model=model)   # prompt(i) -> PromptInputs (10 text ids + 6 "image" vectors)
res = D.decode(model, prompts.prompt(0), P.SequentialPolicy(), gen_length=24, stop_sequences=prompts.stop_sequences)
```
With L = 24: B0 takes 24 steps (2 of 8 prompts stop early at an EOS), factor f = 1 ~15 steps, threshold 0.5
1-24 steps; cached mode with `refresh_interval=4` differs from exact on most prompts (the stale-cache
effect), refresh 1 is bitwise equal to exact. `prompts.prompt(i, suffix_ids=[7, 8])` exercises the suffix.
Tests: `tests/dvlm/test_decode_loop.py`, `test_policies.py`, `test_proctitle.py` (plain scripts, PASS/FAIL
lines, `common.run_tests`). Test scripts set the process title inside their `__main__` guard only.
