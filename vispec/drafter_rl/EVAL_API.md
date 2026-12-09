# `vispec.drafter_rl` EVAL + GATE API: `replay`, `eval_tau`, `eval_live`, `gate`

Written 2026-12-02 (reduced scope of 2026-12-01). Everything was verified on the CPU with the tiny model
(tests T2, T13, T15, T16 in `tests/drafter_rl/`); nothing ran on a GPU. The CORE modules are documented in
`API.md`. Each module's docstring is the authoritative public API; this file is the map.

## 1. Pipeline (stage 4 of PREREG v3 section 8.7)

```
features (stage 0, GPU)      replay.py (GPU, fp16)            eval_tau.py (CPU)                 gate.py (CPU)
B trajectories + h cache  -> <ckpt>/<set>/trace/*.npz   ->  eval_tau.json / eval_tau.md  ->  gate.json / gate.md / g2_decision.json
                             (sequential, dmax 8; or       (tau tables, pairs + bootstrap,    (G0 subset, G1, G2, depth route,
                              --batched for V, dmax 3/8)    mechanism, speed, live, compare)    mechanics check, signature, sensitivity)
eval_live.py (GPU, A0/S4/R2 at 3x30, 5x40) -> <out>/<set>/live.jsonl + summary.json  -> eval_tau --live / gate --live-summary
```

## 2. `replay` (drafter-only deployed replay; trace.py npz format)

| function | notes |
|---|---|
| `sequential_capture(drafter, head, sample, dmax) -> Capture` | `Model.topK_genrate` at every root p = n..N-1 with `TraceRecorder` as the controller (dmax expansions, every candidate kept); first tree from the merged prompt (`prompt_embeds`), later roots one pair at a time (code_map 3.4); fp16 on a GPU, fp32 on the tiny model |
| `batched_capture(drafter, head, sample, dmax, entry_chunk=64) -> Capture` | `unroll.prefix_pass` + `tree.build_trees` (no gradient, T = C+1, `score_dtype` = the drafter's dtype when fp16); the `--batched` default (T2: equal to the sequential replay, max dscore 4.8e-6 on the tiny model) |
| `Capture` | `roots int32 [m]` (= the response tokens), `node_tokens int32 [m, C]`, `node_scores float32 [m, C]`, `node_parent int16 [m, C]` (0 = root, k = candidate k-1), `gv [H]`; C = 8 + 64 dmax |
| `trace_arrays(cap, sample, eos_id, max_new_tokens, top_k, dmax)` | the npz fields of `trace.py` plus one placeholder pending tree (root -1, scores -1e30) so that `n_trees == len(out_tokens) + 1`; `pending`, `n_real_trees` scalars |
| `hygiene(node_scores, node_parent, top_k)` | orphans / exact ties at the final cut / non-finite trees per budget (= `eval_tau.hygiene`) |
| `replay_set(drafter, head, features_dir, out_dir, *, dmax, eos_id, max_new_tokens, builder=None, shard, num_shards, limit, log)` | resume-safe driver: `<out_dir>/trace/<id>.npz` + `index[.iofk].jsonl` rows (sample_id, index, file, n, m, n_img, n_out, n_trees, task, meta, hygiene, seconds) |
| `assert_gpu_free(device)` / `visible_gpu_index` | one visible GPU, no other process, <= 1 GB used (nvidia-smi + `mem_get_info`); a CPU device passes |
| `trajectories_from_traces(trace_dir, out_jsonl)` | `features.py --trajectories` rows (EOS-cut out_tokens, loop_start) from a motivation trace directory (CPU) |
| CLI | `python -m vispec.drafter_rl.replay run --checkpoint <dir|hub> --features <dir> --out-dir <dir> --device cuda:0 [--dmax 8] [--batched] [--shard i --num-shards k] [--a0-identity ...] [--canary-ref ...]`; `traj --trace-dir ... --out ...` |

Rules the replay relies on: the B trajectories are the motivation traces' `out_tokens` (521 tokens), so a cap-limited
rollout (`max_new_tokens + dmax + 1` tokens needed) and an EOS-cut rollout both match live decoding (T2, T13, T15).

## 3. `eval_tau` (CPU, numpy)

| function | notes |
|---|---|
| `root_token_rule(tokens, accepts, eos_id) -> (accepted, cycles, last, zero_cycle_at_eos)` | live tau, v2 section 2.3 (T13: equals `simulate.rollout` exactly on 78 tiny live runs; reproduces A0's registered sweep numbers) |
| `same_cycle_bonus_cut`, `bonus_stop_cut` | the two wrong cuts, kept for T13 only |
| `load_replay_dir(path) -> [Bundle]`, `prompt_stats(bundle, budgets, cost)` | rollouts at every budget: acc, cycles, last-cycle accept, n_out, zero cycle at EOS, pre-loop acc/cycles, simulated decode time, visited positions, stop causes (`walk`: full / miss / beam / cut / end) and near-miss gaps |
| `ClusterBootstrap(n_boot, seed).weights(sample_ids, cluster_of) -> (W, J, kid)` | paired prompt-cluster draws (clusters = image SHA-256 within a set), the same W for every arm; jackknife matrix for BCa |
| `ratio_stats(W, J, ax, cx, ay, cy)` | d = log(tau_x / tau_y): point, percentile LB/UB, BCa, SE, one-sided bootstrap p vs +2 % |
| `compare_replays(dir_a, dir_b, budgets)` | accept agreement per budget on the reachable roots + tau ratio (G0.3 / G0.5) |
| `analyse(cfg) -> result` | keys: `tau[arm][set|_pooled][budget]`, `pairs["X:Y"].per_set/pool/holm` (+ `nolast`), `mechanism["R2:S4@3x30"][set|_pooled]`, `stop_shift[...]`, `speed[arm]` (frontier, V-chosen best budget) + `speed.pairs`, `live[arm][set][budget]` (tau_live, replay/live, tok/s both conventions, same-trajectory counts), `live_pairs`, `compare`, `hygiene`, `accuracy`, `subject`, `clusters`, `prompts`, `warnings` |
| `write_markdown(result, path)`, `jsonable(result)` | |
| CLI | `python -m vispec.drafter_rl.eval_tau --replay A0=<root> ... --live A0=<root> ... --v-replay ARM=<dir> --compare LABEL=<dirA>,<dirB> --out-dir <dir> [--n-boot 10000 --seed 20261130 --eos-id 2]`; `<root>/<set>/trace/*.npz`, `<root>/<set>/live.jsonl|sweep.jsonl` |

Every table carries `INTERVAL_NOTE` ("... one training seed per arm; seed variance not estimated.").

## 4. `eval_live` (GPU entrypoint; CPU-testable driver)

`run_set(model, prompts, set_name, out_dir, args, refs, device=None, guard=True)` decodes every prompt at the budgets
of `args.budget_list` in a per-prompt shuffled order (3 warm-ups, `gen_greedy.decode_spec` = the lossy/run.py exact
call with `return_decode_time`), writes `live.jsonl` rows (`runs[budget]`: tokens_raw, n_out, cycles, accept, wall,
decode, acc_eos_cut, cycles_eos_cut, zero_cycle_at_eos, eos_id; `lossless[budget]`: divergence index and the fp32 top-2
gap of the target at that position against the agreeing references). Guards: `assert_gpu_free`, `wait_until_alone`
(no other GPU process, 1-minute load <= 0.75 x cores), a prompt is redone when another process appears.
`summarise(out_dir, eos_id)` -> `summary.json` (tau_live, tok/s decode and wall as ratios of sums and means of
per-prompt values, losslessness counts with the divergence gaps). References: `load_sweep_baseline`,
`load_target_records`, `reference_for` (a prompt counts only where the references agree).
CLI: `python -m vispec.drafter_rl.eval_live --checkpoint <dir|hub> --out-dir <dir> [--sets ...] [--budgets 3x30,5x40] [--canary-ref ...] [--summarise-only]`
(7x50 is reported only and not in the default budgets since the 2026-12-02 review: add `--budgets 3x30,5x40,7x50` explicitly, about +1.1 GPU-h).
G0.13 is written by `python -m vispec.drafter_rl.g013` (bf16 training trees vs the fp16 deployed trees on the eligible V
roots at A0; one check appended per construction) and read by `gate.py run --g013`.

## 5. `gate` (CPU)

`evaluate(cfg, inputs) -> gate` with `inputs = {eval_tau, selection | x_star/xd_star, mechanics, tests, g06, g013,
live_summaries}`; `write_outputs(gate, out_dir)` writes `gate.json`, `gate.md`, `g2_decision.json`. Rules and the
input schemas are in the module docstring and in `gate_config.draft.json` ("inputs"). Sub-commands: `run`,
`run-tests` (G0.1: runs the required test scripts one at a time, CPU, nice -n 10, writes `tests.json`), `hash`
(freeze hash of section 12.4; `run --code-hash CODE_HASH.txt` refuses a mismatch unless `--allow-hash-mismatch REASON`).

Outcome logic: INCONCLUSIVE (a required G0 check failed or is missing: G0.1, G0.3 or its trace fallback, G0.5, G0.6,
G0.13; G0.8 missing; losslessness failure when live is the endpoint) > GO-candidate (acted on even without headroom)
> NO-HEADROOM (G1 < +2 %) > KILL / GRAY from G2. Endpoints: replay tau unless G0.8 failed at that budget or an arm
failed the hygiene check (then the live pairs of eval_tau; tau^-last is not available for live pairs).

## 6. Tests

| test | what it checks |
|---|---|
| T2 `test_t02_replay.py` | sequential replay == live trace mode (tokens, parents, dscore <= 1e-5); image-compressed prefix; npz -> simulate identical; resume-safe driver; batched plumbing; `batched_capture` == sequential |
| T13 `test_t13_eos.py` | root-token rule == `simulate.rollout` on tiny live runs with EOS as bonus / as accepted draft / from prefill; the same-cycle-bonus cut differs on the bonus case; A0's registered sweep numbers reproduced |
| T15 `test_t15_eval_tau.py` | paired cluster bootstrap on synthetic prompts (cluster draws, pairing, coverage 0.93); `analyse` on tiny replays of 3 drafters x 2 sets; live rows of A0 equal the replay; `eval_live.run_set` / `summarise` on the tiny model with a forced divergence |
| T16 `test_t16_gate.py` | gate dry run: GO-candidate, STRONG-GO, GRAY, KILL (+ KILL-strong), GRAY 'tree PG not effective', NO-HEADROOM, INCONCLUSIVE reasons, G0.3/G0.5/G0.13 fallbacks, G0.8 endpoint switches, hygiene / losslessness routing, tau^-last flags, signature, pair inversion, mechanics bootstrap, code hash, test runner, command line |
