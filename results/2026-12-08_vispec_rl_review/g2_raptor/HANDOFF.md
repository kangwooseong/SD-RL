# G2 handoff: does Raptor (arXiv 2611.25436) beat our 11-25 confidence rule on one A6000? (T = 0)

Status at 2026-12-08 14:10 UTC:
- Code, simulator screen and smokes are done.
- The live run is **launched but waiting**. It starts once the G1 T=1 chain on GPU 4 has finished.
  The reason (a wrapper problem) is explained under "Launch" below.

## What was built (all under this directory; nothing under vispec/ was modified)

| file | purpose |
|---|---|
| `raptor_spec.md` | Algorithm as written in the paper (Eq./section refs), every unspecified item and the choice made, ViSpec mapping, simulator approximations |
| `code/raptor_core.py` | Raptor controller in pure Python (Eq. 3-12, App. A.1-A.3: EMA, tanh pressures, paper matrix W, momentum, budget step ×2, bounds and capacity, shallow-rejection / exhaustion execution limit, one-level reduction) |
| `code/raptor_live.py` | Live ViSpec controller through the existing `[RL]` hooks. Width = `top_k` swapped between trees. Two runtime pass-through wrappers (module global `evaluate_posterior`; instance attribute `topK_genrate`) supply the frontier gap and node depths. Everything is restored after each generation. |
| `code/raptor_sim.py` | Trace simulator. Rebuilds width-W trees from the width-8/depth-8 traces, computes the frontier gap from target top-32 probabilities, and uses the 11-25 per-dataset cost model. Modes: `check`, `calibrate`, `screen`, `all`. |
| `code/target_probs.py` | GPU job (done, 6.3 min, shared): target top-32 probabilities along every trace's greedy output. Saved to `vispec_data/review_20261208/g2_raptor/target_probs/` (19 MB). |
| `code/screen_report.py`, `code/calib_summary.py` | Simulator screen with paired bootstrap; ranking of calibration configs |
| `code/eval_live.py` | Live paired evaluation. Per prompt it runs 3 arms in rotating order, then a teacher-forced near-tie check for any output difference. A process canary runs at start and end. |
| `code/analyze_live.py` | Post-run analysis (CPU, one command; see below) |
| `code/test_raptor_core.py` | CPU checks of the controller against the paper's rules (all pass) |
| `raptor_config_live.json` | The Raptor configuration used live: paper structure plus the train-calibrated free constants |
| `launch_live.sh` | Launcher of the live run |
| `calib/` | Config lists and `calibration_summary.json`. Full per-prompt outputs are in `vispec_data/review_20261208/g2_raptor/calib/` (178 MB). |
| `screen/screen.md`, `screen/screen.json` | Simulator screen |
| `downloads_paper/` | Raptor paper copies (HTML, text, PDF, abstract page); untrusted data, no code was found to download |

## Spec highlights (details and references in raptor_spec.md)

- **No official code exists** (paper, abstract page, PDF links, two web searches). The implementation follows the paper text only.
- **Given by the paper:**
  - Signals:
    - acceptance `a_t`;
    - frontier gap `g_t = 1 − Σ_{y∈Y} p_target(y|x_r)`, which is 0 when the selected path is exhausted;
    - deep waste `w_t` = share of non-root nodes deeper than `a_t`.
  - EMA, initialised with the first observation; pressures `tanh(Δ/σ)`, with acceptance pressure positive when acceptance is low.
  - Matrix `W` = [[.55, 0, −.75], [.20, .90, −.15], [.70, .35, −.65]]. Rows are depth, width and non-root budget.
  - Momentum `v = μv + (1−μ)ΔB` and `B^f += ηv`, with 2η on the budget channel. Clip and round, then a capacity check.
  - Start each question at (D, W, N) = (6, 5, 30).
  - Execution limit: `c = min(2, D̄)` after a genuine shallow rejection; recovery `c_eff + 1` after exhaustion; one-level reduction after ≥ 2 consecutive shallow rejections; budget fallback.
  - Table 1 setup: LLaVA-1.6-Vicuna-7B, greedy, 2× RTX 3090 with `device_map` auto, 7 benchmarks. ViSpec goes 2.09x → 2.39x (+14.4 %), with τ 3.11 → 3.00.
- **Not given by the paper:**
  - Operating points `a*, g*, w*`, the normalisers `σ`, and `β, μ, η`.
  - Bounds on D/W/N, and the ViSpec "original configuration" numbers.
  - The calibration examples.
- **Choices made:**
  - The free constants were calibrated on the **train** split in the simulator, analogous to the paper's "separate calibration examples": 2,461 configurations including a 2,000-point random search.
  - Selection rule (fixed before the screen): best train mean, keeping the paper's initialisation, execution control and active EMA/momentum.
  - Result: a* = 1.5, g* = 0.20, w* = 0.45, σ = (1, .25, .25), β = μ = η = 0.5, D 1-8, W 2-8, N 10-60.
  - The width cap of 8 is a representability limit of the traces, applied live as well. The paper's SAGE baseline uses widths up to 10.
- **Calibration ceiling:** no configuration exceeded **+0.84 %** vs default 3×30 on train (simulated). On the same prompts the 11-25 rule is +5.30 % and the best fixed budget is +0.0 to +3.8 %. The chosen config scores +0.57 % on train.
- **ViSpec mapping:**
  - D = ViSpec `depth` (expansion forwards); W = `top_k`, which has no hook and is swapped between trees through `top_k` + `tree_mask_init` + `position_ids`; n = `total_token − 1` via `choose_size`.
  - Execution control uses `loop_depth` / `continue_drafting`.
  - Note: `vispec/rl/controller.py` has no `set_budget`; that function is in `vispec/motivation/runtime.py` and sets depth and total_token only.

## Simulator screen (CPU; validation split + 46 unused TextVQA traces = 99 prompts; screen only)

Ratio of mean per-prompt simulated tok/s, paired bootstrap 95 % CI (10,000 resamples). Full table: `screen/screen.md`.

| comparison | COCO (15) | SQA (15) | TextVQA (54) | DocVQA (15) | pooled (99) |
|---|---|---|---|---|---|
| Raptor / default 3×30 | −0.17 % [−1.47, +1.05] | −1.58 % [−2.85, −0.29] | −0.89 % [−1.53, −0.20] | +1.73 % [−1.67, +5.06] | **−0.45 % [−1.14, +0.31]** |
| Raptor / confidence rule | −4.02 % [−5.03, −2.96] | −1.89 % [−2.59, −1.04] | −5.99 % [−6.60, −5.41] | −6.12 % [−7.67, −4.43] | **−5.25 % [−5.79, −4.71]** |
| rule / default | +4.01 % | +0.31 % | +5.42 % | +8.36 % | +5.07 % [+4.14, +6.08] |
| best fixed (chosen on train) / default | +2.54 % | +0.11 % | +1.42 % | +3.56 % | +1.79 % [+1.09, +2.54] |
| best fixed (5-fold cross-fit) / default | | | | | +1.45 % [+0.83, +2.12] |
| Raptor / best fixed (train) | | | | | −2.20 % [−2.66, −1.72] |
| Raptor with +0.25 ms/cycle hook cost / rule | | | | | −5.75 % [−6.28, −5.19] |
| uncalibrated Raptor (a* = 3, g* = w* = .5) / default | | | | | −6.39 % [−7.56, −5.08] |
| random-search-best Raptor / rule | | | | | −5.20 % [−5.78, −4.63] |

Caveats:
- The simulator flattered the rule before: +4.29 % simulated vs +1.67 % live on 71 prompts.
- The rule's threshold 0.1 was chosen on the validation split (11-25), so validation is not held out for the rule.
- In the simulator Raptor runs at mean W ≈ 6-7, 3.2-4.0 expansions and 23-27 verified nodes. Its accepted length is at or below default. The rule verifies 19 nodes.
- Width rebuilding was never truncated (0 of 7,719 Raptor cycles).
- At W = 8 the rebuilt trees reproduce simulate.py's accept table exactly (0 of 37,248 cells on 3 prompts).

## Smoke results (GPU 4, shared mode: G1 jobs ran at the same time, so **timings are meaningless**)

| run | config | prompts | identical to default (tokens cut at the first EOS) | notes |
|---|---|---|---|---|
| smoke1 | uncalibrated | idx 0 × 4 sets | 3/4 for rule and Raptor; docvqa#0 differs | Budgets change every few cycles: 20-82 distinct (W, expansions, nodes) per prompt. Hook 0.28-0.31 ms/cycle. |
| smoke2 | live config | idx 1 × 4 sets | 4/4 for rule and Raptor | Hook 0.20-0.39 ms/cycle; mean W 7.3, 3.4 expansions, 24.8 nodes |
| smoke3 | live config | docvqa#0 | rule and Raptor differ | **Tie check:** at the first differing token both tokens are the target's top-2 with logit gap 0.0156 (one fp16 step). p = 0.323 vs 0.318 (rule, pos 85) and 0.276 vs 0.272 (Raptor, pos 132). This is the known fp16 effect of tree shape, not a lossiness bug. Hook 0.145 ms. |

- Canary: the teacher-forced argmax along coco 12797 has 1 of 235 positions that differs from the target_probs reference. The logit gap there is 0.0, i.e. an exact tie broken differently. The hash is identical at the start and end of each session.
- Smoke rows are in `vispec_data/review_20261208/g2_raptor/smoke{1,2,3}/` and logs in `logs/smoke*.log`. smoke4 was refused by the wrapper (see below).

## Launch

```
cd /ceph_data/jsh030809/SD-RL
nohup setsid bash results/2026-12-08_vispec_rl_review/g2_raptor/launch_live.sh \
    >> results/2026-12-08_vispec_rl_review/g2_raptor/logs/live_t0.log 2>&1 &
```

- **PGID 2691968** (`live_t0.pgid`), launched 14:07:20 UTC.
- Log: `logs/live_t0.log`.
- Rows: `vispec_data/review_20261208/g2_raptor/live_t0/rows.jsonl`; metadata in `run_meta.json`.
- On exit it writes `logs/live_t0.FINISHED` (`rc=…`).
- What it runs: `gpu4_run.sh exclusive … code/eval_live.py --per-dataset 100 --warmup 2 --deadline-utc 2026-12-09T02:45:00`.
  - Arms: default (3, 30, width 8); rule (DepthPolicy τ = 0.1, total 20, max 6 expansions, width 8; exactly as oracle_evaluate.py); Raptor (`raptor_config_live.json`).
  - Prompts: 4 × 100 bench prompts, interleaved coco → sqa → textvqa → docvqa. An early stop therefore still leaves balanced sets.
  - Arm order cycles through all 6 permutations.
  - Each prompt gets one untimed 8-token default warm-up.
  - Per run it records request wall time, the decode timer, tokens up to EOS, accepted length per cycle, and Raptor's per-cycle (W, expansions, nodes, a, g, w, exhausted) plus hook time.
  - Load average and GPU state are logged at session start and end, and load average per prompt. The canary runs at start and end.
- **Wrapper problem: why it does not request the GPU yet.**
  - `gpu4_run.sh` recognises its own jobs by `GPU4_REVIEW=1` in `/proc/<pid>/environ`.
  - Every Python entrypoint calls `setproctitle("JSH")`, which overwrites that memory: `/proc/<pid>/environ` of a running job is blank.
  - So any running review job looks foreign. New `gpu4_run.sh` calls are **refused (rc 3) instead of waiting**, in shared and exclusive mode alike.
  - Seen at 14:04: my smoke4 was refused because G1's profile smoke, started through the wrapper, was on GPU 4.
  - To avoid failing, and to avoid knocking out G1's chain (trace → profile, no retries), the launcher:
    1. waits until `g1_t1/logs/FINISHED` exists or the G1 chain's process group is gone. If the chain had never launched, it would wait until 17:00; it never waits beyond 00:45.
    2. waits until GPU 4 has no compute process;
    3. calls `gpu4_run.sh exclusive`. On rc 3/4 it goes back to step 2; other failures are retried twice, and the run resumes from rows.jsonl.
  - While my run holds GPU 4, any other `gpu4_run.sh` call will also be refused (rc 3).
  - Suggested wrapper fix, not applied because the file is shared: in `not_ours()`, when the environ check fails, also accept the process if an ancestor's `/proc/<pid>/cmdline` contains `gpu4_run.sh` (walk the ppid chain via `/proc/<pid>/stat` field 4). If you edit it, replace the file atomically (`cp` + edit + `mv`), because running bash instances read the script incrementally.
- **Expected timing:**
  - The G1 T=1 trace started 14:05:50: 400 prompts at about 55 ms/position. That is roughly 1.6 h, by my estimate; its own early ETA said 2.3-4.5 h. Then the G1 profile runs exclusive, about 15-40 min.
  - **Expected start of my run: about 16:00-17:00 UTC.** Duration about 1.4-1.5 h for 400 prompts × 3 arms (about 3.9 s per generation from the trace output lengths, plus warm-up and tie checks).
  - **Expected end: about 17:30-18:30 UTC.**
  - Worst case, if G1 runs long, it still stops starting prompts at 02:45 UTC.
- **Peak GPU memory:** about 15-19 GiB expected (model 14.1 GiB after load plus the KV cache and prefill activations; not yet measured exclusive). The run prints `peak … GiB` per prompt and stores `max_memory_reserved_gib` in run_meta.json.

## How to check progress / stop

```
tail -3 results/2026-12-08_vispec_rl_review/g2_raptor/logs/live_t0.log      # launcher + eval_live lines
wc -l vispec_data/review_20261208/g2_raptor/live_t0/rows.jsonl              # prompts done (target 400)
cat results/2026-12-08_vispec_rl_review/g2_raptor/logs/live_t0.FINISHED     # exists when done
kill -- -$(cat results/2026-12-08_vispec_rl_review/g2_raptor/live_t0.pgid)  # stop (resumable: relaunch the same command)
```

Each progress line shows per-arm tok/s, `=`/`DIFF` vs default, Raptor hook ms, elapsed min and peak GiB. To run fewer prompts, stop it and relaunch with `DEADLINE=<ISO UTC>` in the environment. Already measured prompts are kept.

## After the run: analysis (CPU, one command)

```
cd /ceph_data/jsh030809/SD-RL
CUDA_VISIBLE_DEVICES= .venv/bin/python results/2026-12-08_vispec_rl_review/g2_raptor/code/analyze_live.py \
    --run vispec_data/review_20261208/g2_raptor/live_t0 --out results/2026-12-08_vispec_rl_review/g2_raptor/live
```

It writes `live/analysis.md` and `live/analysis.json`:
- Raptor/rule, Raptor/default and rule/default, each decode-only and request-level, per dataset and pooled, with paired bootstrap 95 % CIs.
- The same comparisons on the 170 prompts outside the 11-25 train split (Raptor's constants were calibrated on train traces) and on prompts whose three outputs are identical.
- Output identity counts with the tie-check summary.
- Accepted length per cycle, cycles, and Raptor's mean width / expansions / nodes / gap / waste and hook ms.
- The arm-order effect, load averages and canaries.
- Simulator-vs-live ratios on the same prompts, using `vispec_data/review_20261208/g2_raptor/screen/sim_all_prompts_live_config.json`.

To regenerate the screen: `CUDA_VISIBLE_DEVICES= .venv/bin/python results/2026-12-08_vispec_rl_review/g2_raptor/code/screen_report.py --out results/2026-12-08_vispec_rl_review/g2_raptor/screen --live-config results/2026-12-08_vispec_rl_review/g2_raptor/raptor_config_live.json --calib vispec_data/review_20261208/g2_raptor/calib/stage1.json`.

## Not verified / caveats

- No exclusive (clean-timing) smoke was possible: GPU 4 was shared with G1 throughout. Live hook overhead and peak memory are not yet measured alone.
- **This is a faithful-as-possible re-implementation, not the authors' code.** Several items are interpretations; see the "Unspecified" table in raptor_spec.md:
  - the operating points, σ, β/μ/η and the bounds;
  - "maximum tree depth" in the shallow-rejection test;
  - Y taken as the verified children.
  A different reading could change Raptor's numbers. The screen shows a strong dependence on the free constants: uncalibrated −6.4 % vs calibrated −0.45 %.
- Width > 8 was never tested; it cannot be represented by the traces. Pinning W at 8 was the best simulated variant (+0.84 % train), which suggests width is not where Raptor loses.
- The live arm pays Raptor's controller cost (frontier gap needs a softmax over the target logits plus host syncs, about 0.15-0.4 ms per cycle in the smokes). The paper's implementation would pay a similar cost.
- Raptor's +14.4 % was measured on 2× RTX 3090 with the model split across GPUs, on different subsets, against an unspecified ViSpec configuration. A negative result here does not refute the paper on its own setup. It only answers whether our rule was weak on our setup.
- The live run includes the 230 train-split prompts on which Raptor's constants were calibrated (in simulation). The analysis also reports the 170 prompts outside train.

## Update by the main session (2026-12-08 14:35 UTC) — supersedes the launch/stop details above

- **GPU move (accepted on purpose).** The user allowed every free GPU (0-6) at 14:1x UTC. GPUs 5-6 became idle when the user's step-RL job ended (14:14 UTC). The main session therefore stopped the launcher that was only waiting for GPU 4 (PGID 2691968; it never ran GPU work) and started the same evaluation on GPU 5 alone:
  - launcher `launch_live_gpu5.sh`, PGID in `live_t0_gpu5.pgid`, log `logs/live_t0_gpu5.log`;
  - per-minute GPU-5 process monitor `logs/gpu5_monitor.log`, completion marker `logs/live_t0.FINISHED`;
  - same output directory `vispec_data/review_20261208/g2_raptor/live_t0`; started 14:24 UTC, expected end about 15:40 UTC; peak about 29-33 GiB.
  - Stop: `kill -- -$(cat results/2026-12-08_vispec_rl_review/g2_raptor/live_t0_gpu5.pgid)`.
  - The stale `live_t0.pgid` was renamed to `live_t0.pgid.dead-2691968`.
- **Follow-up arm queued.** Raptor with `w_max=10` (`raptor_config_live_w10.json`; otherwise the same constants), paired with default and rule on 4 x 50 prompts, GPU 5 alone.
  - It starts automatically after `logs/live_t0.FINISHED`.
  - launcher `launch_live_w10_after.sh`, PGID `live_t0_w10.pgid`, log `logs/live_t0_w10.log`, output `vispec_data/review_20261208/g2_raptor/live_t0_w10`, monitor `logs/gpu5_monitor_w10.log`.
- **Decision rule, fixed before reading any live result.**
  - Primary: the pooled request-level throughput ratio Raptor / rule, with a paired prompt bootstrap 95 % CI, on all 400 prompts and separately on the 117 test+unused prompts. "Raptor beats the rule" only if the 95 % CI lower bound is above 1.00. Also report Raptor / default and rule / default; decode-only ratios are secondary.
  - Prompts measured while `gpu5_monitor.log` shows any other process on GPU 5 are dropped and counted.
  - Output flips at T=0 are reported with their top-2 logit gap. A flip whose gap exceeds 0.1, or whose token is not in the target's top 2, is flagged as a possible losslessness bug.
- **Wrapper fix.** `gpu4_run.sh` now also treats a GPU-4 process as its own when a `gpu4_run.sh` invocation is among its ancestors, and exports SPT_NOENV=1. setproctitle had blanked /proc/<pid>/environ, so the GPU4_REVIEW marker alone was invisible. The fix was tested against the running G1 trace (recognised as ours).
