# Raptor (arXiv 2611.25436) — what the paper specifies, and how it is implemented here

Source: arXiv 2611.25436v1, "Raptor: Rejection-aware Adaptive Tree based on Speculative Decoding"
(19 Nov 2026). Copies read on 2026-12-08: `downloads_paper/raptor_2611.25436.html` (arXiv HTML,
converted to `downloads_paper/raptor_2611.25436.txt` with LaTeX alt text), the PDF, and the abstract
page. Equation and section numbers below refer to that HTML version.

**Official code: none found.** The paper, the abstract page (comment field: "18pages, 7figures,
3tables"), and the PDF's link annotations (only the arXiv link) give no repository, and two web
searches (2026-12-08) found none. So this implementation follows the paper text alone. Every
gap the paper leaves is listed below with the choice made here.

## 1. Algorithm as written in the paper

### Signals (Sec. 3.1, App. A.1)
- **Acceptance length** `a_t` (Eq. 3): accepted non-root draft tokens of the selected path. The
  round commits `a_t + 1` tokens (A.1).
- **Frontier gap** `g_t = 1 - sum_{y in Y} p_t(y | x_r)` (Eq. 4). `p_t` is the target distribution at
  the first rejected position `x_r`, and `Y` is the candidate token set the draft tree explored there.
  It is computed from the existing verification pass. If the selected path is exhausted, there is no
  rejection frontier and `g_t = 0`.
- **Deep waste** `w_t = (1/N) sum_i 1(d_i > a_t)` (Eq. 5): the share of non-root draft nodes deeper
  than the accepted length.

### Pressures (Sec. 3.2.1)
- EMA (Eq. 6): `r̄_t = β r̄_{t-1} + (1-β) r_t` for `r in {a, g, w}`. Each EMA starts from the first
  observation of its signal (A.1).
- Pressure (Eq. 7): `P_i = tanh(Δ_i / σ_i)`, where `Δ_i` is the deviation of the smoothed statistic
  from its "expected working point" and `σ_i` is a normaliser.
- Signs (A.2): acceptance pressure is **positive when the smoothed acceptance falls below** its
  operating point. Coverage pressure is positive when the gap is large ("increases width").
  Waste pressure is positive when waste is large (its column of the matrix is negative).

### Controller (Sec. 3.2.2, App. A.2)
- `B_t = [D_t, W_t, N_t]` (Eq. 9): depth, branching width, node budget. In the implementation the
  third channel is the non-root budget `n_t = N_t - 1` (A.1, A.2).
- `ΔB_t = W · P_t` (Eq. 10), with the fixed matrix (A.2). Rows are depth, width, non-root budget;
  columns are acceptance, coverage, waste:

  ```
  [[0.55, 0.00, -0.75],
   [0.20, 0.90, -0.15],
   [0.70, 0.35, -0.65]]
  ```
  The matrix was "empirically calibrated using separate examples from multiple benchmarks" (A.2).

### Momentum and projection (Sec. 3.3, Eq. 11-12)
- `v_t = μ v_{t-1} + (1-μ) ΔB_t`; `B^f_{t+1} = B^f_t + η v_t`. The budget channel uses `2η`
  (Sec. 3.3 and A.2).
- `B_{t+1} = clip(round(B^f_{t+1}))`. The continuous state is constrained by parameter bounds and
  candidate capacity before rounding, then an integer-capacity check is applied (Sec. 3.3).

### Execution control (Sec. 3.3, App. A.3-A.4)
- **Genuine shallow rejection** `s_t = 1` requires all three: the selected path still has
  unaccepted candidates, the last accepted node is at most half the maximum tree depth, and at
  least two levels separate these depths. **Path exhaustion** `ℓ_t = 1`: every valid candidate on the
  selected path was accepted.
- Requested limit for the next round, with `D̄_t = min(D_t, D_{t+1})`:
  `c_{t+1} = min(2, D̄_t)` if `s_t`; `min(c_t^eff + 1, D̄_t)` if `ℓ_t` and `c_t^eff` is set; otherwise unset.
- `c_t^eff` is the request clipped to the current depth and the drafter's executable range. For
  EAGLE/ViSpec, expansion stops at `c_t^eff` **only if** the candidate pool already holds enough
  non-root candidates for the budget. Otherwise it continues until the budget is met or the
  executable ceiling is reached.
- **One-level reduction**: after at least two preceding genuine shallow rejections, if the capacity
  after removing one level still covers the current budget, this round's planned expansion drops
  by one level. The stored depth is unchanged.
- State is reset per question (A.1): `(D_1, W_1, N_1) = (6, 5, 30)`, continuous state equal to the
  discrete values, velocity 0, shallow-rejection counter 0, limit unset.

### Experimental setup (Sec. 4.1, App. B)
- **Models:** LLaVA-1.6-Vicuna-7B and Qwen2.5-VL-7B. Raptor is applied to Medusa, EAGLE and ViSpec.
  Greedy decoding (temperature 0), seed 42. Two RTX 3090s with `device_map` auto, so the model is
  split across both GPUs (B.1).
- **ViSpec arm:** Table 1 compares the "original configuration" of ViSpec with +SAGE, +TALON and
  +Raptor. The paper gives **no** numeric ViSpec depth / top-k / total_token. Raptor itself starts
  from D=6, W=5, N=30 (B.1).
- **Benchmarks:** COCO Captions, MME, MM-Vet, ScienceQA, TextVQA, VizWiz, MMMU. Each is a fixed
  subset of 100 records, except MM-Vet (218) and MME (100 records, 99 unique). Subsets are
  shuffled with seed 42 or a fixed seed. TextVQA uses the 0.5.1 *test* data and SQA the test split
  (B.2). Our benchmark shares only COCO, SQA and TextVQA, with different subsets; it also
  includes DocVQA, which the paper does not use.
- **Timing (B.3):** generation interval including vision, prefill, drafting, verification and
  controller. Throughput is the mean of per-example tok/s; speedup is relative to autoregressive
  decoding on the same examples. Runs execute in a fixed order and are not repeated (B.5).
- **ViSpec rows of Table 1 (LLaVA-1.6), τ / speedup:**

  | | COCO | MME | MM-Vet | SQA | TextVQA | VizWiz | MMMU | Avg |
  |---|---|---|---|---|---|---|---|---|
  | ViSpec | 3.30 / 2.38x | 2.57 / 1.49x | 2.63 / 2.66x | 2.98 / 1.57x | 3.61 / 2.38x | 3.25 / 2.11x | 3.44 / 2.07x | 3.11 / 2.09x |
  | +TALON | 3.33 / 2.49x | 2.64 / 1.72x | 2.76 / 3.09x | 3.09 / 1.60x | 3.18 / 2.39x | 2.78 / 2.10x | 2.98 / 2.06x | 2.97 / 2.21x |
  | +Raptor | 3.64 / 2.71x | 2.73 / 1.79x | 2.81 / 3.21x | 2.81 / 1.92x | 3.09 / 2.47x | 2.96 / 2.27x | 2.96 / 2.33x | 3.00 / 2.39x (+14.4%) |

  Raptor's τ falls on 4 of 7 sets while its speed rises. The paper's own explanation is fewer
  drafting forwards (Fig. 5). Our ViSpec default reproduces ViSpec's paper τ (COCO 3.33, SQA 2.82,
  TextVQA 2.94; results/2026-11-28_checklist/summary.md). Raptor's ViSpec τ for SQA (2.98) and
  TextVQA (3.61) differ from these, consistent with its different subsets.
- **Ablations (Tables 2-3, VizWiz/SQA/MMMU):**
  - Fixing depth, width or budget costs 11.5 / 10.9 / 3.8 % of speed.
  - Removing EMA, momentum, or both costs 10.9 / 10.4 / 15.8 %.

## 2. Unspecified in the paper, and the choice made here

| Item | Paper | Choice here | How chosen |
|---|---|---|---|
| Operating points a*, g*, w* | "expected working point", no values | a* = 1.5 tokens, g* = 0.20, w* = 0.45 | Simulated train-split throughput (below) |
| σ_a, σ_g, σ_w | "normalisation factor", no values | 1.0, 0.25, 0.25 | Grid ×{0.5, 1, 2}; 1 was best on train |
| EMA β | no value | 0.5 | Grid {0.3, 0.5, 0.8}; small differences |
| Momentum μ | no value | 0.5 | Grid {0.3, 0.5, 0.8}. The random search preferred μ≈0.05, but momentum was kept because the paper's ablation says removing it costs 10 % |
| Step η | no value | 0.5 (budget channel 1.0) | Grid {0.25, 0.5, 1.0} |
| Bounds D | none given | 1-8 expansions | 8 = depth of the stored traces (simulator limit); SAGE in the same paper uses 3-8 |
| Bounds W | none given | 2-8 | 2 as SAGE's lower bound. **8 is a representability cap**: the traces have width 8, so W > 8 cannot be simulated, and the live arm uses the same cap. SAGE in the paper allows up to 10. |
| Bounds N | none given | 10-60 (n 9-59) | 60 = largest budget of the earlier RL action space |
| Capacity | "candidate capacity" | n ≤ W + D·W² (ViSpec/EAGLE-2 pool after D expansions), applied to the continuous state, then to the rounded state | Literal reading of Sec. 3.3 |
| Rounding | "round" | half up | |
| "Maximum tree depth" in s_t | ambiguous | Deepest node of the *verified* tree (levels below root) | |
| Y in g_t | "candidate token set explored by the draft tree" | Children of the last accepted node in the *verified* tree. This is all the verification interface exposes (A.4). | |
| Executable ceiling under limit fallback | "until the budget is satisfied or the executable ceiling is reached" | The round's planned expansions (D_t, or D_t − 1 after the reduction rule) | |
| c_eff when D_t − 1 is used | "current depth" | min(c_t, planned expansions), at least 1 | |
| ViSpec mapping of D | "depth" | ViSpec `depth` = number of expansion forwards after the prefix forward. The tree then has up to D+1 levels, matching A.4 ("two serial expansions typically require one prefix forward and two expansion forwards"). | |
| ViSpec mapping of W | "branching width" | ViSpec/EAGLE-2 `top_k`: both the per-node top-k and the beam (frontier) size | |
| Calibration set for the free constants | "separate examples from multiple benchmarks" for the matrix | Train split of results/2026-11-25_oracle_rl/splits.json (230 prompts, 4 datasets), simulated | Analogous to the paper; validation and unused traces kept for the screen |

### Calibration
All runs are simulated on the train split (code/raptor_sim.py --mode calibrate). Config lists and calib/calibration_summary.json are in calib/; the full per-prompt outputs are in vispec_data/review_20261208/g2_raptor/calib/stage1-4.json.

- **Stage 1:** 96 operating-point triples.
- **Stage 2:** 252 configurations covering operating points × (β, μ, η).
- **Stage 3:** 108 configurations covering operating points × σ scale, plus 5 diagnostics.
- **Stage 4:** random search over 2,000 configurations of every free constant and bound.

**Selection rule, fixed before the screen was run:** the best train mean (over datasets) of
simulated tok/s relative to default 3×30, among configurations that keep the paper's
initialisation, the execution control, and active EMA and momentum (β ≥ 0.3, μ ≥ 0.3). The winner
is `raptor_config_live.json` (stage 3, cfg55): **+0.57 % vs default on train**.

The best value seen anywhere was +0.84 %, a diagnostic configuration that pins the width at 8.
The random-search best was +0.76 % with μ = 0.05. For comparison, on the same train prompts:
- the 11-25 confidence rule: +5.30 %;
- the per-dataset best fixed budget: +0.0 to +3.8 %.

The paper's uncalibrated-looking defaults (a* = 3, g* = w* = 0.5, β = μ = η = 0.5) gave −6.4 % on
the screen. This means the result depends strongly on the free constants.

## 3. Mapping onto ViSpec

ViSpec exposes per cycle (vispec/model/cnets_ours.py `Model.topK_genrate`, lines 1046-1286):
- **Depth:** `self.depth` sets the loop bound, and the `[RL]` hooks `loop_depth()` and
  `continue_drafting()` can stop after any expansion.
- **Node budget:** `self.total_tokens` (non-root), overridden through the `choose_size()` hook.
- **Width:** `self.top_k`, read once at the top of topK_genrate together with the buffers
  `tree_mask_init = eye(top_k)` and `position_ids = zeros(top_k)` (lines 760-779). There is **no hook**
  for width. `vispec/rl/controller.py` (there is no `set_budget` in it; `set_budget` lives in
  `vispec/motivation/runtime.py` and sets depth and total_token only) checks
  `top_k == policy top_k` at attach time and never changes it.

Live implementation (`code/raptor_live.py`; no file under vispec/ is changed):
- Width: `set_width()` assigns `top_k` and the two registered buffers between trees. Raptor's
  next width is installed in `on_verified`, which specgenerate calls after `evaluate_posterior` and
  before `update_inference_inputs` builds the next tree. The first width (5) is installed in
  `begin_episode`, before `initialize_tree`. The parent indexing inside topK_genrate assumes one
  `top_k` per tree, which holds because the width never changes inside a tree.
- Depth and execution control: `loop_depth()` returns the planned expansions (D_t, or D_t − 1
  under the reduction rule). `continue_drafting(k)` stops after k expansions when
  k ≥ c_eff and W + k·W² ≥ n_t.
- Node budget: `choose_size()` returns n_t.
- Signals:
  - `on_verified(accept+1)` gives a_t.
  - `evaluate_posterior` is wrapped through the module global in `vispec.model.spec_model_ours`.
    The wrapper passes everything through and keeps the candidates, the best candidate, and
    `sample_p`, which at T = 0 equals the target logits at the last accepted node. The children of
    that node are the tokens in column a+1 of every candidate row that shares the best row's
    prefix, and g_t is computed from them.
  - topK_genrate is shadowed by an instance attribute, as recorder.tracing does, to read node depths
    from the CPU tree mask for w_t and the tree depth.
  - Everything is restored after the generation, including width 8.
- Lossless: acceptance is still ViSpec's greedy check, so the committed text is the target's greedy
  output for any tree. The only exception is fp16 effects of tree shape on near-tied logits; 11-25
  saw 5-11 of 71 prompts differ between two fixed budgets. The live run checks identity and, for
  each difference, runs a teacher-forced top-2 check at the first divergent token.
- Hook cost: the controller runs inside the timed generation. It costs about 0.3 ms per cycle in
  the first smoke on a shared GPU and is re-measured in the live run. The simulator excludes it.
  `screen.md` adds a +0.25 ms/cycle row.

Simulator implementation (`code/raptor_sim.py`):
- The width-W tree is rebuilt from the stored width-8, depth-8 tree at every greedy position. The
  draft's children of a node do not depend on which other nodes share the frontier. The rebuild is
  exact until the width-W beam picks a frontier node that the width-8 beam never expanded;
  `truncated_cycles` counts such cycles and found 0 of 7,719 on the screen.
- At W = 8 the rebuilt trees reproduce vispec/motivation/simulate.py's accept table exactly:
  0 mismatches in 37,248 (position, budget) cells on 3 prompts (code/raptor_sim.py --mode check).
- The frontier gap uses the target's top-32 probabilities from one teacher-forced pass per prompt
  (`code/target_probs.py`, 6.3 min on GPU 4). The teacher-forced argmax equals the trace's greedy
  token at 99.7-99.8 % of positions.
- Time comes from the 11-25 per-dataset cost model fitted on train-split profiles. It has no width
  term and no controller overhead.
- **Raptor actions the trace menu cannot represent:** W > 8 (capped at 8, live too) and depth > 8
  (D_max = 8). The draft-time effect of width is ignored, because the cost model has no width term.
