# PREREG (draft v1) — kill test: learned commit policy on a diffusion VLM (LLaDA-V)

Written 2026-12-07 (synthesis of design/literature.md, design/feasibility.md, design/design_a_killtest.md,
design/design_b_rl.md, design/critique.md). Status: DRAFT for the user's decisions listed in §0.4; it becomes
PREREG.md when frozen (code hash appended by the launcher, as vispec_data/lossy/kt/PREREG.md). No GPU data
has been seen. Every number carries its source: paper section/table (text copies in design/txt/<id>.html.txt),
repository file:line (raw/LLaDA-V, HEAD f8b02ce0), or a file of this repository.

Sections: §0 summary, §1 why RL, §2 system, §3 data, §4 rules and oracles, §5 readouts, §6 gates, §7 statistics, §8 prior, §9 compute, §10 implementation, §11 risks, §12 change log.

## §0. One-page summary

### 0.1 Question
On a diffusion vision-language model (LLaDA-V, 8B), can a *learned* per-step commit (unmasking) policy
reduce the number of model forwards (NFE) at non-inferior output quality beyond the best *training-free* rule,
and does that reduction need reinforcement learning (a policy that plans over irreversible commits) rather
than a per-step classifier plus a threshold?

### 0.2 Decision structure (first failing gate names the outcome; thresholds in §6)
| gate | measures | fail -> outcome |
|---|---|---|
| G0 validity | determinism, placebo rules harm, loop reproduces published behaviour | INCONCLUSIVE (fix, re-run) |
| G1 headroom | hindsight oracle NFE vs best non-inferior rule, same quality criterion | (i) KILL: no headroom on this dVLM |
| G2 rule capture | how much of the oracle's saving the best rule already takes | (ii) KILL: a rule is enough |
| G3 supervised capture + planning share | DAgger-trained per-step classifier vs oracle; value of lookahead (O1+ vs O1) | (iii-a) supervised classifier is the method; or (iv) headroom is hindsight-only |
| G4 action-space branch (not a kill gate) | hindsight remask oracle vs monotone oracle | chooses the RL stage's form: monotone commit (Apple-style) vs revisable fixed-horizon (TIPS/ReMaRL-style) |
All pass -> (iii-b) RL training stage (§6.3).

KILL means: on LLaDA-V with the four prompt sets, either no learned policy can save >= 15 % of the forwards of
the best rule at the registered quality criterion, or a rule / a per-step classifier already takes >= 85 % of
what a hindsight plan can take. PASS means: a hindsight plan saves >= 30 % of the best rule's forwards, rules
and a DAgger-trained classifier leave >= 40 % of that saving on the table, and lookahead (replanning) is worth
>= 10 % of the oracle's forwards — the three conditions under which RL has a job that supervised imitation
does not already do.

### 0.3 What is fixed now
Model LLaDA-V (GSAI-ML/LLaDA-V rev a10ba179; downloaded and verified, feasibility.md §4). Exact decoding
(full forward every step) for every gated arm; the approximate Fast-dLLM cache only for rule screening and
deployment timing (§2.3; resolves critique B1). One quality criterion for rules, classifier and oracles:
per-prompt harmless + aggregate non-inferiority (§3.4; resolves B2). The RL-vs-classifier separation is the
pair (classifier capture, planning share O1+ − O1), not a hidden-state AUROC (§6; resolves B3). A hindsight
remask oracle decides the RL stage's action space (§4.5; resolves M1). The forced-wrong-commit census is a
readout, not a gate (§5.3; resolves M2). Budget: ~38 GPU-h on GPUs 4-6 with early exits after ~25 GPU-h
(§9; resolves M3). Settings corrected per critique M4/M5 (§2, §12).

### 0.4 Decisions the user must make before freezing (defaults in brackets)
D1 headline / action space [monotone commit: "same quality, fewer forwards"; G4 may redirect the RL stage to
revisable commits]. D2 COCO harmless-rate margin [10 pts; others 3 pts] (§3.4). D3 ScienceQA prompt
[benchmark QCM-ALE wording, window 96; alternative: lossy sqa_lea_dev explain-then-answer] (§3.2).
D4 N per set [100; registered cut to 60 on COCO exact arms if the smoke forward time exceeds 1.0 s] (§9).
D5 run stage 3 (classifier, O1+, O4, census, timing; ~12 GPU-h) only if G1 and G2 pass [default], or always (for the
negative-result paper). D6 precision [CHANGED 12-07, §12 entry 1: bf16 weights + fp16 autocast = the released numerics, T = 0; one bf16 repeat on 20 COCO prompts; was: bf16, T = 0; one fp16 repeat on 20 COCO prompts for comparison with
2607.29079].

## §1. Why RL here: claim, evidence, what the result will show

**Claim.** Decoding a masked-diffusion VLM is a sequence of 32-128 irreversible decisions: at every step the
model scores all masked positions and the decoder chooses which subset to commit. Each commit changes the
next step's distribution over the remaining positions, and a wrong commit cannot be undone. A rule
("commit everything above confidence 0.9") decides each step on its own; a policy that accounts for what a
commit does to later steps could finish in fewer forwards at the same output. If that policy also has to
choose *which* positions (not only how many), the problem is combinatorial. This is the structure RL is for
and that the three ViSpec kill tests lacked (each decision a small stake, a full-information supervised
surrogate, no sequential structure: results/2026-11-29_lossy_b/summary.md, results/2026-12-02_drafter_rl/summary.md).

**Evidence that learned policies beat rules on text dLLMs — and where they do not.**
- Full-diffusion (no blocks), LLaDA-8B, GSM8K, L = 256: Apple's 300K-parameter RL policy reaches 54.8 % at
  27.1 NFE and 48.3 % at 13.0 NFE, while the best heuristic near 32 NFE is Margin 45.9 % and Fast-dLLM 38.7 %
  at 32.1 NFE (2512.09106 Table 4). ReMaRL: 72.8 % at 32 calls vs confidence decoding 43.8 % (2611.22576
  Table 3). TIPS: 58.5 % at 32 calls vs Fast-dLLM 8x32 37.9 % (2610.22099 Table 1).
- Semi-autoregressive (block 32): the same RL policy *ties* Fast-dLLM (76.6 % at 50.7 NFE vs 76.6 % at 51.9;
  "near-optimal under semi-AR", 2512.09106 Table 2, Sec 4.1). A supervised 856K per-step classifier with
  trajectory-contraction labels beats Fast-dLLM by 1.56x [1.08, 2.10] fewer NFE at 98 % of reference accuracy
  on GSM8K (2610.31576 Table 27) and needs only ~10 % NFE saving to pay for itself (Sec 3.5).
- RL adds over supervised imitation only where the policy can revise: TIPS Table 5 (T = 32): warmup-only
  38.3 % -> warmup+RLVR 56.2 % (+17.9 pp), remasking disabled -11.7 pp; ReMaRL no-remasking about -12 pp (50.0 vs 38.3 at 8 calls, 2611.22576 Table 1).
  Learned planners otherwise stay close to left-to-right order (2607.26504 App B.2; dUltra Fig 7-8), and
  dUltra's headline (81.3 % at 21 NFE vs Fast-dLLM 77.6 % at 57, Table 1) mixes RL finetuning of the base
  model with the planner; its only isolated planner effect is +5.9 pp at *more* NFE (21.2 vs 15.3, Sec 4.2.1).

**Evidence that the dVLM case is open.**
- On LLaDA-V the deployed rule barely parallelises long outputs: 1.055-1.254 committed tokens per step on
  128-token captions for thresholds 0.1-0.9 (2607.29079 Sec 5), i.e. 100-120 forwards for 128 tokens. On
  converted or newer dVLMs a threshold gives ~2 tokens/step at no loss (Fast-dVLM tau = 0.9: 1.95 tok/step at
  -0.2 pp, 2604.06832 Sec 4.5; LLaDA-o r = 0.9: 2.1x throughput at +0.1 pp, 2603.01068 Table 4), so the raw
  headroom on LLaDA-V may be large — or it may be an artefact of the approximate cache, which on this model
  controls output agreement (refresh 32 -> 1: Jaccard 0.420 -> 0.987) while the threshold does not
  (0.411-0.417; 2607.29079 Sec 5-6.2, Table 3). The kill test fixes the cache (§2.3) so that only the commit
  decision is measured.
- Wrong commits do propagate: 25 of 50 low-agreement caption pairs are content substitutions (2607.29079
  Sec 9) — although the same paper's blinded factual-error difference is 0.00 [-0.17, +0.17], so task
  metrics alone cannot show harm (critique m6); we use per-prompt fidelity keys (§3.4).
- Co-committed high-confidence tokens on dVLMs share visual grounding; re-ranking by visual redundancy gains
  1-10 pp over confidence top-K at 2-8 tokens/step (2605.25820 Table 1), i.e. *which* positions matters,
  not only how many. No learned or RL commit policy for a dVLM is published (literature.md Sec 1.18,
  3 searches on 2026-12-07).
- Against: the ViSpec oracles shrank to ~0 ex ante (continuation-effect AUROC 0.485, cumulative-harm ratio
  0.86 [0.79, 0.93]; lossy_b summary.md); Apple's full-diffusion gain is partly a learned left-to-right order
  (2512.09106 Sec 4.2) that a rule gives for free (B6, §4.2); Fast-dLLM's Theorem 1 (2505.22618 Sec 3.3)
  makes high-confidence commits locally safe, which favours a per-position classifier.

**What the result will show.** (i) or (ii): a fourth pre-registered negative result — "when RL is not needed
in parallel decoding" — with the dVLM headroom and rule-capture numbers. (iii-a): a supervised commit
classifier with visual features on a dVLM (unpublished) is the method; RL is a footnote. (iv): headroom
exists only in hindsight. (iii-b): the measured numbers (oracle headroom, rule and classifier capture,
planning share, remask value) become the mechanism claim of the RL paper, and the RL stage of §6.3 starts.

## §2. System

### 2.1 Model
LLaDA-V: LLaDA-8B-Instruct language tower + SigLIP2-so400m-patch14-384 + 2-layer MLP projector, fully
bidirectional attention (2505.16933 Sec 3; Table 4). Weights: raw/LLaDA-V-weights (rev a10ba179,
16,874,131,629 B, 6/6 shard sha256 match the Hub, raw/LLaDA-V-weights.verify.txt ALL_OK). Vision tower:
raw/siglip2-so400m-patch14-384 (rev e8e48729, ALL_OK), passed as
`overwrite_config={"mm_vision_tower": <local path>}` with `HF_HUB_OFFLINE=1` (feasibility.md §2, §4).
Image tokens with the config's `anyres_max_4` pinpoints (first 20 images per set, min/median/max): coco
1728/2727/3699, docvqa 3596/3657/3699, sqa 1149/1554/3051, textvqa 3609/3657/3699 (feasibility.md §2; the
"729 visual tokens" of design A was the single-crop count — critique M4). Load:
`load_pretrained_model(raw/LLaDA-V-weights, None, "llava_llada", attn_implementation="sdpa",
torch_dtype="bfloat16", overwrite_config=...)` in the venv of §2.5. Mask id 126336; forbidden ids
126081, 126080, 126346, 126347 masked out at masked positions (fast_dllm_hook.py:304-310); the mask id 126336
is excluded from the argmax only (so every step commits a real token), not from the softmax normaliser, so
x0_p equals the hook's value [ADDED 12-07, §12 entry 2, amendment E].

### 2.2 Decision problem
State at step t: prompt + image embeddings, the generation window of length L with committed and masked
positions, and the current forward's outputs: per-position argmax token x0 and its probability x0_p
(softmax in float64; fast_dllm_hook.py:396-400), full logits, last-layer hidden state (`outputs[0]`, :301).
Action: a non-empty subset S_t of masked positions before the stop position; each is set to its argmax.
Commits are irreversible (no remasking in either released loop). Episode ends when no masked position
remains before the first committed `<|eot_id|>` (stop logic :336-348, :263-266). NFE = number of steps
(§2.3: every step is one full forward). Every rule, oracle and classifier of §4 is a map state -> S_t.

### 2.3 Decoding modes (resolves critique B1)
- **Exact mode (all gated arms).** Full forward over prompt + image + window at every step, equal to the
  released hook with `prefix_refresh_interval=1` and to the no-cache loop
  (modeling_llada.py:1302 `generate_with_embeds`, cache asserted off at :961). LLaDA-V attention is fully
  bidirectional, so no prefix cache is exact; refresh 1 is the only exact setting. In exact mode NFE = full
  forwards = FLOPs up to the (fixed) sequence length, so NFE saving, FLOPs saving and wall-clock saving
  coincide (addresses critique M5's FLOPs-matching point; LOWN-style image skipping is orthogonal and not
  run, §11).
- **Cached mode (screening and deployment timing only).** The released hook as is: full forward when
  `i % prefix_refresh_interval == 0`, incremental forward over the block otherwise
  (fast_dllm_hook.py:287-301), `prefix_refresh_interval=32`, `block_length=gen_length`. Used to (a) rank
  rule configurations (§4.2) and (b) report deployment wall-clock of H_q and of the classifier. Never used
  for a quality comparison that enters a gate, because on this model the refresh interval, not the commit
  rule, dominates agreement with the exact output (2607.29079 Table 3).
- Common: T = 0 (argmax), cfg 0, `remasking="low_confidence"`, bf16 weights with **fp16 autocast** (D6 as changed in
  §12 entry 1: the released loops' numerics; B0 then equals the released plain loop byte for byte), batch 1, sdpa.
  Determinism check in G0.

### 2.4 Hook point and our loop
We copy the loop body of `_fast_generate_with_embeds` (fast_dllm_hook.py:174-365) into
`vispec/dvlm/decode.py` with the commit decision factored out: the call sites :313-317 (refresh step, full
indices) and :324-327 (incremental step, block-relative indices) call `_get_transfer_index` (:392-447);
our loop calls `policy.select(state) -> bool[L]` instead, with the hook's guarantees kept: at least one
commit per step (:431 `threshs[0] = -1`), no commits after `stop_position` or past `block_end` (:407-410),
suffix protection (:413-414). The threshold rule (:427-439: accept the top n sorted confidences while
`sorted[n] >= 1 - threshold/(n+1)`) and the schedule rule (`_get_num_transfer_tokens` :460-473) are ported
as policies and unit-tested against a transcription (§10). Per step we log: step index, masked count,
committed set, x0 and x0_p at masked positions (float32), entropy of softmax at masked positions, top-2
margin, refresh flag, forward wall time, and a fixed-seed 64-d random projection of the last hidden state
at masked positions (critique m1: the full 4096-d dump would be ~40 GB; the projection is ~0.6 MB per
caption trajectory; full hidden states are kept for 8 sampled steps per prompt for the probe in §5.1).
Token-to-image attention mass per masked position is logged only if a forward hook on the attention
output is cheap in the smoke test (optional feature; VRCD-lite in §4.2 depends on it).

### 2.5 Environment
`vispec_data/dvlm/venv/` (python 3.10.12, torch 2.7.0+cu128, transformers 4.51.3, einops, timm,
open_clip_torch, sentencepiece, protobuf<5, numpy 1.26.4, setproctitle, pycocoevalcap; frozen list
venv/requirements.frozen.txt; built and self-checked on CPU, feasibility.md §3). The cloned `llava`
package (raw/LLaDA-V/train) is added to `sys.path`; its dynamic import is unverified (blocked in this
workflow) — first smoke step. Fallback: transformers 4.45.2 in the same venv. No flash-attn (sdpa).

## §3. Data

### 3.1 Prompt sets
The four sealed benchmark sets of vispec_data/bench_data (manifest num_samples = 100 each): coco_caption
(COCO val2014 images, caption), docvqa (DocVQA val documents, question + answers in `info`), sqa
(ScienceQA with image, QCM-ALE problem in `problem`), textvqa (TextVQA val, question + 10 answers in
`info`). Images via `PromptSet.image(i)` (vispec/motivation/data.py:449-451). Groups for cross-fitting and
bootstrap: coco image id, docvqa `docId`, sqa `image_sha256`, textvqa `image_id`. The lossy dev splits
(vispec/lossy/prompts.py: sqa_lea_dev 400, docvqa_dev 250, coco17_dev 150) are the reserve for a GRAY
extension (§6) and for decision D3.

### 3.2 Prompt templates and windows (LLaDA-V chat wrapping, feasibility.md §5)
`conv_templates["llava_llada"]`, `tokenizer_image_token`, `process_images` with `image_sizes`.
| set | user text | window L | stop | official analogue |
|---|---|---|---|---|
| coco_caption | "<image>\n" + CAPTION_INSTRUCTION (data.py:82) | 128 | `<\|eot_id\|>` | caption demo: steps = gen = block = 128 (generate_demo.py:74-76) |
| sqa | "<image>\n" + scienceqa QCM-ALE text (data.py:337-355, SQA_ANSWER_INSTRUCTION :87) | 96 | `<\|eot_id\|>` | none at this length (official SQA is gen 2, evaluate.sh:36; 96 is the MathVista think window, :45) — reported, not compared (critique M4) |
| docvqa | "<image>\n" + question + "\nAnswer the question using a single word or phrase. /no_think" | 32 | `<\|eot_id\|>` | evaluate.sh:42 (gen 32, block 32, steps 16, no_think); paper DocVQA val 83.9 (2505.16933 Table 3) |
| textvqa | same wording as docvqa | 32 | `<\|eot_id\|>` | none published for LLaDA-V (literature.md 1.14) |
Short-answer mode replaces the OCR_INSTRUCTION long form of the lossy design so that ANLS / VQA accuracy
apply directly without the Qwen extractor (feasibility.md §5). The two short sets have horizons of at most
32 steps (and fewer with early EOS); they are the official regime and sanity sets. The sequential gates
(§6 G3 planning share, G4) use the two long sets (coco, sqa).

### 3.3 References
y*(p) = exact-mode sequential output (B0: one token per step, highest confidence; §4.1) of prompt p.
Every quality comparison is against y*, never against a cached output.

### 3.4 Quality criterion (one criterion for rules, classifier and oracles; resolves critique B2)
Scoring: vispec/lossy/metrics.py functions wrapped in vispec/dvlm/metrics.py (no change to the existing
module; `score_family("docvqa")` requires an extracted answer, metrics.py:184-187, so the wrapper passes the
normalised short answer through): sqa -> `sqa_letter` accuracy and letter key; docvqa -> ANLS
(`metrics.anls`) and normalised-answer key; textvqa -> VQA accuracy (min(#matching answers/3, 1) after the
standard normalisation) and normalised-answer key; coco -> CHAIR_i, CHAIR_s, recall via
`chair.ChairEvaluator` (annotations: COCO **val2014** instances + captions,
`vispec_data/dvlm/raw/coco2014_annotations/` (annotations_trainval2014.zip, sha256 031296bb…3f009); 91 of the
100 coco_caption prompts are val2014 images outside val2017, so the val2017 files of vispec_data/lossy_sets/coco17
cannot score them; the GRAY-1 coco17_dev prompts keep val2017) [CHANGED 12-07, §12 entries 1-2; was:
annotations vispec_data/lossy_sets/coco17/annotations] and the hallucinated / mentioned object sets.
- **Per-prompt harmless** h(p) = `metrics.harmless(family, score(y*), score(out))`: letter / normalised answer
  unchanged; coco: no new hallucinated object and no lost correctly mentioned object (metrics.py:203-214).
- **Aggregate non-inferiority of an arm vs B0** (paired prompt bootstrap, 2000 group resamples; wave 1 by
  point estimates, as lossy PREREG change 0): sqa accuracy >= -3 pts; docvqa ANLS >= -4; textvqa accuracy
  >= -4; coco CHAIR_i <= +1, CHAIR_s <= +3, recall >= -2; geometric-mean length within +-3 %; window-full
  (no EOS committed) rate <= +2 pts; **and harmless rate >= 1 - m_h with m_h = 3 pts (sqa, docvqa,
  textvqa) and 10 pts (coco; decision D2 — the CHAIR object criterion is strict on 128-token captions,
  while even refresh = 1 leaves 20 % of captions non-identical at the word level, 2607.29079 Sec 6.2)**.
- Token identity with y* is used only to build oracle trajectories and labels (§4.3, §5.2), never to gate
  (critique B2).

## §4. Rules and oracles (exact definitions; every one is a `select(state) -> set` in vispec/dvlm/policies.py or oracle.py)

Notation per step: M = masked positions before the stop position; c_i = x0_p[i] (probability of the argmax
token at i); y* = exact sequential reference; "at least one" = if the rule's set is empty, commit the single
position with the largest c_i (hook :432).

### 4.1 B0 — sequential reference
`select = {argmax_i in M of c_i}` (one token per step; the hook with `threshold=None, steps=gen_length`,
schedule 1 per step, :460-473). Defines y*(p) and NFE_B0(p) = number of committed tokens up to and
including `<|eot_id|>` (early stop).

### 4.2 Rule families (training-free; screened in cached mode, then the top configurations re-run in exact mode)
| id | rule | configs (screen grid, 12) |
|---|---|---|
| B1 top-k | the k largest c_i | k in {2, 4} |
| B2 threshold | {i : c_i >= tau}, at least one (Fast-dLLM, 2505.22618 Alg 1) | tau in {0.7, 0.8, 0.9, 0.95} |
| B2' factor | largest n with sorted c_(n) >= 1 - f/(n+1) for all m <= n, at least one; the released LLaDA-V rule (:427-439), larger f = more aggressive (2607.29079 Sec 5) | f in {0.5, 1 (official default, generate_demo.py:76), 2} |
| B3 EB-sampler | largest low-entropy prefix of M sorted by entropy with sum H - max H <= gamma (2505.24857 Eq 2) | gamma = 0.1 |
| B5 margin | {i : top1_i - top2_i >= m} | m = 0.5 |
| B6 left-to-right prefix | the longest run of leftmost masked positions each with c_i >= tau (gives the learned-order effect of 2512.09106 Sec 4.2 for free) | tau = 0.9 |
VRCD re-ranking (2605.25820 Eq 3-7) is added as one more config only if token-to-image attention is
available from the smoke test (§2.4); otherwise "not run" is recorded.

**Screening (cached mode, 100 prompts x 4 sets, 12 configs + cached B0).** Score of a config on a set:
mean NFE among configs whose harmless rate vs y* is >= (harmless rate of cached-B0 vs y*) - 3 pts, i.e. the
rule may not add harm beyond what the cache alone adds (2607.29079: cached outputs already differ from
exact ones at Jaccard ~0.42). Per set the two best-scoring configs plus the official default f = 1 (three
configs; the next best if f = 1 is among the two) are re-run in exact mode on all 100 prompts.

**H_q (exact mode, cross-fit).** On each half of the set (groups of §3.1 split by parity), choose among
{B0, the three exact configs} the non-inferior (§3.4, point estimates) config with the lowest mean NFE;
evaluate it on the other half; NFE_Hq = mean over both halves. B0 is always non-inferior, so H_q exists
and NFE_Hq <= NFE_B0. Deployment wall-clock of H_q is measured in cached mode (§5.7).

### 4.3 Hindsight oracles (upper bounds, not policies; require y*)
**O1 greedy lossless** (design A O1, design B O_safe):
```
S = {i in M : x0[i] == y*[i]}
if S: commit S
else: i* = argmax_{i in M} p_i(y*[i]); write y*[i*] (forced commit, counted; the only hindsight write)
```
Output is y* by construction, so "O1 output = y*" is not a check (critique M4); G0 instead checks that
replaying the logged O1 commit sets reproduces y* and that forced commits are rare (reported per set).
**O1+ replanning** (design A O1+, design B O_plan restricted to lossless): beam search over commit sets
with the greedy path always kept.
```
beam = [state0]; for t = 1..L:
  children = for each state: A = all safe positions (O1 step); B = the ceil(|safe|/2) safe positions with the largest c_i
             (A only when |safe| <= 1); forced commit as in O1 when safe is empty
  evaluate children (one forward each); keep the greedy chain (A-child of the greedy state) plus the 2 children
  with the fewest remaining masked positions (beam 3); stop at the first finished child -> NFE_O1+ = t
```
NFE_O1+ <= NFE_O1 by construction. Run on 60 prompts per long set (coco, sqa; the first 60 by index); the
planning share S = (NFE_O1 - NFE_O1+)/NFE_O1 on those prompts (gate G3). Not run on the short sets (<= 32
steps, mostly <= 10 after early EOS; "not measured" is recorded).
**O3 quality oracle (gating headroom; critique B2).** Per prompt, the fewest NFE among the harmless
observed trajectories: O1 (always), O1+ (where run), and each exact-mode rule configuration whose output is
harmless on that prompt. O3 is the routing oracle of lossy-B generalised with the lossless plan; it is
hindsight both in quality (knows which configs keep the key) and in commits (knows y*).
**O3-matched (sensitivity, reported).** O3 allowed to be non-harmless on the same fraction of prompts as
H_q, choosing the prompts with the largest saving.

### 4.4 Supervised surrogate: contraction-label classifier with DAgger (critique B3)
- Unit: (step, masked position) on exact-mode trajectories. Features: c_i, log c_i, entropy, top-2 margin,
  rank of c_i in M, |M|, step/L, position/L, offset from the leftmost masked position, left/right neighbour
  committed flags, distance to the nearest committed position, fraction committed, token class (digit /
  punctuation / EOS / other), per-step max and mean c, and (variant "+hidden") the 64-d hidden projection;
  "+attn" if available.
- Labels: **contraction** (2610.31576 Sec 3.3): positive iff i is in the oracle's commit set at that state,
  oracle = O1+ on the O1+ prompts, O1 elsewhere. The permissive "safe" label (x0[i] == y*[i]; 28.7 % of its
  positives are off-trajectory on text dLLMs, 2610.31576 Sec 3.3) is produced for the R1 readout only.
- Models: logistic regression and a 2-layer MLP (256 hidden, <= 0.2M params); trained on CPU; capacity is
  not the issue (2610.31576 Table 1: 300M hidden head < 300K confidence head).
- DAgger: round 0 = train on oracle-trajectory states; deploy with theta_0 chosen on the training half so
  that mean commits per step equal the oracle's; relabel every visited state with the O1 greedy rule (needs
  y* and that state's forward only; states where no masked position before the trajectory's stop lies inside
  y*'s support — positions beyond y*'s EOS, where y* has no token — get no label and are dropped, counted in
  runs/clf/train_r<k>.json [ADDED 12-07, §12 entry 2, amendment D]); round 1 = retrain on the union; deploy. Relabelling uses O1, not O1+
  (the beam would cost 6 forwards per visited step); the gap this leaves is bounded by S and reported.
- Deployment: commit {i : p_clf(i) >= theta}, at least one; theta in {theta_a, theta_b} = the two values
  on the training half whose mean commits per step bracket the oracle's; the final theta is chosen
  cross-fit by the H_q rule (non-inferior, lowest NFE). Quality criterion identical to H_q (§3.4).
- Capture_clf = (NFE_Hq - NFE_clf)/(NFE_Hq - NFE_O3), pooled over sets as sum of per-set mean differences
  (sets with NFE_Hq - NFE_O3 <= 0 contribute 0 to both sums).

### 4.5 O4 hindsight remask oracle (critique M1; long sets, 60 prompts each; decides the RL stage's action space)
Commits become revisable: a committed position whose token != y* may be re-masked (counted as a remask
event; no extra forward). Two variants:
```
O4-all: step 1 commits every position in M to its argmax; each later step re-masks all committed positions
        with token != y*, forwards once, commits all re-masked positions to argmax; stops when the window == y*
        (cap L steps -> "did not converge")
O4-c:   O1's safe set plus the c = 8 most confident unsafe positions each step; remask unsafe commits at the
        next step; same stop rule
```
[ADDED 12-07, §12 entry 3] O4-c's "O1's safe set" is O1's commit rule including its forced write: when the safe
set is empty, write y*[i*], i* = argmax p_i(y*[i]) over the masked candidates (counted as a forced write), plus
the c most confident other unsafe positions. Without it the run stalls whenever its own wrong tokens empty the
safe set (stage-0 smoke, sqa prompt 0: eight committed " the" fillers took the next safe set from 29 to 0 and the
run cycled after 42 forwards). With it every step that has a masked candidate commits >= 1 correct token, so O4-c
cannot cycle and converges within 2 x |support| steps (a step whose candidates are all visible wrong tokens only
re-masks them); steps beyond the cap L count as "did not converge".
Timing is fixed per variant [ADDED 12-07, §12 entry 2, amendment A]. O4-c: wrong tokens stay visible for one
forward and are re-predicted as masks at the next (`after_next_forward`; the TIPS / ReMaRL mechanism) — **this
arm decides G4**. O4-all is run under two timings and reported only: `same_forward` (the forward sees the wrong
tokens, which are then re-masked and re-committed from that same forward's argmax; it converges only if the
model revises a committed wrong token from the logits at its own visible position, which LLaDA's masked-token
loss never trains) and `after_next_forward` (2 NFE_O1 - 1 forwards by construction when O1 needs no forced
write). The sentence's literal order (re-mask before the forward) reproduces O1 step for step and is not run.
A run whose window repeats an earlier window cannot converge; it stops and counts at the cap L.
Reported: NFE_O4 / NFE_O1+, convergence rate, remask events per prompt, and the fraction of steps where a
wrong commit raised the next step's safe-set size vs O1 (the "context value" of a wrong token). Hindsight
only; it bounds what a TIPS/ReMaRL-style revisable policy could reach at zero quality loss.

### 4.6 Controls (G0)
anti-rule: the 4 least confident masked positions; random-2: two uniformly random masked positions
(seed 0). Exact mode, 50 prompts per set.

## §5. Readouts (reported; which ones gate is stated in §6)

5.1 **R1 ex-ante predictability.** Out-of-fold (group folds, 5-fold) AUROC and log-loss of the contraction
label and of the safe label with: c_i alone; all scalars; scalars + 64-d hidden; scalars + full 4096-d hidden
on the 8 sampled steps per prompt (logistic probe). Lossy-B calibration: hidden − scalar AUROC +0.120 /
+0.055 / +0.013 (sqa / docvqa / coco; summary.md). Readout only (critique B3a: a hidden-state advantage is
evidence for a supervised classifier with hidden input, not for RL).
5.2 **R2 classifier capture** (§4.4) — gates G3.
5.3 **R3 forced-wrong-commit census** (design A R3/R4; critique M2: readout, continuous outcomes). 40 prompts
per long set; on the B0 trajectory, at step s in strata {first 20 %, middle 60 %, last 20 % of NFE_B0},
commit the most confident position with x0 != y* and continue with B0; runs: early, late, early+late, and a
placebo (commit early the most confident safe position other than B0's own pick at that step) [CHANGED 12-07,
§12 entry 2, amendment B; was: "commit the most confident *safe* position early" — B0's pick is itself the most
confident safe position whenever it lies inside y*'s support, so the literal placebo reproduces B0; it is
recorded from the B0 trace without forwards, as a check]. A "mid" run (middle stratum) is also logged, reported
only. Outcomes: number of final positions != y*,
divergence length (later steps whose argmax set differs from the B0 trace), harmless(p). Compounding =
positions_differing(both) / (positions_differing(early) + positions_differing(late)); slope of
positions_differing on (NFE_B0 − s). Lossy-B calibration: 0.86 [0.79, 0.93] (0/1 harm).
5.4 **R4 stake and interaction.** Mean |S_t| for O1, O1+, H_q, classifier (tokens per step); fraction of
remaining masked positions whose argmax flips between consecutive forwards after a commit step (design B
§4 "interaction size"), from the B0 and O1 traces; share of oracle commits with c_i below H_q's threshold
(commits no threshold rule could make); Spearman correlation between the O1+ commit order and the
confidence order (design B §3 signatures 1-2, descriptive).
5.5 **R5 planning share** S = (NFE_O1 − NFE_O1+)/NFE_O1 — gates G3.
5.6 **R6 remask value** NFE_O4 / NFE_O1+ and convergence — gates G4 (branch).
5.7 **R7 deployment time.** Cached-mode wall-clock per prompt (prefill + steps, refresh 32) for B0, H_q and
the classifier policy (policy overhead measured; 2610.31576 Sec 3.5: ~1.5 ms/step for <= 7.5M params),
plus exact-mode wall-clock. NFE and wall-clock are both reported; gates use exact-mode NFE (= full forwards).
5.8 **R8 calibration against published numbers.** Cached f = 1, refresh 32 on 20 COCO prompts: tokens per
step (2607.29079: 1.055-1.254 for f = 0.1-0.9, Sec 5) and exact-vs-cached word Jaccard (0.41-0.42; refresh 1:
0.987, Table 3); docvqa ANLS of B0 (paper 83.9 on the full val set, 2505.16933 Table 3; ours is a 100-document
sample — reported, not gated).

## §6. Gates, thresholds, decision tree

Notation: Delta_1 = (NFE_Hq − NFE_O3)/NFE_Hq per set; capture_H = (NFE_B0 − NFE_Hq)/(NFE_B0 − NFE_O3) pooled
(sums of per-set means); capture_clf as §4.4; S as §5.5; all with group-bootstrap 95 % intervals (§7).
"Long sets" = coco, sqa. Point estimates decide unless a bound is named.

**G0 validity (fail = INCONCLUSIVE; fix and re-run, no outcome).**
(a) same-process B0 repeats byte-identical on >= 99 % of 10 prompts per set; (b) replaying the logged O1
commit sets reproduces y* on 100 % of prompts; (c) anti-rule fails non-inferiority on every set, and
random-2 is not both non-inferior and lower-NFE than H_q on any set (the criterion sees harm; lossy-B
caveat: COCO aggregate margins let anti4 pass — the harmless-rate margin is why it is in §3.4);
(d) forced writes of O1 <= 5 % of y*'s support tokens per set, the forced-step share reported beside it
[CHANGED 12-07, §12 entry 3; was: "forced commits of O1 <= 5 % of O1 steps per set"] (otherwise the lossless
oracle is not a decoding plan and G1 uses O3 without O1 — recorded); (e) R8 calibration within 2x of the published tokens/step
(reported; a larger deviation triggers a code review before any gate is computed).

**G1 headroom.** KILL (i) if Delta_1 < 15 % on all four sets. PASS if Delta_1 >= 30 % on >= 2 sets
including >= 1 long set, with the lower bound >= 15 % on those sets. Otherwise GRAY-1: extend O1+ to all
100 prompts of the long sets and add 60 coco17_dev prompts for B0 / H_q / O1 (~5.5 GPU-h, §9), recompute,
decide on the point. Why 15 %: ~10 % NFE saving breaks even for a <= 7.5M policy (2610.31576 Sec 3.5) plus
the policy's own non-inferiority slack. Why 30 %: a 1.43x saving, the order of the only published learned
gain over Fast-dLLM at a high accuracy target (1.56x [1.08, 2.10], 2610.31576 Table 27).

**G2 rule capture.** KILL (ii) if capture_H >= 0.85 pooled, or if NFE_Hq − NFE_O3 < 10 % of NFE_Hq on every
set where G1 passed. (Lossy-B used the same 0.85.)

**G3 supervised capture and planning share (resolves critique B3).**
- (iii-a) if capture_clf >= 0.85 pooled (the DAgger classifier takes the headroom: a per-step policy with
  the right labels is the method, as 2610.31576 found on text).
- RL candidate (continue to G4) if capture_clf < 0.60 AND S >= 10 % with lower bound > 0 on >= 1 long set
  (headroom the classifier cannot take coexists with a measured value of lookahead).
- otherwise GRAY-3: one more DAgger round with "+hidden" (and "+attn" if available) features and the
  O1+-relabelled states on the 60 O1+ prompts (round 2 = the round-1 training data plus the states visited by
  the round-1 evaluation deployments clf_r1a / clf_r1b on the half-h prompts — decoded by the half-(1-h)
  round-1 classifier, so no evaluation prompt enters the half-h classifier — relabelled by O1, with the 64-d
  hidden projection; the 60 O1+ prompts keep their O1+ contraction labels) [ADDED 12-07, §12 entry 2,
  amendment C]; recompute once. Then: capture_clf >= 0.85 -> (iii-a);
  capture_clf < 0.60 and S >= 10 % -> RL candidate; else (iv) **hindsight-only headroom**: neither a per-step
  classifier nor replanning explains the oracle's saving (the lossy-B pattern: AUROC 0.485); stop, report.
  The hidden-probe AUROC condition of design A is removed from the gate (critique B3a).

**G4 action-space branch (not a kill gate).** If O4-c (`after_next_forward`, §4.5) has NFE_O4 <= 0.8 x NFE_O1+
with convergence >= 90 % on a long set [CHANGED 12-07, §12 entry 2, amendment A: the deciding arm is named;
was: "NFE_O4"; the O4-all arms are reported only], the RL stage uses revisable commits at a fixed budget (headline "quality at a budget", TIPS /
ReMaRL regime, where RL beat supervised warm-up by +17.9 pp at T = 32, 2610.22099 Table 5); otherwise
monotone commits with a speed-aware reward (Apple regime). Decision D1 lets the user override the default.

**Decision tree.** G0 -> G1 -> G2 -> G3 -> G4 -> (iii-b). Outcomes: INCONCLUSIVE; (i) no headroom;
(ii) rule suffices; (iii-a) supervised classifier; (iv) hindsight-only; (iii-b) RL stage. R3 (census) and
R1 are reported with every outcome.

### 6.3 RL training design if (iii-b) (one paragraph; details design_b_rl.md §2 with the fixes below)
Frozen LLaDA-V as the environment; policy head <= 0.5M params over per-position scalars (c_i, entropy,
mask, step, relative position) and the 64-d hidden projection only if R1 showed it helps (Apple: a 300M
hidden head was worse, 2512.09106 Sec 4.4; ReMaRL uses a 64-d projection, 2611.22576 Sec 4.2); Bernoulli
per position; initialised by BCE imitation of the DAgger classifier of §4.4 (dUltra Sec 3.3 initialises
from Fast-dLLM decisions) so RL starts from the supervised surrogate and any gain over it is RL's.
Monotone branch: GRPO, group 8, greedy tokens (variance only from commit actions, 2512.09106 Sec 3.3),
multiplicative reward quality x (1 − steps/T)^alpha (Eq 3.1; the additive form was hacked, Sec 4.4),
advantage clipping against never-unmask collapse (2512.21446 Sec 3.5), per-reward normalisation and groups
filtered to >= 1 harmless sample (2603.13319 Sec 3.3), forced-unmask only at test time (Apple Sec 3.2).
Quality = harmless(p) x task score, with recall included for captions (critique m5: CHAIR alone rewards
omission). Revisable branch: fixed budget T = L/4, unmask + remask actions, occupancy calibration as TIPS
Alg 1. Data: lossy dev splits (sqa_lea_dev 400, docvqa_dev 250, coco17_dev 150) + 1-2k extra prompts;
~4 s per decode in cached mode -> 2-4k prompts x G8 ~ 18-36 GPU-h; evaluation on the 100-prompt sets
against H_q, the DAgger classifier and EB at matched NFE and matched wall-clock. Pre-registered RL gate:
NFE_RL <= 0.9 x NFE_clf at non-inferior quality on >= 2 sets (the supervised surrogate is the bar).

## §7. Statistics
- Unit = prompt; resampling unit = group (§3.1: coco image, docvqa document, sqa image hash, textvqa image).
  Paired group bootstrap, 2000 resamples, seed 0, percentile 95 % intervals, for every NFE difference, ratio,
  capture, share and quality delta. Quantities "pooled over sets" are ratios of sums of per-set means (NFE-
  weighted, so the long sets dominate; per-set values are always shown beside them).
- Cross-fitting: halves by group parity; configuration / theta chosen on one half, evaluated on the other,
  both directions averaged (lossy PREREG G2). The classifier's folds for R1 are 5 group folds.
- Non-inferiority in wave 1 by point estimates (lossy PREREG change 0: at N = 100 the harmless-rate SE is
  ~3 pts, so a 3-pt margin cannot be shown with a one-sided 97.5 % bound; interval widths are reported).
  There is no wave 2 inside this kill test; the RL stage, if reached, re-evaluates on the lossy test splits
  with the CI rule.
- Precision expected (to be replaced by measured SDs): paired NFE differences on coco (NFE_B0 ~ 100-120)
  with SD_diff ~ 15 give SE ~ 1.5 NFE at N = 100, so a 15 % headroom (~15 NFE) is resolved with margin; the
  planning share on 60 prompts (NFE_O1 ~ 30-50, SD_diff ~ 5) gives SE ~ 0.7 NFE, enough for the 10 % bar.
- No multiplicity correction: thresholds are fixed here, each GRAY extension runs at most once, and the
  decision tree is evaluated in order. Everything computed by `python -m vispec.dvlm.killtest` from the
  raw jsonl; any manual number in the report is marked as such.

## §8. Prior (before any GPU data)
P(INCONCLUSIVE needing a re-run) 0.05; P(i) 0.30; P(ii) 0.15; P(iii-a) 0.30; P(iv) 0.10; P(iii-b) 0.10.
- For (i): once rules and oracle are held to the same harmless criterion, a multi-token rule becomes
  admissible as H_q, and thresholds reach ~2 tokens/step at zero loss on other dVLMs (2604.06832 Sec 4.5;
  2603.01068 Table 4); the short sets have <= 10 decisions.
- For (ii)/(iii-a): a contraction-label classifier reproduced the learned frontier in semi-AR text
  (2610.31576 Table 27) and the RL policy tied Fast-dLLM there (2512.09106 Table 2); ViSpec's hindsight
  oracles were ex ante unpredictable (AUROC 0.485).
- For (iii-b): LLaDA-V's rule commits 1.05-1.25 tokens/step on captions (2607.29079 Sec 5) vs 4-10 on text
  dLLMs (2512.21446 Table 1), so raw headroom should exist; full-diffusion decoding at L = 96-128 is the regime
  where learned policies won on text; wrong commits propagate (25/50 substitutions, 2607.29079 Sec 9);
  remasking was worth 7-13 pp on text (2610.22099 App B.2).
- Design B's toy (toy_commit_dp.out: DP error 0.73 vs best threshold 1.55 at 2 vs 1.27 NFE) is an
  illustration of "which, not how many"; it assumes hubs are less confident than leaves and contains no
  feature-based classifier, so it is not evidence for RL over a classifier (critique M5); R4 measures the
  assumption.

## §9. Compute plan (GPUs 4-6 only; 0-3 belong to another user and are never selected)
Rules: `nvidia-smi` check before every launch; one process per GPU with `CUDA_VISIBLE_DEVICES` set
explicitly; batch 1; bf16 weights with fp16 autocast (§12 entry 1); sdpa; resume-safe jsonl per (set, arm, shard); COCO sharded over two GPUs
(`--shard k/2`); `nice -n 10`; CPU threads 4; the orchestrator waits while the 1-min load exceeds
0.75 x cores (lossy PREREG change 5). Per-forward times below are estimates (A6000 ~1.5-2x slower than the
RTX 6000 Ada of 2607.29079: 0.57 s per full forward there; feasibility.md §6) and are **re-measured in
the smoke test; N is then fixed by rule D4** (N = 100, cut to 60 on coco exact arms if the coco full
forward exceeds 1.0 s). Assumed: full forward coco 0.8 s, sqa 0.55 s, docvqa/textvqa 1.0 s; cached
incremental step 0.06 s; NFE_B0 coco ~120, sqa ~80, short sets ~9 (early EOS).

| stage | arm (mode, prompts) | GPU-h | cumulative |
|---|---|---|---|
| 0 smoke | import/load, timing, determinism, 5 prompts x 4 sets x all arms, R8 calibration (20 coco cached) | 3.0 | 3.0 |
| 1 | B0 exact + feature/hidden-projection dump, 100 x 4 | 4.4 | 7.4 |
| 1 | cached B0 (screening baseline), 100 x 4; controls anti-4 / random-2 exact, 30 x 4 | 1.4 | 8.8 |
| 2 | screening: 12 rule configs cached, 100 x 4 | 5.6 | 14.4 |
| 2 | exact re-run of 3 configs per set, 100 x 4 | 9.5 | 23.9 |
| 2 | O1 exact, 100 x 4 | 1.5 | 25.4 |
| -> gates G0, G1, G2 computable (exit (i)/(ii) here unless D5 = always) | | | |
| 3 | O1+ beam 3, 60 x 2 long sets (~4 forwards/step) | 3.0 | 28.4 |
| 3 | classifier: DAgger round-0 deploy 50 x 4, final 2 theta x 100 x 4 (exact) | 4.5 | 32.9 |
| 3 | O4 remask oracle, 2 variants, 60 x 2 long sets | 1.2 | 34.1 |
| 3 | census R3, 4 runs, 30 x 2 long sets | 2.7 | 36.8 |
| 3 | deployment timing R7 cached: H_q, classifier, 100 x 4 | 1.0 | 37.8 |
| GRAY-1 (conditional) | O1+ to 100 long-set prompts; coco17_dev 60 prompts B0 / H_q / O1 | ~5.5 | |
| GRAY-3 (conditional) | one more DAgger round (+hidden), deploy 100 x 4 | ~1.8 | |
Total ~38 GPU-h (25-55 with +-40 % forward time); gates G1/G2 after ~25 GPU-h; wall-clock ~13-15 h on 3
GPUs after the smoke test (coco ~20 GPU-h is split over two GPUs). Engineering (one person-week): day 1
import/load smoke, exact loop + logging, determinism and timing; day 2 rules, controls, O1, tiny-model tests,
freeze PREREG (code hash) and launch stage 1; day 3 screening launch, O1+/O4/census code, CPU killtest;
day 4 exact re-runs and O1, compute G0-G2; day 5 stage 3; day 6 G3/G4 and report; day 7 buffer and
adversarial review (as lossy-B review_20261130).

## §10. Implementation plan (new files only; no existing repository file is modified)
`vispec/dvlm/` (package; importing any module must not import setproctitle or change the process title):
- `model.py` — offline load of LLaDA-V from raw/ (sys.path insert of raw/LLaDA-V/train), prompt building
  for the four sets (§3.2), image processing, `forward(x_embeds, cache=None) -> logits, hidden`.
- `decode.py` — the generation loop of §2.4 with `CommitPolicy.select(state)`; exact and cached modes;
  per-step logging (jsonl + npz per prompt); replay mode (given commit sets) for G0(b).
- `policies.py` — B0, top-k, threshold, factor, EB, margin, L2R prefix, anti, random, classifier policy.
- `oracle.py` — O1, O1+ (beam), O3 (offline union), O4 variants.
- `census.py` — forced-wrong-commit runs (§5.3).
- `features.py`, `labels.py` — per-(step, position) features, contraction / safe labels, DAgger relabel.
- `train_clf.py` — logistic / MLP on CPU, group folds, theta selection.
- `metrics.py` — wrappers over vispec/lossy/metrics.py and chair.py: short-answer ANLS pass-through, VQA
  accuracy, harmless, non-inferiority with the §3.4 margins.
- `run.py` — GPU entrypoint (stages, `--set --arm --shard --gpu`, resume); `killtest.py` — CPU gates G0-G4
  and the decision tree, writes report/killtest.{json,md}; `report.py` — tables. Only `run.py`, `killtest.py`,
  `train_clf.py`, `report.py` carry `import setproctitle; setproctitle.setproctitle("JSH")` inside their
  `if __name__ == "__main__":` guard (AGENTS.md rule).
`tests/dvlm/` (CPU, `CUDA_VISIBLE_DEVICES=""`, run with the dvlm venv python): a tiny stand-in dLLM
(`tests/dvlm/tiny.py`: 2-layer bidirectional transformer, vocab 64, mask id 63, random init with seed, same
`forward(inputs_embeds) -> logits, hidden` interface) drives: `test_decode_loop.py` (termination; at least
one commit; stop-position exclusion; replay reproduces the output; exact == cached when refresh = 1 on the
tiny model), `test_policies.py` (the ported factor rule equals a line-by-line transcription of
fast_dllm_hook.py:427-445 on 200 random confidence vectors; threshold / top-k / EB / L2R on hand-made cases),
`test_oracle.py` (O1 output == y*; forced commits counted; O1+ NFE <= O1 NFE; O3 is the min over harmless
members; O4 converges on the tiny model), `test_labels.py` (contraction labels equal the oracle sets;
DAgger relabel uses only y* and the state), `test_metrics.py` (harmless for the four families; ANLS
pass-through; margins), `test_killtest.py` (synthetic jsonl reaching every leaf of the decision tree,
bootstrap determinism with seed 0), `test_resume.py` (sharded jsonl resume is idempotent),
`test_proctitle.py` (as tests/drafter_rl/test_t12_proctitle.py: importing every module neither imports
setproctitle nor changes the title; static check of guard placement).

## §11. Risks and limits
1. Single model (LLaDA-V) and one decoding family; LaViDa / Fast-dVLM not run (feasibility.md §1). A KILL
   says "on LLaDA-V"; the write-up states it.
2. 100 prompts per set; non-inferiority by point estimates (N too small for CI margins); COCO's object-set
   criterion is noisy (lossy-B: anti4 passed the aggregate margins) — the harmless-rate margin is the guard.
3. No training in the kill test except the small classifier; the RL stage's own success is not predicted
   by a PASS, only made possible.
4. Exact mode is not the deployment mode; the cached deployment time (R7) is reported, and a policy
   trained on exact-mode states may behave differently under the approximate cache (2610.31576 Sec 7:
   prefix caching cost the hidden-input policy up to 2 pp).
5. Per-forward time is an estimate; D4 fixes N after the smoke test; if the coco full forward exceeds
   1.5 s the budget is re-planned before stage 1 (logged in §12).
6. Dynamic import of the cloned model code under transformers 4.51.3 is unverified (fallback 4.45.2).
7. Precision: every arm runs the released numerics (bf16 weights, fp16 autocast, §12 entry 1); one bf16 repeat
   on 20 coco prompts (R8) shows the sensitivity; a non-deterministic tie would break G0(a).
8. O1+ with beam 3 and two child types under-estimates the lossless optimum; S is a lower bound on the
   planning value. O3 includes hindsight routing among rules (an upper bound no policy reaches).
9. The remask oracle is hindsight; it bounds the revisable regime but does not show a policy can reach it.
10. LOWN-style image skipping (99.6 % score at 35.3 % FLOPs, 2610.36671) is not composed; exact-mode NFE
    equals full-sequence FLOPs, so our saving is comparable to FLOPs-based numbers only at that sequence length.
11. Short sets (docvqa, textvqa, window 32, ~9 decisions) cannot show sequential effects; they are kept for
    the official regime and for the KILL direction.
12. The SQA prompt at window 96 has no official number; D3 may replace it by sqa_lea_dev (explain-then-answer).
13. Reviewers so far are LLM agents (literature, feasibility, two designs, one critique); no human review.
14. License: the LLaDA-V repository has no top-level LICENSE (train/LICENSE Apache-2.0); research use only.

## §12. Change log
0. 2026-12-07 02:46 UTC — draft v1 written from the five design files; no GPU data seen. Resolutions of the
   critique (design/critique.md):
   | item | resolution | where |
   |---|---|---|
   | B1 cache confound | all gated arms in exact mode (refresh 1 = full forward every step); cache only for screening and deployment timing; quality always vs exact y* | §2.3, §4.2, §5.7 |
   | B2 lossless gate auto-pass | one quality criterion (per-prompt harmless + aggregate non-inferiority + harmless-rate margin) for H_q, classifier and oracle; gating oracle O3; token identity only for labels | §3.4, §4.3, §6 G1 |
   | B3 G3 not decisive | G3 = DAgger contraction-label classifier capture (>= 0.85 -> iii-a; < 0.60 with planning share S >= 10 % -> RL candidate); hidden-probe AUROC removed from the gate (readout R1); outcome (iv) added | §4.4, §6 G3 |
   | M1 remask excluded | hindsight remask oracle O4 on the long sets; G4 is the action-space branch of the RL stage; D1 for the user | §4.5, §6 G4, §0.4 |
   | M2 G4 forced-commit census | demoted to readout R3 with continuous outcomes | §5.3 |
   | M3 cost | screening grid 12, N = 100, exact re-runs top-3 per set, staged with early exit after ~25 GPU-h, smoke timing fixes N (D4); "prefix KV shared across configs" dropped | §9 |
   | M4 settings | image tokens 1.1-3.7k; SQA window 96 reported without an official comparison (D3); short-answer ANLS pass-through wrapper; G0 "O1 = y*" replaced by replay + forced-commit checks; "f = 1 -> 1.0-1.6 tok/step" moved to calibration R8 | §2.1, §3.2, §3.4, §6 G0, §5.8 |
   | M5 numbers | Apple Table 4 quoted as Margin 45.9 / Fast-dLLM 38.7 / Ours 54.8 @ 27.1 and 48.3 @ 13.0; 1.05-1.25 attributed to LLaDA-V; toy relegated to illustration; NFE = FLOPs = wall-clock in exact mode, cached wall-clock reported | §1, §8, §2.3, §5.7 |
   | m1 hidden dump | 64-d projection + 8 full-hidden steps per prompt | §2.4 |
   | m2 fp16 | bf16 default, fp16 repeat on 20 coco prompts | §2.3, §5.8 |
   | m3 import | first smoke step, fallback 4.45.2 | §2.5, §11 |
   | m4 design B signatures | descriptive only (R4) | §5.4 |
   | m5 caption reward | recall term in the RL-stage reward | §6.3 |
   | m6 one-sided citation | both 2607.29079 signals quoted | §1 |
1. 2026-12-07 08:45 UTC — orchestrator, before the freeze; GPU data seen: the stage-0 smoke (one prompt per set:
   timing, determinism) and the port validation on coco_caption sample 0 (IMPLEMENTATION_NOTES.md S1-S7).
   - **Precision (D6 changed).** Both released loops compute under `torch.cuda.amp.autocast(enabled=True)`, i.e.
     fp16 on the bf16-loaded weights (modeling_llada.py:1317, fast_dllm_hook.py:196). With fp16 autocast our B0
     is byte-identical to the released plain loop (127 tokens); with bf16 autocast it diverges at token 100. Every
     arm therefore runs with bf16 weights and fp16 autocast (the released numerics); G0 adds the check "B0 equals
     the released plain loop on the smoke prompt". The D6 sensitivity repeat becomes **bf16** on 20 COCO prompts.
     Reason: fidelity to the published system and a bitwise anchor for every port; not chosen for any effect on a
     gated quantity (no rule, oracle or classifier comparison had been run).
   - **Environment.** `datasets==3.5.0` added to the dvlm venv (needed by the bench image pipelines,
     vispec/motivation/data.py:317); decoded pixels equal the main venv's on 20 images (S5).
   - **CHAIR annotations.** 91 of the 100 coco_caption prompts are val2014 images outside val2017; CHAIR uses the
     COCO 2014 instance annotations downloaded to raw/coco2014_annotations (analysis agent), not lossy_sets/coco17
     (§3.4 reads "val2014" from now on).
   - Single-prompt observation recorded for transparency, not used for any decision: on coco_caption sample 0 the
     O1 oracle reproduces y* in 9 forwards (B0 128, the hook's factor rule f = 1: 110 exact / 112 cached).
2. 2026-12-07 09:45 UTC — orchestrator, before the freeze. No GPU data beyond entry 1 (the stage-0 smoke had been
   launched at 09:33 but none of its outputs had been read). Sources: vispec_data/dvlm/IMPLEMENTATION_NOTES.md
   (DRV-1..DRV-15 driver readings, FIX-1..FIX-14 fixes), vispec_data/dvlm/review/review.md (adversarial review,
   14 defects, each reproduced by a check script), HANDOFF.md §0.
   - **Driver readings, accepted as the registered reading of this text.** NFE = forwards for every arm incl. B0
     (n_tokens reported beside it; DRV-1). Controls N = 50 (§4.6) and census N = 40 (§5.3) override the §9
     table's 30 (+~0.8 GPU-h; DRV-2). y* is B0's window cut at its first EOS for every consumer (DRV-3). Halves =
     sha1 parity of the §3.1 group key (DRV-4). Classifier: one per set and half, the MLP is deployed (logistic
     reported in R1); round 0 is deployed on its own half (first 25 prompts of each half = §9's 50 per set);
     round 1 on the other half with theta_a and theta_b (100 per set); the final theta by the H_q rule over
     {a, b, B0} (DRV-5). O3 members include B0 as a fallback (never lower than O1; DRV-6). R8 outside
     [1.055/2, 1.254 x 2] tokens/step is a G0(e) failure: INCONCLUSIVE until the code review (DRV-7). G0(f) (entry
     1) needs the anchor row coco_caption sample 0 (DRV-8, FIX-11). GRAY-1 decides on point estimates (DRV-9).
     G2's second condition is implemented literally and cannot trigger after a G1 pass (DRV-10). R7 timing arms
     and the O1 replay cost as DRV-14, DRV-15.
   - **Review amendments, applied in the text above.** A (§4.5, §6 G4; defect 2): each O4 variant has a fixed
     timing and G4 names its deciding arm; B (§5.3; defect 3): the R3 placebo commits the most confident safe
     position other than B0's own pick (the literal placebo is B0 itself; kept as a check); C (§6 GRAY-3; defect 4):
     round 2 adds the O1-relabelled states visited by the round-1 deployments on each half's own prompts (caveat:
     those states were visited by the other half's classifier; using the learner's own states would cost ~1 GPU-h
     more and is not done); D (§4.4; defect 1): states with no masked position inside y*'s support get no label
     and are dropped (counted); E (§2.1; defect 7): the mask id is excluded from the argmax only, not from the
     softmax normaliser. The census also logs a "mid" run (reported only).
   - **Decision on A (sub-question of D1): G4 is decided by O4-c `after_next_forward` only** (gate config
     `g4.arms = ["o4_c_after"]`; killtest.py default changed and its test updated before the freeze). Reasons:
     (1) O4-all `same_forward` can converge only through logits at a token's own visible position, which LLaDA's
     masked-token loss never trains (tiny model: 0/24 converged, 20/24 cycled, review.md defect 2); (2) O4-all
     `after_next_forward` costs 2 NFE_O1 - 1 forwards by construction, so it carries no information for the 0.8
     ratio; (3) `after_next_forward` is the TIPS / ReMaRL mechanism that the G4 text cites; (4) one deciding arm,
     no second chance at the branch. Both O4-all arms are run and reported. G4 remains a branch, not a kill gate;
     D1 (the RL stage's form) stays the user's.
   - Other review fixes (defects 5-14, FIX-5..FIX-14) change code, not definitions: O4 stops at the first
     repeated window (results identical on 144 tiny runs), replay divergence is recorded instead of crashing,
     atomic vocab_class write, WindowForward copies, R8 word Jaccard on lowercased alphabetic word sets (as
     2607.29079), fixed-theta capture readout (defect 12's weak leakage through the a/b/B0 choice is kept as
     registered and bracketed by this readout), CUDA_DEVICE_ORDER=PCI_BUS_ID.
   - §0.4 defaults kept: D1 monotone headline; D2 coco harmless margin 10 pts; D3 QCM-ALE wording, window 96;
     D5 stage 3 only if G1 and G2 pass. D4 is fixed from the stage-0 timing (next entry). Recorded as not run:
     token-to-image attention is not logged, so the VRCD config (§4.2) and the "+attn" features (§4.4) are not run.
3. 2026-12-07 10:15 UTC — orchestrator, before the freeze. GPU data seen: the stage-0 smoke (runs/smoke/: coco 2 full
   prompts + 1 partial — the GPU-4 job was stopped at 10:08 to free the GPU —, sqa 5, docvqa 5, textvqa 5; every
   arm), r8_bf16 on 20 coco prompts (runs/coco_caption/r8_bf16), and three diagnostics on GPU 6 (scratch scripts,
   not part of the kill test). No gated quantity was computed; smoke rows are never read by killtest.
   - **Smoke facts.** Exact forward per step: coco 0.65-0.67 s, sqa 0.41-0.58 s, docvqa 0.80-0.82 s (textvqa as
     docvqa) -> D4: N = 100 on every arm (coco < 1.0 s). Peak memory <= 25.5 GiB (one process per GPU). B0
     same-process repeats identical 13/13 (output and trajectory); B0 on coco sample 0 equals the released plain loop
     after FIX-7 (G0(f) anchor); O1 replay reproduces y* 13/13 (no ran_out); census B0-trace check 6/6, literal
     placebo = B0 6/6. r8_bf16 (cached f = 1, refresh 32, bf16): 1.216 committed tokens/step (G0(e) band
     0.53-2.51; published 1.055-1.254).
   - **Outputs fill the window on every set.** All B0 smoke outputs (13/13) and all 20 r8 captions end with the EOS
     at the last window position (coco and docvqa commit that EOS at step 1), so NFE_B0 = L (128 / 96 / 32), not
     the "~9 (early EOS)" assumed for the short sets in §9 (cost: ~+1 GPU-h). The released plain loop does the same
     under the official docvqa schedule (32 tokens in 16 steps, stop at `<|eot_id|>`) on 5/5 docvqa and 5/5 textvqa
     smoke prompts ("12:15\nRationale: ..."), so this is the model's behaviour in this regime, not a port error;
     the §3.4 short-answer key (first line) reads the answer before the rationale. One docvqa prompt (index 1)
     differs between our B0 (Fast-dLLM attention, exact mode) and the released plain loop (original attention) at
     32 steps: an fp16 near-tie between the two attention implementations; G0(f) anchors coco sample 0 only.
   - **O4-c amended (§4.5): O1's forced write when the safe set is empty.** On the smoke, O4-c without it cycled on
     8/8 long-set prompts (after 10-42 forwards) and O4-all same_forward cycled on 8/8 (the logits at a visible wrong
     token repeat it). Diagnostic (sqa 0): the all-mask argmax beyond the answer sentence is a run of " the" fillers;
     the 8 most confident unsafe positions were 6x " the", " in", " magnetic" (confidence 0.14-0.26); committing
     them took the next safe set from 29 to 0, and each one alone lowered it to 16-31. With the forced write (code:
     oracle.run_o4, ablation flag o1_forced; O4 rows log forced_commits; tests incl. a poison-context model), on the
     real model (GPU 6, 3 prompts): O4-c converged 3/3 at 33 / 32 / 44 forwards (15 / 11 / 15 forced writes) vs O1 4 /
     8 / 9; O4-all after_next_forward 15 / 17 (= 2 NFE_O1 - 1) and one cycle (sqa 0, where O1 needed a forced write).
     O4 is gated only in stage 3 (G4 branch).
   - **G0(d) re-based on tokens (§6).** O1 needs 4-13 forwards on the smoke prompts, not the 30-50 assumed in §7, so
     one forced write per prompt is 8-25 % of that prompt's steps while it is < 1 % of its tokens (smoke: forced
     steps 1/34 coco, 3/33 sqa, 1/20 docvqa; forced tokens 0.26 %, 0.62 %, 0.62 %; 4 of 5 forced writes in the last
     1-2 steps). The step share would drop O1 from O3 on sets where O1 is a decoding plan in every other respect, and
     would make O3 (the headroom reference) inconsistent with the O1 contraction labels the classifier learns
     (capture_clf could exceed 1 on such a set). G0(d) now compares forced writes with y*'s support tokens
     (killtest config `forced_token_max` 0.05; step share reported). Decided before any gated data.
   - **Launchers rebalanced** (IMPLEMENTATION_NOTES S10): every set sharded over all GPUs; no result depends on the
     sharding.
   - The r8_bf16 rows were produced by the code of 09:33; the decode / factor-rule / cached path they use is unchanged
     by this entry's edits (oracle.py O4, killtest.py G0(d), scripts, tests), so they are kept as the D6 readout.

Frozen 2026-12-07T10:19Z: code hash 2b9194a47e0d18f854d4a9036933e23dd527acc830b20826576f83b4ae4abf01 (vispec_data/dvlm/CODE_HASH.txt), gate config vispec_data/dvlm/gate_config.json 04a967f4b0ffeefa.
