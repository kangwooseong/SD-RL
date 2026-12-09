# Kill test for direction B (lossy acceptance) — pre-registration

Written 2026-11-29 before any wave-1 GPU data. The code hash and the file hash are appended by the
launcher (`CODE_HASH.txt`). Any change after the first wave-1 result is logged at the bottom with a reason.

## Question
Can a learned acceptance policy (RL) make ViSpec (LLaVA-1.6-Vicuna-7B + ViSpec draft) decode
meaningfully faster than lossless ViSpec at non-inferior quality, beyond what simple rules and a
supervised judge achieve? Outcomes:
- (i) G1 fails → stop direction B (no headroom).
- (ii) G2 or G3 fails → no RL (a rule or a probe is enough).
- (iii-a) only G4 fails → a supervised judge (AutoJudge-style) is the method; the RL framing ends.
- (iii-b) all pass → RL stage.

## Prompt sets (vispec/lossy/prompts.py; disjoint from the 100-prompt benchmark sets, split by image / document)
| set | source | prompt | wave-1 dev N | oracle N | wave-2 test N |
|---|---|---|---|---|---|
| sqa_lea | ScienceQA val with image | QCM + "explain, then finish with 'The answer is (X).'" | 400 | first 200 | 1000 |
| sqa_ale | same problems | benchmark QCM-ALE (answer first), answer-region guard | – | – | 300 (secondary, not gating) |
| docvqa | DocVQA val, docs not in the benchmark | question + "Please answer with an explanation." | 250 | first 100 | 400 |
| coco17 | COCO val2017 | benchmark detailed-caption prompt | 150 | first 100 | 300 |
The 100-prompt benchmark sets and all pilot data are calibration only.

## Decoding
T=0, batch 1, fp16, max_new_tokens 512; every output is truncated at the first EOS and at 512 tokens before
any metric. Acceptance mode: frontier-chain (accept.py) for every lossy method; one Guard for every method:
no lossy EOS / EOS replacement / padding, no lossy token that is (or replaces) a single capital letter or
contains a digit; answer-region guard only for sqa_ale.

## Wave 1 (dev)
Timed sweep (idle GPU checked before every prompt, per-prompt shuffled config order, 3 warm-ups), configs:
- lossless: exact@3x30 (reference), exact@5x40, exact@7x50, never@7x50 (judge-path overhead);
- heuristics at 7x50, two thresholds per family: ratio0.3, ratio0.1; kl1, kl2 (JuDi KL(target||draft),
  strict when p_top1 > 0.9); fly0.3, fly1 (entropy gate + exact child); visual0.1v0.43, visual0.1v0.51
  (LVSpec relevance, ratio 0.1 below the relevance cap); top2, top3; typical0.09, typical0.3;
  random0.1, random0.3 (placebo relaxation);
- controls: anti4@7x50 (four known-bad swaps), top100000@7x50 (accept all allowed).
plus ratio0.3@5x40 and ratio0.1@5x40.
B* = the budget (5x40 or 7x50) whose best non-inferior ratio config has the higher per-token decode speedup
on the first 100 dev prompts of each set (pooled over sets). The oracle and census start at 7x50 in parallel
with the sweep (the pilot favoured the deeper tree); if B* = 5x40 they are re-run at 5x40 and only the
5x40 results enter the gates.
Oracle at B* (cumulative, batch 8 with halving/doubling, cap 150 generations, keep rule: same fidelity key as
the in-process lossless reference at B*, cycles per token not higher than the current trajectory, length
within ±10 % of the reference, no new 512 cap hit). Census at B* on the oracle prompts: one forced single
swap per output-position stratum [0,16) [16,64) [64,256) [256,∞), a lossless numerics placebo at
total_token+1 and a same-process repeat on every 10th prompt.

## Metrics
- Speed: per-token decode time (decode seconds after prefill+first tree / truncated tokens), pooled over
  prompts; speedup = reference per-token time / method per-token time, vs exact@3x30 on the same prompts.
  Oracle speed from the cost model: cycles × median decode-seconds-per-cycle of exact@B* (plus the measured
  judge overhead per cycle). Per-request wall time is reported, not gated.
- Fidelity keys: sqa_lea final letter; docvqa extracted short answer (Qwen2.5-7B-Instruct, normalised);
  coco17 set of hallucinated CHAIR objects.
- Quality: sqa_lea accuracy and letter fidelity; docvqa ANLS; coco17 CHAIR_i, CHAIR_s, recall; geometric-
  mean length ratio and 512-cap rate everywhere.
- Non-inferiority (paired prompt bootstrap, one-sided 97.5 %): sqa_lea accuracy −3 pts and letter fidelity
  −3 pts; docvqa ANLS −4 pts; coco17 CHAIR_i +1 pt, CHAIR_s +3 pts, recall −2 pts; geometric-mean length
  within ±3 % (CI within ±5 %); 512-cap rate +2 pts at most. (Wave 1 with dev N is indicative; wave 2 decides.)

## Gates (computed once per wave by vispec/lossy/killtest.py)
- G0 validity (failure = INCONCLUSIVE, not kill): never@B* tokens bitwise equal to exact@B* on 100 %;
  same-process repeats ≥ 99 % identical; judge-path overhead ≤ 2 % per cycle; anti4 harm clearly above the
  placebo and accept-all failing non-inferiority (the metrics see harm); random relaxation not better than H
  by more than noise.
- G1 headroom: O = oracle per-token decode speedup vs exact@3x30. KILL (i) if O < 12 % on all of sqa_lea,
  docvqa, coco17; PASS if O ≥ 18 % on ≥ 2 sets with lower bound ≥ 12 %; otherwise double the oracle N once
  and decide on the point estimate.
- G2 capture: H = best non-inferior heuristic at B* (thresholds chosen on the other half of the prompts).
  KILL RL if H ≥ 0.85·O or O − H < 4 pts pooled.
- G3 learnability: out-of-fold AUROC for harmful swaps (oracle single-decision tests + census), probe on
  hidden states + scalars minus the best scalar model (dlogp, logp, top_logp, entropy, rank, depth, pos, KL,
  visual relevance, guard class) ≥ 0.05 with lower bound ≥ 0.02 on ≥ 2 sets; in wave 2 the probe judge must
  beat H by ≥ 3 pts decode speed at non-inferior quality.
- G4 sequentiality: history features (lossy tokens so far / in the last 32 positions, summed dlogp) cut the
  out-of-fold log-loss by ≥ 2 % (CI excludes 0), or cumulative harm ≥ 1.5× single-swap harm at matched features.

## Seeds and splits
prompts.py seed 0; sweep order seed 0; census draws seed 0; RandomJudge seed 0. Cross-fitting folds by
prompt index parity.

## Changes after registration
0. 2026-11-29, before any wave-1 data (clarification of the wave-1 role): at dev N the one-sided CI
   bounds cannot show non-inferiority even for a harmless config (sqa_lea N=400: paired SE ~1.6 pts vs a
   3-pt margin), which would understate H and bias G2 toward continuing. Wave 1 therefore selects
   non-inferior configs by POINT estimates (killtest --noninf point; thresholds still cross-fitted);
   wave 2 on the test sets uses the one-sided 97.5 % bounds (--noninf ci) for the final decision.
1. 2026-11-29, before any wave-1 data: the sqa_lea smoke (50 problems, lossless 3x30) failed the planned
   "accuracy within 5 pts of ALE" criterion for every answer-last wording tried (ALE 64 %; answer-last
   52-56 %, final letter parsed in 96-98 %): LLaVA-1.6-7B answers ScienceQA worse when it reasons first.
   Decision: keep sqa_lea as the reasoning-first fidelity testbed (gates use fidelity and accuracy deltas
   vs the lossless sqa_lea run, never absolute accuracy), with the instruction 'Please explain your
   reasoning step by step first. At the end, write your final answer as "The answer is (X)." where X is
   the letter of the correct option. Answer:' (parse 98 %, accuracy 52 %, median 159 output tokens: the
   longest reasoning, i.e. the most decisions to test). sqa_ale (answer first, guarded) stays secondary.
2. 2026-11-29, before any wave-1 data (end-to-end smoke only): "harmless" for coco17 is no new hallucinated
   CHAIR object and no lost correctly mentioned object (metrics.harmless), instead of an identical
   hallucination set, which counted the removal of a hallucination as harm. sqa_lea / docvqa keep key
   equality. The oracle keep rule, census labels and G3 labels all use metrics.harmless.
3. 2026-11-29 10:25 UTC, after the first 30/22/7 sweep prompts of sqa_lea/docvqa/coco17 (speed only, no
   quality looked at for docvqa/coco): every set shows ratio@5x40 faster than ratio@7x50 and lossless
   7x50 3-10 % slower than 3x30. The oracle and census therefore start at the provisional B* = 5x40
   instead of 7x50. The pre-registered B* rule (first 100 prompts per set, non-inferior ratio configs) is
   still applied; if it picks 7x50, oracle and census are re-run at 7x50 and only those results count.
4. 2026-11-29 10:45 UTC, after the independent module reviews, before any sqa_lea sweep / census / oracle
   and before any quality of the running docvqa/coco17 sweeps was scored:
   - sqa sets re-split with visual groups (re-rendered copies of one picture grouped; 66 groups had crossed
     the benchmark / smoke / dev / test buckets). Only 79 of the 400 sqa_lea_dev prompts are unchanged;
     the earlier sqa calibration (kt_bstar, the LEA smoke) used the old selection.
   - metrics fixes: answer-last parser reads "the correct option is (X)" / "answer to ... is X" (lossy
     paraphrases were scored as unparseable), linear-time regexes, DocVQA extractor batch size 1 online
     and offline (batch mates changed 8 of 477 answers), census extraction reads the new format.
   - CHAIR: the category "orange" is dropped from mentions and ground truth (55 of the first 62
     hallucinated mentions were the colour).
   - G3 folds and G2 cross-fitting halves are formed by image / document group (sqa image_group, docvqa
     UCSF document, coco17 image) instead of by prompt.
   docvqa/coco17 sweeps (prompts identical under old and new code) continue unchanged.
5. 2026-11-29 12:15 UTC: between about 11:45 and 12:11 UTC analysis processes (killtest runs of mine and of a
   code-review workflow, each with ~40 BLAS threads) drove the node to load ~185 on 128 cores. The lossless
   per-cycle decode time of the running sweeps (sqa_lea_dev, coco17_dev) rose 17-30 % in that window; the
   docvqa_dev sweeps had finished before it. Rule (fixed before looking at any quality or speedup of these
   rows): in every sweep file, rows whose lossless mean ms/cycle (exact@3x30, exact@5x40, exact@7x50) exceeds
   1.08 x the median of the first 60 rows of that file are moved to a quarantine file and re-timed by a new
   sweep process; only re-timed rows enter the speed analysis. killtest now caps its threads at 4 and timed
   prompts wait while the 1-min load exceeds 0.75 x cores; new sweep rows record time and load.
6. 2026-11-29 13:00 UTC, after an adversarial review of killtest.py (26 findings, 22+ verified). Disclosure:
   before these fixes, interim oracle numbers were seen (my 12:13 cycles-per-token check: sqa_lea +10.9 %,
   docvqa +12.0 %, coco17 +9.4 % vs lossless at 5x40; the reviewers' snapshot O ~ +8 / +5 / +17 %), and the
   docvqa sweep table (no oracle-vs-heuristic comparison). The fixes implement the registered text, they do
   not move any threshold:
   - the registered cross-set decision is now computed (G0 -> INCONCLUSIVE; G1 all/>=2/gray rule; G2 pooled
     over the three sets; G3 on >= 2 sets; outcome mapping);
   - oracle/census lines are used only at --budget (filter before dedup); the B* rule is computed and
     reported. Resolution of the rule as registered: when it is undefined in a set (no non-inferior ratio
     config at a budget) that set does not vote; if no set votes, or the pooled difference is < 1 pt, the
     provisional 5x40 is kept (5x40 is the budget most favourable to the oracle: lossless and lossy configs
     are faster at 5x40 than at 7x50 in every set);
   - G1 cost model = median exact@B s/cycle over the oracle prompts (registered wording); the per-prompt cost
     is reported as a sensitivity;
   - G2: H >= 0 (lossless exact@3x30 is always available and non-inferior); a cross-fitting half without a
     non-inferior threshold decodes lossless instead of the family being dropped; scope = heuristics at B as
     registered, the all-budget H is reported, not gating;
   - G0: missing repeat data no longer passes; census numerics placebo and random relaxation reported;
     anti4 compared with lossless at its own budget;
   - G3 baseline = best of (all-scalar logistic regression, best single scalar chosen on the training
     folds), re-selected inside every group-bootstrap replicate; token-class features added;
   - G4a: summed-dlogp history feature added, group bootstrap, only the cumulative direction (positive
     coefficient of lossy-tokens-so-far) can pass; G4b counts every decision the oracle resolved (not only
     single tests reached through failed batches), prompts weighted like the census; both pooled over sets;
   - cap-rate check uses its bootstrap bound in ci mode.
7. 2026-11-30 05:10 UTC (amended 05:45 and 06:15 UTC with the ci_mode run of 05:15-05:23, the
   `review_20261130/verify/` re-derivation of 05:15-05:40 and the `summary_check/` pass of 05:50-06:10),
   after the final wave-1 computation (04:20 UTC, `report/killtest.{md,json}`; the
   12:12 interim report is kept in `report/interim_20261129_1212/`). Log only; no rule or threshold changes.
   Outcome as registered: (i) stop direction B (G0 pass; G1 KILL with O = +8.2 / +4.9 / +11.9 % on sqa_lea /
   docvqa / coco17; G2 not triggered; G3 one set; G4 fail).
   - Quarantine (change 5) was applied once and the flagged rows were re-timed. A dry run on the final files
     flags 7 sqa rows at 1.080-1.109 x the head median: 6 are re-timed rows with recorded 1-min load 3-9
     (limit 96); 1 (11506, an original row) is at 1.0801 x of the final head median but was at 1.0796 x
     when the rule was applied (two head rows were quarantined, moving the head median from 41.81 to 41.79
     ms/cycle). All 7 kept: the rule is applied once. Without them: sqa O +8.24 % [7.1, 9.4] (vs +8.18 %),
     H 0, decision unchanged (`review_20261130/excl7_sensitivity/`).
   - Three sqa oracle lines (samples 12315, 16457, 3581 = split indices 0-2; `oracle.jsonl`,
     `oracle.0of2.jsonl`, `oracle.1of2.jsonl`) were written 10:41-10:44 UTC, i.e. before the parser fix of
     change 4, whose text says no sqa oracle had run. They are the only oracle records for those samples and
     are kept (1.5 % of the sqa_lea G1 prompts).
   - A red-team review (three angles plus a synthesis; scripts and outputs in `review_20261130/`) did not
     overturn the outcome but weakened its stated reason. An independent re-derivation from the raw data
     (`review_20261130/verify/`) corrected two of the review's figures (per-swap cycle_gain is recorded for
     the whole cycle, so swaps sharing a cycle were double-counted). Reported, not gating: (a) G1 is
     borderline on coco17 (11.93 % vs 12 %); (b) the oracle's cost rule ("cycles per token not higher than
     the current trajectory") harvests continuation noise: the immediate effect of the kept swaps (each cycle
     counted once) explains 45 / 46 / 53 % of the oracle's cycle gain, so the causal O is +2.3 % [1.4, 3.3] /
     -0.9 % [-2.6, 1.0] / +6.6 % [5.3, 7.9]; (c) 70-80 % of the oracle's rejected single-decision tests fail
     only the cost or the +-10 % length rule; per-prompt-harmless variants with relaxed length / key rules
     (which still pick each prompt's lowest observed cycles per token, i.e. hindsight speed) give about
     9-12 / 6-10 / 12-14 % (GRAY); a per-prompt routing oracle judged by the aggregate point margins gives
     16.7 / 13.5-15.0 / 20.1-20.2 % without per-prompt speed (GRAY) and about 20 % on all three sets with it
     (PASS level; fixed-assignment lower bounds 17.5 / 13.8 / 19.2 %); most of that headroom comes from
     knowing per prompt which config keeps the answer (hindsight quality); (d) under any of these readings
     the tree still ends at (ii) (G3 one set, G4 fail); (e) the sign of the continuation effect is not predictable at
     decision time (pooled out-of-fold AUROC 0.485 [0.455, 0.517] with scalars, 0.509 [0.477, 0.543] with
     hidden states). With the wave-2 CI margins applied to the dev data, no lossy config is both non-inferior
     and faster than exact@3x30 (`review_20261130/ci_mode/`; H = 0 on all sets, same outcome).
   - Wave 2 is not run: (i) and (ii) exit early, and no branch can reach (iii-b) because G4 fails.
