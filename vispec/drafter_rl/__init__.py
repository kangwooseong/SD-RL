"""Drafter-RL gate experiment: training the ViSpec drafter (LLaVA-v1.6-Vicuna-7B target) with
supervised and policy-gradient objectives, PREREG_draft_v2.md with the 2026-12-01 reduced scope.

Modules of this package (CORE part; see API.md for signatures, shapes and invariants):
  drafter_io   strict load / save of the 17-key drafter checkpoint, frozen head and embedding
               loaders, checksums, fingerprints and the fp16 drafter canary
  features     teacher-forced target KV-path forward, the minimal fp16 feature cache, the
               label-mismatch log, the target canary and the feature-extraction entrypoint
  unroll       prefix pass, the inference-exact own-feature TTT unroll (code_map.md section 4.3
               mask) and the chunked LM head (logsumexp + gather + top-k, recomputed in backward)

Libraries never import setproctitle; only entrypoints set the process title, inside their
__main__ guard. Importing this package touches no GPU.
"""
