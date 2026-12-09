"""dVLM commit-policy kill test (vispec_data/dvlm/PREREG_draft.md).

Modules (importing any of them never imports setproctitle or touches a GPU):
  decode    the generation loop of PREREG section 2.4 (StepState, CommitPolicy, Decoder, decode, replay, logs)
  policies  the training-free rules of section 4.1/4.2/4.6 and the ClassifierPolicy wrapper of section 4.4
  model     offline LLaDA-V loading, prompt building for the four sets (section 3.2), the Forward interface
See vispec/dvlm/API.md for the state object, the policy interface, the log format and the tiny-model recipe.
"""
