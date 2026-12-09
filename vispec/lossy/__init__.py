"""Lossy (judge-based) acceptance for ViSpec, direction "B" of the SD-RL project.

accept.py   judges and the patched tree verification (greedy decoding only)
metrics.py  task scores of a generated answer (ScienceQA letter, TextVQA/DocVQA answer match)
run.py      GPU entrypoint: judge sweep (speed + quality) and forced-swap census
report.py   CPU analysis of the GPU results (kill-test gates)
"""
