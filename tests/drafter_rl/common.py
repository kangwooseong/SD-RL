"""Shared CPU fixtures for tests/drafter_rl: the tiny ViSpec model of tests/motivation/tiny.py in
fp32, a token-only stand-in for a prompt set, sequences with an optional fake image run, the
drafter-only tree replay, and a PASS/FAIL runner. Importing this module hides the GPUs
(CUDA_VISIBLE_DEVICES="") and switches the Hugging Face libraries to offline mode; it never
imports setproctitle and is not a test script.

Public API
  REPO_ROOT                                   repository root (inserted into sys.path)
  TASKS, VOCAB                                the four task names; the tiny vocabulary size (24)
  tiny_model(seed=0, **build_kwargs)          memoised fp32 CPU SpecModel at budget 3x30, one thread
  TinyPrompts(name, n, seed=0, vocab=VOCAB, eos_token_id=1)
                                              prompt-set stand-in: len, name, sample_id(i), sample_ids(),
                                              task(i), meta(i), build_inputs(i, model_path=None, device=None)
                                              -> {"input_ids": [1, 12 + i % 5]} (no image)
  Sequence                                    ids [1, N] long, n, merged [1, N, H] fp32, image_mask [1, N] bool,
                                              h [1, N, H] fp32 (zeros at pairs the drafter never reads),
                                              response list[int], sample (features.FeatureSample, fp32)
  make_sequence(model, prompt_seed=0, prompt_len=24, n_new=41, image_span=None, vision_seed=1)
                                              greedy target continuation (no cache, no tree mask) + teacher-forced h
  replay_trees(model, seq, dmax=7)            drafter-only replay of topK_genrate at every root n..N-2 with every
                                              candidate kept: list of {root, tokens [C], scores [C], parents [C]}
  greedy_path_scores(capture, ids, top_k)     [(level, cumulative score)] of the greedy path inside one capture
  tmp_dir()                                   TemporaryDirectory (under $DRAFTER_RL_TMP when set)
  run_tests(tests, argv=None)                 tests = [(name, fn)] or a module namespace (every test_* callable,
                                              sorted by name); prints "PASS name" / "FAIL name"; returns the exit code
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ.setdefault(_var, "1")

import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from typing import List, Optional, Tuple  # noqa: E402

import torch  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tests.motivation import tiny  # noqa: E402
from vispec.drafter_rl import features  # noqa: E402

TASKS = ("coco", "sqa", "textvqa", "docvqa")
VOCAB = 24
_models = {}


def tiny_model(seed: int = 0, **build_kwargs):
    """Shared fp32 CPU tiny SpecModel per (seed, kwargs), back at budget 3x30, nothing attached."""
    tiny.limit_threads(1)
    key = (seed, tuple(sorted(build_kwargs.items())))
    if key not in _models:
        _models[key] = tiny.build_tiny_spec_model(seed=seed, dtype=torch.float32, **build_kwargs)
    model = _models[key]
    layer = model.spec_layer
    assert getattr(layer, "rl_controller", None) is None and "topK_genrate" not in layer.__dict__
    tiny.set_budget(model, 3, 30)
    return model


class TinyPrompts:
    """Token-only stand-in for a prompt set (what gen_greedy / features read): sample ids, task
    names cycling through TASKS, small metadata and random text prompts without an image."""

    def __init__(self, name, n, seed=0, vocab=VOCAB, eos_token_id=1):
        self.name = str(name)
        self.n = int(n)
        self.seed = int(seed)
        self.vocab = int(vocab)
        self.eos = int(eos_token_id)

    def __len__(self):
        return self.n

    def task(self, i):
        return TASKS[int(i) % len(TASKS)]

    def sample_id(self, i):
        return f"{self.name}-{self.task(i)}-{int(i):04d}"

    def sample_ids(self):
        return [self.sample_id(i) for i in range(self.n)]

    def meta(self, i):
        return {"dataset": self.name, "sample_id": self.sample_id(i), "task": self.task(i), "index": int(i)}

    def build_inputs(self, i, model_path=None, device=None):
        ids = tiny.random_prompt(self.seed * 1000 + int(i), 12 + int(i) % 5, self.vocab, self.eos)
        return {"input_ids": ids if device is None else ids.to(device)}


@dataclass
class Sequence:
    ids: torch.Tensor
    n: int
    merged: torch.Tensor
    image_mask: torch.Tensor
    h: torch.Tensor
    response: List[int]
    sample: "features.FeatureSample"

    @property
    def N(self) -> int:
        return int(self.ids.shape[1])


def make_sequence(model, prompt_seed: int = 0, prompt_len: int = 24, n_new: int = 41, image_span: Optional[Tuple[int, int]] = None, vision_seed: int = 1) -> Sequence:
    """Random prompt (+ a fake image run at positions [a, b) with seeded random "vision" embeddings),
    the target's greedy continuation of n_new tokens (full recompute, no KV cache, tree mask off), and
    the teacher-forced features of features.teacher_forced in fp32."""
    base = model.base_model
    table = base.model.embed_tokens.weight.detach()
    eos = model.tokenizer.eos_token_id
    ids = tiny.random_prompt(prompt_seed, prompt_len, model.vocab_size, eos)
    merged = table[ids].clone()
    image_mask = torch.zeros(1, prompt_len, dtype=torch.bool)
    if image_span is not None:
        a, b = image_span
        if not (0 < a < b < prompt_len):
            raise ValueError("image_span must lie strictly inside the prompt")
        image_mask[0, a:b] = True
        gen = torch.Generator().manual_seed(int(vision_seed))
        merged[0, a:b] = torch.randn(b - a, table.shape[1], generator=gen)
    left_behind = getattr(base.model, "tree_mask", None)
    base.model.tree_mask = None
    out_ids: List[int] = []
    cur = merged
    try:
        with torch.no_grad():
            for _ in range(int(n_new)):
                logits = base(inputs_embeds=cur, use_cache=False).logits[0, -1].float()
                nxt = int(torch.argmax(logits))
                out_ids.append(nxt)
                cur = torch.cat((cur, table[nxt][None, None]), dim=1)
    finally:
        base.model.tree_mask = left_behind
    sample = features.teacher_forced(
        model,
        {"input_ids": ids},
        out_ids,
        prompt_embeds=merged if image_span is not None else None,
        image_mask=image_mask[0] if image_span is not None else None,
        store_dtype=torch.float32,
    )
    full_ids = torch.cat((ids, torch.tensor(out_ids, dtype=torch.long)[None]), dim=1)
    return Sequence(
        ids=full_ids,
        n=prompt_len,
        merged=cur,
        image_mask=torch.cat((image_mask, torch.zeros(1, n_new, dtype=torch.bool)), dim=1),
        h=sample.full_h(),
        response=out_ids,
        sample=sample,
    )


def replay_trees(model, seq: Sequence, dmax: int = 7) -> List[dict]:
    """Drafter-only replay (code_map.md section 3.4): topK_genrate at every root p = n..N-2 on the
    teacher-forced h, with FullTreeHooks so that every candidate of every expansion is kept."""
    layer = model.spec_layer
    head = model.base_model.lm_head
    hooks = tiny.FullTreeHooks(layer.top_k, dmax)
    has_image = bool(seq.image_mask.any())
    captures = []
    n, N = seq.n, seq.N
    with tiny.attached(model, hooks):
        layer.reset_kv()
        for p in range(n, N - 1):
            if p == n:
                out = layer.topK_genrate(
                    seq.h[:, :n],
                    seq.ids[:, : n + 1],
                    head,
                    None,
                    inputs_embeds=seq.merged[:, :n] if has_image else None,
                    image_mask=seq.image_mask[:, :n] if has_image else None,
                )
            else:
                out = layer.topK_genrate(seq.h[:, p - 1 : p], seq.ids[:, : p + 1], head, None)
            captures.append(
                {
                    "root": p,
                    "tokens": out[0][0, 1:].detach().clone(),
                    "scores": hooks.scores,
                    "parents": tiny.tree_parents(out[2], out[3]),
                }
            )
    layer.reset()
    return captures


def greedy_path_scores(capture: dict, ids: torch.Tensor, top_k: int) -> List[Tuple[int, float]]:
    """Walk the greedy path z_{p+1}, z_{p+2}, ... inside one full capture: level k is found when a
    candidate with that token hangs below the level-(k-1) greedy node (root for k = 1)."""
    seq = ids.reshape(-1).tolist()
    p = int(capture["root"])
    tokens, scores, parents = capture["tokens"], capture["scores"], capture["parents"]
    out = []
    parent_node = 0
    level = 1
    while p + level < len(seq):
        want = seq[p + level]
        hits = [c for c in range(tokens.numel()) if int(parents[c]) == parent_node and int(tokens[c]) == want]
        if not hits:
            break
        assert len(hits) == 1, "a node's children carry distinct tokens"
        c = hits[0]
        out.append((level, float(scores[c])))
        parent_node = c + 1
        level += 1
    return out


def tmp_dir():
    base = os.environ.get("DRAFTER_RL_TMP")
    if base:
        os.makedirs(base, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=base or None)


def run_tests(tests, argv=None) -> int:
    """Run the tests (a [(name, fn)] list, or a module namespace whose test_* callables are run in
    name order), optionally filtered by substrings in argv. Prints one "PASS <name>" or
    "FAIL <name>" line per test and a summary; returns 1 if any test failed."""
    if isinstance(tests, dict):
        tests = sorted((name, fn) for name, fn in tests.items() if name.startswith("test_") and callable(fn))
    argv = list(argv or [])
    if argv:
        tests = [(name, fn) for name, fn in tests if any(a in name for a in argv)]
    failed = []
    t_all = time.time()
    for name, fn in tests:
        t0 = time.time()
        print(f"[ RUN  ] {name}", flush=True)
        try:
            fn()
        except Exception:
            traceback.print_exc()
            failed.append(name)
            print(f"FAIL {name} ({time.time() - t0:.1f}s)", flush=True)
        else:
            print(f"PASS {name} ({time.time() - t0:.1f}s)", flush=True)
    print(
        f"{len(tests) - len(failed)} passed, {len(failed)} failed in {time.time() - t_all:.1f}s "
        f"(torch {torch.__version__}, {torch.get_num_threads()} thread(s), CUDA initialised: {torch.cuda.is_initialized()})",
        flush=True,
    )
    if failed:
        print("FAILED: " + ", ".join(failed), flush=True)
    return 1 if failed else 0
