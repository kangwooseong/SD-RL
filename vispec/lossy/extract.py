"""Short answers of long DocVQA / TextVQA responses, extracted by a local text-only LLM.

ANLS (metrics.anls) compares a short answer with the ground truths, but the LLaVA responses
explain at length. Qwen2.5-7B-Instruct reads the question and the response (not the image) and
copies the answer that the response gives, verbatim, or replies "none" when it gives none.
Greedy decoding of at most 24 new tokens, one pair per forward pass by default (see Extractor),
and no repetition penalty: the model's own generation_config samples (T 0.7) and sets
repetition_penalty 1.05, which would penalise exactly the response tokens to be copied.

  CUDA_VISIBLE_DEVICES=1 python -m vispec.lossy.extract --run-name pilot --set docvqa

The CLI reads every generation stored in <out-root>/<run>/<set>/{sweep,oracle}*.jsonl
(vispec/lossy/run.py; sweep: every config, oracle: the reference and the final trajectory;
--stages ...,census adds the census reference, forced swaps and placebo), decodes it with
response_text (cut at the first EOS and at 512 tokens, then motivation.runtime.decode_text) and
appends one line per (sample_id, response) to <out-root>/<run>/<set>/extracted.jsonl:

  {"sample_id": "...", "text_sha1": text_sha1(response), "answer": "..."}

Each distinct (question, response) is sent to the model once, also when several samples share
it. Lines are appended every WRITE_EVERY pairs and pairs already in the file are skipped, so a
stopped run resumes. Readers look an answer up with
  load_cache(path)[(sample_id, text_sha1(response_text(llava_tokenizer, tokens)))]
(the cuts matter for the pilot runs, whose stored tokens go past the EOS and past 512; run.py
now stores them cut, so there response_text equals decode_text of the stored tokens).
"""

import argparse
import glob
import hashlib
import json
import os
import re
import time

DEFAULT_EXTRACTOR = (
    "/ceph_data/jsh030809/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/"
    "snapshots/a09a35458c702b33eeacc393d103063234e8bc28"
)
EOS_ID = 2  # </s> of the LLaVA-1.6 (Vicuna) tokenizer
MAX_RESPONSE_TOKENS = 512  # --max-new-tokens of run.py; a ViSpec cycle can end a few tokens later
CACHE_NAME = "extracted.jsonl"
DEFAULT_STAGES = ("sweep", "oracle")
WRITE_EVERY = 16  # CLI: distinct pairs extracted between two appends to the cache (and log lines)

# Chosen on the 100 pilot DocVQA responses (exact@3x30) among six wordings: restating the
# question after the (long) response cut the spurious "none" replies from 31 to 24 and raised
# ANLS >= 0.5 from 51 to 56 of 100; this one also gives the shortest spans.
PROMPT = """Your task: find the answer that an AI assistant's response gives to a question about an image, and copy it. You cannot see the image; use only the response.

Rules:
- Reply with only the answer, copied exactly from the response (same words, spelling, capitalisation and numbers), as short as possible: usually a name, number, date, amount or short phrase, not a sentence.
- Copy it even if you think it is wrong; do not use your own knowledge.
- If the response gives more than one answer, use its final one.
- Reply none only if the response states no answer to the question at all (for example, it only describes the image or explains the OCR process).

Question: {question}

Response:
{response}

Answer to the question "{question}", copied from the response (or none):"""

_LABEL = re.compile(r"(?i)^(?:the\s+)?(?:short\s+|final\s+)?answer(?:\s+is)?\s*:\s*")


def _census_tokens(r):
    """Reference, forced single swaps and numerics placebo of a run.py census line (the pilot's
    older census lines hold "rollouts" instead of "swaps" and have no placebo)."""
    runs = [r["ref"], *r.get("swaps", r.get("rollouts", [])), *([r["placebo"]] if "placebo" in r else [])]
    return [run["tokens"] for run in runs]


# token lists of the stored generations in one line of each stage file of run.py
_STAGE_TOKENS = {
    "sweep": lambda r: [run["tokens"] for run in r["runs"].values()],
    "oracle": lambda r: [r["ref"]["tokens"], r["final"]["tokens"]],
    "census": _census_tokens,
}


def response_text(tokenizer, tokens, max_tokens=MAX_RESPONSE_TOKENS):
    """Text of a stored generation: the tokens before the first EOS, at most max_tokens of them,
    decoded like the benchmark scripts (motivation.runtime.decode_text)."""
    from ..motivation.runtime import decode_text

    tokens = list(tokens[:max_tokens])
    if EOS_ID in tokens:
        tokens = tokens[: tokens.index(EOS_ID)]
    return decode_text(tokenizer, tokens)


def text_sha1(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def clean_answer(reply):
    """First non-empty line of a reply without an "Answer:" label, wrapping quotes, backticks or
    asterisks, outer spaces and a sentence-final period (one trailing "." when the answer has no
    other period, so "M.D." and "p.m." stay); "none" in any case, or nothing, gives "none"."""
    line = next((part.strip() for part in reply.splitlines() if part.strip()), "")
    line = _LABEL.sub("", line).strip()
    while True:  # in either order: '"Segment Profiles."', '"Segment Profiles".'
        if len(line) >= 2 and line[0] == line[-1] and line[0] in "\"'`*":
            stripped = line[1:-1].strip()
        elif line.endswith(".") and line.count(".") == 1:
            stripped = line[:-1].rstrip()
        else:
            break
        line = stripped
    if not line or line.lower() == "none":
        return "none"
    return line


class Extractor:
    """Qwen2.5-7B-Instruct in bf16 (SDPA attention) on one device, greedy decoding.

    batch_size=1 (the default, and what run.py's in-process scorer does: one pair per call)
    makes every answer a function of its own pair only, so the offline cache agrees with the
    in-process scores and does not depend on which pairs were pending when the CLI ran. Larger
    batches are faster (0.08 vs 0.19 s per pair on an A6000) but left padding changes the bf16
    numerics: on 477 kill-test docvqa_dev pairs, batch 1, batch 16 and batch 16 with other batch
    mates disagreed on 8 answers ("none" vs "Diafil", "18" vs "16", "RO" vs "Recall Offer (RO)").
    Within a call the pairs are batched longest prompt first (left padded)."""

    def __init__(self, model_path=DEFAULT_EXTRACTOR, device="cuda:0", batch_size=1, max_new_tokens=24):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

        self.torch = torch
        self.device = device
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map=device
        ).eval()
        # a fresh config, not the model's (sampling, repetition_penalty 1.05); only the special
        # token ids are taken over
        self.generation_config = GenerationConfig(
            max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.0,
            eos_token_id=self.model.generation_config.eos_token_id, pad_token_id=self.tokenizer.pad_token_id,
        )

    def prompt(self, question, response):
        content = PROMPT.format(question=question.strip(), response=response.strip())
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
        )

    def extract(self, questions, responses):
        """Short answer (clean_answer of the reply) for every (question, response) pair."""
        if len(questions) != len(responses):
            raise ValueError(f"{len(questions)} questions but {len(responses)} responses")
        prompts = [self.prompt(q, r) for q, r in zip(questions, responses)]
        # longest first: little padding per batch, and an out-of-memory error shows up at once
        order = sorted(range(len(prompts)), key=lambda i: (-len(prompts[i]), i))
        answers = [None] * len(prompts)
        for start in range(0, len(order), self.batch_size):
            batch = order[start : start + self.batch_size]
            enc = self.tokenizer([prompts[i] for i in batch], return_tensors="pt", padding=True).to(self.device)
            with self.torch.inference_mode():
                out = self.model.generate(**enc, generation_config=self.generation_config)
            replies = self.tokenizer.batch_decode(out[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
            for i, reply in zip(batch, replies):
                answers[i] = clean_answer(reply)
        return answers


# --------------------------------------------------------------------------- cache
def stored_generations(base, stages=DEFAULT_STAGES):
    """(sample_id, question, tokens) of every generation in the stage files of one set directory
    (all shards: <stage>.jsonl, <stage>.<k>of<n>.jsonl)."""
    for stage in stages:
        for path in sorted(glob.glob(os.path.join(base, f"{stage}*.jsonl"))):
            if not re.fullmatch(rf"{stage}(\.\d+of\d+)?\.jsonl", os.path.basename(path)):
                continue
            with open(path) as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # a line cut by a crash of the GPU run
                    for tokens in _STAGE_TOKENS[stage](r):
                        yield r["sample_id"], r["meta"]["question"], tokens


def collect(base, tokenizer, stages=DEFAULT_STAGES):
    """{(sample_id, text_sha1): (question, text)} of the generations stored for one set."""
    items = {}
    for sample_id, question, tokens in stored_generations(base, stages):
        text = response_text(tokenizer, tokens)
        items.setdefault((sample_id, text_sha1(text)), (question, text))
    return items


def load_cache(path):
    """{(sample_id, text_sha1): answer} of an extracted.jsonl file ({} if there is none)."""
    cache = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a line cut by a crash
                cache.setdefault((r["sample_id"], r["text_sha1"]), r["answer"])
    return cache


def _log(message):
    print(message, flush=True)


def update_cache(path, items, make_extractor, batch_size=16, log=_log):
    """Append to the cache file at ``path`` an answer for every item it lacks.

    items: {(sample_id, text_sha1): (question, text)} (collect). A (question, text) already
    answered for another sample id is copied; the others go to make_extractor() (called only if
    needed) batch_size pairs per extract() call, longest responses first, each call's answers
    written at once (the extractor's own batch_size sets how many share a forward pass).
    Returns the numbers of items already cached, copied and newly extracted, and of distinct
    (question, text) pairs sent to the model.
    """
    cache = load_cache(path)
    if os.path.exists(path) and os.path.getsize(path):
        with open(path, "rb+") as f:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":  # a line cut by a crash would swallow the next line written
                f.write(b"\n")
    question_of = {sid: question for (sid, _), (question, _) in items.items()}
    answered = {(question_of[sid], sha): a for (sid, sha), a in cache.items() if sid in question_of}
    texts = {(question, sha): text for (_, sha), (question, text) in items.items()}
    pending = {}  # (question, sha) -> sample ids without a cache line
    for (sid, sha), (question, _) in items.items():
        if (sid, sha) not in cache:
            pending.setdefault((question, sha), []).append(sid)

    def write(keys, answers):
        with open(path, "a") as f:
            for key, answer in zip(keys, answers):
                for sid in pending[key]:
                    f.write(json.dumps({"sample_id": sid, "text_sha1": key[1], "answer": answer}) + "\n")

    copy = [key for key in pending if key in answered]
    if copy:
        write(copy, [answered[key] for key in copy])
    todo = sorted((key for key in pending if key not in answered), key=lambda key: (-len(texts[key]), key))
    stats = {"cached": len(items) - sum(map(len, pending.values())),
             "copied": sum(len(pending[key]) for key in copy), "extracted": 0, "distinct": len(todo)}
    if todo:
        extractor = make_extractor()
        t0 = time.time()
        for start in range(0, len(todo), batch_size):
            batch = todo[start : start + batch_size]
            write(batch, extractor.extract([q for q, _ in batch], [texts[key] for key in batch]))
            stats["extracted"] += sum(len(pending[key]) for key in batch)
            log(f"[extract] {start + len(batch)}/{len(todo)} distinct pairs, {time.time() - t0:.0f}s")
    return stats


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-name", required=True)
    p.add_argument("--set", required=True, dest="set_name", help="dataset / prompt-set directory of the run")
    p.add_argument("--out-root", default="vispec_data/lossy")
    p.add_argument("--stages", default=",".join(DEFAULT_STAGES), help=f"comma separated, of {', '.join(_STAGE_TOKENS)}")
    p.add_argument("--model-path", default=DEFAULT_EXTRACTOR)
    p.add_argument("--base-model-path", default="llava-hf/llava-v1.6-vicuna-7b-hf", help="tokenizer of the outputs")
    p.add_argument("--batch-size", type=int, default=1,
                   help="pairs per forward pass; more is faster but not batch-invariant (see Extractor)")
    p.add_argument("--max-new-tokens", type=int, default=24)
    p.add_argument("--allow-busy-gpu", action="store_true", help="skip the idle-GPU check")
    return p.parse_args()


def main():
    args = parse_args()
    stages = [s for s in args.stages.split(",") if s]
    unknown = sorted(set(stages) - set(_STAGE_TOKENS))
    if unknown:
        raise SystemExit(f"unknown stage(s) {unknown}, choose from {', '.join(_STAGE_TOKENS)}")
    base = os.path.join(args.out_root, args.run_name, args.set_name)
    if not os.path.isdir(base):
        raise SystemExit(f"{base} does not exist")
    from transformers import AutoTokenizer

    items = collect(base, AutoTokenizer.from_pretrained(args.base_model_path), stages)
    _log(f"[extract] {base}: {len(items)} (sample, response) pairs in {', '.join(stages)}")

    def make_extractor():
        from ..motivation import runtime as rt

        if not args.allow_busy_gpu:
            rt.assert_gpu_idle()
        return Extractor(args.model_path, batch_size=args.batch_size, max_new_tokens=args.max_new_tokens)

    stats = update_cache(os.path.join(base, CACHE_NAME), items, make_extractor, max(WRITE_EVERY, args.batch_size))
    _log(f"[extract] done: {stats}")


if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    main()
