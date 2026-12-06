"""One VLM that writes reasoning steps, with a KV cache kept across calls.

Written against transformers 4.51.3 (requirements.txt) for the Qwen2.5-VL family (ChatML
chat format). Run gate 0 in steprl.sh first: it checks on the GPU that step-by-step
generation with the cache gives the same text as one plain generate call.

Each call hands `generate` the full token
sequence plus the cache; `generate` then only runs the tokens the cache has not seen.
Before a call the cache is cropped to the longest prefix it shares with the new
sequence, so switching between "S wrote this step" and "L rewrote it" never needs a
full re-encode of the image and question.

Decoding is greedy (T=0) with repetition_penalty 1.0 in every mode.
"""

import time
from dataclasses import dataclass, field
from typing import List, Optional

import torch
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    DynamicCache,
    StoppingCriteria,
    StoppingCriteriaList,
)

SCORE_QUESTION = (
    "Look at the last reasoning step above. Given the image and the question, how likely is "
    "it that this step is correct and useful? Reply with one digit from 0 (certainly wrong) "
    "to 9 (certainly correct)."
)


class _NewlineStop(StoppingCriteria):
    """Stop as soon as the last generated token contains a line break."""

    def __init__(self, mask):
        self.mask = mask

    def __call__(self, input_ids, scores, **kwargs):
        return self.mask[input_ids[:, -1]]


@dataclass
class StepOut:
    ids: List[int]  # generated tokens without the end-of-sequence token
    text: str
    eos: bool  # the model ended its answer here
    logprobs: List[float] = field(default_factory=list)  # log p of each generated token
    time: float = 0.0
    first_logits: Optional[torch.Tensor] = None  # raw logits of the first generated position


class StepModel:
    def __init__(self, path, device, name, dtype="bfloat16", max_pixels=None, min_pixels=None):
        self.name = name
        self.device = torch.device(device)
        proc_kwargs = {}
        if max_pixels:
            proc_kwargs["max_pixels"] = max_pixels
        if min_pixels:
            proc_kwargs["min_pixels"] = min_pixels
        self.processor = AutoProcessor.from_pretrained(path, **proc_kwargs)
        self.tok = self.processor.tokenizer
        self.model = (
            AutoModelForImageTextToText.from_pretrained(path, torch_dtype=getattr(torch, dtype))
            .to(self.device)
            .eval()
        )

        eos = self.model.generation_config.eos_token_id
        eos = eos if isinstance(eos, (list, tuple)) else [eos]
        self.eos_ids = {int(e) for e in eos if e is not None}
        if self.tok.eos_token_id is not None:
            self.eos_ids.add(int(self.tok.eos_token_id))

        # which tokens contain a line break (the embedding table can be larger than the tokenizer)
        pieces = self.tok.batch_decode([[i] for i in range(len(self.tok))])
        n_embed = self.model.get_input_embeddings().weight.shape[0]
        mask = torch.zeros(max(n_embed, len(pieces)), dtype=torch.bool)
        mask[: len(pieces)] = torch.tensor(["\n" in p for p in pieces], dtype=torch.bool)
        self._stop = StoppingCriteriaList([_NewlineStop(mask.to(self.device))])

        self.digit_ids = []
        for d in "0123456789":
            ids = self.tok(d, add_special_tokens=False).input_ids
            if len(ids) != 1:
                raise ValueError(f"digit '{d}' is not a single token for {path}")
            self.digit_ids.append(ids[0])

        for special in ("<|im_start|>", "<|im_end|>"):
            if self.tok.convert_tokens_to_ids(special) in (None, self.tok.unk_token_id):
                raise ValueError(
                    f"{path} does not use the ChatML format; adapt StepModel.score_suffix for it"
                )
        suffix = f"<|im_end|>\n<|im_start|>user\n{SCORE_QUESTION}<|im_end|>\n<|im_start|>assistant\n"
        self.score_suffix = self.tok(suffix, add_special_tokens=False).input_ids

        self.calls = []
        self._image = self._prompt = None
        self.start(None, None)

    # ------------------------------------------------------------------ per question

    def start(self, image, prompt):
        """Begin a new question. Image preprocessing is delayed until the model is first used."""
        self._image, self._prompt = image, prompt
        self._static = None  # pixel_values, image_grid_thw, ...
        self.prompt_ids: List[int] = []
        self.ctx: List[int] = []  # accepted reasoning so far, in this model's tokens
        self.cache = DynamicCache()
        self.cache_ids: List[int] = []  # tokens the cache currently covers
        self.calls = []

    def _ensure_inputs(self):
        if self._static is not None:
            return
        messages = [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": self._prompt}]}
        ]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.processor(text=[text], images=[self._image], return_tensors="pt")
        self.prompt_ids = enc["input_ids"][0].tolist()
        self._static = {
            k: v.to(self.device) for k, v in enc.items() if k not in ("input_ids", "attention_mask")
        }

    def commit(self, ids):
        """Adopt tokens this model generated itself."""
        self.ctx += list(ids)

    def append_text(self, text):
        """Adopt text written by the other model. Costs nothing until this model runs again."""
        self.ctx += self.tok(text, add_special_tokens=False).input_ids

    # ------------------------------------------------------------------ generation

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    @torch.no_grad()
    def _run(self, extra_ids, max_new_tokens, stop_at_newline, kind):
        t0 = self._sync()
        self._ensure_inputs()
        full = self.prompt_ids + self.ctx + list(extra_ids)

        shared = 0
        for a, b in zip(self.cache_ids, full):
            if a != b:
                break
            shared += 1
        keep = min(shared, len(full) - 1)  # generate needs at least one token to run
        if keep == 0:
            self.cache = DynamicCache()
        elif self.cache.get_seq_length() > keep:
            self.cache.crop(keep)

        input_ids = torch.tensor([full], dtype=torch.long, device=self.device)
        out = self.model.generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            past_key_values=self.cache,
            use_cache=True,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            repetition_penalty=1.0,
            return_dict_in_generate=True,
            output_logits=True,
            stopping_criteria=self._stop if stop_at_newline else None,
            **self._static,
        )
        seq = out.sequences[0].tolist()
        new = seq[len(full) :]
        if out.past_key_values is not None:
            self.cache = out.past_key_values
        self.cache_ids = seq[: self.cache.get_seq_length()]

        # out.logits holds one (1, vocab) tensor per generated token. Token log-probs are only
        # needed for draft steps (they are policy features), so other calls skip that work.
        logprobs = []
        if kind == "step":
            logprobs = [
                float(torch.log_softmax(step[0].float(), dim=-1)[tok_id])
                for step, tok_id in zip(out.logits, new)
            ]
        first_logits = out.logits[0][0].float()

        eos = bool(new) and new[-1] in self.eos_ids
        if eos:
            new, logprobs = new[:-1], logprobs[:-1]
        dt = self._sync() - t0
        self.calls.append(
            {
                "m": self.name,
                "kind": kind,
                "prefill": len(full) - keep,
                "new": len(seq) - len(full),
                "cold": keep == 0,
                "t": dt,
            }
        )
        return StepOut(
            ids=new,
            text=self.tok.decode(new, skip_special_tokens=True),
            eos=eos,
            logprobs=logprobs,
            time=dt,
            first_logits=first_logits,
        )

    def draft_step(self, max_new_tokens):
        """Write the next step (one line). Nothing is adopted until commit() is called."""
        return self._run([], max_new_tokens, True, "step")

    def generate_rest(self, max_new_tokens):
        """Write everything that is left, up to the end of the answer, in one call."""
        return self._run([], max_new_tokens, False, "rest")

    def score(self, step_text):
        """0-9 judgement of a candidate step: expected digit under the model's next-token
        distribution. The candidate is not adopted; a later call reuses its cache entries
        if the step is accepted."""
        cand = self.tok(step_text, add_special_tokens=False).input_ids
        out = self._run(cand + self.score_suffix, 1, False, "score")
        probs = torch.softmax(out.first_logits[self.digit_ids], dim=-1)
        digits = torch.arange(10, device=probs.device, dtype=probs.dtype)
        return float((probs * digits).sum())
