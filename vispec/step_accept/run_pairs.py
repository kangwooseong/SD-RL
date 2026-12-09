"""Generate matched chart-reasoning branches on a single GPU per shard."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, StoppingCriteria


STEP_LIMIT = 72
THINK_LIMIT = 256
FINAL_LIMIT = 32
TASK = (
    "Answer this question using the chart. Start your reasoning with one line (up to 25 words) "
    "of chart evidence: read the specific labels, values or units. Save calculations, "
    "comparisons and conclusions for the following lines. After reasoning, fill in "
    'the JSON field {"answer": "..."} with ONLY a number, yes/no, or the requested label. '
    "Keep all explanation outside that JSON value.\nQuestion: "
)
START = "The relevant chart evidence is"


class EndOfObservation(StoppingCriteria):
    def __init__(self, tokenizer, device, vocab_size):
        self.stop = torch.zeros(vocab_size, device=device, dtype=torch.bool)
        vocab = tokenizer.get_vocab()
        tokens = [i for token, i in vocab.items() if "Ċ" in token]
        tokens.append(tokenizer.convert_tokens_to_ids("</think>"))
        self.stop[tokens] = True
        self.sentence_end = torch.zeros_like(self.stop)
        self.word_start = torch.zeros_like(self.stop)
        self.sentence_end[[i for token, i in vocab.items() if token.endswith((".", "!", "?"))]] = True
        self.word_start[[i for token, i in vocab.items() if token.startswith("Ġ") and len(token) > 1 and token[1].isalpha()]] = True

    def next_sentence(self, ids):
        return self.sentence_end[ids[..., -2]] & self.word_start[ids[..., -1]]

    def __call__(self, input_ids, scores, **kwargs):
        return self.stop[input_ids[:, -1]] | self.next_sentence(input_ids)


class Solver:
    def __init__(self, path):
        self.processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
        ).to("cuda").eval()
        self.tokenizer = self.processor.tokenizer
        self.close = self.tokenizer.convert_tokens_to_ids("</think>")
        self.stop = EndOfObservation(self.tokenizer, self.model.device, self.model.config.text_config.vocab_size)

    def inputs(self, image, question, observation=None):
        content = [{"type": "image"}, {"type": "text", "text": TASK + question}]
        prompt = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
        )
        if not prompt.endswith("<think>\n"):
            raise ValueError("Expected the native Qwen3-VL thinking prompt")
        prompt += START
        if observation is not None:
            prompt += observation + "\nTo answer the question using the chart, I need to"
        return self.processor(text=[prompt], images=[image], return_tensors="pt").to(self.model.device)

    def step(self, image, question):
        batch = self.inputs(image, question)
        output = self.model.generate(
            **batch, do_sample=False, use_cache=True, max_new_tokens=STEP_LIMIT,
            return_dict_in_generate=True, output_scores=True, stopping_criteria=[self.stop]
        )
        full_ids = output.sequences[0]
        ids = full_ids[batch.input_ids.shape[1]:]
        # Reading one lookahead token distinguishes sentence punctuation from a decimal point.
        next_sentence = len(ids) > 1 and bool(self.stop.next_sentence(ids))
        at_limit = len(ids) == STEP_LIMIT and not next_sentence and not bool(self.stop.stop[ids[-1]]) and ids[-1].item() != self.tokenizer.eos_token_id
        if next_sentence:
            ids = ids[:-1]
        generated = self.tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        observation = generated.partition("\n")[0].partition("</think>")[0].partition("<|im_end|>")[0]
        # A token can carry both a visible word and a terminating newline.
        count = len(ids)
        while count and not self.tokenizer.decode(ids[count-1:count], skip_special_tokens=True).strip():
            count -= 1
        if not observation.strip() or not count:
            raise ValueError(f"Empty evidence line: {generated!r}")
        scores = torch.cat(output.scores[:count]).float()
        logp = scores.log_softmax(dim=-1).gather(1, ids[:count, None])
        return {
            "text": observation, "confidence": logp.mean().exp().item(), "tokens": len(ids),
            "truncated": at_limit,
        }

    def finish(self, image, question, observation):
        batch = self.inputs(image, question, observation)
        prefix = batch.input_ids.shape[1]
        stop_ids = [self.close, *self.model.generation_config.eos_token_id]
        thinking = self.model.generate(
            **batch, do_sample=False, use_cache=True, max_new_tokens=THINK_LIMIT, eos_token_id=stop_ids
        )
        ids = thinking[0, prefix:].tolist()
        ended_thinking = ids[-1] == self.close
        hit_cap = len(ids) == THINK_LIMIT and ids[-1] not in stop_ids
        if ids[-1] in stop_ids:
            ids.pop()
        answer_prefix = self.tokenizer.encode('\n\n{"answer": "', add_special_tokens=False)
        extra = batch.input_ids.new_tensor([ids + [self.close] + answer_prefix])
        batch["input_ids"] = torch.cat([batch.input_ids, extra], dim=1)
        batch["attention_mask"] = torch.cat([batch.attention_mask, torch.ones_like(extra)], dim=1)
        if "mm_token_type_ids" in batch:
            batch["mm_token_type_ids"] = torch.cat([batch.mm_token_type_ids, torch.zeros_like(extra)], dim=1)
        final = self.model.generate(**batch, do_sample=False, use_cache=True, max_new_tokens=FINAL_LIMIT)
        answer_ids = final[0, batch.input_ids.shape[1]:].tolist()
        raw = self.tokenizer.decode(answer_ids, skip_special_tokens=True)
        try:
            answer, _ = json.JSONDecoder().raw_decode('"' + raw)
        except json.JSONDecodeError:
            answer = ""
        return {
            "raw_answer": raw, "answer": answer.strip(), "think_tokens": len(ids),
            "answer_tokens": len(answer_ids), "forced_final": hit_cap,
            "missing_think_end": not ended_thinking and not hit_cap,
            "answer_hit_cap": len(answer_ids) == FINAL_LIMIT and answer_ids[-1] not in stop_ids,
        }


def timed(method, *args):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = method(*args)
    torch.cuda.synchronize()
    result["seconds"] = time.perf_counter() - start
    return result


@torch.inference_mode()
def run_item(row, image_dir, small, large, rewrite_first):
    with Image.open(image_dir / row["image"]) as source:
        image = source.convert("RGB")
    question = row["question"]
    draft = timed(small.step, image, question)

    def rewrite_branch():
        observation = timed(large.step, image, question)
        suffix = timed(large.finish, image, question, observation["text"])
        return observation, suffix

    if rewrite_first:
        target_step, rewrite = rewrite_branch()
        accept = timed(large.finish, image, question, draft["text"])
    else:
        accept = timed(large.finish, image, question, draft["text"])
        target_step, rewrite = rewrite_branch()
    return dict(row, draft_step=draft, target_step=target_step, accept=accept, rewrite=rewrite,
                order="rewrite_first" if rewrite_first else "accept_first")


def main():
    import setproctitle
    setproctitle.setproctitle("JSH")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--small", type=Path, required=True)
    parser.add_argument("--large", type=Path, required=True)
    parser.add_argument("--split", required=True, choices=["smoke", "eval"])
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("shard must be in [0, shards)")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines()]
    selection = [(i, row) for i, row in enumerate(r for r in rows if r["split"] == args.split)
                 if i % args.shards == args.shard]
    args.output.mkdir(exist_ok=True, parents=True)
    code_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    run = {"runner_sha256": code_sha, "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
           "small_revision": args.small.resolve().name, "large_revision": args.large.resolve().name,
           "torch": str(torch.__version__), "device": torch.cuda.get_device_name(0)}
    pending = []
    for i, row in selection:
        save = args.output / (row["id"] + ".json")
        if save.exists():
            saved = json.loads(save.read_text())
            if saved["run"] != run or saved["id"] != row["id"] or saved["split"] != args.split:
                raise ValueError(f"Incompatible existing result {save}")
        else:
            pending.append((i, row, save))
    if not pending:
        return
    print(f"loading {args.small.name} and {args.large.name} for {len(pending)} charts", flush=True)
    small, large = Solver(args.small), Solver(args.large)
    print("warming up both branches", flush=True)
    warm = next(r for r in rows if r["split"] == "smoke")
    run_item(warm, args.manifest.parent, small, large, False)
    torch.cuda.reset_peak_memory_stats()
    for i, row, save in pending:
        result = run_item(row, args.manifest.parent, small, large, bool(i % 2))
        result["run"] = run
        result["peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
        temporary = save.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, ensure_ascii=False) + "\n")
        temporary.replace(save)
        print(f"{row['id']} saved", flush=True)


if __name__ == "__main__":
    main()
