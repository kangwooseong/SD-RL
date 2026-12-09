"""Pairwise VLM judge (Qwen2.5-VL-7B-Instruct) for long answers: does a lossy response add
errors about the image compared with the lossless reference?

For every pair (reference A, candidate B) the judge sees the image, the instruction and the
two responses twice, in both orders (position bias cancels), and answers three yes/no
questions as JSON: same final answer? does response 1 / response 2 contain a wrong or
unsupported claim that the other does not? Per pair:

  same_answer   mean over the two orders of "yes"
  cand_error    mean over the two orders of "the candidate has an extra error"
  ref_error     the same for the reference
  harm          cand_error - ref_error   (in [-1, 1]; > 0 = the candidate is worse)

Identical texts are not sent to the judge (same_answer 1, errors 0).

Sources:
  census  reference = the lossless run, candidates = the forced single swaps
  sweep   reference = the config named by --ref-config, candidates = every other config

  CUDA_VISIBLE_DEVICES=5 python -m vispec.lossy.vlm_judge --dataset textvqa --source census --run-name pilot

Output: <run>/<dataset>/judge_<source>.jsonl (one line per pair; resumable).
"""

import argparse
import glob
import json
import os
import re
import time

DEFAULT_JUDGE = (
    "/ceph_data/jsh030809/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/"
    "snapshots/cc594898137f460bfe9f0759e9844b3ce807cfb5"
)

TEMPLATE = """You will see an image, an instruction that was given to an AI assistant, and two responses (Response 1 and Response 2) written by the assistant.

Instruction:
{instruction}

Response 1:
{r1}

Response 2:
{r2}

Compare the two responses using the image. Ignore differences in wording, phrasing, formatting, order and length, and ignore statements that both responses make. Answer three questions:
Q1. Do both responses give the same final answer to the instruction? For a description without a single answer, say "yes" unless they disagree about what the image shows.
Q2. Does Response 1 make a claim about the image or the question that is wrong or unsupported and that Response 2 does not make?
Q3. Does Response 2 make a claim about the image or the question that is wrong or unsupported and that Response 1 does not make?
Reply with exactly one line of JSON: {{"same_answer": "yes" or "no", "r1_extra_error": "yes" or "no", "r2_extra_error": "yes" or "no"}}"""

_FIELDS = ("same_answer", "r1_extra_error", "r2_extra_error")


def parse_verdict(text):
    """dict of the three fields as 0/1, or None when the reply cannot be read."""
    out = {}
    for field in _FIELDS:
        m = re.search(rf'"{field}"\s*:\s*"?(yes|no)"?', text, flags=re.IGNORECASE)
        if not m:
            return None
        out[field] = int(m.group(1).lower() == "yes")
    return out


def combine(v12, v21):
    """Verdicts of order (ref, cand) and (cand, ref) -> pair scores (None if unreadable)."""
    if v12 is None or v21 is None:
        return None
    cand = (v12["r2_extra_error"] + v21["r1_extra_error"]) / 2
    ref = (v12["r1_extra_error"] + v21["r2_extra_error"]) / 2
    return {"same_answer": (v12["same_answer"] + v21["same_answer"]) / 2, "cand_error": cand,
            "ref_error": ref, "harm": cand - ref}


def instruction_text(prompts, i):
    """The user's text of the benchmark prompt (all text parts of the user turn)."""
    user = prompts.examples(i)[1]["content"]
    return "\n".join(part["text"] for part in user if part.get("type") == "text").strip()


class Judge:
    def __init__(self, path, max_pixels=1003520, max_new_tokens=48):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.torch = torch
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda:0"
        ).eval()
        self.processor = AutoProcessor.from_pretrained(path, min_pixels=256 * 28 * 28, max_pixels=max_pixels)
        self.max_new_tokens = max_new_tokens

    def ask(self, image, instruction, r1, r2):
        text = TEMPLATE.format(instruction=instruction, r1=r1, r2=r2)
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[prompt], images=[image.convert("RGB")], return_tensors="pt").to("cuda:0")
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        reply = self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        return reply.strip()

    def pair(self, image, instruction, ref, cand):
        if ref == cand:
            return {"identical": True, "same_answer": 1.0, "cand_error": 0.0, "ref_error": 0.0, "harm": 0.0}
        a = self.ask(image, instruction, ref, cand)
        b = self.ask(image, instruction, cand, ref)
        scores = combine(parse_verdict(a), parse_verdict(b))
        out = {"identical": False, "raw": [a, b]}
        if scores is None:
            out["unreadable"] = True
        else:
            out.update(scores)
        return out


def load_lines(base, stage):
    lines = []
    for path in sorted(glob.glob(os.path.join(base, f"{stage}*.jsonl"))):
        if path.endswith(".meta.json"):
            continue
        with open(path) as f:
            for line in f:
                try:
                    lines.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return lines


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True)
    p.add_argument("--source", required=True, choices=("census", "sweep"))
    p.add_argument("--run-name", default="main")
    p.add_argument("--out-root", default="vispec_data/lossy")
    p.add_argument("--data-root", default="vispec_data/bench_data")
    p.add_argument("--base-model-path", default="llava-hf/llava-v1.6-vicuna-7b-hf", help="tokenizer of the outputs")
    p.add_argument("--judge-path", default=DEFAULT_JUDGE)
    p.add_argument("--ref-config", default="exact@3x30")
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    args = p.parse_args()

    from transformers import AutoTokenizer

    from ..motivation import data as md
    from ..motivation import runtime as rt

    base = os.path.join(args.out_root, args.run_name, args.dataset)
    lines = [r for r in load_lines(base, args.source) if int(r["index"]) % args.num_shards == args.shard]
    suffix = f".{args.shard}of{args.num_shards}" if args.num_shards > 1 else ""
    out_path = os.path.join(base, f"judge_{args.source}{suffix}.jsonl")
    done = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    done.add((r["sample_id"], r["key"]))
                except (json.JSONDecodeError, KeyError):
                    pass
    tok = AutoTokenizer.from_pretrained(args.base_model_path)
    prompts = md.load_prompt_set(args.dataset, args.data_root, max(int(r["index"]) for r in lines) + 1)
    judge = Judge(args.judge_path)
    t0 = time.time()
    n = 0
    for r in lines:
        i = int(r["index"])
        image, instruction = prompts.image(i), instruction_text(prompts, i)
        if args.source == "census":
            ref = rt.decode_text(tok, r["ref"]["tokens"])
            pairs = [(f"event{ro['event']}", rt.decode_text(tok, ro["tokens"])) for ro in r["rollouts"]]
        else:
            runs = r["runs"]
            ref_run = runs[args.ref_config]
            ref = rt.decode_text(tok, ref_run["tokens"][: ref_run["n_eos"]])
            pairs = [(name, rt.decode_text(tok, run["tokens"][: run["n_eos"]]))
                     for name, run in runs.items() if name != args.ref_config]
        for key, cand in pairs:
            if (r["sample_id"], key) in done:
                continue
            verdict = judge.pair(image, instruction, ref, cand)
            with open(out_path, "a") as f:
                f.write(json.dumps({"sample_id": r["sample_id"], "index": i, "key": key, **verdict}) + "\n")
            n += 1
        print(f"[judge {args.dataset} {args.source}] {r['sample_id']} pairs={len(pairs)} total={n} "
              f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    main()
