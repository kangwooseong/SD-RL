"""LLaDA-V for the kill test (PREREG_draft.md sections 2.1, 2.5, 3.1, 3.2): offline load from
vispec_data/dvlm/raw, prompt building for the four benchmark sets with the LLaDA-V chat wrapping, image
processing, and the Forward interface of vispec/dvlm/decode.py. The cloned ``llava`` package
(raw/LLaDA-V/train) is imported only inside ``LLaDAV.__init__`` (sys.path insert); importing this module
needs neither llava, a GPU nor setproctitle.

Public API
  ROOT, DVLM_DATA, RAW, LLAVA_SRC, WEIGHTS, SIGLIP, BENCH_DATA     paths (absolute)
  MASK_ID = 126336, FORBIDDEN_IDS, EOT_TOKEN = "<|eot_id|>", EOT_ID = 126348
  SETS                        name -> SetSpec(name, family, window, group_key, stop): coco_caption 128 / sqa 96 /
                              docvqa 32 / textvqa 32 (section 3.2); family = metrics family (coco, sqa, docvqa, textvqa)
  SHORT_ANSWER_SUFFIX         "\\nAnswer the question using a single word or phrase. /no_think" (docvqa, textvqa)
  load_prompt_set(name, data_root=BENCH_DATA, num_samples=100)      vispec.motivation.data.PromptSet
  user_text(set_name, prompt_set, i) -> str          the user turn text of section 3.2 (without "<image>\\n")
  question_text(set_name, prompt_set, i) -> str      "<image>\\n" + user_text
  group_of(set_name, prompt_set, i) -> str           group key for cross-fitting / bootstrap (section 3.1)
  prompt_meta(set_name, prompt_set, i) -> dict       sample_id, index, group, window, family, question, image_size
  LLaDAV(device="cuda:0", dtype="bfloat16", attn="sdpa", weights=WEIGHTS, siglip=SIGLIP, register_hook=True,
         autocast=True, autocast_dtype="float16")   # fp16 autocast = the released loops' numerics (IMPLEMENTATION_NOTES S7)
      .tokenizer, .model, .image_processor, .config, .device, .dtype, .hidden_size, .vocab_size
      .mask_id, .forbidden_ids, .eot_id, .stop_sequences   ([[126348]] via tokenizer.encode("<|eot_id|>"))
      .embed(ids [1, n]) -> [1, n, D]
      .forward(x_embeds, cache=None) -> (logits float32 [1, T, V], hidden [1, T, H])
          cache None: full forward; []: full forward that fills the Fast-dLLM cache; filled: incremental
          forward over the block (needs register_hook=True, the hook's attention accepts fast_dllm_cache)
      .slice_cache(cache, block_start)                         fast_dllm_hook.py:476-481
      .sync()                                                  torch.cuda.synchronize (for forward timing)
      .build_prompt(set_name, prompt_set, i, image=None) -> decode.PromptInputs   (image encoded; cache per prompt)
      .decode_text(ids, skip_special_tokens=True) -> str
      .window(set_name) -> int
The real-model path is written from vispec_data/dvlm/smoke/smoke_llada_v.py and the repository code
(generate_demo.py:36-85, llava_llada.py:127-146); it cannot run without a GPU and the weights.
"""

import copy
import os
import sys
from collections import namedtuple
from typing import Any, Dict, Optional

import torch

from .decode import PromptInputs

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DVLM_DATA = os.path.join(ROOT, "vispec_data", "dvlm")
RAW = os.path.join(DVLM_DATA, "raw")
LLAVA_SRC = os.path.join(RAW, "LLaDA-V", "train")
WEIGHTS = os.path.join(RAW, "LLaDA-V-weights")
SIGLIP = os.path.join(RAW, "siglip2-so400m-patch14-384")
BENCH_DATA = os.path.join(ROOT, "vispec_data", "bench_data")

MASK_ID = 126336  # <|mdm_mask|>
FORBIDDEN_IDS = (126081, 126080, 126346, 126347)  # fast_dllm_hook.py:304
EOT_TOKEN = "<|eot_id|>"
EOT_ID = 126348
MODEL_NAME = "llava_llada"
CONV_TEMPLATE = "llava_llada"
IMAGE_TOKEN = "<image>"  # llava.constants.DEFAULT_IMAGE_TOKEN
SHORT_ANSWER_SUFFIX = "\nAnswer the question using a single word or phrase. /no_think"  # section 3.2, evaluate.sh:42 no_think

SetSpec = namedtuple("SetSpec", "name family window group_key stop")
SETS: Dict[str, SetSpec] = {
    "coco_caption": SetSpec("coco_caption", "coco", 128, "cocoid", EOT_TOKEN),
    "sqa": SetSpec("sqa", "sqa", 96, "image_sha256", EOT_TOKEN),
    "docvqa": SetSpec("docvqa", "docvqa", 32, "docId", EOT_TOKEN),
    "textvqa": SetSpec("textvqa", "textvqa", 32, "image_id", EOT_TOKEN),
}


# --------------------------------------------------------------------------- prompts (no model needed)
def load_prompt_set(name: str, data_root: str = BENCH_DATA, num_samples: int = 100):
    from vispec.motivation.data import load_prompt_set as _load

    return _load(name, data_root=data_root, num_samples=num_samples)


def user_text(set_name: str, prompt_set, i: int) -> str:
    """Section 3.2 user turn: coco = CAPTION_INSTRUCTION; sqa = scienceqa QCM-ALE text (data.py:337-355 with
    SQA_ANSWER_INSTRUCTION); docvqa / textvqa = question + SHORT_ANSWER_SUFFIX."""
    from vispec.motivation.data import CAPTION_INSTRUCTION

    spec = SETS[set_name]
    if spec.name == "coco_caption":
        return CAPTION_INSTRUCTION
    if spec.name == "sqa":
        content = prompt_set.examples(i)[1]["content"]  # [{"type": "text", "text": scienceqa_user_text(problem)}, {"type": "image"}]
        return next(c["text"] for c in content if c.get("type") == "text")
    question = prompt_set.meta(i)["question"]
    return question + SHORT_ANSWER_SUFFIX


def question_text(set_name: str, prompt_set, i: int) -> str:
    return IMAGE_TOKEN + "\n" + user_text(set_name, prompt_set, i)


def group_of(set_name: str, prompt_set, i: int) -> str:
    """Section 3.1 groups: coco image id, docvqa docId, sqa image_sha256, textvqa image_id."""
    key = SETS[set_name].group_key
    meta = prompt_set.meta(i)
    if key in meta:
        return str(meta[key])
    samples = getattr(prompt_set, "_samples", None)
    if samples is not None and key in samples[i]:
        return str(samples[i][key])
    return str(meta.get("image_file", meta["sample_id"]))


def prompt_meta(set_name: str, prompt_set, i: int) -> Dict[str, Any]:
    spec = SETS[set_name]
    meta = prompt_set.meta(i)
    return {"set": spec.name, "family": spec.family, "sample_id": str(meta["sample_id"]), "index": int(meta["index"]),
            "group": group_of(set_name, prompt_set, i), "window": spec.window, "question": meta.get("question", ""),
            "image_size": list(meta.get("image_size", [])), "image_file": meta.get("image_file")}


# --------------------------------------------------------------------------- the model
class LLaDAV:
    """Offline LLaDA-V with the Forward interface of decode.py (see the module docstring)."""

    def __init__(self, device: str = "cuda:0", dtype: str = "bfloat16", attn: str = "sdpa", weights: str = WEIGHTS,
                 siglip: str = SIGLIP, register_hook: bool = True, autocast: bool = True,
                 autocast_dtype: Optional[str] = "float16"):  # S7: released loops autocast to fp16
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        if LLAVA_SRC not in sys.path:
            sys.path.insert(0, LLAVA_SRC)
        from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
        from llava.conversation import conv_templates
        from llava.hooks.fast_dllm_hook import register_fast_dllm_hook
        from llava.mm_utils import process_images, tokenizer_image_token
        from llava.model.builder import load_pretrained_model

        assert DEFAULT_IMAGE_TOKEN == IMAGE_TOKEN
        self._llava = {"IMAGE_TOKEN_INDEX": IMAGE_TOKEN_INDEX, "conv_templates": conv_templates,
                       "process_images": process_images, "tokenizer_image_token": tokenizer_image_token}
        self.device = torch.device(device)
        self.dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
        tokenizer, model, image_processor, max_length = load_pretrained_model(
            weights, None, MODEL_NAME, attn_implementation=attn, torch_dtype=dtype, device_map=device,
            overwrite_config={"mm_vision_tower": siglip})
        model.eval()
        self.tokenizer, self.model, self.image_processor, self.max_length = tokenizer, model, image_processor, max_length
        self.config = model.config
        self.hidden_size = int(model.config.hidden_size)
        self.vocab_size = int(model.lm_head.weight.shape[0])
        self.mask_id = MASK_ID
        self.forbidden_ids = list(FORBIDDEN_IDS)
        self.eot_id = int(tokenizer.convert_tokens_to_ids(EOT_TOKEN))
        # the hook's stop handling: tokenizer.encode(stop_str, add_special_tokens=False) (fast_dllm_hook.py:235-237)
        self.stop_sequences = [list(tokenizer.encode(EOT_TOKEN, add_special_tokens=False))]
        # the Fast-dLLM attention (accepts fast_dllm_cache) is installed in both modes so that exact mode equals
        # cached mode at refresh 1 bitwise; register_hook=False keeps the original attention (exact mode only)
        self.hook = register_fast_dllm_hook(model) if register_hook else None
        self.autocast = bool(autocast)
        self.autocast_dtype = getattr(torch, autocast_dtype) if isinstance(autocast_dtype, str) else (autocast_dtype or torch.float16)

    # ----------------------------------------------------------------- Forward interface
    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        return self.model.get_model().embed_tokens(ids.to(self.device))

    def _autocast(self):
        return torch.autocast(device_type=self.device.type, dtype=self.autocast_dtype,
                              enabled=self.autocast and self.device.type == "cuda")

    @torch.no_grad()
    def forward(self, x_embeds: torch.Tensor, cache=None):
        with self._autocast():
            if self.hook is not None:
                outputs = self.model.model(inputs_embeds=x_embeds, fast_dllm_cache=cache)
            else:
                if cache is not None:
                    raise RuntimeError("cached mode needs the Fast-dLLM attention hook (register_hook=True)")
                outputs = self.model.model(inputs_embeds=x_embeds)
            hidden = outputs[0]  # last hidden state after the final norm (fast_dllm_hook.py:301-302)
            logits = self.model.lm_head(hidden).float()
        return logits, hidden

    def slice_cache(self, cache, block_start: int):
        return [[t[:, :, :block_start] for t in layer] for layer in cache]

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    # ----------------------------------------------------------------- prompts
    def window(self, set_name: str) -> int:
        return SETS[set_name].window

    @torch.no_grad()
    def build_prompt(self, set_name: str, prompt_set, i: int, image=None) -> PromptInputs:
        """generate_demo.py:36-67 / smoke_llada_v.py: chat wrapping with conv_templates["llava_llada"] (the
        conversation's tokenizer set explicitly, otherwise get_prompt() calls the Hub), tokenizer_image_token,
        process_images with image_sizes, then prepare_inputs_labels_for_multimodal -> [1, P, D] embeddings."""
        IMAGE_TOKEN_INDEX = self._llava["IMAGE_TOKEN_INDEX"]
        conv_templates = self._llava["conv_templates"]
        process_images, tokenizer_image_token = self._llava["process_images"], self._llava["tokenizer_image_token"]
        if image is None:
            image = prompt_set.image(i)
        image = image.convert("RGB")
        question = question_text(set_name, prompt_set, i)
        conv = copy.deepcopy(conv_templates[CONV_TEMPLATE])
        conv.tokenizer = self.tokenizer  # IMPLEMENTATION_NOTES S2: avoids AutoTokenizer.from_pretrained('GSAI-ML/LLaDA-V')
        conv.append_message(conv.roles[0], question)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()
        input_ids = tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).to(self.device)
        image_tensor = process_images([image], self.image_processor, self.model.config)
        image_tensor = [t.to(dtype=self.dtype, device=self.device) for t in image_tensor]
        image_sizes = [image.size]
        (_, _, _, _, inputs_embeds, _) = self.model.prepare_inputs_labels_for_multimodal(
            input_ids, None, None, None, None, image_tensor, ["image"], image_sizes=image_sizes)
        meta = prompt_meta(set_name, prompt_set, i)
        n_text = int(input_ids.shape[1])
        meta.update({"prompt_text": prompt, "n_text_tokens": n_text, "n_prompt_embeds": int(inputs_embeds.shape[1]),
                     "n_image_tokens": int(inputs_embeds.shape[1]) - (n_text - 1), "tiles": list(image_tensor[0].shape),
                     "stop_sequences": self.stop_sequences})
        return PromptInputs(prompt_embeds=inputs_embeds, sample_id=meta["sample_id"], meta=meta, suffix_ids=None)

    def decode_text(self, ids, skip_special_tokens: bool = True) -> str:
        return self.tokenizer.decode(list(ids), skip_special_tokens=skip_special_tokens)
