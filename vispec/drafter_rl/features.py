"""Teacher-forced target features, labels and the minimal feature cache (PREREG v2 section 3.2;
code_map.md section 2), plus the feature-extraction entrypoint.

One forward of the ViSpec KV-cache target (``SpecModel.forward`` with ``inputs_embeds``,
``past_key_values=None``) over prompt + response gives h_t (after the final norm) at every position
and the target logits. ``reset_tree_mode`` runs first (a stale tree mask corrupts the last ~30
positions) and every output is cloned out of inference mode. The cache keeps, per sample: token
ids, the image mask, the merged ``inputs_embeds`` at image positions, h_t at the pair positions
that survive the drafter's image compression (next token not an image token; the last image
token's own h is used by the drafter and is kept), the loop mask and the label-mismatch log
(positions t >= n-1 with argmax p_t != z_{t+1}). Target distributions p_t are recomputed from h
by the training code, never stored.

Public API
  image_token_id(spec_model) -> int | None
  model_device(spec_model) -> torch.device
  rope_limit(spec_model_or_drafter) -> int        (4096 for A0; the drafter's RoPE cache length)
  cut_at_eos(tokens, eos_id) -> list[int]          (keeps the EOS)
  find_loop_start(tokens, k=8, times=3) -> int | None
  merge_inputs(spec_model, input_ids, pixel_values=None, image_sizes=None) -> inputs_embeds [1, N, H]
  teacher_forced(spec_model, prompt_inputs, response_ids, *, loop_start=None, prompt_embeds=None,
                 image_mask=None, sample_id=None, store_dtype=torch.float16, max_positions=None)
      -> FeatureSample
  FeatureSample  fields ids int32 [N]; n; image_mask bool [N]; h_mask bool [N]; h [n_h, H];
                 img_embeds [n_img, H]; loop_mask bool [N]; mismatch int32 [k]; meta dict
                 .N .m .n_img .mismatch_rate .L ; .cpu() ; .save(path) ; FeatureSample.load(path, device)
                 .pair_frame(embed_weight, dtype=None, device=None) -> (h [1, L, H], emb [1, L, H],
                     image_mask [1, L]) for prefix_pass / topK_genrate (zeros at dropped pairs)
                 .full_h(dtype=None, device=None) -> [1, N, H] with zeros where h is not stored
  target_canary(spec_model, prompt_inputs, response_ids=()) -> sha256 hex of the fp16 target logits
  safe_name(sample_id) -> file stem
  extract(spec_model, items, out_dir, store_dtype=torch.float16, overwrite=False, log=print)
      -> summary dict; items are dicts {sample_id, inputs | inputs_fn, tokens, loop_start}
  main(argv) entrypoint:
      python -m vispec.drafter_rl.features --loader drafter_rl --prompt-set <name> \
          --trajectories <gen_greedy jsonl> --out-dir <dir> [--device cuda:0] [--shard i --num-shards k]
      trajectory rows: {"sample_id": str, "tokens": [response ids, cut at EOS], "loop_start": int|null}
"""

import argparse
import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

import torch

from ..model.utils import reset_tree_mode

FORMAT_VERSION = 1
LLAVA_NEXT = "LlavaNextForConditionalGeneration"
ROPE_MARGIN = 9  # n + m + 9 < rope limit (PREREG v2 section 3.2): 7x50 drafts 8 levels + 1
TENSOR_KEYS = ("ids", "image_mask", "h_mask", "h", "img_embeds", "loop_mask", "mismatch")


# --------------------------------------------------------------------------- small helpers
def _lm(spec_model):
    base = spec_model.base_model
    return base.language_model if hasattr(base, "language_model") else base


def _arch(spec_model) -> str:
    archs = getattr(spec_model.base_model.config, "architectures", None) or [""]
    return str(archs[0])


def model_device(spec_model) -> torch.device:
    return _lm(spec_model).lm_head.weight.device


def image_token_id(spec_model) -> Optional[int]:
    tok = getattr(spec_model.base_model.config, "image_token_index", None)
    return None if tok is None else int(tok)


def rope_limit(spec_model_or_drafter) -> int:
    drafter = getattr(spec_model_or_drafter, "spec_layer", spec_model_or_drafter)
    return int(drafter.layers[0].self_attn.rotary_emb.cos_cached.shape[2])


def cut_at_eos(tokens: Sequence[int], eos_id: Optional[int]) -> List[int]:
    out = [int(t) for t in tokens]
    if eos_id is None or eos_id < 0:
        return out
    for i, t in enumerate(out):
        if t == eos_id:
            return out[: i + 1]
    return out


def find_loop_start(tokens: Sequence[int], k: int = 8, times: int = 3) -> Optional[int]:
    """The earliest start index of a k-gram that occurs at least ``times`` times in ``tokens``
    (overlapping occurrences count), or None: "the response index of the first 8-gram seen 3 times"
    (PREREG v2 section 2.2). Same definition as gen_greedy.loop_start, which records the value
    that loop_mask uses; this helper is for recomputation only."""
    seq = [int(t) for t in tokens]
    counts: Dict[tuple, int] = {}
    grams = [tuple(seq[i : i + k]) for i in range(len(seq) - k + 1)]
    for g in grams:
        counts[g] = counts.get(g, 0) + 1
    for i, g in enumerate(grams):
        if counts[g] >= times:
            return i
    return None


def safe_name(sample_id) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(sample_id))


# --------------------------------------------------------------------------- merge
@torch.no_grad()
def merge_inputs(spec_model, input_ids: torch.Tensor, pixel_values=None, image_sizes=None) -> torch.Tensor:
    """Merged ``inputs_embeds`` [1, N, H] exactly as ``specgenerate`` builds them (spec_model_ours.py:351-391):
    the LM's token embeddings with the packed LLaVA-NeXT image features scattered over the image
    token positions. For a text-only target (the tiny model) it is the embedding lookup."""
    base = spec_model.base_model
    input_ids = input_ids.to(model_device(spec_model)).long()
    inputs_embeds = base.get_input_embeddings()(input_ids)
    if _arch(spec_model) != LLAVA_NEXT:
        if pixel_values is not None:
            raise ValueError("pixel_values given for a target that is not LLaVA-NeXT")
        return inputs_embeds
    if pixel_values is not None and pixel_values.size(0) > 0:
        cfg = base.config
        vision_feature_layer = cfg.vision_feature_layer
        vision_feature_select_strategy = cfg.vision_feature_select_strategy
        image_features = base.get_image_features(
            pixel_values,
            image_sizes,
            vision_feature_layer=vision_feature_layer,
            vision_feature_select_strategy=vision_feature_select_strategy,
        )
        image_features, _ = base.pack_image_features(
            image_features,
            image_sizes,
            vision_feature_select_strategy=vision_feature_select_strategy,
            image_newline=base.image_newline,
        )
        special = (input_ids == cfg.image_token_index).unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
        if inputs_embeds[special].numel() != image_features.numel():
            raise ValueError(
                f"image features and image tokens do not match: tokens {(input_ids == cfg.image_token_index).sum().item()}, "
                f"features {image_features.shape[0]}"
            )
        image_features = image_features.to(inputs_embeds.device, inputs_embeds.dtype)
        inputs_embeds = inputs_embeds.masked_scatter(special, image_features)
    return inputs_embeds


def _target_forward(spec_model, merged: torch.Tensor):
    """(logits [1, N, V] fp32, h [1, N, H]) of the KV-path target over ``merged``; tree mode reset first.
    Returned tensors are clones (ordinary tensors, not inference tensors)."""
    reset_tree_mode(spec_model)
    with torch.no_grad():
        _, logits, hidden = spec_model(input_ids=None, inputs_embeds=merged, past_key_values=None, output_orig=True)
        logits = logits.clone()
        hidden = hidden.clone()
    return logits, hidden


# --------------------------------------------------------------------------- the cache
@dataclass
class FeatureSample:
    ids: torch.Tensor  # int32 [N]
    n: int  # prompt length (image tokens included)
    image_mask: torch.Tensor  # bool [N]: z_t is an image token
    h_mask: torch.Tensor  # bool [N]: h_t is stored (pair t survives compression: z_{t+1} not an image token; t <= N-2)
    h: torch.Tensor  # [n_h, H] rows of h at the True positions of h_mask, in order
    img_embeds: torch.Tensor  # [n_img, H] merged inputs_embeds at the image positions, in order
    loop_mask: torch.Tensor  # bool [N]: response positions at or after n + loop_start
    mismatch: torch.Tensor  # int32 [k]: positions t >= n-1 with argmax p_t != z_{t+1}
    meta: dict = field(default_factory=dict)

    @property
    def N(self) -> int:
        return int(self.ids.numel())

    @property
    def m(self) -> int:
        return self.N - int(self.n)

    @property
    def L(self) -> int:
        return self.N - 1

    @property
    def n_img(self) -> int:
        return int(self.img_embeds.shape[0])

    @property
    def mismatch_rate(self) -> float:
        return float(self.mismatch.numel()) / max(self.m, 1)

    def cpu(self) -> "FeatureSample":
        return FeatureSample(**{k: getattr(self, k).cpu() for k in TENSOR_KEYS}, n=self.n, meta=dict(self.meta))

    def full_h(self, dtype=None, device=None) -> torch.Tensor:
        """[1, N, H] with the stored rows in place and zeros elsewhere (never read by the drafter)."""
        dev = device if device is not None else self.h.device
        dt = dtype if dtype is not None else self.h.dtype
        out = torch.zeros(self.N, self.h.shape[1], dtype=dt, device=dev)
        out[self.h_mask.to(dev)] = self.h.to(device=dev, dtype=dt)
        return out[None]

    def pair_frame(self, embed_weight: torch.Tensor, dtype=None, device=None):
        """Drafter inputs in the pair frame (t = 0..L-1, L = N-1): h [1, L, H] (zeros at dropped
        image pairs), emb [1, L, H] = embedding of z_{t+1} (``embed_weight`` rows for text, the cached
        image features for image tokens), image_mask [1, L] = the unshifted mask over pair positions,
        which ``Model.forward`` / ``topK_genrate`` shift themselves."""
        dev = device if device is not None else embed_weight.device
        dt = dtype if dtype is not None else embed_weight.dtype
        L, H = self.L, int(embed_weight.shape[1])
        ids = self.ids.long().to(dev)
        h = torch.zeros(L, H, dtype=dt, device=dev)
        keep = self.h_mask[:L].to(dev)
        h[keep] = self.h.to(device=dev, dtype=dt)
        emb = embed_weight.detach()[ids[1:]].to(dt)
        img_pos = self.image_mask.to(dev).nonzero().reshape(-1)
        if img_pos.numel():
            sel = img_pos >= 1
            emb[img_pos[sel] - 1] = self.img_embeds.to(device=dev, dtype=dt)[sel]
        return h[None], emb[None], self.image_mask[:L].to(dev)[None]

    def save(self, path: str) -> None:
        from safetensors.torch import save_file

        tensors = {k: getattr(self, k).detach().cpu().contiguous() for k in TENSOR_KEYS}
        meta = dict(self.meta)
        meta.update({"format_version": FORMAT_VERSION, "n": int(self.n)})
        metadata = {k: json.dumps(v) for k, v in meta.items()}
        tmp = path + ".tmp"
        save_file(tensors, tmp, metadata=metadata)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str, device="cpu") -> "FeatureSample":
        from safetensors import safe_open

        tensors = {}
        with safe_open(path, framework="pt", device=device) as f:
            raw_meta = f.metadata() or {}
            for k in TENSOR_KEYS:
                tensors[k] = f.get_tensor(k)
        meta = {k: json.loads(v) for k, v in raw_meta.items()}
        if meta.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"{path}: format_version {meta.get('format_version')!r} != {FORMAT_VERSION}")
        n = int(meta.pop("n"))
        meta.pop("format_version", None)
        return cls(n=n, meta=meta, **tensors)


# --------------------------------------------------------------------------- teacher forcing
def teacher_forced(
    spec_model,
    prompt_inputs: dict,
    response_ids: Sequence[int],
    *,
    loop_start: Optional[int] = None,
    prompt_embeds: Optional[torch.Tensor] = None,
    image_mask: Optional[torch.Tensor] = None,
    sample_id=None,
    store_dtype=torch.float16,
    max_positions: Optional[int] = None,
) -> FeatureSample:
    """One teacher-forced KV-path forward over prompt + response -> FeatureSample.

    prompt_inputs: ``PromptSet.build_inputs`` output (input_ids [1, n]; pixel_values and image_sizes
    for LLaVA-NeXT). response_ids: the trajectory, cut at the first EOS (EOS kept; a later EOS raises).
    prompt_embeds / image_mask override the merged prompt embeddings and the image positions (used
    by the CPU tests to compress a fake image run on the text-only tiny model). Asserts
    n + m + 9 < rope limit. Tensors stay on the model's device; ``store_dtype`` is fp16 as cached.
    """
    device = model_device(spec_model)
    pid = prompt_inputs["input_ids"].to(device).long().reshape(1, -1)
    n = int(pid.shape[1])
    resp = torch.as_tensor([int(t) for t in response_ids], dtype=torch.long, device=device)
    m = int(resp.numel())
    if m < 1:
        raise ValueError("the response is empty")
    eos = getattr(spec_model.tokenizer, "eos_token_id", None)
    eos_cut = False
    if eos is not None and int(eos) >= 0:
        hits = (resp == int(eos)).nonzero().reshape(-1)
        if hits.numel():
            if int(hits[0]) != m - 1:
                raise ValueError(f"response must be cut at the first EOS (EOS at response index {int(hits[0])} of {m})")
            eos_cut = True
    ids = torch.cat((pid[0], resp))
    N = n + m
    limit = int(max_positions) if max_positions is not None else rope_limit(spec_model)
    if N + ROPE_MARGIN >= limit:
        raise ValueError(f"n + m + {ROPE_MARGIN} = {N + ROPE_MARGIN} must be < {limit} (drafter RoPE cache)")
    if prompt_embeds is None:
        pe = merge_inputs(spec_model, pid, prompt_inputs.get("pixel_values"), prompt_inputs.get("image_sizes"))
    else:
        pe = prompt_embeds.to(device)
        if pe.shape[:2] != (1, n):
            raise ValueError(f"prompt_embeds must be [1, n, H]; got {tuple(pe.shape)} for n = {n}")
    with torch.no_grad():
        re_ = spec_model.base_model.get_input_embeddings()(resp[None]).to(pe.dtype)
        merged = torch.cat((pe, re_), dim=1)
    if image_mask is None:
        tok = image_token_id(spec_model)
        im = (ids == tok) if tok is not None else torch.zeros(N, dtype=torch.bool, device=device)
    else:
        im = image_mask.reshape(-1).bool().to(device)
        if im.numel() not in (n, N):
            raise ValueError("image_mask must cover the prompt or the whole sequence")
        im = torch.cat((im, torch.zeros(N - im.numel(), dtype=torch.bool, device=device)))
    if bool(im[n:].any()):
        raise ValueError("image tokens inside the response")
    logits, hidden = _target_forward(spec_model, merged)
    h = hidden[0]
    pred = logits[0, n - 1 : N - 1].argmax(dim=-1)
    mism = (pred != ids[n:N]).nonzero().reshape(-1) + (n - 1)
    shifted = torch.cat((im[1:], torch.zeros(1, dtype=torch.bool, device=device)))
    h_mask = ~shifted
    h_mask[N - 1] = False
    loop_mask = torch.zeros(N, dtype=torch.bool, device=device)
    if loop_start is not None and int(loop_start) >= 0:
        loop_mask[min(N, n + int(loop_start)) :] = True
    meta = {
        "sample_id": None if sample_id is None else str(sample_id),
        "m": m,
        "n_img": int(im.sum()),
        "loop_start": None if loop_start is None else int(loop_start),
        "eos_cut": bool(eos_cut),
        "mismatch_rate": float(mism.numel()) / m,
        "hidden": int(h.shape[1]),
        "store_dtype": str(store_dtype),
        "image_token_id": image_token_id(spec_model),
    }
    return FeatureSample(
        ids=ids.to(torch.int32),
        n=n,
        image_mask=im,
        h_mask=h_mask,
        h=h[h_mask].to(store_dtype),
        img_embeds=merged[0][im].to(store_dtype),
        loop_mask=loop_mask,
        mismatch=mism.to(torch.int32),
        meta=meta,
    )


def target_canary(spec_model, prompt_inputs: dict, response_ids: Sequence[int] = ()) -> str:
    """sha256 of the fp16 teacher-forced target logits over prompt (+ response). G0.12 for target jobs:
    store the value for a fixed input and compare at the start of every GPU job."""
    device = model_device(spec_model)
    pid = prompt_inputs["input_ids"].to(device).long().reshape(1, -1)
    merged = merge_inputs(spec_model, pid, prompt_inputs.get("pixel_values"), prompt_inputs.get("image_sizes"))
    if len(response_ids):
        resp = torch.as_tensor([int(t) for t in response_ids], dtype=torch.long, device=device)
        with torch.no_grad():
            merged = torch.cat((merged, spec_model.base_model.get_input_embeddings()(resp[None]).to(merged.dtype)), dim=1)
    logits, _ = _target_forward(spec_model, merged)
    data = logits.to(torch.float16).cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(f"{tuple(logits.shape)}|".encode() + data).hexdigest()


# --------------------------------------------------------------------------- extraction
def _read_index(path: str):
    rows = []
    if os.path.isfile(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def extract(spec_model, items: Iterable[dict], out_dir: str, store_dtype=torch.float16, overwrite: bool = False, log=print) -> dict:
    """Teacher-force every item and write ``<out_dir>/<safe_name(sample_id)>.safetensors`` plus one
    line per sample in ``<out_dir>/index.jsonl`` (resume-safe: ids already in the index are skipped
    unless ``overwrite``). Item keys: sample_id; inputs (dict) or inputs_fn (callable -> dict);
    tokens (response ids); loop_start (optional). Returns the pooled mismatch summary."""
    os.makedirs(out_dir, exist_ok=True)
    index_path = os.path.join(out_dir, "index.jsonl")
    done = {row["sample_id"] for row in _read_index(index_path)} if not overwrite else set()
    n_done = n_skip = positions = mismatches = 0
    for item in items:
        sid = str(item["sample_id"])
        if sid in done:
            n_skip += 1
            continue
        inputs = item["inputs"] if "inputs" in item else item["inputs_fn"]()
        sample = teacher_forced(
            spec_model, inputs, item["tokens"], loop_start=item.get("loop_start"), sample_id=sid, store_dtype=store_dtype
        )
        file = safe_name(sid) + ".safetensors"
        sample.cpu().save(os.path.join(out_dir, file))
        row = {
            "sample_id": sid,
            "file": file,
            "n": sample.n,
            "m": sample.m,
            "n_img": sample.n_img,
            "mismatch": int(sample.mismatch.numel()),
            "mismatch_rate": sample.mismatch_rate,
            "eos_cut": bool(sample.meta["eos_cut"]),
            "loop_start": sample.meta["loop_start"],
        }
        with open(index_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        done.add(sid)
        n_done += 1
        positions += sample.m
        mismatches += int(sample.mismatch.numel())
        if log is not None and n_done % 50 == 0:
            log(f"[features] {n_done} written, {n_skip} skipped, mismatch rate {mismatches / max(positions, 1):.4%}")
    summary = {
        "written": n_done,
        "skipped": n_skip,
        "response_positions": positions,
        "mismatches": mismatches,
        "mismatch_rate": mismatches / max(positions, 1),
    }
    if log is not None:
        log(f"[features] done: {json.dumps(summary)}")
    return summary


def _load_prompt_set(loader: str, name: str):
    if loader == "motivation":
        from ..motivation.data import load_prompt_set

        return load_prompt_set(name)
    if loader == "lossy":
        from ..lossy.prompts import load

        return load(name)
    if loader == "drafter_rl":
        from . import prompts  # written by the data agent: prompts.load(name) -> PromptSet-like

        return prompts.load(name)
    raise ValueError(f"unknown loader {loader!r}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="teacher-forced feature extraction (one process per device)")
    p.add_argument("--loader", choices=("motivation", "lossy", "drafter_rl"), default="drafter_rl")
    p.add_argument("--prompt-set", required=True)
    p.add_argument("--trajectories", required=True, help="jsonl: sample_id, tokens (cut at EOS), loop_start")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--base-model-path", default=None)
    p.add_argument("--spec-model-path", default=None)
    p.add_argument("--device", default="cuda:0", help="where build_inputs puts the tensors (the model follows CUDA_VISIBLE_DEVICES)")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--canary-out", default=None, help="write the target canary (first prompt, no response) to this json")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--store-dtype", choices=("float16", "float32"), default="float16")
    args = p.parse_args(argv)

    from ..motivation import runtime

    base_path = args.base_model_path or runtime.DEFAULT_BASE_MODEL
    spec_path = args.spec_model_path or runtime.DEFAULT_SPEC_MODEL
    prompts = _load_prompt_set(args.loader, args.prompt_set)
    traj = {}
    with open(args.trajectories) as f:
        for line in f:
            line = line.strip()
            if line:
                row = json.loads(line)
                traj[str(row["sample_id"])] = row
    device = args.device if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        # never share a GPU: the same guard as every other GPU entrypoint (one visible device, no other process,
        # <= 1 GB in use), checked right before the 7B target is loaded, not only when the launcher started
        from .replay import assert_gpu_free

        guard = assert_gpu_free("cuda:0")
        print(f"[features] GPU guard: {guard}", flush=True)
    model = runtime.load_model(base_path, spec_path)
    todo = [i for i in range(len(prompts)) if i % args.num_shards == args.shard]
    if args.limit is not None:
        todo = todo[: args.limit]
    missing = [prompts.sample_id(i) for i in todo if prompts.sample_id(i) not in traj]
    if missing:
        raise SystemExit(f"{len(missing)} prompts have no trajectory, e.g. {missing[:3]}")

    def items():
        for i in todo:
            sid = prompts.sample_id(i)
            row = traj[sid]
            yield {
                "sample_id": sid,
                "inputs_fn": lambda i=i: prompts.build_inputs(i, base_path, device),
                "tokens": row["tokens"],
                "loop_start": row.get("loop_start"),
            }

    if args.canary_out and todo:
        inputs = prompts.build_inputs(todo[0], base_path, device)
        digest = target_canary(model, inputs)
        with open(args.canary_out, "w") as f:
            json.dump({"sample_id": prompts.sample_id(todo[0]), "sha256": digest, "spec_model_path": spec_path, "base_model_path": base_path}, f, indent=2)
        print(f"[features] target canary {digest} written to {args.canary_out}", flush=True)
    store_dtype = torch.float16 if args.store_dtype == "float16" else torch.float32
    summary = extract(model, items(), args.out_dir, store_dtype=store_dtype, overwrite=args.overwrite)
    summary.update({"prompt_set": args.prompt_set, "shard": args.shard, "num_shards": args.num_shards, "spec_model_path": spec_path})
    with open(os.path.join(args.out_dir, f"summary.{args.shard}of{args.num_shards}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return 0


if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(main())
