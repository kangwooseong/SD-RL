"""Strict checkpoint I/O, frozen tensors, fingerprints and canaries for the ViSpec drafter
(``vispec.model.cnets_ours.Model``).

Why strict: ``spec_model_ours.SpecModel.from_pretrained`` and ``train/main_mtp.py`` load with
``strict=False`` and only print missing / unexpected keys, a ``module.`` or ``_orig_mod.`` prefix
leaves the whole drafter random, and a ``pytorch_model.bin`` next to ``model.safetensors`` silently
wins (code_map.md sections 5.3 and 8.2). Every loader here raises instead (PREREG v2 section 4.2
"saving", G0.7).

Public API (CPU / GPU agnostic; ``device`` selects where tensors land)
  DRAFTER_KEYS                      the 17 state-dict keys of a ViSpec drafter checkpoint (fixed order)
  WRAPPER_PREFIXES                  ("module.", "_orig_mod.")
  expected_shapes(config, num_q=2)  {key: torch.Size} for an EConfig-like config (bias=True, 1 layer)
  resolve_checkpoint(path_or_hub)   -> (model.safetensors path, config.json path); raises when a
                                    pytorch_model.bin shadows the safetensors file
  read_config(config_path)          -> (EConfig, raw dict)
  read_state_dict(safetensors_path) -> {key: CPU tensor}, exactly as stored (no filtering)
  strip_wrapper_prefixes(sd)        -> new dict with one leading wrapper prefix removed per key
  check_state_dict(sd, shapes)      raises ValueError on prefixed / missing / unexpected / mis-shaped keys
  load_state_dict_strict(model, sd) check against the model's own 17 shapes, then strict load
  load_drafter(path_or_hub, total_token=30, depth=3, top_k=8, num_q=2, device="cpu",
               dtype=torch.float32, finite=True) -> (Model, raw config dict)
  save_drafter(model_or_sd, out_dir, config_dict, num_q=2, overwrite=False)
      -> {"model": path, "config": path, "fingerprint": hex}; never writes pytorch_model.bin;
         strict reload + bitwise comparison after writing
  load_frozen_head(base_model_path, device="cpu")      -> nn.Linear fp32, requires_grad False
  load_frozen_embedding(base_model_path, device="cpu") -> fp32 tensor [vocab, hidden]
  frozen_head_from(spec_model, device=None)            -> nn.Linear fp32 copy of a SpecModel's lm_head
  embedding_matches_base(model, base_model_path)       -> (bool, max_abs_diff)
  tensor_sha256(t)                                     -> hex (dtype, shape and bytes)
  frozen_checksums(model, head=None)                   -> {"embed_tokens.weight": hex[, "lm_head.weight": hex]}
  assert_frozen_unchanged(model, reference, head=None)
  fingerprint(model_or_sd, dtype=None)                 -> hex over the 17 tensors in DRAFTER_KEYS order
  checkpoint_fingerprint(path_or_hub, dtype=None)      -> the same hex for a stored checkpoint
  canary_input(config, seed=CANARY_SEED, length=32, device="cpu", dtype=torch.float32) -> (h, ids)
  drafter_canary(model, head, seed=CANARY_SEED, length=32, dtype=torch.float16) -> hex of fp16 logits
"""

import copy
import hashlib
import json
import os
import re
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from ..model.cnets_ours import Model
from ..model.configs import EConfig

DRAFTER_KEYS = (
    "embed_tokens.weight",
    "fc.weight",
    "fc.bias",
    "img_fc.weight",
    "img_fc.bias",
    "imadpt.q",
    "imadpt.k_proj.weight",
    "imadpt.v_proj.weight",
    "imadpt.o_proj.weight",
    "layers.0.self_attn.q_proj.weight",
    "layers.0.self_attn.k_proj.weight",
    "layers.0.self_attn.v_proj.weight",
    "layers.0.self_attn.o_proj.weight",
    "layers.0.mlp.gate_proj.weight",
    "layers.0.mlp.up_proj.weight",
    "layers.0.mlp.down_proj.weight",
    "layers.0.post_attention_layernorm.weight",
)
WRAPPER_PREFIXES = ("module.", "_orig_mod.")
FROZEN_KEYS = ("embed_tokens.weight",)
SAFETENSORS_NAME = "model.safetensors"
CONFIG_NAME = "config.json"
SHADOW_NAME = "pytorch_model.bin"
HEAD_KEYS = ("language_model.lm_head.weight", "lm_head.weight")
EMBED_KEYS = ("language_model.model.embed_tokens.weight", "model.embed_tokens.weight")
INDEX_NAME = "model.safetensors.index.json"
CANARY_SEED = 20261130


# --------------------------------------------------------------------------- keys and shapes
def expected_shapes(config, num_q: int = 2) -> Dict[str, torch.Size]:
    """Shapes of the 17 tensors for a config with ``num_hidden_layers == 1`` and biased fc / img_fc."""
    if int(config.num_hidden_layers) != 1:
        raise ValueError(f"the 17-key drafter format has exactly one decoder layer, config has {config.num_hidden_layers}")
    V, H, I = int(config.vocab_size), int(config.hidden_size), int(config.intermediate_size)
    heads = int(config.num_attention_heads)
    kv_heads = int(getattr(config, "num_key_value_heads", None) or heads)
    d = H // heads
    return {
        "embed_tokens.weight": torch.Size([V, H]),
        "fc.weight": torch.Size([H, 2 * H]),
        "fc.bias": torch.Size([H]),
        "img_fc.weight": torch.Size([H, 2 * H]),
        "img_fc.bias": torch.Size([H]),
        "imadpt.q": torch.Size([int(num_q), heads, d]),
        "imadpt.k_proj.weight": torch.Size([heads * d, H]),
        "imadpt.v_proj.weight": torch.Size([heads * d, H]),
        "imadpt.o_proj.weight": torch.Size([H, heads * d]),
        "layers.0.self_attn.q_proj.weight": torch.Size([heads * d, H]),
        "layers.0.self_attn.k_proj.weight": torch.Size([kv_heads * d, H]),
        "layers.0.self_attn.v_proj.weight": torch.Size([kv_heads * d, H]),
        "layers.0.self_attn.o_proj.weight": torch.Size([H, heads * d]),
        "layers.0.mlp.gate_proj.weight": torch.Size([I, H]),
        "layers.0.mlp.up_proj.weight": torch.Size([I, H]),
        "layers.0.mlp.down_proj.weight": torch.Size([H, I]),
        "layers.0.post_attention_layernorm.weight": torch.Size([H]),
    }


def strip_wrapper_prefixes(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Remove one leading ``module.`` / ``_orig_mod.`` (in any order, repeatedly) from every key."""
    out = {}
    for key, value in sd.items():
        clean = key
        changed = True
        while changed:
            changed = False
            for prefix in WRAPPER_PREFIXES:
                if clean.startswith(prefix):
                    clean = clean[len(prefix):]
                    changed = True
        if clean in out:
            raise ValueError(f"two keys collapse onto {clean!r} after stripping wrapper prefixes")
        out[clean] = value
    return out


def check_state_dict(sd: Dict[str, torch.Tensor], shapes: Dict[str, torch.Size]) -> None:
    """Exactly the keys of ``shapes`` with those shapes; floating point; no wrapper prefixes."""
    prefixed = [k for k in sd if k.startswith(WRAPPER_PREFIXES)]
    if prefixed:
        raise ValueError(f"state dict has wrapper-prefixed keys (module. / _orig_mod.): {prefixed[:4]}{' ...' if len(prefixed) > 4 else ''}")
    missing = sorted(set(shapes) - set(sd))
    unexpected = sorted(set(sd) - set(shapes))
    if missing or unexpected:
        raise ValueError(f"state dict keys differ from the {len(shapes)}-key drafter format: missing={missing} unexpected={unexpected}")
    for key, shape in shapes.items():
        t = sd[key]
        if not isinstance(t, torch.Tensor):
            raise ValueError(f"{key}: not a tensor")
        if tuple(t.shape) != tuple(shape):
            raise ValueError(f"{key}: shape {tuple(t.shape)} != expected {tuple(shape)}")
        if not torch.is_floating_point(t):
            raise ValueError(f"{key}: dtype {t.dtype} is not floating point")


def model_shapes(model: Model) -> Dict[str, torch.Size]:
    """The 17 shapes of a built ``Model``; raises if the model's own state dict is not the 17-key format."""
    shapes = {k: v.shape for k, v in model.state_dict().items()}
    if set(shapes) != set(DRAFTER_KEYS):
        raise ValueError(f"the model's state dict is not the 17-key drafter format: {sorted(set(shapes) ^ set(DRAFTER_KEYS))}")
    return shapes


def load_state_dict_strict(model: Model, sd: Dict[str, torch.Tensor]) -> None:
    check_state_dict(sd, model_shapes(model))
    result = model.load_state_dict(sd, strict=True)
    if result.missing_keys or result.unexpected_keys:  # cannot happen after the check; belt and braces
        raise ValueError(f"strict load failed: missing={result.missing_keys} unexpected={result.unexpected_keys}")


# --------------------------------------------------------------------------- files
def _hub_file(repo_id: str, filename: str) -> str:
    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download(repo_id, filename, local_files_only=True)
    except Exception:
        return hf_hub_download(repo_id, filename)


def resolve_checkpoint(path_or_hub: str) -> Tuple[str, str]:
    """(safetensors path, config path) of a local checkpoint directory or a Hub repo id.

    Raises FileNotFoundError when either file is missing and RuntimeError when a
    ``pytorch_model.bin`` sits next to the safetensors file (it would shadow it in the stock loader).
    """
    looks_like_hub = re.fullmatch(r"[\w.-]+/[\w.-]+", path_or_hub) is not None and not os.path.exists(path_or_hub)
    if os.path.isdir(path_or_hub) or not looks_like_hub:
        directory = path_or_hub
        if not os.path.isdir(directory):
            raise FileNotFoundError(f"{directory} is not a checkpoint directory (nor a Hub id of the form namespace/name)")
        st_path = os.path.join(directory, SAFETENSORS_NAME)
        cfg_path = os.path.join(directory, CONFIG_NAME)
        for p in (st_path, cfg_path):
            if not os.path.isfile(p):
                raise FileNotFoundError(f"{p} does not exist")
    else:
        st_path = _hub_file(path_or_hub, SAFETENSORS_NAME)
        cfg_path = _hub_file(path_or_hub, CONFIG_NAME)
        directory = os.path.dirname(st_path)
    shadow = os.path.join(directory, SHADOW_NAME)
    if os.path.exists(shadow):
        raise RuntimeError(f"{shadow} shadows {SAFETENSORS_NAME}: refusing to load (remove the .bin or point at a clean directory)")
    return st_path, cfg_path


def read_config(config_path: str) -> Tuple[EConfig, dict]:
    with open(config_path, "r") as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"{config_path}: not a JSON object")
    config = EConfig.from_dict(dict(raw))
    return config, raw


def read_state_dict(safetensors_path: str) -> Dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    return load_file(safetensors_path, device="cpu")


def load_drafter(
    path_or_hub: str,
    total_token: int = 30,
    depth: int = 3,
    top_k: int = 8,
    num_q: int = 2,
    device="cpu",
    dtype=torch.float32,
    finite: bool = True,
) -> Tuple[Model, dict]:
    """Build ``cnets_ours.Model`` from a checkpoint and load it strictly (eval mode, ``init_tree`` done).

    ``finite=True`` also rejects a checkpoint with NaN / Inf values. The embedding is frozen as
    ``Model.__init__`` leaves it. Returns the model and the raw ``config.json`` dict (to pass on to
    ``save_drafter``).
    """
    st_path, cfg_path = resolve_checkpoint(path_or_hub)
    config, raw = read_config(cfg_path)
    model = Model(
        config,
        load_emb=False,
        bias=bool(raw.get("bias", True)),
        total_tokens=int(total_token),
        depth=int(depth),
        top_k=int(top_k),
        threshold=1.0,
        num_q=int(num_q),
    )
    sd = read_state_dict(st_path)
    load_state_dict_strict(model, sd)
    if finite:
        bad = [k for k, v in sd.items() if not bool(torch.isfinite(v).all())]
        if bad:
            raise ValueError(f"{st_path}: non-finite values in {bad}")
    model.to(device=device, dtype=dtype)
    model.init_tree()  # after the dtype cast, as SpecModel.__init__ does
    model.eval()
    for p in model.embed_tokens.parameters():
        p.requires_grad_(False)
    return model, raw


def _state_dict_of(model_or_sd) -> Dict[str, torch.Tensor]:
    if isinstance(model_or_sd, nn.Module):
        return strip_wrapper_prefixes(model_or_sd.state_dict())
    return strip_wrapper_prefixes(dict(model_or_sd))


def save_drafter(model_or_sd, out_dir: str, config_dict: dict, num_q: int = 2, overwrite: bool = False) -> Dict[str, str]:
    """Write ``model.safetensors`` (fp32, exactly the 17 keys) and ``config.json`` into ``out_dir``.

    Wrapper prefixes of a DDP / compiled model are stripped first. Never writes a pytorch_model.bin
    and refuses a directory that contains one. After writing, the file is re-read and compared
    bitwise with what was written, and the checkpoint fingerprint is returned.
    """
    sd = _state_dict_of(model_or_sd)
    config = EConfig.from_dict(dict(config_dict))
    check_state_dict(sd, expected_shapes(config, num_q))
    tensors = {k: sd[k].detach().to("cpu", torch.float32).contiguous() for k in DRAFTER_KEYS}
    os.makedirs(out_dir, exist_ok=True)
    shadow = os.path.join(out_dir, SHADOW_NAME)
    if os.path.exists(shadow):
        raise RuntimeError(f"{shadow} exists: a .bin would shadow the safetensors file in the stock loader; refusing to save here")
    st_path = os.path.join(out_dir, SAFETENSORS_NAME)
    cfg_path = os.path.join(out_dir, CONFIG_NAME)
    if not overwrite and (os.path.exists(st_path) or os.path.exists(cfg_path)):
        raise FileExistsError(f"{out_dir} already holds a checkpoint (pass overwrite=True)")
    from safetensors.torch import save_file

    tmp = st_path + ".tmp"
    save_file(tensors, tmp, metadata={"format": "pt"})
    os.replace(tmp, st_path)
    tmp_cfg = cfg_path + ".tmp"
    with open(tmp_cfg, "w") as f:
        json.dump(config_dict, f, indent=2)
        f.write("\n")
    os.replace(tmp_cfg, cfg_path)
    # strict reload and bitwise check
    back = read_state_dict(st_path)
    check_state_dict(back, expected_shapes(config, num_q))
    for k in DRAFTER_KEYS:
        if not torch.equal(back[k], tensors[k]):
            raise RuntimeError(f"{st_path}: {k} differs after reload")
    return {"model": st_path, "config": cfg_path, "fingerprint": fingerprint(tensors)}


# --------------------------------------------------------------------------- frozen head / embedding
def _base_dir(base_model_path: str) -> str:
    if os.path.isdir(base_model_path):
        return base_model_path
    return os.path.dirname(_hub_file(base_model_path, INDEX_NAME))


def _read_base_tensor(base_model_path: str, candidates) -> torch.Tensor:
    """Read one tensor of the (sharded) base checkpoint by trying the candidate keys in order."""
    from safetensors import safe_open

    directory = _base_dir(base_model_path)
    index_path = os.path.join(directory, INDEX_NAME)
    if os.path.isfile(index_path):
        with open(index_path) as f:
            weight_map = json.load(f)["weight_map"]
        for key in candidates:
            if key in weight_map:
                shard = os.path.join(directory, weight_map[key])
                if not os.path.isfile(shard) and not os.path.isdir(base_model_path):
                    shard = _hub_file(base_model_path, weight_map[key])
                with safe_open(shard, framework="pt", device="cpu") as f:
                    return f.get_tensor(key)
        raise KeyError(f"{index_path}: none of {candidates} in weight_map")
    single = os.path.join(directory, SAFETENSORS_NAME)
    if os.path.isfile(single):
        with safe_open(single, framework="pt", device="cpu") as f:
            for key in candidates:
                if key in f.keys():
                    return f.get_tensor(key)
    raise FileNotFoundError(f"{directory}: no {INDEX_NAME} / {SAFETENSORS_NAME} holding {candidates}")


def load_frozen_head(base_model_path: str, device="cpu") -> nn.Linear:
    """The target's lm_head as a frozen fp32 ``nn.Linear`` (``language_model.lm_head.weight`` of the
    LLaVA-NeXT shards, or ``lm_head.weight``), as ``main_mtp.py:95-146`` intends."""
    w = _read_base_tensor(base_model_path, HEAD_KEYS).float()
    head = nn.Linear(w.shape[1], w.shape[0], bias=False)
    head.weight.data = w
    head.to(device)
    head.eval()
    for p in head.parameters():
        p.requires_grad_(False)
    return head


def load_frozen_embedding(base_model_path: str, device="cpu") -> torch.Tensor:
    """The target's input embedding table as an fp32 tensor [vocab, hidden] (``requires_grad`` False)."""
    return _read_base_tensor(base_model_path, EMBED_KEYS).float().to(device).requires_grad_(False)


def frozen_head_from(spec_model, device=None) -> nn.Linear:
    """fp32 frozen copy of a loaded SpecModel's lm_head (the tiny test model or a loaded target)."""
    base = spec_model.base_model
    lm_head = base.language_model.lm_head if hasattr(base, "language_model") else base.lm_head
    w = lm_head.weight.detach().float().clone()
    head = nn.Linear(w.shape[1], w.shape[0], bias=False)
    head.weight.data = w
    head.to(device if device is not None else lm_head.weight.device)
    head.eval()
    for p in head.parameters():
        p.requires_grad_(False)
    return head


def embedding_matches_base(model: Model, base_model_path: str) -> Tuple[bool, float]:
    """Does the drafter's frozen ``embed_tokens`` equal the target table (``float()`` of the fp16 table)?"""
    base = load_frozen_embedding(base_model_path)
    mine = model.embed_tokens.weight.detach().float().cpu()
    if mine.shape != base.shape:
        return False, float("inf")
    diff = float((mine - base).abs().max())
    return diff == 0.0, diff


# --------------------------------------------------------------------------- checksums / fingerprints
def _tensor_bytes(t: torch.Tensor) -> bytes:
    t = t.detach().cpu().contiguous()
    return t.reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b""


def tensor_sha256(t: torch.Tensor) -> str:
    h = hashlib.sha256()
    h.update(f"{str(t.dtype)}|{tuple(t.shape)}|".encode())
    h.update(_tensor_bytes(t))
    return h.hexdigest()


def frozen_checksums(model: Model, head: Optional[nn.Module] = None) -> Dict[str, str]:
    sd = _state_dict_of(model)
    out = {k: tensor_sha256(sd[k]) for k in FROZEN_KEYS}
    if head is not None:
        w = head.weight if isinstance(head, nn.Module) else head
        out["lm_head.weight"] = tensor_sha256(w)
    return out


def assert_frozen_unchanged(model: Model, reference: Dict[str, str], head: Optional[nn.Module] = None) -> None:
    now = frozen_checksums(model, head)
    changed = [k for k in reference if now.get(k) != reference[k]]
    if changed:
        raise RuntimeError(f"frozen tensors changed: {changed}")


def frozen_checksums_of_checkpoint(path_or_hub: str, dtype=None) -> Dict[str, str]:
    """Checksums of the FROZEN_KEYS tensors as stored in a checkpoint file, cast to ``dtype`` first
    (None = as stored). ``tensor_sha256`` hashes dtype, shape and bytes, so a drafter loaded in fp16
    must be compared with the fp32 file's tensors cast to fp16 (a0_identity.json holds fp32 values)."""
    sd = read_state_dict(resolve_checkpoint(path_or_hub)[0])
    out = {}
    for k in FROZEN_KEYS:
        t = sd[k]
        out[k] = tensor_sha256(t.to(dtype) if dtype is not None else t)
    return out


def fingerprint(model_or_sd, dtype=None) -> str:
    """sha256 over the 17 tensors in DRAFTER_KEYS order (key, dtype, shape, bytes). ``dtype`` casts
    every tensor first: compare a live fp16 drafter with its fp32 checkpoint at dtype=torch.float16."""
    sd = _state_dict_of(model_or_sd)
    missing = [k for k in DRAFTER_KEYS if k not in sd]
    if missing:
        raise ValueError(f"fingerprint: missing keys {missing}")
    h = hashlib.sha256()
    for k in DRAFTER_KEYS:
        t = sd[k].detach()
        if dtype is not None:
            t = t.to(dtype)
        h.update(f"{k}|{str(t.dtype)}|{tuple(t.shape)}|".encode())
        h.update(_tensor_bytes(t))
    return h.hexdigest()


def checkpoint_fingerprint(path_or_hub: str, dtype=None) -> str:
    st_path, _ = resolve_checkpoint(path_or_hub)
    return fingerprint(read_state_dict(st_path), dtype=dtype)


# --------------------------------------------------------------------------- canary
def canary_input(config, seed: int = CANARY_SEED, length: int = 32, device="cpu", dtype=torch.float32):
    """Fixed, seeded drafter input: target-like features h [1, length, hidden] ~ N(0, 1) and token
    ids [1, length] drawn uniformly from the vocabulary (no image tokens are special here)."""
    gen = torch.Generator().manual_seed(int(seed))
    H, V = int(config.hidden_size), int(config.vocab_size)
    h = torch.randn(1, int(length), H, generator=gen)
    ids = torch.randint(0, V, (1, int(length)), generator=gen)
    return h.to(device=device, dtype=dtype), ids.to(device)


def drafter_canary(model: Model, head, seed: int = CANARY_SEED, length: int = 32, dtype=torch.float16) -> str:
    """sha256 of the drafter's ``dtype`` logits (default fp16, as deployed) on ``canary_input``.

    ``head`` is an nn.Linear or a weight tensor [vocab, hidden]. A model whose parameters are not
    already in ``dtype`` is deep-copied and cast (the live fp16 drafter needs no copy). The
    drafter's module state (``last_img_hidden``, ``stable_kv``, ``tree_mask``) is restored afterwards.
    G0.12: run at the start of every drafter GPU job and compare with the stored value.
    """
    param_dtype = model.embed_tokens.weight.dtype
    work = model if param_dtype == dtype else copy.deepcopy(model).to(dtype)
    device = work.embed_tokens.weight.device
    w = head.weight if isinstance(head, nn.Module) else head
    w = w.detach().to(device=device, dtype=dtype)
    cfg = work.layers[0].self_attn.config
    h, ids = canary_input(cfg, seed=seed, length=length, device=device, dtype=dtype)
    saved = (getattr(work, "last_img_hidden", None), getattr(work, "stable_kv", None), getattr(work, "tree_mask", None))
    try:
        work.tree_mask = None  # a tree mask left by topK_genrate would corrupt a plain forward (code_map 9C)
        with torch.no_grad():
            f = work(h, input_ids=ids)
            logits = F.linear(f, w)
    finally:
        work.last_img_hidden, work.stable_kv, work.tree_mask = saved
    return tensor_sha256(logits.to(torch.float16))
