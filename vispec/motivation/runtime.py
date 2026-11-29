"""Model loading and single-generation helpers shared by the GPU stages.

Everything here runs plain ViSpec: no policy is attached unless a stage attaches one of
the recorders from recorder.py.
"""

import os
import platform
import socket
import time

import numpy as np
import torch

DEFAULT_BASE_MODEL = "llava-hf/llava-v1.6-vicuna-7b-hf"
DEFAULT_SPEC_MODEL = "JLKang/ViSpec-llava-v1.6-vicuna-7b-hf"
DEFAULT_DEPTH = 3  # ViSpec defaults (exp.sh)
DEFAULT_TOTAL_TOKEN = 30
# SpecModel.from_pretrained falls back to this relative path when --spec-model-path is a
# Hub id (no local config.json), so the stages have to be started from the repository root.
_FALLBACK_SPEC_CONFIG = "./vispec/train/llava_1.6_7B_config.json"


def cuda_sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def load_model(base_model_path, spec_model_path, depth=DEFAULT_DEPTH,
               total_token=DEFAULT_TOTAL_TOKEN, top_k=8, num_q=2):
    """Load target + ViSpec draft exactly like vispec/evaluation/gen_spec_answer_*.py."""
    if os.environ.get("VISPEC_RL_POLICY"):
        raise RuntimeError("VISPEC_RL_POLICY is set; the motivation experiments run plain ViSpec. Unset it.")
    has_local_config = os.path.exists(os.path.join(spec_model_path, "config.json"))
    if not has_local_config and not os.path.exists(_FALLBACK_SPEC_CONFIG):
        raise RuntimeError(
            f"{_FALLBACK_SPEC_CONFIG} not found: start this command from the repository root "
            "(SpecModel.from_pretrained reads the draft config from that relative path)."
        )
    from ..model.spec_model_ours import SpecModel

    model = SpecModel.from_pretrained(
        base_model_path=base_model_path,
        spec_model_path=spec_model_path,
        total_token=total_token,
        depth=depth,
        top_k=top_k,
        torch_dtype="auto",
        low_cpu_mem_usage=True,
        device_map="auto",
        num_q=num_q,
    )
    model.eval()
    return model


def set_budget(model, depth, total_token):
    """Switch ViSpec's fixed budget on a loaded model (same effect as --depth / --total-token)."""
    model.spec_layer.depth = int(depth)
    model.spec_layer.total_tokens = int(total_token) - 1  # as in Model.__init__


def gpu_used_mb(device=0):
    """Memory in use on the visible GPU, including other processes."""
    free, total = torch.cuda.mem_get_info(device)
    return (total - free) / 2**20


def assert_gpu_idle(max_used_mb=1500):
    """Timing needs the whole GPU; also never share a GPU another job is using."""
    used = gpu_used_mb()
    if used > max_used_mb:
        raise RuntimeError(
            f"the visible GPU already has {used:.0f} MiB in use (CUDA_VISIBLE_DEVICES="
            f"{os.environ.get('CUDA_VISIBLE_DEVICES')}). Pick an idle GPU, or pass --allow-busy-gpu "
            "for stages that do not measure time."
        )


def env_info():
    info = {
        "host": socket.gethostname(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "torch_num_threads": torch.get_num_threads(),
    }
    try:
        import transformers

        info["transformers"] = transformers.__version__
    except Exception:  # pragma: no cover
        pass
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["cuda"] = torch.version.cuda
        info["cudnn"] = torch.backends.cudnn.version()
    return info


# --------------------------------------------------------------------------- generation
def run_vispec(model, inputs, temperature=0.0, max_new_tokens=512):
    """One ViSpec generation, timed like the benchmark scripts.

    wall covers vision encoding, prompt prefill and decoding (specgenerate start to end,
    CUDA synchronised on both sides).
    """
    prompt_len = inputs["input_ids"].shape[1]
    cuda_sync()
    t0 = time.perf_counter()
    output_ids, new_token, idx, accept = model.specgenerate(
        **inputs,
        temperature=temperature,
        log=True,
        return_acceptance_len=True,
        max_new_tokens=max_new_tokens,
    )
    cuda_sync()
    wall = time.perf_counter() - t0
    return {
        "tokens": output_ids[0, prompt_len:].tolist(),
        "new_token": int(new_token),
        "cycles": int(idx) + 1,
        "accept": [int(a) for a in accept],
        "wall": wall,
        "t0": t0,
    }


def _kv_cache(model):
    """Lazy KV cache, shared with specgenerate (same attributes, same initialisation)."""
    from ..model.kv_cache import initialize_past_key_values

    if hasattr(model, "past_key_values"):
        model.current_length_data.zero_()
    else:
        try:
            cache = initialize_past_key_values(model.base_model)
        except Exception:
            cache = initialize_past_key_values(model.base_model.language_model)
        model.past_key_values, model.past_key_values_data, model.current_length_data = cache
    return model.past_key_values


def run_baseline(model, inputs, temperature=0.0, max_new_tokens=512):
    """Target-only autoregressive decoding with the same KV-cache model ViSpec verifies with.

    Follows baseline_forward in vispec/evaluation/gen_baseline_answer_*.py. Differences:
    a token cap (max_new_tokens + 1, the earliest point where ViSpec stops) and no extra
    target forward after the EOS token.
    """
    from ..model.utils import prepare_logits_processor, reset_tree_mode

    input_ids = inputs["input_ids"]
    extra = {k: v for k, v in inputs.items() if k != "input_ids"}
    eos = model.tokenizer.eos_token_id
    processor = prepare_logits_processor(temperature=temperature) if temperature > 1e-5 else None

    cuda_sync()
    t0 = time.perf_counter()
    past = _kv_cache(model)
    reset_tree_mode(model)
    out = model.base_model(input_ids=input_ids, past_key_values=past, use_cache=True, **extra)
    cuda_sync()
    t1 = time.perf_counter()
    tokens = []
    for _ in range(max_new_tokens + 1):
        if processor is not None:
            logits = processor(None, out.logits[:, -1])
            nxt = torch.multinomial(torch.nn.functional.softmax(logits, dim=-1), 1)
        else:
            nxt = out.logits[:, -1:].argmax(dim=-1)
        token = int(nxt)
        tokens.append(token)
        if token == eos:
            break
        out = model.base_model(nxt, use_cache=True, past_key_values=past)
    cuda_sync()
    t2 = time.perf_counter()
    return {"tokens": tokens, "wall": t2 - t0, "decode_time": t2 - t1, "t0": t0}


def tokens_until_eos(tokens, eos_id):
    """Number of generated tokens up to and including the first EOS."""
    for i, tok in enumerate(tokens):
        if tok == eos_id:
            return i + 1
    return len(tokens)


def decode_text(tokenizer, tokens):
    """Text of a generation, cleaned like the benchmark scripts do."""
    ids = [t if t <= tokenizer.vocab_size else 0 for t in tokens]
    text = tokenizer.decode(ids, spaces_between_special_tokens=False)
    for special in tokenizer.special_tokens_map.values():
        for tok in special if isinstance(special, list) else [special]:
            text = text.replace(tok, "")
    return text.strip()


def prompt_stats(model, inputs):
    """Prompt length and number of image placeholder tokens."""
    input_ids = inputs["input_ids"]
    image_token = getattr(model.base_model.config, "image_token_index", None)
    n_img = int((input_ids == image_token).sum()) if image_token is not None else 0
    return int(input_ids.shape[1]), n_img


def image_stats(image, long_side=672):
    """Cheap visual-complexity proxies of a PIL image (after resizing the long side)."""
    w, h = image.size
    scale = long_side / max(w, h)
    grey = image.convert("L").resize((max(int(round(w * scale)), 2), max(int(round(h * scale)), 2)))
    g = np.asarray(grey, dtype=np.float32)
    hist = np.bincount(g.astype(np.uint8).ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    p = p[p > 0]
    entropy = float(-(p * np.log2(p)).sum())
    gx = np.abs(np.diff(g, axis=1)).mean() / 255.0
    gy = np.abs(np.diff(g, axis=0)).mean() / 255.0
    return {
        "width": int(w),
        "height": int(h),
        "entropy": entropy,  # bits, grey-level histogram
        "edge_density": float(gx + gy),  # mean absolute gradient
    }
