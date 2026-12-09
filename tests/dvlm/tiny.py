"""Tiny CPU stand-in for the LLaDA-V language tower (PREREG_draft.md section 10): a 2-layer fully
bidirectional transformer (RoPE attention as modeling_llada.py, RMSNorm, SwiGLU-free MLP), vocab 64,
mask id 63, seeded random init, with the same Forward interface as vispec/dvlm/model.py:
  forward(inputs_embeds, cache=None) -> (logits float32 [1, T, V], hidden [1, T, D])
  embed(ids) -> [.., D];  slice_cache(cache, block_start)
The ``cache`` argument reproduces the Fast-dLLM hook semantics (fast_dllm_hook.py:92-115, 287-301,
476-481): ``cache=[]`` is a full forward that appends one (K, V) pair per layer; a filled cache is an
incremental forward over the block only (positions offset by the cached length, keys/values of the
prefix concatenated in front); ``cache=None`` is a plain full forward.

Plus a prompt/image stand-in (``TinyPrompts``) so vispec/dvlm/decode.py runs end to end on a CPU:
prompt embeddings = token embeddings of random ids followed by random "image" vectors that are not
in the vocabulary, one stop sequence [EOS_ID], a stable sample id and a group key per prompt.

Recipe: ``model = tiny_model()`` (seed DEFAULT_SEED = 1); ``prompts = TinyPrompts(n=6, seed=0)``;
``prompt = prompts.prompt(i)``; then ``decode.decode(model, prompt, policy, gen_length=24,
stop_sequences=prompts.stop_sequences)``. Everything is deterministic given the seeds (fp32, CPU).
Importing this module never touches a GPU and it is not an entrypoint (no setproctitle).
"""

import hashlib
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from vispec.dvlm.decode import PromptInputs  # noqa: E402

VOCAB = 64
DEFAULT_SEED = 1  # seed 1 at head_scale 3: EOS reached on 2 of 8 prompts (L = 24), factor f = 1 saves ~1/3 of the steps
MASK_ID = 63
EOS_ID = 62
FORBIDDEN_IDS = (60, 61)  # stand-ins for the hook's forbidden ids (fast_dllm_hook.py:304)
D_MODEL = 32
N_HEADS = 4
N_LAYERS = 2
D_FFN = 64


def _rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def _rope(q, k, positions, head_dim, base=10000.0):
    """Rotary embedding as LLaDARotaryEmbedding / apply_rotary_pos_emb (fp32)."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    freqs = positions.float()[:, None] * inv_freq[None, :]  # [T, hd/2]
    emb = torch.cat((freqs, freqs), dim=-1)  # [T, hd]
    cos, sin = emb.cos()[None, None], emb.sin()[None, None]  # [1, 1, T, hd]
    return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        var = x.pow(2).mean(-1, keepdim=True)
        return self.weight * (x * torch.rsqrt(var + self.eps))


class TinyLayer(nn.Module):
    def __init__(self, d, n_heads, d_ffn):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, d // n_heads
        self.q_proj, self.k_proj, self.v_proj, self.o_proj = (nn.Linear(d, d, bias=False) for _ in range(4))
        self.up, self.down = nn.Linear(d, d_ffn, bias=False), nn.Linear(d_ffn, d, bias=False)
        self.norm1, self.norm2 = RMSNorm(d), RMSNorm(d)

    def forward(self, h, cache, layer_idx):
        bsz, T, d = h.shape
        x = self.norm1(h)
        q = self.q_proj(x).view(bsz, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, T, self.n_heads, self.head_dim).transpose(1, 2)
        # fast_dllm_hook.py:96-102: positions are offset by the cached length when this layer has a cache entry
        cache_offset = 0
        if cache and len(cache) > layer_idx:
            cache_offset = cache[layer_idx][0].shape[-2]
        positions = torch.arange(T) + cache_offset
        q, k = _rope(q, k, positions, self.head_dim)
        # fast_dllm_hook.py:109-115: fill on the refresh forward, concatenate on an incremental forward
        if cache is not None:
            if len(cache) <= layer_idx:
                cache.append((k, v))
            else:
                pk, pv = cache[layer_idx]
                k = torch.cat([pk, k], dim=-2)
                v = torch.cat([pv, v], dim=-2)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=False)  # bidirectional
        a = a.transpose(1, 2).contiguous().view(bsz, T, d)
        h = h + self.o_proj(a)
        h = h + self.down(F.gelu(self.up(self.norm2(h))))
        return h


class TinyDLLM(nn.Module):
    """forward(inputs_embeds, cache=None) -> (logits, hidden); embed(ids); slice_cache(cache, block_start)."""

    def __init__(self, seed=DEFAULT_SEED, vocab=VOCAB, d=D_MODEL, n_heads=N_HEADS, n_layers=N_LAYERS, d_ffn=D_FFN,
                 head_scale=3.0):
        super().__init__()
        g = torch.Generator().manual_seed(int(seed))
        self.vocab, self.mask_id, self.eos_id = vocab, MASK_ID, EOS_ID
        self.forbidden_ids = list(FORBIDDEN_IDS)
        self.hidden_size = d
        self.embed_tokens = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList(TinyLayer(d, n_heads, d_ffn) for _ in range(n_layers))
        self.norm = RMSNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        with torch.no_grad():
            for p in self.parameters():
                if p.dim() >= 2:
                    p.copy_(torch.randn(p.shape, generator=g) * (1.0 / p.shape[-1] ** 0.5))
            # a larger head scale gives peaked, context-dependent argmax distributions
            self.lm_head.weight.mul_(head_scale)
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @property
    def device(self):
        return self.lm_head.weight.device

    @property
    def dtype(self):
        return self.lm_head.weight.dtype

    def embed(self, ids):
        return self.embed_tokens(ids)

    @torch.no_grad()
    def forward(self, inputs_embeds, cache=None):
        h = inputs_embeds
        for li, layer in enumerate(self.layers):
            h = layer(h, cache, li)
        h = self.norm(h)
        logits = self.lm_head(h).float()
        return logits, h

    @staticmethod
    def slice_cache(cache, block_start):
        """fast_dllm_hook.py:476-481 (_create_cache_slice): keep the K/V of positions < block_start."""
        return [[t[:, :, :block_start] for t in layer] for layer in cache]


_MODELS = {}


def tiny_model(seed=DEFAULT_SEED, **kwargs):
    key = (int(seed), tuple(sorted(kwargs.items())))
    if key not in _MODELS:
        _MODELS[key] = TinyDLLM(seed=seed, **kwargs)
    return _MODELS[key]


class TinyPrompts:
    """Prompt/image stand-in: prompt(i) -> PromptInputs with [1, P, D] embeddings (text ids drawn from
    1..59 followed by ``n_image`` random vectors), sample_id(i), meta(i) with a group key (two prompts
    per group), stop_sequences = [[EOS_ID]]. ``prompt(i, suffix_ids=[...])`` adds a generation suffix."""

    def __init__(self, n=6, seed=0, model=None, prompt_len=10, n_image=6, name="tiny"):
        self.n, self.seed, self.name = int(n), int(seed), str(name)
        self.model = model if model is not None else tiny_model()
        self.prompt_len, self.n_image = int(prompt_len), int(n_image)
        self.stop_sequences = [[EOS_ID]]

    def __len__(self):
        return self.n

    def sample_id(self, i):
        return f"{self.name}-{i:03d}"

    def sample_ids(self):
        return [self.sample_id(i) for i in range(self.n)]

    def meta(self, i):
        return {"dataset": self.name, "sample_id": self.sample_id(i), "index": int(i), "group": f"g{i // 2}",
                "question": "", "window": None}

    def text_ids(self, i):
        g = torch.Generator().manual_seed(self.seed * 1000003 + int(i))
        return torch.randint(1, 60, (1, self.prompt_len), generator=g)

    @torch.no_grad()
    def prompt(self, i, suffix_ids=None):
        g = torch.Generator().manual_seed(self.seed * 7919 + int(i) + 1)
        ids = self.text_ids(i)
        text = self.model.embed(ids)
        image = torch.randn(1, self.n_image, self.model.hidden_size, generator=g) * text.std()
        embeds = torch.cat([text[:, :4], image, text[:, 4:]], dim=1)
        meta = self.meta(i)
        meta.update({"n_text_tokens": int(ids.shape[1]), "n_image_tokens": self.n_image,
                     "n_prompt_embeds": int(embeds.shape[1])})
        return PromptInputs(prompt_embeds=embeds, sample_id=self.sample_id(i), meta=meta,
                            suffix_ids=list(suffix_ids) if suffix_ids else None)


def stable_int(s):
    return int(hashlib.sha1(str(s).encode()).hexdigest()[:8], 16)
