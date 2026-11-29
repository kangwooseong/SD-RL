"""CPU-only tiny ViSpec model for tests.

``build_tiny_spec_model`` returns a real ``vispec.model.spec_model_ours.SpecModel``: the
target is the repository's KV-cache LLaMA (``modeling_llama_kv.LlamaForCausalLM``, text-only
branch) and the draft is a real ``cnets_ours.Model``, both with a few thousand seeded random
parameters. The repository's own ``specgenerate`` / ``topK_genrate`` / ``utils.*`` code then
runs on a CPU in milliseconds. Nothing is downloaded and no tokenizer files are read.

How the tiny model is made useful
  * target: random weights with a scale that gives peaked next-token distributions and
    context-dependent output (HF's default 0.02 init gives a near-uniform bigram model).
    The EOS row of lm_head is zeroed (``allow_eos=False``), so generations only end at
    ``max_new_tokens``; point ``model.tokenizer.eos_token_id`` at a token of the greedy
    output to exercise the EOS stop.
  * draft: random weights, embeddings copied from the target (as in ViSpec), and
    ``draft="fit"`` solves the draft's ``fc`` in closed form so that
    fc([e(x_{t+1}), h_t]) ~ h_{t+1} on the target's own sequences. That is EAGLE's feature
    regression without SGD; the random decoder layer on top acts as noise
    (``draft_layer_scale``). ``draft="random"`` is chance level (accept length 0 in ~3/4
    of the cycles), the default "fit" accepts >= 1 draft token in ~80% and >= 3 in ~20%
    of the cycles at (depth 3, total_token 30).

Everything is deterministic given ``seed`` (same weights and outputs for 1, 4 and 64
threads on the machine this was written on). With PyTorch's default thread count the tiny
runs are ~8x slower than single-threaded: call ``limit_threads()`` first.

Importing this module never touches a GPU and it is not an entrypoint.
"""

import contextlib
import os
import sys
from typing import Dict

import torch
import torch.nn as nn

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:  # allows `python tests/motivation/test_tiny_spec.py`
    sys.path.insert(0, _REPO_ROOT)

from transformers import LlamaConfig  # noqa: E402

from vispec.model.cnets_ours import Model  # noqa: E402
from vispec.model.configs import EConfig  # noqa: E402
from vispec.model.kv_cache import KVCache  # noqa: E402
from vispec.model.modeling_llama_kv import LlamaForCausalLM as KVLlamaForCausalLM  # noqa: E402
from vispec.model.spec_model_ours import SpecModel  # noqa: E402

BOS_TOKEN_ID = 0


def limit_threads(n=1):
    """Tiny matrices: one thread is ~8x faster than the default of one thread per core."""
    torch.set_num_threads(int(n))


# --------------------------------------------------------------------------- model
class TinyTokenizer:
    """Stand-in for the tokenizer: specgenerate only reads ``eos_token_id``."""

    special_tokens_map: Dict[str, str] = {}

    def __init__(self, vocab_size, eos_token_id, bos_token_id=BOS_TOKEN_ID):
        self.vocab_size = int(vocab_size)
        # specgenerate evaluates `eos_token_id in input_ids[...]`, which rejects None
        self.eos_token_id = -1 if eos_token_id is None else int(eos_token_id)
        self.bos_token_id = bos_token_id
        self.pad_token_id = bos_token_id

    def convert_tokens_to_ids(self, token):  # only used with is_llama3=True
        return -1

    def decode(self, ids, **kwargs):
        return " ".join(str(int(i)) for i in ids)


def make_cpu_kv_cache(base_model):
    """Same structure as kv_cache.initialize_past_key_values (one device), minus its CUDA assert.

    Returns (past_key_values, past_key_values_data, current_length_data): a list of
    [key KVCache, value KVCache] per layer, a one-element list holding the tensor
    [2 * layers, 1, kv_heads, max_position_embeddings, head_dim], and a LongTensor
    [2 * layers] with the current lengths.
    """
    cfg = base_model.config
    data = torch.zeros(
        cfg.num_hidden_layers * 2,
        1,
        cfg.num_key_value_heads,
        cfg.max_position_embeddings,
        cfg.hidden_size // cfg.num_attention_heads,
        dtype=base_model.dtype,
    )
    current_length_data = torch.zeros(cfg.num_hidden_layers * 2, dtype=torch.long)
    past_key_values = [
        [KVCache(data[2 * i + j], current_length_data[2 * i + j]) for j in range(2)]
        for i in range(cfg.num_hidden_layers)
    ]
    return past_key_values, [data], current_length_data


def _fill(param, gen, std):
    with torch.no_grad():
        param.copy_(torch.randn(param.shape, generator=gen, dtype=torch.float64) * std)


def _init_decoder_layer(layer, gen, hidden, qk_gain, mix_gain, out_scale=1.0):
    attn, mlp = layer.self_attn, layer.mlp
    s = hidden**-0.5
    _fill(attn.q_proj.weight, gen, qk_gain * s)
    _fill(attn.k_proj.weight, gen, qk_gain * s)
    _fill(attn.v_proj.weight, gen, mix_gain * s)
    _fill(attn.o_proj.weight, gen, mix_gain * s * out_scale)
    _fill(mlp.gate_proj.weight, gen, mix_gain * s)
    _fill(mlp.up_proj.weight, gen, mix_gain * s)
    _fill(mlp.down_proj.weight, gen, mix_gain * mlp.down_proj.in_features**-0.5 * out_scale)


def _allowed_tokens(vocab_size, eos_token_id, bos_token_id=BOS_TOKEN_ID):
    return torch.tensor([t for t in range(vocab_size) if t not in (bos_token_id, eos_token_id)])


@torch.no_grad()
def _fit_draft_fc(base_model, spec_layer, gen, eos_token_id, n_seqs, prompt_len, gen_len, ridge):
    """Ridge regression of the draft's ``fc``: fc([e(x_{t+1}), h_t]) ~ h_{t+1}; returns R^2."""
    allowed = _allowed_tokens(base_model.config.vocab_size, eos_token_id)
    ids = allowed[torch.randint(0, len(allowed), (n_seqs, prompt_len), generator=gen)]
    ids[:, 0] = BOS_TOKEN_ID
    for _ in range(gen_len):  # batched greedy continuation: no KV cache, no tree mask
        logits = base_model(input_ids=ids, use_cache=False).logits[:, -1]
        ids = torch.cat((ids, logits.argmax(-1, keepdim=True)), dim=1)
    out = base_model(input_ids=ids, use_cache=False, output_hidden_states=True)
    h = out.hidden_states[-1].double()  # after the final norm = what SpecModel.forward hands to the draft
    e = base_model.model.embed_tokens(ids).double()
    x = torch.cat((e[:, 1:], h[:, :-1]), dim=-1).reshape(-1, 2 * h.shape[-1])  # fc input order: (embedding, feature)
    y = h[:, 1:].reshape(-1, h.shape[-1])
    x1 = torch.cat((x, torch.ones(x.shape[0], 1, dtype=x.dtype)), dim=1)
    gram = x1.T @ x1 + ridge * x.shape[0] * torch.eye(x1.shape[1], dtype=x.dtype)
    w = torch.linalg.solve(gram, x1.T @ y)  # [2H + 1, H]
    spec_layer.fc.weight.copy_(w[:-1].T)
    spec_layer.fc.bias.copy_(w[-1])
    return float(1 - (x1 @ w - y).pow(2).sum() / (y - y.mean(0)).pow(2).sum())


def build_tiny_spec_model(
    seed=0,
    vocab_size=24,
    hidden_size=32,
    target_layers=2,
    num_heads=4,
    top_k=8,
    depth=3,
    total_token=30,
    max_positions=1024,
    eos_token_id=1,
    dtype=torch.float32,
    *,
    draft="fit",
    draft_layers=1,
    draft_layer_scale=0.25,
    qk_gain=3.0,
    mix_gain=1.0,
    head_gain=3.0,
    allow_eos=False,
    fit_seqs=64,
    fit_prompt_len=16,
    fit_gen_len=48,
    fit_ridge=1e-3,
):
    """Tiny random ``SpecModel`` living on the CPU, in eval mode.

    depth / total_token / top_k mean the same as ViSpec's --depth / --total-token / --top-k
    (``spec_layer.total_tokens == total_token - 1``). ``max_positions`` is the length of the
    target's KV-cache buffers: prompt + generated tokens + tree nodes must fit.

    Keyword-only knobs (defaults were tuned, see the module docstring):
      draft              "fit" (least-squares ``fc``) or "random" (chance level)
      draft_layer_scale  scale of the draft decoder layer's output projections (noise level)
      qk_gain, mix_gain  scale of the target's attention logits / residual updates
      head_gain          std of the target's logits (peakedness)
      allow_eos          False zeroes lm_head's EOS row so the target never emits EOS
    The model carries ``model.tiny_info`` (build arguments and the R^2 of the fit).
    """
    if draft not in ("fit", "random"):
        raise ValueError("draft must be 'fit' or 'random'")
    if top_k > vocab_size:
        raise ValueError("top_k must not exceed vocab_size")
    info = {k: v for k, v in locals().items() if k != "dtype"}
    info["dtype"] = str(dtype)
    gen = torch.Generator().manual_seed(int(seed))
    rng_state = torch.get_rng_state()  # the HF constructors draw from the global RNG
    try:
        cfg = LlamaConfig(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=2 * hidden_size,
            num_hidden_layers=target_layers,
            num_attention_heads=num_heads,
            num_key_value_heads=num_heads,
            max_position_embeddings=max_positions,
            rms_norm_eps=1e-6,
            bos_token_id=BOS_TOKEN_ID,
            eos_token_id=eos_token_id,
            pad_token_id=None,
            tie_word_embeddings=False,
            use_cache=True,
        )
        cfg.architectures = ["LlamaForCausalLM"]  # specgenerate / tree_decoding branch on this
        base_model = KVLlamaForCausalLM(cfg)
        econfig = EConfig(  # same keys as vispec/train/llava_1.6_7B_config.json
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=2 * hidden_size,
            num_hidden_layers=draft_layers,
            num_attention_heads=num_heads,
            num_key_value_heads=num_heads,
            max_position_embeddings=max_positions,
            rms_norm_eps=1e-6,
            pad_token_id=0,
            bos_token_id=BOS_TOKEN_ID,
            eos_token_id=eos_token_id,
        )
        spec_layer = Model(
            econfig, bias=True, total_tokens=total_token, depth=depth, top_k=top_k, threshold=1.0, num_q=2
        )
    finally:
        torch.set_rng_state(rng_state)

    # ---- target: seeded random weights (the RMSNorm weights stay 1)
    _fill(base_model.model.embed_tokens.weight, gen, 1.0)
    for layer in base_model.model.layers:
        _init_decoder_layer(layer, gen, hidden_size, qk_gain, mix_gain)
    _fill(base_model.lm_head.weight, gen, head_gain * hidden_size**-0.5)
    if not allow_eos and eos_token_id is not None and 0 <= eos_token_id < vocab_size:
        with torch.no_grad():
            base_model.lm_head.weight[eos_token_id].zero_()  # EOS logit == 0: never the argmax in practice
    base_model.eval()

    # ---- draft: seeded random weights; embeddings are a copy of the target's (as in ViSpec)
    with torch.no_grad():
        spec_layer.embed_tokens.weight.copy_(base_model.model.embed_tokens.weight)
    for layer in spec_layer.layers:
        _init_decoder_layer(layer, gen, hidden_size, qk_gain, mix_gain, out_scale=draft_layer_scale)
    _fill(spec_layer.fc.weight, gen, (2 * hidden_size) ** -0.5)
    _fill(spec_layer.fc.bias, gen, 0.1)
    s = hidden_size**-0.5
    for p in (spec_layer.imadpt.k_proj.weight, spec_layer.imadpt.v_proj.weight, spec_layer.imadpt.o_proj.weight):
        _fill(p, gen, s)
    _fill(spec_layer.imadpt.q, gen, spec_layer.imadpt.head_dim**-0.5)
    # img_fc keeps Model.__init__'s initialisation (identity on the text feature, zero bias)
    info["fit_r2"] = None
    if draft == "fit":
        info["fit_r2"] = _fit_draft_fc(
            base_model, spec_layer, gen, eos_token_id, fit_seqs, fit_prompt_len, fit_gen_len, fit_ridge
        )
    base_model.to(dtype)

    # ---- SpecModel without SpecModel.__init__ (which needs tokenizer and config files)
    model = object.__new__(SpecModel)
    nn.Module.__init__(model)
    model.base_model = base_model
    model.config = base_model.config
    model.hidden_size = base_model.lm_head.weight.shape[-1]
    model.vocab_size = base_model.lm_head.weight.shape[0]
    model.base_model_name_or_path = "tiny-random-llama"
    model.tokenizer = TinyTokenizer(vocab_size, eos_token_id)
    model.spec_layer = spec_layer
    device = base_model.model.layers[-1].self_attn.q_proj.weight.device
    model.spec_layer.diff_device = False  # the branch SpecModel.__init__ takes on a single device
    model.spec_layer.to(base_model.dtype).to(device)
    model.spec_layer.init_tree()  # after the dtype cast, as in SpecModel.__init__
    # specgenerate calls initialize_past_key_values (asserts CUDA) unless these three exist
    model.past_key_values, model.past_key_values_data, model.current_length_data = make_cpu_kv_cache(base_model)
    model.eval()
    model.tiny_info = info
    return model


def random_prompt(seed, length, vocab_size, eos_token_id=1, bos_token_id=BOS_TOKEN_ID):
    """LongTensor [1, length]: BOS-like first token, then random tokens that are neither BOS nor EOS."""
    gen = torch.Generator().manual_seed(int(seed))
    allowed = _allowed_tokens(vocab_size, eos_token_id, bos_token_id)
    ids = allowed[torch.randint(0, len(allowed), (1, int(length)), generator=gen)]
    ids[0, 0] = bos_token_id
    return ids


def build_reference_lm(model):
    """Stock ``transformers.LlamaForCausalLM`` carrying a copy of the target's weights."""
    from transformers import LlamaForCausalLM as HFLlamaForCausalLM

    base = model.base_model
    rng_state = torch.get_rng_state()
    try:
        ref = HFLlamaForCausalLM(LlamaConfig(**base.config.to_dict()))
    finally:
        torch.set_rng_state(rng_state)
    result = ref.load_state_dict(base.state_dict(), strict=False)
    # the KV class keeps one persistent rotary inv_freq buffer per layer, the stock class does not
    unexpected = [k for k in result.unexpected_keys if not k.endswith("rotary_emb.inv_freq")]
    if result.missing_keys or unexpected:
        raise RuntimeError(f"reference LM: missing={result.missing_keys} unexpected={unexpected}")
    return ref.to(base.dtype).eval()


@torch.no_grad()
def greedy_reference(model, input_ids, max_new_tokens, impl="hf", stop_at_eos=False, return_margins=False):
    """Plain greedy decoding with the target's weights: one token per forward, whole sequence
    recomputed every step (no KV cache, no tree mask, no speculative decoding).

    impl="hf"       stock transformers LlamaForCausalLM with the same weights (shares no
                    model code with specgenerate)
    impl="kv_full"  the repository's KV LLaMA class, called without a cache
    Returns exactly ``max_new_tokens`` token ids (EOS does not stop it unless
    ``stop_at_eos``). With ``return_margins`` also the top-1 minus top-2 logit of every
    step, to tell a numerical near-tie from a real mismatch.
    """
    if impl == "hf":
        lm = build_reference_lm(model)
    elif impl == "kv_full":
        lm = model.base_model
        left_behind = getattr(lm.model, "tree_mask", None)  # set by the last specgenerate call
        lm.model.tree_mask = None
    else:
        raise ValueError("impl must be 'hf' or 'kv_full'")
    eos = model.tokenizer.eos_token_id
    ids = input_ids.clone()
    tokens, margins = [], []
    try:
        for _ in range(int(max_new_tokens)):
            logits = lm(input_ids=ids, use_cache=False).logits[0, -1].float()
            top2 = torch.topk(logits, 2)
            tokens.append(int(top2.indices[0]))
            margins.append(float(top2.values[0] - top2.values[1]))
            ids = torch.cat((ids, top2.indices[:1][None]), dim=1)
            if stop_at_eos and tokens[-1] == eos:
                break
    finally:
        if impl == "kv_full":
            lm.model.tree_mask = left_behind
    return (tokens, margins) if return_margins else tokens


def set_budget(model, depth=None, total_token=None):
    """Runtime switch of the fixed budget (same effect as --depth / --total-token)."""
    if depth is not None:
        model.spec_layer.depth = int(depth)
    if total_token is not None:
        model.spec_layer.total_tokens = int(total_token) - 1  # as in Model.__init__


def run_spec(model, input_ids, max_new_tokens=64, depth=None, total_token=None, inference_mode=True):
    """One specgenerate call, made like vispec/evaluation/gen_spec_answer_coco_caption.py makes it
    (temperature 0, log=True, return_acceptance_len=True, under torch.inference_mode()).

    depth / total_token, when given, are switched on the model first and stay switched.
    Returns (new_token_ids, accept_lengths, n_cycles); len(new_token_ids) ==
    sum(accept_lengths) + n_cycles.
    """
    set_budget(model, depth, total_token)
    with torch.inference_mode(inference_mode):
        output_ids, new_token, idx, accept = model.specgenerate(
            input_ids,
            temperature=0.0,
            log=True,
            return_acceptance_len=True,
            max_new_tokens=max_new_tokens,
        )
    new_ids = output_ids[0, input_ids.shape[1] :].tolist()
    accept = [int(a) for a in accept]
    assert len(new_ids) == int(new_token) == sum(accept) + len(accept) and int(idx) + 1 == len(accept)
    return new_ids, accept, len(accept)


# --------------------------------------------------------------------------- controller protocol
class PassiveHooks:
    """Controller protocol of vispec/rl/controller.py with plain-ViSpec behaviour.

    Keeps the flattened candidate scores of the last tree (``scores``) and the number of
    expansions it ran (``levels``).
    """

    max_size = 0  # specgenerate only uses this to shorten its loop bound

    def __init__(self):
        self.scores, self.levels, self.n_trees = None, 0, 0

    def begin_episode(self, ctx_len, n_img):
        pass

    def now(self):
        return 0.0

    def on_verified(self, n_tokens):
        pass

    def end_cycle(self, iter_time):
        pass

    def on_draft_start(self):
        self.scores, self.levels = None, 0

    def loop_depth(self, fixed_depth):
        return fixed_depth

    def continue_drafting(self, depth_done, scores, topk_p, last_p):
        self.levels = int(depth_done)
        return True

    def choose_size(self, scores_list, fixed_size):
        self.scores = scores_list.detach().clone()
        return fixed_size

    def on_draft_end(self):
        self.n_trees += 1


class FullTreeHooks(PassiveHooks):
    """Makes topK_genrate run ``dmax`` expansions and keep every candidate.

    With ``keep_dists`` the per-expansion arguments of ``continue_drafting`` are kept in
    ``dists`` (lists ``frontier_scores`` [top_k], ``topk_p`` [top_k, top_k], ``last_p``
    [top_k, vocab]) for the tree built last.
    """

    def __init__(self, top_k, dmax, keep_dists=False):
        super().__init__()
        self.top_k, self.dmax = int(top_k), int(dmax)
        self.n_candidates = self.top_k + self.dmax * self.top_k**2
        self.max_size = self.n_candidates
        self.keep_dists = keep_dists
        self.dists = None

    def on_draft_start(self):
        super().on_draft_start()
        self.dists = {"frontier_scores": [], "topk_p": [], "last_p": []}

    def loop_depth(self, fixed_depth):
        return self.dmax

    def continue_drafting(self, depth_done, scores, topk_p, last_p):
        if self.keep_dists:
            self.dists["frontier_scores"].append(scores.detach().clone())
            self.dists["topk_p"].append(topk_p.detach().clone())
            self.dists["last_p"].append(last_p.detach().clone())
        return super().continue_drafting(depth_done, scores, topk_p, last_p)

    def choose_size(self, scores_list, fixed_size):
        super().choose_size(scores_list, fixed_size)
        return int(scores_list.shape[0])


@contextlib.contextmanager
def attached(model, hooks):
    """Attach ``hooks`` as ``spec_layer.rl_controller`` for the duration of the block."""
    layer = model.spec_layer
    if getattr(layer, "rl_controller", None) is not None:
        raise RuntimeError("a controller is already attached")
    layer.rl_controller = hooks
    try:
        yield hooks
    finally:
        del layer.rl_controller


@contextlib.contextmanager
def root_only_trees(model, on_tree=None):
    """Monkeypatch ``spec_layer.topK_genrate``: the real tree is built (and passed to
    ``on_tree(draft_tokens, retrieve_indices, tree_mask, tree_position_ids)``), but
    specgenerate receives a root-only tree, so the target verifies one token per cycle.
    """
    layer = model.spec_layer
    if "topK_genrate" in layer.__dict__:
        raise RuntimeError("topK_genrate is already patched")
    original = layer.topK_genrate  # bound method

    def root_only(*args, **kwargs):
        out = original(*args, **kwargs)
        if on_tree is not None:
            on_tree(*out)
        draft_tokens, _, _, tree_position_ids = out
        return (
            draft_tokens[:, :1],
            torch.zeros(1, 1, dtype=torch.long),
            torch.ones(1, 1, 1, 1),
            tree_position_ids[:1],
        )

    layer.topK_genrate = root_only  # the instance attribute shadows the method
    try:
        yield
    finally:
        del layer.topK_genrate


# --------------------------------------------------------------------------- trees
def tree_parents(tree_mask, tree_position_ids):
    """Parent of every draft node of a tree returned by topK_genrate.

    Row i of ``tree_mask[0, 0]`` marks the root, the ancestors of node i and node i itself;
    ``tree_position_ids[i]`` is the depth of node i (root 0). The parent is the deepest
    proper ancestor. Returns LongTensor [n_nodes - 1]: entry c is the parent of draft node
    c + 1 as a node index (0 = root, k >= 1 = draft node k = candidate k - 1).
    """
    ancestors = tree_mask[0, 0].detach().cpu() > 0
    ancestors.fill_diagonal_(False)
    depth = tree_position_ids.detach().cpu().long()
    return (ancestors.long() * (depth[None, :] + 1)).argmax(dim=1)[1:]


def derive_tree(root, tokens, scores, parents, top_k, depth, total_token):
    """The tree topK_genrate returns for (depth, total_token), computed from a full capture.

    tokens / scores / parents describe every candidate of a tree with at least ``depth``
    expansions, in topK_genrate's flattened order (top_k children of the root, then one
    block of top_k**2 per expansion); parents as returned by ``tree_parents``.
    The rule: keep the first top_k + depth * top_k**2 candidates, select the
    min(total_token - 1, all) best with ``torch.topk`` and keep them in index order.
    The rest mirrors cnets_ours.py:1187-1244 (temperature 0, no sorting of the paths).
    Returns (draft_tokens [1, n + 1], retrieve_indices [leaves, max_depth + 1],
    tree_mask [1, 1, n + 1, n + 1], tree_position_ids [n + 1]).
    """
    n_cand = top_k + depth * top_k**2
    if n_cand > scores.shape[0]:
        raise ValueError(f"the capture has {scores.shape[0]} candidates, depth {depth} needs {n_cand}")
    n = min(total_token - 1, n_cand)
    selected = torch.sort(torch.topk(scores[:n_cand], n, dim=-1).indices).values
    draft_tokens = torch.cat((torch.as_tensor(root).reshape(1).to(tokens), tokens[selected]))[None]
    draft_parents = parents[selected]
    mask_index = torch.searchsorted(selected, draft_parents - 1, right=False)
    mask_index[draft_parents == 0] = -1
    mask_index = (mask_index + 1).tolist()
    tree_mask = torch.eye(n + 1).bool()
    tree_mask[:, 0] = True
    for i in range(n):
        tree_mask[i + 1].add_(tree_mask[mask_index[i]])
    tree_position_ids = torch.sum(tree_mask, dim=1) - 1
    position = tree_position_ids.tolist()
    inner = set(mask_index)
    retrieve_indices = []
    for i in range(n + 1):
        if i not in inner:
            path, node = [], i
            for _ in range(position[i] + 1):
                path.append(node)
                node = mask_index[node - 1] if node > 0 else 0
            retrieve_indices.append(path[::-1])
    width = max(len(path) for path in retrieve_indices)
    retrieve_indices = torch.tensor([path + [-1] * (width - len(path)) for path in retrieve_indices])
    return draft_tokens, retrieve_indices, tree_mask.float()[None, None], tree_position_ids


def capture_full_trees(model, input_ids, max_new_tokens, dmax=6):
    """Teacher-forced trace: the full depth-``dmax`` draft tree at every output position.

    Combines FullTreeHooks with root_only_trees: the target advances one (greedy) token
    per cycle and every candidate of every tree is recorded. Returns a dict
      out_tokens  the max_new_tokens + 1 committed tokens (or fewer, ending with EOS)
      trees       len(out_tokens) + 1 dicts {root, tokens [N], scores [N], parents [N]},
                  N = top_k + dmax * top_k**2; trees[p]["root"] == out_tokens[p], and the
                  last tree belongs to the position after the last committed token
      top_k, dmax, prompt_len
    """
    hooks = FullTreeHooks(model.spec_layer.top_k, dmax)
    trees = []

    def on_tree(draft_tokens, retrieve_indices, tree_mask, tree_position_ids):
        trees.append(
            {
                "root": int(draft_tokens[0, 0]),
                "tokens": draft_tokens[0, 1:].detach().clone(),
                "scores": hooks.scores,
                "parents": tree_parents(tree_mask, tree_position_ids),
            }
        )

    with attached(model, hooks), root_only_trees(model, on_tree):
        out_tokens, accept, _ = run_spec(model, input_ids, max_new_tokens)
    assert not any(accept) and len(trees) == len(out_tokens) + 1
    assert [t["root"] for t in trees[:-1]] == out_tokens
    return {
        "out_tokens": out_tokens,
        "trees": trees,
        "top_k": hooks.top_k,
        "dmax": hooks.dmax,
        "prompt_len": int(input_ids.shape[1]),
    }


def replay_trace(trace, depth, total_token, max_new_tokens, eos_token_id=None):
    """Offline replay of specgenerate for one (depth, total_token) on a ``capture_full_trees`` trace.

    Reference implementation of the simulator's core loop. A cycle that starts at output
    position p verifies ``derive_tree(trees[p], depth, total_token)``; its accept length is
    the longest path of that tree that spells out_tokens[p + 1:], and it commits
    accept + 1 tokens. The loop stops like specgenerate: EOS among the committed tokens,
    or more than ``max_new_tokens`` committed. Returns (accept_lengths, n_new_tokens).

    The trace must reach max_new_tokens + depth + 2 tokens (capture it with
    max_new_tokens + depth + 1). The exception is a trace that contains ``eos_token_id``:
    the replay then ends in the cycle that commits it, and if the trace has no tokens
    after the EOS, the accept length of that last cycle is capped at the EOS (specgenerate
    itself may commit further draft tokens in that cycle).
    """
    out, trees, top_k = trace["out_tokens"], trace["trees"], trace["top_k"]
    has_eos = eos_token_id is not None and eos_token_id in out
    accept_lengths, pos = [], 0
    while True:
        if pos >= len(out):
            raise ValueError("the trace is too short for this replay")
        tree = trees[pos]
        draft_tokens, retrieve_indices, _, _ = derive_tree(
            tree["root"], tree["tokens"], tree["scores"], tree["parents"], top_k, depth, total_token
        )
        padded = torch.cat((draft_tokens[0], draft_tokens.new_full((1,), -1)))
        candidates = padded[retrieve_indices]  # [leaves, max path length], as in specgenerate
        width = candidates.shape[1] - 1
        target = out[pos + 1 : pos + 1 + width]
        if len(target) < width:
            if not has_eos:
                raise ValueError("the trace is too short for this replay")
            target = target + [-2] * (width - len(target))  # nothing matches beyond the trace
        target = torch.tensor(target, dtype=candidates.dtype)
        match = (candidates[:, 1:] == target[None]).int()
        accept = int(torch.cumprod(match, dim=1).sum(dim=1).max()) if width else 0
        accept_lengths.append(accept)
        pos += accept + 1
        if eos_token_id is not None and eos_token_id in out[:pos]:
            break
        if pos > max_new_tokens:
            break
    return accept_lengths, pos


# --------------------------------------------------------------------------- reference data
def accept_length_grid(
    seed=0,
    prompt_seeds=(0, 1, 2),
    prompt_len=16,
    depths=(1, 2, 3, 4, 5, 6),
    total_tokens=(4, 10, 20, 30, 60),
    max_new_tokens=48,
    model=None,
    **build_kwargs,
):
    """Real specgenerate runs of the tiny model over a (depth, total_token) grid.

    Returns a JSON-serialisable dict:
      meta     seed, vocab_size, top_k, eos_token_id, max_new_tokens, prompt_len
      prompts  [{prompt_seed, input_ids, reference}]; reference = greedy_reference with
               max_new_tokens + max(depths) + 2 tokens
      runs     [{prompt_seed, depth, total_token, tokens, accept_lengths, n_cycles}]
    Rebuild the inputs with build_tiny_spec_model(seed=seed, **build_kwargs) and
    random_prompt(prompt_seed, prompt_len, vocab_size, eos_token_id).
    """
    if model is None:
        model = build_tiny_spec_model(seed=seed, **build_kwargs)
    layer = model.spec_layer
    saved = (layer.depth, layer.total_tokens)
    eos = model.tiny_info["eos_token_id"] if hasattr(model, "tiny_info") else model.tokenizer.eos_token_id
    prompts, runs = [], []
    try:
        for prompt_seed in prompt_seeds:
            input_ids = random_prompt(prompt_seed, prompt_len, model.vocab_size, eos)
            reference = greedy_reference(model, input_ids, max_new_tokens + max(depths) + 2)
            prompts.append({"prompt_seed": prompt_seed, "input_ids": input_ids[0].tolist(), "reference": reference})
            for depth in depths:
                for total_token in total_tokens:
                    tokens, accept, n_cycles = run_spec(model, input_ids, max_new_tokens, depth, total_token)
                    runs.append(
                        {
                            "prompt_seed": prompt_seed,
                            "depth": depth,
                            "total_token": total_token,
                            "tokens": tokens,
                            "accept_lengths": accept,
                            "n_cycles": n_cycles,
                        }
                    )
    finally:
        layer.depth, layer.total_tokens = saved
    meta = {
        "seed": seed,
        "vocab_size": model.vocab_size,
        "top_k": layer.top_k,
        "eos_token_id": model.tokenizer.eos_token_id,
        "max_new_tokens": max_new_tokens,
        "prompt_len": prompt_len,
    }
    return {"meta": meta, "prompts": prompts, "runs": runs}
