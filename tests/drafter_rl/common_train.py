"""Fixtures for the training-side tests (T6, T11-LR0, the CPU smoke of train.py). Importing this
module hides the GPUs (through tests.drafter_rl.common) and never imports setproctitle; it is not
a test script.

Public API
  StubDrafter(V, H, rope_len, seed)       a "drafter" with the interface tree.build_trees needs and a direct
                                           logit parametrisation: embed = one-hot, fc = identity on the token
                                           embedding, img_fc = 0, layers[0](x) = x @ theta (theta [V, H]), so the
                                           feature of any expanded node with token x is theta[x] and, with
                                           W = eye(V, H), its children's logits are theta[x, :V]; .theta_root [H]
                                           is the root feature. Parameters: theta, theta_root.
  stub_prefix(stub, roots, N)              -> (Prefix with f0[0, p-1] = theta_root at every root, zeros elsewhere, W)
  stub_ids(N, pattern)                     -> ids [N] long with ids[4g + 2 + l] = pattern[l] (the greedy tokens of
                                           root p_g = 4g + 1 are pattern[0..2])
  exact_J(stub, ids, p, D, T, beta, top_k=2) -> J_beta = E_pi[A-hat] by exact enumeration (fp64 autograd)
  make_tiny_checkpoint(root_dir)           -> (drafter checkpoint dir, base dir with lm_head.weight) of the tiny
                                           model (tests.drafter_rl.common.tiny_model(0)), fp32 safetensors
  make_tiny_dataset(root_dir, n_train=8, n_v=4, n_probe=2) -> dict(train_features, train_manifest, v_features,
                                           v_manifest, probe_manifest, eos_id, n_train, n_v, ids)
  TINY_CONFIG                              the EConfig dict of the tiny drafter
"""

import itertools
import json
import math
import os
from typing import Dict, List, Sequence

import torch
import torch.nn as nn

from tests.drafter_rl import common  # noqa: F401  (hides GPUs, HF offline)
from vispec.drafter_rl import drafter_io, features
from vispec.drafter_rl.unroll import Prefix

TINY_CONFIG = {
    "vocab_size": 24, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 4,
    "num_key_value_heads": 4, "max_position_embeddings": 1024, "rms_norm_eps": 1e-6, "pad_token_id": 0, "bos_token_id": 0,
    "eos_token_id": 1, "bias": True, "hidden_act": "silu",
}
TASKS = ("coco", "sqa", "textvqa", "docvqa")


# --------------------------------------------------------------------------- stub drafter (T6)
class _Rotary(nn.Module):
    def __init__(self, length):
        super().__init__()
        self.register_buffer("cos_cached", torch.zeros(1, 1, int(length), 1), persistent=False)


class _Attn(nn.Module):
    def __init__(self, length):
        super().__init__()
        self.rotary_emb = _Rotary(length)


class _StubLayer(nn.Module):
    """hidden = x @ theta; the keys / values are dummies of the shape tree.py concatenates."""

    def __init__(self, V, H, rope_len, gen):
        super().__init__()
        self.theta = nn.Parameter(torch.randn(V, H, generator=gen, dtype=torch.float64))
        self.self_attn = _Attn(rope_len)
        self.V = int(V)

    def forward(self, x, attention_mask=None, position_ids=None, past_key_value=None, use_cache=True):
        hidden = x[0][:, : self.V].to(self.theta.dtype) @ self.theta  # x is the one-hot token embedding
        Q = int(x.shape[1])
        k = torch.zeros(1, 1, Q, 1, dtype=hidden.dtype, device=hidden.device)
        if past_key_value is not None:
            k = torch.cat((past_key_value[0].to(hidden.dtype), k), dim=2)
        return hidden[None], (k, k.clone())


class _Imadpt(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_q = 2


class StubDrafter(nn.Module):
    def __init__(self, V: int, H: int, rope_len: int = 64, seed: int = 0, top_k: int = 2):
        super().__init__()
        if H < V:
            raise ValueError("H must be >= V (W = eye(V, H) reads the first V features)")
        gen = torch.Generator().manual_seed(int(seed))
        self.V, self.H, self.top_k = int(V), int(H), int(top_k)
        self.embed_tokens = nn.Embedding(V, H)
        with torch.no_grad():
            self.embed_tokens.weight.copy_(torch.eye(V, H))
        self.embed_tokens.weight.requires_grad_(False)
        self.fc = nn.Linear(2 * H, H, bias=True)
        self.img_fc = nn.Linear(2 * H, H, bias=True)
        with torch.no_grad():
            self.fc.weight.zero_()
            self.fc.weight[:, :H] = torch.eye(H)
            self.fc.bias.zero_()
            self.img_fc.weight.zero_()
            self.img_fc.bias.zero_()
        for p in list(self.fc.parameters()) + list(self.img_fc.parameters()):
            p.requires_grad_(False)
        self.layers = nn.ModuleList([_StubLayer(V, H, rope_len, gen)])
        self.theta_root = nn.Parameter(torch.randn(H, generator=gen, dtype=torch.float64))
        self.imadpt = _Imadpt()
        self.last_img_hidden = None
        self.double()

    @property
    def theta(self):
        return self.layers[0].theta

    def reset(self):
        return None


def stub_prefix(stub: StubDrafter, roots: Sequence[int], N: int):
    """Prefix with the root feature theta_root at pair row p-1 of every root, and W = eye(V, H) (fp64)."""
    L = int(N) - 1
    H = stub.H
    f0 = torch.zeros(1, L, H, dtype=torch.float64)
    rows = torch.tensor([int(p) - 1 for p in roots], dtype=torch.long)
    f0 = f0.index_put((torch.zeros_like(rows), rows), stub.theta_root.expand(len(rows), H))
    k0 = torch.zeros(1, 1, L, 1, dtype=torch.float64)
    prefix = Prefix(f0=f0, k0=k0, v0=k0.clone(), pos0=torch.arange(L), g=torch.zeros(1, H, dtype=torch.float64), L=L)
    W = torch.eye(stub.V, H, dtype=torch.float64)
    return prefix, W


def stub_ids(N: int, pattern: Sequence[int]) -> torch.Tensor:
    ids = torch.zeros(int(N), dtype=torch.long)
    for i in range(int(N)):
        ids[i] = int(pattern[(i - 2) % 4]) if i >= 2 else 0
    return ids


def _cut_sequences(n_keep: int, frontier0: List[int], children: Dict[int, List[int]]):
    """All ordered pick sequences of the frontier process (a picked node's children join)."""
    seqs = []

    def rec(frontier, picked):
        if len(picked) == n_keep:
            seqs.append(list(picked))
            return
        for v in sorted(frontier):
            nf = set(frontier)
            nf.discard(v)
            nf.update(children.get(v, []))
            rec(nf, picked + [v])

    rec(set(frontier0), [])
    return seqs


def _pl2(logits: torch.Tensor, i1: torch.Tensor, i2: torch.Tensor) -> torch.Tensor:
    """log P of the ordered pair (i1, i2) under Plackett-Luce with logits [M, n] (or [n], broadcast): [M]."""
    if logits.dim() == 1:
        logits = logits[None].expand(int(i1.numel()), -1)
    lse1 = torch.logsumexp(logits, dim=1)
    t1 = logits.gather(1, i1[:, None])[:, 0] - lse1
    masked = logits.scatter(1, i1[:, None], float("-inf"))
    t2 = logits.gather(1, i2[:, None])[:, 0] - torch.logsumexp(masked, dim=1)
    return t1 + t2


def exact_J(stub: StubDrafter, ids: torch.Tensor, p: int, D: int, T: int, beta: float, top_k: int = 2) -> torch.Tensor:
    """E_{pi^beta}[A-hat] of the stub policy at root p by exact enumeration (D = 1 or 2, top_k = 2), fp64,
    differentiable w.r.t. theta and theta_root; vectorised over every tree in the support. Independent of
    tree.py's sampling code: Plackett-Luce children (ordered, without replacement, logits log q / beta),
    Plackett-Luce beams of level 2 over the 4 level-2 candidates (logits S / beta), the frontier
    Plackett-Luce cut of T-1 picks (the children of a picked expanded node join the frontier), and
    A-hat = the number of consecutive greedy levels (tokens ids[p+1..]) whose node is picked."""
    if top_k != 2 or D not in (1, 2):
        raise NotImplementedError("the enumeration covers top_k = 2 and D in {1, 2}")
    V = stub.V
    beta = float(beta)
    z = [int(ids[p + l]) for l in range(1, D + 2)]
    lq_root = torch.log_softmax(stub.theta_root[:V], dim=0)
    lq_tok = torch.log_softmax(stub.theta[:, :V], dim=1)  # [V, V]: children log q of a node with token x
    n_keep = min(T - 1, top_k + top_k * top_k * D)
    pairs = torch.tensor(list(itertools.permutations(range(V), 2)), dtype=torch.long)  # [P, 2], ordered
    P = int(pairs.shape[0])
    ia, ic, id_ = torch.meshgrid(torch.arange(P), torch.arange(P), torch.arange(P), indexing="ij")
    ia, ic, id_ = ia.reshape(-1), ic.reshape(-1), id_.reshape(-1)
    A, B = pairs[ia, 0], pairs[ia, 1]
    C1, C2 = pairs[ic, 0], pairs[ic, 1]
    D1, D2 = pairs[id_, 0], pairs[id_, 1]
    tok2 = torch.stack((A, B, C1, C2, D1, D2), dim=1)  # nodes 0,1 (level 1); 2,3 children of 0; 4,5 children of 1
    lp2 = _pl2(lq_root / beta, A, B) + _pl2(lq_tok[A] / beta, C1, C2) + _pl2(lq_tok[B] / beta, D1, D2)
    S0, S1 = lq_root[A], lq_root[B]
    S2 = torch.stack((S0, S1, S0 + lq_tok[A, C1], S0 + lq_tok[A, C2], S1 + lq_tok[B, D1], S1 + lq_tok[B, D2]), dim=1)  # [M2, 6]
    groups = []
    if D == 1:
        groups.append(({0: [2, 3], 1: [4, 5]}, tok2, S2, lp2, None))
    else:
        M2 = int(tok2.shape[0])
        je, jf = torch.meshgrid(torch.arange(P), torch.arange(P), indexing="ij")
        je, jf = je.reshape(-1), jf.reshape(-1)
        for u1, u2 in itertools.permutations(range(4), 2):
            n1, n2 = 2 + u1, 2 + u2
            lp_b = _pl2(S2[:, 2:6] / beta, torch.full((M2,), u1), torch.full((M2,), u2))
            m = torch.arange(M2).repeat_interleave(P * P)
            e = je.repeat(M2)
            f = jf.repeat(M2)
            E1, E2 = pairs[e, 0], pairs[e, 1]
            F1, F2 = pairs[f, 0], pairs[f, 1]
            t1, t2 = tok2[m, n1], tok2[m, n2]
            tok3 = torch.cat((tok2[m], torch.stack((E1, E2, F1, F2), dim=1)), dim=1)  # nodes 6,7 under n1; 8,9 under n2
            s_n1, s_n2 = S2[m, n1], S2[m, n2]
            S3 = torch.cat((S2[m], torch.stack((s_n1 + lq_tok[t1, E1], s_n1 + lq_tok[t1, E2], s_n2 + lq_tok[t2, F1], s_n2 + lq_tok[t2, F2]), dim=1)), dim=1)
            lp3 = lp2[m] + lp_b[m] + _pl2(lq_tok[t1] / beta, E1, E2) + _pl2(lq_tok[t2] / beta, F1, F2)
            groups.append(({0: [2, 3], 1: [4, 5], n1: [6, 7], n2: [8, 9]}, tok3, S3, lp3, (n1, n2)))
    J = torch.zeros((), dtype=torch.float64)
    for children, tok, S, lp, beams in groups:
        M, n_nodes = tok.shape
        seqs = _cut_sequences(n_keep, [0, 1], children)
        n_seq = len(seqs)
        picks = torch.tensor(seqs, dtype=torch.long)  # [n_seq, n_keep]
        masks = torch.zeros(n_seq, n_keep, n_nodes, dtype=torch.bool)
        sel = torch.zeros(n_seq, n_nodes, dtype=torch.bool)
        for s, seq in enumerate(seqs):
            frontier = {0, 1}
            for i, v in enumerate(seq):
                masks[s, i, sorted(frontier)] = True
                frontier.discard(v)
                frontier.update(children.get(v, []))
            sel[s, seq] = True
        a = S / beta  # [M, n_nodes]
        lse = torch.logsumexp(torch.where(masks[:, :, None, :], a[None, None], torch.full_like(a, float("-inf"))[None, None]), dim=-1)  # [n_seq, n_keep, M]
        picked = a[:, picks].permute(1, 2, 0)  # [n_seq, n_keep, M]
        lp_cut = (picked - lse).sum(dim=1)  # [n_seq, M]
        # greedy nodes per structure
        g = torch.full((M, D + 1), -1, dtype=torch.long)
        g[:, 0] = torch.where(tok[:, 0] == z[0], torch.zeros(M, dtype=torch.long), torch.where(tok[:, 1] == z[0], torch.ones(M, dtype=torch.long), torch.full((M,), -1)))
        kids2 = torch.where((g[:, 0] == 0)[:, None], torch.tensor([2, 3]).expand(M, 2), torch.tensor([4, 5]).expand(M, 2))
        hit2 = tok.gather(1, kids2) == z[1]
        g2 = torch.where(hit2[:, 0], kids2[:, 0], torch.where(hit2[:, 1], kids2[:, 1], torch.full((M,), -1)))
        g[:, 1] = torch.where(g[:, 0] >= 0, g2, torch.full((M,), -1))
        if D == 2:
            n1, n2 = beams
            is_b1 = g[:, 1] == n1
            is_b2 = g[:, 1] == n2
            kids3 = torch.where(is_b1[:, None], torch.tensor([6, 7]).expand(M, 2), torch.tensor([8, 9]).expand(M, 2))
            hit3 = tok.gather(1, kids3) == z[2]
            g3 = torch.where(hit3[:, 0], kids3[:, 0], torch.where(hit3[:, 1], kids3[:, 1], torch.full((M,), -1)))
            g[:, 2] = torch.where(is_b1 | is_b2, g3, torch.full((M,), -1))
        ok = (g >= 0)[None] & sel[:, g.clamp(min=0)]  # [n_seq, M, D+1]
        acc = torch.cumprod(ok.long(), dim=-1).sum(dim=-1).to(torch.float64)  # [n_seq, M]
        J = J + (torch.exp(lp[None] + lp_cut) * acc).sum()
    return J


# --------------------------------------------------------------------------- tiny checkpoint and data
def make_tiny_checkpoint(root_dir: str):
    """Write the tiny drafter (common.tiny_model(0).spec_layer) as a drafter_io checkpoint and the tiny
    target's lm_head as a one-file base directory (drafter_io.load_frozen_head reads it)."""
    from safetensors.torch import save_file

    model = common.tiny_model(0)
    ckpt = os.path.join(root_dir, "ckpt_tiny")
    base = os.path.join(root_dir, "base_tiny")
    os.makedirs(base, exist_ok=True)
    if not os.path.isfile(os.path.join(ckpt, "model.safetensors")):
        drafter_io.save_drafter(model.spec_layer, ckpt, dict(TINY_CONFIG))
    save_file({"lm_head.weight": model.base_model.lm_head.weight.detach().float().contiguous()}, os.path.join(base, "model.safetensors"), metadata={"format": "pt"})
    return ckpt, base


def _write_features(samples, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for sid, sample in samples:
        file = features.safe_name(sid) + ".safetensors"
        sample.cpu().save(os.path.join(out_dir, file))
        rows.append({"sample_id": sid, "file": file, "n": sample.n, "m": sample.m, "n_img": sample.n_img, "mismatch": int(sample.mismatch.numel()),
                     "mismatch_rate": sample.mismatch_rate, "eos_cut": bool(sample.meta.get("eos_cut", False)), "loop_start": sample.meta.get("loop_start")})
    with open(os.path.join(out_dir, "index.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return rows


def make_tiny_dataset(root_dir: str, n_train: int = 8, n_v: int = 4, n_probe: int = 2, seed: int = 0) -> dict:
    """Synthetic Train / V / probe sets of the tiny model: FeatureSample files + index.jsonl per set and
    manifests {"samples": [{"index", "sample_id", "task"}]} (sample ids "<task>:tiny-<set>-<i>")."""
    model = common.tiny_model(0)

    def make(set_name, i, offset):
        task = TASKS[i % len(TASKS)]
        sid = f"{task}:tiny-{set_name}-{i}"
        seq = common.make_sequence(model, prompt_seed=1000 * seed + offset + i, prompt_len=16 + i % 4, n_new=22 + 2 * (i % 3),
                                   image_span=(4, 9) if i % 2 == 0 else None)
        seq.sample.meta["sample_id"] = sid
        return sid, task, seq.sample

    train = [make("train", i, 100) for i in range(int(n_train))]
    v = [make("v", i, 500) for i in range(int(n_v))]
    tf = os.path.join(root_dir, "features", "train")
    vf = os.path.join(root_dir, "features", "v")
    _write_features([(sid, s) for sid, _, s in train], tf)
    _write_features([(sid, s) for sid, _, s in v], vf)
    man = os.path.join(root_dir, "manifests")
    os.makedirs(man, exist_ok=True)
    paths = {"train_features": tf, "v_features": vf, "train_manifest": os.path.join(man, "train.json"), "v_manifest": os.path.join(man, "v.json"),
             "probe_manifest": os.path.join(man, "probe.json"), "eos_id": int(model.tokenizer.eos_token_id), "n_train": len(train), "n_v": len(v),
             "ids": {"train": [sid for sid, _, _ in train], "v": [sid for sid, _, _ in v], "probe": [sid for sid, _, _ in train[: int(n_probe)]]}}
    with open(paths["train_manifest"], "w") as f:
        json.dump({"format_version": 1, "set": "train", "samples": [{"index": i, "sample_id": sid, "task": t} for i, (sid, t, _) in enumerate(train)]}, f)
    with open(paths["v_manifest"], "w") as f:
        json.dump({"format_version": 1, "set": "v", "samples": [{"index": i, "sample_id": sid, "task": t} for i, (sid, t, _) in enumerate(v)]}, f)
    with open(paths["probe_manifest"], "w") as f:
        json.dump({"format_version": 1, "set": "probe", "samples": [{"index": i, "sample_id": sid, "task": t, "train_index": i} for i, (sid, t, _) in enumerate(train[: int(n_probe)])]}, f)
    return paths


def rel_error(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm() / b.norm()) if float(b.norm()) > 0 else float("inf")


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    na, nb = float(a.norm()), float(b.norm())
    return float(torch.dot(a, b) / (na * nb)) if na > 0 and nb > 0 else float("nan")


def finite_difference(fn, params: Sequence[torch.Tensor], direction: Sequence[torch.Tensor], eps: float) -> float:
    with torch.no_grad():
        for p, d in zip(params, direction):
            p.add_(eps * d)
        plus = float(fn())
        for p, d in zip(params, direction):
            p.add_(-2 * eps * d)
        minus = float(fn())
        for p, d in zip(params, direction):
            p.add_(eps * d)
    return (plus - minus) / (2 * eps)


def seeded_directions(params: Sequence[torch.Tensor], n: int, seed: int = 0):
    gen = torch.Generator().manual_seed(int(seed))
    out = []
    for _ in range(int(n)):
        ds = [torch.randn(p.shape, generator=gen, dtype=p.dtype) for p in params]
        norm = math.sqrt(sum(float((d * d).sum()) for d in ds))
        out.append([d / norm for d in ds])
    return out
