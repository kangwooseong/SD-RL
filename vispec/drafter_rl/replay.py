"""Drafter-only replay of a drafter checkpoint on fixed T=0 target trajectories (PREREG v2 section 6.1,
reduced scope 2026-12-01; code_map.md section 3.4).

The deployed ``Model.topK_genrate`` is run sequentially at every root of a fixed trajectory from the
cached teacher-forced features (``vispec.drafter_rl.features.FeatureSample``), with ``dmax`` expansions
and every candidate kept, exactly as ``vispec/motivation/trace.py`` records it in live trace mode
(``recorder.TraceRecorder``). The trees are written as ``.npz`` files in the ``trace.py`` format, so
``vispec.motivation.simulate`` (and ``eval_tau.py``) replay any budget (depth <= dmax, total_token)
offline. T=0 only. On a GPU the drafter runs in fp16 as deployed; the CPU tests use the fp32 tiny model.

Trees. One tree per response token (roots p = n..N-1 in sequence positions, response indices
0..m-1) plus one placeholder tree for "the position after the last committed token" (root -1, tokens
-1, scores PENDING_SCORE), so that ``n_trees == len(out_tokens) + 1`` as in ``trace.py`` and
``simulate.Trace.limit`` / ``last_position`` are the same as for a live trace. The rollout never reads
the placeholder (it only reads roots <= min(max_new_tokens, n_trees - 2)); see
IMPLEMENTATION_NOTES.md.

Public API
  GPU guard
    visible_gpu_index(status)                 -> physical index of the one visible CUDA device (or None)
    assert_gpu_free(device, max_used_mb=1024) raises RuntimeError unless the GPU has no other process
                                              and <= max_used_mb MiB in use (never shares a GPU)
  features
    read_feature_index(features_dir)          -> rows of <features_dir>/index.jsonl (sample_id, file, n, m, ...)
    load_sample(features_dir, row, device)    -> FeatureSample
    prompt_embeds(sample, embed_weight, dtype=None, device=None) -> [1, n, H] unshifted merged prompt
                                              embeddings (what initialize_tree hands to topK_genrate)
  capture (the builder contract shared with --batched)
    Capture                                   roots int32 [m]; node_tokens int32 [m, C]; node_scores float32 [m, C];
                                              node_parent int16 [m, C] (0 = root, k >= 1 = candidate k-1);
                                              gv float32 [H] or [0]; C = top_k + dmax * top_k**2, topK_genrate's
                                              flattened candidate order
    sequential_capture(drafter, head, sample, dmax) -> Capture   (deployed topK_genrate at every root)
    batched_capture(drafter, head, sample, dmax, entry_chunk=64) -> Capture
                                              the tree.py builder (unroll.prefix_pass + tree.build_trees, no
                                              gradient, every candidate kept, scores rounded to the drafter's dtype
                                              as deployed) at every root of the trajectory: the --batched default
    resolve_builder("module:function")        -> callable(drafter, head, sample, dmax) -> Capture
    capture_with_builder(builder, drafter, head, sample, dmax) -> Capture (validated)
  npz
    trace_arrays(capture, sample, eos_id, max_new_tokens, top_k, dmax) -> dict for np.savez_compressed
    write_npz(path, arrays)                   atomic write
    hygiene(node_scores, node_parent, top_k, budgets) -> {budget_key: {"orphans": int, "ties": int, "trees": int},
                                              "nonfinite_trees": int}  (G0.7 / G0.10 hygiene counters)
  driver
    replay_set(drafter, head, features_dir, out_dir, *, dmax, eos_id, max_new_tokens, builder=None,
               shard=0, num_shards=1, limit=None, log=print) -> summary dict (resume-safe)
    trajectories_from_traces(trace_dir, out_jsonl, eos_id=None) -> n rows (CPU: trace npz -> features jsonl)
    main(argv)                                command line (below)

Command line
  python -m vispec.drafter_rl.replay run --checkpoint <dir|hub id> --base-model-path <llava path> \
      --features <dir with index.jsonl> --out-dir <dir> [--device cuda:0] [--dmax 8] [--eos-id 2] \
      [--max-new-tokens 512] [--batched [--builder vispec.drafter_rl.replay:batched_capture]] \
      [--shard i --num-shards k] [--limit N] [--a0-identity vispec_data/drafter_rl/a0_identity.json] \
      [--canary-ref <json with "drafter_canary_fp16">]
  python -m vispec.drafter_rl.replay traj --trace-dir <motivation trace dir> --out <jsonl>
Importing this module never imports setproctitle.
"""

import argparse
import glob
import importlib
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import numpy as np
import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from vispec.drafter_rl import drafter_io  # noqa: E402
from vispec.drafter_rl.eval_tau import hygiene as _hygiene  # noqa: E402
from vispec.drafter_rl.features import FeatureSample, safe_name  # noqa: E402
from vispec.drafter_rl.gen_greedy import GPU_MAX_USED_MB, gpu_is_idle, loop_start, nvidia_smi_status  # noqa: E402
from vispec.motivation.recorder import TraceRecorder  # noqa: E402
from vispec.motivation.store import append_jsonl, read_jsonl, write_json  # noqa: E402

DEFAULT_BUILDER = "vispec.drafter_rl.replay:batched_capture"
DEFAULT_ENTRY_CHUNK = 64  # roots per build_trees forward in batched_capture
HYGIENE_BUDGETS = ((3, 30), (4, 30), (5, 40), (6, 40), (7, 50))
PENDING_SCORE = -1e30  # finite sentinel of the placeholder tree (never read by simulate.rollout)
DEFAULT_EOS = 2
DEFAULT_MAX_NEW_TOKENS = 512


def log(message):
    print(f"[replay] {message}", flush=True)


# --------------------------------------------------------------------------- GPU guard
def visible_gpu_index(status: Optional[dict] = None) -> Optional[int]:
    """Physical index of the single visible CUDA device, by UUID match with nvidia-smi; None when
    there is no CUDA device."""
    if not torch.cuda.is_available():
        return None
    status = nvidia_smi_status() if status is None else status
    uuid = str(torch.cuda.get_device_properties(0).uuid).replace("GPU-", "").lower()
    for index, s in status.items():
        if s["uuid"].replace("GPU-", "").lower() == uuid:
            return int(index)
    raise RuntimeError("the visible CUDA device is not listed by nvidia-smi")


def assert_gpu_free(device, max_used_mb: int = GPU_MAX_USED_MB) -> str:
    """Refuse to run on a GPU that another process uses or that has more than ``max_used_mb`` MiB
    in use (the gate never shares a GPU). Returns a one-line description; a CPU device passes."""
    dev = torch.device(device)
    if dev.type != "cuda":
        return "cpu"
    if torch.cuda.device_count() != 1:
        raise RuntimeError("set CUDA_VISIBLE_DEVICES to exactly one GPU (one process per GPU)")
    status = nvidia_smi_status()
    index = visible_gpu_index(status)
    idle, reason = gpu_is_idle(index, status, max_used_mb=max_used_mb, own_pid=os.getpid())
    if not idle:
        raise RuntimeError(f"refusing to use the GPU: {reason}")
    free, total = torch.cuda.mem_get_info(0)
    used_mb = (total - free) / 2**20
    if used_mb > max_used_mb:
        raise RuntimeError(f"refusing to use GPU {index}: {used_mb:.0f} MiB in use (> {max_used_mb})")
    return reason


# --------------------------------------------------------------------------- features
def read_feature_index(features_dir: str) -> List[dict]:
    rows = read_jsonl(os.path.join(features_dir, "index.jsonl"))
    seen, out = set(), []
    for row in rows:
        if row["sample_id"] in seen:
            continue
        seen.add(row["sample_id"])
        out.append(row)
    return out


def load_sample(features_dir: str, row: dict, device="cpu") -> FeatureSample:
    return FeatureSample.load(os.path.join(features_dir, row["file"]), device=str(device))


def prompt_embeds(sample: FeatureSample, embed_weight: torch.Tensor, dtype=None, device=None) -> torch.Tensor:
    """Unshifted merged prompt embeddings [1, n, H]: e(z_0) from the frozen table, then the pair-frame
    embeddings e(z_1..z_{n-1}) (image features at image positions). ``topK_genrate`` shifts them."""
    h, emb, _ = sample.pair_frame(embed_weight, dtype=dtype, device=device)
    dev = emb.device
    first = embed_weight.detach()[sample.ids.long().to(embed_weight.device)[0]].to(device=dev, dtype=emb.dtype)
    return torch.cat((first[None, None], emb[:, : sample.n - 1]), dim=1)


# --------------------------------------------------------------------------- capture
@dataclass
class Capture:
    roots: np.ndarray  # int32 [m]
    node_tokens: np.ndarray  # int32 [m, C]
    node_scores: np.ndarray  # float32 [m, C]
    node_parent: np.ndarray  # int16 [m, C]
    gv: np.ndarray  # float32 [H] or [0]

    @property
    def n_trees(self) -> int:
        return int(self.node_tokens.shape[0])


class _Attached:
    """Attach a controller to a bare drafter (``cnets_ours.Model``) for the block."""

    def __init__(self, drafter, hooks):
        self.drafter, self.hooks = drafter, hooks

    def __enter__(self):
        if getattr(self.drafter, "rl_controller", None) is not None:
            raise RuntimeError("a controller is already attached to this drafter")
        self.drafter.rl_controller = self.hooks
        return self.hooks

    def __exit__(self, *exc):
        del self.drafter.rl_controller
        return False


def sequential_capture(drafter, head, sample: FeatureSample, dmax: int) -> Capture:
    """Deployed ``topK_genrate`` at every root of the trajectory, every candidate of ``dmax``
    expansions kept (``TraceRecorder`` as the controller, as live trace mode).

    First tree (root p = n): ``topK_genrate(h[:, :n], ids[:, :n+1], head, None, inputs_embeds=merged
    prompt, image_mask=prompt mask)`` as ``initialize_tree`` does; later roots: ``topK_genrate(h[:, p-1:p],
    ids[:, :p+1], head, None)`` as ``update_inference_inputs`` does, one pair per root (live catches up
    a+1 pairs at once; identical numbers in exact arithmetic, code_map.md 9A). The drafter computes in
    its own dtype (fp16 as deployed on a GPU); ``head`` is an nn.Linear in that dtype.
    """
    weight = drafter.embed_tokens.weight
    device, dtype = weight.device, weight.dtype
    n, N = int(sample.n), sample.N
    if sample.m < 1:
        raise ValueError("empty response")
    h, emb, mask = sample.pair_frame(weight, dtype=dtype, device=device)
    ids = sample.ids.long().to(device)[None]
    has_image = bool(sample.image_mask.any())
    merged = prompt_embeds(sample, weight, dtype=dtype, device=device)
    rec = TraceRecorder(int(drafter.top_k), int(dmax))
    rec.begin_episode(n, sample.n_img)
    with _Attached(drafter, rec), torch.inference_mode():
        drafter.reset()
        drafter.reset_kv()
        try:
            for p in range(n, N):
                if p == n:
                    out = drafter.topK_genrate(h[:, :n], ids[:, : n + 1], head, None, inputs_embeds=merged,
                                               image_mask=mask[:, :n] if has_image else None)
                else:
                    out = drafter.topK_genrate(h[:, p - 1 : p], ids[:, : p + 1], head, None)
                rec.capture(out)
        finally:
            drafter.reset()
            drafter.reset_kv()
    ep = rec.episode()
    gv = getattr(drafter, "last_img_hidden", None)
    gv = np.zeros(0, np.float32) if gv is None else gv.detach().float().reshape(-1).cpu().numpy()
    cap = Capture(ep["roots"], ep["node_tokens"], ep["node_scores"], ep["node_parent"], gv)
    _validate(cap, sample, int(drafter.top_k), int(dmax))
    return cap


def _validate(cap: Capture, sample: FeatureSample, top_k: int, dmax: int) -> None:
    C = top_k + dmax * top_k**2
    m = sample.m
    want = sample.ids.cpu().numpy().astype(np.int32)[sample.n :]
    if cap.roots.shape != (m,) or not np.array_equal(cap.roots.astype(np.int32), want):
        raise RuntimeError("capture: the recorded roots do not match the response tokens")
    for name in ("node_tokens", "node_scores", "node_parent"):
        arr = getattr(cap, name)
        if arr.shape != (m, C):
            raise RuntimeError(f"capture: {name} has shape {arr.shape}, expected {(m, C)}")


def batched_capture(drafter, head, sample: FeatureSample, dmax: int, entry_chunk: int = DEFAULT_ENTRY_CHUNK) -> Capture:
    """The batched builder of ``tree.py`` with the Capture contract (``--batched``, the V replays):
    one ``unroll.prefix_pass`` over the pair frame, then ``tree.build_trees`` at every root p = n..N-1
    without gradient, ``dmax`` expansions, T = C + 1 so that every candidate is kept, the head matmul
    in the drafter's dtype and the log-probs / cumulative sums rounded to it (``score_dtype``: fp16 as
    deployed on a GPU, nothing to round on the fp32 tiny model). ``entry_chunk`` roots per forward
    bounds the memory. The capture is validated against the trajectory like the sequential one."""
    from vispec.drafter_rl import tree as T  # noqa: N812  (imported lazily: the sequential path needs no tree.py)
    from vispec.drafter_rl.unroll import prefix_pass

    weight = drafter.embed_tokens.weight
    device, dtype = weight.device, weight.dtype
    n, N = int(sample.n), sample.N
    if sample.m < 1:
        raise ValueError("empty response")
    h, emb, mask = sample.pair_frame(weight, dtype=dtype, device=device)
    has_image = bool(sample.image_mask.any())
    ids = sample.ids.long().to(device)
    W = head.weight.detach().to(device=device, dtype=dtype)
    k = int(drafter.top_k)
    C = k + dmax * k * k
    score_dtype = None if dtype == torch.float32 else dtype
    with torch.no_grad():
        drafter.reset()
        prefix = prefix_pass(drafter, h, emb, mask if has_image else None)
        roots = torch.arange(n, N, device=device)
        tb = T.build_trees(drafter, prefix, W, ids, roots, int(dmax), C + 1, top_k=k, grad=False,
                           entry_chunk=int(entry_chunk), compute_dtype=dtype, score_dtype=score_dtype)
        drafter.reset()
    if tb.n_cand != C or tb.n_keep != C:
        raise RuntimeError(f"batched builder kept {tb.n_keep} of {tb.n_cand} candidates, expected all {C}")
    cap = Capture(ids[n:].to(torch.int32).cpu().numpy(), tb.tokens.detach().cpu().numpy().astype(np.int32),
                  tb.scores.detach().float().cpu().numpy().astype(np.float32),
                  tb.parents_1based().detach().cpu().numpy().astype(np.int16),
                  prefix.g.detach().float().reshape(-1).cpu().numpy())
    _validate(cap, sample, k, int(dmax))
    return cap


def resolve_builder(spec: str) -> Callable:
    """``module.path:function`` -> the callable (the batched builder of ``--batched``)."""
    if ":" not in spec:
        raise ValueError("builder must be given as module.path:function")
    mod_name, fn_name = spec.split(":", 1)
    try:
        mod = importlib.import_module(mod_name)
    except ImportError as e:
        raise ImportError(f"batched builder {spec!r} is not available ({e}); use the sequential replay") from None
    fn = getattr(mod, fn_name, None)
    if fn is None:
        raise ImportError(f"{mod_name} has no attribute {fn_name}")
    return fn


def capture_with_builder(builder: Callable, drafter, head, sample: FeatureSample, dmax: int) -> Capture:
    """Run a builder with the Capture contract (see the module docstring) and validate its output."""
    out = builder(drafter, head, sample, dmax)
    if isinstance(out, dict):
        out = Capture(np.asarray(out["roots"]), np.asarray(out["node_tokens"]), np.asarray(out["node_scores"]),
                      np.asarray(out["node_parent"]), np.asarray(out.get("gv", np.zeros(0, np.float32))))
    cap = Capture(np.asarray(out.roots, dtype=np.int32), np.asarray(out.node_tokens, dtype=np.int32),
                  np.asarray(out.node_scores, dtype=np.float32), np.asarray(out.node_parent, dtype=np.int16),
                  np.asarray(out.gv, dtype=np.float32).reshape(-1))
    _validate(cap, sample, int(drafter.top_k), int(dmax))
    return cap


# --------------------------------------------------------------------------- npz
def trace_arrays(cap: Capture, sample: FeatureSample, eos_id: int, max_new_tokens: int, top_k: int, dmax: int) -> Dict[str, np.ndarray]:
    """The ``trace.py`` fields for one trajectory: out_tokens = the response tokens, the m real trees
    and the placeholder pending tree (root -1)."""
    C = cap.node_tokens.shape[1]
    out_tokens = cap.roots.astype(np.int32)
    roots = np.concatenate((out_tokens, np.array([-1], np.int32)))
    node_tokens = np.concatenate((cap.node_tokens.astype(np.int32), np.full((1, C), -1, np.int32)))
    node_scores = np.concatenate((cap.node_scores.astype(np.float32), np.full((1, C), PENDING_SCORE, np.float32)))
    node_parent = np.concatenate((cap.node_parent.astype(np.int16), np.zeros((1, C), np.int16)))
    return {
        "out_tokens": out_tokens, "roots": roots, "node_tokens": node_tokens, "node_scores": node_scores,
        "node_parent": node_parent, "gv": cap.gv.astype(np.float32), "prompt_len": np.int64(sample.n),
        "n_img": np.int64(sample.n_img), "top_k": np.int64(top_k), "dmax": np.int64(dmax),
        "eos_id": np.int64(-1 if eos_id is None else eos_id), "max_new_tokens": np.int64(max_new_tokens),
        "pending": np.int64(1), "n_real_trees": np.int64(cap.n_trees),
    }


def write_npz(path: str, arrays: Dict[str, np.ndarray]) -> None:
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def hygiene(node_scores: np.ndarray, node_parent: np.ndarray, top_k: int, budgets=HYGIENE_BUDGETS) -> dict:
    """Orphans / exact ties at the final cut / non-finite trees per budget: ``eval_tau.hygiene`` (numpy)."""
    return _hygiene(node_scores, node_parent, top_k, budgets)


# --------------------------------------------------------------------------- driver
def _done_ids(trace_dir: str):
    return {row["sample_id"] for p in glob.glob(os.path.join(trace_dir, "index*.jsonl")) for row in read_jsonl(p)}


def replay_set(drafter, head, features_dir: str, out_dir: str, *, dmax: int = 8, eos_id: int = DEFAULT_EOS,
               max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS, builder: Optional[Callable] = None, shard: int = 0,
               num_shards: int = 1, limit: Optional[int] = None, log=log) -> dict:
    """Replay every sample of a feature directory into ``<out_dir>/trace/<id>.npz`` + an index file
    (``index.jsonl``, or ``index.<shard>of<k>.jsonl``); samples already indexed are skipped."""
    trace_dir = os.path.join(out_dir, "trace")
    os.makedirs(trace_dir, exist_ok=True)
    index_path = os.path.join(trace_dir, f"index.{shard}of{num_shards}.jsonl" if num_shards > 1 else "index.jsonl")
    rows = read_feature_index(features_dir)
    if limit is not None:
        rows = rows[: int(limit)]
    done = _done_ids(trace_dir)
    todo = [(i, r) for i, r in enumerate(rows) if i % num_shards == shard and r["sample_id"] not in done]
    device = drafter.embed_tokens.weight.device
    top_k = int(drafter.top_k)
    if log is not None:
        log(f"{features_dir}: {len(todo)} of {len(rows)} samples to replay (shard {shard}/{num_shards}, "
            f"dmax={dmax}, {'batched' if builder else 'sequential'}, {device}, {drafter.embed_tokens.weight.dtype})")
    t_start = time.time()
    n_done = 0
    for k, (i, row) in enumerate(todo):
        t0 = time.time()
        sample = load_sample(features_dir, row, device)
        cap = capture_with_builder(builder, drafter, head, sample, dmax) if builder else sequential_capture(drafter, head, sample, dmax)
        arrays = trace_arrays(cap, sample, eos_id, max_new_tokens, top_k, dmax)
        hyg = hygiene(cap.node_scores, cap.node_parent, top_k)
        name = safe_name(row["sample_id"]) + ".npz"
        write_npz(os.path.join(trace_dir, name), arrays)
        append_jsonl(index_path, {
            "sample_id": row["sample_id"], "index": i, "file": name, "n": sample.n, "m": sample.m, "n_img": sample.n_img,
            "n_out": sample.m, "n_trees": cap.n_trees + 1, "prompt_len": sample.n, "loop_start": row.get("loop_start"),
            "eos_cut": bool(sample.meta.get("eos_cut", False)), "task": row.get("task"), "meta": row.get("meta", {}),
            "hygiene": hyg, "seconds": round(time.time() - t0, 3),
        })
        n_done += 1
        if log is not None and ((k + 1) % 10 == 0 or k + 1 == len(todo)):
            el = time.time() - t_start
            log(f"{k + 1}/{len(todo)} {row['sample_id']} m={sample.m} elapsed={el / 60:.1f}m eta={el / (k + 1) * (len(todo) - k - 1) / 60:.1f}m")
    return {"replayed": n_done, "skipped": len(rows) - len(todo), "trace_dir": trace_dir, "index": index_path}


def trajectories_from_traces(trace_dir: str, out_jsonl: str, eos_id: Optional[int] = None) -> int:
    """Write the feature-extraction trajectories of a ``trace.py`` directory: one row per prompt
    {sample_id, tokens (out_tokens cut at the first EOS), loop_start, n_raw}. The EOS id comes from
    the npz unless ``eos_id`` is given. CPU only."""
    rows = {}
    for p in sorted(glob.glob(os.path.join(trace_dir, "index*.jsonl"))):
        for row in read_jsonl(p):
            rows[row["file"]] = row
    files = sorted(glob.glob(os.path.join(trace_dir, "*.npz")))
    if os.path.exists(out_jsonl):
        os.remove(out_jsonl)
    n = 0
    for path in sorted(files, key=lambda f: rows.get(os.path.basename(f), {}).get("index", 10**9)):
        with np.load(path) as z:
            out = z["out_tokens"].astype(int).tolist()
            eos = int(z["eos_id"]) if eos_id is None else int(eos_id)
        n_raw = len(out)
        if eos >= 0 and eos in out:
            out = out[: out.index(eos) + 1]
        row = rows.get(os.path.basename(path), {})
        sid = row.get("sample_id", os.path.basename(path)[: -len(".npz")])
        append_jsonl(out_jsonl, {"sample_id": sid, "tokens": out, "loop_start": loop_start(out), "n_raw": n_raw,
                                 "file": os.path.basename(path)})
        n += 1
    return n


# --------------------------------------------------------------------------- command line
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="replay a checkpoint on a feature directory")
    r.add_argument("--checkpoint", required=True, help="drafter checkpoint directory or Hub id")
    r.add_argument("--base-model-path", default="llava-hf/llava-v1.6-vicuna-7b-hf", help="for the frozen lm_head")
    r.add_argument("--features", required=True, help="feature directory (index.jsonl + safetensors)")
    r.add_argument("--out-dir", required=True)
    r.add_argument("--device", default="cuda:0")
    r.add_argument("--dtype", default="float16", choices=("float16", "float32"))
    r.add_argument("--dmax", type=int, default=8)
    r.add_argument("--eos-id", type=int, default=DEFAULT_EOS)
    r.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    r.add_argument("--top-k", type=int, default=8)
    r.add_argument("--batched", action="store_true", help="use the batched builder (V screening)")
    r.add_argument("--builder", default=DEFAULT_BUILDER, help="module:function with the Capture contract")
    r.add_argument("--shard", type=int, default=0)
    r.add_argument("--num-shards", type=int, default=1)
    r.add_argument("--limit", type=int, default=None)
    r.add_argument("--a0-identity", default=None, help="json with frozen_checksums (G0.7: frozen tensors unchanged)")
    r.add_argument("--canary-ref", default=None, help="json with the stored GPU fp16 drafter canary (G0.12)")
    r.add_argument("--cpu-threads", type=int, default=4)
    t = sub.add_parser("traj", help="trajectories jsonl (for features.py) from a trace directory")
    t.add_argument("--trace-dir", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--eos-id", type=int, default=None)
    return p.parse_args(argv)


def run(args) -> int:
    torch.set_num_threads(int(args.cpu_threads))
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    guard = assert_gpu_free(device)
    dtype = torch.float16 if args.dtype == "float16" else torch.float32
    t0 = time.time()
    drafter, raw_cfg = drafter_io.load_drafter(args.checkpoint, total_token=30, depth=3, top_k=args.top_k, device=device, dtype=dtype)
    head = drafter_io.load_frozen_head(args.base_model_path, device=device).to(dtype)
    for prm in head.parameters():
        prm.requires_grad_(False)
    fp = drafter_io.fingerprint(drafter, dtype=dtype)
    canary = drafter_io.drafter_canary(drafter, head, dtype=dtype)
    meta = {"checkpoint": args.checkpoint, "fingerprint": fp, "fingerprint_dtype": str(dtype), "canary": canary,
            "device": str(device), "gpu_guard": guard, "dmax": args.dmax, "eos_id": args.eos_id,
            "max_new_tokens": args.max_new_tokens, "batched": bool(args.batched), "builder": args.builder if args.batched else None,
            "features": args.features, "load_seconds": round(time.time() - t0, 1), "args": vars(args),
            "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if args.a0_identity:
        with open(args.a0_identity) as f:
            ident = json.load(f)
        # a0_identity.json holds fp32 checksums; the live drafter is in `dtype`, so the reference is A0's
        # checkpoint tensor cast to that dtype (hashes include the dtype). The fp32 identity is checked too.
        ref32 = drafter_io.frozen_checksums_of_checkpoint(ident["drafter"], dtype=None)
        if ref32 != {k: ident["frozen_checksums"][k] for k in ref32}:
            raise RuntimeError(f"A0 checkpoint frozen tensors differ from {args.a0_identity}: {ref32}")
        ref = drafter_io.frozen_checksums_of_checkpoint(ident["drafter"], dtype=dtype)
        drafter_io.assert_frozen_unchanged(drafter, ref)
        meta["frozen_checked"] = True
        meta["frozen_reference"] = {"source": ident["drafter"], "dtype": str(dtype), "checksums": ref}
    if args.canary_ref:
        with open(args.canary_ref) as f:
            ref = json.load(f)
        want = ref.get("drafter_canary_fp16") or ref.get("canary")
        meta["canary_ref"] = want
        if want is not None and want != canary:
            os.makedirs(args.out_dir, exist_ok=True)
            write_json(os.path.join(args.out_dir, f"canary_mismatch.{args.shard}of{args.num_shards}.json"), meta)
            log(f"canary mismatch: {canary} != {want}; restart this job (G0.12)")
            return 3
    os.makedirs(args.out_dir, exist_ok=True)
    write_json(os.path.join(args.out_dir, f"meta.{args.shard}of{args.num_shards}.json"), meta)
    builder = resolve_builder(args.builder) if args.batched else None
    summary = replay_set(drafter, head, args.features, args.out_dir, dmax=args.dmax, eos_id=args.eos_id,
                         max_new_tokens=args.max_new_tokens, builder=builder, shard=args.shard,
                         num_shards=args.num_shards, limit=args.limit)
    meta.update(summary, finished=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), seconds=round(time.time() - t0, 1))
    write_json(os.path.join(args.out_dir, f"meta.{args.shard}of{args.num_shards}.json"), meta)
    log(f"done: {json.dumps(summary)}")
    return 0


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.command == "traj":
        n = trajectories_from_traces(args.trace_dir, args.out, args.eos_id)
        log(f"wrote {n} trajectories to {args.out}")
        return 0
    return run(args)


if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(main())
