"""G0.13 check (PREREG v3 section 8.1 and section 12.3): bf16 training trees vs fp16 deployed trees on the
eligible V roots at A0, at 3x30 and 5x40.

Training construction = what train.py's tree arms build without gradient: the fp32 master weights, the pair
frame in fp32, ``unroll.prefix_pass`` and ``tree.build_trees`` under bf16 autocast with the head matmul in bf16
(construction ``bf16``, the registered default); with ``construct_fp32=True`` (``fp32_tf32``: the registered
fallback, autocast off inside the construction, fp32 head logits and cumulative sums on the fp32 head weight,
TF32 on a GPU; the prefix pass stays under the training autocast as in train.py); or on an fp16 copy of the
drafter with the deployed score rounding (``fp16``: the last fallback, "the construction pass runs in fp16 as
deployed"). Deployed construction = ``Model.topK_genrate`` in fp16 at every root with every candidate kept
(``replay.sequential_capture``), read at each budget through ``simulate.accept_table`` (the final cut of a
(D, T) budget inside the dmax capture is the deployed D x T tree, test T3); ``--deployed-replay <dir>`` reads
the stage-1 sequential fp16 V replay of A0 instead of recomputing it (its dmax must cover the budgets).
Agreement = per eligible root (``tree.eligible_roots``: response roots before ``loop_start``), the accepted
length (T=0 greedy-path match) equal; the registered threshold is >= 98 % per budget.

Output (``--out``; appended when the file exists so that the fallback sequence accumulates in order): the schema
``gate.py run --g013`` reads: {"checks": [{"construction", "budgets": {"3x30": {"agree", "roots", "share"},
"5x40": {...}}, "meta"}]}.

Public API
  CONSTRUCTIONS                                    ("bf16", "fp32_tf32", "fp16")
  parse_budgets("3x30,5x40") -> [(3, 30), (5, 40)]
  training_accept(model32, W32, sample, roots, budgets, construction, *, model16=None, W16=None, entry_chunk=64, chunk=1024)
      -> {budget_key: LongTensor [R]}     accepted lengths of the training construction at every budget
  deployed_accept_from_capture(cap, sample, roots, budgets, top_k, eos_id, max_new_tokens=512) -> {budget_key: ndarray [R]}
  deployed_accept_from_bundle(bundle, roots, budgets) -> {budget_key: ndarray [R]}   (an eval_tau.Bundle of a replay dir)
  check(model32, W32, samples, budgets, construction, *, deployed=None, drafter16=None, head16=None, eos_id=2,
        entry_chunk=64, chunk=1024, log=print, meta=None) -> check dict
      samples: iterable of (sample_id, FeatureSample); deployed: {sample_id: Bundle} (replay dir) or None (computed
      here with drafter16 / head16 through replay.sequential_capture)
  append_check(path, chk) -> dict    (the file content after the append; creates the file)
  main(argv) -> int

Command line
  python -m vispec.drafter_rl.g013 --checkpoint <A0 dir|hub id> --base-model-path <llava path> --features <V features dir> \
      --out g013.json [--construction bf16|fp32_tf32|fp16] [--budgets 3x30,5x40] [--deployed-replay <A0 sequential V replay dir>] \
      [--device cuda:0] [--manifest v.json] [--limit N] [--entry-chunk 64] [--eos-id 2]
  python -m vispec.drafter_rl.g013 --tiny --out g013.json [--construction bf16]      (CPU smoke on the tiny model)
Importing this module never imports setproctitle; the title is set in the __main__ guard only.
"""

import argparse
import json
import os
import sys
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from vispec.drafter_rl import replay, tree, unroll  # noqa: E402
from vispec.drafter_rl.features import FeatureSample  # noqa: E402
from vispec.motivation import simulate as sim  # noqa: E402

CONSTRUCTIONS = ("bf16", "fp32_tf32", "fp16")
DEFAULT_BUDGETS = "3x30,5x40"
DEFAULT_MAX_NEW_TOKENS = 512


def log(message):
    print(f"[g013] {message}", flush=True)


def parse_budgets(text: str) -> List[Tuple[int, int]]:
    out = []
    for part in str(text).split(","):
        part = part.strip().lower()
        if part:
            d, t = part.split("x")
            out.append((int(d), int(t)))
    return out


def budget_key(d: int, t: int) -> str:
    return f"{int(d)}x{int(t)}"


def _clear(model) -> None:
    model.reset()
    for name in ("last_img_hidden", "stable_kv"):
        if hasattr(model, name):
            setattr(model, name, None)


# --------------------------------------------------------------------------- training construction
def training_accept(model32, W32: torch.Tensor, sample: FeatureSample, roots: Sequence[int], budgets: Sequence[Tuple[int, int]], construction: str, *,
                    model16=None, W16: Optional[torch.Tensor] = None, entry_chunk: int = 64, chunk: int = 1024) -> Dict[str, torch.Tensor]:
    """Accepted lengths of the training construction at every budget, per root (CPU long tensors)."""
    if construction not in CONSTRUCTIONS:
        raise ValueError(f"construction must be one of {CONSTRUCTIONS}")
    out = {}
    rt = list(int(p) for p in roots)
    if not rt:
        return {budget_key(d, t): torch.zeros(0, dtype=torch.long) for d, t in budgets}
    if construction == "fp16":
        if model16 is None or W16 is None:
            raise ValueError("the fp16 construction needs the fp16 drafter and head weight")
        weight = model16.embed_tokens.weight
        device = weight.device
        with torch.no_grad():
            h, emb, mask = sample.pair_frame(weight, dtype=weight.dtype, device=device)
            ids = sample.ids.long().to(device)
            r = torch.tensor(rt, dtype=torch.long, device=device)
            _clear(model16)
            prefix = unroll.prefix_pass(model16, h, emb, mask if bool(mask.any()) else None)
            for d, t in budgets:
                tb = tree.build_trees(model16, prefix, W16, ids, r, d, t, grad=False, compute_dtype=W16.dtype, score_dtype=W16.dtype,
                                      entry_chunk=int(entry_chunk), chunk=int(chunk))
                out[budget_key(d, t)] = tb.accept.detach().long().cpu()
            _clear(model16)
        return out
    weight = model32.embed_tokens.weight
    device = weight.device
    with torch.no_grad():
        h, emb, mask = sample.pair_frame(weight, dtype=torch.float32, device=device)
        ids = sample.ids.long().to(device)
        r = torch.tensor(rt, dtype=torch.long, device=device)
        _clear(model32)
        # the prefix pass runs under the training autocast in both constructions (train.py computes it once per
        # sequence under bf16 autocast; the fp32/TF32 fallback changes the construction's head logits and sums only)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            prefix = unroll.prefix_pass(model32, h, emb, mask if bool(mask.any()) else None)
            for d, t in budgets:
                if construction == "bf16":
                    tb = tree.build_trees(model32, prefix, W32.to(torch.bfloat16), ids, r, d, t, grad=False, compute_dtype=torch.bfloat16,
                                          entry_chunk=int(entry_chunk), chunk=int(chunk))
                else:
                    tb = tree.build_trees(model32, prefix, W32, ids, r, d, t, grad=False, construct_fp32=True, compute_dtype=torch.bfloat16,
                                          entry_chunk=int(entry_chunk), chunk=int(chunk))
                out[budget_key(d, t)] = tb.accept.detach().long().cpu()
        _clear(model32)
    return out


# --------------------------------------------------------------------------- deployed construction
def deployed_accept_from_capture(cap, sample: FeatureSample, roots: Sequence[int], budgets: Sequence[Tuple[int, int]], top_k: int, eos_id: int,
                                 max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS) -> Dict[str, np.ndarray]:
    """Accepted lengths at every budget of a replay Capture (every candidate of dmax expansions kept), per root."""
    dmax = (int(cap.node_tokens.shape[1]) - int(top_k)) // (int(top_k) * int(top_k))
    arrays = replay.trace_arrays(cap, sample, eos_id, max_new_tokens, int(top_k), dmax)
    tr = sim.make_trace(str(sample.meta.get("sample_id", "")), arrays["out_tokens"], arrays["roots"], arrays["node_tokens"], arrays["node_scores"],
                        arrays["node_parent"], int(sample.n), int(sample.n_img), int(top_k), dmax, int(eos_id), int(max_new_tokens))
    return _accept_from_trace(tr, int(sample.n), roots, budgets)


def _accept_from_trace(tr: sim.Trace, n: int, roots: Sequence[int], budgets: Sequence[Tuple[int, int]]) -> Dict[str, np.ndarray]:
    need = max(d for d, _ in budgets) if budgets else 0
    if need > int(tr.dmax):
        raise ValueError(f"the deployed replay was captured with dmax {tr.dmax}; the budgets need dmax >= {need} (use the stage-1 sequential V replay, dmax 8)")
    bud = sim.Budgets.from_pairs(list(budgets), int(tr.top_k))
    tab = sim.accept_table(tr, bud)  # [n_trees, C]
    idx = np.asarray([int(p) - int(n) for p in roots], dtype=np.int64)
    if idx.size and (idx.min() < 0 or idx.max() >= tab.shape[0] - 1):
        raise ValueError("a root lies outside the replayed trees")
    return {budget_key(d, t): tab[idx, c].astype(np.int64) for c, (d, t) in enumerate(budgets)}


def deployed_accept_from_bundle(bundle, roots: Sequence[int], budgets: Sequence[Tuple[int, int]]) -> Dict[str, np.ndarray]:
    """The same from an ``eval_tau.Bundle`` (a trace of a replay directory)."""
    return _accept_from_trace(bundle.trace, int(bundle.trace.prompt_len), roots, budgets)


def deployed_accept(drafter16, head16, sample: FeatureSample, roots: Sequence[int], budgets: Sequence[Tuple[int, int]], eos_id: int,
                    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS) -> Dict[str, np.ndarray]:
    """``replay.sequential_capture`` (the deployed topK_genrate at every root, dmax = the deepest budget) read at
    every budget."""
    dmax = max(d for d, _ in budgets)
    cap = replay.sequential_capture(drafter16, head16, sample, dmax)
    return deployed_accept_from_capture(cap, sample, roots, budgets, int(drafter16.top_k), eos_id, max_new_tokens)


# --------------------------------------------------------------------------- the check
def check(model32, W32: torch.Tensor, samples: Iterable[Tuple[str, FeatureSample]], budgets: Sequence[Tuple[int, int]], construction: str, *,
          deployed: Optional[dict] = None, drafter16=None, head16=None, model16=None, W16: Optional[torch.Tensor] = None, eos_id: int = 2,
          max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS, entry_chunk: int = 64, chunk: int = 1024, log=log, meta: Optional[dict] = None) -> dict:
    """One G0.13 check: agreement of the training construction with the deployed trees over the eligible roots of
    every sample, at every budget. ``deployed`` maps sample ids to eval_tau Bundles of the sequential fp16 V
    replay; without it the deployed trees are computed here from ``drafter16`` / ``head16``."""
    keys = [budget_key(d, t) for d, t in budgets]
    agree = {k: 0 for k in keys}
    roots_n = {k: 0 for k in keys}
    per_seq = []
    t0 = time.time()
    n_seq = 0
    for i, (sid, sample) in enumerate(samples):
        el = tree.eligible_roots(sample).tolist()
        if not el:
            per_seq.append({"sample_id": str(sid), "roots": 0})
            continue
        t1 = time.time()
        if deployed is not None:
            if sid not in deployed:
                raise KeyError(f"{sid}: not in the deployed replay")
            dep = deployed_accept_from_bundle(deployed[sid], el, budgets)
        else:
            if drafter16 is None or head16 is None:
                raise ValueError("either a deployed replay or the fp16 drafter and head are required")
            dep = deployed_accept(drafter16, head16, sample, el, budgets, eos_id, max_new_tokens)
        trn = training_accept(model32, W32, sample, el, budgets, construction, model16=model16, W16=W16, entry_chunk=entry_chunk, chunk=chunk)
        row = {"sample_id": str(sid), "roots": len(el), "n": int(sample.n), "m": int(sample.m)}
        for k in keys:
            a = int((trn[k].numpy() == dep[k]).sum())
            agree[k] += a
            roots_n[k] += len(el)
            row[k] = {"agree": a, "mean_training": float(trn[k].float().mean()), "mean_deployed": float(dep[k].mean())}
        row["seconds"] = round(time.time() - t1, 2)
        per_seq.append(row)
        n_seq += 1
        if log is not None and ((i + 1) % 10 == 0):
            log(f"{i + 1}: {sid} roots={len(el)} " + " ".join(f"{k} {row[k]['agree']}/{len(el)}" for k in keys) + f" ({row['seconds']:.1f}s)")
    out = {"construction": construction, "budgets": {k: {"agree": int(agree[k]), "roots": int(roots_n[k]), "share": (agree[k] / roots_n[k] if roots_n[k] else None)} for k in keys},
           "meta": dict(meta or {}, n_sequences=n_seq, eos_id=int(eos_id), max_new_tokens=int(max_new_tokens), roots="eligible (before loop_start)",
                        deployed="replay dir" if deployed is not None else "replay.sequential_capture (fp16 topK_genrate)",
                        seconds=round(time.time() - t0, 1), created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
           "per_sequence": per_seq}
    if log is not None:
        log(f"construction {construction}: " + ", ".join(f"{k} {agree[k]}/{roots_n[k]} = {out['budgets'][k]['share']}" for k in keys))
    return out


def append_check(path: str, chk: dict) -> dict:
    """Append one check to ``path`` (gate.py's g013 schema), creating the file when absent."""
    data = {"checks": []}
    if os.path.isfile(path):
        with open(path) as f:
            data = json.load(f)
        if not isinstance(data, dict) or "checks" not in data:
            raise ValueError(f"{path} is not a g013.json file")
    data["checks"].append(chk)
    data["format"] = "gate.py --g013: one check per construction, in fallback order (bf16, fp32_tf32, fp16)"
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, path)
    return data


# --------------------------------------------------------------------------- command line
def _tiny_setup(n_sequences: int = 4):
    from tests.drafter_rl import common

    model = common.tiny_model(0)
    layer, head = model.spec_layer, model.base_model.lm_head
    samples = []
    for i in range(int(n_sequences)):
        seq = common.make_sequence(model, prompt_seed=i, prompt_len=20 + i, n_new=30 + 3 * i, image_span=(5, 12) if i % 2 == 0 else None)
        seq.sample.meta["sample_id"] = f"tiny-{i}"
        samples.append((f"tiny-{i}", seq.sample))
    return layer, head, samples, int(model.tokenizer.eos_token_id)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--checkpoint", help="A0 (dir or Hub id)")
    p.add_argument("--base-model-path", help="LLaVA path (frozen lm_head)")
    p.add_argument("--features", help="V features dir (index.jsonl)")
    p.add_argument("--manifest", default="", help="manifest whose sample ids select the sequences ('' = every row of --features)")
    p.add_argument("--deployed-replay", default=None, help="A0's sequential fp16 V replay dir (dmax >= the deepest budget); else computed here")
    p.add_argument("--out", required=True, help="g013.json (appended)")
    p.add_argument("--construction", default="bf16", choices=CONSTRUCTIONS)
    p.add_argument("--budgets", default=DEFAULT_BUDGETS)
    p.add_argument("--device", default="cpu")
    p.add_argument("--eos-id", type=int, default=2)
    p.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    p.add_argument("--entry-chunk", type=int, default=64)
    p.add_argument("--chunk", type=int, default=1024)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--cpu-threads", type=int, default=4)
    p.add_argument("--tiny", action="store_true", help="CPU smoke on the tiny model (fp32 deployed trees)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    budgets = parse_budgets(args.budgets)
    torch.set_num_threads(int(args.cpu_threads))
    deployed = None
    meta = {"construction": args.construction, "budgets": [budget_key(d, t) for d, t in budgets], "args": vars(args)}
    if args.tiny:
        layer, head, samples, eos_id = _tiny_setup()
        model32, W32 = layer, head.weight.detach()
        drafter16, head16 = layer, head  # the tiny model is fp32: its "deployed" trees are the fp32 topK_genrate trees
        model16, W16 = layer, W32
        meta["checkpoint"] = "tiny"
    else:
        from vispec.drafter_rl import drafter_io
        from vispec.drafter_rl.probe import load_samples, manifest_ids

        if not (args.checkpoint and args.base_model_path and args.features):
            raise SystemExit("needs --checkpoint, --base-model-path and --features (or --tiny)")
        device = torch.device(args.device)
        if device.type == "cuda":
            replay.assert_gpu_free(device)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        eos_id = int(args.eos_id)
        D, T = budgets[0]
        model32, _ = drafter_io.load_drafter(args.checkpoint, total_token=T, depth=D, top_k=8, num_q=2, device=str(device), dtype=torch.float32)
        model32.eval()
        head32 = drafter_io.load_frozen_head(args.base_model_path, device=str(device))
        W32 = head32.weight.detach()
        drafter16 = head16 = model16 = W16 = None
        if args.deployed_replay:
            from vispec.drafter_rl.eval_tau import load_replay_dir

            deployed = {b.sample_id: b for b in load_replay_dir(args.deployed_replay)}
            log(f"deployed trees from {args.deployed_replay}: {len(deployed)} traces")
        if not args.deployed_replay or args.construction == "fp16":
            drafter16, _ = drafter_io.load_drafter(args.checkpoint, total_token=30, depth=3, top_k=8, num_q=2, device=str(device), dtype=torch.float16)
            drafter16.eval()
            head16 = torch.nn.Linear(W32.shape[1], W32.shape[0], bias=False)
            head16.weight = torch.nn.Parameter(W32.to(torch.float16).clone(), requires_grad=False)
            head16.to(device).eval()
            model16, W16 = drafter16, head16.weight.detach()
        ids = manifest_ids(args.manifest) if args.manifest else None
        samples = load_samples(args.features, ids, device=str(device))
        meta.update({"checkpoint": args.checkpoint, "fingerprint_fp32": drafter_io.fingerprint(model32), "base_model_path": args.base_model_path,
                     "device": str(device), "features": args.features})
    if args.limit:
        samples = samples[: int(args.limit)]
    chk = check(model32, W32, samples, budgets, args.construction, deployed=deployed, drafter16=drafter16, head16=head16, model16=model16, W16=W16,
                eos_id=eos_id, max_new_tokens=int(args.max_new_tokens), entry_chunk=int(args.entry_chunk), chunk=int(args.chunk), meta=meta)
    data = append_check(args.out, chk)
    shares = {k: v["share"] for k, v in chk["budgets"].items()}
    log(f"wrote check {len(data['checks'])} ({args.construction}) to {args.out}: shares {shares} (registered threshold 0.98 per budget)")
    return 0


if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(main())
