"""Stage "trace" at temperature T > 0 (sampled target trajectory, full draft tree per position).

Copied from vispec/motivation/trace.py on 2026-12-08 and changed for T = 1:

  * ``temperature`` is passed to specgenerate (the original hard-codes 0.0). With the
    root-only tree that TraceRecorder.capture hands back, ViSpec's T > 0 verification
    (vispec/model/utils.py evaluate_posterior, else-branch) gets a [1, 1] candidate matrix:
    its loop never runs, no draft token is ever tested, and sample_p is the target's
    distribution p_T after the root. update_inference_inputs then draws the next token with
    torch.multinomial(p_T). The committed tokens are therefore ONE SAMPLE FROM THE TARGET
    (T = 1: plain softmax, no top-p / top-k, because specgenerate passes top_p = top_k = 0).
  * ``torch.manual_seed(seed)`` immediately before every prompt, with
        seed = sha256("<base_seed>:<dataset>:<sample_id>:<seed_index>") mod 2**31.
    The seed, base seed, seed index and temperature are stored in every npz and index row.
  * a cheap summary of p_T after every root is stored (one GPU->CPU copy per position):
        tgt_child_p [P, top_k]  p_T of each first-level draft candidate of the tree at p
        tgt_entropy [P]         entropy of p_T (nats)
        tgt_top1_p  [P]         max p_T
        tgt_next_p  [P]         p_T of the token that was then sampled (= roots[p + 1])
    (NaN for the last tree, which is never verified). Not used by the simulator; it allows
    exact expected first-level acceptance (SpecRouter Prop. 2 restricted to depth 1) and
    target-side features in later analyses.
  * prompts come as an explicit ordered list of (PromptSet, index, split) items, possibly
    from several datasets in one process (the model is loaded once).

Why the simulator can replay any budget at T = 1 (see HANDOFF.md, "coupling"): ViSpec's
T > 0 verifier treats every draft child as a point-mass proposal; it accepts child x with
probability p'(x) (p' = p_T renormalised after the rejected siblings were zeroed) and never
reads the draft's q. That is equivalent in distribution to drawing y ~ p_T and descending to
the child equal to y, so the accepted length of any budget equals the length of the longest
prefix of the sampled continuation inside that budget's tree, exactly as at T = 0 with the
greedy continuation replaced by the sampled one.

Output: <out>/<dataset>/trace/<file>.npz (+ index.<shard>of<n>.jsonl), file =
safe_name(sample_id) [+ "__s<seed_index>" when seed_index > 0] + ".npz". Same arrays as the
T = 0 trace (out_tokens, roots, node_tokens, node_scores, node_parent, gv, prompt_len, n_img,
top_k, dmax, eos_id, max_new_tokens) plus seed, base_seed, seed_index, temperature and the
tgt_* arrays above, so vispec.motivation.simulate.load_trace reads it unchanged.
"""

import glob
import hashlib
import os
import time
from contextlib import contextmanager

import numpy as np
import torch

from vispec.motivation.recorder import TraceRecorder, tracing
from vispec.motivation.runtime import (DEFAULT_DEPTH, DEFAULT_TOTAL_TOKEN, image_stats, prompt_stats,
                                       run_vispec, set_budget, tokens_until_eos)
from vispec.motivation.store import append_jsonl, read_jsonl, safe_name


def trace_cap(max_new_tokens, dmax):
    """Token budget of the trace pass (as in the T = 0 original)."""
    return max_new_tokens + dmax + 1


def prompt_seed(base_seed, dataset, sample_id, seed_index=0):
    """Deterministic per-prompt sampling seed (stored with the trace)."""
    h = hashlib.sha256(f"{base_seed}:{dataset}:{sample_id}:{seed_index}".encode()).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def trace_file_name(sample_id, seed_index=0):
    return safe_name(sample_id) + (f"__s{seed_index}" if seed_index else "") + ".npz"


class TraceRecorderT1(TraceRecorder):
    """TraceRecorder that also summarises the target distribution after every root."""

    def begin_episode(self, ctx_len, n_img):
        super().begin_episode(ctx_len, n_img)
        self.tgt_stats = []  # per verified position: [child_p * top_k, entropy, top1]
        self.tgt_next = []  # p_T(next root) per verified position
        self._p_prev = None

    def capture(self, out):
        draft_tokens = out[0]
        if self._p_prev is not None:  # the root of this tree was sampled from _p_prev
            self.tgt_next.append(self._p_prev[draft_tokens[0, 0].to(self._p_prev.device)])
            self._p_prev = None
        return super().capture(out)

    def on_posterior(self, logits, candidates):
        """Called (through ``posterior_hook``) with the root-only verification's logits."""
        if candidates.shape != (1, 1):
            raise RuntimeError(f"trace: verification saw {tuple(candidates.shape)} candidates, expected (1, 1)")
        logp = torch.log_softmax(logits[0, 0].float(), dim=-1)
        p = logp.exp()
        child = torch.as_tensor(self.tokens[-1][: self.top_k], dtype=torch.long, device=p.device)
        ent = -(p * logp).sum()
        self.tgt_stats.append(torch.cat([p[child], ent[None], p.max()[None]]))
        self._p_prev = p

    def episode(self):
        ep = super().episode()
        n_pos, k = len(self.roots), self.top_k
        child = np.full((n_pos, k), np.nan, np.float32)
        ent = np.full(n_pos, np.nan, np.float32)
        top1 = np.full(n_pos, np.nan, np.float32)
        nxt = np.full(n_pos, np.nan, np.float32)
        if self.tgt_stats:
            s = torch.stack(self.tgt_stats).cpu().numpy()
            child[: len(s)] = s[:, :k]
            ent[: len(s)] = s[:, k]
            top1[: len(s)] = s[:, k + 1]
        if self.tgt_next:
            nxt[: len(self.tgt_next)] = torch.stack(self.tgt_next).float().cpu().numpy()
        ep.update(tgt_child_p=child, tgt_entropy=ent, tgt_top1_p=top1, tgt_next_p=nxt)
        return ep


@contextmanager
def posterior_hook(recorder):
    """Route spec_model_ours.evaluate_posterior's inputs to ``recorder.on_posterior``.

    In-process monkeypatch only (no file under vispec/ is modified).

    ViSpec's T > 0 branch cannot verify a root-only tree: ``adjustflag`` is assigned only
    inside its loop over depths ``for i in range(1, candidates.shape[1])``, which is empty
    for a [1, 1] candidate matrix, so ``if adjustflag and ...`` raises UnboundLocalError
    (found in the 2026-12-08 smoke test). For that case the hook returns what the branch
    computes when no child is tested: best_candidate 0, accepted 0 and
    sample_p = logits_p[0, 0] = softmax(logits_processor(None, logits))[0, 0] (same float16
    softmax; update_inference_inputs then draws the next token with torch.multinomial).
    Real trees (more than one column) still go to the original function.
    """
    import vispec.model.spec_model_ours as smo

    original = smo.evaluate_posterior

    def hooked(logits, candidates, logits_processor):
        recorder.on_posterior(logits, candidates)
        if logits_processor is not None and candidates.shape[1] == 1:
            logits_p = torch.softmax(logits_processor(None, logits), dim=-1)
            return torch.tensor(0), 0, logits_p[0, 0]
        return original(logits, candidates, logits_processor)

    smo.evaluate_posterior = hooked
    try:
        yield
    finally:
        smo.evaluate_posterior = original


@torch.inference_mode()
def run_trace_items(model, items, args, out_root):
    """items: ordered list of (PromptSet, index, split). One shard of it is traced."""
    eos = model.tokenizer.eos_token_id
    recorder = TraceRecorderT1(model.spec_layer.top_k, args.dmax)
    suffix = f"index.{args.shard}of{args.num_shards}.jsonl" if args.num_shards > 1 else "index.jsonl"
    done = {}
    for prompts in {id(p): p for p, _, _ in items}.values():
        trace_dir = os.path.join(out_root, prompts.name, "trace")
        os.makedirs(trace_dir, exist_ok=True)
        done[prompts.name] = {(str(r["sample_id"]), int(r.get("seed_index", 0)))
                              for p in glob.glob(os.path.join(trace_dir, "index*.jsonl")) for r in read_jsonl(p)}
    todo = [(p, i, s) for k, (p, i, s) in enumerate(items)
            if k % args.num_shards == args.shard and (p.sample_id(i), args.seed_index) not in done[p.name]]
    print(f"[trace-t1] shard {args.shard}/{args.num_shards}: {len(todo)} prompts to do, T={args.temperature}, "
          f"dmax={args.dmax}, {recorder.n_nodes} candidates per position, base_seed={args.base_seed}, "
          f"seed_index={args.seed_index}", flush=True)
    set_budget(model, DEFAULT_DEPTH, DEFAULT_TOTAL_TOKEN)

    t_start = time.time()
    n_tok_total = 0
    stop_at = getattr(args, "stop_at_epoch", None)
    for n_done, (prompts, i, split) in enumerate(todo):
        if stop_at is not None and time.time() > stop_at:
            print(f"[trace-t1] --stop-at reached: {len(todo) - n_done} prompts left undone", flush=True)
            break
        sid = prompts.sample_id(i)
        trace_dir = os.path.join(out_root, prompts.name, "trace")
        inputs = prompts.build_inputs(i, args.base_model_path)
        prompt_len, n_img = prompt_stats(model, inputs)
        seed = prompt_seed(args.base_seed, prompts.name, sid, args.seed_index)
        torch.manual_seed(seed)
        t0 = time.time()
        with tracing(model, recorder), posterior_hook(recorder):
            res = run_vispec(model, inputs, args.temperature, trace_cap(args.max_new_tokens, args.dmax))
        ep = recorder.episode()
        tokens = np.asarray(res["tokens"], dtype=np.int32)
        if any(res["accept"]):
            raise RuntimeError(f"trace: a cycle accepted draft tokens for sample {sid}")
        if len(ep["roots"]) != len(tokens) + 1 or not np.array_equal(ep["roots"][: len(tokens)], tokens):
            raise RuntimeError(f"trace: recorded roots do not match the output of sample {sid}")
        if len(recorder.tgt_stats) != len(tokens):
            raise RuntimeError(f"trace: {len(recorder.tgt_stats)} verifications for {len(tokens)} tokens ({sid})")
        gv = getattr(model.spec_layer, "last_img_hidden", None)
        gv = np.zeros(0, np.float32) if gv is None else gv.detach().float().reshape(-1).cpu().numpy()
        name = trace_file_name(sid, args.seed_index)
        tmp = os.path.join(trace_dir, name + ".tmp.npz")
        np.savez_compressed(
            tmp, out_tokens=tokens, gv=gv, prompt_len=prompt_len, n_img=n_img,
            top_k=recorder.top_k, dmax=recorder.dmax, eos_id=-1 if eos is None else eos,
            max_new_tokens=args.max_new_tokens, seed=seed, base_seed=args.base_seed,
            seed_index=args.seed_index, temperature=args.temperature, **ep,
        )
        os.replace(tmp, os.path.join(trace_dir, name))
        append_jsonl(os.path.join(trace_dir, suffix), {
            "dataset": prompts.name, "index": i, "sample_id": sid, "file": name, "split": split,
            "seed": seed, "base_seed": args.base_seed, "seed_index": args.seed_index,
            "temperature": args.temperature, "meta": prompts.meta(i), "prompt_len": prompt_len,
            "n_img": n_img, "n_out": tokens_until_eos(res["tokens"], eos), "n_trees": int(len(ep["roots"])),
            "seconds": round(time.time() - t0, 3), "image": image_stats(prompts.image(i)),
        })
        n_tok_total += len(tokens)
        elapsed = time.time() - t_start
        eta = elapsed / (n_done + 1) * (len(todo) - n_done - 1)
        mem = torch.cuda.max_memory_reserved() / 2**30
        print(f"[trace-t1] {n_done + 1}/{len(todo)} {prompts.name}/{split} id={sid} seed={seed} "
              f"tokens={len(tokens)} {1e3 * (time.time() - t0) / max(len(tokens), 1):.1f}ms/pos "
              f"elapsed={elapsed / 60:.1f}m eta={eta / 60:.1f}m peak_reserved={mem:.1f}GiB", flush=True)
    return n_tok_total
