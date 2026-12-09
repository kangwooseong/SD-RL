"""Stage "profile" at T = 1 and T = 0 on the same GPU (cost model for the T = 1 simulator).

Same method as vispec/motivation/cycle_profile.py (CycleProfiler: every cycle CUDA-synchronised,
t_draft = time to build the verified tree, t_verify = rest of the iteration), with three
additions:

  * the temperature of every pass is a parameter; per prompt the passes are
        p0  T=1  ViSpec default (3, 30)
        p1  T=1  random (depth, total_token) per tree
        p2  T=1  random, another budget sequence
        p3  T=0  random, the same budget sequence as p1   (T=0 vs T=1 on the same GPU, same hour)
        p4  T=0  ViSpec default (3, 30)
    (--profile-passes selects a prefix of this list);
  * every cycle row also stores the number of leaves (retrieve_indices rows = root-to-leaf
    paths) and the depth (columns) of the verified tree. ViSpec's T > 0 verification
    (utils.py evaluate_posterior, else-branch) loops in Python over these paths with a host
    sync per path and per tried child, so its cost depends on them, not only on the size;
  * torch.manual_seed(per prompt and pass) before every T = 1 generation.

Output: <out>/<dataset>/cycles_t1.jsonl, one line per (prompt, pass):
  {"sample_id", "pass", "temperature", "mode", "prompt_len", "n_img", "n_out", "wall", "prefix",
   "cycles": [[levels, size, prev_tokens, ctx_len, n_tokens, t_draft, t_verify, first, leaves, tdepth], ...],
   "last_draft": [levels, size, prev_tokens, t_draft, leaves]}
The first 8 columns are those of vispec/motivation cycles.jsonl, so CostModel.fit reads them.
"""

import os
import time
from contextlib import contextmanager

import torch

from vispec.motivation.recorder import CycleProfiler, attached
from vispec.motivation.runtime import (DEFAULT_DEPTH, DEFAULT_TOTAL_TOKEN, prompt_stats, run_vispec,
                                       set_budget, tokens_until_eos)
from vispec.motivation.store import append_jsonl, parse_int_list, read_jsonl

from trace_t1 import prompt_seed

PASSES = (  # (temperature, mode, budget-sequence id)
    (1.0, "fixed", None),
    (1.0, "random", 1),
    (1.0, "random", 2),
    (0.0, "random", 1),
    (0.0, "fixed", None),
)


class LeafProfiler(CycleProfiler):
    """CycleProfiler + number of root-to-leaf paths and depth of every verified tree."""

    def on_draft_start(self):
        super().on_draft_start()
        self._drafting["leaves"] = 0
        self._drafting["tdepth"] = 0

    def on_tree(self, retrieve_indices):
        self._drafting["leaves"] = int(retrieve_indices.shape[0])
        self._drafting["tdepth"] = int(retrieve_indices.shape[1])

    def end_cycle(self, iter_time):
        d = self._verified
        n_before = len(self.cycles)
        super().end_cycle(iter_time)
        if d is not None and len(self.cycles) == n_before + 1:
            self.cycles[-1] += [d["leaves"], d["tdepth"]]

    def episode(self):
        ep = super().episode()
        last = self._drafting or {}
        ep["last_draft"] = ep["last_draft"] + [last.get("leaves", 0)]
        return ep


@contextmanager
def leaf_hook(model, profiler):
    """Report every tree's retrieve_indices to the profiler (in-process wrapper, no file change)."""
    layer = model.spec_layer
    original = layer.topK_genrate

    def wrapped(*args, **kwargs):
        out = original(*args, **kwargs)
        profiler.on_tree(out[1])
        return out

    layer.topK_genrate = wrapped
    try:
        yield
    finally:
        del layer.topK_genrate


@torch.inference_mode()
def run_profile_items(model, items, args, out_root):
    """items: ordered list of (PromptSet, index, split)."""
    depths = parse_int_list(args.profile_depths)
    sizes = parse_int_list(args.profile_sizes)
    passes = list(range(args.profile_passes))
    device = model.spec_layer.embed_tokens.weight.device
    eos = model.tokenizer.eos_token_id
    done, paths = {}, {}
    for prompts in {id(p): p for p, _, _ in items}.values():
        paths[prompts.name] = os.path.join(out_root, prompts.name, "cycles_t1.jsonl")
        os.makedirs(os.path.dirname(paths[prompts.name]), exist_ok=True)
        done[prompts.name] = {(str(r["sample_id"]), int(r["pass"])) for r in read_jsonl(paths[prompts.name])}
    todo = [(p, i, s) for p, i, s in items if any((p.sample_id(i), q) not in done[p.name] for q in passes)]
    print(f"[profile-t1] {len(todo)} prompts x {len(passes)} passes {[PASSES[q] for q in passes]}, "
          f"random depth in {depths}, total_token in {sizes}", flush=True)
    if not todo:
        return
    set_budget(model, DEFAULT_DEPTH, DEFAULT_TOTAL_TOKEN)
    p0, i0, _ = todo[0]
    inputs = p0.build_inputs(i0, args.base_model_path)
    for w in range(args.warmup):
        torch.manual_seed(w)
        run_vispec(model, inputs, 1.0 if w % 2 == 0 else 0.0, args.max_new_tokens)

    t_start = time.time()
    stop_at = getattr(args, "stop_at_epoch", None)
    for n_done, (prompts, i, split) in enumerate(todo):
        if stop_at is not None and time.time() > stop_at:
            print(f"[profile-t1] --stop-at reached: {len(todo) - n_done} prompts left undone", flush=True)
            break
        sid = prompts.sample_id(i)
        inputs = prompts.build_inputs(i, args.base_model_path)
        prompt_len, n_img = prompt_stats(model, inputs)
        torch.manual_seed(0)
        run_vispec(model, inputs, 0.0, 8)  # absorb the first-use cost of this image shape
        for q in passes:
            if (sid, q) in done[prompts.name]:
                continue
            temp, mode, seq = PASSES[q]
            if mode == "fixed":
                profiler = LeafProfiler(device)
            else:
                profiler = LeafProfiler(device, depths, sizes, seed=f"{args.seed}:{prompts.name}:{sid}:{seq}")
            torch.manual_seed(prompt_seed(args.base_seed, prompts.name, sid, 1000 + q))
            with attached(model, profiler), leaf_hook(model, profiler):
                res = run_vispec(model, inputs, temp, args.max_new_tokens)
            ep = profiler.episode()
            append_jsonl(paths[prompts.name], {
                "dataset": prompts.name, "sample_id": sid, "split": split, "pass": q, "temperature": temp,
                "mode": mode, "budget_sequence": seq, "prompt_len": prompt_len, "n_img": n_img,
                "n_out": tokens_until_eos(res["tokens"], eos), "wall": round(res["wall"], 6),
                "prefix": round(ep["t_first_cycle"] - res["t0"], 6) if ep["t_first_cycle"] else None,
                "cycles": [row[:5] + [round(row[5], 6), round(row[6], 6)] + row[7:] for row in ep["cycles"]],
                "last_draft": ep["last_draft"][:3] + [round(ep["last_draft"][3], 6)] + ep["last_draft"][4:],
            })
        elapsed = time.time() - t_start
        eta = elapsed / (n_done + 1) * (len(todo) - n_done - 1)
        print(f"[profile-t1] {n_done + 1}/{len(todo)} {prompts.name} id={sid} elapsed={elapsed / 60:.1f}m "
              f"eta={eta / 60:.1f}m", flush=True)
