"""Training entrypoint of the drafter-RL gate (PREREG v2 section 4.2 shared setup, v3 reduced scope):
one run of one arm on one device.

Arms (objectives.ARMS): S2 (L_S2), S4 (L_S2 - lambda mean A_tilde at 3x30), R2 (L_S2 - lambda PG_tree
at 3x30), S4d / R2d (the same at 5x40). Setup: 1 sequence per micro-step x 6 accumulated; AdamW
(0.9, 0.95), eps 1e-8, weight decay 0.01, fused on CUDA, fp32 master weights; linear warmup (100
steps; 25 in screening) then cosine decay to 0.1 x peak at the last step; clip_grad_value_(0.5) with
the global gradient norm logged; bf16 autocast + TF32 on CUDA (fp32 on the CPU); data order: epoch e
is numpy.random.default_rng(10000 * seed + e).permutation over the sorted Train ids (half-Train in
screening: the first half of every task's Train list); roots P_s per sequence from tree.sample_roots
(seed, epoch); the tree noise of R2 is seeded per (seed, step, micro-step); J = 8 unroll steps.
Logged per step: losses, global gradient norm, lr, timings, data wait; for S4 / R2: A_det, A_tilde or
A_sampled, exploration cost, the share of roots with a non-zero advantage (and its first-100-step
aggregate for the beta fallback); at step 0 and every 500 steps ||lambda grad(tree term)|| /
||grad L_S2||. Hooks: a V replay (batched, dmax 3 in screening / 8 in main runs, rollout cap 512,
3x30 and 5x40 tau per task, V-score against A0's V replay given by --a0-v-replay) at steps 1000 /
1500 / 2000 (500 in screening) and the mechanics probe (probe.run_probe, 64 roots per sequence at
root seed --seed, epoch 0, whatever --max-roots says) at steps 0 / 1000 / 2000 for S2, S4 and R2
(the step-0 probe is copied from --a0-probe when given: it equals A0's by construction), through the
small ``Hooks`` interface (tests pass a stub). Saving through drafter_io (17 keys + config.json,
strict reload and fingerprint check, frozen-tensor checksums) at the final step (plus --save-steps)
and a resumable "last" checkpoint (model + optimizer + counters). Divergence rescue: NaN / Inf loss
or a V-score below 0.95 restarts the run once from the initial checkpoint at half the peak LR
(logged). Resume: automatic from <out>/ckpt/last.

Public API
  ARMS, DEFAULTS                    arm table (from objectives), per-mode defaults
  lr_at(step, peak, warmup, total, floor=0.1)
  epoch_permutation(n, seed, epoch) -> numpy array
  select_train_ids(manifest_samples, screening) -> sorted list of sample ids
  tau_by_task(replay_dir, budgets, top_k, task_map=None) -> {budget: {task: {acc, cycles, tau, prompts}}}
  v_score(tau_arm, tau_ref) -> float | None   (geometric mean over tasks of tau ratios)
  Hooks / DefaultHooks              v_replay(trainer, step) -> dict | None; probe(trainer, step) -> dict | None
  Trainer(args, hooks=None, log=None)   .run(); .train_step(); .sequence_loss(...); .save(tag); .state
  build_parser(), main(argv) -> int
Command line (one run per device; nothing here touches a GPU unless --device cuda:N is given):
  python -m vispec.drafter_rl.train --arm R2 --lr 1e-5 --lam 0.5 --beta 0.5 --seed 0 --device cuda:0 \
      --checkpoint JLKang/ViSpec-llava-v1.6-vicuna-7b-hf --base-model-path llava-hf/llava-v1.6-vicuna-7b-hf \
      --features <train features> --manifest <train.json> --v-features <V features> --v-manifest <v.json> \
      --probe-manifest <probe.json> --a0-v-replay <A0 batched V replay> [--a0-probe <A0 probe json>] \
      --out <run dir> [--screening] [--steps N] [--max-roots 32 (memory fallback)] [--probe-max-roots 64]
Importing this module never imports setproctitle; the title is set in the __main__ guard only.
"""

import argparse
import contextlib
import copy
import json
import math
import os
import shutil
import sys
import time
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from torch import nn

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from vispec.drafter_rl import drafter_io, objectives, tree, unroll  # noqa: E402
from vispec.drafter_rl.features import FeatureSample, safe_name  # noqa: E402
from vispec.drafter_rl.objectives import ARMS  # noqa: E402

DEFAULTS = {
    # main runs: V replay with dmax 8 (v3 section 6.1), the probe at steps 0 / 1000 / 2000 for S2, S4 and R2 only
    # (section 4.2; the depth arms get no probe: PROBE_ARMS), only the final checkpoint is kept (plus ckpt/last)
    "main": {"steps": 2000, "warmup": 100, "v_steps": "1000,1500,2000", "probe_steps": "0,1000,2000", "save_steps": "", "v_dmax": 8},
    "screening": {"steps": 500, "warmup": 25, "v_steps": "500", "probe_steps": "", "save_steps": "", "v_dmax": 3},
}
PROBE_ARMS = ("S2", "S4", "R2")
PROBE_SEED = 20261130
PROBE_TREES = 16
PROBE_MAX_ROOTS = 64  # the probe's P_s is fixed at 64 roots whatever --max-roots (the memory fallback) says
V_BUDGETS = ((3, 30), (5, 40))
V_MAX_NEW_TOKENS = 512  # the V rollout stops at 512 like the B rollouts (v3 section 2.1); V trajectories hold 521 tokens
RESCUE_VSCORE = 0.95
A0_PROBE_META_KEYS = ("budget", "beta", "n_trees", "seed", "root_seed", "epoch", "max_roots")
DEFAULT_CHECKPOINT = "JLKang/ViSpec-llava-v1.6-vicuna-7b-hf"
DEFAULT_BASE = "llava-hf/llava-v1.6-vicuna-7b-hf"


# --------------------------------------------------------------------------- schedule and order
def lr_at(step: int, peak: float, warmup: int, total: int, floor: float = 0.1) -> float:
    """Linear warmup over ``warmup`` steps (lr at step s < warmup is peak (s + 1) / warmup), then cosine
    from peak at step ``warmup`` to floor x peak at step ``total`` - 1 (the last step)."""
    step, warmup, total = int(step), int(warmup), int(total)
    if warmup > 0 and step < warmup:
        return float(peak) * (step + 1) / warmup
    last = max(total - 1, warmup)
    if last <= warmup:
        return float(peak)
    frac = min(max((step - warmup) / (last - warmup), 0.0), 1.0)
    return float(peak) * (floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * frac)))


def epoch_permutation(n: int, seed: int, epoch: int) -> np.ndarray:
    return np.random.default_rng(10000 * int(seed) + int(epoch)).permutation(int(n))


def parse_steps(text: str) -> List[int]:
    return sorted({int(x) for x in str(text).split(",") if str(x).strip()})


def read_manifest(path: str) -> List[dict]:
    with open(path) as f:
        m = json.load(f)
    rows = m["samples"] if isinstance(m, dict) else m
    out = []
    for i, r in enumerate(rows):
        sid = str(r["sample_id"])
        task = r.get("task") or (sid.split(":")[0] if ":" in sid else "unknown")
        out.append({"sample_id": sid, "task": str(task), "index": int(r.get("index", i))})
    return out


def select_train_ids(samples: Sequence[dict], screening: bool) -> List[str]:
    """All Train ids, or in screening the first half of every task's list (manifest order), sorted."""
    if not screening:
        return sorted(s["sample_id"] for s in samples)
    by_task: Dict[str, List[str]] = {}
    for s in samples:
        by_task.setdefault(s["task"], []).append(s["sample_id"])
    keep = []
    for task, ids in by_task.items():
        keep.extend(ids[: (len(ids) + 1) // 2])
    return sorted(keep)


def read_feature_index(features_dir: str) -> Dict[str, dict]:
    rows = {}
    path = os.path.join(features_dir, "index.jsonl")
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                rows.setdefault(str(r["sample_id"]), r)
    return rows


class FeatureDataset(torch.utils.data.Dataset):
    """Loads one FeatureSample file per index; returns a pin-able dict (tensors + meta)."""

    def __init__(self, features_dir: str, files: Sequence[str], ids: Sequence[str]):
        self.dir, self.files, self.ids = str(features_dir), list(files), list(ids)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        s = FeatureSample.load(os.path.join(self.dir, self.files[i]), device="cpu")
        tensors = {k: getattr(s, k) for k in ("ids", "image_mask", "h_mask", "h", "img_embeds", "loop_mask", "mismatch")}
        return {"tensors": tensors, "n": int(s.n), "meta": json.dumps(s.meta), "sample_id": self.ids[i], "index": int(i)}


def to_sample(item: dict, device) -> FeatureSample:
    t = {k: v.to(device, non_blocking=True) for k, v in item["tensors"].items()}
    return FeatureSample(n=int(item["n"]), meta=json.loads(item["meta"]), **t)


def clear_module_state(model) -> None:
    """Drop the drafter's per-call module state (tree_mask, last_img_hidden, stable_kv): a prefix pass
    leaves a graph tensor in ``last_img_hidden`` that would otherwise be kept (and break deepcopy)."""
    model.reset()
    for name in ("last_img_hidden", "stable_kv"):
        if hasattr(model, name):
            setattr(model, name, None)


# --------------------------------------------------------------------------- V-score
def tau_by_task(replay_dir: str, budgets=V_BUDGETS, top_k: int = 8, task_map: Optional[Dict[str, str]] = None) -> Dict[str, Dict[str, dict]]:
    """tau per task of a replay directory at every budget whose depth the replay covers (eval_tau rollouts)."""
    from vispec.drafter_rl import eval_tau
    from vispec.motivation import simulate as sim

    bundles = eval_tau.load_replay_dir(replay_dir)
    if not bundles:
        raise FileNotFoundError(f"{replay_dir}: no replay traces")
    dmax = min(int(b.trace.dmax) for b in bundles)
    pairs = [(d, t) for d, t in budgets if d <= dmax]
    bud = sim.Budgets.from_pairs(pairs, int(top_k))
    acc: Dict[str, Dict[str, list]] = {}
    for b in bundles:
        _, ps = eval_tau.prompt_stats(b, bud, None)
        task = (task_map or {}).get(b.sample_id) or (b.row or {}).get("task") or (b.sample_id.split(":")[0] if ":" in b.sample_id else "unknown")
        for key, st in ps.items():
            a = acc.setdefault(key, {}).setdefault(task, [0, 0, 0])
            a[0] += int(st["acc"])
            a[1] += int(st["cycles"])
            a[2] += 1
    return {key: {task: {"acc": v[0], "cycles": v[1], "tau": (v[0] / v[1] if v[1] else float("nan")), "prompts": v[2]} for task, v in tasks.items()}
            for key, tasks in acc.items()}


def v_score(tau_arm: Dict[str, dict], tau_ref: Optional[Dict[str, dict]]) -> Optional[float]:
    """(prod_tasks tau_t(arm) / tau_t(A0))^(1 / n_tasks) over the tasks present in both (v3 section 5)."""
    if not tau_ref:
        return None
    tasks = [t for t in tau_arm if t in tau_ref and tau_ref[t]["tau"] > 0 and tau_arm[t]["cycles"] > 0]
    if not tasks:
        return None
    return float(np.exp(np.mean([np.log(tau_arm[t]["tau"] / tau_ref[t]["tau"]) for t in tasks])))


# --------------------------------------------------------------------------- hooks
class Hooks:
    """Interface of the V-replay and probe hooks; both receive the trainer and the current step."""

    def v_replay(self, trainer, step: int) -> Optional[dict]:
        return None

    def probe(self, trainer, step: int) -> Optional[dict]:
        return None


class DefaultHooks(Hooks):
    """V: replay.replay_set with the batched builder into <out>/v/step_<N> (eval dtype, dmax --v-dmax),
    tau per task at 3x30 (and 5x40 when dmax >= 5), V-score against A0's V replay (--a0-v-replay, or
    the initial checkpoint replayed once into <out>/v_a0). Probe: probe.run_probe on the probe ids
    (features from the Train directory) at the arm's budget and beta, 16 trees, seed 20261130, roots at
    (seed, epoch 0), written to <out>/probe/step_<N>.json."""

    def __init__(self, args):
        self.args = args
        self._a0_tau = None

    def _eval_model(self, trainer):
        return trainer.eval_copy()

    def _task_map(self, manifest):
        if not manifest:
            return None
        return {s["sample_id"]: s["task"] for s in read_manifest(manifest)}

    def a0_tau(self, trainer):
        if self._a0_tau is not None:
            return self._a0_tau
        a = self.args
        if a.a0_v_replay:
            self._a0_tau = tau_by_task(a.a0_v_replay, top_k=trainer.top_k, task_map=self._task_map(a.v_manifest))
            trainer.log(f"[v] A0 reference tau from {a.a0_v_replay}: {json.dumps(self._a0_tau)}")
            return self._a0_tau
        out_dir = os.path.join(a.out, "v_a0")
        marker = os.path.join(out_dir, "tau.json")
        if os.path.isfile(marker):
            with open(marker) as f:
                self._a0_tau = json.load(f)
            return self._a0_tau
        trainer.log("[v] WARNING: no --a0-v-replay: replaying the initial checkpoint on V for the V-score reference (-> v_a0); "
                    "pass the stage-1 A0 V replay so that every run scores against the same reference")
        self._a0_tau = self._replay(trainer, out_dir, initial=True)
        with open(marker, "w") as f:
            json.dump(self._a0_tau, f, indent=1)
        return self._a0_tau

    def _replay(self, trainer, out_dir: str, initial: bool = False) -> dict:
        from vispec.drafter_rl import replay

        a = self.args
        drafter, head = trainer.eval_copy(initial=initial)
        try:
            replay.replay_set(drafter, head, a.v_features, out_dir, dmax=int(a.v_dmax), eos_id=int(a.eos_id), max_new_tokens=int(a.v_max_new_tokens),
                              builder=replay.batched_capture, log=trainer.log)
        finally:
            del drafter, head
            trainer.free_eval()
        return tau_by_task(out_dir, top_k=trainer.top_k, task_map=self._task_map(a.v_manifest))

    def v_replay(self, trainer, step: int) -> Optional[dict]:
        a = self.args
        if not a.v_features:
            trainer.log("[v] no --v-features: V hook skipped")
            return None
        out_dir = os.path.join(a.out, "v", f"step_{step}")
        t0 = time.time()
        ref = self.a0_tau(trainer)
        tau = self._replay(trainer, out_dir)
        res = {"step": int(step), "dir": out_dir, "tau": tau, "seconds": round(time.time() - t0, 1), "reference": ("a0_v_replay" if a.a0_v_replay else "v_a0"),
               "v_score": {key: v_score(tau[key], (ref or {}).get(key)) for key in tau}}
        with open(os.path.join(a.out, "v", f"step_{step}.json"), "w") as f:
            json.dump(res, f, indent=1)
        trainer.log(f"[v] step {step}: " + ", ".join(f"{k}: " + " ".join(f"{t}={v['tau']:.4f}" for t, v in tau[k].items()) + f" V-score={res['v_score'][k]}" for k in tau)
                    + f" ({res['seconds']}s)")
        return res

    def probe_settings(self, trainer) -> dict:
        a = self.args
        return {"budget": f"{trainer.D}x{trainer.T}", "beta": float(a.beta), "n_trees": int(a.probe_trees), "seed": int(PROBE_SEED),
                "root_seed": int(a.seed), "epoch": 0, "max_roots": int(a.probe_max_roots)}

    def copy_a0_probe(self, trainer, step: int, out_path: str) -> Optional[dict]:
        """Step 0 of the probe equals A0's by construction (same code, same seeds): when --a0-probe names the
        probe of A0 computed once in stage 1, it is copied instead of recomputed, after checking its settings
        and (when recorded) its fp16 fingerprint against this run's initial weights."""
        a = self.args
        if not a.a0_probe or step != 0 or trainer.state["step"] != 0:
            return None
        with open(a.a0_probe) as f:
            res = json.load(f)
        meta = res.get("meta") or {}
        want = self.probe_settings(trainer)
        bad = {k: (meta.get(k), want[k]) for k in A0_PROBE_META_KEYS if meta.get(k) != want[k] and not (isinstance(want[k], float) and meta.get(k) is not None and abs(float(meta[k]) - want[k]) < 1e-12)}
        if bad:
            raise RuntimeError(f"--a0-probe {a.a0_probe}: settings differ from this run's probe (file vs run): {bad}")
        if drafter_io.fingerprint(trainer.model) != trainer.init_fingerprint:
            raise RuntimeError("--a0-probe: the weights are no longer the initial checkpoint")
        fp_dtype = meta.get("fingerprint_dtype") or meta.get("dtype")  # probe.py run: the loaded dtype; train.py's hook: float32
        if meta.get("fingerprint") and fp_dtype:
            fp = drafter_io.fingerprint(trainer.model, dtype=getattr(torch, str(fp_dtype).split(".")[-1]))
            if fp != meta["fingerprint"]:
                raise RuntimeError(f"--a0-probe: the file's fingerprint {str(meta['fingerprint'])[:12]} is not this run's initial checkpoint ({fp[:12]})")
        res["meta"] = dict(meta, label=f"{a.arm}@0", arm=a.arm, step=0, trial=a.trial, copied_from=os.path.abspath(a.a0_probe),
                           a0_label=meta.get("label"))
        with open(out_path, "w") as f:
            json.dump(res, f, indent=1)
        s = res["summary"]
        trainer.log(f"[probe] step 0 copied from --a0-probe {a.a0_probe} ({s['n_sequences']} sequences, {s['n_roots']} roots: "
                    f"A_det {s['A_det']:.4f} J_beta {s['J_beta']:.4f} A_tilde {s['A_tilde']:.4f}) -> {out_path}")
        return {"step": 0, "summary": s, "path": out_path, "copied_from": a.a0_probe}

    def probe(self, trainer, step: int) -> Optional[dict]:
        from vispec.drafter_rl import probe as probe_mod

        a = self.args
        if not a.probe_manifest:
            trainer.log("[probe] no --probe-manifest: probe hook skipped")
            return None
        ids = probe_mod.manifest_ids(a.probe_manifest)
        out_path = os.path.join(a.out, "probe", f"step_{step}.json")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        copied = self.copy_a0_probe(trainer, step, out_path)
        if copied is not None:
            return copied
        t0 = time.time()
        drafter, head = trainer.eval_copy()
        try:
            samples = probe_mod.load_samples(a.features, ids, device=str(trainer.device))
            # P_s of the probe: tree.sample_roots at (root seed = --seed, epoch 0) over at most --probe-max-roots roots
            # (64, fixed across checkpoints and arms; independent of --max-roots, the training memory fallback)
            res = probe_mod.run_probe(drafter, head.weight.detach(), samples, D=trainer.D, T=trainer.T, beta=float(a.beta), n_trees=int(a.probe_trees),
                                      seed=PROBE_SEED, root_seed=int(a.seed), epoch=0, max_roots=int(a.probe_max_roots), log=None,
                                      meta={"label": f"{a.arm}@{step}", "arm": a.arm, "step": int(step), "fingerprint": drafter_io.fingerprint(trainer.model),
                                            "fingerprint_dtype": "float32", "trial": a.trial})
        finally:
            del drafter, head
            trainer.free_eval()
        with open(out_path, "w") as f:
            json.dump(res, f, indent=1)
        s = res["summary"]
        trainer.log(f"[probe] step {step}: {s['n_sequences']} sequences, {s['n_roots']} roots: A_det {s['A_det']:.4f} J_beta {s['J_beta']:.4f} "
                    f"A_tilde {s['A_tilde']:.4f} ({time.time() - t0:.1f}s) -> {out_path}")
        return {"step": int(step), "summary": s, "path": out_path}


# --------------------------------------------------------------------------- trainer
class Trainer:
    def __init__(self, args, hooks: Optional[Hooks] = None, log=None):
        self.args = args
        self.hooks = hooks if hooks is not None else DefaultHooks(args)
        self.out = args.out
        os.makedirs(self.out, exist_ok=True)
        self._log_file = open(os.path.join(self.out, "run.log"), "a")
        self._log_fn = log
        spec = ARMS[args.arm]
        self.kind, self.D, self.T = spec["kind"], int(spec["D"]), int(spec["T"])
        self.device = torch.device(args.device)
        self.cuda = self.device.type == "cuda"
        if self.cuda:
            from vispec.drafter_rl.replay import assert_gpu_free

            assert_gpu_free(self.device)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        cd = args.compute_dtype
        self.compute_dtype = (torch.bfloat16 if self.cuda else torch.float32) if cd == "auto" else getattr(torch, cd)
        # bf16 autocast on CUDA (registered); --compute-dtype bfloat16 on the CPU enables CPU autocast for smoke tests
        self.autocast_enabled = self.compute_dtype == torch.bfloat16 and not args.no_autocast
        self.eval_dtype = getattr(torch, args.eval_dtype)
        self.seed = int(args.seed)
        self.accum = int(args.accum)
        self.lam = float(args.lam) if args.lam is not None else 0.0
        self.beta = float(args.beta)
        if self.kind != "s2" and args.lam is None:
            raise SystemExit(f"--lam is required for arm {args.arm}")
        self.weights = objectives.step_weights(float(args.w_decay_j), int(args.unroll_steps))
        self.total_steps = int(args.steps)
        self.warmup = int(args.warmup)
        self.v_steps = parse_steps(args.v_steps)
        self.probe_steps = parse_steps(args.probe_steps)
        self.save_steps = parse_steps(args.save_steps)
        self.top_k = 8
        # ---- model, head
        t0 = time.time()
        self.model, self.config_raw = drafter_io.load_drafter(args.checkpoint, total_token=self.T, depth=self.D, top_k=self.top_k, num_q=2,
                                                              device=str(self.device), dtype=torch.float32)
        self.model.eval()  # no dropout / training-mode branches in the drafter; grads are enabled explicitly
        self.head = drafter_io.load_frozen_head(args.base_model_path, device=str(self.device))
        self.W32 = self.head.weight.detach()
        self.Wc = self.W32.to(self.compute_dtype) if self.compute_dtype != torch.float32 else self.W32
        self.embed_weight = self.model.embed_tokens.weight.detach()
        self.params = [p for _, p in self.model.named_parameters() if p.requires_grad]
        self.n_trainable = sum(p.numel() for p in self.params)
        self.frozen_ref = drafter_io.frozen_checksums(self.model, self.head)
        self.init_fingerprint = drafter_io.fingerprint(self.model)
        self.log(f"[init] arm {args.arm} ({self.kind}, {self.D}x{self.T}) checkpoint {args.checkpoint} fingerprint {self.init_fingerprint[:16]} "
                 f"({self.n_trainable:,} trainable of {sum(p.numel() for p in self.model.parameters()):,}; head {tuple(self.W32.shape)}; {time.time() - t0:.1f}s)")
        # ---- data
        samples = read_manifest(args.manifest)
        self.train_ids = select_train_ids(samples, bool(args.screening))
        if args.limit_train:
            self.train_ids = self.train_ids[: int(args.limit_train)]
        index = read_feature_index(args.features)
        missing = [s for s in self.train_ids if s not in index]
        if missing:
            raise SystemExit(f"{len(missing)} Train ids have no features in {args.features}, e.g. {missing[:3]}")
        self.n_train = len(self.train_ids)
        self.dataset = FeatureDataset(args.features, [index[s]["file"] for s in self.train_ids], self.train_ids)
        self.log(f"[data] {self.n_train} Train sequences ({'half-Train, ' if args.screening else ''}{len(samples)} in the manifest); "
                 f"{self.total_steps} steps x {self.accum} = {self.total_steps * self.accum} sequence passes = {self.total_steps * self.accum / max(self.n_train, 1):.2f} epochs")
        # ---- optimizer and state
        self.state = {"step": 0, "micro": 0, "attempt": 1, "lr_peak": float(args.lr), "rescued": False, "rescue_log": [],
                      "adv100": [0, 0], "advantage_share_first_100": None, "seconds": 0.0, "data_wait": 0.0, "v_scores": {}, "probe": {}}
        self.optimizer = self._make_optimizer(self.state["lr_peak"])
        self.history: List[dict] = []
        self._perm_cache: Dict[int, np.ndarray] = {}
        self._loader = None
        self._iter = None
        self._eval_cache = None
        if not args.no_resume and os.path.isfile(os.path.join(self.out, "ckpt", "last", "train_state.pt")):
            self.load_last()
        self.log(self.run_line())

    # ---- small utilities
    def log(self, msg: str):
        line = f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {msg}"
        print(line, flush=True)
        self._log_file.write(line + "\n")
        self._log_file.flush()
        if self._log_fn is not None:
            self._log_fn(msg)

    def _make_optimizer(self, lr_peak: float):
        kw = dict(lr=float(lr_peak), betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01)
        if self.cuda:
            kw["fused"] = True
        return torch.optim.AdamW(self.params, **kw)

    def autocast(self):
        if self.autocast_enabled:
            return torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def precision_line(self) -> str:
        if self.cuda:
            return f"bf16-autocast={'on' if self.autocast_enabled else 'off'} compute={str(self.compute_dtype).split('.')[-1]} tf32=on fused_adamw=on master=fp32"
        return f"CPU bf16-autocast={'on' if self.autocast_enabled else 'off'} compute={str(self.compute_dtype).split('.')[-1]} fused_adamw=off master=fp32"

    def run_line(self) -> str:
        st = self.state
        n = max(st["step"], 1)
        wait = st["data_wait"] / st["seconds"] if st["seconds"] > 0 else 0.0
        dev = f"{self.device} ({torch.cuda.get_device_name(self.device)})" if self.cuda else str(self.device)
        mem = f" peak_mem={torch.cuda.max_memory_allocated(self.device) / 2**30:.1f}GB" if self.cuda else ""
        return (f"[run] device={dev} per_device_batch=1 effective_batch={self.accum} precision=[{self.precision_line()}] "
                f"s/step={st['seconds'] / n:.2f} data_wait_share={wait:.3f} ({'data loading' if wait > 0.2 else 'compute'} is the bottleneck){mem} "
                f"step={st['step']}/{self.total_steps} lr_peak={st['lr_peak']:g} attempt={st['attempt']}")

    def epoch_of(self, micro: int) -> int:
        return int(micro) // self.n_train

    def dataset_index(self, micro: int) -> int:
        e, pos = self.epoch_of(micro), int(micro) % self.n_train
        if e not in self._perm_cache:
            self._perm_cache[e] = epoch_permutation(self.n_train, self.seed, e)
        return int(self._perm_cache[e][pos])

    def _make_loader(self, start_micro: int):
        end = self.total_steps * self.accum
        order = [self.dataset_index(m) for m in range(int(start_micro), end)]
        workers = int(self.args.workers) if self.cuda else int(self.args.workers_cpu)
        kw = dict(batch_size=None, sampler=order, num_workers=workers, pin_memory=self.cuda)
        if workers > 0:
            kw.update(prefetch_factor=int(self.args.prefetch), persistent_workers=True)
        self._loader = torch.utils.data.DataLoader(self.dataset, **kw)
        self._iter = iter(self._loader)

    def next_item(self):
        if self._iter is None:
            self._make_loader(self.state["micro"])
        return next(self._iter)

    def tree_seed(self, step: int, micro: int) -> int:
        return tree.hash64(f"train|{self.seed}|{self.state['attempt']}|{int(step)}|{int(micro)}") & ((1 << 62) - 1)

    # ---- the loss of one sequence (backward included)
    def sequence_loss(self, sample: FeatureSample, sample_id: str, epoch: int, step: int, micro: int, ratio_step: bool, g_s2_acc=None) -> dict:
        a = self.args
        model = self.model
        h, emb, mask = sample.pair_frame(self.embed_weight, dtype=torch.float32, device=self.device)
        full_h = sample.full_h(dtype=torch.float32, device=self.device)
        ids = sample.ids.long().to(self.device)
        with self.autocast():
            prefix = unroll.prefix_pass(model, h, emb, mask if bool(mask.any()) else None)
            un = unroll.ttt_unroll(model, prefix, emb, int(sample.n), int(a.unroll_steps) - 1)
            l_s2, s2_info = objectives.s2_loss(un, full_h, self.W32, self.weights, student_W=self.Wc, compute_dtype=self.compute_dtype, chunk=int(a.chunk))
            term, info = None, {}
            if self.kind != "s2":
                roots = objectives.sequence_roots(sample, sample_id, self.seed, epoch, int(a.max_roots))
                if roots:
                    kw = dict(top_k=self.top_k, chunk=int(a.chunk), entry_chunk=int(a.entry_chunk), compute_dtype=self.compute_dtype,
                              construct_fp32=bool(a.construct_fp32), checkpoint_levels=not a.no_checkpoint_levels)
                    # the G0.13 fallback builds on fp32 head logits: hand the fp32 head weight to the construction (tree.py
                    # casts it to the compute dtype for the gradient recompute, so the bf16 path is unchanged); without
                    # the fallback the bf16 copy saves the cast
                    W_tree = self.W32 if a.construct_fp32 else self.Wc
                    if self.kind == "soft":
                        term, info = objectives.soft_tree_term(model, prefix, un, W_tree, ids, roots, self.D, self.T, self.beta, **kw)
                    else:
                        term, info = objectives.tree_pg_term(model, prefix, W_tree, ids, roots, self.D, self.T, self.beta, K=int(a.K), n_cuts=int(a.n_cuts),
                                                             seed=self.tree_seed(step, micro), **kw)
                else:
                    info = {"n_roots": 0}
        scale = 1.0 / self.accum
        loss_val = float(l_s2.detach()) - (self.lam * float(term.detach()) if term is not None else 0.0)
        if ratio_step and term is not None and g_s2_acc is not None:
            before = [p.grad.detach().clone() if p.grad is not None else None for p in self.params]
            (l_s2 * scale).backward(retain_graph=True)
            for k, p in enumerate(self.params):
                if p.grad is not None:
                    g_s2_acc[k] += p.grad.detach() - (before[k] if before[k] is not None else 0.0)
            del before
            (-(self.lam * term) * scale).backward()
        else:
            loss = l_s2 if term is None else l_s2 - self.lam * term
            if loss.requires_grad:
                (loss * scale).backward()
        clear_module_state(model)
        out = {"sample_id": sample_id, "loss": loss_val, "l_s2": float(l_s2.detach()), "term": (float(term.detach()) if term is not None else None),
               "rows": int(sum(s2_info.get("rows", []))), "m": int(sample.m), "n": int(sample.n), "n_roots": int(info.get("n_roots", 0))}
        for key in ("A_det", "A_tilde", "A_sampled", "exploration_cost", "advantage_share", "roots_with_advantage", "stop_causes"):
            if key in info:
                out[key] = info[key]
        del prefix, un, l_s2, term, full_h, h, emb
        return out

    # ---- one optimizer step
    def train_step(self) -> dict:
        st = self.state
        step = st["step"]
        a = self.args
        lr = lr_at(step, st["lr_peak"], self.warmup, self.total_steps)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        ratio_step = self.kind != "s2" and int(a.ratio_every) > 0 and (step % int(a.ratio_every) == 0)
        g_s2_acc = [torch.zeros_like(p) for p in self.params] if ratio_step else None
        self.optimizer.zero_grad(set_to_none=True)
        t_step = time.time()
        wait = 0.0
        seq_stats = []
        for i in range(self.accum):
            t0 = time.time()
            item = self.next_item()
            wait += time.time() - t0
            micro = st["micro"]
            expected = self.dataset_index(micro)
            if int(item["index"]) != expected:
                raise RuntimeError(f"data order mismatch at micro-step {micro}: got {item['index']}, expected {expected}")
            sample = to_sample(item, self.device)
            res = self.sequence_loss(sample, item["sample_id"], self.epoch_of(micro), step, micro, ratio_step, g_s2_acc)
            seq_stats.append(res)
            st["micro"] = micro + 1
        # gradient norms, clipping, update
        with torch.no_grad():
            gnorm = math.sqrt(sum(float(p.grad.detach().float().norm() ** 2) for p in self.params if p.grad is not None))
            ratio = None
            if ratio_step:
                n_s2 = math.sqrt(sum(float(g.float().norm() ** 2) for g in g_s2_acc))
                n_term = math.sqrt(sum(float((p.grad.detach() - g).float().norm() ** 2) for p, g in zip(self.params, g_s2_acc) if p.grad is not None))
                ratio = {"term_over_s2": (n_term / n_s2 if n_s2 > 0 else None), "norm_s2": n_s2, "norm_lambda_term": n_term}
                del g_s2_acc
        finite = math.isfinite(gnorm) and all(math.isfinite(s["loss"]) for s in seq_stats)
        if finite:
            torch.nn.utils.clip_grad_value_(self.params, float(a.grad_clip))
            with torch.no_grad():
                gnorm_clipped = math.sqrt(sum(float(p.grad.detach().float().norm() ** 2) for p in self.params if p.grad is not None))
            self.optimizer.step()
        else:
            gnorm_clipped = float("nan")
        self.optimizer.zero_grad(set_to_none=True)
        if self.cuda:
            torch.cuda.synchronize(self.device)
        seconds = time.time() - t_step
        st["step"] = step + 1
        st["seconds"] += seconds
        st["data_wait"] += wait
        row = {"step": step + 1, "lr": lr, "loss": float(np.mean([s["loss"] for s in seq_stats])), "l_s2": float(np.mean([s["l_s2"] for s in seq_stats])),
               "grad_norm": gnorm, "grad_norm_clipped": gnorm_clipped, "seconds": round(seconds, 3), "data_wait": round(wait, 3),
               "rows": int(sum(s["rows"] for s in seq_stats)), "finite": bool(finite), "epoch": self.epoch_of(st["micro"] - 1), "attempt": st["attempt"]}
        terms = [s["term"] for s in seq_stats if s["term"] is not None]
        if terms:
            row["term"] = float(np.mean(terms))
            n_roots = sum(s["n_roots"] for s in seq_stats)
            row["n_roots"] = int(n_roots)
            for key in ("A_det", "A_tilde", "A_sampled"):
                vals = [(s[key], s["n_roots"]) for s in seq_stats if key in s and s["n_roots"] > 0]
                if vals:
                    row[key] = float(sum(v * n for v, n in vals) / sum(n for _, n in vals))
            if self.kind == "pg":
                with_adv = sum(s.get("roots_with_advantage", 0) for s in seq_stats)
                row["advantage_share"] = (with_adv / n_roots) if n_roots else None
                row["exploration_cost"] = (1.0 - row["A_sampled"] / row["A_det"]) if row.get("A_det") else None
                if step < 100:
                    st["adv100"][0] += int(with_adv)
                    st["adv100"][1] += int(n_roots)
                    if step + 1 == 100 or step + 1 == self.total_steps:
                        st["advantage_share_first_100"] = (st["adv100"][0] / st["adv100"][1]) if st["adv100"][1] else None
                        row["advantage_share_first_100"] = st["advantage_share_first_100"]
        if ratio is not None:
            row["ratio"] = ratio
        self.history.append(row)
        with open(os.path.join(self.out, "train_log.jsonl"), "a") as f:
            f.write(json.dumps(row) + "\n")
        return row

    # ---- saving, resume, rescue
    def save(self, tag: str) -> str:
        drafter_io.assert_frozen_unchanged(self.model, self.frozen_ref, self.head)
        d = os.path.join(self.out, "ckpt", tag)
        os.makedirs(d, exist_ok=True)
        info = drafter_io.save_drafter(self.model, d, self.config_raw, overwrite=True)
        back = drafter_io.checkpoint_fingerprint(d)
        live = drafter_io.fingerprint(self.model)
        if back != live or info["fingerprint"] != live:
            raise RuntimeError(f"{d}: fingerprint after the strict reload ({back[:16]}) differs from the live model ({live[:16]})")
        state = dict(self.state, history_tail=self.history[-5:], fingerprint=live, args=vars(self.args), arm=self.args.arm,
                     rng={"torch": torch.get_rng_state(), "numpy": np.random.get_state()})
        torch.save({"state": state, "optimizer": self.optimizer.state_dict()}, os.path.join(d, "train_state.pt.tmp"))
        os.replace(os.path.join(d, "train_state.pt.tmp"), os.path.join(d, "train_state.pt"))
        with open(os.path.join(d, "state.json"), "w") as f:
            json.dump({k: v for k, v in state.items() if k not in ("rng",)}, f, indent=1, default=str)
        return d

    def load_last(self):
        d = os.path.join(self.out, "ckpt", "last")
        sd = drafter_io.read_state_dict(os.path.join(d, "model.safetensors"))
        drafter_io.load_state_dict_strict(self.model, sd)
        blob = torch.load(os.path.join(d, "train_state.pt"), map_location="cpu", weights_only=False)
        st = blob["state"]
        for k in ("step", "micro", "attempt", "lr_peak", "rescued", "rescue_log", "adv100", "advantage_share_first_100", "seconds", "data_wait", "v_scores", "probe"):
            if k in st:
                self.state[k] = st[k]
        if st.get("arm") != self.args.arm:
            raise RuntimeError(f"{d} holds a checkpoint of arm {st.get('arm')}, this run is {self.args.arm}")
        self.optimizer = self._make_optimizer(self.state["lr_peak"])
        self.optimizer.load_state_dict(blob["optimizer"])
        drafter_io.assert_frozen_unchanged(self.model, self.frozen_ref, self.head)
        self._iter = None
        self.log(f"[resume] from {d}: step {self.state['step']}, micro {self.state['micro']}, attempt {self.state['attempt']}, lr_peak {self.state['lr_peak']:g}, "
                 f"fingerprint {drafter_io.fingerprint(self.model)[:16]}")

    def rescue(self, reason: str):
        st = self.state
        if st["attempt"] >= 2:
            raise RuntimeError(f"divergence after the rescue restart ({reason}); the run is abandoned")
        self.log(f"[rescue] {reason}: restarting once from the initial checkpoint at half the peak LR ({st['lr_peak']:g} -> {st['lr_peak'] / 2:g})")
        ck = os.path.join(self.out, "ckpt")
        if os.path.isdir(ck):
            shutil.move(ck, os.path.join(self.out, "attempt1_diverged_ckpt"))
        for name in ("train_log.jsonl",):
            p = os.path.join(self.out, name)
            if os.path.isfile(p):
                os.replace(p, os.path.join(self.out, "attempt1_diverged_" + name))
        model, _ = drafter_io.load_drafter(self.args.checkpoint, total_token=self.T, depth=self.D, top_k=self.top_k, num_q=2, device="cpu", dtype=torch.float32)
        drafter_io.load_state_dict_strict(self.model, model.state_dict())
        del model
        st["rescue_log"].append({"step": st["step"], "reason": reason, "lr_peak_before": st["lr_peak"], "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        st.update({"step": 0, "micro": 0, "attempt": 2, "lr_peak": st["lr_peak"] / 2, "rescued": True, "adv100": [0, 0], "advantage_share_first_100": None,
                   "seconds": 0.0, "data_wait": 0.0, "v_scores": {}, "probe": {}})
        self.optimizer = self._make_optimizer(st["lr_peak"])
        self.history = []
        self._perm_cache = {}
        self._iter = None

    # ---- evaluation copies for the hooks
    def eval_copy(self, initial: bool = False):
        """(drafter in the eval dtype, head nn.Linear in that dtype) on the device; ``initial`` loads the
        initial checkpoint instead of the current weights."""
        self.optimizer.zero_grad(set_to_none=True)
        if initial:
            m, _ = drafter_io.load_drafter(self.args.checkpoint, total_token=self.T, depth=self.D, top_k=self.top_k, num_q=2, device=str(self.device), dtype=self.eval_dtype)
        else:
            m = copy.deepcopy(self.model).to(self.eval_dtype)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        head = nn.Linear(self.W32.shape[1], self.W32.shape[0], bias=False)
        head.weight = nn.Parameter(self.W32.to(self.eval_dtype).clone(), requires_grad=False)
        head.to(self.device).eval()
        return m, head

    def free_eval(self):
        if self.cuda:
            torch.cuda.empty_cache()

    # ---- hooks and the loop
    def run_hooks(self, step: int):
        st = self.state
        if step in self.probe_steps and str(step) not in st["probe"]:
            res = self.hooks.probe(self, step)
            st["probe"][str(step)] = res.get("summary") if isinstance(res, dict) else res
        if step in self.v_steps and str(step) not in st["v_scores"]:
            res = self.hooks.v_replay(self, step)
            st["v_scores"][str(step)] = (res.get("v_score") if isinstance(res, dict) else None)
            score = None
            if isinstance(res, dict) and isinstance(res.get("v_score"), dict):
                score = res["v_score"].get("3x30")
            elif isinstance(res, dict) and isinstance(res.get("v_score"), (int, float)):
                score = res["v_score"]
            if score is not None and score < RESCUE_VSCORE:
                self.rescue(f"V-score {score:.4f} < {RESCUE_VSCORE} at step {step}")
                return False
        return True

    def run(self) -> dict:
        a = self.args
        st = self.state
        t_run = time.time()
        if st["step"] == 0 and not self.run_hooks(0):
            pass
        while st["step"] < self.total_steps:
            row = self.train_step()
            step = st["step"]
            if not row["finite"]:
                self.rescue(f"non-finite loss / gradient at step {step}")
                continue
            if step % int(a.log_every) == 0 or step == self.total_steps or step == 1:
                extra = ""
                if "term" in row:
                    extra = f" term {row['term']:+.4f} roots {row.get('n_roots')}"
                    if "A_det" in row:
                        extra += f" A_det {row['A_det']:.3f}"
                    if "A_tilde" in row:
                        extra += f" A~ {row['A_tilde']:.3f}"
                    if "A_sampled" in row:
                        extra += f" A_sampled {row['A_sampled']:.3f} adv_share {row.get('advantage_share')} expl_cost {row.get('exploration_cost')}"
                if "ratio" in row:
                    extra += f" ratio ||lam grad term||/||grad L_S2|| = {row['ratio']['term_over_s2']}"
                self.log(f"[step {step}/{self.total_steps}] loss {row['loss']:.4f} L_S2 {row['l_s2']:.4f} lr {row['lr']:.2e} gnorm {row['grad_norm']:.3f} "
                         f"({row['seconds']:.2f}s, data wait {row['data_wait']:.2f}s){extra}")
                if "advantage_share_first_100" in row:
                    self.log(f"[r2] advantage share over the first 100 steps: {row['advantage_share_first_100']}")
            if step % int(a.log_every) == 0:
                self.log(self.run_line())
            if not self.run_hooks(step):
                continue
            if step in self.save_steps or step == self.total_steps:
                self.save(f"step_{step}")
            if step % int(a.last_every) == 0 or step == self.total_steps or step in self.save_steps or step in self.v_steps or step in self.probe_steps \
                    or (a.stop_at_step and step >= int(a.stop_at_step)):
                self.save("last")
            if a.stop_at_step and step >= int(a.stop_at_step) and step < self.total_steps:
                self.log(f"[stop] --stop-at-step {a.stop_at_step}: the run can be resumed from ckpt/last")
                return {"stopped_at": step}
        final = os.path.join(self.out, "ckpt", "final")
        if not os.path.isdir(final):
            self.save("final")
        summary = {
            "arm": a.arm, "kind": self.kind, "budget": f"{self.D}x{self.T}", "trial": a.trial, "seed": self.seed, "steps": self.total_steps, "warmup": self.warmup,
            "lr": float(a.lr), "lr_peak_final": st["lr_peak"], "lam": a.lam, "beta": self.beta, "w_decay_j": float(a.w_decay_j), "weights": self.weights,
            "K": int(a.K), "n_cuts": int(a.n_cuts), "max_roots": int(a.max_roots), "screening": bool(a.screening), "n_train": self.n_train,
            "attempt": st["attempt"], "rescued": st["rescued"], "rescue_log": st["rescue_log"], "advantage_share_first_100": st["advantage_share_first_100"],
            "v_scores": st["v_scores"], "probe": st["probe"], "init_fingerprint": self.init_fingerprint, "final_fingerprint": drafter_io.fingerprint(self.model),
            "frozen_checksums": self.frozen_ref, "device": str(self.device), "precision": self.precision_line(), "per_device_batch": 1, "effective_batch": self.accum,
            "seconds_per_step": st["seconds"] / max(st["step"], 1), "data_wait_share": (st["data_wait"] / st["seconds"] if st["seconds"] > 0 else None),
            "wall_seconds": round(time.time() - t_run, 1), "run_line": self.run_line(), "losses_tail": [r["loss"] for r in self.history[-10:]],
            "seed_variance": "not estimated (one training seed per arm)",
        }
        with open(os.path.join(self.out, "summary.json"), "w") as f:
            json.dump(summary, f, indent=1, default=str)
        self.log(self.run_line())
        self.log(f"[done] {a.arm}: {st['step']} steps, final fingerprint {summary['final_fingerprint'][:16]}, V-scores {st['v_scores']}")
        return summary


# --------------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--arm", required=True, choices=sorted(ARMS))
    p.add_argument("--lr", type=float, required=True, help="peak learning rate")
    p.add_argument("--lam", type=float, default=None, help="lambda of the tree term (S4, R2, S4d, R2d)")
    p.add_argument("--beta", type=float, default=0.5)
    p.add_argument("--w-decay-j", type=float, default=0.8, help="w_j = (w-decay-j)^j: 0.8 registered, 1.0 uniform")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=None, help="default 2000 (500 with --screening)")
    p.add_argument("--warmup", type=int, default=None, help="default 100 (25 with --screening)")
    p.add_argument("--screening", action="store_true", help="half-Train, 500 steps, warmup 25, V at 500")
    p.add_argument("--trial", default="", help="label of the screening trial (stored in the summary)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", required=True)
    p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT, help="initial drafter (dir or Hub id)")
    p.add_argument("--base-model-path", default=DEFAULT_BASE, help="frozen lm_head source")
    p.add_argument("--features", required=True, help="Train features dir (index.jsonl)")
    p.add_argument("--manifest", required=True, help="Train manifest (sample_id, task per sample)")
    p.add_argument("--v-features", default=None)
    p.add_argument("--v-manifest", default=None)
    p.add_argument("--probe-manifest", default=None, help="probe ids (their features come from --features)")
    p.add_argument("--a0-v-replay", default=None, help="A0's batched V replay dir (V-score reference); else the initial checkpoint is replayed into <out>/v_a0 (warned)")
    p.add_argument("--a0-probe", default=None, help="A0's probe json (probe.py run, stage 1): copied as the step-0 probe instead of recomputing it")
    p.add_argument("--v-steps", default=None)
    p.add_argument("--probe-steps", default=None, help="default 0,1000,2000 for S2 / S4 / R2 main runs, none for S4d / R2d and screening")
    p.add_argument("--save-steps", default=None, help="extra checkpoints; the final step and ckpt/last are always written (default none)")
    p.add_argument("--v-dmax", type=int, default=None, help="default 8 (3 with --screening)")
    p.add_argument("--v-max-new-tokens", type=int, default=V_MAX_NEW_TOKENS, help="rollout cap of the V replay (512 as registered)")
    p.add_argument("--eos-id", type=int, default=2)
    p.add_argument("--eval-dtype", default="float16", help="replay / probe dtype (as deployed)")
    p.add_argument("--probe-trees", type=int, default=PROBE_TREES)
    p.add_argument("--accum", type=int, default=6)
    p.add_argument("--unroll-steps", type=int, default=objectives.S2_STEPS, help="TTT steps f^0..f^{J-1} in L_S2")
    p.add_argument("--max-roots", type=int, default=64, help="training roots per sequence (32 under the memory fallback of v3 section 4.2)")
    p.add_argument("--probe-max-roots", type=int, default=PROBE_MAX_ROOTS, help="probe roots per sequence: 64, fixed for every arm (not the memory fallback)")
    p.add_argument("--K", type=int, default=8)
    p.add_argument("--n-cuts", type=int, default=32)
    p.add_argument("--chunk", type=int, default=1024)
    p.add_argument("--entry-chunk", type=int, default=128)
    p.add_argument("--construct-fp32", action="store_true", help="G0.13 fallback: fp32/TF32 tree construction")
    p.add_argument("--no-checkpoint-levels", action="store_true")
    p.add_argument("--compute-dtype", default="auto", help="auto (bf16 on CUDA, fp32 on CPU) | bfloat16 | float32")
    p.add_argument("--no-autocast", action="store_true")
    p.add_argument("--grad-clip", type=float, default=0.5)
    p.add_argument("--ratio-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--last-every", type=int, default=100)
    p.add_argument("--workers", type=int, default=2, help="DataLoader workers on CUDA")
    p.add_argument("--workers-cpu", type=int, default=0, help="DataLoader workers on the CPU")
    p.add_argument("--prefetch", type=int, default=2)
    p.add_argument("--limit-train", type=int, default=None)
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--stop-at-step", type=int, default=None, help="save ckpt/last and exit after this step (preemption test)")
    return p


def finalize_args(args):
    mode = DEFAULTS["screening" if args.screening else "main"]
    if args.steps is None:
        args.steps = mode["steps"]
    if args.warmup is None:
        args.warmup = mode["warmup"]
    if args.v_steps is None:
        args.v_steps = mode["v_steps"] if args.steps == mode["steps"] else str(args.steps)
    if args.probe_steps is None:
        args.probe_steps = mode["probe_steps"] if (args.steps == mode["steps"] and args.arm in PROBE_ARMS) else ""
    if args.save_steps is None:
        args.save_steps = mode["save_steps"] if args.steps == mode["steps"] else str(args.steps)
    if args.v_dmax is None:
        args.v_dmax = mode["v_dmax"]
    return args


def main(argv=None) -> int:
    args = finalize_args(build_parser().parse_args(argv))
    trainer = Trainer(args)
    trainer.run()
    return 0


if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(main())
