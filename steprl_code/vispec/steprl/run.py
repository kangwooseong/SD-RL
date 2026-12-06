"""Run methods on a question set and write one JSON line per (question, method).

  python -m vispec.steprl.run --small Qwen/Qwen2.5-VL-3B-Instruct --large Qwen/Qwen2.5-VL-7B-Instruct \
      --datasets chartqa --split val --num 300 --methods s_only,l_only,accept_all --out out/gate1

Methods: s_only, l_only (one generate call each) and the step-wise methods listed in
deciders.py. Every question runs all methods back to back in a shuffled order, so slow
drift of the machine hits all methods alike. An interrupted run continues where it
stopped (same --out).

--counterfactual (gate 3) runs score_all and l_only, and for every question that S got
wrong and L got right it replaces S's step k by L's step (k = 0, 1, ...) until the answer
becomes correct.
"""

import argparse
import json
import os
import random
import sys

import torch

from .data import load_items
from .deciders import make_decider
from .models import StepModel
from .runner import EpisodeCfg, run_episode, run_single


def add_model_args(p):
    p.add_argument("--small", default="Qwen/Qwen2.5-VL-3B-Instruct")
    p.add_argument("--large", default="Qwen/Qwen2.5-VL-7B-Instruct")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--large-device", default=None, help="default: same GPU as the small model")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--max-pixels", type=int, default=1280 * 28 * 28)
    p.add_argument("--max-steps", type=int, default=12)
    p.add_argument("--max-step-tokens", type=int, default=96)
    p.add_argument("--max-total-tokens", type=int, default=512)
    p.add_argument("--tau", type=float, default=7.0, help="threshold used by CHECK in policy / clf")


def load_models(args):
    S = StepModel(args.small, args.device, "S", args.dtype, args.max_pixels)
    L = StepModel(args.large, args.large_device or args.device, "L", args.dtype, args.max_pixels)
    return S, L


def episode_cfg(args):
    return EpisodeCfg(args.max_steps, args.max_step_tokens, args.max_total_tokens, args.tau)


def run_method(spec, S, L, item, cfg, deciders):
    if spec == "s_only":
        return run_single(S, item, cfg, spec)
    if spec == "l_only":
        return run_single(L, item, cfg, spec)
    if spec not in deciders:
        deciders[spec] = make_decider(spec, cfg.tau)
    rec = run_episode(S, L, item, deciders[spec], cfg)
    rec["method"] = spec
    return rec


def main():
    p = argparse.ArgumentParser()
    add_model_args(p)
    p.add_argument("--datasets", default="chartqa")
    p.add_argument("--split", default="val", choices=["train", "val", "test"])
    p.add_argument("--num", type=int, default=300, help="questions per dataset")
    p.add_argument("--methods", default="s_only,l_only,accept_all")
    p.add_argument("--counterfactual", action="store_true")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "records.jsonl")
    done = {}
    if os.path.exists(path):
        for line in open(path):
            if line.strip():
                r = json.loads(line)
                done[(r["id"], r["method"])] = r
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump({**vars(args), "torch": torch.__version__, "argv": sys.argv}, f, indent=2)

    items = load_items(args.datasets, args.split, args.num, args.seed)
    S, L = load_models(args)
    cfg = episode_cfg(args)
    deciders = {}
    methods = ["score_all", "l_only"] if args.counterfactual else args.methods.split(",")

    # warm-up: the first calls on a GPU are slow and must not land in a measurement
    run_single(S, items[0], cfg, "warmup")
    run_single(L, items[0], cfg, "warmup")

    out = open(path, "a")

    def emit(rec):
        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        out.flush()
        done[(rec["id"], rec["method"])] = rec

    for n, item in enumerate(items):
        order = list(methods)
        random.Random(args.seed * 100003 + n).shuffle(order)
        for spec in order:
            if (item.id, spec) not in done:
                emit(run_method(spec, S, L, item, cfg, deciders))
        if args.counterfactual:
            s_rec, l_rec = done[(item.id, "score_all")], done[(item.id, "l_only")]
            if not s_rec["correct"] and l_rec["correct"]:
                for k in range(len(s_rec["steps"])):
                    spec = f"cf:{k}"
                    if (item.id, spec) not in done:
                        emit(run_method(spec, S, L, item, cfg, deciders))
                    if done[(item.id, spec)]["correct"]:
                        break
        if (n + 1) % 20 == 0:
            print(f"{n + 1}/{len(items)} questions", flush=True)
    out.close()
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
