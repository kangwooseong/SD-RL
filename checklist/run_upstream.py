"""Run an upstream ViSpec benchmark script unchanged on the prepared local prompts.

README.md "실험 시작 전 체크리스트" steps 0-3 use
vispec/evaluation/gen_{spec,baseline}_answer_<dataset>.py. Those scripts download whole
datasets inside load_data(). Here only load_data() is replaced: it returns the prepared
prompts of vispec_data/bench_data (same samples, same order, same decoded images as the
upstream loader, see vispec/motivation/data.py). Model loading, prompt building,
generation, timing and the result file are the script's own code, taken from --code-root.
The same command line therefore runs the original import commit (exported with
`git archive`) and the current tree.

    python checklist/run_upstream.py --code-root . --dataset coco_caption --script spec \
        -- --base-model-path ... --spec-model-path ... --model-id test --bench-name out/ \
           --num-q 2 --top-k 8 --use-ours=True --depth 3 --total-token 30 --temperature 0

Arguments after `--` go to the upstream script. A run is complete when
<bench-name>/run_meta.json exists.
"""

import argparse
import importlib
import importlib.util
import json
import os
import platform
import socket
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN_ROOT = os.path.dirname(HERE)
MAIN_GUARD = '\nif __name__ == "__main__":'
MODULES = {"spec": "vispec.evaluation.gen_spec_answer_{}", "baseline": "vispec.evaluation.gen_baseline_answer_{}"}
MAX_USED_MB = 1500  # a timing run needs the whole GPU


class Rows(list):
    """The part of datasets.Dataset the upstream scripts use: len, [i], iteration, select."""

    def select(self, indices):
        return Rows(self[i] for i in indices)


def load_data_layer():
    """vispec/motivation/data.py of the current tree, loaded by path so that `vispec`
    itself is imported only from --code-root."""
    path = os.path.join(MAIN_ROOT, "vispec", "motivation", "data.py")
    spec = importlib.util.spec_from_file_location("_checklist_prompt_data", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def make_load_data(dataset, prompts, limit):
    """Replacement of the upstream load_data(args) with the upstream return type."""
    count = len(prompts) if not limit else min(int(limit), len(prompts))
    samples = prompts._samples[:count]

    if dataset == "coco_caption":

        def load_data(args):
            return Rows({"imgid": s["info"]["imgid"], "image": prompts.image(i)} for i, s in enumerate(samples))

    elif dataset == "textvqa":

        def load_data(args):
            return Rows(
                {"image": prompts.image(i), "question": s["question"], "qid": s["info"]["question_id"]}
                for i, s in enumerate(samples)
            )

    elif dataset == "sqa":

        def load_data(args):
            if args.shot_number != 0 or args.shot_qids is not None:
                raise ValueError("the prepared ScienceQA prompts are zero-shot (--shot_number=0)")
            problems = {
                s["sample_id"]: dict(s["problem"], caption="", image=prompts.image(i))
                for i, s in enumerate(samples)
            }
            return problems, [s["sample_id"] for s in samples], []

    else:
        raise ValueError(f"no load_data replacement for dataset '{dataset}'")
    return load_data


def gpu_state():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    free, total = torch.cuda.mem_get_info(0)
    return {"name": torch.cuda.get_device_name(0), "used_mb": (total - free) / 2**20, "total_mb": total / 2**20}


def env_info():
    import torch
    import transformers

    return {
        "host": socket.gethostname(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "vispec_rl_policy": os.environ.get("VISPEC_RL_POLICY"),
        "vispec_rl_profile": os.environ.get("VISPEC_RL_PROFILE"),
    }


def absolute_bench_dir(argv):
    """Make --bench-name absolute in place (the script runs with --code-root as cwd)."""
    for i, arg in enumerate(argv):
        if arg == "--bench-name":
            argv[i + 1] = os.path.abspath(argv[i + 1]) + os.sep
            return argv[i + 1]
        if arg.startswith("--bench-name="):
            path = os.path.abspath(arg.split("=", 1)[1]) + os.sep
            argv[i] = "--bench-name=" + path
            return path
    raise SystemExit("the upstream arguments must contain --bench-name")


def cap_baseline(module, max_steps):
    """Give baseline_forward a token cap.

    The upstream baseline decodes until EOS or 2048 steps (its `new_token > 1024` guard
    never fires because new_token is not incremented), while specgenerate stops after
    max_new_tokens=512. A prompt without EOS (25 of the 100 TextVQA prompts) would run the
    baseline past the 4096-position KV cache. max_steps=513 stops it where ViSpec stops.
    """
    original = module.baseline_forward

    def baseline_forward(*args, **kwargs):
        kwargs.setdefault("max_steps", max_steps)
        return original(*args, **kwargs)

    module.baseline_forward = baseline_forward


def run_main_block(module, argv):
    """Execute the `if __name__ == "__main__":` block of an imported upstream script."""
    with open(module.__file__) as f:
        source = f.read()
    start = source.index(MAIN_GUARD) + 1
    # keep the original line numbers in tracebacks
    block = "\n" * source.count("\n", 0, start) + source[start:]
    sys.argv = [module.__file__] + list(argv)
    namespace = module.__dict__
    namespace["__name__"] = "__main__"
    exec(compile(block, module.__file__, "exec"), namespace)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--code-root", required=True, help="tree whose vispec package is run")
    parser.add_argument("--code-label", default="", help="recorded in run_meta.json (e.g. the commit)")
    parser.add_argument("--data-root", default=os.path.join(MAIN_ROOT, "vispec_data", "bench_data"))
    parser.add_argument("--dataset", required=True, choices=["coco_caption", "sqa", "textvqa"])
    parser.add_argument("--script", required=True, choices=sorted(MODULES))
    parser.add_argument("--limit", type=int, default=0, help="first N prompts only (smoke test)")
    parser.add_argument("--allow-busy-gpu", action="store_true")
    parser.add_argument("--baseline-max-steps", type=int, default=0,
                        help="token cap of the Target-only decoding loop (0 = upstream: EOS or 2048)")
    parser.add_argument("upstream", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    upstream = args.upstream[1:] if args.upstream[:1] == ["--"] else args.upstream

    code_root = os.path.abspath(args.code_root)
    data_root = os.path.abspath(args.data_root)
    bench_dir = absolute_bench_dir(upstream)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible or "," in visible:
        raise SystemExit("set CUDA_VISIBLE_DEVICES to exactly one GPU")

    gpu = gpu_state()
    if gpu["used_mb"] > MAX_USED_MB and not args.allow_busy_gpu:
        raise SystemExit(f"GPU {visible} already has {gpu['used_mb']:.0f} MiB in use; refusing to time on it")

    data = load_data_layer()
    prompts = data.load_prompt_set(args.dataset, data_root)
    load_data = make_load_data(args.dataset, prompts, args.limit)

    # SpecModel.from_pretrained reads ./vispec/train/*.json relative to the working directory
    os.chdir(code_root)
    sys.path.insert(0, code_root)
    module = importlib.import_module(MODULES[args.script].format(args.dataset))
    if not os.path.abspath(module.__file__).startswith(code_root + os.sep):
        raise SystemExit(f"{module.__name__} was imported from {module.__file__}, not from {code_root}")
    module.load_data = load_data
    if args.script == "baseline" and args.baseline_max_steps > 0:
        cap_baseline(module, args.baseline_max_steps)

    started = time.time()
    run_main_block(module, upstream)
    meta = {
        "complete": True,
        "dataset": args.dataset,
        "script": args.script,
        "module_file": module.__file__,
        "code_root": code_root,
        "code_label": args.code_label,
        "num_prompts": len(prompts) if not args.limit else min(args.limit, len(prompts)),
        "ids_digest": prompts.manifest.get("ids_digest"),
        "upstream_args": upstream,
        "baseline_max_steps": args.baseline_max_steps if args.script == "baseline" else None,
        "gpu": gpu,
        "env": env_info(),
        "started": started,
        "seconds": time.time() - started,
    }
    with open(os.path.join(bench_dir, "run_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)


if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    main()
