"""GPU entrypoint of the lossy-acceptance kill test (direction B).

One process = one prompt set (or one shard of it) on one GPU; the model is loaded once.

  sweep   every prompt is decoded with every config "<judge>@<depth>x<total_token>[#tag]",
          in a per-prompt shuffled order (time drift cancels); stores the truncated tokens,
          cycles, decode time (after the prompt prefill and first tree), wall time and the
          lossy-accepted tokens. Before every prompt it waits until no other process uses
          the GPU. Scoring (answers, CHAIR, extraction) is done offline.
  census  single forced swaps at the oracle budget: lossless reference with EventRecorder
          (features + target hidden states of every decision), then ForceJudge(e) for one
          decision drawn per output-position stratum (inclusion probability stored), a
          numerics placebo (lossless at total_token + 1) and, on every 10th prompt, a repeat
          of the reference (same-process determinism). Every output is scored in-process.
  oracle  cumulative (semi-greedy, AutoJudge-style) search at the oracle budget: decisions of
          the current trajectory are tried in order, in batches that double after a success
          and halve after a failure; a set of swaps is kept when it is harmless against the
          lossless reference (metrics.harmless: same answer key; for COCO no new hallucinated
          and no lost correctly mentioned object), the cycles per output token do not grow, the
          length stays within +-len_tol of the reference and no new 512-token cap hit
          appears. Single-decision tests are clean labels (harmful given the accepted set).

Selection is frontier-chain (accept.MODES) and the same Guard holds for every judge.

Prompt sets: the 100-prompt benchmark sets of vispec/motivation/data.py (sqa, textvqa,
docvqa, coco_caption) or the kill-test sets of vispec/lossy/prompts.py (sqa_lea_dev, ...).

  CUDA_VISIBLE_DEVICES=0 python -m vispec.lossy.run --set sqa_lea_dev --stage sweep \\
      --configs exact@3x30,never@3x30,ratio0.3@7x50
  CUDA_VISIBLE_DEVICES=1 python -m vispec.lossy.run --set coco17_dev --stage oracle --depth 7 --total-token 50

Output: vispec_data/lossy/<run-name>/<set>/<stage>[.<shard>of<n>].jsonl (one line per prompt,
appended; finished prompts are skipped on restart, across shards), <stage>_hidden/<id>.pt.
"""

import argparse
import json
import os
import random
import re
import socket
import subprocess
import time

BENCH_FAMILY = {"sqa": "sqa_ale", "textvqa": "textvqa", "docvqa": "docvqa_ocr", "coco_caption": "coco_karpathy"}
STRATA = (16, 64, 256)  # output-position strata of the census: [0,16) [16,64) [64,256) [256,inf)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", "--dataset", dest="dataset", required=True, help="prompt set name")
    p.add_argument("--stage", required=True, choices=("sweep", "census", "oracle"))
    p.add_argument("--run-name", default="main")
    p.add_argument("--out-root", default="vispec_data/lossy")
    p.add_argument("--data-root", default="vispec_data/bench_data", help="benchmark sets")
    p.add_argument("--base-model-path", default="llava-hf/llava-v1.6-vicuna-7b-hf")
    p.add_argument("--spec-model-path", default="JLKang/ViSpec-llava-v1.6-vicuna-7b-hf")
    p.add_argument("--num-samples", type=int, default=None, help="first N prompts of the set (default: all)")
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--reverse", action="store_true", help="census/oracle: walk the prompts from the end")
    p.add_argument("--polite", action="store_true",
                   help="census/oracle: before every prompt wait until no other process uses the GPU")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cpu-threads", type=int, default=8)
    p.add_argument("--allow-busy-gpu", action="store_true", help="skip idle-GPU checks (never for sweep timing)")
    # acceptance
    p.add_argument("--mode", default="frontier", choices=("frontier", "free"))
    p.add_argument("--guard-pos", type=int, default=0, help="no lossy token before this output position")
    p.add_argument("--no-guard-critical", action="store_true", help="allow lossy capital-letter / digit tokens")
    p.add_argument("--answer-region", default="auto", choices=("auto", "on", "off"),
                   help="strict until 'answer is (X' is out; auto = on for answer-first ScienceQA sets")
    # sweep
    p.add_argument("--configs", default="exact@3x30", help="comma separated <judge>@<depth>x<total_token>[#tag]")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--probe-folds", type=int, default=2,
                   help="'{fold}' in a judge spec becomes index %% probe-folds: the probe trained without this prompt")
    # census / oracle
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--total-token", type=int, default=30)
    p.add_argument("--no-hidden", action="store_true", help="do not store target hidden states")
    p.add_argument("--batch", type=int, default=8, help="oracle: largest batch of decisions tried at once")
    p.add_argument("--max-tests", type=int, default=150, help="oracle: cap on generations per prompt")
    p.add_argument("--len-tol", type=float, default=0.10, help="oracle: allowed relative length change")
    p.add_argument("--extractor-path", default=None, help="DocVQA answer extractor (default: extract.DEFAULT_EXTRACTOR)")
    return p.parse_args()


# --------------------------------------------------------------------------- helpers
def parse_configs(text):
    out = []
    for item in [c.strip() for c in text.split(",") if c.strip()]:
        body, _, tag = item.partition("#")
        judge, _, budget = body.partition("@")
        depth, total = (3, 30) if not budget else (int(x) for x in budget.split("x"))
        name = f"{judge}@{depth}x{total}" + (f"#{tag}" if tag else "")
        out.append({"name": name, "judge": judge, "depth": depth, "total_token": total})
    names = [c["name"] for c in out]
    if not out:
        raise ValueError("no configs given")
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate configs: {names}")
    return out


def out_path(args, stage):
    base = os.path.join(args.out_root, args.run_name, args.dataset)
    suffix = f".{args.shard}of{args.num_shards}" if args.num_shards > 1 else ""
    if stage in ("census", "oracle") and args.num_shards == 1:
        suffix = f".w{socket.gethostname()}-{os.getpid()}"  # claims share the work between workers
    return base, os.path.join(base, f"{stage}{suffix}.jsonl")


def done_ids(path):
    """Sample ids already finished in ANY shard file of this stage (so a re-sharded run never
    repeats a prompt)."""
    import glob

    stage_prefix = re.sub(r"(\.\d+of\d+|\.w[\w.-]+-\d+)?\.jsonl$", "", path)
    ids = set()
    for name in glob.glob(stage_prefix + "*.jsonl"):
        if not re.fullmatch(re.escape(stage_prefix) + r"(\.\d+of\d+|\.w[\w.-]+-\d+)?\.jsonl", name):
            continue
        with open(name) as f:
            for line in f:
                try:
                    ids.add(json.loads(line)["sample_id"])
                except (json.JSONDecodeError, KeyError):
                    pass  # a line cut by a crash: that prompt is redone
    return ids


class Claims:
    """Work sharing for untimed stages: before a prompt a worker creates
    <base>/claims/<stage>/<sample_id> exclusively (it holds the PID and host); a prompt that is
    done (in any result file of the stage) or claimed by a live process is skipped. A claim of
    a dead process on this host is taken over. Any number of workers, on any GPUs, can then
    process one set without overlap."""

    def __init__(self, base, stage, path):
        self.dir = os.path.join(base, "claims", stage)
        self.path = path
        os.makedirs(self.dir, exist_ok=True)
        self.host = socket.gethostname()

    def take(self, sid):
        if sid in done_ids(self.path):
            return False
        name = os.path.join(self.dir, str(sid))
        try:
            fd = os.open(name, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                pid, host = open(name).read().split()
                if host == self.host and not os.path.exists(f"/proc/{pid}"):
                    os.replace(name, name + f".stale{int(time.time())}")  # its worker died
                    return self.take(sid)
            except (OSError, ValueError):
                pass
            return False
        with os.fdopen(fd, "w") as f:
            f.write(f"{os.getpid()} {self.host}")
        return sid not in done_ids(self.path)  # a result may have landed in between


def load_set(args):
    """(prompt set, family) for a benchmark name or a kill-test set name."""
    if args.dataset in BENCH_FAMILY:
        from ..motivation import data as md

        ps = md.load_prompt_set(args.dataset, args.data_root, args.num_samples or 100)
        return ps, BENCH_FAMILY[args.dataset]
    from . import prompts

    ps = prompts.load(args.dataset)
    spec = prompts.get_set(args.dataset)
    family = f"sqa_{spec.format}" if spec.family == "sqa" else spec.family  # metrics.score_family names
    return ps, family


def make_guard(args, family):
    from . import accept as la

    region = args.answer_region == "on" or (args.answer_region == "auto" and family == "sqa_ale")
    return la.Guard(min_pos=args.guard_pos, critical=not args.no_guard_critical, answer_region=region)


def other_gpu_processes():
    """PIDs of other processes on this process's GPU (nvidia-smi), [] if it cannot tell."""
    import torch

    try:
        uuid = str(torch.cuda.get_device_properties(0).uuid)
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout
    except Exception:  # noqa: BLE001 - timing guard only
        return []
    pids = []
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 2 and parts[0].replace("GPU-", "") == uuid.replace("GPU-", "") and int(parts[1]) != os.getpid():
            pids.append(int(parts[1]))
    return pids


MAX_LOAD_FRACTION = 0.75  # timed prompts start only while the node's 1-min load is below this x cores


def cpu_busy():
    """The node is CPU oversubscribed: decode loops are CPU bound, so timing would be distorted."""
    return os.getloadavg()[0] > MAX_LOAD_FRACTION * (os.cpu_count() or 1)


def wait_until_alone(poll=60, check_cpu=False):
    waited = 0
    while other_gpu_processes() or (check_cpu and cpu_busy()):
        if waited == 0:
            print("[sweep] another process uses this GPU or the CPU is oversubscribed: waiting", flush=True)
        time.sleep(poll)
        waited += poll
    return waited


def generate(model, inputs, judge, args, guard):
    """One generation under ``judge``; tokens truncated at the first EOS and at max_new_tokens."""
    import torch

    from . import accept as la
    from ..motivation import runtime as rt

    prompt_len = int(inputs["input_ids"].shape[1])
    with la.lossy_acceptance(model, judge, prompt_len, mode=args.mode, guard=guard) as state:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        output_ids, new_token, idx, accept, decode = model.specgenerate(
            **inputs, temperature=0.0, log=True, return_acceptance_len=True, return_decode_time=True,
            max_new_tokens=args.max_new_tokens,
        )
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
    tokens = output_ids[0, prompt_len:].tolist()
    eos = model.tokenizer.eos_token_id
    n = min(rt.tokens_until_eos(tokens, eos), args.max_new_tokens)
    return {
        "tokens": tokens[:n], "n": n, "cap": eos not in tokens[:n], "new_token": int(new_token),
        "cycles": int(idx) + 1, "accept": [int(a) for a in accept], "wall": wall, "decode": float(decode),
        "n_lossy": sum(k for _, _, k in state.cycles), "lossy_cycles": sum(1 for _, _, k in state.cycles if k),
        "exact_len_sum": sum(e for e, _, _ in state.cycles), "lossy_tokens": state.lossy_tokens,
    }


def _round(d):
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}


def compact(r, keep_lossy=True):
    out = {k: r[k] for k in ("tokens", "n", "cap", "new_token", "cycles", "n_lossy", "lossy_cycles", "exact_len_sum")}
    out["wall"] = round(r["wall"], 6)
    out["decode"] = round(r["decode"], 6)
    if keep_lossy:
        out["lossy_tokens"] = [_round(t) for t in r["lossy_tokens"]]
    return out


class Scorer:
    """Fidelity key + correctness of a text (metrics.score_family), with the DocVQA extractor
    and the CHAIR evaluator loaded only when the family needs them."""

    def __init__(self, family, args):
        from . import metrics

        self.family = family
        self.metrics = metrics
        self.chair = None
        self.extractor = None
        if family == "coco17":
            from .chair import ChairEvaluator

            self.chair = ChairEvaluator()
        if family == "docvqa":
            from . import extract

            self.extractor = extract.Extractor(args.extractor_path or extract.DEFAULT_EXTRACTOR, device="cuda:0")

    def harmless(self, ref, new):
        return self.metrics.harmless(self.family, ref, new)

    def __call__(self, text, meta):
        extracted = None
        if self.extractor is not None:
            extracted = self.extractor.extract([meta["question"]], [text])[0]
        sc = self.metrics.score_family(self.family, text, meta, extracted=extracted, chair=self.chair)
        if extracted is not None:
            sc["extracted"] = extracted
        return sc


def _jsonable(x):
    if isinstance(x, tuple):
        return [_jsonable(v) for v in x]
    if isinstance(x, list):
        return [_jsonable(v) for v in x]
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    return x


# --------------------------------------------------------------------------- sweep
def run_sweep(args, model, prompts, indices, path, family, guard):
    from . import accept as la
    from ..motivation import runtime as rt

    configs = parse_configs(args.configs)
    for c in configs:
        for k in range(args.probe_folds if "{fold}" in c["judge"] else 1):
            la.make_judge(c["judge"].replace("{fold}", str(k)))  # fail early on a typo / missing checkpoint
    done = done_ids(path)
    if args.warmup and indices:
        inputs = prompts.build_inputs(indices[0], args.base_model_path)
        rt.set_budget(model, 3, 30)
        for _ in range(args.warmup):
            generate(model, inputs, la.ExactJudge(), args, guard)
    for n, i in enumerate(indices):
        sid = prompts.sample_id(i)
        if sid in done:
            continue
        inputs = prompts.build_inputs(i, args.base_model_path)
        order = list(range(len(configs)))
        random.Random(f"{args.seed}:{sid}").shuffle(order)
        waited, redone = 0, 0
        while True:  # time a prompt only while no other process uses the GPU, before AND after
            waited += 0 if args.allow_busy_gpu else wait_until_alone(check_cpu=True)
            load_before = os.getloadavg()[0]
            runs = {}
            for k in order:
                c = configs[k]
                rt.set_budget(model, c["depth"], c["total_token"])
                judge = la.make_judge(c["judge"].replace("{fold}", str(i % args.probe_folds)))
                runs[c["name"]] = compact(generate(model, inputs, judge, args, guard))
            rt.set_budget(model, 3, 30)
            load_after = os.getloadavg()[0]
            if args.allow_busy_gpu or not (other_gpu_processes() or cpu_busy()):
                break
            redone += 1
            print(f"[sweep] another process appeared during {sid}: its times are discarded, redoing", flush=True)
        rec = {
            "set": args.dataset, "family": family, "sample_id": sid, "index": i, "meta": prompts.meta(i),
            "prompt_len": int(inputs["input_ids"].shape[1]), "order": [configs[k]["name"] for k in order],
            "waited_s": waited, "redone": redone, "time": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
            "load": [round(load_before, 1), round(load_after, 1)], "runs": runs,
        }
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[sweep {args.dataset}] {n + 1}/{len(indices)} {sid} "
              + " ".join(f"{c['name']}={runs[c['name']]['n'] / max(runs[c['name']]['decode'], 1e-9):.0f}"
                         for c in configs), flush=True)


# --------------------------------------------------------------------------- census
def stratum(pos):
    return sum(pos >= s for s in STRATA)


def run_census(args, model, prompts, indices, path, base, family, guard):
    import torch

    from . import accept as la
    from ..motivation import runtime as rt

    scorer = Scorer(family, args)
    hidden_dir = os.path.join(base, "census_hidden")
    os.makedirs(hidden_dir, exist_ok=True)
    claims = Claims(base, "census", path)
    tok = model.tokenizer
    for n, i in enumerate(indices):
        sid = prompts.sample_id(i)
        if args.polite:
            wait_until_alone()
        if not claims.take(sid):
            continue
        t0 = time.time()
        meta = prompts.meta(i)
        inputs = prompts.build_inputs(i, args.base_model_path)
        rt.set_budget(model, args.depth, args.total_token)
        rec = la.EventRecorder(keep_hidden=not args.no_hidden, features=True)
        ref = generate(model, inputs, rec, args, guard)
        ref_score = scorer(rt.decode_text(tok, ref["tokens"]), meta)
        events = [ev for ev in rec.events if ev["pos"] < ref["n"]]
        rng = random.Random(f"{args.seed}:{sid}:census")
        by_stratum = {}
        for e, ev in enumerate(events):
            by_stratum.setdefault(stratum(ev["pos"]), []).append(e)
        draws = []
        for s in sorted(by_stratum):
            pool = by_stratum[s]
            draws.append((rng.choice(pool), s, 1.0 / len(pool)))
        swaps = []
        for e, s, incl in draws:
            force = la.ForceJudge(e)
            r = generate(model, inputs, force, args, guard)
            sc = scorer(rt.decode_text(tok, r["tokens"]), meta)
            fired = force.swaps[0] if force.swaps else None
            swaps.append({
                "event": e, "stratum": s, "inclusion": incl, "fired": fired,
                "as_recorded": fired is not None and fired["pos"] == events[e]["pos"],
                "tokens": r["tokens"], "n": r["n"], "cap": r["cap"], "cycles": r["cycles"],
                "score": _jsonable(sc), "same_key": sc["key"] == ref_score["key"],
                "harmless": scorer.harmless(ref_score, sc),
            })
        # numerics placebo: one more tree slot, still lossless
        rt.set_budget(model, args.depth, args.total_token + 1)
        plc = generate(model, inputs, la.ExactJudge(), args, guard)
        plc_score = scorer(rt.decode_text(tok, plc["tokens"]), meta)
        rt.set_budget(model, args.depth, args.total_token)
        repeat_same = None
        if n % 10 == 0:
            again = generate(model, inputs, la.ExactJudge(), args, guard)
            repeat_same = again["tokens"] == ref["tokens"]
        if rec.hidden_child:
            torch.save({"child": torch.stack(rec.hidden_child), "parent": torch.stack(rec.hidden_parent)},
                       os.path.join(hidden_dir, f"{sid}.pt"))
        line = {
            "set": args.dataset, "family": family, "sample_id": sid, "index": i, "meta": meta,
            "budget": [args.depth, args.total_token], "prompt_len": int(inputs["input_ids"].shape[1]),
            "ref": {"tokens": ref["tokens"], "n": ref["n"], "cap": ref["cap"], "cycles": ref["cycles"],
                    "decode": round(ref["decode"], 5), "score": _jsonable(ref_score)},
            "placebo_harmless": scorer.harmless(ref_score, plc_score),
            "events": [_round({k: v for k, v in ev.items() if k != "children"}) | {"children": ev["children"]}
                       for ev in events],
            "swaps": swaps,
            "placebo": {"tokens": plc["tokens"], "n": plc["n"], "same_text": plc["tokens"] == ref["tokens"],
                        "same_key": plc_score["key"] == ref_score["key"], "score": _jsonable(plc_score)},
            "repeat_same": repeat_same,
        }
        with open(path, "a") as f:
            f.write(json.dumps(line) + "\n")
        print(f"[census {args.dataset}] {n + 1}/{len(indices)} {sid} decisions={len(events)} swaps={len(swaps)} "
              f"harmful={sum(1 for s in swaps if not s['harmless'])} placebo_same_key={line['placebo']['same_key']} "
              f"{time.time() - t0:.0f}s", flush=True)


# --------------------------------------------------------------------------- oracle
def run_oracle(args, model, prompts, indices, path, base, family, guard):
    import torch

    from . import accept as la
    from ..motivation import runtime as rt

    scorer = Scorer(family, args)
    hidden_dir = os.path.join(base, "oracle_hidden")
    os.makedirs(hidden_dir, exist_ok=True)
    claims = Claims(base, "oracle", path)
    tok = model.tokenizer
    keep_hidden = not args.no_hidden
    for n, i in enumerate(indices):
        sid = prompts.sample_id(i)
        if args.polite:
            wait_until_alone()
        if not claims.take(sid):
            continue
        t0 = time.time()
        meta = prompts.meta(i)
        inputs = prompts.build_inputs(i, args.base_model_path)
        rt.set_budget(model, args.depth, args.total_token)
        rec = la.EventRecorder(keep_hidden=False)
        ref = generate(model, inputs, rec, args, guard)
        ref_score = scorer(rt.decode_text(tok, ref["tokens"]), meta)
        cur, accepted, tests = ref, [], []
        n_dec = sum(1 for ev in rec.events if ev["pos"] < ref["n"])  # decisions inside the output
        hid = {"child": [], "parent": []}
        e, size = 0, args.batch
        while e < n_dec and len(tests) < args.max_tests:
            cands = list(range(e, min(e + size, n_dec)))
            force = la.ForceJudge(set(accepted) | set(cands), keep_hidden=keep_hidden, features=True)
            r = generate(model, inputs, force, args, guard)
            sc = scorer(rt.decode_text(tok, r["tokens"]), meta)
            fired = [sw for sw in force.swaps if sw["event"] in cands]
            reasons = []
            if not scorer.harmless(ref_score, sc):
                reasons.append("key")
            if r["cycles"] * cur["n"] > cur["cycles"] * r["n"]:  # cycles per token grew
                reasons.append("cost")
            if abs(r["n"] - ref["n"]) > args.len_tol * ref["n"]:
                reasons.append("length")
            if r["cap"] and not ref["cap"]:
                reasons.append("cap")
            ok = not reasons
            rows = []
            for sw in fired:
                row = None
                if "hidden_child" in sw:
                    hid["child"].append(sw.pop("hidden_child"))
                    hid["parent"].append(sw.pop("hidden_parent"))
                    row = len(hid["child"]) - 1
                rows.append(row)
            for sw in force.swaps:
                sw.pop("hidden_child", None)
                sw.pop("hidden_parent", None)
            tests.append({
                "cands": cands, "fired": [_round(sw) for sw in fired], "hidden_rows": rows, "ok": ok,
                "reasons": reasons, "n": r["n"], "cap": r["cap"], "cycles": r["cycles"], "key": _jsonable(sc["key"]),
                "correct": sc.get("correct"), "cur_cycles": cur["cycles"], "cur_n": cur["n"],
            })
            if ok:
                accepted += [sw["event"] for sw in fired]
                cur, n_dec = r, force.decisions_before(r["n"])
                e = cands[-1] + 1
                size = min(size * 2, args.batch)
            elif len(cands) == 1:
                e += 1  # this decision is harmful given the accepted set
                size = 1
            else:
                size = max(1, len(cands) // 2)
        if hid["child"]:
            torch.save({"child": torch.stack(hid["child"]), "parent": torch.stack(hid["parent"])},
                       os.path.join(hidden_dir, f"{sid}.pt"))
        final_score = scorer(rt.decode_text(tok, cur["tokens"]), meta)
        line = {
            "set": args.dataset, "family": family, "sample_id": sid, "index": i, "meta": meta,
            "budget": [args.depth, args.total_token], "prompt_len": int(inputs["input_ids"].shape[1]),
            "ref": {"tokens": ref["tokens"], "n": ref["n"], "cap": ref["cap"], "cycles": ref["cycles"],
                    "decode": round(ref["decode"], 5), "decisions": sum(1 for ev in rec.events if ev["pos"] < ref["n"]),
                    "score": _jsonable(ref_score)},
            "accepted": accepted, "tests": tests, "capped": e < n_dec,
            "final": {"tokens": cur["tokens"], "n": cur["n"], "cap": cur["cap"], "cycles": cur["cycles"],
                      "decisions": n_dec, "score": _jsonable(final_score)},
        }
        with open(path, "a") as f:
            f.write(json.dumps(line) + "\n")
        print(f"[oracle {args.dataset}] {n + 1}/{len(indices)} {sid} decisions={len(rec.events)} tests={len(tests)} "
              f"accepted={len(accepted)} cycles {ref['cycles']}->{cur['cycles']} tokens {ref['n']}->{cur['n']} "
              f"{time.time() - t0:.0f}s", flush=True)


# --------------------------------------------------------------------------- main
def main():
    args = parse_args()
    import torch

    from ..motivation import runtime as rt

    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    base, path = out_path(args, args.stage)
    os.makedirs(base, exist_ok=True)
    if args.stage == "sweep" and args.allow_busy_gpu:
        print("[warning] --allow-busy-gpu: sweep times are not trustworthy")
    if not args.allow_busy_gpu:
        rt.assert_gpu_idle()
    prompts, family = load_set(args)
    model = rt.load_model(args.base_model_path, args.spec_model_path)
    guard = make_guard(args, family)
    count = len(prompts) if args.num_samples is None else min(args.num_samples, len(prompts))
    indices = [i for i in range(count) if i % args.num_shards == args.shard]
    if args.reverse:
        indices.reverse()
    meta_path = path[: -len(".jsonl")] + ".meta.json"
    with open(meta_path, "w") as f:
        json.dump({"args": vars(args), "family": family, "guard": guard.describe(), "env": rt.env_info(),
                   "started": time.strftime("%Y-%m-%d %H:%M:%S"), "num_prompts": len(indices)}, f, indent=1)
    if args.stage == "sweep":
        run_sweep(args, model, prompts, indices, path, family, guard)
    elif args.stage == "census":
        run_census(args, model, prompts, indices, path, base, family, guard)
    else:
        run_oracle(args, model, prompts, indices, path, base, family, guard)
    with open(meta_path) as f:
        meta = json.load(f)
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=1)


if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    main()
