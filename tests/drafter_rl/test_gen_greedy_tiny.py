"""CPU tests of vispec/drafter_rl/gen_greedy.py on the tiny model (tests/motivation/tiny.py, fp32).

No GPU, no network, no real prompt data except the local bench manifests (dry-run CLI test):
    CUDA_VISIBLE_DEVICES="" .venv/bin/python tests/drafter_rl/test_gen_greedy_tiny.py [substring ...]

Checks: loop_start semantics; LPT sharding by expected wall; the idle-GPU guard on canned
nvidia-smi output; decode_spec is lossless against the greedy reference and its bookkeeping
holds; EOS cut and cap flags of make_record; decode_target equals the greedy reference;
run_worker writes complete records, resumes (damaged records are redone), collect builds
records.jsonl + summary.json; dry_run writes dry records; the --dry-run command line on a bench
set.
"""

import json
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ.setdefault(_var, "1")

import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import traceback  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_HERE))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch  # noqa: E402

from tests.motivation.tiny import build_tiny_spec_model, greedy_reference, limit_threads, random_prompt  # noqa: E402
from vispec.drafter_rl import gen_greedy as G  # noqa: E402

try:  # shared fixtures (tiny_model, run_tests); the fallbacks below keep this script self-contained
    from tests.drafter_rl import common
except Exception:  # noqa: BLE001
    common = None

VOCAB = 24
TASKS = ("coco", "sqa", "textvqa", "docvqa")
_MODEL = None


def _model():
    global _MODEL
    if _MODEL is None:
        if common is not None and hasattr(common, "tiny_model"):
            _MODEL = common.tiny_model(seed=0)
        else:
            limit_threads(1)
            _MODEL = build_tiny_spec_model(seed=0, dtype=torch.float32)
    return _MODEL


def _run_tests(namespace, argv):
    tests = [(k, v) for k, v in sorted(namespace.items()) if k.startswith("test_") and callable(v)]
    if common is not None and hasattr(common, "run_tests"):
        return common.run_tests(tests, argv)
    if argv:
        tests = [(k, v) for k, v in tests if any(a in k for a in argv)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}", flush=True)
        except Exception:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}", flush=True)
            traceback.print_exc()
    print(f"{len(tests) - failed}/{len(tests)} passed", flush=True)
    return 1 if failed or not tests else 0


class TinyPrompts:
    """Stand-in for a drafter_rl prompt set: random token prompts, no image. task(i) cycles
    through the four tasks so that the sharding by expected wall is exercised."""

    def __init__(self, name, n, seed=0, vocab=VOCAB, eos_token_id=1):
        self.name, self.n, self.seed, self.vocab, self.eos = name, int(n), int(seed), int(vocab), int(eos_token_id)

    def __len__(self):
        return self.n

    def sample_id(self, i):
        return f"{self.task(i)}:{self.name}-{i}"

    def sample_ids(self):
        return [self.sample_id(i) for i in range(self.n)]

    def task(self, i):
        return TASKS[i % len(TASKS)]

    def meta(self, i):
        return {"dataset": self.name, "sample_id": self.sample_id(i), "index": i, "task": self.task(i), "question": ""}

    def build_inputs(self, i, model_path=None, device=None):
        return {"input_ids": random_prompt(self.seed * 1000 + i, 10 + i % 7, self.vocab, self.eos)}


def _fresh_index(tokens, start=8):
    """First index k >= start whose token does not occur earlier: forcing EOS there stops at k."""
    for k in range(start, len(tokens)):
        if tokens[k] not in tokens[:k]:
            return k
    raise AssertionError("no token first appears after index %d" % start)


def _tmp():
    return tempfile.mkdtemp(prefix="drl_gen_")


# --------------------------------------------------------------------------- pure helpers
def test_loop_start():
    assert G.loop_start(list(range(40))) is None
    assert G.loop_start([]) is None and G.loop_start([5] * 7) is None
    assert G.loop_start([5] * 10) == 0  # overlapping occurrences count: 3 windows of 8 fives
    assert G.loop_start([5] * 9) is None  # only 2 windows
    gram = list(range(100, 108))
    seq = [1, 2, 3] + gram + [9, 9] + gram + [7] + gram + [4]
    assert G.loop_start(seq) == 3  # the earliest start of an 8-gram that occurs 3 times
    assert G.loop_start([1, 2, 3] + gram + [9, 9] + gram + [7]) is None  # twice is not a loop
    a, b = list(range(200, 208)), list(range(300, 308))
    seq = [0] + b + a + [1] + a + [2] + a + b + [3] + b  # a occurs 3 times from index 9, b from index 1
    assert G.loop_start(seq) == 1
    assert G.loop_start(seq, n=8, times=4) is None
    import numpy as np

    assert G.loop_start(np.array([5] * 10)) == 0


def test_shard_by_wall():
    walls = [3.0, 1.0, 2.0, 2.0, 1.0, 3.0, 0.5]
    shards = G.shard_by_wall(walls, [0, 1, 2])
    assert sorted(i for ix in shards.values() for i in ix) == list(range(len(walls)))
    assert shards == G.shard_by_wall(walls, [0, 1, 2])  # deterministic
    loads = {g: sum(walls[i] for i in ix) for g, ix in shards.items()}
    assert max(loads.values()) - min(loads.values()) <= 3.0  # LPT: within the largest item
    assert all(ix == sorted(ix) for ix in shards.values())
    one = G.shard_by_wall(walls, [5])
    assert one == {5: list(range(len(walls)))}
    try:
        G.shard_by_wall(walls, [])
    except ValueError:
        pass
    else:
        raise AssertionError("ValueError expected for an empty GPU list")
    assert G.expected_wall("sqa", 512) < G.expected_wall("docvqa", 512) < G.expected_wall("docvqa", 521)
    assert G.expected_wall("coco", 512, "target") > G.expected_wall("coco", 512, "spec")


def test_gpu_guard_parse():
    gpu = "0, GPU-aaa, 37994\n1, GPU-bbb, 1\n2, GPU-ccc, 1500\n3, GPU-ddd, 0\n"
    apps = "GPU-aaa, 111\nGPU-aaa, 222\nGPU-ddd, 333\n"
    status = G.parse_gpu_status(gpu, apps)
    assert status[0]["pids"] == [111, 222] and status[3]["pids"] == [333] and status[1]["pids"] == []
    assert G.gpu_is_idle(0, status)[0] is False  # processes
    assert G.gpu_is_idle(1, status)[0] is True
    assert G.gpu_is_idle(2, status)[0] is False  # > 1 GB used
    assert G.gpu_is_idle(3, status)[0] is False and G.gpu_is_idle(3, status, own_pid=333)[0] is True
    assert G.gpu_is_idle(7, status)[0] is False  # unknown GPU is never used
    assert G.parse_gpu_status("", "") == {}


# --------------------------------------------------------------------------- decoding on the tiny model
def test_decode_spec_lossless_and_eos_cut():
    model = _model()
    prompts = TinyPrompts("t", 3)
    inputs = prompts.build_inputs(0)
    max_new = 48
    res = G.decode_spec(model, inputs, max_new)
    assert res["decode"] is None and res["wall"] > 0 and res["cycles"] == len(res["accept"]) >= 1
    assert res["new_token"] == len(res["tokens_raw"]) == sum(res["accept"]) + res["cycles"]
    assert len(res["tokens_raw"]) > max_new  # specgenerate stops once new_token > max_new_tokens
    reference = greedy_reference(model, inputs["input_ids"], len(res["tokens_raw"]))
    assert res["tokens_raw"] == reference, "lossless: the ViSpec output must be the target's greedy output"
    eos = model.tokenizer.eos_token_id  # never emitted by the tiny target (its EOS logit row is zero)
    rec = G.make_record(res, eos, max_new, "spec")
    assert rec["n"] == max_new and rec["cap"] is True and rec["eos_index"] is None and rec["tokens"] == res["tokens_raw"][:max_new]
    assert rec["n_generated"] == len(res["tokens_raw"]) and rec["accept"] == res["accept"] and rec["budget"] == [3, 30]
    # force an EOS at a response index k (a token that first appears there): the record is cut
    # there, the raw output may go on
    forced = list(res["tokens_raw"])
    k = _fresh_index(forced, 12)
    forced_eos = forced[k]
    model.tokenizer.eos_token_id = forced_eos
    try:
        res2 = G.decode_spec(model, inputs, max_new)
        rec2 = G.make_record(res2, forced_eos, max_new, "spec")
    finally:
        model.tokenizer.eos_token_id = eos
    assert res2["tokens_raw"][: k + 1] == forced[: k + 1]
    assert rec2["n"] == k + 1 and rec2["cap"] is False and rec2["eos_index"] == k and rec2["tokens"][-1] == forced_eos
    assert sum(rec2["accept"]) + rec2["cycles"] == rec2["n_generated"] >= rec2["n"]
    # an EOS beyond the cap keeps the cap flag: the first 512-style window has no EOS
    rec3 = G.make_record(res2, forced_eos, k - 5, "spec")
    assert rec3["n"] == k - 5 and rec3["cap"] is True and rec3["eos_index"] == k


def test_decode_target_matches_reference():
    model = _model()
    prompts = TinyPrompts("t", 2, seed=3)
    inputs = prompts.build_inputs(1)
    res = G.decode_target(model, inputs, 32)
    assert res["accept"] is None and res["cycles"] is None and res["decode"] is not None
    reference = greedy_reference(model, inputs["input_ids"], len(res["tokens_raw"]))
    assert res["tokens_raw"] == reference
    assert len(res["tokens_raw"]) == 33  # run_baseline caps at max_new_tokens + 1 when no EOS appears
    rec = G.make_record(res, model.tokenizer.eos_token_id, 32, "target")
    assert rec["n"] == 32 and rec["cap"] is True and rec["mode"] == "target"
    # EOS stop at a token that first appears at index k
    eos = model.tokenizer.eos_token_id
    k = _fresh_index(reference, 6)
    model.tokenizer.eos_token_id = reference[k]
    try:
        res2 = G.decode_target(model, inputs, 32)
    finally:
        model.tokenizer.eos_token_id = eos
    assert res2["tokens_raw"] == reference[: k + 1]
    rec2 = G.make_record(res2, reference[k], 32, "target")
    assert rec2["n"] == k + 1 and rec2["cap"] is False and rec2["eos_index"] == k


def test_run_worker_records_resume_collect():
    model = _model()
    prompts = TinyPrompts("tiny", 6, seed=1)
    out = _tmp()
    try:
        n = G.run_worker(model, prompts, prompts.task, list(range(6)), out, "spec", 24, warmup=1, label="cpu",
                         build_inputs=prompts.build_inputs)
        assert n == 6
        files = sorted(os.listdir(os.path.join(out, "records")))
        assert len(files) == 6
        rec = json.load(open(G.record_path(out, prompts.sample_id(2))))
        for key in ("set", "sample_id", "index", "task", "meta", "prompt_len", "n_img", "mode", "tokens", "n", "cap", "eos_index",
                    "n_generated", "new_token", "cycles", "accept", "wall", "decode", "loop_start", "max_new_tokens", "budget",
                    "temperature", "rope_ok", "worker", "host", "base_model_path", "spec_model_path", "time"):
            assert key in rec, key
        assert rec["sample_id"] == prompts.sample_id(2) and rec["task"] == prompts.task(2) and rec["n"] == 24 and rec["cap"]
        assert rec["prompt_len"] == prompts.build_inputs(2)["input_ids"].shape[1] and rec["n_img"] == 0
        assert rec["tokens"] == greedy_reference(model, prompts.build_inputs(2)["input_ids"], 24)
        # resume: nothing to do; a damaged record is redone
        assert G.run_worker(model, prompts, prompts.task, list(range(6)), out, "spec", 24, warmup=0, build_inputs=prompts.build_inputs) == 0
        with open(G.record_path(out, prompts.sample_id(4)), "w") as f:
            f.write("{not json")
        assert G.done_ids(out) == set(prompts.sample_ids()) - {prompts.sample_id(4)}
        assert G.run_worker(model, prompts, prompts.task, [4, 5], out, "spec", 24, warmup=0, build_inputs=prompts.build_inputs) == 1
        # target mode in its own directory
        out_t = os.path.join(out, "target")
        assert G.run_worker(model, prompts, prompts.task, [0, 1], out_t, "target", 16, warmup=0, build_inputs=prompts.build_inputs) == 2
        rec_t = json.load(open(G.record_path(out_t, prompts.sample_id(0))))
        assert rec_t["mode"] == "target" and rec_t["accept"] is None and rec_t["spec_model_path"] is None
        assert rec_t["tokens"] == rec_t["tokens"][:16] == json.load(open(G.record_path(out, prompts.sample_id(0))))["tokens"][:16]
        # collect
        summary = G.collect(out, prompts)
        assert summary["records"] == 6 and summary["missing"] == 0
        rows = [json.loads(line) for line in open(os.path.join(out, "records.jsonl"))]
        assert [r["index"] for r in rows] == list(range(6))
        by_task = summary["by_task"]
        assert sum(e["prompts"] for e in by_task.values()) == 6 and summary["total_tokens"] == 6 * 24
        assert all(e["cap_share"] == 1.0 and e["rope_ok"] for e in by_task.values())
        assert all("tau_raw" in e and e["cycles"] > 0 for e in by_task.values())
        partial = G.collect(out_t, prompts)
        assert partial["records"] == 2 and partial["missing"] == 4
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_dry_run_and_cli():
    prompts = TinyPrompts("dry", 9)
    out = _tmp()
    try:
        walls = [G.expected_wall(prompts.task(i), 512) for i in range(9)]
        shards = G.shard_by_wall(walls, [0, 1])
        assert G.dry_run(prompts, prompts.task, shards, out, "spec", 512) == 9
        assert G.dry_run(prompts, prompts.task, shards, out, "spec", 512) == 0  # resume
        rec = json.load(open(G.record_path(out, prompts.sample_id(3))))
        assert rec["dry_run"] is True and rec["gpu"] in (0, 1) and rec["expected_wall"] == walls[3]
        summary = G.collect(out, prompts)
        assert summary["records"] == 9 and all(e.get("dry_run") for e in summary["by_task"].values())
        # the command line on a local bench set: no model, no CUDA
        out_root = os.path.join(out, "cli")
        code = G.main(["--set", "bench:sqa", "--dry-run", "--gpus", "3,4", "--out-root", out_root, "--limit", "7"])
        assert code == 0
        out_dir = os.path.join(out_root, "bench_sqa")
        shards_json = json.load(open(os.path.join(out_dir, "shards.json")))
        assert shards_json["dry_run"] is True and sorted(i for ix in shards_json["shards"].values() for i in ix) == list(range(7))
        assert len(os.listdir(os.path.join(out_dir, "records"))) == 7
        assert G.main(["--set", "bench:sqa", "--collect", "--out-root", out_root, "--limit", "7"]) == 0
        assert os.path.isfile(os.path.join(out_dir, "summary.json"))
        assert G.default_max_new_tokens("train") == 512 and G.default_max_new_tokens("v") == 521 == G.default_max_new_tokens("probe")
        assert G.default_max_new_tokens("bench:sqa") == 512 and G.out_name("bench:sqa", "target") == "bench_sqa_target"
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_no_title_change_on_import():
    """Importing the library (in a fresh interpreter: this script itself sets the title in its
    __main__ guard) neither imports setproctitle nor torch."""
    code = ("import sys; sys.path.insert(0, %r); import vispec.drafter_rl.gen_greedy, vispec.drafter_rl.prompts; "
            "assert 'setproctitle' not in sys.modules, 'setproctitle imported'; "
            "assert 'torch' not in sys.modules, 'torch imported'; print('ok')" % _REPO_ROOT)
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=300)
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr[-2000:]


if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(_run_tests(globals(), sys.argv[1:]))
