"""CPU tests of vispec/drafter_rl/prompts.py: the selection rules (synthetic data) and the
prepared sets under vispec_data/drafter_rl (counts, determinism, disjointness, ids_digest
stability, bench-identical templates).

Needs the built manifests (python -I vispec/drafter_rl/prompts.py --build), the bench and lossy
manifests, the Hugging Face cache (DocumentVQA validation, the LLaVA processor); no network, no GPU:
    CUDA_VISIBLE_DEVICES="" .venv/bin/python tests/drafter_rl/test_prompts.py [substring ...]
The synthetic tests (test_fill_parts, test_select_task, test_shortfall, test_probe_draw,
test_seed) need no data.
"""

import hashlib
import json
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ.setdefault(_var, "1")

import random  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import traceback  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_HERE))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from vispec.drafter_rl import prompts as dp  # noqa: E402
from vispec.lossy import prompts as lp  # noqa: E402
from vispec.motivation import data as md  # noqa: E402
from vispec.motivation import prepare_data as pd  # noqa: E402

try:  # the shared PASS / FAIL driver; the fallback keeps this script self-contained
    from tests.drafter_rl import common
except Exception:  # noqa: BLE001
    common = None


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


DATA_ROOT = os.path.join(_REPO_ROOT, dp.DEFAULT_ROOT)
MODEL = "llava-hf/llava-v1.6-vicuna-7b-hf"
_cache = {}


def _cached(key, make):
    if key not in _cache:
        _cache[key] = make()
    return _cache[key]


def _manifest(name):
    return _cached(("manifest", name), lambda: dp.read_manifest(DATA_ROOT, name))


def _selection(task):
    def read():
        with open(os.path.join(dp.manifest_dir(DATA_ROOT), f"selection_{task}.json")) as f:
            return json.load(f)
    return _cached(("selection", task), read)


def _groups(n_groups, sizes, seed=0):
    """Synthetic groups: ids 'g<k>_<j>', group k has sizes[k % len(sizes)] members."""
    rng = random.Random(seed)
    groups, ids = [], []
    for k in range(n_groups):
        size = sizes[k % len(sizes)]
        group = [f"g{k}_{j}" for j in range(size)]
        rng.shuffle(group)
        groups.append(group)
        ids += group
    return groups, ids


# --------------------------------------------------------------------------- selection rules (no data)
def test_fill_parts():
    groups, _ = _groups(40, (1, 3, 2, 5))
    parts = (("v", 7), ("train", 20))
    out = dp.fill_parts(groups, parts, 2, random.Random("x"))
    again = dp.fill_parts(groups, parts, 2, random.Random("x"))
    assert out == again, "deterministic for a seeded generator"
    assert len(out["splits"]["v"]) == 7 and len(out["splits"]["train"]) == 20
    # the group order is the registered shuffle, V is filled first in that order, at most 2 per group
    order = list(range(len(groups)))
    random.Random("x").shuffle(order)
    member_of = {s: k for k, g in enumerate(groups) for s in g}
    for part in ("v", "train"):  # within a part the groups appear in the shuffled visiting order
        seen = list(dict.fromkeys(member_of[s] for s in out["splits"][part]))
        assert seen == [k for k in order if k in set(seen)], f"{part}: placed groups appear in the shuffled order"
    # V is filled first: a group placed in Train was visited after the first V group, and every group visited
    # before the last V group that went to Train did not fit the room V had left (k > room)
    pos = {k: i for i, k in enumerate(order)}
    v_groups = [member_of[s] for s in dict.fromkeys(out["splits"]["v"])]
    t_groups = {member_of[s] for s in out["splits"]["train"]}
    last_v = max(pos[k] for k in v_groups)
    early_train = [k for k in t_groups if pos[k] < last_v]
    assert all(min(2, len(groups[k])) == 2 for k in early_train), "only groups too large for V's remaining room skip ahead to Train"
    for part, ids in out["splits"].items():
        counts = {}
        for s in ids:
            counts[member_of[s]] = counts.get(member_of[s], 0) + 1
        assert max(counts.values()) <= 2
    groups_v = {member_of[s] for s in out["splits"]["v"]}
    groups_t = {member_of[s] for s in out["splits"]["train"]}
    assert not groups_v & groups_t, "a group never straddles V and Train"
    sealed_groups = {member_of[s] for s in out["sealed"]}
    assert not sealed_groups & (groups_v | groups_t)
    assert all(len([s for s in out["sealed"] if member_of[s] == k]) == len(groups[k]) for k in sealed_groups), "sealed groups are whole"
    assert set(out["siblings"]) == {s for k in groups_v | groups_t for s in groups[k]} - set(out["splits"]["v"]) - set(out["splits"]["train"])
    assert out["short"] == {}
    # cap 1: every placed group contributes one id, in group order when the group is larger than the cap? no: sampled
    one = dp.fill_parts(groups, parts, 1, random.Random("x"))
    assert all(len({member_of[s] for s in ids}) == len(ids) for ids in one["splits"].values())
    # exact fill or error / allow_short
    try:
        dp.fill_parts(groups[:5], (("v", 3), ("train", 100)), 1, random.Random("x"))
    except ValueError:
        pass
    else:
        raise AssertionError("ValueError expected when a part cannot be filled")
    short = dp.fill_parts(groups[:5], (("v", 3), ("train", 100)), 1, random.Random("x"), allow_short=True)
    assert short["short"] == {"train": 98} and len(short["splits"]["v"]) == 3 and len(short["splits"]["train"]) == 2


def test_select_task():
    groups, ids = _groups(30, (1, 2))
    keys = {s: [("g", s.split("_")[0])] for s in ids}
    banned = {("g", "g3"), ("g", "g10")}
    out = dp.select_task("coco", ids, keys, banned, sizes={"v": 4, "train": 10}, per_group=1)
    assert set(out["excluded"]) == {s for s in ids if s.split("_")[0] in ("g3", "g10")}
    assert out["num_groups"] == 28 and out["parts"] == {"v": 4, "train": 10} and out["per_group"] == 1
    assert len(out["splits"]["v"]) == 4 and len(out["splits"]["train"]) == 10
    assert not set(out["splits"]["v"]) & set(out["splits"]["train"])
    assert len(out["groups"]) == 28 and all(not (set(g) & set(out["excluded"])) for g in out["groups"])
    assert out["splits"] == dp.fill_parts(out["groups"], (("v", 4), ("train", 10)), 1, dp.seeded_rng("coco"))["splits"]
    # visiting order = random.Random("drl-20261130:coco"): a different task name gives another order
    other = dp.select_task("sqa", ids, keys, banned, sizes={"v": 4, "train": 10}, per_group=1)
    assert other["splits"] != out["splits"]
    try:
        dp.select_task("coco", ids + [ids[0]], keys, banned, sizes={"v": 1, "train": 1})
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate ids must raise")


def test_shortfall():
    # plenty of groups: one question per group, no gap
    groups, ids = _groups(1200, (3,))
    keys = {s: [("ucsf", s.split("_")[0])] for s in ids}
    out = dp.shortfall_select(ids, keys, set())
    assert out["gap"] == 0 and out["per_group"] == 1 and out["rule"].startswith("one question")
    assert len(out["splits"]["train"]) == 1000 and len(out["splits"]["v"]) == 50
    # 600 groups: cap 1 is short (needs 1,050) -> 2 per group fills 1,050 of 1,200
    groups, ids = _groups(600, (3,))
    keys = {s: [("ucsf", s.split("_")[0])] for s in ids}
    out = dp.shortfall_select(ids, keys, set())
    assert out["gap"] == 0 and out["per_group"] == 2 and "step 1" in out["rule"]
    assert len(out["splits"]["train"]) == 1000 and len(out["splits"]["v"]) == 50
    # 400 groups of 3: cap 2 gives 800 < 1,050 -> Train takes 750, gap 250 goes to TextVQA
    groups, ids = _groups(400, (3,))
    keys = {s: [("ucsf", s.split("_")[0])] for s in ids}
    out = dp.shortfall_select(ids, keys, set())
    assert out["gap"] == 250 and len(out["splits"]["train"]) == 750 and len(out["splits"]["v"]) == 50 and "step 2" in out["rule"]
    # singletons only, 500 of them: cap 2 cannot help; gap 550
    groups, ids = _groups(500, (1,))
    keys = {s: [("ucsf", s.split("_")[0])] for s in ids}
    out = dp.shortfall_select(ids, keys, set())
    assert out["gap"] == 550 and len(out["splits"]["train"]) == 450


def test_probe_draw():
    import numpy as np

    train = {task: [f"{task}{i}" for i in range(300)] for task in dp.TASKS}
    probe = dp.draw_probe(train)
    assert probe == dp.draw_probe(train)
    assert all(len(v) == 16 == len(set(v)) for v in probe.values())
    assert all(set(probe[task]) <= set(train[task]) for task in dp.TASKS)
    expected = np.random.default_rng(20261130).choice(np.array(sorted(train["sqa"])), 16, replace=False).tolist()
    assert probe["sqa"] == expected, "16 Train ids drawn with default_rng(20261130) over the sorted Train ids"
    shuffled = {task: list(reversed(ids)) for task, ids in train.items()}
    assert dp.draw_probe(shuffled) == probe, "the draw depends on the sorted ids only"
    other = dict(train, coco=[f"coco{i}" for i in range(1000)])
    assert dp.draw_probe(other)["sqa"] == probe["sqa"], "a fresh generator per task: other tasks do not shift the draw"


def test_seed():
    a, b = list(range(100)), list(range(100))
    dp.seeded_rng("coco").shuffle(a)
    random.Random("drl-20261130:coco").shuffle(b)
    assert a == b and dp.SEED_PREFIX == "drl-20261130" and dp.PROBE_SEED == 20261130
    assert dp.SIZES == {"v": {"coco": 50, "sqa": 50, "textvqa": 50, "docvqa": 50},
                        "train": {"coco": 1500, "sqa": 2500, "textvqa": 1000, "docvqa": 1000}}
    assert dp.PER_GROUP == {"coco": 1, "sqa": 2, "textvqa": 1, "docvqa": 1} and dp.PARTS == ("v", "train")
    assert dp.PROMPT_STYLES == {"coco": "caption", "sqa": "scienceqa", "textvqa": "ocr", "docvqa": "ocr"}
    assert dp.IMAGE_PIPELINES == {"coco": "datasets_path", "sqa": "datasets_bytes", "textvqa": "datasets_from_list", "docvqa": "datasets_bytes"}
    assert dp.sample_id_of("sqa", "123") == "sqa:123"


# --------------------------------------------------------------------------- the prepared sets
def test_counts_and_check():
    for name in dp.SETS:
        assert _manifest(name) is not None, "run python -I vispec/drafter_rl/prompts.py --build"
    train, v, probe = _manifest("train"), _manifest("v"), _manifest("probe")
    assert train["num_samples"] == 6000 and v["num_samples"] == 200 and probe["num_samples"] == 64
    expected = dict(dp.SIZES["train"])
    if train.get("shortfall"):
        expected["docvqa"] = train["shortfall"]["docvqa_train"]
        expected["textvqa"] += train["shortfall"]["textvqa_extra"]
    assert train["num_samples_by_task"] == expected
    assert v["num_samples_by_task"] == {t: 50 for t in dp.TASKS} and probe["num_samples_by_task"] == {t: 16 for t in dp.TASKS}
    problems = dp.check(DATA_ROOT, deep=True)  # files, sizes, SHA-256, unique ids, digests, probe, Train / V keys
    assert not problems, problems[:5]
    for name in dp.SETS:
        samples = _manifest(name)["samples"]
        assert [s["index"] for s in samples] == list(range(len(samples)))
        assert all(s["sample_id"] == f"{s['task']}:{s['id']}" for s in samples)
        assert all(s["prompt_style"] == dp.PROMPT_STYLES[s["task"]] and s["image_pipeline"] == dp.IMAGE_PIPELINES[s["task"]] for s in samples)
        assert all(s["info"].get("split") == "train" or s["task"] == "docvqa" for s in samples), "official train splits only"
        assert all(s["task"] != "docvqa" or s["info"]["split"] in ("train", "validation_fallback") for s in samples)
        assert all(s["task"] != "coco" or "train2014" in s["image_file"] for s in samples)
    assert os.path.isfile(os.path.join(dp.manifest_dir(DATA_ROOT), "README.md"))


def test_ids_digest_stability():
    for name in dp.SETS:
        m = _manifest(name)
        ids = [s["sample_id"] for s in m["samples"]]
        assert m["ids_digest"] == md.ids_digest(ids) == hashlib.sha256("\n".join(ids).encode()).hexdigest()
        with open(dp.manifest_path(DATA_ROOT, name)) as f:
            again = json.load(f)
        assert again["ids_digest"] == m["ids_digest"]
    assert _manifest("probe")["train_ids_digest"] == _manifest("train")["ids_digest"]
    for task in dp.TASKS:
        sel = _selection(task)
        for part in dp.PARTS:
            assert sel["ids_digest"][part] == md.ids_digest(sel["splits"][part])
        manifest_ids = {part: [s["id"] for s in _manifest(part)["samples"] if s["task"] == task] for part in dp.PARTS}
        assert manifest_ids == sel["splits"], f"{task}: the manifest records are the selection, in selection order"


def test_determinism_replay():
    """The recorded fill of every task is reproduced by fill_parts on the recorded groups with
    the registered generator; the probe is the registered draw."""
    for task in dp.TASKS:
        sel = _selection(task)
        parts = tuple((part, sel["parts"][part]) for part in dp.PARTS)
        replay = dp.fill_parts(sel["groups"], parts, sel["per_group"], dp.seeded_rng(task))
        assert replay["splits"] == sel["splits"], f"{task}: the fill is not reproducible"
        assert replay["sealed"] == sel["sealed"] and replay["siblings"] == sel["siblings"]
        assert sel["seed"] == f"drl-20261130:{task}"
    train_ids = {task: [s["id"] for s in _manifest("train")["samples"] if s["task"] == task] for task in dp.TASKS}
    probe = dp.draw_probe(train_ids)
    listed = {task: [s["id"] for s in _manifest("probe")["samples"] if s["task"] == task] for task in dp.TASKS}
    assert probe == listed
    by_sid = {s["sample_id"]: s for s in _manifest("train")["samples"]}
    for s in _manifest("probe")["samples"]:
        src = by_sid[s["sample_id"]]
        assert s["train_index"] == src["index"] and s["image_sha256"] == src["image_sha256"] and s["question"] == src["question"]
    # COCO and TextVQA selections can be replayed from the local raw metadata too
    rows = dp.read_karpathy_train(os.path.join(_REPO_ROOT, dp.KARPATHY_ZIP))
    ids = [str(r["cocoid"]) for r in rows]
    keys = {str(r["cocoid"]): [("cocoid", r["cocoid"])] for r in rows}
    banned = {("cocoid", int(s["id"])) for s in _manifest("train")["samples"] if s["task"] == "nothing"}
    excluded = set(_selection("coco")["excluded"])
    out = dp.select_task("coco", ids, keys, {("cocoid", int(i)) for i in excluded})
    assert out["splits"] == _selection("coco")["splits"]
    assert not banned


def test_disjointness():
    """Train / V vs B, the lossy sets, the RL fresh-eval / calibration sets and the PPO selection
    prompts: image SHA-256, visual groups (ScienceQA, recomputed over the selected and the
    evaluation pictures), cocoid, image_id, docId, UCSF id; and Train vs V."""
    ev = dp.evaluation_sets(os.path.join(_REPO_ROOT, dp.BENCH_ROOT), os.path.join(_REPO_ROOT, dp.LOSSY_ROOT),
                            tuple(os.path.join(_REPO_ROOT, r) for r in dp.RL_BENCH_ROOTS),
                            os.path.join(_REPO_ROOT, dp.CALIBRATION_IDS))
    records = {part: {task: [s for s in _manifest(part)["samples"] if s["task"] == task] for task in dp.TASKS} for part in dp.PARTS}
    images = dict(ev["images"]["sqa"])
    parts_of = {}
    for part in dp.PARTS:
        for s in records[part]["sqa"]:
            with open(os.path.join(DATA_ROOT, s["image_file"]), "rb") as f:
                images[s["image_sha256"]] = f.read()
            parts_of[s["image_sha256"]] = part
    visual = lp.visual_groups(images, dp.VISUAL_TOLERANCE)
    checked = dp.disjointness_asserts(records, ev, visual_sqa=visual)
    assert checked["records"] == 6200
    eval_reps = {visual[sha] for sha in ev["images"]["sqa"]}
    rep_part = {}
    for sha, part in parts_of.items():
        assert visual[sha] not in eval_reps
        assert rep_part.setdefault(visual[sha], part) == part, "a Train picture and a V picture are one image"
    # every evaluation image hash and key, explicitly
    eval_hashes = {sha for hashes in ev["hashes"].values() for sha in hashes}
    all_sha = {s["image_sha256"] for part in dp.PARTS for s in _manifest(part)["samples"]}
    assert not all_sha & eval_hashes
    # two prompts share an image only when they are ScienceQA problems of one visual group in one
    # part (the registered "at most 2 per group"); every other prompt has its own image
    owners = {}
    for part in dp.PARTS:
        for s in _manifest(part)["samples"]:
            owners.setdefault(s["image_sha256"], []).append((part, s["task"], s["info"].get("image_group")))
    shared = [v for v in owners.values() if len(v) > 1]
    assert all(len(v) == 2 and v[0][1] == v[1][1] == "sqa" and v[0][0] == v[1][0] and v[0][2] == v[1][2] for v in shared), shared[:3]
    assert len(all_sha) == 6200 - len(shared)
    for part in dp.PARTS:
        for s in records[part]["coco"]:
            assert ("cocoid", int(s["id"])) not in ev["keys"]["coco"]
        for s in records[part]["textvqa"]:
            assert ("image_id", s["info"]["image_id"]) not in ev["keys"]["textvqa"]
        for s in records[part]["docvqa"]:
            for key in lp._docvqa_keys(s["info"]["docId"], s["info"]["ucsf_document_id"], s["image_sha256"]):
                if s["info"]["split"] == "train":
                    assert key not in ev["keys"]["docvqa"], key
        for s in records[part]["sqa"]:
            assert s["id"] not in ev["ppo_val_qids"] and s["id"] not in ev["calibration"]["sqa"]
    # the DocVQA validation split (all 5,349 rows) shares nothing with the train-split prompts
    if _manifest("train")["docvqa_source"] == "train":
        val_keys = set()
        for r in ev["docvqa_val_rows"]:
            val_keys.update(lp._docvqa_keys(r["docId"], r["ucsf_document_id"], r["image_sha256"]))
        for part in dp.PARTS:
            for s in records[part]["docvqa"]:
                assert not set(lp._docvqa_keys(s["info"]["docId"], s["info"]["ucsf_document_id"], s["image_sha256"])) & val_keys


def test_templates_match_bench():
    """The user turn, the rendered prompt and the decoded image of a record are what the bench
    builder (motivation.data.PromptSet of the same prompt style / pipeline) makes of it."""
    import numpy as np

    ps = dp.load("train", DATA_ROOT)
    assert len(ps) == 6000 and ps.name == "train"
    for task in dp.TASKS:
        i = next(i for i in range(len(ps)) if ps.task(i) == task)
        record = ps._samples[i]
        bench_like = md.PromptSet(dp.BENCH_OF[task], DATA_ROOT, [record])
        assert bench_like.spec.prompt_style == dp.PROMPT_STYLES[task] and bench_like.spec.image_pipeline == dp.IMAGE_PIPELINES[task]
        assert ps.examples(i) == bench_like.examples(0)
        assert ps.examples(i)[0]["content"][0]["text"] == md.SYSTEM_PROMPT
        user = ps.examples(i)[1]["content"]
        if task == "coco":
            assert user == [{"type": "text", "text": md.CAPTION_INSTRUCTION}, {"type": "image"}]
        elif task == "sqa":
            assert user[0]["text"] == md.scienceqa_user_text(record["problem"]) and user[0]["text"].endswith(md.SQA_ANSWER_INSTRUCTION)
        else:
            assert user == [{"type": "text", "text": record["question"]}, {"type": "text", "text": md.OCR_INSTRUCTION}, {"type": "image"}]
        assert ps.prompt_text(i, MODEL) == bench_like.prompt_text(0, MODEL)
        a, b = ps.image(i), bench_like.image(0)
        assert a.size == b.size and a.mode == b.mode and np.array_equal(np.asarray(a), np.asarray(b))
        assert [a.width, a.height] == record["image_size"] and a.mode == record["image_mode"]
        meta = ps.meta(i)
        assert meta["task"] == task and meta["set"] == "train" and meta["sample_id"] == record["sample_id"]
        inputs = ps.build_inputs(i, MODEL, device=None)
        ref = bench_like.build_inputs(0, MODEL, device=None)
        assert set(inputs.keys()) == set(ref.keys())
        assert all(np.array_equal(inputs[k].numpy(), ref[k].numpy()) for k in inputs.keys())
    # the probe is a view of Train
    probe = dp.load("probe", DATA_ROOT)
    assert len(probe) == 64 and probe.examples(0) == ps.examples(probe._samples[0]["train_index"])


def test_load_api():
    v = dp.load("v", DATA_ROOT, num_samples=10)
    assert len(v) == 10 and v.sample_ids() == [s["sample_id"] for s in _manifest("v")["samples"][:10]]
    for bad in (lambda: dp.load("nope", DATA_ROOT),):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("ValueError expected")
    tmp = tempfile.mkdtemp(prefix="drl_prompts_")
    try:
        try:
            dp.load("train", tmp)
        except md.DataNotPreparedError as e:
            assert "does not exist" in str(e)
        else:
            raise AssertionError("DataNotPreparedError expected")
        os.makedirs(dp.manifest_dir(tmp))
        shutil.copy(dp.manifest_path(DATA_ROOT, "v"), dp.manifest_path(tmp, "v"))
        try:
            dp.load("v", tmp)
        except md.DataNotPreparedError as e:
            assert "image file(s) missing" in str(e)
        else:
            raise AssertionError("DataNotPreparedError expected")
        assert len(dp.load("v", tmp, strict=False)) == 0
        assert dp.check(tmp, deep=False)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    # image facts of the first record of every set are what the processor receives
    for name in dp.SETS:
        record = _manifest(name)["samples"][0]
        facts = pd.image_facts(os.path.join(DATA_ROOT, record["image_file"]), dp.IMAGE_PIPELINES[record["task"]])
        assert {k: record[k] for k in facts} == facts


def test_no_title_change_on_import():
    """Importing prompts.py (fresh interpreter, isolated mode) imports neither setproctitle nor torch."""
    code = ("import sys; sys.path.insert(0, %r); import vispec.drafter_rl.prompts; "
            "assert 'setproctitle' not in sys.modules, 'setproctitle imported'; "
            "assert 'torch' not in sys.modules, 'torch imported'; print('ok')" % _REPO_ROOT)
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=300)
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr[-2000:]


if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(_run_tests(globals(), sys.argv[1:]))
