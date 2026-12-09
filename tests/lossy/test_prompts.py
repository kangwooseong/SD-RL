"""CPU checks of vispec/lossy/prompts.py and of the prepared sets under vispec_data/lossy_sets.

Needs the prepared data (python -m vispec.lossy.prompts --prepare all), the benchmark manifests
(vispec_data/bench_data), the Hugging Face cache (ScienceQA / DocumentVQA validation, the LLaVA
processor) and the COCO annotations; nothing is downloaded. Run from the repository root
(about a minute, CPU only):
    CUDA_VISIBLE_DEVICES="" .venv/bin/python -m tests.lossy.test_prompts
Some tests only (substring match):
    CUDA_VISIBLE_DEVICES="" .venv/bin/python -m tests.lossy.test_prompts disjoint
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ.setdefault(_var, "1")  # the tests never use the network

import contextlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import traceback  # noqa: E402

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from vispec.lossy import prompts as lp  # noqa: E402
from vispec.motivation import data as md  # noqa: E402
from vispec.motivation import prepare_data as pd  # noqa: E402

DATA_ROOT = os.path.join(_REPO_ROOT, lp.DEFAULT_ROOT)
BENCH_ROOT = os.path.join(_REPO_ROOT, md.DEFAULT_DATA_ROOT)
BENCH_SETS = ("sqa", "textvqa", "docvqa", "coco_caption")
MODEL = "llava-hf/llava-v1.6-vicuna-7b-hf"
# benchmark dataset with the same prompt style and image pipeline as each non-LEA format
SAME_AS_BENCHMARK = {"ale": "sqa", "explain": "chartqa", "caption": "coco_caption"}
EXPECTED_SETS = {
    "sqa_lea_smoke": ("sqa", "lea", "smoke", 50),
    "sqa_lea_dev": ("sqa", "lea", "dev", 400),
    "sqa_lea_test": ("sqa", "lea", "test", 1000),
    "sqa_ale_smoke": ("sqa", "ale", "smoke", 50),
    "sqa_ale_test": ("sqa", "ale", "test", 300),
    "docvqa_dev": ("docvqa", "explain", "dev", 250),
    "docvqa_test": ("docvqa", "explain", "test", 400),
    "coco17_dev": ("coco17", "caption", "dev", 150),
    "coco17_test": ("coco17", "caption", "test", 300),
}
_cache = {}


def _cached(key, make):
    if key not in _cache:
        _cache[key] = make()
    return _cache[key]


def _manifest(family):
    return _cached(("manifest", family), lambda: lp.read_manifest(DATA_ROOT, family))


def _bench(name):
    return _cached(("bench", name), lambda: md.read_manifest(BENCH_ROOT, name)["samples"])


def _set(name):
    return _cached(("set", name), lambda: lp.load(name, DATA_ROOT))


def _records(family):
    """All records of the family's parts, as (part, record)."""
    return [(part, r) for part, records in _manifest(family)["splits"].items() for r in records]


def _indices(ps):
    return sorted({0, len(ps) // 2, len(ps) - 1})


# --------------------------------------------------------------------------- registry
def test_registry():
    assert {name: tuple(spec) for name, spec in lp.SETS.items()} == EXPECTED_SETS
    for name, spec in lp.SETS.items():
        assert lp.family_of(name) == spec.family
        assert spec.split in dict(lp.SPLITS[spec.family]) and spec.format in lp.PROMPT_STYLES
    assert {name: dict(parts) for name, parts in lp.SPLITS.items()} == {
        "sqa": {"smoke": 50, "dev": 400, "test": 1000},
        "docvqa": {"dev": 250, "test": 400},
        "coco17": {"dev": 150, "test": 300},
    }
    for name in md.DATASET_NAMES:
        assert lp.family_of(name) == name
    for bad in (lambda: lp.family_of("sqa_lea_val"), lambda: lp.load("nope", DATA_ROOT),
                lambda: lp.load("sqa_lea_smoke", DATA_ROOT, num_samples=51),
                lambda: lp.load("sqa_lea_smoke", DATA_ROOT, num_samples=0)):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("ValueError expected")


# --------------------------------------------------------------------------- manifests
def test_manifests_consistent():
    for family in lp.FAMILIES:
        manifest = _manifest(family)
        assert manifest is not None, f"run python -m vispec.lossy.prompts --prepare {family}"
        problems = lp.check_family(family, DATA_ROOT, deep=True)  # counts, sizes, SHA-256, unique ids
        assert not problems, problems[:3]
        parts = manifest["splits"]
        assert list(parts) == [part for part, _ in lp.SPLITS[family]]
        assert manifest["num_samples"] == {
            **{part: len(records) for part, records in parts.items()},
            "sealed": len(manifest["sealed"]),
            "excluded": len(manifest["excluded"]),
        }
        ids = [r["sample_id"] for records in parts.values() for r in records]
        assert len(set(ids)) == len(ids) and all(isinstance(i, str) for i in ids)
        for part, records in parts.items():
            assert manifest["ids_digest"][part] == md.ids_digest([r["sample_id"] for r in records])
            assert [r["index"] for r in records] == list(range(len(records)))
            assert all(r["image_file"].startswith("images/") for r in records)
            # what the processor receives is what the manifest says (first record of every part)
            record = records[0]
            facts = pd.image_facts(os.path.join(DATA_ROOT, family, record["image_file"]), lp.IMAGE_PIPELINES[family])
            assert {k: record[k] for k in facts} == facts, (family, part, record["sample_id"])
        bench_ids = [s["sample_id"] for s in _bench(lp.BENCHMARK[family])][: md.UPSTREAM_NUM_SAMPLES]
        assert manifest["benchmark"] == {
            "dataset": lp.BENCHMARK[family], "num_samples": 100, "ids_digest": md.ids_digest(bench_ids)
        }, "the benchmark set changed after the selection"


def test_parts_disjoint_within_family():
    keys = {
        "sqa": lambda r: {("image", r["image_sha256"]), ("qid", r["sample_id"])},
        "docvqa": lambda r: {("doc", r["info"]["docId"]), ("ucsf", r["info"]["ucsf_document_id"]),
                             ("image", r["image_sha256"]), ("question", r["sample_id"])},
        "coco17": lambda r: {("image_id", r["info"]["image_id"]), ("image", r["image_sha256"])},
    }
    for family in lp.FAMILIES:
        owner = {}
        for part, record in _records(family):
            for key in keys[family](record):
                assert owner.setdefault(key, part) == part, (family, key, owner[key], part)
        manifest = _manifest(family)
        in_parts = {r["sample_id"] for _, r in _records(family)}
        assert not in_parts & set(manifest["sealed"]) and not in_parts & set(manifest["excluded"])
        assert not set(manifest["sealed"]) & set(manifest["excluded"])
        # no sample id occurs twice across the parts
        assert len(in_parts) == sum(n for part, n in lp.SPLITS[family])


def test_disjoint_from_benchmark():
    bench_hashes = {s["image_sha256"] for name in BENCH_SETS for s in _bench(name)}
    for family in lp.FAMILIES:
        hashes = {r["image_sha256"] for _, r in _records(family)}
        assert not hashes & bench_hashes, (family, sorted(hashes & bench_hashes)[:3])
    sqa = {s["sample_id"] for s in _bench("sqa")}
    assert not sqa & {r["sample_id"] for _, r in _records("sqa")}
    bench = _bench("docvqa")
    for field in ("questionId", "docId", "ucsf_document_id"):
        used = {s["info"][field] for s in bench}
        assert not used & {r["info"][field] for _, r in _records("docvqa")}, field
    cocoids = {s["info"]["cocoid"] for s in _bench("coco_caption")}
    assert not cocoids & {r["info"]["image_id"] for _, r in _records("coco17")}
    # the exclusions are real: some candidates did share keys with the benchmark
    assert {family: len(_manifest(family)["excluded"]) > 0 for family in lp.FAMILIES} == dict.fromkeys(lp.FAMILIES, True)


# --------------------------------------------------------------------------- selection
def _sources():
    """Re-run the selection of every family from its sources: {family: (selection, keys, source)},
    source = {sample id: the source row / problem / image its record is made of}."""

    def make():
        out = {}
        problems, rows = lp.read_sqa_val(with_bytes=True)
        visual = lp.sqa_visual_groups(rows, _bench("sqa"), BENCH_ROOT)
        out["sqa"] = (
            lp.select_sqa(rows, _bench("sqa"), visual),
            {r["qid"]: {("image", visual[r["image_sha256"]])} for r in rows},
            {r["qid"]: dict(problems[r["qid"]], row=r["row"], image_sha256=r["image_sha256"],
                            image_group=visual[r["image_sha256"]]) for r in rows},
        )
        rows = lp.read_docvqa_val()
        keys = {str(r["questionId"]): set(lp._docvqa_keys(r["docId"], r["ucsf_document_id"], r["image_sha256"]))
                for r in rows}
        out["docvqa"] = (lp.select_docvqa(rows, _bench("docvqa")), keys, {str(r["questionId"]): r for r in rows})
        images, _ = lp.read_coco_annotations(os.path.join(DATA_ROOT, "coco17", "annotations"))
        out["coco17"] = (lp.select_coco17(images, _bench("coco_caption")), {str(i["id"]): {i["id"]} for i in images},
                         {str(i["id"]): i for i in images})
        return out

    return _cached("sources", make)


def test_selection_deterministic():
    for family, (selection, keys, _) in _sources().items():
        manifest = _manifest(family)
        got = {part: [r["sample_id"] for r in records] for part, records in manifest["splits"].items()}
        assert got == selection["splits"], f"{family}: the parts differ from a fresh selection"
        assert manifest["sealed"] == selection["sealed"] and manifest["excluded"] == selection["excluded"]
        # every candidate is accounted for once, and no group straddles two buckets
        bucket = {s: part for part, ids in got.items() for s in ids}
        bucket.update({s: "sealed" for s in manifest["sealed"]})
        bucket.update({s: "excluded" for s in manifest["excluded"]})
        assert set(bucket) == set(keys) and len(bucket) == len(keys)
        for group in lp.group_samples(list(keys), keys):
            assert len({bucket[s] for s in group}) == 1, (family, group[:5])
    assert len(_sources()["sqa"][1]) == 2097  # ScienceQA val problems with an image


def test_assign_splits_synthetic():
    rng = random.Random(7)
    groups = [[f"g{g}s{k}" for k in range(rng.choice((1, 1, 1, 2, 3, 5)))] for g in range(60)]
    splits = (("a", 20), ("b", 30))
    parts, sealed = lp.assign_splits(groups, splits)
    assert {p: len(ids) for p, ids in parts.items()} == {"a": 20, "b": 30}
    where = {s: p for p, ids in parts.items() for s in ids}
    where.update({s: "sealed" for s in sealed})
    assert sorted(where) == sorted(s for g in groups for s in g)
    assert all(len({where[s] for s in g}) == 1 for g in groups)
    assert lp.assign_splits(groups, splits) == (parts, sealed)
    assert lp.assign_splits(groups, splits, seed=1) != (parts, sealed)
    try:
        lp.assign_splits(groups[:5], splits)
    except ValueError:
        pass
    else:
        raise AssertionError("ValueError expected when the parts cannot be filled")
    # transitive grouping and benchmark exclusion
    keys = {"a": [1], "b": [1, 2], "c": [2], "d": [3], "e": [4]}
    assert lp.group_samples(list(keys), keys) == [["a", "b", "c"], ["d"], ["e"]]
    selection = lp.select(list(keys), keys, {2}, (("x", 1),))
    assert selection["excluded"] == ["a", "b", "c"] and selection["num_groups"] == 2
    assert sorted(selection["splits"]["x"] + selection["sealed"]) == ["d", "e"]


def _png(array, mode=None):
    import PIL.Image

    buffer = io.BytesIO()
    PIL.Image.fromarray(array, mode).save(buffer, format="PNG")
    return buffer.getvalue()


def test_visual_groups_synthetic():
    import numpy as np

    base = np.random.default_rng(0).integers(64, 192, (12, 20, 3), dtype=np.uint8)
    base[0, 0, 0] = base[5, 7, 1] = 100

    def edit(y, x, c, value):
        array = base.copy()
        array[y, x, c] = value
        return array

    gray = (np.arange(12 * 20) % 251).astype(np.uint8).reshape(12, 20)
    images = {
        "a": _png(base),
        "b": _png(edit(0, 0, 0, 164)),  # 64 from a (the tolerance): one image
        "c": _png(edit(0, 0, 0, 228)),  # 128 from a but 64 from b: one image through b
        "d": _png(edit(5, 7, 1, 165)),  # 65 from a, 65 from b
        "e": _png(base),  # a's bytes under another name
        "f": _png(base[:, :-1].copy()),  # another size
        "g": _png(gray, "L"),  # compared as RGB, like the LLaVA processor sees it
        "h": _png(np.repeat(gray[:, :, None], 3, axis=2)),
    }
    expected = {"a": "a", "b": "a", "c": "a", "d": "d", "e": "a", "f": "f", "g": "g", "h": "g"}
    assert lp.visual_groups(images) == expected
    assert lp.visual_groups(dict(reversed(list(images.items())))) == expected  # smallest name, any order
    assert lp.visual_groups(images, tolerance=63) == dict(expected, b="b", c="c")


def test_visually_disjoint():
    """No image of a part is a copy (bytes or re-rendering, visual_groups) of an image of another
    part, of another family or of any benchmark set."""
    images, buckets = {}, {}
    for name in BENCH_SETS:
        for s in _bench(name):
            with open(os.path.join(BENCH_ROOT, name, s["image_file"]), "rb") as f:
                images[s["image_sha256"]] = f.read()
            buckets.setdefault(s["image_sha256"], set()).add(f"benchmark {name}")
    for family in lp.FAMILIES:
        for part, record in _records(family):
            if record["image_sha256"] not in images:
                with open(os.path.join(DATA_ROOT, family, record["image_file"]), "rb") as f:
                    images[record["image_sha256"]] = f.read()
            buckets.setdefault(record["image_sha256"], set()).add(f"{family} {part}")
    spanning = {}
    for sha, representative in lp.visual_groups(images).items():
        spanning.setdefault(representative, set()).update(buckets[sha])
    spanning = [sorted(b) for b in spanning.values() if len(b) > 1]
    assert not spanning, (len(spanning), spanning[:5])
    # byte-different copies that a byte-level grouping split: 16187 copies the image of benchmark
    # problem 645 (21 pixels differ), 340 and 1812 are one world map
    sqa = _manifest("sqa")
    bucket = {r["sample_id"]: part for part, r in _records("sqa")}
    bucket.update({s: "sealed" for s in sqa["sealed"]})
    bucket.update({s: "excluded" for s in sqa["excluded"]})
    assert bucket["16187"] == "excluded" and bucket["340"] == bucket["1812"]


def test_records_match_sources():
    """Every record holds what its source row says (problem, answer, options, image, ...)."""
    sources = {family: source for family, (_, _, source) in _sources().items()}
    for _, r in _records("sqa"):
        p, info = sources["sqa"][r["sample_id"]], r["info"]
        assert r["problem"] == {k: p[k] for k in ("question", "choices", "answer", "hint", "lecture", "solution")}
        assert (r["question"], r["row"], r["image_sha256"]) == (p["question"], p["row"], p["image_sha256"])
        assert len(p["choices"]) <= len(md.SQA_OPTIONS) and info["choices"] == p["choices"]
        assert info["options"] == dict(zip(md.SQA_OPTIONS, p["choices"])) and info["answer"] == md.SQA_OPTIONS[p["answer"]]
        assert info["image_group"] == p["image_group"], r["sample_id"]
        assert all(info[k] == p[k] for k in ("subject", "topic", "category", "skill", "grade", "task"))
    for _, r in _records("docvqa"):
        row = sources["docvqa"][r["sample_id"]]
        assert (r["question"], r["row"], r["image_sha256"]) == (row["question"], row["row"], row["image_sha256"])
        assert r["info"] == {k: row[k] for k in lp.DOCVQA_FIELDS if k != "question"}
    for _, r in _records("coco17"):
        image = sources["coco17"][r["sample_id"]]
        assert r["row"] == image["row"] and r["info"] == {
            "image_id": image["id"], "file_name": image["file_name"], "objects": image["objects"],
            "captions": image["captions"],
        }


# --------------------------------------------------------------------------- prompts
def test_lea_ale_only_instruction_differs():
    ale_instruction, lea_instruction = md.SQA_ANSWER_INSTRUCTION, lp.SQA_LEA_INSTRUCTION
    assert ale_instruction != lea_instruction and lea_instruction.endswith("Answer:")
    for _, record in _records("sqa"):
        problem = record["problem"]
        ale = md.scienceqa_user_text(problem)
        assert lp.sqa_user_text(problem, "ale") == ale and ale.endswith(ale_instruction)
        lea = lp.sqa_user_text(problem, "lea")
        assert lea == ale[: -len(ale_instruction)] + lea_instruction, record["sample_id"]
        assert lp.user_content("ale", record) == md.user_content("scienceqa", record)
    for lea_name, ale_name in (("sqa_lea_smoke", "sqa_ale_smoke"), ("sqa_lea_test", "sqa_ale_test")):
        lea, ale = _set(lea_name), _set(ale_name)
        assert ale.sample_ids() == lea.sample_ids()[: len(ale)]
        for i in range(len(ale)):
            assert ale.image_path(i) == lea.image_path(i)
            e_lea, e_ale = lea.examples(i), ale.examples(i)
            assert e_lea[0] == e_ale[0]
            assert [p["type"] for p in e_lea[1]["content"]] == [p["type"] for p in e_ale[1]["content"]] == ["text", "image"]
            assert e_lea[1]["content"][0]["text"].replace(lea_instruction, ale_instruction) == e_ale[1]["content"][0]["text"]
            m_lea, m_ale = lea.meta(i), ale.meta(i)
            assert {k: v for k, v in m_lea.items() if k not in ("dataset", "format")} == {
                k: v for k, v in m_ale.items() if k not in ("dataset", "format")
            }


def test_examples_instruction_meta():
    required = {
        "sqa": ("question", "choices", "options", "answer", "image_sha256"),
        "docvqa": ("question", "answers", "docId"),
        "coco17": ("image_id", "file_name", "objects", "captions"),
    }
    for name, spec in lp.SETS.items():
        ps = _set(name)
        assert len(ps) == spec.size and ps.name == name and ps.family == spec.family
        for i in _indices(ps):
            examples = ps.examples(i)
            assert [m["role"] for m in examples] == ["system", "user"]
            assert examples[0]["content"] == [{"type": "text", "text": md.SYSTEM_PROMPT}]
            content = examples[1]["content"]
            assert content[-1] == {"type": "image"} and sum(p["type"] == "image" for p in content) == 1
            texts = [p["text"] for p in content if p["type"] == "text"]
            assert ps.instruction(i) == "\n".join(texts)
            meta = ps.meta(i)
            json.dumps(meta)
            assert (meta["dataset"], meta["sample_id"], meta["index"]) == (name, ps.sample_id(i), i)
            assert (meta["family"], meta["format"], meta["split"]) == (spec.family, spec.format, spec.split)
            assert all(key in meta for key in required[spec.family]), (name, sorted(meta))
            if spec.format == "lea":
                assert ps.instruction(i).startswith("Question: ") and ps.instruction(i).endswith(lp.SQA_LEA_INSTRUCTION)
            elif spec.format == "ale":
                assert ps.instruction(i).endswith(md.SQA_ANSWER_INSTRUCTION)
            elif spec.format == "explain":
                assert ps.instruction(i) == meta["question"] + "\n" + md.EXPLAIN_INSTRUCTION
            else:
                assert ps.instruction(i) == md.CAPTION_INSTRUCTION
            if spec.family == "sqa":
                assert meta["options"] == dict(zip(md.SQA_OPTIONS, meta["choices"])) and meta["answer"] in meta["options"]
            if spec.family == "docvqa":
                assert isinstance(meta["answers"], list) and meta["answers"] and isinstance(meta["docId"], int)
            if spec.family == "coco17":
                assert meta["file_name"] == f"{meta['image_id']:012d}.jpg" and meta["sample_id"] == str(meta["image_id"])
                assert meta["objects"] and len(meta["captions"]) >= 5
            examples_again, images = ps.messages(i)
            assert examples_again == examples and len(images) == 1
            assert [images[0].width, images[0].height] == meta["image_size"] and images[0].mode == meta["image_mode"]


def test_build_inputs_cpu():
    """One sample per set: CPU tensors; the same tensors as motivation.data.PromptSet for the
    benchmark style of the format; LEA = ALE with the instruction exchanged."""
    import torch

    for name, spec in lp.SETS.items():
        ps = _set(name)
        inputs = ps.build_inputs(0, MODEL, device=None)
        assert set(inputs) >= {"input_ids", "attention_mask", "pixel_values", "image_sizes"}
        assert all(v.device.type == "cpu" for v in inputs.values())
        text = ps.prompt_text(0, MODEL)
        assert text.startswith(md.SYSTEM_PROMPT) and text.rstrip().endswith("ASSISTANT:")
        for part in ps.examples(0)[1]["content"]:
            if part["type"] == "text":
                assert part["text"] in text, (name, part["text"][:60])
        record = _manifest(spec.family)["splits"][spec.split][0]
        benchmark = md.PromptSet(SAME_AS_BENCHMARK.get(spec.format, "sqa"), ps.root, [record])
        assert benchmark.spec.image_pipeline == ps.spec.image_pipeline
        reference = benchmark.build_inputs(0, MODEL, device=None)
        assert set(reference) == set(inputs)
        if spec.format == "lea":  # the benchmark ALE prompt of the same problem, instruction exchanged
            ale_text = benchmark.prompt_text(0, MODEL)
            assert text == ale_text.replace(md.SQA_ANSWER_INSTRUCTION, lp.SQA_LEA_INSTRUCTION) != ale_text
            assert all(torch.equal(inputs[k], reference[k]) for k in ("pixel_values", "image_sizes"))
            continue
        assert benchmark.spec.prompt_style == ps.spec.prompt_style
        assert all(torch.equal(inputs[k], reference[k]) for k in inputs), name


def test_load_prefix_and_not_prepared():
    full = _set("sqa_lea_test")
    assert lp.load("sqa_lea_test", DATA_ROOT, num_samples=7).sample_ids() == full.sample_ids()[:7]
    assert _set("sqa_ale_smoke").sample_ids() == _set("sqa_lea_smoke").sample_ids()
    assert _set("sqa_lea_smoke").manifest["family"] == "sqa" and "splits" not in _set("sqa_lea_smoke").manifest
    with tempfile.TemporaryDirectory() as tmp:
        try:
            lp.load("coco17_dev", tmp)
        except md.DataNotPreparedError as e:
            assert "--prepare coco17" in str(e)
        else:
            raise AssertionError("DataNotPreparedError expected")
        # manifest without its image files
        os.makedirs(os.path.join(tmp, "coco17"))
        shutil.copy(lp.manifest_path(DATA_ROOT, "coco17"), lp.manifest_path(tmp, "coco17"))
        try:
            lp.load("coco17_dev", tmp)
        except md.DataNotPreparedError as e:
            assert "image file(s) missing" in str(e)
        else:
            raise AssertionError("DataNotPreparedError expected")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            empty = lp.load("coco17_dev", tmp, strict=False)
        assert len(empty) == 0 and "WARNING" in err.getvalue()


# --------------------------------------------------------------------------- driver
def main(argv):
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    if argv:
        tests = [(k, v) for k, v in tests if any(a in k for a in argv)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}")
            traceback.print_exc()
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
