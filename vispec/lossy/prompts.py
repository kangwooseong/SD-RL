"""Prompt sets of the lossy-acceptance kill test, disjoint from the 100-prompt benchmark.

The benchmark prompts (vispec_data/bench_data, vispec/motivation/data.py) stay a clean, sealed
evaluation: no problem, image or document of theirs is used here. Three families, each split
once (seed 0) into disjoint parts; what no part takes is "sealed" (listed, never used):

  family  source                                       one group (never split)          parts
  ------  -------------------------------------------  -------------------------------  ----------------------------
  sqa     ScienceQA "val" problems with an image        problems with the same image:    smoke 50, dev 400, test 1000
          (2097): problems.json + the image bytes of    equal bytes or a re-rendered
          derek-thomas/ScienceQA "validation"           copy (visual_groups)
  docvqa  HuggingFaceM4/DocumentVQA "validation"        questions that share a docId,    dev 250, test 400
          (5349 questions)                              a UCSF document or an image
  coco17  COCO val2017 images with >= 1 instance        one image                        dev 150, test 300
          annotation (4952)

A group that shares a key with the 100 benchmark prompts of its family (sqa: an image, by
visual_groups; docvqa: a docId, UCSF document or image; coco17: a COCO image id) is excluded
altogether. ScienceQA holds many re-rendered copies of one picture (the same map, table or
diagram a few anti-aliased pixels apart): their SHA-256 differ, so byte identity alone would put
copies of one image into two parts or next to a benchmark prompt.

assign_splits: the groups are visited in random.Random(0) order and each goes to the first part
that still has room for all of it (else it is sealed); every part ends exactly full. Inside a
part the samples are permuted once more (random.Random("0:<part>")), so that every prefix of a
part is a random sample of it.

  set            family  format   user turn                                                prompts
  -------------  ------  -------  -------------------------------------------------------  -----------------
  sqa_lea_smoke  sqa     lea      QCM text + 'Please explain your reasoning step by step   smoke
  sqa_lea_dev                     first. At the end, write your final answer as "The       dev
  sqa_lea_test                    answer is (X)." ...' (answer last)                       test
  sqa_ale_smoke  sqa     ale      the benchmark ScienceQA prompt (QCM-ALE, answer first)   smoke
  sqa_ale_test                                                                             first 300 of test
  docvqa_dev     docvqa  explain  question + "Please answer with an explanation."          dev
  docvqa_test                                                                              test
  coco17_dev     coco17  caption  the benchmark caption prompt                             dev
  coco17_test                                                                              test

Both ScienceQA formats come from the same scienceqa_prompt helpers, so for one problem they
differ only in the instruction. Images take the benchmark paths of motivation.data.decode_image:
the parquet bytes ("datasets_bytes", PIL mode as decoded) for sqa and docvqa, the val2017 JPEG
("datasets_path") for coco17.

Files: <root>/<family>/manifest.json + <root>/<family>/images/, written by

  python -m vispec.lossy.prompts --prepare all   # sqa, docvqa: Hugging Face cache only (offline);
                                                 # coco17: downloads its 450 images
  python -m vispec.lossy.prompts --check         # verify only, no network

coco17 reads <root>/coco17/annotations/{instances,captions}_val2017.json, which this module
never downloads. load(name) reads only the manifest and the image files.
"""

import argparse
import glob
import hashlib
import io
import json
import os
import random
import re
import sys
import time
import traceback
from collections import namedtuple

from ..motivation import data as md
from ..rl.data import SCIENCEQA_REVISION

DEFAULT_ROOT = "vispec_data/lossy_sets"
MANIFEST_NAME = "manifest.json"
MANIFEST_VERSION = 1
SEED = 0

# parts of every family, in fill order: (part, number of samples); the rest is sealed
SPLITS = {
    "sqa": (("smoke", 50), ("dev", 400), ("test", 1000)),
    "docvqa": (("dev", 250), ("test", 400)),
    "coco17": (("dev", 150), ("test", 300)),
}
FAMILIES = tuple(SPLITS)
IMAGE_PIPELINES = {"sqa": "datasets_bytes", "docvqa": "datasets_bytes", "coco17": "datasets_path"}
BENCHMARK = {"sqa": "sqa", "docvqa": "docvqa", "coco17": "coco_caption"}  # benchmark set each family avoids
# visual_groups: two images of one size are one image when no RGB value differs by more than this.
# Re-rendered ScienceQA copies differ by <= 64 (anti-aliasing, a header shade); the same base map
# with another state highlighted differs by >= 88, changed text by up to 255.
VISUAL_TOLERANCE = 64

# set name -> family, prompt format, part, number of prompts (a prefix of the part)
SetSpec = namedtuple("SetSpec", "family format split size")
SETS = {
    "sqa_lea_smoke": SetSpec("sqa", "lea", "smoke", 50),
    "sqa_lea_dev": SetSpec("sqa", "lea", "dev", 400),
    "sqa_lea_test": SetSpec("sqa", "lea", "test", 1000),
    "sqa_ale_smoke": SetSpec("sqa", "ale", "smoke", 50),
    "sqa_ale_test": SetSpec("sqa", "ale", "test", 300),
    "docvqa_dev": SetSpec("docvqa", "explain", "dev", 250),
    "docvqa_test": SetSpec("docvqa", "explain", "test", 400),
    "coco17_dev": SetSpec("coco17", "caption", "dev", 150),
    "coco17_test": SetSpec("coco17", "caption", "test", 300),
}
assert all(s.size <= dict(SPLITS[s.family])[s.split] for s in SETS.values())

# prompt style of every format; "lea" is new, the others are styles of motivation.data
PROMPT_STYLES = {"ale": "scienceqa", "lea": "scienceqa_lea", "explain": "explain", "caption": "caption"}
# Answer-last instruction, chosen on 50 smoke problems with lossless ViSpec (<root>/sqa/smoke_lea.json;
# vispec_data/lossy/kt/PREREG.md, change 1) for the longest reasoning of the wordings tried. Scored
# with metrics.score_family("sqa_lea"): parsed 98%, accuracy 52% (ALE 64%), median output 159 tokens.
# 'Please explain your reasoning first, and then finish your answer with "The answer is (X)." ...':
# 100%, 56%, 113 tokens. 'Please answer with an explanation first. Your answer should end with ...':
# 100%, 48%, 24 tokens, the letter often comes first (not answer-last).
SQA_LEA_INSTRUCTION = (
    'Please explain your reasoning step by step first. At the end, write your final answer as "The answer is (X)." '
    "where X is the letter of the correct option. Answer:"
)
SQA_INSTRUCTIONS = {"ale": md.SQA_ANSWER_INSTRUCTION, "lea": SQA_LEA_INSTRUCTION}

# sources
SCIENCEQA_VAL = {
    "repo": "derek-thomas/ScienceQA",
    "revision": SCIENCEQA_REVISION,
    "split": "validation",
    "prefix": "data/validation-",
}
DOCVQA_VAL = md.HF_SOURCES["docvqa"]  # the revision the benchmark was selected on
# fields of problems.json that the Hugging Face ScienceQA rows also have
SQA_SHARED_FIELDS = (
    "question", "choices", "answer", "hint", "task", "grade", "subject", "topic", "category", "skill", "lecture",
    "solution",
)
DOCVQA_FIELDS = (
    "questionId", "question", "question_types", "docId", "ucsf_document_id", "ucsf_document_page_no", "answers",
)
COCO_ANNOTATIONS = ("instances_val2017.json", "captions_val2017.json")
COCO_IMAGE_URL = "http://images.cocodataset.org/val2017/{file_name}"
COCO_FETCH_ROUNDS = 3  # rounds of fetch_images; each retries only the images still missing


def log(message):
    print(f"[lossy.prompts] {message}", flush=True)


def get_set(name):
    if name not in SETS:
        raise ValueError(f"unknown prompt set '{name}', choose from {', '.join(SETS)}")
    return SETS[name]


def family_of(name):
    """Family of a set of SETS ("sqa", "docvqa" or "coco17"); a benchmark dataset of
    motivation.data is its own family. Not a metrics.score name for the sets: metrics.score("sqa")
    reads the FIRST "answer is" letter, which is wrong for answer-last outputs; kill-test sets are
    scored with metrics.score_family(f"sqa_{format}" for sqa, else the family)."""
    if name in md.SPECS:
        return name
    return get_set(name).family


# ---------------------------------------------------------------------------------------
# prompts
# ---------------------------------------------------------------------------------------
def sqa_user_text(problem, fmt):
    """User text of a ScienceQA problem in format "ale" or "lea": the zero-shot QCM input of
    scienceqa_prompt.create_one_example (no caption, options A..E) with its "Answer:" replaced
    by the instruction of the format, the recipe of motivation.data.scienceqa_user_text. "ale"
    is the benchmark text; "lea" differs from it only in the instruction."""
    from ..evaluation import scienceqa_prompt as sp

    problem = dict(problem, caption="")
    options = list(md.SQA_OPTIONS)
    qcm = sp.create_one_example(
        md.SQA_PROMPT_FORMAT,  # input QCM; the output part of a test example is "Answer:" in every format
        sp.get_question_text(problem),
        sp.get_context_text(problem, False),
        sp.get_choice_text(problem, options),
        sp.get_answer(problem, options),
        sp.get_lecture_text(problem),
        sp.get_solution_text(problem),
        test_example=True,
    )
    return qcm.replace("Answer:", SQA_INSTRUCTIONS[fmt])


def user_content(fmt, sample):
    """Content list of the user turn of a manifest sample in a format of SETS. "ale",
    "explain" and "caption" are exactly motivation.data.user_content of the benchmark."""
    if fmt == "lea":
        return [{"type": "text", "text": sqa_user_text(sample["problem"], "lea")}, {"type": "image"}]
    return md.user_content(PROMPT_STYLES[fmt], sample)


# ---------------------------------------------------------------------------------------
# selection: pure functions of the source metadata, no I/O
# ---------------------------------------------------------------------------------------
def group_samples(ids, keys):
    """Groups of samples that share a key, transitively (connected components).

    ids   sample ids in source order (unique)
    keys  {sample id: hashable keys}
    Returns lists of sample ids in source order, ordered by their first sample."""
    parent = {s: s for s in ids}

    def root(s):
        while parent[s] != s:
            parent[s] = parent[parent[s]]
            s = parent[s]
        return s

    owner = {}
    for s in ids:
        for key in keys[s]:
            if key in owner:
                parent[root(s)] = root(owner[key])
            else:
                owner[key] = s
    groups = {}
    for s in ids:
        groups.setdefault(root(s), []).append(s)
    return list(groups.values())


def assign_splits(groups, splits, seed=SEED):
    """Deterministic grouped split: the groups are visited in random.Random(seed) order and
    each goes to the first part (in `splits` order) that still has room for all of it, or is
    sealed when none has. Inside a part the samples are then permuted with
    random.Random(f"{seed}:{part}"), so that every prefix of a part is a random sample of it.

    groups  lists of sample ids in a fixed order; a group never straddles two parts
    splits  ((part, number of samples), ...)
    Returns ({part: [ids]}, sealed ids in visiting order). ValueError when a part cannot be
    filled exactly."""
    order = list(range(len(groups)))
    random.Random(seed).shuffle(order)
    room = dict(splits)
    parts = {part: [] for part, _ in splits}
    sealed = []
    for g in order:
        group = groups[g]
        part = next((p for p, _ in splits if room[p] >= len(group)), None)
        if part is None:
            sealed += group
        else:
            parts[part] += group
            room[part] -= len(group)
    short = {part: n for part, n in room.items() if n}
    if short:
        raise ValueError(f"not enough samples: parts still short of {short}")
    for part, ids in parts.items():
        random.Random(f"{seed}:{part}").shuffle(ids)
    return parts, sealed


def select(ids, keys, benchmark_keys, splits, seed=SEED):
    """Selection of one family: group the candidates (group_samples), drop every group with a
    key of a benchmark prompt, split the rest (assign_splits).

    Returns {"splits": {part: [ids]}, "sealed": [ids], "excluded": [ids], "num_groups": number
    of groups that were split}."""
    if len(set(ids)) != len(ids):
        raise ValueError("candidate sample ids are not unique")
    kept, excluded = [], []
    for group in group_samples(ids, keys):
        touches = any(key in benchmark_keys for s in group for key in keys[s])
        (excluded if touches else kept).append(group)
    parts, sealed = assign_splits(kept, splits, seed)
    return {"splits": parts, "sealed": sealed, "excluded": [s for g in excluded for s in g], "num_groups": len(kept)}


def _block_means(pixels, grid=32):
    """Means of the blocks of a (at most) grid x grid partition of an H x W x C array, flattened."""
    import numpy as np

    h, w = pixels.shape[:2]
    rows = np.arange(min(grid, h)) * h // min(grid, h)
    cols = np.arange(min(grid, w)) * w // min(grid, w)
    sums = np.add.reduceat(np.add.reduceat(pixels.astype(np.float64), rows, axis=0), cols, axis=1)
    counts = np.outer(np.diff(np.append(rows, h)), np.diff(np.append(cols, w)))
    return (sums / counts[:, :, None]).ravel()


def visual_groups(images, tolerance=VISUAL_TOLERANCE):
    """Images that are one image, transitively: same size and no RGB value (as the LLaVA
    processor converts them) more than `tolerance` apart. Equal bytes are trivially one image.

    images  {name: encoded image bytes}, names sortable (e.g. SHA-256 hex digests)
    Returns {name: the smallest name of its group}. Exact: two images within the tolerance
    have block means within it as well, so the block-mean prefilter never drops a pair."""
    import numpy as np
    import PIL.Image

    by_size = {}
    for name in sorted(images):
        with PIL.Image.open(io.BytesIO(images[name])) as image:
            by_size.setdefault(image.size, []).append(name)
    parent = {name: name for name in images}

    def root(name):
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    for names in by_size.values():
        if len(names) < 2:
            continue
        pixels = []
        for name in names:
            with PIL.Image.open(io.BytesIO(images[name])) as image:
                pixels.append(np.asarray(image.convert("RGB")))
        means = np.stack([_block_means(p) for p in pixels])
        for i in range(len(names) - 1):
            near = np.abs(means[i + 1:] - means[i]).max(axis=1) <= tolerance + 1e-6
            for j in i + 1 + np.flatnonzero(near):
                if (np.maximum(pixels[i], pixels[j]) - np.minimum(pixels[i], pixels[j])).max() <= tolerance:
                    a, b = root(names[i]), root(names[j])
                    parent[max(a, b)] = min(a, b)
    return {name: root(name) for name in images}


def select_sqa(rows, benchmark, visual):
    """sqa selection from read_sqa_val rows and the benchmark samples, grouped by image:
    visual = {image SHA-256: its visual_groups representative} of every candidate and benchmark
    image (sqa_visual_groups), so that byte-different copies of one image are one group."""
    keys = {r["qid"]: [("image", visual[r["image_sha256"]])] for r in rows}
    banned = {("image", visual[s["image_sha256"]]) for s in benchmark}
    return select([r["qid"] for r in rows], keys, banned, SPLITS["sqa"])


def _docvqa_keys(doc_id, ucsf_document_id, image_sha256):
    return [("doc", doc_id), ("ucsf", ucsf_document_id), ("image", image_sha256)]


def select_docvqa(rows, benchmark):
    """docvqa selection from read_docvqa_val rows and the benchmark samples. A group holds
    all questions of a UCSF document (all its pages, i.e. docIds) and of identical images."""
    keys = {str(r["questionId"]): _docvqa_keys(r["docId"], r["ucsf_document_id"], r["image_sha256"]) for r in rows}
    banned = set()
    for s in benchmark:
        banned.update(_docvqa_keys(s["info"]["docId"], s["info"]["ucsf_document_id"], s["image_sha256"]))
    return select([str(r["questionId"]) for r in rows], keys, banned, SPLITS["docvqa"])


def select_coco17(images, benchmark):
    """coco17 selection from the read_coco_annotations images (one group per image, ids in
    ascending order) and the benchmark coco_caption samples (excluded by COCO image id)."""
    ids = [str(image["id"]) for image in sorted(images, key=lambda image: image["id"])]
    keys = {i: [("image", int(i))] for i in ids}
    banned = {("image", int(s["info"]["cocoid"])) for s in benchmark}
    return select(ids, keys, banned, SPLITS["coco17"])


# ---------------------------------------------------------------------------------------
# sources (local files only)
# ---------------------------------------------------------------------------------------
def hf_parquet_files(source):
    """Parquet shards of a Hugging Face split in the local cache, in name order (the row order
    of load_dataset). Never downloads; DataNotPreparedError when a shard is missing."""
    from huggingface_hub import snapshot_download

    what = f"{source['repo']}@{source['revision']} \"{source['split']}\""
    hint = (
        f"fetch it with: huggingface-cli download --repo-type dataset {source['repo']} "
        f"--revision {source['revision']} --include '{source['prefix']}*'"
    )
    try:
        folder = snapshot_download(
            source["repo"], repo_type="dataset", revision=source["revision"], local_files_only=True
        )
    except Exception as e:  # not cached at all
        raise md.DataNotPreparedError(f"{what} is not in the Hugging Face cache ({type(e).__name__}); {hint}") from None
    files = sorted(glob.glob(os.path.join(folder, source["prefix"] + "*.parquet")))
    # shard names end in -<k>-of-<n>: all n of them have to be there
    numbers = [re.search(r"-(\d+)-of-(\d+)", os.path.basename(f)) for f in files]
    complete = bool(files) and all(numbers) and {int(m.group(2)) for m in numbers} == {len(files)}
    if not complete or sorted(int(m.group(1)) for m in numbers) != list(range(len(files))):
        raise md.DataNotPreparedError(f"{what}: incomplete in the Hugging Face cache ({len(files)} shard(s)); {hint}")
    return files


def read_sqa_val(scienceqa_dir=md.SCIENCEQA_DIR, with_bytes=False):
    """ScienceQA "val" problems that have an image, in pid_splits.json order.

    Row i of the Hugging Face "validation" split must be problem pid_splits["val"][i]: every
    field both sources have is compared, and both must agree on which problems have an image,
    before a row is trusted. Returns (problems, rows), rows = [{"qid", "row", "image_sha256"}]
    plus "image" (the parquet bytes) when with_bytes."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    with open(os.path.join(scienceqa_dir, "problems.json")) as f:
        problems = json.load(f)
    with open(os.path.join(scienceqa_dir, "pid_splits.json")) as f:
        qids = json.load(f)["val"]
    table = pa.concat_tables([pq.read_table(path) for path in hf_parquet_files(SCIENCEQA_VAL)])
    if table.num_rows != len(qids):
        raise RuntimeError(f"sqa: the Hugging Face validation split has {table.num_rows} rows, pid_splits.json {len(qids)}")
    for column in SQA_SHARED_FIELDS:
        for row, value in enumerate(table.column(column).to_pylist()):
            if problems[qids[row]][column] != value:
                raise RuntimeError(
                    f"sqa: row {row} of the Hugging Face validation split is not problem {qids[row]} of "
                    f"problems.json ('{column}' differs)"
                )
    rows = []
    for row, image in enumerate(table.column("image").to_pylist()):
        has_image = image is not None and image.get("bytes") is not None
        if has_image != (problems[qids[row]]["image"] is not None):
            raise RuntimeError(f"sqa: problems.json and the Hugging Face row disagree on the image of problem {qids[row]}")
        if has_image:
            item = {"qid": qids[row], "row": row, "image_sha256": hashlib.sha256(image["bytes"]).hexdigest()}
            if with_bytes:
                item["image"] = image["bytes"]
            rows.append(item)
    return problems, rows


def sqa_visual_groups(rows, benchmark, bench_root=md.DEFAULT_DATA_ROOT):
    """visual_groups of the candidate images (read_sqa_val rows, with_bytes=True) and the image
    files of the benchmark samples, by SHA-256: {image SHA-256: representative SHA-256}."""
    images = {r["image_sha256"]: r["image"] for r in rows}
    for s in benchmark:
        path = os.path.join(bench_root, BENCHMARK["sqa"], s["image_file"])
        with open(path, "rb") as f:
            data = f.read()
        if hashlib.sha256(data).hexdigest() != s["image_sha256"]:
            raise RuntimeError(f"sqa: {path} is not the image of benchmark sample {s['sample_id']}")
        images[s["image_sha256"]] = data
    return visual_groups(images)


def read_docvqa_val():
    """Every question of HuggingFaceM4/DocumentVQA "validation" in row order (shards in name
    order, as the benchmark manifest counts its "row"): DOCVQA_FIELDS, "row" and the SHA-256 of
    the image bytes (the bytes themselves are not kept)."""
    import pyarrow.parquet as pq

    rows = []
    for path in hf_parquet_files(DOCVQA_VAL):
        table = pq.read_table(path, columns=list(DOCVQA_FIELDS) + ["image"])
        columns = {name: table.column(name).to_pylist() for name in DOCVQA_FIELDS}
        for offset, image in enumerate(table.column("image").to_pylist()):
            row = {name: columns[name][offset] for name in DOCVQA_FIELDS}
            row["row"] = len(rows)
            row["image_sha256"] = hashlib.sha256(image["bytes"]).hexdigest()
            rows.append(row)
    return rows


def docvqa_images(doc_ids):
    """{docId: image bytes} of the given documents (the first row of each)."""
    import pyarrow.parquet as pq

    images = {}
    for path in hf_parquet_files(DOCVQA_VAL):
        table = pq.read_table(path, columns=["docId", "image"])
        for doc_id, image in zip(table.column("docId").to_pylist(), table.column("image").to_pylist()):
            if doc_id in doc_ids and doc_id not in images:
                images[doc_id] = image["bytes"]
    return images


def read_coco_annotations(annotation_dir):
    """COCO val2017 images with at least one instance annotation, in the order of
    instances_val2017.json, each with "row" (index in that file), "objects" (sorted category
    names of its instances) and "captions" (reference captions by annotation id). Also returns
    {annotation file: SHA-256}."""
    from ..motivation.prepare_data import sha256_file

    paths = {name: os.path.join(annotation_dir, name) for name in COCO_ANNOTATIONS}
    missing = [path for path in paths.values() if not os.path.isfile(path)]
    if missing:
        raise md.DataNotPreparedError(f"coco17: {', '.join(missing)} missing (the annotations are not downloaded here)")
    with open(paths["instances_val2017.json"]) as f:
        instances = json.load(f)
    with open(paths["captions_val2017.json"]) as f:
        captions = json.load(f)
    category = {c["id"]: c["name"] for c in instances["categories"]}
    objects = {}
    for annotation in instances["annotations"]:
        objects.setdefault(annotation["image_id"], set()).add(category[annotation["category_id"]])
    texts = {}
    for annotation in sorted(captions["annotations"], key=lambda a: a["id"]):
        texts.setdefault(annotation["image_id"], []).append(annotation["caption"])
    images = []
    for row, image in enumerate(instances["images"]):
        if image["id"] in objects:
            images.append(
                dict(image, row=row, objects=sorted(objects[image["id"]]), captions=texts.get(image["id"], []))
            )
    return images, {name: sha256_file(path) for name, path in paths.items()}


def benchmark_samples(family, bench_root=md.DEFAULT_DATA_ROOT):
    """The 100 benchmark prompts the family must not overlap with, and their manifest."""
    name = BENCHMARK[family]
    manifest = md.read_manifest(bench_root, name)
    if manifest is None or len(manifest["samples"]) < md.UPSTREAM_NUM_SAMPLES:
        raise md.DataNotPreparedError(
            f"{family}: the benchmark set '{name}' is not prepared under {bench_root!r}; "
            f"run {md.prepare_command(name, bench_root)}"
        )
    return manifest["samples"][: md.UPSTREAM_NUM_SAMPLES], manifest


# ---------------------------------------------------------------------------------------
# prompt sets
# ---------------------------------------------------------------------------------------
class LossyPromptSet(md.PromptSet):
    """One set of SETS; index i is the position in its part. Image decoding, processor, chat
    template and build_inputs are those of motivation.data.PromptSet, so the tensors equal what
    the benchmark builder makes of the same content; only the user turn depends on the format."""

    def __init__(self, name, root, samples, manifest=None):
        # not PromptSet.__init__: that one accepts only the benchmark names of motivation.data.SPECS
        self.set_spec = get_set(name)
        family = self.set_spec.family
        self.spec = md.DatasetSpec(
            name, PROMPT_STYLES[self.set_spec.format], IMAGE_PIPELINES[family], None, self.set_spec.size
        )
        self.name = name
        self.root = root  # <data_root>/<family>
        self.manifest = dict(manifest or {})
        self._samples = list(samples)

    @property
    def family(self):
        return self.set_spec.family

    @property
    def format(self):
        return self.set_spec.format

    def meta(self, i):
        """PromptSet.meta (dataset = the set name, sample_id, index, question, image facts and
        the family fields of the manifest) plus family, format, split and image_sha256."""
        meta = super().meta(i)
        meta.update(
            family=self.family,
            format=self.format,
            split=self.set_spec.split,
            image_sha256=self._samples[i]["image_sha256"],
        )
        return meta

    def examples(self, i):
        """Chat messages (system + user turn) without loading the image."""
        return [
            {"role": "system", "content": [{"type": "text", "text": md.SYSTEM_PROMPT}]},
            {"role": "user", "content": user_content(self.format, self._samples[i])},
        ]

    def instruction(self, i):
        """All text parts of the user turn joined by newlines (the request a judge is shown)."""
        return "\n".join(part["text"] for part in self.examples(i)[1]["content"] if part.get("type") == "text")


def manifest_path(data_root, family):
    return os.path.join(data_root, family, MANIFEST_NAME)


def read_manifest(data_root, family):
    """Parsed manifest of a family, or None when there is none. ValueError for a file that is
    not a manifest of this family / format version or whose parts are damaged."""
    path = manifest_path(data_root, family)
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        manifest = json.load(f)
    if manifest.get("format_version") != MANIFEST_VERSION or manifest.get("family") != family:
        raise ValueError(
            f"{path}: not a version-{MANIFEST_VERSION} manifest of '{family}' "
            f"(format_version={manifest.get('format_version')!r}, family={manifest.get('family')!r})"
        )
    for part, records in manifest.get("splits", {}).items():
        if not isinstance(records, list) or any(r.get("index") != i for i, r in enumerate(records)):
            raise ValueError(f"{path}: part '{part}' is damaged")
    return manifest


def prepare_command(family, data_root=DEFAULT_ROOT):
    return f"python -m vispec.lossy.prompts --prepare {family} --data-root {data_root}"


def load(name, data_root=DEFAULT_ROOT, num_samples=None, strict=True):
    """Prompt set `name` of SETS: its first num_samples prompts (None = all of them).

    strict=True  DataNotPreparedError (a FileNotFoundError naming the prepare command) when the
                 manifest is missing, the part is short or an image file is missing / has the
                 wrong size.
    strict=False prints one warning to stderr and returns the usable samples instead.
    An unknown name or an impossible num_samples raises ValueError in both modes."""
    spec = get_set(name)
    if num_samples is None:
        num_samples = spec.size
    if isinstance(num_samples, bool) or not isinstance(num_samples, int) or not 1 <= num_samples <= spec.size:
        raise ValueError(f"{name}: num_samples must be an int in 1..{spec.size}, got {num_samples!r}")
    root = os.path.join(data_root, spec.family)
    problems = []
    manifest, samples = None, []
    try:
        manifest = read_manifest(data_root, spec.family)
    except (ValueError, OSError) as e:
        problems.append(str(e))
    else:
        if manifest is None:
            problems.append(f"{manifest_path(data_root, spec.family)} does not exist")
        else:
            samples = manifest["splits"].get(spec.split, [])[:num_samples]
            if len(samples) < num_samples:
                problems.append(f"only {len(samples)} of the requested {num_samples} samples are prepared")
            bad = [s for s in samples if not md.image_file_ok(root, s)]
            if bad:
                problems.append(
                    f"{len(bad)} image file(s) missing or truncated, e.g. {os.path.join(root, bad[0]['image_file'])}"
                )
                samples = [s for s in samples if md.image_file_ok(root, s)]
    if problems:
        message = (
            f"prompt set '{name}' is not ready under {data_root!r}: {'; '.join(problems)}.\n"
            f"Run:  {prepare_command(spec.family, data_root)}"
        )
        if strict:
            raise md.DataNotPreparedError(message)
        print(f"[lossy.prompts] WARNING: {message}\n  continuing with {len(samples)} sample(s)", file=sys.stderr)
    header = {k: v for k, v in (manifest or {}).items() if k not in ("splits", "sealed", "excluded")}
    return LossyPromptSet(name, root, samples, header)


# ---------------------------------------------------------------------------------------
# preparation (CPU; coco17 downloads its images)
# ---------------------------------------------------------------------------------------
def _record(family, root, index, sample_id, question, row, image_file, info, facts, image_sha256=None):
    """Manifest entry of one sample. `facts` caches image_facts per image file (samples can
    share one); image_sha256, when given, must be the hash of the stored file."""
    from ..motivation.prepare_data import image_facts

    if image_file not in facts:
        facts[image_file] = image_facts(os.path.join(root, image_file), IMAGE_PIPELINES[family])
    if image_sha256 is not None and facts[image_file]["image_sha256"] != image_sha256:
        raise RuntimeError(f"{family}: {os.path.join(root, image_file)} does not hold the image of sample {sample_id}")
    record = {"index": index, "sample_id": sample_id, "question": question, "row": row, "image_file": image_file}
    record.update(facts[image_file])
    record["info"] = info
    return record


def build_manifest(family, splits, selection, description, source, bench_manifest):
    import datasets
    import numpy
    import PIL
    import pyarrow

    benchmark_ids = [s["sample_id"] for s in bench_manifest["samples"][: md.UPSTREAM_NUM_SAMPLES]]
    num_samples = {part: len(records) for part, records in splits.items()}
    num_samples["sealed"] = len(selection["sealed"])
    assigned = ", ".join(f"{part} {n}" for part, n in num_samples.items())
    num_samples["excluded"] = len(selection["excluded"])
    return {
        "format_version": MANIFEST_VERSION,
        "family": family,
        "seed": SEED,
        "image_pipeline": IMAGE_PIPELINES[family],
        "selection": (
            f"{description} -> minus {len(selection['excluded'])} that share a group key with the "
            f"{len(benchmark_ids)} benchmark prompts -> {selection['num_groups']} groups -> "
            f"assign_splits(seed={SEED}): {assigned}"
        ),
        "num_samples": num_samples,
        "ids_digest": {part: md.ids_digest([r["sample_id"] for r in records]) for part, records in splits.items()},
        "benchmark": {"dataset": BENCHMARK[family], "num_samples": len(benchmark_ids), "ids_digest": md.ids_digest(benchmark_ids)},
        "source": source,
        "versions": {
            "python": sys.version.split()[0],
            "datasets": datasets.__version__,
            "numpy": numpy.__version__,
            "pillow": PIL.__version__,
            "pyarrow": pyarrow.__version__,
        },
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sealed": selection["sealed"],
        "excluded": selection["excluded"],
        "splits": splits,
    }


def prepare_sqa(root, args):
    from ..motivation.prepare_data import store_image

    problems, rows = read_sqa_val(args.scienceqa_dir, with_bytes=True)
    benchmark, bench_manifest = benchmark_samples("sqa", args.bench_root)
    visual = sqa_visual_groups(rows, benchmark, args.bench_root)
    selection = select_sqa(rows, benchmark, visual)
    by_qid = {r["qid"]: r for r in rows}
    facts, splits = {}, {}
    for part, qids in selection["splits"].items():
        records = []
        for index, qid in enumerate(qids):
            problem, row = problems[qid], by_qid[qid]
            image_file = store_image(root, f"images/{qid}", row["image"])
            info = {key: problem[key] for key in ("subject", "topic", "category", "skill", "grade", "task")}
            info.update(
                num_choices=len(problem["choices"]),
                choices=list(problem["choices"]),
                options=dict(zip(md.SQA_OPTIONS, problem["choices"])),
                answer=md.SQA_OPTIONS[problem["answer"]],
                # the selection group: problems of a part with the same image_group are copies of
                # one picture (keep them in one fold when cross-fitting)
                image_group=visual[row["image_sha256"]],
            )
            record = _record(
                "sqa", root, index, qid, problem["question"], row["row"], image_file, info, facts, row["image_sha256"]
            )
            # everything scienceqa_prompt needs for the zero-shot prompt
            record["problem"] = {key: problem[key] for key in ("question", "choices", "answer", "hint", "lecture", "solution")}
            records.append(record)
        splits[part] = records
    description = (
        f"ScienceQA val problems with an image ({len(rows)}), pid_splits.json order (row i of the Hugging Face "
        "validation split = pid_splits['val'][i], verified field by field); group key: the image, by "
        f"visual_groups (same size, every RGB value within {VISUAL_TOLERANCE}; benchmark images included)"
    )
    source = dict(SCIENCEQA_VAL, files=[os.path.basename(f) for f in hf_parquet_files(SCIENCEQA_VAL)])
    source["problems"] = "vispec/data/scienceqa/problems.json + pid_splits.json"
    return build_manifest("sqa", splits, selection, description, source, bench_manifest)


def prepare_docvqa(root, args):
    from ..motivation.prepare_data import store_image

    rows = read_docvqa_val()
    benchmark, bench_manifest = benchmark_samples("docvqa", args.bench_root)
    # the benchmark manifest counts rows the same way: both read the same split in the same order
    for s in benchmark:
        if not 0 <= s["row"] < len(rows) or rows[s["row"]]["questionId"] != s["info"]["questionId"]:
            raise RuntimeError(f"docvqa: row {s['row']} is not question {s['info']['questionId']} of the benchmark manifest")
    selection = select_docvqa(rows, benchmark)
    by_id = {str(r["questionId"]): r for r in rows}
    doc_hashes = {}
    for r in rows:
        doc_hashes.setdefault(r["docId"], set()).add(r["image_sha256"])
    doc_ids = {by_id[q]["docId"] for ids in selection["splits"].values() for q in ids}
    several = sorted(d for d in doc_ids if len(doc_hashes[d]) > 1)
    if several:
        raise RuntimeError(f"docvqa: docId(s) {several[:5]} have several images, but images are stored per docId")
    images = docvqa_images(doc_ids)
    facts, splits = {}, {}
    for part, qids in selection["splits"].items():
        records = []
        for index, qid in enumerate(qids):
            r = by_id[qid]
            image_file = store_image(root, f"images/{r['docId']}", images[r["docId"]])
            info = {key: r[key] for key in DOCVQA_FIELDS if key != "question"}
            records.append(
                _record("docvqa", root, index, qid, r["question"], r["row"], image_file, info, facts, r["image_sha256"])
            )
        splits[part] = records
    description = (
        f'HuggingFaceM4/DocumentVQA "validation" ({len(rows)} questions, {len(doc_hashes)} docIds), row order; '
        "group key: docId, ucsf_document_id (all pages of a UCSF document) and image SHA-256"
    )
    source = dict(DOCVQA_VAL, files=[os.path.basename(f) for f in hf_parquet_files(DOCVQA_VAL)])
    return build_manifest("docvqa", splits, selection, description, source, bench_manifest)


def prepare_coco17(root, args):
    import PIL.Image

    from ..motivation.prepare_data import fetch_images

    images, annotation_hashes = read_coco_annotations(os.path.join(root, "annotations"))
    benchmark, bench_manifest = benchmark_samples("coco17", args.bench_root)
    selection = select_coco17(images, benchmark)
    by_id = {str(image["id"]): image for image in images}
    chosen = [by_id[i] for ids in selection["splits"].values() for i in ids]
    jobs = [
        (COCO_IMAGE_URL.format(file_name=image["file_name"]), os.path.join(root, "images", image["file_name"]))
        for image in chosen
    ]
    for attempt in range(1, COCO_FETCH_ROUNDS + 1):
        try:
            fetch_images(jobs, args.workers, "coco17")
            break
        except RuntimeError as e:
            if attempt == COCO_FETCH_ROUNDS:
                raise
            log(f"coco17: {e}; round {attempt + 1} of {COCO_FETCH_ROUNDS} retries the images still missing")
    for image, (_, path) in zip(chosen, jobs):
        with PIL.Image.open(path) as stored:
            if stored.size != (image["width"], image["height"]):
                raise RuntimeError(f"coco17: {path} is {stored.size}, the annotation says {image['width']}x{image['height']}")
    facts, splits = {}, {}
    for part, ids in selection["splits"].items():
        records = []
        for index, image_id in enumerate(ids):
            image = by_id[image_id]
            info = {
                "image_id": image["id"],
                "file_name": image["file_name"],
                "objects": image["objects"],
                "captions": image["captions"],
            }
            records.append(
                _record("coco17", root, index, image_id, "", image["row"], f"images/{image['file_name']}", info, facts)
            )
        splits[part] = records
    # one group per image id is right only if no two of these files are the same image
    hashes = [r["image_sha256"] for records in splits.values() for r in records]
    if len(set(hashes)) != len(hashes):
        raise RuntimeError("coco17: two selected val2017 images have the same bytes")
    if set(hashes) & {s["image_sha256"] for s in benchmark}:
        raise RuntimeError("coco17: a selected image has the bytes of a benchmark coco_caption image")
    description = (
        f"COCO val2017 images with >= 1 instance annotation ({len(images)}), ids ascending; group key: image id"
    )
    source = {"annotations": annotation_hashes, "images": COCO_IMAGE_URL}
    return build_manifest("coco17", splits, selection, description, source, bench_manifest)


PREPARE = {"sqa": prepare_sqa, "docvqa": prepare_docvqa, "coco17": prepare_coco17}


def check_family(family, data_root=DEFAULT_ROOT, deep=True):
    """Problems of a prepared family as a list of strings; empty = ready. Reads local files
    only; deep=True also hashes every image file."""
    from ..motivation.prepare_data import sha256_file

    try:
        manifest = read_manifest(data_root, family)
    except (ValueError, OSError) as e:
        return [str(e)]
    if manifest is None:
        return [f"{manifest_path(data_root, family)} does not exist"]
    root = os.path.join(data_root, family)
    problems, hashes = [], {}
    ids = list(manifest.get("sealed", [])) + list(manifest.get("excluded", []))
    for part, size in SPLITS[family]:
        records = manifest.get("splits", {}).get(part, [])
        if len(records) != size:
            problems.append(f"part '{part}' has {len(records)} samples, {size} expected")
        ids += [r["sample_id"] for r in records]
        for record in records:
            path = os.path.join(root, record["image_file"])
            if not os.path.isfile(path):
                problems.append(f"missing {path}")
            elif os.path.getsize(path) != record["image_bytes"]:
                problems.append(f"wrong size {path}")
            elif deep:
                if path not in hashes:
                    hashes[path] = sha256_file(path)
                if hashes[path] != record["image_sha256"]:
                    problems.append(f"checksum mismatch {path}")
    if len(set(ids)) != len(ids):
        problems.append("sample ids are not unique across the parts, sealed and excluded")
    return problems


def summary(family, data_root=DEFAULT_ROOT):
    manifest = read_manifest(data_root, family)
    counts = ", ".join(f"{part} {n}" for part, n in manifest["num_samples"].items())
    files = {r["image_file"]: r["image_bytes"] for records in manifest["splits"].values() for r in records}
    return f"{counts}; {len(files)} image files, {sum(files.values()) / 1e6:.1f} MB"


def prepare_family(family, args):
    """Make <data_root>/<family> ready for load() of the family's sets."""
    from ..motivation.prepare_data import write_json

    start = time.time()
    if not args.force and not check_family(family, args.data_root):
        log(f"{family}: ready, nothing to do - {summary(family, args.data_root)}")
        return
    root = os.path.join(args.data_root, family)
    os.makedirs(root, exist_ok=True)
    write_json(manifest_path(args.data_root, family), PREPARE[family](root, args))
    problems = check_family(family, args.data_root)
    if problems:
        raise RuntimeError(f"verification failed after writing: {problems[0]} ({len(problems)} problem(s))")
    log(f"{family}: ready - {summary(family, args.data_root)} ({time.time() - start:.0f}s)")


# ---------------------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------------------
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", metavar="FAMILIES", help=f"comma separated subset of {','.join(FAMILIES)}, or 'all'")
    action.add_argument(
        "--check", metavar="FAMILIES", nargs="?", const="all", help="verify only, no network (default: all families)"
    )
    parser.add_argument("--data-root", default=DEFAULT_ROOT, help="default: %(default)s")
    parser.add_argument(
        "--bench-root", default=md.DEFAULT_DATA_ROOT, help="benchmark sets to stay disjoint from (default: %(default)s)"
    )
    parser.add_argument(
        "--scienceqa-dir",
        default=md.SCIENCEQA_DIR,
        help="directory with problems.json and pid_splits.json (default: the copy in vispec/data/scienceqa)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="redo the selection and rewrite the manifests even when they verify (correct files are kept)",
    )
    parser.add_argument("--workers", type=int, default=8, help="parallel COCO image downloads (default: %(default)s)")
    args = parser.parse_args(argv)
    text = args.prepare if args.prepare is not None else args.check
    if text.strip() == "all":
        args.families = list(FAMILIES)
    else:
        args.families = list(dict.fromkeys(f.strip() for f in text.split(",") if f.strip()))
    unknown = [f for f in args.families if f not in FAMILIES]
    if unknown or not args.families:
        parser.error(f"unknown famil(ies) {', '.join(unknown) or text!r}; choose from {', '.join(FAMILIES)} or 'all'")
    return args


def main(argv=None):
    """Prepare (or check) the families of the command line. Exit status 0 = all ready."""
    args = parse_args(argv)
    log(f"data root: {os.path.abspath(args.data_root)}" + ("  (check only)" if args.check else ""))
    failed = []
    for family in args.families:
        try:
            if args.check:
                problems = check_family(family, args.data_root)
                if problems:
                    failed.append(family)
                    more = f" (+{len(problems) - 1} more)" if len(problems) > 1 else ""
                    log(f"NOT READY {family}: {problems[0]}{more}")
                else:
                    log(f"OK {family}: {summary(family, args.data_root)}")
            else:
                prepare_family(family, args)
        except KeyboardInterrupt:
            log("interrupted; run the same command again to resume")
            return 130
        except Exception as e:
            failed.append(family)
            log(f"FAILED {family}: {type(e).__name__}: {e}")
            if not isinstance(e, (RuntimeError, md.DataNotPreparedError)):
                traceback.print_exc()
    if failed:
        log(f"not ready: {', '.join(failed)}" + ("" if args.check else "; finished files are kept, rerun to resume"))
        return 1
    log("sets: " + ", ".join(f"{name} ({s.size})" for name, s in SETS.items() if s.family in args.families))
    return 0


if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(main())
