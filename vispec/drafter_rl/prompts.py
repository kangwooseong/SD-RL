"""Prompt sets of the drafter-RL gate: Train (6,000), V (200) and probe (64).

Registered in vispec_data/drafter_rl/PREREG_draft_v2.md section 3.1 and design/data_plan.md
sections 5-6 (reduced scope of 2026-12-01: no sealed set C, no O probes, no T=1 sets).

  task     pool (official train split only)                    prompt (bench template)      images
  -------  ------------------------------------------------   --------------------------   ------------------
  coco     COCO Karpathy "train" (train2014 files, 82,783)      CAPTION_INSTRUCTION          datasets_path
  sqa      ScienceQA "train" problems with an image, minus      QCM-ALE zero-shot            datasets_bytes
           every look-alike (visual_groups, tolerance 64) of
           a val / test image: the strict pool
  textvqa  TextVQA_0.5.1_train.json, one question per image     question + OCR_INSTRUCTION   datasets_from_list
  docvqa   HuggingFaceM4/DocumentVQA "train" @a44195f8 (38       question + OCR_INSTRUCTION   datasets_bytes
           shards), minus every group sharing a docId, UCSF
           id or image SHA-256 with a validation row; one
           question per UCSF group

Selection (pure functions of the metadata, no I/O): the candidates of a task are grouped
(group_samples of vispec.lossy.prompts: one image, one visual group, one UCSF document), the
groups are visited in random.Random("drl-20261130:<task>") order (seeded_rng), V (50 per task)
is filled first, then Train, with at most 1 prompt per group (ScienceQA at most 2, drawn with the
same generator); a group whose prompts do not fit the part being filled goes to the next part,
and when no part has room it is sealed (fill_parts). The remainder is the sealed reserve, listed
in selection_<task>.json. Probe: for each task, 16 Train ids drawn with
numpy.random.default_rng(20261130) over that task's sorted Train ids (draw_probe). DocVQA
shortfall rule (shortfall_select): fewer disjoint UCSF groups than needed -> up to 2 questions
per group -> still short: the gap is filled with TextVQA train prompts so that Train stays at
6,000, and the change is recorded.

Prompts reuse the benchmark code paths by import: motivation.data.user_content / SYSTEM_PROMPT /
decode_image / get_processor, so the tensors equal what the bench builders make of the same
content (DrlPromptSet). The user turns are therefore exactly those of bench_data.

Files (DEFAULT_ROOT = vispec_data/drafter_rl)
  raw/coco_train2014/COCO_train2014_*.jpg          selected COCO train2014 images (single-file downloads)
  raw/textvqa_train/TextVQA_0.5.1_train.json       + train_images/<image_id>.jpg (zip members by HTTP range)
  raw/docvqa_train/data/train-*-of-00038.parquet   the 38 train shards (7.40 GB), size + SHA-256 pinned
  raw/DOWNLOAD_LOG.md                              every download: bytes, verification, failures
  data/images/{sqa,docvqa}/*                       images extracted from the parquet shards
  data/manifests/{train,v,probe}.json              the prompt sets (format_version 1, ids_digest)
  data/manifests/selection_<task>.json             v / train / sealed / excluded ids of every task
  data/manifests/README.md                         counts and sources

Command line (CPU only; run from the repository root; `python -I` works because the repository
root is put on sys.path below, so no module can be picked up from a download directory):
  python -I vispec/drafter_rl/prompts.py --download docvqa          # the 38 train shards (resumable)
  python -I vispec/drafter_rl/prompts.py --build                    # selection, image downloads, manifests
  python -I vispec/drafter_rl/prompts.py --build --docvqa-fallback  # validation-page fallback (logged)
  python -I vispec/drafter_rl/prompts.py --check                    # verify only, no network

Public API: TASKS, SETS, SIZES, PER_GROUP, PROMPT_STYLES, IMAGE_PIPELINES, seeded_rng,
fill_parts, select_task, shortfall_select, draw_probe, loop-free pure helpers; load(name) ->
DrlPromptSet; read_manifest, manifest_path, check(data_root) -> problems; build(args); main.
Importing this module never imports setproctitle or torch.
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
import zipfile

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:  # `python -I vispec/drafter_rl/prompts.py` (isolated mode) and plain `python -m`
    sys.path.insert(0, _REPO_ROOT)

from vispec.lossy import prompts as lp  # noqa: E402
from vispec.motivation import data as md  # noqa: E402
from vispec.motivation import prepare_data as pd  # noqa: E402

DEFAULT_ROOT = "vispec_data/drafter_rl"
MANIFEST_DIR = os.path.join("data", "manifests")
IMAGE_DIR = os.path.join("data", "images")
RAW_DIR = "raw"
DOWNLOAD_LOG = os.path.join(RAW_DIR, "DOWNLOAD_LOG.md")
MANIFEST_VERSION = 1

# evaluation prompt sets that Train / V must not touch (data_plan.md section 1)
BENCH_ROOT = md.DEFAULT_DATA_ROOT
LOSSY_ROOT = lp.DEFAULT_ROOT
RL_BENCH_ROOTS = (
    "vispec_data/history_rl/20261125/bench_data",
    "vispec_data/value_rl/20261127/bench_data",
    "vispec_data/bypass_rl/20261130/bench_data",
)
CALIBRATION_IDS = "vispec_data/bypass_rl/20261130/calibration_ids.json"
PPO_VAL_NUM = 30  # PPO checkpoint selection: first 30 of the seed-42 shuffle of ScienceQA val (vispec/rl/data.py)

SEED_PREFIX = "drl-20261130"
PROBE_SEED = 20261130
PROBE_PER_TASK = 16
TASKS = ("coco", "sqa", "textvqa", "docvqa")
SETS = ("train", "v", "probe")
PARTS = ("v", "train")  # fill order: V first, then Train
SIZES = {
    "v": {"coco": 50, "sqa": 50, "textvqa": 50, "docvqa": 50},
    "train": {"coco": 1500, "sqa": 2500, "textvqa": 1000, "docvqa": 1000},
}
PER_GROUP = {"coco": 1, "sqa": 2, "textvqa": 1, "docvqa": 1}
PROMPT_STYLES = {"coco": "caption", "sqa": "scienceqa", "textvqa": "ocr", "docvqa": "ocr"}
IMAGE_PIPELINES = {"coco": "datasets_path", "sqa": "datasets_bytes", "textvqa": "datasets_from_list", "docvqa": "datasets_bytes"}
BENCH_OF = {"coco": "coco_caption", "sqa": "sqa", "textvqa": "textvqa", "docvqa": "docvqa"}
VISUAL_TOLERANCE = lp.VISUAL_TOLERANCE

# ---------------------------------------------------------------------------------------
# sources
# ---------------------------------------------------------------------------------------
USER_AGENT = pd.USER_AGENT  # generic client name
COCO_TRAIN_IMAGE_URL = "http://images.cocodataset.org/train2014/{filename}"
COCO_RAW = os.path.join(RAW_DIR, "coco_train2014")
COCO_FETCH_ROUNDS = 3

TEXTVQA_RAW = os.path.join(RAW_DIR, "textvqa_train")
TEXTVQA_TRAIN_JSON_NAME = "TextVQA_0.5.1_train.json"
TEXTVQA_TRAIN_JSON_URL = "https://dl.fbaipublicfiles.com/textvqa/data/TextVQA_0.5.1_train.json"
TEXTVQA_TRAIN_JSON_SIZE = 21634937  # Content-Length of the source on 2026-12-01; MD5 504e26b497b4b96c046af9691d6736d2 (S3 metadata)
TEXTVQA_ZIP_URL = md.TEXTVQA_ZIP_URL  # members train_images/<image_id>.jpg, read with HTTP range requests
TEXTVQA_IMAGE_DIR = md.TEXTVQA_IMAGE_DIR

DOCVQA_RAW = os.path.join(RAW_DIR, "docvqa_train")
DOCVQA_REPO = md.HF_SOURCES["docvqa"]["repo"]
DOCVQA_REVISION = md.HF_SOURCES["docvqa"]["revision"]
HF_RESOLVE_URL = "https://huggingface.co/datasets/{repo}/resolve/{revision}/data/{name}"
# (file, bytes, SHA-256) of the 38 train shards at the pinned revision (Hugging Face API tree, LFS oid)
DOCVQA_TRAIN_FILES = (
    ("train-00000-of-00038.parquet", 61005816, "1beb9d34a693c1e73a510c10fcae22652860725381a1e19e77fb3772bb4070aa"),
    ("train-00001-of-00038.parquet", 275423301, "e7b80ddd9b54d4e2a7902c87449d5a131bc1fe01a21a0e7f00cf0058c8534fb3"),
    ("train-00002-of-00038.parquet", 219514232, "3a23a234002de1e95d7dbbd79a943bbe9638e79b3b19f20fd00804c94846e292"),
    ("train-00003-of-00038.parquet", 83214969, "62d0e48edb4fdb98a77ced14c97b6998cb8c34bee900c8224b5efc73144b1743"),
    ("train-00004-of-00038.parquet", 20436450, "5c532b0b64a6dd8f833e641d1696a747dfef1d573caf7444f1e65188981998d6"),
    ("train-00005-of-00038.parquet", 24023166, "9c8481ede9fddffb19ba696a046c9b13bb7c86e3e36d6d86b18ea6ba4dfe3bd0"),
    ("train-00006-of-00038.parquet", 26240599, "4ff6cb50da08f12d9bc3d0ccb8ddef61ff684b7f1bc84feea32b7357d3f5c2d5"),
    ("train-00007-of-00038.parquet", 20972832, "e2be54ad5644367ae624175c769dcafaebe33bd8fe8af4600407aa5dfdb4f220"),
    ("train-00008-of-00038.parquet", 33260985, "9ee4c44cdc19a51377db277dee39860267f15e14d54f25722cf9038a20beac60"),
    ("train-00009-of-00038.parquet", 33817193, "fe9bc3a66765becb78098bf8c0fc1bc8a18a76499ca4e6a767512148a341de91"),
    ("train-00010-of-00038.parquet", 25082910, "be798dd4dbfa4593bd82a9444df5422bc85afdd8c6a69596d99faf21c7437233"),
    ("train-00011-of-00038.parquet", 187784619, "d9ddb4e89442dbfabea5753d30b8ad9d95fe59e8d9024b15ef43f591986efd59"),
    ("train-00012-of-00038.parquet", 210143929, "11cae608dfa9159dda71e44f98a0b1dd5b6b864caf2bd8290fa7766dae70f624"),
    ("train-00013-of-00038.parquet", 333301228, "a1929c675634e0a2bd99b3533d097c0e3c57beed7e9aa7e850b62355a69a6da6"),
    ("train-00014-of-00038.parquet", 126017741, "69da3cc162017eba1edb3f4b1799bad1c4fa0c8d916d852977536904292f3e8d"),
    ("train-00015-of-00038.parquet", 291711131, "6d1392c76e7c6c418392e33de6953254f5ec75add41bbddf86a13168603db846"),
    ("train-00016-of-00038.parquet", 330335171, "013f1b10e7b584bd17d19c09d907fc9e9d2840b5aed84b7fdd150625a251e94e"),
    ("train-00017-of-00038.parquet", 305741928, "bca1daf5e3978c6fd5d9ce49f5fa36de9b6dc455c89a81d3fff152c2679c0339"),
    ("train-00018-of-00038.parquet", 354955892, "f5e16e2e3ca0d44cc2ff52b110f63d9b85949525c9c74b7843e7c1cb974cf8f8"),
    ("train-00019-of-00038.parquet", 321182597, "5fa83e10f4e63cfab498667f032bf753a6fcc6c96ce68594320fbd21d6c5f943"),
    ("train-00020-of-00038.parquet", 380504508, "282771d21aa3e1f9ba2fa289623edbfcd5aa6244363908b0562faa54eb3e0033"),
    ("train-00021-of-00038.parquet", 275834669, "a561f3cbc3aa8c2011af56135c28c049fb3985bbfdcb8e87a966b2e480f4a6aa"),
    ("train-00022-of-00038.parquet", 393616383, "022486962d66c5ad2a69233f208226035fa9237337d2b2d674b4e56e9409352c"),
    ("train-00023-of-00038.parquet", 382469839, "d81fc509333f6c92211136534eca3e57fd30bb06d96f4679f519ff4354e2cbc0"),
    ("train-00024-of-00038.parquet", 346261328, "8bda4012871a957268d4e91af0b4b3442bc91dd26216f54561c39a1af4e860b6"),
    ("train-00025-of-00038.parquet", 321116283, "897d514c40b7bd85156b99f069aa3a1343f7df115ac4fd99765e186873b111fe"),
    ("train-00026-of-00038.parquet", 89383027, "916b331c3e9e52f3a454ff8e2a0dbc39620359856e1c367e1d066a911db82aac"),
    ("train-00027-of-00038.parquet", 51066461, "e8e8d4629a6e76d1a86f2e5e17108a3ec8729fea76f7fb1c1cf6b123d9f27722"),
    ("train-00028-of-00038.parquet", 102868238, "8de8ce927f9cc140de09c26fb7125106502a62dc0ade380a17e6ed22ae63336d"),
    ("train-00029-of-00038.parquet", 225772270, "1b9d9bd57c1f77fb957760b5e73ee55fc5a18eb0ea600f135716c4bfb46d6b9f"),
    ("train-00030-of-00038.parquet", 290754437, "1a9028f5f57c217ea620b8ebff0c9a5fa4aab9b1e872019eca646fe08d94bc8c"),
    ("train-00031-of-00038.parquet", 239535822, "cdd336d618c4c8ed0efa2e1c4e09a337b4b3a060e84944a887a413059a5be040"),
    ("train-00032-of-00038.parquet", 130228837, "a193412b42b977e3961f0db8c0820344ffbf9d4f6df6032254a9cbae653f68cc"),
    ("train-00033-of-00038.parquet", 48206135, "5927d4a7fe590a47081e1a4cb8423154b6188b6d716e266bcb841c942b322d27"),
    ("train-00034-of-00038.parquet", 105220633, "6b1d764ad869a7a8ab2bcadb944d3f2f0bcb730eb743aac7d0640463c32eeabe"),
    ("train-00035-of-00038.parquet", 155651731, "8ba9c2dd85778547ea5ace0c78c955ad959e9c7afae428c5c3a8a4e249207ffa"),
    ("train-00036-of-00038.parquet", 269641696, "55c7112aec56aceace45d81fa62bfde2d85e334a6f80ca5772692eab9ec3cd45"),
    ("train-00037-of-00038.parquet", 305578463, "d58ef32dc23b397d887eec0daf48978546fb98d4dab8ef529ff8deea6898bb18"),
)
assert len(DOCVQA_TRAIN_FILES) == 38 and sum(s for _, s, _ in DOCVQA_TRAIN_FILES) == 7397877449
DOCVQA_VAL = md.HF_SOURCES["docvqa"]
DOCVQA_FIELDS = lp.DOCVQA_FIELDS

SCIENCEQA_SOURCES = {
    "train": {"repo": "derek-thomas/ScienceQA", "revision": lp.SCIENCEQA_VAL["revision"], "split": "train", "prefix": "data/train-"},
    "val": lp.SCIENCEQA_VAL,
    "test": md.HF_SOURCES["sqa"],
}
KARPATHY_ZIP = os.path.join(BENCH_ROOT, "coco_caption", "caption_datasets.zip")
VAL2017_INSTANCES = os.path.join(LOSSY_ROOT, "coco17", "annotations", "instances_val2017.json")
TEXTVQA_VAL_JSON = os.path.join(BENCH_ROOT, "textvqa", md.TEXTVQA_JSON_NAME)


def log(message):
    print(f"[drafter_rl.prompts] {message}", flush=True)


def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sample_id_of(task, native_id):
    """Manifest sample id: '<task>:<id of the source>' (unique across the four tasks)."""
    return f"{task}:{native_id}"


# ---------------------------------------------------------------------------------------
# selection: pure functions of the source metadata, no I/O
# ---------------------------------------------------------------------------------------
def seeded_rng(task):
    """The registered generator of a task: random.Random('drl-20261130:<task>')."""
    return random.Random(f"{SEED_PREFIX}:{task}")


def fill_parts(groups, parts, per_group, rng, allow_short=False):
    """Deterministic grouped fill. The groups are visited in the order given by rng.shuffle
    (one shuffle of the group indices, the first use of the generator); from each visited group
    k = min(per_group, len(group)) ids are taken (rng.sample when the group is larger than k,
    else all of it, in group order). The group goes to the first part (in `parts` order) that
    still has room for all k; when none has, the whole group is sealed.

    groups      lists of sample ids in a fixed order; a group never straddles two parts
    parts       ((part, number of prompts), ...) in fill order
    per_group   at most this many prompts of one group are selected
    Returns {"splits": {part: [ids]}, "sealed": [all ids of the sealed groups, visit order],
    "siblings": [ids of placed groups that were not drawn], "short": {part: missing}}.
    ValueError when a part cannot be filled exactly, unless allow_short."""
    order = list(range(len(groups)))
    rng.shuffle(order)
    room = {part: int(n) for part, n in parts}
    splits = {part: [] for part, _ in parts}
    sealed, siblings = [], []
    for g in order:
        group = list(groups[g])
        k = min(int(per_group), len(group))
        chosen = rng.sample(group, k) if len(group) > k else group
        part = next((p for p, _ in parts if room[p] >= k), None)
        if part is None:
            sealed += group
            continue
        splits[part] += chosen
        siblings += [s for s in group if s not in chosen]
        room[part] -= k
    short = {part: n for part, n in room.items() if n}
    if short and not allow_short:
        raise ValueError(f"not enough groups: parts still short of {short}")
    return {"splits": splits, "sealed": sealed, "siblings": siblings, "short": short}


def select_task(task, ids, keys, banned_keys, sizes=None, per_group=None, allow_short=False):
    """Selection of one task: group the candidates (group_samples), drop every group with a
    banned key (an evaluation prompt's image / visual group / docId / UCSF id / image_id), fill
    V then Train (fill_parts with seeded_rng(task)).

    ids          candidate ids in source order (unique)
    keys         {id: [hashable keys]}
    banned_keys  keys of the evaluation prompts
    sizes        {part: n} (default SIZES of the task), per_group (default PER_GROUP[task])
    Returns the fill_parts result plus "excluded" (ids of dropped groups), "num_groups" (groups
    that were filled from), "parts" and "per_group"."""
    if len(set(ids)) != len(ids):
        raise ValueError(f"{task}: candidate ids are not unique")
    sizes = sizes or {part: SIZES[part][task] for part in PARTS}
    per_group = PER_GROUP[task] if per_group is None else per_group
    kept, excluded = [], []
    for group in lp.group_samples(ids, keys):
        touches = any(key in banned_keys for s in group for key in keys[s])
        (excluded if touches else kept).append(group)
    parts = tuple((part, sizes[part]) for part in PARTS)
    out = fill_parts(kept, parts, per_group, seeded_rng(task), allow_short=allow_short)
    out.update(excluded=[s for g in excluded for s in g], num_groups=len(kept), parts=dict(parts), per_group=per_group,
               groups=kept)  # the groups the fill visited (in source order), so that the fill can be replayed
    return out


def shortfall_select(ids, keys, banned_keys):
    """DocVQA with the registered shortfall rule (PREREG v2 section 3.1): one question per UCSF
    group; if Train cannot be filled, up to 2 questions per group; if still short, Train takes
    what fits and the gap ("gap") is to be filled with TextVQA train prompts. Returns the
    select_task result with "gap" (0 when no shortfall) and "rule" (what was applied)."""
    out = select_task("docvqa", ids, keys, banned_keys, per_group=1, allow_short=True)
    out["rule"] = "one question per UCSF group"
    if out["short"]:
        out = select_task("docvqa", ids, keys, banned_keys, per_group=2, allow_short=True)
        out["rule"] = "shortfall rule step 1: up to 2 questions per UCSF group"
    if out["short"]:
        if out["short"].get("v"):
            raise ValueError(f"docvqa: V cannot be filled even with 2 questions per group: {out['short']}")
        out["rule"] += f"; step 2: Train short by {out['short']['train']}, filled with TextVQA train prompts"
    out["gap"] = int(out["short"].get("train", 0))
    return out


def draw_probe(train_ids_by_task, per_task=PROBE_PER_TASK, seed=PROBE_SEED):
    """For each task, `per_task` Train ids drawn without replacement by
    numpy.random.default_rng(seed) over that task's sorted Train ids (a fresh generator per
    task, so the draw of a task does not depend on the other tasks). Returns {task: [ids in
    draw order]}."""
    import numpy as np

    out = {}
    for task in TASKS:
        ids = np.array(sorted(train_ids_by_task[task]))
        rng = np.random.default_rng(seed)
        out[task] = [str(s) for s in rng.choice(ids, per_task, replace=False)]
    return out


# ---------------------------------------------------------------------------------------
# sources (local files only; downloads are in the "downloads" section)
# ---------------------------------------------------------------------------------------
def read_karpathy_train(zip_path=KARPATHY_ZIP):
    """COCO Karpathy 'train' images (train2014 files only, never restval) in file order:
    [{"cocoid", "imgid", "filename", "filepath", "row"}]."""
    with zipfile.ZipFile(zip_path) as archive, archive.open(md.KARPATHY_ZIP_MEMBER) as f:
        karpathy = json.load(f)
    rows = []
    for row, image in enumerate(karpathy["images"]):
        if image["split"] != "train":
            continue
        if image["filepath"] != "train2014" or md.coco_image_folder(image["filename"]) != "train2014":
            raise RuntimeError(f"coco: Karpathy train image {image['cocoid']} is not a train2014 file")
        rows.append({"cocoid": int(image["cocoid"]), "imgid": int(image["imgid"]), "filename": image["filename"],
                     "filepath": image["filepath"], "row": row})
    return rows


def read_sqa_rows(split, scienceqa_dir=md.SCIENCEQA_DIR, with_bytes=False):
    """ScienceQA problems with an image of a split ("train", "val", "test"), in pid_splits.json
    order, verified field by field against the Hugging Face parquet (the recipe of
    lossy.prompts.read_sqa_val). Returns (problems, rows), rows = [{"qid", "row",
    "image_sha256"(, "image")}]."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    with open(os.path.join(scienceqa_dir, "problems.json")) as f:
        problems = json.load(f)
    with open(os.path.join(scienceqa_dir, "pid_splits.json")) as f:
        qids = json.load(f)[split]
    source = SCIENCEQA_SOURCES[split]
    table = pa.concat_tables([pq.read_table(path) for path in lp.hf_parquet_files(source)])
    if table.num_rows != len(qids):
        raise RuntimeError(f"sqa {split}: the Hugging Face split has {table.num_rows} rows, pid_splits.json {len(qids)}")
    for column in lp.SQA_SHARED_FIELDS:
        for row, value in enumerate(table.column(column).to_pylist()):
            if problems[qids[row]][column] != value:
                raise RuntimeError(f"sqa {split}: row {row} is not problem {qids[row]} of problems.json ('{column}' differs)")
    rows = []
    for row, image in enumerate(table.column("image").to_pylist()):
        has_image = image is not None and image.get("bytes") is not None
        if has_image != (problems[qids[row]]["image"] is not None):
            raise RuntimeError(f"sqa {split}: problems.json and the Hugging Face row disagree on the image of {qids[row]}")
        if has_image:
            item = {"qid": qids[row], "row": row, "image_sha256": hashlib.sha256(image["bytes"]).hexdigest()}
            if with_bytes:
                item["image"] = image["bytes"]
            rows.append(item)
    return problems, rows


def read_textvqa_train(json_path):
    """Questions of TextVQA_0.5.1_train.json in file order: [{"qid", "image_id", "question",
    "answers", "row"}]; the header fields are checked."""
    with open(json_path) as f:
        train = json.load(f)
    if not (train.get("dataset_type") == "train" and train.get("dataset_name") == "textvqa"
            and train.get("dataset_version") == "0.5.1"):
        raise RuntimeError(f"{json_path}: not TextVQA 0.5.1 train (header {dict((k, train.get(k)) for k in ('dataset_type', 'dataset_name', 'dataset_version'))})")
    return [{"qid": str(d["question_id"]), "image_id": d["image_id"], "question": d["question"],
             "answers": list(d.get("answers", [])), "row": row} for row, d in enumerate(train["data"])]


def docvqa_shard_paths(raw_dir):
    """Local paths of the 38 train shards (name order); FileNotFoundError when one is missing."""
    paths = [os.path.join(raw_dir, "data", name) for name, _, _ in DOCVQA_TRAIN_FILES]
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError(f"docvqa train: {len(missing)} shard(s) missing, e.g. {missing[0]}")
    return paths


def read_docvqa_rows(paths):
    """Every question of the given parquet shards in shard order: DOCVQA_FIELDS, "row" (global),
    "shard" (index into paths) and the SHA-256 of the image bytes (bytes not kept)."""
    import pyarrow.parquet as pq

    rows = []
    for shard, path in enumerate(paths):
        table = pq.read_table(path, columns=list(DOCVQA_FIELDS) + ["image"])
        columns = {name: table.column(name).to_pylist() for name in DOCVQA_FIELDS}
        for offset, image in enumerate(table.column("image").to_pylist()):
            row = {name: columns[name][offset] for name in DOCVQA_FIELDS}
            row["row"] = len(rows)
            row["shard"] = shard
            row["image_sha256"] = hashlib.sha256(pd._image_bytes(image, "docvqa", len(rows))).hexdigest()
            rows.append(row)
        del table
    return rows


def docvqa_images(paths, rows, question_ids):
    """{questionId (str): image bytes} of the given questions, reading only the shards that
    hold them."""
    import pyarrow.parquet as pq

    wanted = {str(r["questionId"]): r for r in rows if str(r["questionId"]) in question_ids}
    images = {}
    for shard in sorted({r["shard"] for r in wanted.values()}):
        table = pq.read_table(paths[shard], columns=["questionId", "image"])
        for qid, image in zip(table.column("questionId").to_pylist(), table.column("image").to_pylist()):
            if str(qid) in wanted:
                images[str(qid)] = image["bytes"]
    missing = set(wanted) - set(images)
    if missing:
        raise RuntimeError(f"docvqa: images of {len(missing)} question(s) not found in the shards")
    return images


def docvqa_val_images():
    """{image SHA-256: bytes} of every DocumentVQA validation page (Hugging Face cache)."""
    import pyarrow.parquet as pq

    images = {}
    for path in lp.hf_parquet_files(DOCVQA_VAL):
        for image in pq.read_table(path, columns=["image"]).column("image").to_pylist():
            data = image["bytes"]
            images.setdefault(hashlib.sha256(data).hexdigest(), data)
    return images


# ---------------------------------------------------------------------------------------
# evaluation prompts (the exclusion list of data_plan.md section 1)
# ---------------------------------------------------------------------------------------
def _manifest_files(root, samples, label, images, hashes):
    """Add the image files of manifest samples to images {sha: bytes} (verified against the
    recorded SHA-256) and their hashes to `hashes` [sha]."""
    for s in samples:
        path = os.path.join(root, s["image_file"])
        with open(path, "rb") as f:
            data = f.read()
        sha = hashlib.sha256(data).hexdigest()
        if sha != s["image_sha256"]:
            raise RuntimeError(f"{label}: {path} does not hold the image its manifest records")
        images.setdefault(sha, data)
        hashes.append(sha)


def evaluation_sets(bench_root=BENCH_ROOT, lossy_root=LOSSY_ROOT, rl_roots=RL_BENCH_ROOTS,
                    calibration=CALIBRATION_IDS, scienceqa_dir=md.SCIENCEQA_DIR):
    """Everything Train and V must stay disjoint from, per task:
      images   {sha: bytes} of every evaluation image file (bench, lossy parts, RL fresh sets)
      hashes   {label: [sha]} per evaluation set
      keys     task -> set of banned keys: coco ("image", cocoid) of bench + every val2017 and
               Karpathy test / val / restval image (all val2014); sqa handled by the caller
               (strict rule: every val / test image); textvqa ("image_id", id) of the whole val
               split + ("image", sha) of the bench; docvqa ("doc"/"ucsf"/"image") of the whole
               validation split
      sqa_eval_hashes, docvqa_eval_hashes  image hashes of the used ScienceQA / DocVQA prompts
      (bench, RL fresh, calibration, lossy parts, PPO selection), for the record
    """
    out = {"images": {t: {} for t in TASKS}, "hashes": {}, "keys": {t: set() for t in TASKS}, "counts": {}}
    # bench sets (B)
    bench = {}
    for task in TASKS:
        name = BENCH_OF[task]
        manifest = md.read_manifest(bench_root, name)
        if manifest is None or len(manifest["samples"]) < md.UPSTREAM_NUM_SAMPLES:
            raise md.DataNotPreparedError(f"bench set {name} is not prepared under {bench_root}")
        bench[task] = manifest["samples"][: md.UPSTREAM_NUM_SAMPLES]
        hashes = out["hashes"].setdefault(f"bench:{name}", [])
        _manifest_files(os.path.join(bench_root, name), bench[task], name, out["images"][task], hashes)
        out["keys"][task].update(("image", sha) for sha in hashes)
    out["keys"]["coco"].update(("cocoid", int(s["info"]["cocoid"])) for s in bench["coco"])
    out["keys"]["textvqa"].update(("image_id", s["info"]["image_id"]) for s in bench["textvqa"])
    for s in bench["docvqa"]:
        out["keys"]["docvqa"].update(lp._docvqa_keys(s["info"]["docId"], s["info"]["ucsf_document_id"], s["image_sha256"]))
    # lossy sets: every part (image files); sealed / excluded ids are keys only
    lossy = {}
    for family, task in (("sqa", "sqa"), ("docvqa", "docvqa"), ("coco17", "coco")):
        manifest = lp.read_manifest(lossy_root, family)
        if manifest is None:
            raise md.DataNotPreparedError(f"lossy set {family} is not prepared under {lossy_root}")
        lossy[family] = manifest
        records = [r for recs in manifest["splits"].values() for r in recs]
        hashes = out["hashes"].setdefault(f"lossy:{family}", [])
        _manifest_files(os.path.join(lossy_root, family), records, family, out["images"][task], hashes)
        out["keys"][task].update(("image", sha) for sha in hashes)
    for r in [r for recs in lossy["docvqa"]["splits"].values() for r in recs]:
        out["keys"]["docvqa"].update(lp._docvqa_keys(r["info"]["docId"], r["info"]["ucsf_document_id"], r["image_sha256"]))
    coco17_ids = {int(i) for recs in lossy["coco17"]["splits"].values() for i in [r["sample_id"] for r in recs]}
    coco17_ids |= {int(i) for i in lossy["coco17"]["sealed"]} | {int(i) for i in lossy["coco17"]["excluded"]}
    out["keys"]["coco"].update(("cocoid", i) for i in coco17_ids)
    if os.path.isfile(VAL2017_INSTANCES):  # all 5,000 val2017 ids, not only the annotated 4,952
        with open(VAL2017_INSTANCES) as f:
            out["keys"]["coco"].update(("cocoid", int(im["id"])) for im in json.load(f)["images"])
    # RL fresh evaluation sets (ScienceQA test, DocVQA validation)
    for root in rl_roots:
        for task in ("sqa", "docvqa"):
            path = os.path.join(root, task, md.MANIFEST_NAME)
            if not os.path.isfile(path):
                continue
            with open(path) as f:
                samples = json.load(f)["samples"]
            hashes = out["hashes"].setdefault(f"rl:{root.split('/')[1]}:{task}", [])
            _manifest_files(os.path.join(root, task), samples, f"{root}/{task}", out["images"][task], hashes)
            out["keys"][task].update(("image", sha) for sha in hashes)
            if task == "docvqa":
                for s in samples:
                    out["keys"]["docvqa"].update(lp._docvqa_keys(s["info"]["docId"], s["info"]["ucsf_document_id"], s["image_sha256"]))
    # whole evaluation splits: TextVQA val image ids, DocVQA validation keys, Karpathy non-train ids
    with open(TEXTVQA_VAL_JSON) as f:
        val = json.load(f)
    out["keys"]["textvqa"].update(("image_id", d["image_id"]) for d in val["data"])
    out["counts"]["textvqa_val_images"] = len({d["image_id"] for d in val["data"]})
    with zipfile.ZipFile(KARPATHY_ZIP) as archive, archive.open(md.KARPATHY_ZIP_MEMBER) as f:
        karpathy = json.load(f)["images"]
    out["keys"]["coco"].update(("cocoid", int(im["cocoid"])) for im in karpathy if im["split"] != "train")
    docvqa_val = lp.read_docvqa_val()
    for r in docvqa_val:
        out["keys"]["docvqa"].update(lp._docvqa_keys(r["docId"], r["ucsf_document_id"], r["image_sha256"]))
    out["docvqa_val_rows"] = docvqa_val
    out["counts"]["docvqa_validation_rows"] = len(docvqa_val)
    # calibration ids (ScienceQA test qids, DocVQA validation questionIds) and PPO selection (ScienceQA val)
    with open(calibration) as f:
        calib = json.load(f)
    by_qid = {str(r["questionId"]): r for r in docvqa_val}
    for q in calib["docvqa"]:
        r = by_qid[str(q)]
        out["keys"]["docvqa"].update(lp._docvqa_keys(r["docId"], r["ucsf_document_id"], r["image_sha256"]))
    out["calibration"] = {"sqa": [str(q) for q in calib["sqa"]], "docvqa": [str(q) for q in calib["docvqa"]]}
    with open(os.path.join(scienceqa_dir, "problems.json")) as f:
        problems = json.load(f)
    with open(os.path.join(scienceqa_dir, "pid_splits.json")) as f:
        pid_splits = json.load(f)
    pairs = [(qid, i) for i, qid in enumerate(pid_splits["val"]) if problems[qid]["image"] is not None]
    random.Random(42).shuffle(pairs)
    out["ppo_val_qids"] = [q for q, _ in pairs[:PPO_VAL_NUM]]
    out["bench"] = bench
    return out


# ---------------------------------------------------------------------------------------
# downloads (each source in its own directory under raw/; logged to raw/DOWNLOAD_LOG.md)
# ---------------------------------------------------------------------------------------
class DownloadLog:
    """Markdown log of every download: one table row per file or batch, plus free text."""

    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if not os.path.isfile(path):
            with open(path, "w") as f:
                f.write("# Download log of vispec/drafter_rl/prompts.py\n\n"
                        "Every download of the drafter-RL data. Sources are public datasets; each source has its own\n"
                        "directory under raw/. Sizes and hashes are verified where the source provides them.\n\n"
                        "| time (UTC) | source | file | bytes | status | seconds |\n|---|---|---|---|---|---|\n")

    def row(self, source, name, num_bytes, status, seconds):
        with open(self.path, "rb+") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 4096))
            last = f.read().decode("utf-8", "replace").rstrip("\n").split("\n")[-1]
            if not last.startswith("|"):  # a note broke the table: start a new one
                f.write(b"\n| time (UTC) | source | file | bytes | status | seconds |\n|---|---|---|---|---|---|\n")
            f.write(f"| {utc_now()} | {source} | {name} | {num_bytes} | {status} | {seconds:.0f} |\n".encode("utf-8"))
        log(f"{source}: {name}: {status} ({num_bytes} B, {seconds:.0f}s)")

    def note(self, text):
        with open(self.path, "a") as f:
            f.write(f"\n{utc_now()} {text}\n\n")
        log(text)


def download_docvqa_train(raw_dir, dlog, rounds=3):
    """The 38 train shards into <raw_dir>/data/, each verified by size and SHA-256 (pinned);
    resumable (prepare_data.download keeps .part files). Returns the names that failed."""
    os.makedirs(os.path.join(raw_dir, "data"), exist_ok=True)
    failed = []
    for attempt in range(1, rounds + 1):
        failed = []
        for name, size, sha in DOCVQA_TRAIN_FILES:
            dest = os.path.join(raw_dir, "data", name)
            if os.path.isfile(dest) and os.path.getsize(dest) == size and pd.sha256_file(dest) == sha:
                continue
            url = HF_RESOLVE_URL.format(repo=DOCVQA_REPO, revision=DOCVQA_REVISION, name=name)
            t0 = time.time()
            try:
                pd.ensure_file(url, dest, size, sha, "docvqa_train")
                dlog.row("docvqa_train", name, size, "OK size+sha256", time.time() - t0)
            except Exception as e:  # noqa: BLE001 - logged, retried in the next round
                failed.append(name)
                dlog.row("docvqa_train", name, size, f"FAILED {type(e).__name__}: {str(e)[:120]}", time.time() - t0)
        if not failed:
            break
        dlog.note(f"docvqa_train: round {attempt}: {len(failed)} shard(s) failed; " + ("retrying" if attempt < rounds else "giving up"))
    present = sum(os.path.getsize(os.path.join(raw_dir, 'data', n)) for n, _, _ in DOCVQA_TRAIN_FILES
                  if os.path.isfile(os.path.join(raw_dir, 'data', n)))
    dlog.note(f"docvqa_train: {38 - len(failed)}/38 shards present and verified, {present} B on disk, failed: {failed or 'none'}")
    return failed


def docvqa_train_ready(raw_dir):
    """True when all 38 shards are present with the pinned sizes (hashes were verified at download)."""
    return all(os.path.isfile(os.path.join(raw_dir, "data", n)) and os.path.getsize(os.path.join(raw_dir, "data", n)) == s
               for n, s, _ in DOCVQA_TRAIN_FILES)


def download_textvqa_json(raw_dir, dlog):
    """TextVQA_0.5.1_train.json (size pinned; the S3 ETag MD5 is checked by prepare_data.download)."""
    dest = os.path.join(raw_dir, TEXTVQA_TRAIN_JSON_NAME)
    if os.path.isfile(dest) and os.path.getsize(dest) == TEXTVQA_TRAIN_JSON_SIZE:
        return dest
    os.makedirs(raw_dir, exist_ok=True)
    t0 = time.time()
    try:
        pd.download(TEXTVQA_TRAIN_JSON_URL, dest, expected_size=TEXTVQA_TRAIN_JSON_SIZE)
    except Exception as e:  # noqa: BLE001
        dlog.row("textvqa_train", TEXTVQA_TRAIN_JSON_NAME, TEXTVQA_TRAIN_JSON_SIZE, f"FAILED {type(e).__name__}: {str(e)[:120]}", time.time() - t0)
        raise
    dlog.row("textvqa_train", TEXTVQA_TRAIN_JSON_NAME, os.path.getsize(dest), f"OK size (+MD5 vs ETag), sha256 {pd.sha256_file(dest)}", time.time() - t0)
    return dest


def download_textvqa_images(raw_dir, image_ids, dlog):
    """Members train_images/<image_id>.jpg of train_val_images.zip by HTTP range requests
    (prepare_data.extract_zip_members, CRC-32 verified, present files kept)."""
    members = {f"{TEXTVQA_IMAGE_DIR}/{i}.jpg": os.path.join(raw_dir, TEXTVQA_IMAGE_DIR, f"{i}.jpg") for i in image_ids}
    t0 = time.time()
    try:
        stats = pd.extract_zip_members(TEXTVQA_ZIP_URL, members, "textvqa_train")
    except Exception as e:  # noqa: BLE001
        dlog.row("textvqa_train", f"{len(members)} zip members", 0, f"FAILED {type(e).__name__}: {str(e)[:120]}", time.time() - t0)
        raise
    total = sum(os.path.getsize(p) for p in members.values())
    dlog.row("textvqa_train", f"{len(members)} members of train_val_images.zip", total,
             f"OK CRC-32; extracted {stats['extracted']} now, {stats.get('requests', 0)} range requests, "
             f"{stats.get('bytes_fetched', 0)} B fetched", time.time() - t0)
    return members


def download_coco_images(raw_dir, filenames, dlog, workers=8):
    """Single-file downloads of train2014 images (decodable files kept; S3 ETag MD5 checked by
    prepare_data.download; up to COCO_FETCH_ROUNDS rounds over the images still missing)."""
    jobs = [(COCO_TRAIN_IMAGE_URL.format(filename=name), os.path.join(raw_dir, name)) for name in filenames]
    t0 = time.time()
    for attempt in range(1, COCO_FETCH_ROUNDS + 1):
        try:
            pd.fetch_images(jobs, workers, "coco_train2014")
            break
        except RuntimeError as e:
            dlog.note(f"coco_train2014: round {attempt}: {e}")
            if attempt == COCO_FETCH_ROUNDS:
                dlog.row("coco_train2014", f"{len(jobs)} images", 0, "FAILED after retries", time.time() - t0)
                raise
    total = sum(os.path.getsize(dest) for _, dest in jobs)
    dlog.row("coco_train2014", f"{len(jobs)} train2014 images", total, "OK decodable (+MD5 vs ETag)", time.time() - t0)
    return {name: dest for name, (_, dest) in zip(filenames, jobs)}


# ---------------------------------------------------------------------------------------
# manifests
# ---------------------------------------------------------------------------------------
def _record(task, data_root, index, native_id, question, row, image_file, info, facts, image_sha256=None):
    """Manifest entry of one prompt. `facts` caches image_facts per image file."""
    if image_file not in facts:
        facts[image_file] = pd.image_facts(os.path.join(data_root, image_file), IMAGE_PIPELINES[task])
    if image_sha256 is not None and facts[image_file]["image_sha256"] != image_sha256:
        raise RuntimeError(f"{task}: {os.path.join(data_root, image_file)} does not hold the image of sample {native_id}")
    record = {
        "index": index, "sample_id": sample_id_of(task, native_id), "task": task, "id": str(native_id),
        "prompt_style": PROMPT_STYLES[task], "image_pipeline": IMAGE_PIPELINES[task],
        "question": question, "row": row, "image_file": image_file,
    }
    record.update(facts[image_file])
    record["info"] = info
    return record


def manifest_dir(data_root=DEFAULT_ROOT):
    return os.path.join(data_root, MANIFEST_DIR)


def manifest_path(data_root, name):
    return os.path.join(manifest_dir(data_root), f"{name}.json")


def read_manifest(data_root, name):
    """Parsed manifest of a set ("train", "v", "probe"), or None when there is none;
    ValueError for a damaged file."""
    path = manifest_path(data_root, name)
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        manifest = json.load(f)
    if manifest.get("format_version") != MANIFEST_VERSION or manifest.get("set") != name:
        raise ValueError(f"{path}: not a version-{MANIFEST_VERSION} manifest of '{name}'")
    samples = manifest.get("samples")
    if not isinstance(samples, list) or any(s.get("index") != i for i, s in enumerate(samples)):
        raise ValueError(f"{path}: the sample list is damaged")
    return manifest


def build_set_manifest(name, samples, extra):
    import datasets
    import numpy
    import PIL
    import pyarrow

    ids = [s["sample_id"] for s in samples]
    if len(set(ids)) != len(ids):
        raise RuntimeError(f"{name}: sample ids are not unique")
    counts = {task: sum(1 for s in samples if s["task"] == task) for task in TASKS}
    manifest = {
        "format_version": MANIFEST_VERSION,
        "set": name,
        "num_samples": len(samples),
        "num_samples_by_task": counts,
        "seed": {"group_order": f"{SEED_PREFIX}:<task>", "probe": PROBE_SEED},
        "prompt_styles": PROMPT_STYLES,
        "image_pipelines": IMAGE_PIPELINES,
        "ids_digest": md.ids_digest(ids),
        "versions": {"python": sys.version.split()[0], "datasets": datasets.__version__, "numpy": numpy.__version__,
                     "pillow": PIL.__version__, "pyarrow": pyarrow.__version__},
        "created": utc_now(),
    }
    manifest.update(extra)
    manifest["samples"] = samples
    return manifest


class DrlPromptSet(md.PromptSet):
    """One of the sets ("train", "v", "probe"); index i is the position in the manifest. The
    user turn, image decoding, processor and chat template are those of motivation.data for the
    sample's task (bench prompt style / image pipeline), so the tensors equal what the bench
    builder makes of the same content."""

    def __init__(self, name, root, samples, manifest=None):
        self.spec = md.DatasetSpec(name, "mixed", "mixed", None, len(samples))
        self.name = name
        self.root = root  # data root: image_file is relative to it
        self.manifest = {k: v for k, v in (manifest or {}).items() if k != "samples"}
        self._samples = list(samples)

    def task(self, i):
        return self._samples[i]["task"]

    def meta(self, i):
        meta = super().meta(i)
        meta.update(set=self.name, task=self.task(i), prompt_style=PROMPT_STYLES[self.task(i)],
                    image_pipeline=IMAGE_PIPELINES[self.task(i)], image_sha256=self._samples[i]["image_sha256"])
        return meta

    def image(self, i):
        return md.decode_image(self.image_path(i), IMAGE_PIPELINES[self.task(i)])

    def examples(self, i):
        return [
            {"role": "system", "content": [{"type": "text", "text": md.SYSTEM_PROMPT}]},
            {"role": "user", "content": md.user_content(PROMPT_STYLES[self.task(i)], self._samples[i])},
        ]

    def _processor(self, model_path, i=0):
        return md.get_processor(model_path, **md.processor_kwargs(PROMPT_STYLES[self.task(i)], model_path))

    def prompt_text(self, i, model_path):
        return self._processor(model_path, i).apply_chat_template(self.examples(i), add_generation_prompt=True)

    def build_inputs(self, i, model_path, device="cuda:0"):
        examples, images = self.messages(i)
        processor = self._processor(model_path, i)
        inputs = processor(images=images, text=processor.apply_chat_template(examples, add_generation_prompt=True),
                           return_tensors="pt")
        return inputs if device is None else inputs.to(device)


def load(name, data_root=DEFAULT_ROOT, num_samples=None, strict=True):
    """Prompt set `name` of SETS (its first num_samples prompts; None = all). strict=True raises
    DataNotPreparedError when the manifest is missing or an image file is missing / truncated;
    strict=False warns and returns the usable samples."""
    if name not in SETS:
        raise ValueError(f"unknown prompt set '{name}', choose from {', '.join(SETS)}")
    problems, samples, manifest = [], [], None
    try:
        manifest = read_manifest(data_root, name)
    except (ValueError, OSError) as e:
        problems.append(str(e))
    else:
        if manifest is None:
            problems.append(f"{manifest_path(data_root, name)} does not exist")
        else:
            samples = manifest["samples"] if num_samples is None else manifest["samples"][:num_samples]
            if num_samples is not None and len(samples) < num_samples:
                problems.append(f"only {len(samples)} of the requested {num_samples} samples are prepared")
            bad = [s for s in samples if not md.image_file_ok(data_root, s)]
            if bad:
                problems.append(f"{len(bad)} image file(s) missing or truncated, e.g. {os.path.join(data_root, bad[0]['image_file'])}")
                samples = [s for s in samples if md.image_file_ok(data_root, s)]
    if problems:
        message = f"prompt set '{name}' is not ready under {data_root!r}: {'; '.join(problems)}.\nRun:  python -I vispec/drafter_rl/prompts.py --build --data-root {data_root}"
        if strict:
            raise md.DataNotPreparedError(message)
        print(f"[drafter_rl.prompts] WARNING: {message}\n  continuing with {len(samples)} sample(s)", file=sys.stderr)
    return DrlPromptSet(name, data_root, samples, manifest)


# ---------------------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------------------
def visual_check(task, selected, eval_images, parts_of):
    """visual_groups (tolerance 64) over the selected images and the evaluation images of the
    task: raises when a selected image is one image with an evaluation image, or when a Train
    image is one image with a V image. selected = {sha: bytes}, parts_of = {sha: part}.
    Returns the representative map and counts."""
    images = dict(eval_images)
    images.update(selected)
    t0 = time.time()
    visual = lp.visual_groups(images, VISUAL_TOLERANCE)
    eval_reps = {visual[sha] for sha in eval_images}
    hits = [sha for sha in selected if visual[sha] in eval_reps]
    if hits:
        raise RuntimeError(f"{task}: {len(hits)} selected image(s) are visually one image with an evaluation image, e.g. {hits[0]}")
    rep_part = {}
    for sha, part in parts_of.items():
        rep = visual[sha]
        if rep in rep_part and rep_part[rep] != part:
            raise RuntimeError(f"{task}: a Train image and a V image are one image (representative {rep})")
        rep_part[rep] = part
    groups = len({visual[sha] for sha in selected})
    return visual, {"images_checked": len(images), "selected": len(selected), "selected_visual_groups": groups,
                    "seconds": round(time.time() - t0, 1)}


def build(args):
    """Selection, downloads of the needed images and the manifests of Train, V and probe.
    Returns the README text. Every step is resumable; nothing is written to an existing file
    outside the data root."""
    import numpy as np

    data_root = args.data_root
    dlog = DownloadLog(os.path.join(data_root, DOWNLOAD_LOG))
    os.makedirs(manifest_dir(data_root), exist_ok=True)
    t_start = time.time()
    log("reading the evaluation sets (bench, lossy, RL fresh / calibration, PPO selection) ...")
    ev = evaluation_sets(args.bench_root, args.lossy_root)
    report = {"evaluation": {k: len(v) for k, v in ev["hashes"].items()}, "tasks": {}, "shortfall": None}
    records = {part: {task: [] for task in TASKS} for part in PARTS}
    selections = {}
    facts = {}

    # ---- ScienceQA (local parquet): strict pool by visual groups over train + val + test + eval files
    log("sqa: reading train / val / test problems with an image ...")
    problems, train_rows = read_sqa_rows("train", args.scienceqa_dir, with_bytes=True)
    _, val_rows = read_sqa_rows("val", args.scienceqa_dir, with_bytes=True)
    _, test_rows = read_sqa_rows("test", args.scienceqa_dir, with_bytes=True)
    images = {r["image_sha256"]: r["image"] for rows in (train_rows, val_rows, test_rows) for r in rows}
    images.update(ev["images"]["sqa"])  # evaluation files (all val / test pictures anyway)
    log(f"sqa: visual_groups over {len(images)} images (tolerance {VISUAL_TOLERANCE}) ...")
    t0 = time.time()
    visual = lp.visual_groups(images, VISUAL_TOLERANCE)
    heldout = {r["image_sha256"] for rows in (val_rows, test_rows) for r in rows} | set(ev["images"]["sqa"])
    banned = {("image", visual[sha]) for sha in heldout}
    sqa_ids = [r["qid"] for r in train_rows]
    sqa_keys = {r["qid"]: [("image", visual[r["image_sha256"]])] for r in train_rows}
    sel = select_task("sqa", sqa_ids, sqa_keys, banned)
    selections["sqa"] = sel
    by_qid = {r["qid"]: r for r in train_rows}
    log(f"sqa: {len(train_rows)} train problems -> pool {len(sqa_ids) - len(sel['excluded'])} "
        f"in {sel['num_groups']} groups; V {len(sel['splits']['v'])}, Train {len(sel['splits']['train'])}, "
        f"sealed {len(sel['sealed'])} ({time.time() - t0:.0f}s)")
    # calibration / PPO / bench qids are val / test problems: none can be a train qid, but assert the images too
    for part in PARTS:
        for index, qid in enumerate(sel["splits"][part]):
            problem, row = problems[qid], by_qid[qid]
            image_file = pd.store_image(data_root, os.path.join(IMAGE_DIR, "sqa", qid), row["image"])
            info = {key: problem[key] for key in ("subject", "topic", "category", "skill", "grade", "task")}
            info.update(num_choices=len(problem["choices"]), choices=list(problem["choices"]),
                        options=dict(zip(md.SQA_OPTIONS, problem["choices"])), answer=md.SQA_OPTIONS[problem["answer"]],
                        image_group=visual[row["image_sha256"]], split="train")
            rec = _record("sqa", data_root, index, qid, problem["question"], row["row"], image_file, info, facts, row["image_sha256"])
            rec["problem"] = {key: problem[key] for key in ("question", "choices", "answer", "hint", "lecture", "solution")}
            records[part]["sqa"].append(rec)
    report["tasks"]["sqa"] = {
        "pool": "ScienceQA train problems with an image, minus every visual look-alike of a val / test image (strict)",
        "train_problems_with_image": len(train_rows), "val": len(val_rows), "test": len(test_rows),
        "visual_images": len(images), "visual_seconds": round(time.time() - t0, 1),
        "pool_problems": len(sqa_ids) - len(sel["excluded"]), "pool_groups": sel["num_groups"],
        "excluded_problems": len(sel["excluded"]), "sealed": len(sel["sealed"]), "siblings": len(sel["siblings"]),
        "subjects": {part: dict(sorted(_count(problems[q]["subject"] for q in sel["splits"][part]).items())) for part in PARTS},
    }
    del images, train_rows, val_rows, test_rows

    # ---- DocVQA: all 38 train shards (or the validation fallback), strict ban of every validation key
    docvqa_source = "train"
    raw_docvqa = os.path.join(data_root, DOCVQA_RAW)
    shards_ok = docvqa_train_ready(raw_docvqa)
    if not shards_ok and not args.docvqa_fallback:
        log("docvqa: downloading the train shards ...")
        failed = download_docvqa_train(raw_docvqa, dlog)
        shards_ok = not failed
        if not shards_ok:
            dlog.note(f"docvqa_train: download incomplete ({len(failed)} shard(s)); falling back to the unused validation pages")
    if shards_ok and not args.docvqa_fallback:
        paths = docvqa_shard_paths(raw_docvqa)
        log("docvqa: reading the 38 train shards (metadata + image hashes) ...")
        t0 = time.time()
        doc_rows = read_docvqa_rows(paths)
        log(f"docvqa: {len(doc_rows)} train questions, {len({r['docId'] for r in doc_rows})} docIds, "
            f"{len({r['ucsf_document_id'] for r in doc_rows})} UCSF documents, {len({r['image_sha256'] for r in doc_rows})} distinct images ({time.time() - t0:.0f}s)")
        banned = ev["keys"]["docvqa"]
    else:
        docvqa_source = "validation_fallback"
        dlog.note("docvqa: FALLBACK to the unused DocumentVQA validation pages grouped by UCSF document (train shards unavailable)")
        doc_rows = [dict(r, shard=None) for r in ev["docvqa_val_rows"]]
        used = set()  # only the keys of used validation prompts (bench, lossy parts, RL, calibration) count here
        for label, hashes in ev["hashes"].items():
            if label.endswith("docvqa"):
                used.update(("image", sha) for sha in hashes)
        by_qid = {str(r["questionId"]): r for r in doc_rows}
        for recs in (lp.read_manifest(args.lossy_root, "docvqa")["splits"].values()):
            for r in recs:
                used.update(lp._docvqa_keys(r["info"]["docId"], r["info"]["ucsf_document_id"], r["image_sha256"]))
        for s in ev["bench"]["docvqa"]:
            used.update(lp._docvqa_keys(s["info"]["docId"], s["info"]["ucsf_document_id"], s["image_sha256"]))
        for q in ev["calibration"]["docvqa"]:
            r = by_qid[q]
            used.update(lp._docvqa_keys(r["docId"], r["ucsf_document_id"], r["image_sha256"]))
        for root in RL_BENCH_ROOTS:
            path = os.path.join(root, "docvqa", md.MANIFEST_NAME)
            if os.path.isfile(path):
                with open(path) as f:
                    for s in json.load(f)["samples"]:
                        used.update(lp._docvqa_keys(s["info"]["docId"], s["info"]["ucsf_document_id"], s["image_sha256"]))
        banned = used
        paths = None
    doc_ids = [str(r["questionId"]) for r in doc_rows]
    doc_keys = {str(r["questionId"]): lp._docvqa_keys(r["docId"], r["ucsf_document_id"], r["image_sha256"]) for r in doc_rows}
    sel = shortfall_select(doc_ids, doc_keys, banned)
    selections["docvqa"] = sel
    gap = sel["gap"]
    log(f"docvqa ({docvqa_source}): {sel['num_groups']} disjoint UCSF groups; rule: {sel['rule']}; "
        f"V {len(sel['splits']['v'])}, Train {len(sel['splits']['train'])}, sealed {len(sel['sealed'])}, gap {gap}")
    by_qid = {str(r["questionId"]): r for r in doc_rows}
    chosen = {q for part in PARTS for q in sel["splits"][part]}
    if docvqa_source == "train":
        doc_images = docvqa_images(paths, doc_rows, chosen)
    else:
        doc_by_doc = lp.docvqa_images({by_qid[q]["docId"] for q in chosen})
        doc_images = {q: doc_by_doc[by_qid[q]["docId"]] for q in chosen}
    for part in PARTS:
        for index, q in enumerate(sel["splits"][part]):
            r = by_qid[q]
            data = doc_images[q]
            if hashlib.sha256(data).hexdigest() != r["image_sha256"]:
                raise RuntimeError(f"docvqa: image bytes of question {q} changed between passes")
            image_file = pd.store_image(data_root, os.path.join(IMAGE_DIR, "docvqa", f"{r['docId']}_{r['image_sha256'][:8]}"), data)
            info = {key: r[key] for key in DOCVQA_FIELDS if key != "question"}
            info["split"] = docvqa_source
            records[part]["docvqa"].append(_record("docvqa", data_root, index, q, r["question"], r["row"], image_file, info, facts, r["image_sha256"]))
    report["tasks"]["docvqa"] = {
        "pool": f"HuggingFaceM4/DocumentVQA@{DOCVQA_REVISION[:8]} {docvqa_source}; groups by docId + UCSF id + image SHA-256; "
                "every group sharing a key with a validation row (or, in the fallback, with a used validation prompt) dropped",
        "questions": len(doc_rows), "docIds": len({r["docId"] for r in doc_rows}), "ucsf_documents": len({r["ucsf_document_id"] for r in doc_rows}),
        "distinct_images": len({r["image_sha256"] for r in doc_rows}), "pool_groups": sel["num_groups"],
        "excluded_questions": len(sel["excluded"]), "sealed": len(sel["sealed"]), "siblings": len(sel["siblings"]),
        "rule": sel["rule"], "gap": gap, "per_group": sel["per_group"],
    }
    if gap:
        report["shortfall"] = {"docvqa_train": len(sel["splits"]["train"]), "textvqa_extra": gap, "rule": sel["rule"]}

    # ---- COCO: Karpathy train (train2014), one group per image
    coco_rows = read_karpathy_train(args.karpathy_zip)
    coco_ids = [str(r["cocoid"]) for r in coco_rows]
    coco_keys = {str(r["cocoid"]): [("cocoid", r["cocoid"])] for r in coco_rows}
    sel = select_task("coco", coco_ids, coco_keys, ev["keys"]["coco"])
    selections["coco"] = sel
    by_id = {str(r["cocoid"]): r for r in coco_rows}
    log(f"coco: {len(coco_rows)} Karpathy train images, {len(sel['excluded'])} excluded; V {len(sel['splits']['v'])}, "
        f"Train {len(sel['splits']['train'])}, sealed {len(sel['sealed'])}")
    chosen = [by_id[i] for part in PARTS for i in sel["splits"][part]]
    raw_coco = os.path.join(data_root, COCO_RAW)
    download_coco_images(raw_coco, [r["filename"] for r in chosen], dlog, args.workers)
    for part in PARTS:
        for index, i in enumerate(sel["splits"][part]):
            r = by_id[i]
            image_file = os.path.join(COCO_RAW, r["filename"])
            info = {"cocoid": r["cocoid"], "imgid": r["imgid"], "filename": r["filename"], "split": "train", "filepath": r["filepath"]}
            records[part]["coco"].append(_record("coco", data_root, index, i, "", r["row"], image_file, info, facts))
    report["tasks"]["coco"] = {"pool": "COCO Karpathy train (train2014 files), one group per image", "images": len(coco_rows),
                               "excluded": len(sel["excluded"]), "sealed": len(sel["sealed"])}

    # ---- TextVQA: train json, one question per image_id (+ the DocVQA gap)
    raw_textvqa = os.path.join(data_root, TEXTVQA_RAW)
    json_path = download_textvqa_json(raw_textvqa, dlog)
    tv_rows = read_textvqa_train(json_path)
    tv_ids = [r["qid"] for r in tv_rows]
    tv_keys = {r["qid"]: [("image_id", r["image_id"])] for r in tv_rows}
    sizes = {"v": SIZES["v"]["textvqa"], "train": SIZES["train"]["textvqa"] + gap}
    sel = select_task("textvqa", tv_ids, tv_keys, ev["keys"]["textvqa"], sizes=sizes)
    selections["textvqa"] = sel
    by_qid = {r["qid"]: r for r in tv_rows}
    log(f"textvqa: {len(tv_rows)} train questions on {len({r['image_id'] for r in tv_rows})} images, {len(sel['excluded'])} excluded; "
        f"V {len(sel['splits']['v'])}, Train {len(sel['splits']['train'])} (gap {gap}), sealed {len(sel['sealed'])}")
    image_ids = [by_qid[q]["image_id"] for part in PARTS for q in sel["splits"][part]]
    if len(set(image_ids)) != len(image_ids):
        raise RuntimeError("textvqa: two selected questions share an image")
    download_textvqa_images(raw_textvqa, image_ids, dlog)
    for part in PARTS:
        for index, q in enumerate(sel["splits"][part]):
            r = by_qid[q]
            image_file = os.path.join(TEXTVQA_RAW, TEXTVQA_IMAGE_DIR, f"{r['image_id']}.jpg")
            info = {"question_id": int(q), "image_id": r["image_id"], "answers": r["answers"], "split": "train"}
            records[part]["textvqa"].append(_record("textvqa", data_root, index, q, r["question"], r["row"], image_file, info, facts))
    report["tasks"]["textvqa"] = {"pool": "TextVQA_0.5.1_train.json, one question per image_id", "questions": len(tv_rows),
                                  "images": len({r["image_id"] for r in tv_rows}), "excluded": len(sel["excluded"]),
                                  "sealed": len(sel["sealed"]), "siblings": len(sel["siblings"]), "train_size": sizes["train"]}

    # ---- disjointness asserts (G0.2), visual checks and the probe
    log("disjointness asserts ...")
    report["disjointness"] = disjointness_asserts(records, ev, visual_sqa=visual)
    if not args.skip_visual_check:
        report["visual_checks"] = {}
        for task in ("coco", "textvqa", "docvqa"):
            selected, parts_of = {}, {}
            for part in PARTS:
                for r in records[part][task]:
                    with open(os.path.join(data_root, r["image_file"]), "rb") as f:
                        selected[r["image_sha256"]] = f.read()
                    parts_of[r["image_sha256"]] = part
            eval_images = dict(ev["images"][task])
            if task == "docvqa" and docvqa_source == "train":
                eval_images.update(docvqa_val_images())
            log(f"{task}: visual check over {len(selected)} selected + {len(eval_images)} evaluation images ...")
            _, stats = visual_check(task, selected, eval_images, parts_of)
            report["visual_checks"][task] = stats
            log(f"{task}: visual check passed ({stats})")
        report["visual_checks"]["sqa"] = {"note": "the strict pool is defined by visual_groups over train + val + test + evaluation files",
                                          "images_checked": report["tasks"]["sqa"]["visual_images"]}
    train_samples = _flatten(records["train"])
    v_samples = _flatten(records["v"])
    probe_ids = draw_probe({task: [r["id"] for r in records["train"][task]] for task in TASKS})
    by_sid = {r["sample_id"]: r for r in train_samples}
    probe_samples = []
    for task in TASKS:
        for native in probe_ids[task]:
            src = by_sid[sample_id_of(task, native)]
            rec = dict(src, index=len(probe_samples), train_index=src["index"])
            probe_samples.append(rec)
    sources = {
        "coco": {"annotations": md.KARPATHY_ZIP_URL, "annotations_sha256": md.KARPATHY_ZIP_SHA256, "images": COCO_TRAIN_IMAGE_URL},
        "sqa": dict(SCIENCEQA_SOURCES["train"], files=[os.path.basename(f) for f in lp.hf_parquet_files(SCIENCEQA_SOURCES["train"])],
                    problems="vispec/data/scienceqa/problems.json + pid_splits.json"),
        "textvqa": {"questions": TEXTVQA_TRAIN_JSON_URL, "questions_sha256": pd.sha256_file(json_path), "images": TEXTVQA_ZIP_URL,
                    "images_from": "HTTP range requests"},
        "docvqa": {"repo": DOCVQA_REPO, "revision": DOCVQA_REVISION, "split": docvqa_source,
                   "files": [n for n, _, _ in DOCVQA_TRAIN_FILES] if docvqa_source == "train" else [os.path.basename(f) for f in lp.hf_parquet_files(DOCVQA_VAL)]},
    }
    extra = {"sources": sources, "shortfall": report["shortfall"], "docvqa_source": docvqa_source,
             "evaluation_sets": report["evaluation"], "disjointness": report["disjointness"]}
    manifests = {
        "train": build_set_manifest("train", train_samples, dict(extra, sizes=SIZES["train"], per_group=PER_GROUP)),
        "v": build_set_manifest("v", v_samples, dict(extra, sizes=SIZES["v"], per_group=PER_GROUP)),
        "probe": build_set_manifest("probe", probe_samples, {"per_task": PROBE_PER_TASK, "seed": {"probe": PROBE_SEED},
                                                              "rule": "numpy.random.default_rng(20261130).choice(sorted Train ids of the task, 16, replace=False)",
                                                              "train_ids_digest": md.ids_digest([s["sample_id"] for s in train_samples])}),
    }
    for name, manifest in manifests.items():
        pd.write_json(manifest_path(data_root, name), manifest)
    for task, sel in selections.items():
        pd.write_json(os.path.join(manifest_dir(data_root), f"selection_{task}.json"), {
            "task": task, "seed": f"{SEED_PREFIX}:{task}", "parts": sel["parts"], "per_group": sel["per_group"],
            "num_groups": sel["num_groups"], "rule": sel.get("rule"), "gap": sel.get("gap", 0),
            "num_samples": {**{p: len(sel["splits"][p]) for p in PARTS}, "sealed": len(sel["sealed"]),
                            "excluded": len(sel["excluded"]), "siblings": len(sel["siblings"])},
            "ids_digest": {p: md.ids_digest(sel["splits"][p]) for p in PARTS},
            "splits": sel["splits"], "sealed": sel["sealed"], "excluded": sel["excluded"], "siblings": sel["siblings"],
            "groups": sel["groups"],  # visited groups in source order: fill_parts(groups, parts, per_group, seeded_rng(task)) replays the fill
            "created": utc_now(),
        })
    readme = write_readme(data_root, manifests, report, selections, time.time() - t_start)
    problems = check(data_root, deep=False)
    if problems:
        raise RuntimeError(f"verification failed after writing: {problems[0]} ({len(problems)} problem(s))")
    log(f"done: Train {len(train_samples)}, V {len(v_samples)}, probe {len(probe_samples)} ({(time.time() - t_start) / 60:.1f} min)")
    return readme


def _count(values):
    out = {}
    for v in values:
        out[v] = out.get(v, 0) + 1
    return out


def _flatten(by_task):
    out = []
    for task in TASKS:
        for r in by_task[task]:
            out.append(dict(r, index=len(out)))
    return out


def record_keys(r):
    """Group keys of a manifest record: image SHA-256, and per task the cocoid / visual group /
    image_id / docId + UCSF id."""
    keys = {("image", r["image_sha256"])}
    info = r["info"]
    if r["task"] == "coco":
        keys.add(("cocoid", int(info["cocoid"])))
    elif r["task"] == "sqa":
        keys.add(("visual", info["image_group"]))
    elif r["task"] == "textvqa":
        keys.add(("image_id", info["image_id"]))
    elif r["task"] == "docvqa":
        keys.update({("doc", info["docId"]), ("ucsf", info["ucsf_document_id"])})
    return keys


def disjointness_asserts(records, ev, visual_sqa=None):
    """G0.2: Train / V share no image SHA-256, visual group (ScienceQA), cocoid, image_id, docId
    or UCSF id with any evaluation prompt, and not with each other. Raises on a violation;
    returns the counts that were checked."""
    eval_hashes = {sha for hashes in ev["hashes"].values() for sha in hashes}
    checked = {"records": 0, "eval_image_hashes": len(eval_hashes)}
    sqa_eval_reps = {visual_sqa[sha] for sha in ev["images"]["sqa"] if sha in visual_sqa} if visual_sqa else set()
    all_keys = {part: set() for part in PARTS}
    for part in PARTS:
        for task in TASKS:
            for r in records[part][task]:
                checked["records"] += 1
                if r["image_sha256"] in eval_hashes:
                    raise RuntimeError(f"{r['sample_id']}: its image is an evaluation image")
                keys = record_keys(r)
                banned = ev["keys"][task]
                if task == "sqa":
                    rep = visual_sqa[r["image_sha256"]] if visual_sqa else r["info"]["image_group"]
                    if rep in sqa_eval_reps:
                        raise RuntimeError(f"{r['sample_id']}: its picture is one image with an evaluation picture")
                    if r["id"] in ev["ppo_val_qids"] or r["id"] in ev["calibration"]["sqa"]:
                        raise RuntimeError(f"{r['sample_id']}: a PPO-selection / calibration problem")
                elif keys & banned:
                    raise RuntimeError(f"{r['sample_id']}: shares {sorted(keys & banned)[:3]} with an evaluation prompt")
                if task == "docvqa" and r["id"] in ev["calibration"]["docvqa"]:
                    raise RuntimeError(f"{r['sample_id']}: a calibration question")
                all_keys[part] |= {(task,) + k for k in keys}
    overlap = all_keys["train"] & all_keys["v"]
    if overlap:
        raise RuntimeError(f"Train and V share {len(overlap)} group key(s), e.g. {sorted(overlap)[:3]}")
    checked["train_keys"] = len(all_keys["train"])
    checked["v_keys"] = len(all_keys["v"])
    return checked


def write_readme(data_root, manifests, report, selections, seconds):
    lines = ["# Drafter-RL prompt sets (Train / V / probe)", "",
             f"Built {utc_now()} by `python -I vispec/drafter_rl/prompts.py --build` in {seconds / 60:.1f} min. "
             "Registered rules: PREREG_draft_v2.md section 3.1, design/data_plan.md sections 5-6 (reduced scope 2026-12-01: "
             "no sealed set C, no O probes, no T=1 sets).", "",
             "## Counts", "", "| set | total | coco | sqa | textvqa | docvqa | ids_digest |", "|---|---|---|---|---|---|---|"]
    for name, m in manifests.items():
        c = m["num_samples_by_task"]
        lines.append(f"| {name} | {m['num_samples']} | {c['coco']} | {c['sqa']} | {c['textvqa']} | {c['docvqa']} | `{m['ids_digest']}` |")
    lines += ["", "| task | pool | groups | V | Train | sealed (ids of unused groups) | siblings (unused ids of used groups) | excluded (evaluation look-alikes) |",
              "|---|---|---|---|---|---|---|---|"]
    for task in TASKS:
        sel = selections[task]
        lines.append(f"| {task} | {report['tasks'][task]['pool']} | {sel['num_groups']} | {len(sel['splits']['v'])} | "
                     f"{len(sel['splits']['train'])} | {len(sel['sealed'])} | {len(sel['siblings'])} | {len(sel['excluded'])} |")
    lines += ["", "## Rules", "",
              "- Group order: `random.Random('drl-20261130:<task>')` over the groups; V (50 per task) filled first, then Train; "
              "at most 1 prompt per group (ScienceQA at most 2, drawn with the same generator); the remainder is the sealed reserve "
              "(`selection_<task>.json`).",
              "- Probe: 16 Train ids per task, `numpy.random.default_rng(20261130).choice(sorted Train ids, 16, replace=False)` "
              "(a fresh generator per task); `probe.json` records `train_index`.",
              f"- DocVQA rule applied: {report['tasks']['docvqa']['rule']} (source: {manifests['train']['docvqa_source']}).",
              f"- Shortfall: {report['shortfall'] or 'none (Train = 6,000 as planned)'}.",
              "- Templates and image pipelines are those of the bench sets (`motivation.data.user_content`, `decode_image`): "
              "coco caption / datasets_path, sqa QCM-ALE / datasets_bytes, textvqa OCR / datasets_from_list (JPEG q75), docvqa OCR / datasets_bytes.",
              "", "## Sources", ""]
    for task, src in manifests["train"]["sources"].items():
        lines.append(f"- {task}: `{json.dumps(src, ensure_ascii=False)}`")
    lines += ["", "Raw downloads (bytes, verification, failures): `raw/DOWNLOAD_LOG.md`.", "", "## Disjointness (G0.2)", "",
              f"- Evaluation sets read: {json.dumps(report['evaluation'])}",
              f"- Asserts passed: {json.dumps(report['disjointness'])}"]
    if "visual_checks" in report:
        lines.append(f"- Visual groups (tolerance {VISUAL_TOLERANCE}): {json.dumps(report['visual_checks'])}")
    lines += ["", "## Task details", "", "```json", json.dumps(report["tasks"], indent=1, ensure_ascii=False), "```", ""]
    text = "\n".join(lines)
    pd.atomic_write(os.path.join(manifest_dir(data_root), "README.md"), text.encode("utf-8"))
    return text


# ---------------------------------------------------------------------------------------
# check
# ---------------------------------------------------------------------------------------
def check(data_root=DEFAULT_ROOT, deep=True):
    """Problems of the prepared sets as a list of strings; empty = ready. Local files only;
    deep=True also hashes every image file. Checks counts per set and task, unique ids, the
    ids_digest, the probe (16 Train ids per task, train_index), Train / V key disjointness and
    the image files."""
    problems, hashes = [], {}
    manifests = {}
    for name in SETS:
        try:
            manifest = read_manifest(data_root, name)
        except (ValueError, OSError) as e:
            problems.append(str(e))
            continue
        if manifest is None:
            problems.append(f"{manifest_path(data_root, name)} does not exist")
            continue
        manifests[name] = manifest
        samples = manifest["samples"]
        ids = [s["sample_id"] for s in samples]
        if len(set(ids)) != len(ids):
            problems.append(f"{name}: sample ids are not unique")
        if manifest["ids_digest"] != md.ids_digest(ids):
            problems.append(f"{name}: ids_digest does not match the samples")
        counts = {task: sum(1 for s in samples if s["task"] == task) for task in TASKS}
        if manifest["num_samples"] != len(samples) or manifest["num_samples_by_task"] != counts:
            problems.append(f"{name}: recorded counts differ from the samples")
        if name in ("train", "v"):
            expected = dict(SIZES[name])
            if name == "train" and manifest.get("shortfall"):
                expected["docvqa"] = manifest["shortfall"]["docvqa_train"]
                expected["textvqa"] += manifest["shortfall"]["textvqa_extra"]
            if counts != expected:
                problems.append(f"{name}: counts {counts}, expected {expected}")
        if name == "probe" and counts != {task: PROBE_PER_TASK for task in TASKS}:
            problems.append(f"probe: counts {counts}")
        for s in samples:
            path = os.path.join(data_root, s["image_file"])
            if not os.path.isfile(path):
                problems.append(f"missing {path}")
            elif os.path.getsize(path) != s["image_bytes"]:
                problems.append(f"wrong size {path}")
            elif deep:
                if path not in hashes:
                    hashes[path] = pd.sha256_file(path)
                if hashes[path] != s["image_sha256"]:
                    problems.append(f"checksum mismatch {path}")
    if {"train", "v"} <= set(manifests):
        keys = {}
        for name in ("train", "v"):
            keys[name] = {(s["task"],) + k for s in manifests[name]["samples"] for k in record_keys(s)}
        if keys["train"] & keys["v"]:
            problems.append(f"Train and V share {len(keys['train'] & keys['v'])} group key(s)")
    if {"train", "probe"} <= set(manifests):
        train = {s["sample_id"]: s for s in manifests["train"]["samples"]}
        for s in manifests["probe"]["samples"]:
            src = train.get(s["sample_id"])
            if src is None or src["index"] != s.get("train_index") or src["image_sha256"] != s["image_sha256"]:
                problems.append(f"probe: {s['sample_id']} is not a Train sample (or train_index is wrong)")
        drawn = draw_probe({task: [s["id"] for s in manifests["train"]["samples"] if s["task"] == task] for task in TASKS})
        listed = {task: [s["id"] for s in manifests["probe"]["samples"] if s["task"] == task] for task in TASKS}
        if drawn != listed:
            problems.append("probe: the listed ids are not the registered draw over the sorted Train ids")
    return problems


def summary(data_root=DEFAULT_ROOT):
    parts = []
    for name in SETS:
        m = read_manifest(data_root, name)
        if m is not None:
            parts.append(f"{name} {m['num_samples']} ({', '.join(f'{t} {n}' for t, n in m['num_samples_by_task'].items())})")
    return "; ".join(parts)


# ---------------------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------------------
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--download", metavar="SOURCE", choices=("docvqa",), help="download a source only (docvqa: the 38 train shards)")
    action.add_argument("--build", action="store_true", help="selection + image downloads + manifests (resumable)")
    action.add_argument("--check", action="store_true", help="verify only, no network")
    parser.add_argument("--data-root", default=DEFAULT_ROOT, help="default: %(default)s")
    parser.add_argument("--bench-root", default=BENCH_ROOT, help="bench sets to stay disjoint from (default: %(default)s)")
    parser.add_argument("--lossy-root", default=LOSSY_ROOT, help="lossy sets to stay disjoint from (default: %(default)s)")
    parser.add_argument("--karpathy-zip", default=KARPATHY_ZIP, help="caption_datasets.zip (default: %(default)s)")
    parser.add_argument("--scienceqa-dir", default=md.SCIENCEQA_DIR, help="problems.json + pid_splits.json")
    parser.add_argument("--docvqa-fallback", action="store_true",
                        help="use the unused DocumentVQA validation pages instead of the train shards (logged)")
    parser.add_argument("--skip-visual-check", action="store_true", help="skip the post-selection visual_groups checks of coco / textvqa / docvqa")
    parser.add_argument("--workers", type=int, default=8, help="parallel single-image downloads (default: %(default)s)")
    parser.add_argument("--shallow", action="store_true", help="--check: sizes only, no hashing")
    return parser.parse_args(argv)


def main(argv=None):
    """Download / build / check. Exit status 0 = success."""
    args = parse_args(argv)
    log(f"data root: {os.path.abspath(args.data_root)}")
    try:
        if args.download == "docvqa":
            dlog = DownloadLog(os.path.join(args.data_root, DOWNLOAD_LOG))
            failed = download_docvqa_train(os.path.join(args.data_root, DOCVQA_RAW), dlog)
            return 1 if failed else 0
        if args.check:
            problems = check(args.data_root, deep=not args.shallow)
            if problems:
                more = f" (+{len(problems) - 1} more)" if len(problems) > 1 else ""
                log(f"NOT READY: {problems[0]}{more}")
                return 1
            log(f"OK: {summary(args.data_root)}")
            return 0
        build(args)
        return 0
    except KeyboardInterrupt:
        log("interrupted; run the same command again to resume")
        return 130
    except Exception as e:  # noqa: BLE001
        log(f"FAILED: {type(e).__name__}: {e}")
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(main())
