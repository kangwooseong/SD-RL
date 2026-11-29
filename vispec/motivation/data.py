"""Prompt sets of the motivation experiments (plain ViSpec, no RL policy).

A prompt set is a fixed, ordered list of (image, question) prompts. For the datasets that
have a ViSpec benchmark script the samples AND their order are what that script's
load_data() yields with the arguments of exp.sh; the new datasets use the same recipe.

  name          source / upstream loader                 benchmark order (seed 42 everywhere)
  ------------  ---------------------------------------  ------------------------------------------------
  coco_caption  gen_spec_answer_coco_caption.py          HuggingFaceM4/COCO "test" (Karpathy split, one row
                "simple natural images"                  per caption) -> one row per imgid in order of first
                                                         appearance -> shuffle(seed=42) -> first 100
  sqa           gen_spec_answer_sqa.py (--test_split     test problems with an image, pid_splits.json order
                test --test_number -1 --shot_number 0    -> random.seed(42); random.sample(qids, 100)
                --prompt_format QCM-ALE)
  textvqa       gen_spec_answer_textvqa.py               TextVQA_0.5.1_val.json questions in file order
                                                         -> shuffle(seed=42) -> first 100
  mmvet         gen_spec_answer_mmvet.py                 whyu/mm-vet "test" in file order (upstream runs
                                                         all 218, there is no subsampling)
  docvqa        new, "complex visual information"        HuggingFaceM4/DocumentVQA "validation" (all 17
                (document pages, forms, tables)          shards, 5349 rows) -> shuffle(seed=42) -> first n
  chartqa       new                                      HuggingFaceM4/ChartQA "test" (2500 rows)
                                                         -> shuffle(seed=42) -> first n

Prompts are those of the upstream builders in vispec/evaluation:
  coco_caption            coco_caption_prompt.build_prompt
  sqa                     scienceqa_prompt.build_prompt, zero shots, QCM-ALE, no captions, options A..E
  textvqa, docvqa         textvqa_prompt.build_prompt (question + OCR instruction)
  mmvet, chartqa          mmvet_prompt.build_prompt (question + "Please answer with an explanation.");
                          the ChartQA question is the "query" column

Sample ids: imgid (coco_caption), qid (sqa), question_id (textvqa), id (mmvet), questionId
(docvqa), row index in the original split (chartqa).

Images. PromptSet.image(i) returns the PIL image the upstream builder receives, which is not
always the file on disk:
  * `datasets` (>= 3.x) applies the EXIF orientation when it decodes an Image() column
    (coco_caption, sqa, mmvet, docvqa, chartqa). The mode is left alone ("L" COCO images,
    "RGBA" charts, ...); the LLaVA processor converts to RGB later.
  * gen_spec_answer_textvqa.py opens every image from a file object and goes through
    Dataset.from_list(): the JPEG is RE-ENCODED with PIL's default settings (quality 75, no
    EXIF) and decoded again. The pixels the model sees are therefore not those of the original
    file; image() reproduces this with the same `datasets` functions.

Files. Nothing is downloaded here. `python -m vispec.motivation.prepare_data` fetches only what
the selected samples need (no 19 GB COCO zips, no 7 GB TextVQA zip) and writes

  <data_root>/<dataset>/manifest.json           selected samples in benchmark order
  <data_root>/coco_caption/images/*.jpg
  <data_root>/sqa/images/<qid>.png
  <data_root>/textvqa/TextVQA_0.5.1_val.json    upstream layout (--data-folder of exp.sh)
  <data_root>/textvqa/train_images/<image_id>.jpg
  <data_root>/{docvqa,chartqa,mmvet}/images/*

load_prompt_set() only reads the manifest and the image files. Importing this module is cheap:
PIL, datasets and transformers are imported on first use, torch only inside build_inputs().
"""

import hashlib
import json
import os
import random
import sys
import threading
from collections import namedtuple

DATASET_NAMES = ("coco_caption", "sqa", "textvqa", "docvqa", "chartqa", "mmvet")
DEFAULT_DATA_ROOT = "vispec_data/bench_data"

MANIFEST_NAME = "manifest.json"
MANIFEST_VERSION = 1
SHUFFLE_SEED = 42
UPSTREAM_NUM_SAMPLES = 100  # hard-coded in the upstream loaders: select(range(0, 100)) / random.sample(qids, 100)

# ---------------------------------------------------------------------------------------
# prompt texts (copied from vispec/evaluation/*_prompt.py; tests/motivation/test_data.py
# compares the resulting tensors with the upstream builders)
# ---------------------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "A chat between a curious human and an artificial intelligence assistant. "
    "The assistant gives helpful, detailed, and polite answers to the human's questions."
)
CAPTION_INSTRUCTION = "Please provide a detailed description of the given image."
OCR_INSTRUCTION = (
    "Perform an OCR task on the provided image. Please extract the text accurately and provide a "
    "detailed explanation of the process. Ensure the response is comprehensive and well-structured."
)
EXPLAIN_INSTRUCTION = "Please answer with an explanation."
SQA_ANSWER_INSTRUCTION = 'Your answer should begin with "The answer is". Please answer with an explanation. Answer:'
SQA_PROMPT_FORMAT = "QCM-ALE"  # exp.sh
SQA_OPTIONS = ("A", "B", "C", "D", "E")  # argparse default of gen_spec_answer_sqa.py

# ---------------------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------------------
# prompt_style     caption | scienceqa | ocr | explain
# image_pipeline   how the upstream loader turns the stored file into the PIL image (decode_image)
# upstream         benchmark script in vispec/evaluation, None for the new datasets
# max_samples      upper bound of num_samples: what upstream uses, or the size of the split
DatasetSpec = namedtuple("DatasetSpec", "name prompt_style image_pipeline upstream max_samples")

SPECS = {
    "coco_caption": DatasetSpec("coco_caption", "caption", "datasets_path", "gen_spec_answer_coco_caption", 100),
    "sqa": DatasetSpec("sqa", "scienceqa", "datasets_bytes", "gen_spec_answer_sqa", 100),
    "textvqa": DatasetSpec("textvqa", "ocr", "datasets_from_list", "gen_spec_answer_textvqa", 100),
    "docvqa": DatasetSpec("docvqa", "ocr", "datasets_bytes", None, 5349),
    "chartqa": DatasetSpec("chartqa", "explain", "datasets_bytes", None, 2500),
    "mmvet": DatasetSpec("mmvet", "explain", "datasets_bytes", "gen_spec_answer_mmvet", 218),
}
assert tuple(SPECS) == DATASET_NAMES

# ---------------------------------------------------------------------------------------
# sources (used by prepare_data.py and the tests)
# ---------------------------------------------------------------------------------------
# Karpathy split file, the annotation source of the HuggingFaceM4/COCO loading script.
KARPATHY_ZIP_URL = "https://cs.stanford.edu/people/karpathy/deepimagesent/caption_datasets.zip"
KARPATHY_ZIP_SIZE = 36745453
KARPATHY_ZIP_SHA256 = "4cfd70132527b80933105e5829dc9034eaab9573482e2e680abbab6130244817"
KARPATHY_ZIP_MEMBER = "dataset_coco.json"
# single COCO images; the loading script takes them from zips/{train,val}2014.zip (19 GB)
COCO_IMAGE_URL = "http://images.cocodataset.org/{folder}/{filename}"
COCO_ZIP_URL = "http://images.cocodataset.org/zips/{folder}.zip"
# the loading script itself (9.5 kB), kept next to the data so that the tests can replay its
# row generator; never executed by this package
COCO_SCRIPT_URL = "https://huggingface.co/datasets/HuggingFaceM4/COCO/raw/4d0dfd4a3712a80e7b8498ed76e778f7cea9d21c/COCO.py"
COCO_SCRIPT_SHA256 = "d17b2f569f7dc2163bf8349bc07046378b18f45326d246e3e020caadc0d1ea50"

TEXTVQA_JSON_NAME = "TextVQA_0.5.1_val.json"
TEXTVQA_JSON_URL = "https://dl.fbaipublicfiles.com/textvqa/data/TextVQA_0.5.1_val.json"
TEXTVQA_JSON_SIZE = 3116162
TEXTVQA_JSON_SHA256 = "4ceb5aadc1a41719d0a3e4dfdf06838bcfee1db569a9a65ee67d31c99893081d"
TEXTVQA_ZIP_NAME = "train_val_images.zip"
TEXTVQA_ZIP_URL = "https://dl.fbaipublicfiles.com/textvqa/images/train_val_images.zip"
TEXTVQA_ZIP_SIZE = 7072297970
TEXTVQA_IMAGE_DIR = "train_images"  # directory inside the zip and under <data_root>/textvqa

# Hugging Face parquet datasets, pinned to the revisions the selections were verified on
# (these are the current `main` commits; upstream load_dataset() calls do not pin).
HF_SOURCES = {
    "sqa": {
        "repo": "derek-thomas/ScienceQA",
        "revision": "f18b0a70359ebfb41f658fd564208d0355b013f4",
        "split": "test",
        "prefix": "data/test-",
    },
    "docvqa": {
        "repo": "HuggingFaceM4/DocumentVQA",
        "revision": "a44195f8f989c10d06ab4ccc98ffe9cdb6d928e4",
        "split": "validation",
        "prefix": "data/validation-",
    },
    "chartqa": {
        "repo": "HuggingFaceM4/ChartQA",
        "revision": "b605b6e08b57faf4359aeb2fe6a3ca595f99b6c5",
        "split": "test",
        "prefix": "data/test-",
    },
    "mmvet": {
        "repo": "whyu/mm-vet",
        "revision": "8ce15108c0b55c67200eb96601ba2bb98183ff65",
        "split": "test",
        "prefix": "data/test-",
    },
}

# ScienceQA problems.json / pid_splits.json shipped with the repository (--data_root default
# of gen_spec_answer_sqa.py)
SCIENCEQA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "scienceqa")


class DataNotPreparedError(FileNotFoundError):
    """The prompt set has not been downloaded (or only partly); run prepare_data."""


# ---------------------------------------------------------------------------------------
# selection: pure functions of the source metadata, no I/O
# ---------------------------------------------------------------------------------------
def get_spec(name):
    if name not in SPECS:
        raise ValueError(f"unknown dataset '{name}', choose from {', '.join(DATASET_NAMES)}")
    return SPECS[name]


def check_num_samples(name, num_samples, available=None):
    """Validate num_samples for a dataset; returns it as int."""
    spec = get_spec(name)
    if isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples < 1:
        raise ValueError(f"num_samples must be a positive int, got {num_samples!r}")
    limit = spec.max_samples if available is None else min(spec.max_samples, available)
    if num_samples > limit:
        why = (
            f"the upstream benchmark ({spec.upstream}.py) uses {spec.max_samples} samples"
            if spec.upstream
            else f"the split has {limit} rows"
        )
        raise ValueError(f"{name}: num_samples={num_samples} is not possible, {why}")
    return num_samples


def shuffled_rows(num_rows, num_samples, seed=SHUFFLE_SEED):
    """Row indices of `ds.shuffle(seed=seed).select(range(num_samples))` for a dataset of
    num_rows rows. Runs the real `datasets` shuffle on an index-only Dataset, so the
    permutation is the library's own (it depends on the length and the seed only)."""
    from datasets import Dataset

    if num_samples > num_rows:
        raise ValueError(f"cannot select {num_samples} of {num_rows} rows")
    dataset = Dataset.from_dict({"row": list(range(num_rows))})
    return [int(r) for r in dataset.shuffle(seed=seed).select(range(0, num_samples))["row"]]


def coco_script_rows(karpathy, split_key="test"):
    """Rows of HuggingFaceM4/COCO, default config "2014", in the generation order of the
    loading script (COCO.py::_generate_examples_2014): the images of dataset_coco.json in file
    order, filtered by split, ONE ROW PER CAPTION. Everything but the image itself."""
    rows = []
    for image_metadata in karpathy["images"]:
        split = image_metadata["split"]
        if split_key == "train":
            if split != "train" and split != "restval":
                continue
        elif split_key == "validation":
            if split != "val":
                continue
        elif split_key == "test":
            if split != "test":
                continue
        else:
            raise ValueError(f"unknown split '{split_key}'")
        for caption in image_metadata["sentences"]:
            rows.append(
                {
                    "filename": image_metadata["filename"],
                    "imgid": image_metadata["imgid"],
                    "cocoid": image_metadata["cocoid"],
                    "split": split,
                    "sentid": caption["sentid"],
                    "row": len(rows),
                }
            )
    return rows


def coco_image_folder(filename):
    """Image folder as chosen by COCO.py: `if "val2014" in filename`."""
    return "val2014" if "val2014" in filename else "train2014"


def select_coco_caption(karpathy, num_samples=UPSTREAM_NUM_SAMPLES):
    """gen_spec_answer_coco_caption.py::load_data on a metadata-only copy of the "test" split.
    Returns the selected rows (dicts of coco_script_rows) in benchmark order."""
    from datasets import Dataset

    num_samples = check_num_samples("coco_caption", num_samples)
    dataset = Dataset.from_list(coco_script_rows(karpathy, "test"))
    # --- the three lines of the upstream loader ---
    imgid_indices = {d["imgid"]: idx for idx, d in enumerate(dataset)}
    filtered_dataset = dataset.select(imgid_indices.values())
    selected = filtered_dataset.shuffle(seed=SHUFFLE_SEED).select(range(0, UPSTREAM_NUM_SAMPLES))
    # ---
    return [dict(row) for row in selected][:num_samples]


def select_sqa(pid_splits, qids_with_image, num_samples=UPSTREAM_NUM_SAMPLES):
    """gen_spec_answer_sqa.py::load_data with --test_split=test --test_number=-1: the test
    qids whose Hugging Face row has an image, `random.seed(42); random.sample(qids, 100)`.
    A private Random(42) draws the same numbers and leaves the global generator alone."""
    num_samples = check_num_samples("sqa", num_samples)
    qids = [qid for qid in pid_splits["test"] if qid in qids_with_image]
    return random.Random(SHUFFLE_SEED).sample(qids, UPSTREAM_NUM_SAMPLES)[:num_samples]


def select_textvqa(val_json, num_samples=UPSTREAM_NUM_SAMPLES):
    """gen_spec_answer_textvqa.py::load_data without the images: all questions in file order
    -> Dataset.from_list(...).shuffle(seed=42).select(range(0, 100)). Returns dicts with
    image_id, question, qid and row (index in the json)."""
    from datasets import Dataset

    num_samples = check_num_samples("textvqa", num_samples)
    assert (
        val_json["dataset_type"] == "val"
        and val_json["dataset_name"] == "textvqa"
        and val_json["dataset_version"] == "0.5.1"
    )
    new_data = [
        {"image_id": d["image_id"], "question": d["question"], "qid": d["question_id"], "row": row}
        for row, d in enumerate(val_json["data"])
    ]
    selected = Dataset.from_list(new_data).shuffle(seed=SHUFFLE_SEED).select(range(0, UPSTREAM_NUM_SAMPLES))
    return [dict(row) for row in selected][:num_samples]


def ids_digest(sample_ids):
    """sha256 of the ordered sample ids (order-sensitive fingerprint of a selection)."""
    return hashlib.sha256("\n".join(str(s) for s in sample_ids).encode()).hexdigest()


# First UPSTREAM_NUM_SAMPLES ids of every benchmark order, as computed with datasets 3.5.0 /
# numpy 2.1.2 / Python 3.10 (filled in from a verified prepare_data run). prepare_data warns
# when a selection differs, e.g. because another library version shuffles differently.
REFERENCE_DIGESTS = {}


# ---------------------------------------------------------------------------------------
# images
# ---------------------------------------------------------------------------------------
def decode_image(path, pipeline):
    """PIL image as the upstream prompt builder receives it.

    datasets_path       Image() column that stores a path (HuggingFaceM4/COCO loading script)
    datasets_bytes      Image() column that stores the file bytes (parquet datasets)
    datasets_from_list  gen_spec_answer_textvqa.py: Image.open(open(path, "rb")) ->
                        Dataset.from_list(...) -> row["image"]. The image has no filename, so
                        `datasets` stores image.save(format=image.format) - a lossy re-encode
                        for JPEG - and decodes that.
    All three end in datasets.Image.decode_example (load, EXIF transpose if tagged).
    """
    from datasets import Image as ImageFeature

    feature = ImageFeature()
    if pipeline == "datasets_path":
        return feature.decode_example({"path": path, "bytes": None})
    if pipeline == "datasets_bytes":
        with open(path, "rb") as f:
            return feature.decode_example({"path": None, "bytes": f.read()})
    if pipeline == "datasets_from_list":
        import PIL.Image

        with open(path, "rb") as f:
            encoded = feature.encode_example(PIL.Image.open(f))
        return feature.decode_example(encoded)
    raise ValueError(f"unknown image pipeline '{pipeline}'")


# ---------------------------------------------------------------------------------------
# prompts
# ---------------------------------------------------------------------------------------
def scienceqa_user_text(problem):
    """User turn of scienceqa_prompt.build_prompt for a test problem with zero shots
    (QCM-ALE, no caption, options A..E), assembled with the upstream helper functions."""
    from ..evaluation import scienceqa_prompt as sp

    problem = dict(problem, caption="")
    options = list(SQA_OPTIONS)
    test_example = sp.create_one_example(
        SQA_PROMPT_FORMAT,
        sp.get_question_text(problem),
        sp.get_context_text(problem, False),
        sp.get_choice_text(problem, options),
        sp.get_answer(problem, options),
        sp.get_lecture_text(problem),
        sp.get_solution_text(problem),
        test_example=True,
    )
    return test_example.replace("Answer:", SQA_ANSWER_INSTRUCTION)


def user_content(prompt_style, sample):
    """Content list of the user turn, as written in the upstream *_prompt.build_prompt."""
    if prompt_style == "caption":
        return [{"type": "text", "text": CAPTION_INSTRUCTION}, {"type": "image"}]
    if prompt_style == "scienceqa":
        return [{"type": "text", "text": scienceqa_user_text(sample["problem"])}, {"type": "image"}]
    if prompt_style == "ocr":
        instruction = OCR_INSTRUCTION
    elif prompt_style == "explain":
        instruction = EXPLAIN_INSTRUCTION
    else:
        raise ValueError(f"unknown prompt style '{prompt_style}'")
    return [
        {"type": "text", "text": sample["question"]},
        {"type": "text", "text": instruction},
        {"type": "image"},
    ]


_PROCESSORS = {}
_PROCESSORS_LOCK = threading.Lock()


def get_processor(model_path, **kwargs):
    """Cached transformers.AutoProcessor.from_pretrained(model_path, **kwargs), one instance
    per path (and kwargs). The upstream builders create a new processor for every prompt,
    which costs seconds per call and gives the same tensors."""
    key = (model_path, tuple(sorted(kwargs.items())))
    with _PROCESSORS_LOCK:
        if key not in _PROCESSORS:
            from transformers import AutoProcessor

            _PROCESSORS[key] = AutoProcessor.from_pretrained(model_path, **kwargs)
        return _PROCESSORS[key]


def processor_kwargs(prompt_style, model_path):
    """Extra from_pretrained arguments of the upstream builders: every builder except
    coco_caption_prompt limits the pixel budget of Qwen2.5-VL. Nothing for LLaVA."""
    if prompt_style != "caption" and "Qwen2.5-VL" in model_path:
        return {"use_fast": True, "min_pixels": 256 * 28 * 28, "max_pixels": 1280 * 28 * 28}
    return {}


# ---------------------------------------------------------------------------------------
# prompt set
# ---------------------------------------------------------------------------------------
class PromptSet:
    """Ordered prompts of one dataset (see the module docstring). Index i is the position in
    the benchmark order."""

    def __init__(self, name, root, samples, manifest=None):
        self.spec = get_spec(name)
        self.name = name  # registry key
        self.root = root  # <data_root>/<name>
        self.manifest = {k: v for k, v in (manifest or {}).items() if k != "samples"}
        self._samples = list(samples)

    def __len__(self):
        return len(self._samples)

    def __repr__(self):
        return f"PromptSet({self.name!r}, {len(self)} samples, root={self.root!r})"

    def sample_id(self, i):
        """Stable id of sample i (str)."""
        return self._samples[i]["sample_id"]

    def sample_ids(self):
        return [s["sample_id"] for s in self._samples]

    def meta(self, i):
        """Small JSON-serialisable description: dataset, sample_id, index (position in the
        benchmark order), question ("" for captioning), image_size [W, H] and image_mode of
        image(i), image_file (relative to root) and the dataset-specific fields."""
        s = self._samples[i]
        meta = {
            "dataset": self.name,
            "sample_id": s["sample_id"],
            "index": s["index"],
            "question": s["question"],
            "image_size": list(s["image_size"]),
            "image_mode": s["image_mode"],
            "image_file": s["image_file"],
        }
        for key, value in s.get("info", {}).items():
            meta.setdefault(key, value)
        return meta

    def image_path(self, i):
        return os.path.join(self.root, self._samples[i]["image_file"])

    def image(self, i):
        """The PIL image exactly as the upstream builder receives it (see decode_image)."""
        return decode_image(self.image_path(i), self.spec.image_pipeline)

    def examples(self, i):
        """Chat messages (system + user turn) without loading the image."""
        return [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": user_content(self.spec.prompt_style, self._samples[i])},
        ]

    def messages(self, i):
        """(chat "examples" list, images list) as the upstream build_prompt constructs them."""
        return self.examples(i), [self.image(i)]

    def _processor(self, model_path):
        return get_processor(model_path, **processor_kwargs(self.spec.prompt_style, model_path))

    def prompt_text(self, i, model_path):
        """The rendered chat prompt (str) that build_inputs tokenizes."""
        return self._processor(model_path).apply_chat_template(self.examples(i), add_generation_prompt=True)

    def build_inputs(self, i, model_path, device="cuda:0"):
        """Model inputs of sample i: the same tensors as the upstream build_prompt (input_ids,
        attention_mask, pixel_values, image_sizes for LLaVA-NeXT), moved to `device`
        (device=None leaves them on the CPU)."""
        examples, images = self.messages(i)
        processor = self._processor(model_path)
        prompt_input = processor.apply_chat_template(examples, add_generation_prompt=True)
        inputs = processor(images=images, text=prompt_input, return_tensors="pt")
        return inputs if device is None else inputs.to(device)


# ---------------------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------------------
def manifest_path(data_root, name):
    return os.path.join(data_root, name, MANIFEST_NAME)


def read_manifest(data_root, name):
    """Parsed manifest of a dataset, or None when there is none. Raises ValueError for a file
    that is not a manifest of this dataset / format version."""
    path = manifest_path(data_root, name)
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        manifest = json.load(f)
    if manifest.get("format_version") != MANIFEST_VERSION or manifest.get("dataset") != name:
        raise ValueError(
            f"{path}: not a version-{MANIFEST_VERSION} manifest of '{name}' "
            f"(format_version={manifest.get('format_version')!r}, dataset={manifest.get('dataset')!r})"
        )
    samples = manifest.get("samples")
    if not isinstance(samples, list) or any(s.get("index") != i for i, s in enumerate(samples)):
        raise ValueError(f"{path}: the sample list is damaged")
    return manifest


def image_file_ok(root, sample):
    """The image file of a manifest sample exists and has the recorded size."""
    path = os.path.join(root, sample["image_file"])
    try:
        return os.path.getsize(path) == sample["image_bytes"]
    except OSError:
        return False


def prepare_command(names, data_root=DEFAULT_DATA_ROOT, num_samples=UPSTREAM_NUM_SAMPLES):
    names = [names] if isinstance(names, str) else list(names)
    return (
        f"python -m vispec.motivation.prepare_data --datasets {','.join(names)} "
        f"--data-root {data_root} --num-samples {num_samples}"
    )


def load_prompt_set(name, data_root=DEFAULT_DATA_ROOT, num_samples=UPSTREAM_NUM_SAMPLES, strict=True):
    """The first num_samples prompts of a dataset, in benchmark order.

    num_samples  <= 100 for coco_caption / sqa / textvqa (what upstream selects), <= 218 for
                 mmvet; the new datasets (docvqa, chartqa) accept anything up to the split size
                 that prepare_data was run with. A smaller value is a prefix of a larger one.
    strict=True  raise DataNotPreparedError (a FileNotFoundError) that names the prepare_data
                 command when the manifest is missing, lists fewer than num_samples samples,
                 or an image file is missing / has the wrong size.
    strict=False never raises for missing data: prints one warning to stderr and returns the
                 usable samples (possibly none), still in benchmark order.
    An unknown name or an impossible num_samples raises ValueError in both modes.
    """
    num_samples = check_num_samples(name, num_samples)
    root = os.path.join(data_root, name)
    problems = []
    manifest, samples = None, []
    try:
        manifest = read_manifest(data_root, name)
    except (ValueError, OSError) as e:
        problems.append(str(e))
    else:
        if manifest is None:
            problems.append(f"{manifest_path(data_root, name)} does not exist")
        else:
            samples = manifest["samples"][:num_samples]
            if len(samples) < num_samples:
                problems.append(f"only {len(samples)} of the requested {num_samples} samples are prepared")
            bad = [s for s in samples if not image_file_ok(root, s)]
            if bad:
                problems.append(
                    f"{len(bad)} image file(s) missing or truncated, e.g. {os.path.join(root, bad[0]['image_file'])}"
                )
                samples = [s for s in samples if image_file_ok(root, s)]
    if problems:
        message = (
            f"prompt set '{name}' is not ready under {data_root!r}: {'; '.join(problems)}.\n"
            f"Run:  {prepare_command(name, data_root, num_samples)}"
        )
        if strict:
            raise DataNotPreparedError(message)
        print(f"[motivation.data] WARNING: {message}\n  continuing with {len(samples)} sample(s)", file=sys.stderr)
    return PromptSet(name, root, samples, manifest)
