"""Select one human-authored ChartQA validation question per sampled chart."""

import argparse
import hashlib
import io
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image


DATASET = "HuggingFaceM4/ChartQA"
REVISION = "b605b6e08b57faf4359aeb2fe6a3ca595f99b6c5"
VAL_FILE = "data/val-00000-of-00001-0f11003c77497969.parquet"
SEED = 20261205


def prepare(output, smoke_count, eval_count):
    parquet = hf_hub_download(
        repo_id=DATASET, repo_type="dataset", revision=REVISION, filename=VAL_FILE
    )
    rows = pq.read_table(parquet).to_pylist()
    by_chart = {}
    for index, row in enumerate(rows):
        if row["human_or_machine"] != 0:
            continue
        with Image.open(io.BytesIO(row["image"]["bytes"])) as source:
            image = source.convert("RGB")
            digest = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
        by_chart.setdefault(digest, []).append(index)

    rng = random.Random(SEED)
    charts = rng.sample(sorted(by_chart), smoke_count + eval_count)
    output.mkdir(parents=True, exist_ok=True)
    (output / "images").mkdir(exist_ok=True)
    with TemporaryDirectory(dir=output) as staging:
        stage = Path(staging)
        manifest = stage / "manifest.jsonl"
        with manifest.open("w", encoding="utf-8") as writer:
            for position, digest in enumerate(charts):
                index = rng.choice(by_chart[digest])
                row = rows[index]
                image_path = Path("images") / (digest + ".png")
                with Image.open(io.BytesIO(row["image"]["bytes"])) as image:
                    image.convert("RGB").save(stage / "chart.png")
                (stage / "chart.png").replace(output / image_path)
                record = {
                    "id": f"chartqa-val-{index:04d}",
                    "split": "smoke" if position < smoke_count else "eval",
                    "image": str(image_path),
                    "question": row["query"],
                    "gold": row["label"],
                    "source_dataset": DATASET,
                    "source_revision": REVISION,
                }
                writer.write(json.dumps(record, ensure_ascii=False) + "\n")
        manifest.replace(output / manifest.name)
    print(f"{output / 'manifest.jsonl'}: {smoke_count} smoke and {eval_count} eval charts")


def main():
    import setproctitle
    setproctitle.setproctitle("JSH")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("vispec_data/step_accept/chartqa"))
    parser.add_argument("--smoke-count", type=int, default=2)
    parser.add_argument("--eval-count", type=int, default=35)
    args = parser.parse_args()
    if args.smoke_count < 0 or args.eval_count < 0:
        parser.error("sample counts must be nonnegative")
    prepare(args.output, args.smoke_count, args.eval_count)


if __name__ == "__main__":
    main()
