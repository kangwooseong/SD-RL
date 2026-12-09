"""Read chart labels using Tesseract sparse-text OCR at twice the input resolution."""

import argparse
import csv
import io
import itertools
import json
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile
from time import perf_counter

from PIL import Image


def read_chart(image_path, executable, tessdata):
    start = perf_counter()
    with Image.open(image_path) as source:
        rgb = source.convert("RGB")
        scaled = rgb.resize((2 * rgb.width, 2 * rgb.height), Image.Resampling.LANCZOS)
    payload = io.BytesIO()
    scaled.save(payload, format="PPM")
    command = [str(executable), "stdin", "stdout", "-l", "eng", "--psm", "11"]
    if tessdata:
        command.extend(["--tessdata-dir", str(tessdata)])
    command.extend(["-c", "tessedit_create_tsv=1"])
    result = subprocess.run(command, input=payload.getvalue(), capture_output=True, check=True)
    reader = csv.DictReader(io.StringIO(result.stdout.decode("utf-8")), delimiter="\t",
                            quoting=csv.QUOTE_NONE)
    words = [word for word in reader if word["level"] == "5" and word["text"].strip()]

    def line_id(word):
        return tuple(word[field] for field in ("page_num", "block_num", "par_num", "line_num"))

    lines = []
    for _, group in itertools.groupby(words, key=line_id):
        lines.append(" ".join(word["text"].strip() for word in group))
    return lines, perf_counter() - start


def main():
    import setproctitle
    setproctitle.setproctitle("JSH")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tesseract", default="tesseract")
    parser.add_argument("--tessdata", type=Path)
    args = parser.parse_args()
    os.environ["OMP_THREAD_LIMIT"] = "1"
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines()]
    evaluation = [row for row in rows if row["split"] == "eval"]
    ids = {row["id"] for row in evaluation}
    if not evaluation or len(ids) != len(evaluation):
        raise ValueError("Expected a nonempty eval split with unique question IDs")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.output.parent, delete=False) as out:
        temporary = Path(out.name)
        try:
            for row in evaluation:
                lines, seconds = read_chart(args.manifest.parent / row["image"],
                                            args.tesseract, args.tessdata)
                out.write(json.dumps({"id": row["id"], "lines": lines, "seconds": seconds},
                                     ensure_ascii=False) + "\n")
                print(f"{row['id']}: {len(lines)} lines in {seconds:.2f}s", flush=True)
            out.flush()
            temporary.replace(args.output)
        finally:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
