"""Download and verify the prompt sets of the motivation experiments (CPU only, no model).

  python -m vispec.motivation.prepare_data                    # coco_caption, sqa, textvqa, docvqa
  python -m vispec.motivation.prepare_data --datasets all     # + chartqa, mmvet
  python -m vispec.motivation.prepare_data --check            # verify only: no download, no network
  python -m vispec.motivation.prepare_data --models           # also cache the target and draft weights

What is fetched for the default 100 samples per dataset (selection rules: vispec/motivation/data.py):

  coco_caption  Karpathy split file (37 MB) + the 100 selected JPEGs from images.cocodataset.org
                (~16 MB), instead of train2014.zip + val2014.zip (19 GB)
  sqa           test parquet of derek-thomas/ScienceQA (122 MB, Hugging Face cache)
  textvqa       TextVQA_0.5.1_val.json (3 MB) + the selected members of train_val_images.zip, read
                with HTTP range requests (~25 MB instead of 7.07 GB). --textvqa-full-zip downloads
                the whole zip (resumable) and extracts every val image, which is what the upstream
                gen_*_answer_textvqa.py scripts need.
  docvqa        the validation shards of HuggingFaceM4/DocumentVQA that hold selected rows (all 17
                for 100 samples: 1.07 GB, Hugging Face cache)
  chartqa       test parquet of HuggingFaceM4/ChartQA (69 MB, Hugging Face cache)
  mmvet         test parquet of whyu/mm-vet (67 MB, Hugging Face cache)

Result: <data_root>/<dataset>/manifest.json plus the image files it lists; that is all
load_prompt_set() reads. The parquet files stay in the Hugging Face cache ($HF_HOME) and can be
deleted afterwards. Every step is idempotent and resumable: finished files are verified and
skipped, interrupted downloads continue. Exit status 0 = every requested dataset is ready.
"""

import argparse
import hashlib
import io
import json
import os
import platform
import re
import sys
import threading
import time
import traceback
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor

from . import data as D

DEFAULT_DATASETS = ("coco_caption", "sqa", "textvqa", "docvqa")
MODEL_REPOS = ("llava-hf/llava-v1.6-vicuna-7b-hf", "JLKang/ViSpec-llava-v1.6-vicuna-7b-hf")
USER_AGENT = "vispec-motivation-prepare/1.0"
CHUNK = 1 << 20
TIMEOUT = (15, 120)  # connect, read (seconds)
RETRIES = 4


def log(message):
    print(f"[prepare_data] {message}", flush=True)


def mb(num_bytes):
    return f"{num_bytes / 1e6:.1f} MB"


# ---------------------------------------------------------------------------------------
# files
# ---------------------------------------------------------------------------------------
def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write(path, data):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def write_json(path, obj):
    atomic_write(path, (json.dumps(obj, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))


def image_decodes(path):
    """The file exists and PIL can decode all of it."""
    import PIL.Image

    try:
        with PIL.Image.open(path) as image:
            image.load()
        return True
    except Exception:
        return False


_MAGIC = (
    (b"\x89PNG\r\n\x1a\n", ".png"),
    (b"\xff\xd8\xff", ".jpg"),
    (b"GIF8", ".gif"),
    (b"BM", ".bmp"),
    (b"II*\x00", ".tif"),
    (b"MM\x00*", ".tif"),
)


def image_extension(data):
    for magic, extension in _MAGIC:
        if data.startswith(magic):
            return extension
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    return ".img"


def store_image(root, stem, data):
    """Write image bytes to <root>/<stem><ext> unless the file already holds them. Returns the
    path relative to root."""
    relative = stem + image_extension(data)
    path = os.path.join(root, relative)
    current = None
    if os.path.isfile(path) and os.path.getsize(path) == len(data):
        with open(path, "rb") as f:
            current = f.read()
    if current != data:
        atomic_write(path, data)
    return relative


# ---------------------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------------------
class RangeNotSupported(RuntimeError):
    """The server ignores HTTP range requests."""


_THREAD = threading.local()


def http_session():
    """One requests.Session per thread."""
    import requests

    session = getattr(_THREAD, "session", None)
    if session is None:
        session = requests.Session()
        # identity: Content-Length and the bytes on disk are those of the file itself
        session.headers.update({"User-Agent": USER_AGENT, "Accept-Encoding": "identity"})
        _THREAD.session = session
    return session


def _raise_for_status(response, url):
    """RuntimeError (not retried) for client errors, OSError (retried) for everything else."""
    code = response.status_code
    if 400 <= code < 500 and code not in (408, 429):
        raise RuntimeError(f"HTTP {code} for {url}")
    raise OSError(f"HTTP {code} for {url}")


class _Ticker:
    """Progress line at most every `every` seconds."""

    def __init__(self, label, total=None, every=5.0):
        self.label, self.total, self.every = label, total, every
        self.start = self.last = time.time()
        self.first = None

    def update(self, done):
        now = time.time()
        if self.first is None:
            self.first = done
        if now - self.last < self.every:
            return
        self.last = now
        rate = (done - self.first) / max(now - self.start, 1e-6)
        if self.total:
            log(f"  {self.label}: {mb(done)} of {mb(self.total)} ({100 * done / self.total:.0f}%), {rate / 1e6:.1f} MB/s")
        else:
            log(f"  {self.label}: {mb(done)}, {rate / 1e6:.1f} MB/s")


def _download_once(url, part, expected_size, quiet):
    """One attempt: append to the .part file from where it stops (HTTP range), or start over when
    the server does not resume."""
    have = os.path.getsize(part) if os.path.exists(part) else 0
    if expected_size is not None and have > expected_size:
        os.remove(part)
        have = 0
    if expected_size is not None and have == expected_size:
        return
    headers = {"Range": f"bytes={have}-"} if have else {}
    with http_session().get(url, headers=headers, stream=True, timeout=TIMEOUT) as response:
        code = response.status_code
        if have and code == 200:
            have = 0  # range ignored: the body is the whole file again
        elif have and code == 206:
            content_range = response.headers.get("Content-Range", "")
            if not content_range.startswith(f"bytes {have}-"):
                raise OSError(f"unexpected Content-Range '{content_range}' for {url}")
        elif have and code == 416:
            os.remove(part)  # the partial file is not a prefix of the remote file
            raise OSError(f"stale partial download of {url}, starting over")
        elif code != 200:
            _raise_for_status(response, url)
        length = response.headers.get("Content-Length")
        total = have + int(length) if length is not None else expected_size
        if expected_size is not None and total is not None and total != expected_size:
            raise RuntimeError(f"{url} has {total} bytes, expected {expected_size}: the source file changed")
        if not quiet and have:
            log(f"  resuming {os.path.basename(part)[:-5]} at {mb(have)}")
        # S3 answers with the MD5 of the object as ETag (single-part uploads only)
        etag = response.headers.get("ETag", "").strip('"')
        md5 = hashlib.md5() if (have == 0 and re.fullmatch(r"[0-9a-f]{32}", etag)) else None
        ticker = None if quiet else _Ticker(os.path.basename(part)[:-5], total)
        done = have
        with open(part, "ab" if have else "wb") as f:
            for block in response.iter_content(CHUNK):
                f.write(block)
                done += len(block)
                if md5 is not None:
                    md5.update(block)
                if ticker is not None:
                    ticker.update(done)
    size = os.path.getsize(part)
    if total is not None and size != total:
        raise OSError(f"connection closed after {size} of {total} bytes of {url}")
    if md5 is not None and md5.hexdigest() != etag:
        os.remove(part)
        raise OSError(f"MD5 of {url} does not match its ETag")


def download(url, dest, expected_size=None, expected_sha256=None, quiet=False):
    """Resumable download: the data goes to dest + '.part' and is renamed to dest once it is
    complete and verified. An existing dest is returned as it is."""
    import requests

    if os.path.isfile(dest):
        return dest
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    part = dest + ".part"
    error = None
    for attempt in range(RETRIES + 1):
        if attempt:
            time.sleep(min(2**attempt, 30))
            if not quiet:
                log(f"  retry {attempt}/{RETRIES} of {url}: {error}")
        try:
            _download_once(url, part, expected_size, quiet)
            if expected_sha256 is not None and sha256_file(part) != expected_sha256:
                os.remove(part)
                raise OSError(f"SHA-256 of {url} is not {expected_sha256}")
            os.replace(part, dest)
            return dest
        except (requests.RequestException, OSError) as e:
            error = e
    raise RuntimeError(f"download of {url} failed after {RETRIES + 1} attempts: {error}")


def ensure_file(url, dest, size, sha256, what):
    """dest holds the pinned file (size and SHA-256), downloading it when needed."""
    if os.path.isfile(dest):
        if os.path.getsize(dest) == size and sha256_file(dest) == sha256:
            return dest
        log(f"{what}: {dest} does not match the expected file, downloading it again")
        os.remove(dest)
    log(f"{what}: downloading {url} ({mb(size)})")
    return download(url, dest, expected_size=size, expected_sha256=sha256)


def fetch_images(jobs, workers, label):
    """Download single image files [(url, dest)] in parallel. Decodable files are kept."""
    todo = {dest: url for url, dest in jobs if not image_decodes(dest)}
    log(f"{label}: {len(jobs) - len(todo)} of {len(jobs)} images present, downloading {len(todo)}")
    if not todo:
        return

    def work(item):
        dest, url = item
        download(url, dest, quiet=True)
        if not image_decodes(dest):
            os.remove(dest)
            raise RuntimeError(f"{url} is not a complete image")
        return os.path.getsize(dest)

    start, done_bytes, last = time.time(), 0, time.time()
    with ThreadPoolExecutor(max(1, workers)) as pool:
        for count, size in enumerate(pool.map(work, todo.items()), 1):
            done_bytes += size
            if time.time() - last >= 5 or count == len(todo):
                last = time.time()
                log(f"  {label}: {count}/{len(todo)} images, {mb(done_bytes)}, {time.time() - start:.0f}s")


class HttpRangeFile(io.RawIOBase):
    """Read-only, seekable view of a remote file; every read is an HTTP range request unless it
    lies inside the last fetched window. Enough for zipfile.ZipFile to read single members of a
    remote archive: prefetch() the byte range of a member, then let zipfile read it."""

    def __init__(self, url, min_fetch=1 << 16):
        super().__init__()
        self.url = url
        self.min_fetch = min_fetch
        self.requests = 0
        self.bytes_fetched = 0
        self._pos = 0
        self._window_start, self._window = 0, b""
        self.size = None
        # one request tells the size and whether the server honours ranges
        self._fetch(0, 1)
        # the end of a zip (end-of-central-directory records) in one go
        self.prefetch(max(0, self.size - min_fetch), self.size)

    def _fetch(self, start, end):
        """Bytes [start, end) with one range request."""
        import requests

        error = None
        for attempt in range(RETRIES + 1):
            if attempt:
                time.sleep(min(2**attempt, 30))
            try:
                headers = {"Range": f"bytes={start}-{end - 1}"}
                with http_session().get(self.url, headers=headers, stream=True, timeout=TIMEOUT) as response:
                    if response.status_code == 200:
                        # never read the body: it is the whole file
                        raise RangeNotSupported(f"{self.url} does not support HTTP range requests")
                    if response.status_code != 206:
                        _raise_for_status(response, self.url)
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                    if not match or int(match.group(1)) != start:
                        raise RangeNotSupported(
                            f"{self.url}: unexpected Content-Range '{response.headers.get('Content-Range')}'"
                        )
                    self.size = int(match.group(3))
                    data = response.content
                if len(data) != min(end, self.size) - start:
                    raise OSError(f"short range response from {self.url}")
                self.requests += 1
                self.bytes_fetched += len(data)
                return data
            except RangeNotSupported:
                raise
            except (requests.RequestException, OSError) as e:
                error = e
        raise RuntimeError(f"range request to {self.url} failed after {RETRIES + 1} attempts: {error}")

    def prefetch(self, start, end):
        """Make [start, end) the cached window (one request)."""
        end = min(end, self.size)
        self._window_start, self._window = start, self._fetch(start, end)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self._pos

    def seek(self, offset, whence=os.SEEK_SET):
        if whence == os.SEEK_SET:
            self._pos = offset
        elif whence == os.SEEK_CUR:
            self._pos += offset
        elif whence == os.SEEK_END:
            self._pos = self.size + offset
        else:
            raise ValueError(f"invalid whence {whence}")
        if self._pos < 0:
            raise OSError("negative seek position")
        return self._pos

    def read(self, size=-1):
        if size is None or size < 0:
            size = self.size - self._pos
        size = max(0, min(size, self.size - self._pos))
        if size == 0:
            return b""
        start, end = self._pos, self._pos + size
        if not (self._window_start <= start and end <= self._window_start + len(self._window)):
            self.prefetch(start, max(end, start + self.min_fetch))
        offset = start - self._window_start
        self._pos = end
        return self._window[offset : offset + size]

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


def _file_has_crc(path, size, crc):
    try:
        if os.path.getsize(path) != size:
            return False
        with open(path, "rb") as f:
            return zlib.crc32(f.read()) == crc
    except OSError:
        return False


def extract_zip_members(location, members, label):
    """Copy members {name in archive: destination path} out of a zip that is a local file or an
    http(s) URL. A remote archive is never downloaded: its directory and then one byte range per
    member are fetched with HTTP range requests. zipfile verifies the CRC-32 of what it reads;
    destinations that already hold the member (size and CRC-32) are kept.
    Returns {"extracted": n, "requests": n, "bytes_fetched": n}."""
    remote = location.startswith(("http://", "https://"))
    handle = HttpRangeFile(location) if remote else open(location, "rb")
    try:
        with zipfile.ZipFile(handle) as archive:
            todo = []
            for name, dest in members.items():
                try:
                    info = archive.getinfo(name)
                except KeyError:
                    raise RuntimeError(f"{location} has no member '{name}'") from None
                if not _file_has_crc(dest, info.file_size, info.CRC):
                    todo.append((info, dest))
            where = "the remote zip (HTTP range requests)" if remote else location
            log(f"{label}: {len(members) - len(todo)} of {len(members)} images present, extracting {len(todo)} from {where}")
            start, done_bytes, last = time.time(), 0, time.time()
            for count, (info, dest) in enumerate(todo, 1):
                if remote:
                    # local file header (30 bytes + name + extra field, with some slack) + data
                    header = 30 + len(info.filename.encode("utf-8")) + len(info.extra) + 256
                    handle.prefetch(info.header_offset, info.header_offset + header + info.compress_size)
                atomic_write(dest, archive.read(info))
                done_bytes += info.file_size
                if time.time() - last >= 5 or count == len(todo):
                    last = time.time()
                    log(f"  {label}: {count}/{len(todo)} images, {mb(done_bytes)}, {time.time() - start:.0f}s")
        stats = {"extracted": len(todo)}
        if remote:
            stats.update(requests=handle.requests, bytes_fetched=handle.bytes_fetched)
        return stats
    finally:
        handle.close()


# ---------------------------------------------------------------------------------------
# Hugging Face parquet splits
# ---------------------------------------------------------------------------------------
def _hf_cached(source, filename):
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(source["repo"], filename, revision=source["revision"], repo_type="dataset")
    return path if isinstance(path, str) and os.path.isfile(path) else None


class ParquetSplit:
    """A split of a parquet dataset on the Hugging Face Hub, addressed by global row index: the
    row order of load_dataset(repo, split=...), i.e. the shards in name order."""

    def __init__(self, source, label):
        from huggingface_hub import HfApi

        self.source, self.label = source, label
        folder = os.path.dirname(source["prefix"])
        entries = HfApi().list_repo_tree(
            source["repo"], path_in_repo=folder, repo_type="dataset", revision=source["revision"]
        )
        self.files = sorted(
            (entry.path, entry.size)
            for entry in entries
            if entry.path.startswith(source["prefix"]) and entry.path.endswith(".parquet")
        )
        if not self.files:
            raise RuntimeError(f"no parquet files '{source['prefix']}*' in {source['repo']}@{source['revision']}")
        with ThreadPoolExecutor(8) as pool:
            self.shard_rows = list(pool.map(self._count_rows, [name for name, _ in self.files]))
        self.starts = [sum(self.shard_rows[:i]) for i in range(len(self.files))]

    def _count_rows(self, filename):
        """Row count from the parquet footer: a few kB over the network unless the shard is cached."""
        import pyarrow.parquet as pq
        from huggingface_hub import HfFileSystem

        cached = _hf_cached(self.source, filename)
        if cached:
            return pq.read_metadata(cached).num_rows
        with HfFileSystem().open(f"datasets/{self.source['repo']}@{self.source['revision']}/{filename}", "rb") as f:
            return pq.read_metadata(f).num_rows

    def __len__(self):
        return sum(self.shard_rows)

    def path(self, shard):
        """Local path of a shard (Hugging Face cache), downloading it when needed."""
        from huggingface_hub import hf_hub_download

        name, size = self.files[shard]
        if not _hf_cached(self.source, name):
            log(f"{self.label}: downloading {name} ({mb(size)}), shard {shard + 1} of {len(self.files)}")
        return hf_hub_download(self.source["repo"], name, repo_type="dataset", revision=self.source["revision"])

    def read_rows(self, rows, columns=None):
        """{global row index: record dict}. Only the shards (and row groups) that hold the rows
        are downloaded (and read)."""
        import pyarrow.parquet as pq

        by_shard = {}
        for row in rows:
            if not 0 <= row < len(self):
                raise IndexError(f"row {row} is outside the split ({len(self)} rows)")
            shard = max(i for i, start in enumerate(self.starts) if start <= row)
            by_shard.setdefault(shard, []).append(row - self.starts[shard])
        missing = [self.files[s] for s in sorted(by_shard) if not _hf_cached(self.source, self.files[s][0])]
        if missing:
            log(f"{self.label}: {len(missing)} shard(s) to download, {mb(sum(size for _, size in missing))}")
        records = {}
        for shard in sorted(by_shard):
            parquet = pq.ParquetFile(self.path(shard))
            if parquet.metadata.num_rows != self.shard_rows[shard]:
                raise RuntimeError(f"{self.files[shard][0]}: row count changed")
            wanted, group_start = sorted(by_shard[shard]), 0
            for group in range(parquet.metadata.num_row_groups):
                group_rows = parquet.metadata.row_group(group).num_rows
                local = [r - group_start for r in wanted if group_start <= r < group_start + group_rows]
                if local:
                    table = parquet.read_row_group(group, columns=columns).take(local)
                    for offset, record in zip(local, table.to_pylist()):
                        records[self.starts[shard] + group_start + offset] = record
                group_start += group_rows
        return records

    def describe(self):
        return {
            "repo": self.source["repo"],
            "revision": self.source["revision"],
            "split": self.source["split"],
            "num_rows": len(self),
            "files": [{"path": name, "bytes": size, "num_rows": n} for (name, size), n in zip(self.files, self.shard_rows)],
        }


def _image_bytes(value, label, row):
    if not isinstance(value, dict) or value.get("bytes") is None:
        raise RuntimeError(f"{label}: row {row} has no embedded image bytes")
    return value["bytes"]


# ---------------------------------------------------------------------------------------
# manifests
# ---------------------------------------------------------------------------------------
def image_facts(path, pipeline):
    """Size and hash of the file, and size / mode of the image the prompt builder receives
    (decoding it completely also proves that the file is intact)."""
    import PIL.Image

    with open(path, "rb") as f:
        raw = f.read()
    with PIL.Image.open(io.BytesIO(raw)) as stored:
        file_format = stored.format
    image = D.decode_image(path, pipeline)
    return {
        "image_bytes": len(raw),
        "image_sha256": hashlib.sha256(raw).hexdigest(),
        "image_format": file_format,
        "image_size": [image.width, image.height],
        "image_mode": image.mode,
    }


def sample_record(name, root, index, sample_id, image_file, question, row, info):
    record = {
        "index": index,
        "sample_id": str(sample_id),
        "question": question,
        "row": row,  # row index in the upstream dataset the selection was made on
        "image_file": image_file,
    }
    record.update(image_facts(os.path.join(root, image_file), D.SPECS[name].image_pipeline))
    record["info"] = info
    return record


def build_manifest(name, samples, selection, source):
    import datasets
    import numpy
    import PIL

    ids = [s["sample_id"] for s in samples]
    if len(set(ids)) != len(ids):
        raise RuntimeError(f"{name}: sample ids are not unique")
    spec = D.SPECS[name]
    return {
        "format_version": D.MANIFEST_VERSION,
        "dataset": name,
        "num_samples": len(samples),
        "prompt_style": spec.prompt_style,
        "image_pipeline": spec.image_pipeline,
        "upstream": spec.upstream,
        "selection": selection,
        "ids_digest": D.ids_digest(ids),
        "source": source,
        "versions": {
            "python": platform.python_version(),
            "datasets": datasets.__version__,
            "numpy": numpy.__version__,
            "pillow": PIL.__version__,
        },
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "samples": samples,
    }


def check_dataset(name, data_root, num_samples, deep=True):
    """Problems of a prepared dataset as a list of strings; empty = ready. Reads local files
    only. deep=True also hashes every image file."""
    try:
        manifest = D.read_manifest(data_root, name)
    except (ValueError, OSError) as e:
        return [str(e)]
    if manifest is None:
        return [f"{D.manifest_path(data_root, name)} does not exist"]
    samples = manifest["samples"]
    problems = []
    if len(samples) < num_samples:
        problems.append(f"the manifest lists {len(samples)} samples, {num_samples} requested")
    root = os.path.join(data_root, name)
    for sample in samples[:num_samples]:
        path = os.path.join(root, sample["image_file"])
        if not os.path.isfile(path):
            problems.append(f"missing {path}")
        elif os.path.getsize(path) != sample["image_bytes"]:
            problems.append(f"wrong size {path}")
        elif deep and sha256_file(path) != sample["image_sha256"]:
            problems.append(f"checksum mismatch {path}")
    return problems


def summary(name, data_root, num_samples):
    manifest = D.read_manifest(data_root, name)
    samples = manifest["samples"][:num_samples]
    size = sum(s["image_bytes"] for s in samples)
    first = ", ".join(s["sample_id"] for s in samples[:5])
    return f"{len(samples)} samples, {mb(size)} of images, first ids: {first}"


# ---------------------------------------------------------------------------------------
# datasets
# ---------------------------------------------------------------------------------------
def prepare_coco_caption(root, num_samples, args):
    zip_path = os.path.join(root, "caption_datasets.zip")
    ensure_file(D.KARPATHY_ZIP_URL, zip_path, D.KARPATHY_ZIP_SIZE, D.KARPATHY_ZIP_SHA256, "coco_caption")
    log(f"coco_caption: reading {D.KARPATHY_ZIP_MEMBER} from the Karpathy split file")
    with zipfile.ZipFile(zip_path) as archive, archive.open(D.KARPATHY_ZIP_MEMBER) as f:
        karpathy = json.load(f)
    rows = D.select_coco_caption(karpathy, num_samples)
    del karpathy
    jobs = [
        (
            D.COCO_IMAGE_URL.format(folder=D.coco_image_folder(row["filename"]), filename=row["filename"]),
            os.path.join(root, "images", row["filename"]),
        )
        for row in rows
    ]
    fetch_images(jobs, args.workers, "coco_caption")
    samples = [
        sample_record(
            "coco_caption",
            root,
            index,
            row["imgid"],
            f"images/{row['filename']}",
            "",
            row["row"],
            {"imgid": row["imgid"], "cocoid": row["cocoid"], "filename": row["filename"]},
        )
        for index, row in enumerate(rows)
    ]
    # provenance only: the loading script whose row order the selection replays (tests use it)
    script_path = os.path.join(root, "COCO.py")
    try:
        if not (os.path.isfile(script_path) and sha256_file(script_path) == D.COCO_SCRIPT_SHA256):
            if os.path.isfile(script_path):
                os.remove(script_path)
            download(D.COCO_SCRIPT_URL, script_path, expected_sha256=D.COCO_SCRIPT_SHA256, quiet=True)
    except Exception as e:  # not needed by the experiments
        log(f"coco_caption: could not fetch the loading script ({e}); only an optional test needs it")
    selection = (
        'HuggingFaceM4/COCO "test" (Karpathy split, one row per caption, COCO.py order) -> last row of every '
        "imgid, imgids in order of first appearance -> shuffle(seed=42) -> select(range(0, 100))"
    )
    source = {
        "annotations": D.KARPATHY_ZIP_URL,
        "annotations_sha256": D.KARPATHY_ZIP_SHA256,
        "images": D.COCO_IMAGE_URL,
        "loading_script": D.COCO_SCRIPT_URL,
    }
    return samples, selection, source


def prepare_sqa(root, num_samples, args):
    import pyarrow.parquet as pq

    with open(os.path.join(args.scienceqa_dir, "problems.json")) as f:
        problems = json.load(f)
    with open(os.path.join(args.scienceqa_dir, "pid_splits.json")) as f:
        pid_splits = json.load(f)
    test_qids = pid_splits["test"]
    split = ParquetSplit(D.HF_SOURCES["sqa"], "sqa")
    if len(split) != len(test_qids):
        raise RuntimeError(f"sqa: the Hugging Face test split has {len(split)} rows, pid_splits.json {len(test_qids)}")
    # upstream pairs row i of the split with pid_splits["test"][i]; make sure that is right
    has_image, row = [], 0
    for shard in range(len(split.files)):
        table = pq.read_table(split.path(shard), columns=["question", "choices", "hint", "image"])
        for column in ("question", "choices", "hint"):
            for offset, value in enumerate(table.column(column).to_pylist()):
                if problems[test_qids[row + offset]][column] != value:
                    raise RuntimeError(
                        f"sqa: row {row + offset} of the Hugging Face test split is not problem "
                        f"{test_qids[row + offset]} of problems.json ('{column}' differs)"
                    )
        for chunk in table.column("image").chunks:
            valid = chunk.is_valid().to_pylist()
            with_bytes = chunk.field("bytes").is_valid().to_pylist()
            if any(v and not b for v, b in zip(valid, with_bytes)):
                raise RuntimeError("sqa: image without embedded bytes in the Hugging Face test split")
            has_image += valid
        row += table.num_rows
    with_image = {qid for qid, flag in zip(test_qids, has_image) if flag}
    if with_image != {qid for qid in test_qids if problems[qid]["image"] is not None}:
        log("sqa: WARNING the images of the Hugging Face rows differ from the 'image' field of problems.json")
    selected = D.select_sqa(pid_splits, with_image, num_samples)
    row_of = {qid: i for i, qid in enumerate(test_qids)}
    records = split.read_rows([row_of[qid] for qid in selected], columns=["image"])
    samples = []
    for index, qid in enumerate(selected):
        problem = problems[qid]
        image_file = store_image(root, f"images/{qid}", _image_bytes(records[row_of[qid]]["image"], "sqa", row_of[qid]))
        info = {key: problem[key] for key in ("subject", "topic", "category", "skill", "grade", "task")}
        info["num_choices"] = len(problem["choices"])
        info["answer"] = D.SQA_OPTIONS[problem["answer"]]
        record = sample_record("sqa", root, index, qid, image_file, problem["question"], row_of[qid], info)
        # everything scienceqa_prompt needs for the zero-shot prompt
        record["problem"] = {key: problem[key] for key in ("question", "choices", "answer", "hint", "lecture", "solution")}
        samples.append(record)
    selection = (
        f"test problems with an image ({len(with_image)} of {len(test_qids)}), pid_splits.json order -> "
        "random.seed(42); random.sample(qids, 100)"
    )
    source = split.describe()
    source["problems"] = "vispec/data/scienceqa/problems.json + pid_splits.json"
    return samples, selection, source


def prepare_textvqa(root, num_samples, args):
    json_path = os.path.join(root, D.TEXTVQA_JSON_NAME)
    ensure_file(D.TEXTVQA_JSON_URL, json_path, D.TEXTVQA_JSON_SIZE, D.TEXTVQA_JSON_SHA256, "textvqa")
    with open(json_path) as f:
        val_json = json.load(f)
    rows = D.select_textvqa(val_json, num_samples)
    image_ids = list(dict.fromkeys(row["image_id"] for row in rows))
    zip_path = os.path.join(root, D.TEXTVQA_ZIP_NAME)
    if args.textvqa_full_zip:
        if not os.path.isfile(zip_path):
            log(f"textvqa: downloading the whole {D.TEXTVQA_ZIP_URL} ({mb(D.TEXTVQA_ZIP_SIZE)}, resumable)")
            download(D.TEXTVQA_ZIP_URL, zip_path, expected_size=D.TEXTVQA_ZIP_SIZE)
        # every val image: what the upstream gen_*_answer_textvqa.py scripts open
        image_ids = list(dict.fromkeys(d["image_id"] for d in val_json["data"]))
    location = zip_path if os.path.isfile(zip_path) else D.TEXTVQA_ZIP_URL
    members = {
        f"{D.TEXTVQA_IMAGE_DIR}/{image_id}.jpg": os.path.join(root, D.TEXTVQA_IMAGE_DIR, f"{image_id}.jpg")
        for image_id in image_ids
    }
    try:
        stats = extract_zip_members(location, members, "textvqa")
    except RangeNotSupported as e:
        raise RuntimeError(
            f"{e}. Rerun with --textvqa-full-zip to download the whole archive ({mb(D.TEXTVQA_ZIP_SIZE)}) instead."
        ) from None
    if "bytes_fetched" in stats:
        log(f"textvqa: {stats['requests']} range requests, {mb(stats['bytes_fetched'])} transferred")
    samples = [
        sample_record(
            "textvqa",
            root,
            index,
            row["qid"],
            f"{D.TEXTVQA_IMAGE_DIR}/{row['image_id']}.jpg",
            row["question"],
            row["row"],
            {"question_id": row["qid"], "image_id": row["image_id"], "answers": val_json["data"][row["row"]]["answers"]},
        )
        for index, row in enumerate(rows)
    ]
    selection = (
        f"{D.TEXTVQA_JSON_NAME}: {len(val_json['data'])} questions in file order -> "
        "Dataset.from_list(...).shuffle(seed=42).select(range(0, 100))"
    )
    source = {
        "questions": D.TEXTVQA_JSON_URL,
        "questions_sha256": D.TEXTVQA_JSON_SHA256,
        "images": D.TEXTVQA_ZIP_URL,
        "images_from": "local zip" if location == zip_path else "HTTP range requests",
    }
    return samples, selection, source


def _docvqa_fields(row, record):
    keys = ("questionId", "docId", "question_types", "ucsf_document_id", "ucsf_document_page_no", "answers")
    return str(record["questionId"]), record["question"], {key: record[key] for key in keys}


def _chartqa_fields(row, record):
    info = {"label": record["label"], "human_or_machine": ("human", "machine")[record["human_or_machine"]]}
    return str(row), record["query"], info


def _mmvet_fields(row, record):
    return record["id"], record["question"], {"answer": record["answer"], "capability": record["capability"]}


_HF_FIELDS = {"docvqa": _docvqa_fields, "chartqa": _chartqa_fields, "mmvet": _mmvet_fields}


def prepare_hf_split(name, root, num_samples, args):
    """docvqa, chartqa: split.shuffle(seed=42).select(range(n)); mmvet: the first n rows."""
    split = ParquetSplit(D.HF_SOURCES[name], name)
    D.check_num_samples(name, num_samples, available=len(split))
    if name == "mmvet":
        rows = list(range(num_samples))
        selection = f'{split.source["repo"]} "{split.source["split"]}" ({len(split)} rows) in file order'
    else:
        rows = D.shuffled_rows(len(split), num_samples)
        selection = (
            f'{split.source["repo"]} "{split.source["split"]}" ({len(split)} rows, shards in name order) -> '
            f"shuffle(seed=42).select(range({num_samples}))"
        )
    records = split.read_rows(rows)
    samples = []
    for index, row in enumerate(rows):
        sample_id, question, info = _HF_FIELDS[name](row, records[row])
        stem = "images/" + re.sub(r"[^A-Za-z0-9._-]", "_", sample_id)
        image_file = store_image(root, stem, _image_bytes(records[row]["image"], name, row))
        samples.append(sample_record(name, root, index, sample_id, image_file, question, row, info))
    return samples, selection, split.describe()


PREPARE = {
    "coco_caption": prepare_coco_caption,
    "sqa": prepare_sqa,
    "textvqa": prepare_textvqa,
    "docvqa": lambda root, n, args: prepare_hf_split("docvqa", root, n, args),
    "chartqa": lambda root, n, args: prepare_hf_split("chartqa", root, n, args),
    "mmvet": lambda root, n, args: prepare_hf_split("mmvet", root, n, args),
}


def prepare_dataset(name, num_samples, args):
    """Make <data_root>/<name> ready for load_prompt_set(name, data_root, num_samples)."""
    start = time.time()
    if not args.force and not check_dataset(name, args.data_root, num_samples):
        log(f"{name}: ready, nothing to do - {summary(name, args.data_root, num_samples)}")
        return
    root = os.path.join(args.data_root, name)
    os.makedirs(root, exist_ok=True)
    samples, selection, source = PREPARE[name](root, num_samples, args)
    manifest = build_manifest(name, samples, selection, source)
    reference = D.REFERENCE_DIGESTS.get(name)
    first = [s["sample_id"] for s in samples[: D.UPSTREAM_NUM_SAMPLES]]
    if reference and len(first) == D.UPSTREAM_NUM_SAMPLES and D.ids_digest(first) != reference:
        log(
            f"{name}: WARNING the selected samples differ from the reference selection of data.py "
            f"(REFERENCE_DIGESTS); another datasets / numpy version shuffles differently"
        )
    write_json(D.manifest_path(args.data_root, name), manifest)
    problems = check_dataset(name, args.data_root, num_samples)
    if problems:
        raise RuntimeError(f"verification failed after the download: {problems[0]} ({len(problems)} problem(s))")
    log(f"{name}: ready - {summary(name, args.data_root, num_samples)} ({time.time() - start:.0f}s)")


def prepare_models(check):
    """Target and draft model snapshots in the Hugging Face cache (weights: ~15 GB + ~1 GB)."""
    from huggingface_hub import snapshot_download

    failed = 0
    for repo in MODEL_REPOS:
        try:
            if not check:
                log(f"models: downloading {repo} into the Hugging Face cache")
            path = snapshot_download(repo, local_files_only=check)
            log(f"models: {repo} -> {path}")
        except Exception as e:
            failed += 1
            log(f"FAILED models: {repo}: {type(e).__name__}: {e}")
    return failed


# ---------------------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------------------
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--datasets",
        default=",".join(DEFAULT_DATASETS),
        help=f"comma separated subset of {','.join(D.DATASET_NAMES)}, or 'all' (default: %(default)s)",
    )
    parser.add_argument("--data-root", default=D.DEFAULT_DATA_ROOT, help="default: %(default)s")
    parser.add_argument(
        "--num-samples",
        type=int,
        default=D.UPSTREAM_NUM_SAMPLES,
        help="samples per dataset in benchmark order (default: %(default)s). coco_caption, sqa and textvqa "
        "have exactly 100, mmvet 218; with several datasets the value is capped per dataset",
    )
    parser.add_argument(
        "--models",
        action="store_true",
        help="also snapshot-download " + " and ".join(MODEL_REPOS) + " into the Hugging Face cache",
    )
    parser.add_argument("--check", action="store_true", help="verify only: no download, no network access")
    parser.add_argument(
        "--force",
        action="store_true",
        help="redo the selection and rewrite the manifests even when they verify (correct files are kept)",
    )
    parser.add_argument("--workers", type=int, default=8, help="parallel downloads of single COCO images")
    parser.add_argument(
        "--textvqa-full-zip",
        action="store_true",
        help=f"download the whole {D.TEXTVQA_ZIP_NAME} ({mb(D.TEXTVQA_ZIP_SIZE)}, resumable) into <data-root>/textvqa "
        "and extract every val image, instead of reading the selected members with HTTP range requests",
    )
    parser.add_argument(
        "--scienceqa-dir",
        default=D.SCIENCEQA_DIR,
        help="directory with problems.json and pid_splits.json (default: the copy in vispec/data/scienceqa)",
    )
    args = parser.parse_args(argv)
    if args.datasets.strip() == "all":
        args.names = list(D.DATASET_NAMES)
    else:
        args.names = list(dict.fromkeys(n.strip() for n in args.datasets.split(",") if n.strip()))
    unknown = [n for n in args.names if n not in D.DATASET_NAMES]
    if unknown:
        parser.error(f"unknown dataset(s) {', '.join(unknown)}; choose from {', '.join(D.DATASET_NAMES)} or 'all'")
    if args.num_samples < 1:
        parser.error("--num-samples must be positive")
    # one dataset: an impossible --num-samples is an error; several: cap it per dataset
    args.cap_num_samples = len(args.names) > 1
    if not args.cap_num_samples:
        for name in args.names:
            try:
                D.check_num_samples(name, args.num_samples)
            except ValueError as e:
                parser.error(str(e))
    return args


def run(args):
    """Prepare (or check) the datasets of args. Returns the number of failures."""
    failed = []
    log(f"data root: {os.path.abspath(args.data_root)}" + ("  (check only)" if args.check else ""))
    for name in args.names:
        num_samples = args.num_samples
        if args.cap_num_samples and num_samples > D.SPECS[name].max_samples:
            num_samples = D.SPECS[name].max_samples
            log(f"{name}: --num-samples capped at {num_samples} (the benchmark order has no more)")
        try:
            if args.check:
                problems = check_dataset(name, args.data_root, num_samples)
                if problems:
                    failed.append(name)
                    more = f" (+{len(problems) - 1} more)" if len(problems) > 1 else ""
                    log(f"NOT READY {name}: {problems[0]}{more}")
                else:
                    log(f"OK {name}: {summary(name, args.data_root, num_samples)}")
            else:
                prepare_dataset(name, num_samples, args)
        except KeyboardInterrupt:
            raise
        except Exception as e:
            failed.append(name)
            log(f"FAILED {name}: {type(e).__name__}: {e}")
            if not isinstance(e, RuntimeError):
                traceback.print_exc()
    model_failures = prepare_models(args.check) if args.models else 0
    if failed or model_failures:
        if failed:
            what = "not ready" if args.check else "failed"
            log(f"{len(failed)} dataset(s) {what}: {', '.join(failed)}")
            if args.check:
                log(f"run:  {D.prepare_command(failed, args.data_root, args.num_samples)}")
            else:
                log("finished files are kept; run the same command again to resume")
        return len(failed) + model_failures
    log("all requested datasets are ready" if not args.check else "all requested datasets verified")
    return 0


def main(argv=None):
    import setproctitle

    setproctitle.setproctitle("JSH")

    args = parse_args(argv)
    try:
        return 1 if run(args) else 0
    except KeyboardInterrupt:
        log("interrupted; run the same command again to resume")
        return 130


if __name__ == "__main__":
    sys.exit(main())
