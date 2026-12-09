"""Small file helpers (no torch import, so the CPU-side report can use them)."""

import json
import os
import re


def append_jsonl(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path):
    """Rows of a jsonl file. A truncated last line (killed run) is skipped."""
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def read_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path) as f:
        return json.load(f)


def safe_name(sample_id):
    """File-system safe version of a sample id."""
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(sample_id))


def parse_int_list(text):
    """'1,2,3' or '1-6' or '10-60:10' -> list of ints."""
    out = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        step = 1
        if ":" in part:
            part, step_s = part.split(":")
            step = int(step_s)
        if "-" in part:
            lo, hi = part.split("-")
            out += list(range(int(lo), int(hi) + 1, step))
        else:
            out.append(int(part))
    return out


def config_key(depth, total_token, repeat=0):
    key = f"d{int(depth)}_n{int(total_token)}"
    return key if repeat == 0 else f"{key}#aa{repeat}"


def parse_config_key(key):
    """'d3_n30' / 'd3_n30#aa1' -> (depth, total_token, repeat); None for 'baseline'."""
    m = re.fullmatch(r"d(\d+)_n(\d+)(?:#aa(\d+))?", key)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)
