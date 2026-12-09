"""GPU entrypoint of the dVLM kill test (PREREG_draft.md section 9 stages, section 10 ``run.py``).

    CUDA_VISIBLE_DEVICES=4 nice -n 10 vispec_data/dvlm/venv/bin/python -m vispec.dvlm.run \\
        --stage b0 --set coco_caption --shard 0/2 --gpu 4

One process = one GPU, one prompt set, one stage (one or more arms). Prompts run in index order (outer
loop, the image is encoded once per prompt) and every arm of the stage runs on the prompt (inner loop).
Each (set, arm, shard) appends one JSON line per prompt to
``<runs>/<set>/<arm>/shard-<k>-of-<n>.jsonl`` (npz arrays in ``<runs>/<set>/<arm>/npz/``); a prompt whose
sample_id is in ANY jsonl of that arm directory is skipped (resume-safe and idempotent across re-sharding;
a torn last line is moved to ``<file>.corrupt`` before appending). Guards: GPUs 0-3 are refused, the GPU
must have no compute process and <= 1 GB used (checked by the launcher and again here before the model
loads), the 1-min load average must be <= 0.75 x cores (wait up to --load-wait-s, default 6 h), one writer per shard
file (flock).

Arms (``arm_info``; mode exact = full forward per step, cached = Fast-dLLM hook at refresh 32):
  b0            B0 exact (section 4.1; y*); the first --repeats (10) prompts are decoded twice in the same
                process (G0(a)); full hidden states for 8 sampled steps (R1)
  b0_cached     B0 cached (screening baseline)            anti4, random2   controls, exact (section 4.6)
  c_<rule>      rule, cached (screening, 12 configs)      x_<rule>         rule, exact (re-runs; H_q)
                rules: topk2 topk4 thr0.7 thr0.8 thr0.9 thr0.95 factor0.5 factor1 factor2 eb0.1 margin0.5 l2r0.9
  r8_bf16       factor1 cached at refresh 32 under bf16 autocast on 20 coco prompts (decision D6 sensitivity repeat;
                every other arm runs fp16 autocast = the released loops' numerics, IMPLEMENTATION_NOTES S7); r8_fp16 likewise
  o1            O1 exact through decode.decode(oracle.O1Policy), then decode.replay of its commit sets (G0(b))
  o1plus        O1+ beam 3 (oracle.run_o1plus over oracle.window_forward, exact)
  o4_<v>_<t>    O4 remask oracle, v in {all, c}, t in {before, same, after} (oracle.O4_TIMINGS)
  census        forced-wrong-commit census (census.run_census_prompt) on the logged B0 trajectory
  clf_r0        DAgger round 0: the classifier trained on the prompt's OWN half, theta_0 (state collection)
  clf_r<k>a|b   round k >= 1: the classifier trained on the OTHER half, theta_a | theta_b (evaluation)
  t_b0, t_hq, t_clf   cached-mode deployment timing (R7) of B0, the cross-fit H_q choice and the final
                classifier choice (report/hq_choice.json, report/clf_choice.json written by killtest)
Every arm that knows y* (o1, o1plus, o4, census, clf) reads it from the B0 rows: y* =
``oracle.reference_window(window_final)`` (B0 output cut at the first EOS; IMPLEMENTATION_NOTES Y*-1/Y*-2).
Classifier arms log ``s{t}_p_ystar`` (p_i(y*[i]) at the masked positions, the order of ``s{t}_pos``) for
the DAgger relabel (API_ANALYSIS.md 3b).

Row fields added to decode.DecodeResult.to_json() (the CPU side reads only these top-level fields):
  set arm stage mode shard index group half n_tokens (committed tokens up to and incl. EOS) eos_committed
  window_full n_commits (all committed positions) forced_commits forced_steps output_text score_meta
  precision prompt_s policy_ms wall_s (+ arm-specific: repeat, replay, equals_ystar, clf, o1plus, o4, census)

Public API
  STAGES, STAGE_ARMS, SCREEN_RULES, LONG_SETS, SETS_ALL, FORBIDDEN_GPUS, DEFAULT_GPUS, RUNS, REPORT, CLF_DIR
  make_rule(rule) -> CommitPolicy;  arm_info(name) -> ArmInfo;  apply_mode(arm, mode) -> arm;  stage_arms(stage, set_name, round_=1, report_dir)
  default_n(arm, stage) -> int;  select_prompts(src, arm, n, start=0) -> [index]
  parse_shard("k/n") -> (k, n);  in_shard(pos, shard)
  gpu_table() / check_gpu(gpu, max_mem_mb=1024, table=None) -> (ok, reason);  wait_for_load(max_frac, timeout_s)
  arm_dir / shard_path / repair_jsonl / read_rows / load_arm_rows / done_ids / append_row / ShardLock
  ystar_window(b0_row, mask_id, eos_id, device) -> LongTensor [L]
  p_ystar_torch(logits, ystar, mask, mask_id) -> float64 [L]   (== labels.p_ystar_from_logits, on device)
  TimedPolicy(inner, ystar=None, mask_id=None)                 policy wrapper: select time, p_ystar recording
  trace_from_decode_log(row, arrays, mask_id, eos_id, device) -> oracle.Trace
  RealSource(llm, set_name)                                    prompt source over model.LLaDAV + PromptSet
  RunContext(model, src, runs_dir, precision="float16", report_dir=REPORT, clf_dir=None, vocab_class=None)
  run_stage(ctx, stage, arms, n=None, start=0, shard=(0, 1), repeats=10, replay=True, dry_run=False,
            max_prompts=None, fail_after=None) -> summary dict
  main(argv=None)
Importing this module neither imports setproctitle nor llava nor touches a GPU.
"""

import argparse
import fcntl
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import namedtuple
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from vispec.dvlm import census as CEN  # noqa: E402
from vispec.dvlm import decode as D  # noqa: E402
from vispec.dvlm import features as F  # noqa: E402
from vispec.dvlm import metrics as MET  # noqa: E402
from vispec.dvlm import oracle as OR  # noqa: E402
from vispec.dvlm import policies as P  # noqa: E402
from vispec.dvlm import train_clf as TC  # noqa: E402

DVLM = os.path.join(_REPO, "vispec_data", "dvlm")
RUNS = os.path.join(DVLM, "runs")
REPORT = os.path.join(DVLM, "report")
CLF_DIR = os.path.join(RUNS, "clf")
SMOKE_JSON = os.path.join(DVLM, "smoke", "smoke_coco_caption_0.json")

SETS_ALL = ("coco_caption", "sqa", "docvqa", "textvqa")
LONG_SETS = ("coco_caption", "sqa")
EXTRA_SETS = ("coco17_dev",)  # GRAY-1 extension (section 6 G1): COCO val2017 dev prompts, caption prompt
FORBIDDEN_GPUS = frozenset({0, 1, 2, 3})
DEFAULT_GPUS = (4, 5, 6)
MAX_IDLE_MEM_MB = 1024
REFRESH = 32  # section 2.3 cached mode
SCREEN_RULES = ("topk2", "topk4", "thr0.7", "thr0.8", "thr0.9", "thr0.95", "factor0.5", "factor1", "factor2",
                "eb0.1", "margin0.5", "l2r0.9")
R8_PRECISION = {"r8_bf16": "bfloat16", "r8_fp16": "float16"}  # D6 precision repeats (R8)
O4_TIMING_SHORT = {"before": "before_forward", "same": "same_forward", "after": "after_next_forward"}
STAGES = ("smoke", "b0", "controls", "screen", "exact", "o1", "o1plus", "clf", "o4", "census", "timing")
STAGE_ARMS = {
    "smoke": ("b0", "b0_cached", "c_factor1", "x_factor1", "anti4", "random2", "o1", "o1plus", "o4_all_same",
              "o4_c_after", "census"),
    "b0": ("b0",),
    "controls": ("b0_cached", "anti4", "random2"),
    "screen": tuple("c_" + r for r in SCREEN_RULES),
    "exact": ("auto",),
    "o1": ("o1",),
    "o1plus": ("o1plus",),
    "clf": ("auto",),
    "o4": ("o4_all_same", "o4_all_after", "o4_c_after"),
    "census": ("census",),
    "timing": ("t_b0", "t_hq", "t_clf"),
}
# section 9 N per set (PREREG section 4.6 controls 50 and section 5.3 census 40 take precedence over the
# section 9 table's 30; IMPLEMENTATION_NOTES DRV-2)
N_DEFAULT = {"smoke": 5, "main": 100, "controls": 50, "repeats": 10, "o1plus": 60, "clf_r0": 50, "o4": 60,
             "census": 40, "r8": 20}

ArmInfo = namedtuple("ArmInfo", "name kind mode rule needs_ystar long_only")


def log(msg):
    print(f"[run {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- rules and arms
def make_rule(rule: str):
    """CommitPolicy of a rule id: b0, topk<k>, thr<tau>, factor<f>, eb<gamma>, margin<m>, l2r<tau>, anti<k>,
    random<k> (seed 0) — the configs of PREREG sections 4.1, 4.2, 4.6."""
    m = re.fullmatch(r"(b0|topk|thr|factor|eb|margin|l2r|anti|random)([0-9.]*)", rule)
    if not m:
        raise ValueError(f"unknown rule {rule!r}")
    name, num = m.group(1), m.group(2)
    if name == "b0":
        if num:
            raise ValueError(rule)
        return P.SequentialPolicy()
    if not num:
        raise ValueError(f"rule {rule!r} needs a parameter")
    if name in ("topk", "anti", "random"):
        k = int(num)
        return {"topk": lambda: P.TopKPolicy(k), "anti": lambda: P.AntiPolicy(k),
                "random": lambda: P.RandomKPolicy(k, seed=0)}[name]()
    v = float(num)
    return {"thr": P.ThresholdPolicy, "factor": P.FactorPolicy, "eb": P.EBSamplerPolicy, "margin": P.MarginPolicy,
            "l2r": P.L2RPrefixPolicy}[name](v)


def arm_info(name: str) -> ArmInfo:
    if name == "b0":
        return ArmInfo(name, "b0", "exact", "b0", False, False)
    if name in ("b0_cached", "t_b0"):
        return ArmInfo(name, "decode", "cached", "b0", False, False)
    if name in ("anti4", "random2"):
        return ArmInfo(name, "decode", "exact", name, False, False)
    if name.startswith("c_") or name.startswith("x_"):
        make_rule(name[2:])
        return ArmInfo(name, "decode", "cached" if name[0] == "c" else "exact", name[2:], False, False)
    if name in R8_PRECISION:
        return ArmInfo(name, "decode", "cached", "factor1", False, False)
    if name == "o1":
        return ArmInfo(name, "o1", "exact", None, True, False)
    if name == "o1plus":
        return ArmInfo(name, "o1plus", "exact", None, True, True)
    m = re.fullmatch(r"o4_(all|c)_(before|same|after)", name)
    if m:
        return ArmInfo(name, "o4", "exact", (m.group(1), O4_TIMING_SHORT[m.group(2)]), True, True)
    if name == "census":
        return ArmInfo(name, "census", "exact", None, True, True)
    m = re.fullmatch(r"clf_r(\d+)([ab]?)", name)
    if m:
        k, which = int(m.group(1)), m.group(2)
        if (k == 0) != (which == ""):
            raise ValueError(f"{name}: round 0 deploys theta_0 (clf_r0); rounds >= 1 deploy theta_a|b (clf_r<k>a|b)")
        return ArmInfo(name, "clf", "exact", (k, which or "0"), True, False)
    if name == "t_hq":
        return ArmInfo(name, "t_hq", "cached", None, False, False)
    if name == "t_clf":
        return ArmInfo(name, "t_clf", "cached", None, False, False)
    raise ValueError(f"unknown arm {name!r}")


def apply_mode(arm: str, mode: str) -> str:
    """--mode applied to a bare rule id: b0 -> b0 | b0_cached; <rule> -> x_<rule> | c_<rule>; other arms unchanged."""
    if arm == "b0":
        return "b0" if mode == "exact" else "b0_cached"
    if arm in ("anti4", "random2"):
        return arm
    try:
        make_rule(arm)
    except ValueError:
        return arm
    return ("x_" if mode == "exact" else "c_") + arm


def default_n(arm: str, stage: str) -> int:
    if stage == "smoke" and arm not in R8_PRECISION:
        return N_DEFAULT["smoke"]
    if arm in ("anti4", "random2"):
        return N_DEFAULT["controls"]
    if arm in R8_PRECISION:
        return N_DEFAULT["r8"]
    if arm == "o1plus":
        return N_DEFAULT["o1plus"]
    if arm.startswith("o4_"):
        return N_DEFAULT["o4"]
    if arm == "census":
        return N_DEFAULT["census"]
    if arm == "clf_r0":
        return N_DEFAULT["clf_r0"]
    return N_DEFAULT["main"]


def stage_arms(stage: str, set_name: str, round_: int = 1, report_dir: str = REPORT) -> List[str]:
    """Default arms of a stage; "exact" reads report/screen_selection.json (killtest.py screen), "clf"
    depends on the DAgger round; long-set-only arms are dropped on the short sets in the smoke."""
    arms = list(STAGE_ARMS[stage])
    if stage == "exact":
        path = os.path.join(report_dir, "screen_selection.json")
        if not os.path.exists(path):
            raise SystemExit(f"stage exact: {path} missing; run `python -m vispec.dvlm.killtest screen` first")
        with open(path) as f:
            sel = json.load(f)
        if set_name not in sel.get("sets", {}):
            raise SystemExit(f"stage exact: no selection for {set_name} in {path}")
        return ["x_" + r for r in sel["sets"][set_name]["selected"]]
    if stage == "clf":
        return ["clf_r0"] if round_ == 0 else [f"clf_r{round_}a", f"clf_r{round_}b"]
    if stage == "smoke" and set_name not in LONG_SETS:
        arms = [a for a in arms if not arm_info(a).long_only]
    return arms


# --------------------------------------------------------------------------- prompt selection and shards
def parse_shard(s: str) -> Tuple[int, int]:
    m = re.fullmatch(r"(\d+)/(\d+)", str(s))
    if not m or not (0 <= int(m.group(1)) < int(m.group(2))):
        raise ValueError(f"--shard must be k/n with 0 <= k < n, got {s!r}")
    return int(m.group(1)), int(m.group(2))


def in_shard(pos: int, shard: Tuple[int, int]) -> bool:
    return pos % shard[1] == shard[0]


def select_prompts(src, arm: str, n: int, start: int = 0) -> List[int]:
    """Prompt indices of an arm: the first n by index from ``start``; clf_r0 takes the first ceil(n/2) of each
    cross-fit half (the classifier of a half is deployed on its own training prompts; DRV-5)."""
    idx = list(range(int(start), len(src)))
    if arm == "clf_r0":
        per = int(math.ceil(n / 2))
        out = []
        for h in (0, 1):
            out += [i for i in idx if src.half(i) == h][:per]
        return sorted(out)
    return idx[: int(n)]


# --------------------------------------------------------------------------- guards
def gpu_table() -> Dict[int, Dict[str, Any]]:
    """{index: {"uuid", "mem_mb", "procs": [pid, ...]}} from nvidia-smi (empty dict when it fails)."""
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=60, check=True).stdout
        a = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=60, check=True).stdout
    except Exception as e:  # noqa: BLE001
        log(f"nvidia-smi failed: {e}")
        return {}
    table, by_uuid = {}, {}
    for line in q.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3 and parts[0].isdigit():
            table[int(parts[0])] = {"uuid": parts[1], "mem_mb": float(parts[2]), "procs": []}
            by_uuid[parts[1]] = int(parts[0])
    for line in a.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[0] in by_uuid:
            table[by_uuid[parts[0]]]["procs"].append(parts[1])
    return table


def check_gpu(gpu: int, max_mem_mb: float = MAX_IDLE_MEM_MB, table=None) -> Tuple[bool, str]:
    """Idle-GPU guard: refuse GPUs 0-3 (another user's), a GPU absent from nvidia-smi, a GPU with any compute
    process, or one with more than ``max_mem_mb`` used."""
    gpu = int(gpu)
    if gpu in FORBIDDEN_GPUS:
        return False, f"GPU {gpu} is reserved for another user (0-3 are never selected)"
    table = gpu_table() if table is None else table
    if gpu not in table:
        return False, f"GPU {gpu} not reported by nvidia-smi"
    t = table[gpu]
    if t["procs"]:
        return False, f"GPU {gpu} runs compute process(es) {t['procs']}"
    if t["mem_mb"] > max_mem_mb:
        return False, f"GPU {gpu} has {t['mem_mb']:.0f} MiB in use (> {max_mem_mb:.0f})"
    return True, f"GPU {gpu} idle ({t['mem_mb']:.0f} MiB)"


def wait_for_load(max_frac: float = 0.75, timeout_s: float = 1800, poll_s: float = 60) -> bool:
    """Load guard (lossy PREREG change 5): wait while the 1-min load exceeds max_frac x cores."""
    t0 = time.time()
    cores = os.cpu_count() or 1
    while True:
        load = os.getloadavg()[0]
        if load <= max_frac * cores:
            return True
        if time.time() - t0 >= timeout_s:
            log(f"load {load:.1f} > {max_frac} x {cores} cores for {timeout_s:.0f} s")
            return False
        log(f"load {load:.1f} > {max_frac} x {cores} cores; waiting")
        time.sleep(poll_s)


# --------------------------------------------------------------------------- jsonl store
def arm_dir(runs: str, set_name: str, arm: str) -> str:
    return os.path.join(runs, set_name, arm)


def shard_path(runs: str, set_name: str, arm: str, shard: Tuple[int, int]) -> str:
    return os.path.join(arm_dir(runs, set_name, arm), f"shard-{shard[0]}-of-{shard[1]}.jsonl")


def repair_jsonl(path: str) -> int:
    """Truncate a torn tail (no final newline or an unparsable last line) and keep it in <path>.corrupt.
    Returns the number of bytes moved."""
    if not os.path.exists(path):
        return 0
    with open(path, "rb") as f:
        data = f.read()
    good = len(data)
    if data and not data.endswith(b"\n"):
        good = data.rfind(b"\n") + 1
    while good > 0:  # the last complete line must parse
        start = data.rfind(b"\n", 0, good - 1) + 1
        line = data[start:good].strip()
        if not line:
            good = start
            continue
        try:
            json.loads(line)
            break
        except ValueError:
            good = start
    if good == len(data):
        return 0
    with open(path + ".corrupt", "ab") as f:
        f.write(data[good:])
    with open(path, "r+b") as f:
        f.truncate(good)
    log(f"repaired {path}: moved {len(data) - good} bytes to {path}.corrupt")
    return len(data) - good


def read_rows(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                log(f"skipping an unparsable line in {path}")
    return rows


def _jsonl_files(runs: str, set_name: str, arm: str) -> List[str]:
    d = arm_dir(runs, set_name, arm)
    if not os.path.isdir(d):
        return []
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith(".jsonl"))


def load_arm_rows(runs: str, set_name: str, arm: str) -> Dict[str, Dict[str, Any]]:
    """{sample_id: row} over every jsonl of the arm (later files / lines win); npz paths made absolute."""
    out = {}
    for path in _jsonl_files(runs, set_name, arm):
        base = os.path.dirname(path)
        for r in read_rows(path):
            if r.get("npz") and not os.path.isabs(r["npz"]):
                r["npz"] = os.path.join(base, r["npz"])
            out[str(r["sample_id"])] = r
    return out


def done_ids(runs: str, set_name: str, arm: str) -> set:
    return set(load_arm_rows(runs, set_name, arm))


def append_row(path: str, row: Dict[str, Any], arrays: Optional[Dict[str, np.ndarray]] = None) -> None:
    """Save the npz (if any) first, then append the JSON line with flush + fsync (the line is the commit)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if arrays:
        npz_dir = os.path.join(os.path.dirname(path), "npz")
        os.makedirs(npz_dir, exist_ok=True)
        safe = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in str(row["sample_id"]))
        tmp = os.path.join(npz_dir, f".{safe}.tmp.npz")
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, os.path.join(npz_dir, f"{safe}.npz"))
        row["npz"] = f"npz/{safe}.npz"
    line = json.dumps(row) + "\n"
    with open(path, "a") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


class ShardLock:
    """Exclusive non-blocking flock on <jsonl>.lock (one writer per shard file)."""

    def __init__(self, path: str):
        self.path = path + ".lock"
        self.fh = None

    def __enter__(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self.fh = open(self.path, "w")
        try:
            fcntl.flock(self.fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.fh.close()
            raise SystemExit(f"{self.path} is locked by another process")
        self.fh.write(str(os.getpid()))
        self.fh.flush()
        return self

    def __exit__(self, *exc):
        fcntl.flock(self.fh, fcntl.LOCK_UN)
        self.fh.close()
        return False


# --------------------------------------------------------------------------- y*, p_ystar, policy wrapper
def ystar_window(b0_row: Dict[str, Any], mask_id: int, eos_id: int, device=None) -> torch.Tensor:
    """y* window = the B0 output cut at the first EOS (oracle.reference_window of window_final)."""
    return OR.reference_window(torch.tensor(b0_row["window_final"], dtype=torch.long, device=device), mask_id, eos_id)


def p_ystar_torch(logits: torch.Tensor, ystar: torch.Tensor, mask: torch.Tensor, mask_id: int) -> torch.Tensor:
    """p_i(y*[i]) (float64 softmax) at masked positions whose y* token is real, NaN elsewhere; the on-device
    equivalent of labels.p_ystar_from_logits (tested in tests/dvlm/test_resume.py)."""
    L = logits.shape[0]
    out = torch.full((L,), float("nan"), dtype=torch.float64, device=logits.device)
    ys = ystar.to(logits.device)
    sel = mask.to(logits.device) & (ys != int(mask_id))
    if bool(sel.any()):
        rows = torch.log_softmax(logits[sel].to(torch.float64), dim=-1)
        out[sel] = rows.gather(1, ys[sel].view(-1, 1)).squeeze(1).exp()
    return out


class TimedPolicy(D.CommitPolicy):
    """Wraps a policy: accumulates select() wall time and, given y*, records p_ystar at the masked positions
    of every state (s{t}_p_ystar, ascending positions = decode.py's s{t}_pos)."""

    def __init__(self, inner, ystar: Optional[torch.Tensor] = None, mask_id: Optional[int] = None):
        self.inner = inner
        self.name = getattr(inner, "name", "policy")
        self.ystar = ystar
        self.mask_id = mask_id
        self.reset()

    def reset(self, sample_id=None):
        self.select_s = 0.0
        self.n_select = 0
        self.p_ystar: Dict[int, np.ndarray] = {}
        if hasattr(self.inner, "reset"):
            self.inner.reset(sample_id)

    def select(self, state):
        if self.ystar is not None:
            p = p_ystar_torch(state.logits, self.ystar, state.mask, self.mask_id)
            self.p_ystar[int(state.nfe)] = p[state.mask].to(torch.float32).cpu().numpy()
        t0 = time.perf_counter()
        out = self.inner.select(state)
        self.select_s += time.perf_counter() - t0
        self.n_select += 1
        return out

    def config(self):
        return self.inner.config() if hasattr(self.inner, "config") else {"name": self.name}


def trace_from_decode_log(row: Dict[str, Any], arrays, mask_id: int, eos_id: int, device=None) -> OR.Trace:
    """oracle.Trace of a decode.py log (the census's B0 trajectory) without re-running the model."""
    tr = F.from_decode_log(row, arrays, mask_id)
    T, L = tr["masked"].shape
    pos = torch.arange(L, device=device)
    steps = []
    for t in range(T):
        masked = torch.as_tensor(tr["masked"][t], device=device)
        x0 = torch.as_tensor(tr["x0"][t], dtype=torch.long, device=device)
        x = torch.where(masked, torch.full_like(x0, int(mask_id)), x0)
        elig = masked & (pos < int(tr["stop_position"][t])) & (pos < int(tr["block_end"][t]))
        conf = torch.as_tensor(np.nan_to_num(tr["conf"][t].astype(np.float64), nan=-np.inf), device=device)
        conf = torch.where(elig, conf, torch.full_like(conf, -float("inf")))
        nanf = lambda a: torch.as_tensor(a.astype(np.float64), device=device)  # noqa: E731
        commit = torch.as_tensor(tr["commit"][t], device=device)
        steps.append(OR.StepRecord(step=t, x=x, masked=masked, eligible=elig, stop_position=int(tr["stop_position"][t]),
                                   block_end=int(tr["block_end"][t]), x0=x0, conf=conf, entropy=nanf(tr["entropy"][t]),
                                   margin=nanf(tr["margin"][t]), p_ystar=None, commit=commit,
                                   forced=torch.as_tensor(tr["forced"][t], device=device), written=x0[commit].clone(),
                                   step_time=float(tr["step_time"][t])))
    return OR.Trace(steps=steps, tokens=torch.as_tensor(tr["tokens"], dtype=torch.long, device=device), L=L,
                    mask_id=int(mask_id), eos_id=int(eos_id), arm="b0")


# --------------------------------------------------------------------------- prompt sources and context
class RealSource:
    """Prompts of one set for model.LLaDAV (llm=None: metadata only, e.g. --dry-run)."""

    def __init__(self, llm, set_name: str):
        from vispec.dvlm import model as M

        self.M, self.llm, self.set_name = M, llm, set_name
        if set_name in EXTRA_SETS:
            from vispec.lossy import prompts as LP

            # GRAY-1: COCO val2017 dev prompts with the benchmark caption prompt and window (DRV-9)
            M.SETS.setdefault(set_name, M.SetSpec("coco_caption", "coco", 128, "image_id", M.EOT_TOKEN))
            self.ps = LP.load(set_name)
        else:
            self.ps = M.load_prompt_set(set_name)
        self.L = M.SETS[set_name].window
        self.family = "coco" if set_name in EXTRA_SETS else MET.FAMILY_OF[set_name]
        self._meta = {}

    def __len__(self):
        return len(self.ps)

    def score_meta(self, i):
        if i not in self._meta:
            self._meta[i] = MET.prompt_meta(self.ps, i)
        return self._meta[i]

    def sample_id(self, i):
        return str(self.ps.meta(i)["sample_id"])

    def group(self, i):
        return MET.group_key(self.set_name, self.score_meta(i))

    def half(self, i):
        return TC.group_half(self.group(i))

    def build(self, i):
        return self.llm.build_prompt(self.set_name, self.ps, i)

    def decode_text(self, ids):
        return self.llm.decode_text(ids)


class RunContext:
    """What an arm needs: the ForwardModel, the prompt source, paths, precision, eos id, projection, token
    classes (classifier arms)."""

    def __init__(self, model, src, runs_dir: str = RUNS, precision: str = "float16", report_dir: str = REPORT,
                 clf_dir: Optional[str] = None, vocab_class: Optional[np.ndarray] = None, eos_id: Optional[int] = None,
                 stop_sequences=None):
        self.model, self.src, self.runs, self.report_dir = model, src, runs_dir, report_dir
        self.clf_dir = clf_dir or os.path.join(runs_dir, "clf")
        self.precision = precision
        self.mask_id = int(model.mask_id)
        self.eos_id = int(eos_id if eos_id is not None else getattr(model, "eot_id", getattr(model, "eos_id", 0)))
        self.stop_sequences = stop_sequences or getattr(model, "stop_sequences", None) or [[self.eos_id]]
        self.L = int(src.L)
        H = int(getattr(model, "hidden_size", 0) or 0)
        dev = getattr(model, "device", torch.device("cpu"))
        self.device = dev if isinstance(dev, torch.device) else torch.device(str(dev))
        self.proj_t = torch.as_tensor(D.projection_matrix(H, 64, 0), device=self.device) if H else None
        self.vocab_class = vocab_class
        self.sync = getattr(model, "sync", None)
        self.b0_cache: Dict[str, Tuple[Dict, Any]] = {}
        self.o1_cache: Dict[str, Dict] = {}
        self._choices: Dict[str, Any] = {}
        self._weights: Dict[str, Any] = {}

    def set_precision(self, precision: str):
        if hasattr(self.model, "autocast_dtype"):
            self.model.autocast_dtype = getattr(torch, precision)

    def b0(self, sid: str):
        """(row, npz arrays) of the prompt's B0 exact run, or (None, None)."""
        if sid not in self.b0_cache:
            rows = load_arm_rows(self.runs, self.src.set_name, "b0")
            for k, r in rows.items():
                self.b0_cache.setdefault(k, (r, None))
        row, arr = self.b0_cache.get(sid, (None, None))
        if row is not None and arr is None and row.get("npz") and os.path.exists(row["npz"]):
            with np.load(row["npz"]) as z:
                arr = {k: z[k] for k in z.files}
            self.b0_cache[sid] = (row, arr)
        return row, arr

    def o1(self, sid: str):
        if sid not in self.o1_cache:
            self.o1_cache.update(load_arm_rows(self.runs, self.src.set_name, "o1"))
        return self.o1_cache.get(sid)

    def choice(self, name: str):
        if name not in self._choices:
            path = os.path.join(self.report_dir, name)
            if not os.path.exists(path):
                raise SystemExit(f"{path} missing (written by python -m vispec.dvlm.killtest)")
            with open(path) as f:
                self._choices[name] = json.load(f)
        return self._choices[name]

    def weights(self, round_: int, half: int):
        key = f"r{round_}_h{half}"
        if key not in self._weights:
            path = os.path.join(self.clf_dir, self.src.set_name, key + ".npz")
            if not os.path.exists(path):
                raise SystemExit(f"{path} missing (python -m vispec.dvlm.killtest train --round {round_})")
            self._weights[key] = (TC.ClassifierWeights.load(path), path)
        return self._weights[key]


# --------------------------------------------------------------------------- arm execution
def _log_cfg(info: ArmInfo, timing: bool = False) -> D.LogConfig:
    if timing:
        return D.LogConfig(projection_dim=0, hidden_sample_steps=0, store_arrays=False)
    full = 8 if info.name in ("b0", "o1") else 0  # full hidden for the R1 probe on B0 / O1 states
    return D.LogConfig(hidden_sample_steps=full)


def _base_fields(ctx: RunContext, info: ArmInfo, i: int, stage: str, shard, prompt_s: float) -> Dict[str, Any]:
    src = ctx.src
    return {"set": src.set_name, "arm": info.name, "stage": stage, "shard": f"{shard[0]}/{shard[1]}", "index": int(i),
            "group": src.group(i), "half": src.half(i), "precision": ctx.precision, "prompt_s": float(prompt_s),
            "score_meta": src.score_meta(i)}


def _decode_summary(res: D.DecodeResult, ctx: RunContext, pol: TimedPolicy) -> Dict[str, Any]:
    recs = res.records
    return {"n_tokens": len(res.output_ids) + int(bool(res.found_stop)), "eos_committed": bool(res.found_stop),
            "window_full": not bool(res.found_stop), "n_commits": int(sum(len(r["commit"]) for r in recs)),
            "forced_commits": int(res.n_written), "forced_steps": int(sum(1 for r in recs if r.get("written"))),
            "output_text": ctx.src.decode_text(res.output_ids), "wall_s": float(res.elapsed_s),
            "policy_ms": 1000.0 * pol.select_s, "policy_ms_per_step": 1000.0 * pol.select_s / max(1, pol.n_select)}


def _run_decode(ctx: RunContext, prompt, policy, mode: str, ystar=None, log_cfg=None):
    pol = TimedPolicy(policy, ystar=ystar, mask_id=ctx.mask_id)
    res = D.decode(ctx.model, prompt, pol, ctx.L, mode=mode, refresh_interval=REFRESH, stop_sequences=ctx.stop_sequences,
                   log=log_cfg or D.LogConfig(), seed=0, sync=ctx.sync)
    arrays = dict(res.arrays)
    for t, p in pol.p_ystar.items():
        arrays[f"s{t}_p_ystar"] = p
    return res, pol, arrays


def _trace_row(tr: OR.Trace, ctx: RunContext) -> Dict[str, Any]:
    stop = tr.stop_position
    out_ids = tr.tokens[:stop].tolist() if tr.eos_committed else tr.tokens.tolist()
    return {"n_tokens": int(tr.n_tokens), "eos_committed": bool(tr.eos_committed), "window_full": not tr.eos_committed,
            "n_commits": int(sum(s.n_commit for s in tr.steps)), "forced_commits": int(tr.forced_commits),
            "forced_steps": int(tr.forced_steps), "output_ids": out_ids, "output_text": ctx.src.decode_text(out_ids),
            "L": int(tr.L), "window_final": tr.tokens.tolist()}


def _o1_adapter(o1_row: Dict[str, Any]):
    """Duck-typed O1 trace for oracle.context_value from the O1 jsonl records."""
    steps = [SimpleNamespace(forced=torch.tensor([bool(r.get("written"))]), n_commit=len(r["commit"])) for r in o1_row["steps"]]
    return SimpleNamespace(steps=steps)


def run_arm(ctx: RunContext, info: ArmInfo, prompt, i: int, stage: str, shard, prompt_s: float, repeats: int = 10,
            replay: bool = True) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, np.ndarray]]]:
    """Run one arm on one prompt; returns (row, npz arrays) or (None, reason) when a prerequisite is missing."""
    src, sid = ctx.src, ctx.src.sample_id(i)
    base = _base_fields(ctx, info, i, stage, shard, prompt_s)
    ystar, b0row, b0arr = None, None, None
    if info.needs_ystar:
        b0row, b0arr = ctx.b0(sid)
        if b0row is None:
            return None, "no B0 row (y*)"
        ystar = ystar_window(b0row, ctx.mask_id, ctx.eos_id, ctx.device)
    prec = R8_PRECISION.get(info.name, ctx.precision)
    ctx.set_precision(prec)
    base["precision"] = prec
    try:
        if info.kind in ("b0", "decode", "t_hq", "t_clf"):
            timing = info.name.startswith("t_")
            rule = info.rule
            policy = None
            if info.kind == "t_hq":
                ch = ctx.choice("hq_choice.json")["sets"][src.set_name]["choice"]
                cfg = ch[str(1 - src.half(i))]  # chosen on the other half
                rule = "b0" if cfg == "b0" else cfg[2:]
                base["hq_config"] = cfg
            elif info.kind == "t_clf":
                cc = ctx.choice("clf_choice.json")["sets"][src.set_name]
                which = cc["choice"][str(1 - src.half(i))]
                base["clf_choice"] = {"round": cc["round"], "which": which}
                if which == "b0":
                    rule = "b0"
                else:
                    w, path = ctx.weights(int(cc["round"]), 1 - src.half(i))
                    policy = P.ClassifierPolicy(TC.make_score_fn(w, ctx.vocab_class), getattr(w, f"theta_{which}"))
            policy = policy or make_rule(rule)
            res, pol, arrays = _run_decode(ctx, prompt, policy, info.mode, log_cfg=_log_cfg(info, timing))
            row = res.to_json()
            row.update(base)
            row.update(_decode_summary(res, ctx, pol))
            if info.kind == "b0":
                ctx.b0_cache[sid] = (row, arrays)
                if int(i) < int(repeats):  # G0(a): same-process repeat (prompt rebuilt, image re-encoded)
                    p2 = src.build(i)
                    r2, _, _ = _run_decode(ctx, p2, make_rule("b0"), "exact", log_cfg=D.LogConfig(projection_dim=0, hidden_sample_steps=0, store_arrays=False))
                    row["repeat"] = {"output_identical": r2.output_ids == res.output_ids,
                                     "trajectory_identical": [(r["commit"], r["commit_conf"]) for r in r2.records]
                                     == [(r["commit"], r["commit_conf"]) for r in res.records], "nfe": r2.nfe}
                if os.path.exists(SMOKE_JSON) and src.set_name == "coco_caption" and int(i) == 0:  # G0 anchor (PREREG 12.1)
                    with open(SMOKE_JSON) as f:
                        sm = json.load(f)["plain_rep0"]["tokens"]
                    cut = sm[: sm.index(ctx.eos_id)] if ctx.eos_id in sm else sm
                    row["smoke_plain_loop_equal"] = cut == res.output_ids  # D16 / S7: equal under fp16 autocast
            return row, (None if timing else arrays)
        if info.kind == "o1":
            res, pol, arrays = _run_decode(ctx, prompt, OR.O1Policy(ystar, ctx.mask_id, ctx.eos_id), "exact", log_cfg=_log_cfg(info))
            row = res.to_json()
            row.update(base)
            row.update(_decode_summary(res, ctx, pol))
            row["equals_ystar"] = res.output_ids == b0row["output_ids"]
            if replay:  # G0(b)
                rep = D.replay(ctx.model, prompt, res.records, ctx.L, tokens="written", mode="exact",
                               stop_sequences=ctx.stop_sequences, log=D.LogConfig(projection_dim=0, hidden_sample_steps=0, store_arrays=False))
                row["replay"] = {"output_equal": rep.output_ids == res.output_ids, "equal_ystar": rep.output_ids == b0row["output_ids"],
                                 "mismatches": int(rep.policy.get("mismatches", -1)), "nfe": rep.nfe,
                                 "ran_out": bool(rep.policy.get("ran_out")), "steps_used": int(rep.policy.get("steps_used", -1))}
            ctx.o1_cache[sid] = row
            return row, arrays
        fwd = OR.window_forward(ctx.model, prompt)
        forb = list(getattr(ctx.model, "forbidden_ids", ()))
        t0 = time.perf_counter()
        if info.kind == "o1plus":
            r = OR.run_o1plus(fwd, ystar, ctx.L, ctx.mask_id, ctx.eos_id, beam=3, forbidden_ids=forb, hidden_proj=ctx.proj_t)
            if ctx.sync:
                ctx.sync()
            row = dict(base, sample_id=sid, mode="exact", nfe=int(r.nfe), nfe_greedy=r.nfe_greedy, forwards_total=int(r.forwards_total),
                       beam_sizes=list(r.beam_sizes), winner_kind=r.winner_kind, winner_greedy=bool(r.winner_greedy),
                       meta=dict(prompt.meta), wall_s=time.perf_counter() - t0)
            row.update(_trace_row(r.trace, ctx))
            supp = OR.support(ystar, ctx.mask_id, ctx.eos_id)
            row["equals_ystar"] = bool((r.trace.tokens[supp] == ystar[supp]).all())
            o1 = ctx.o1(sid)
            row["o1_nfe"] = None if o1 is None else int(o1["nfe"])
            return row, r.trace.to_npz()
        if info.kind == "o4":
            variant, timing = info.rule
            r = OR.run_o4(fwd, ystar, ctx.L, ctx.mask_id, ctx.eos_id, variant=variant, c=8, timing=timing, forbidden_ids=forb)
            o1 = ctx.o1(sid)
            row = dict(base, sample_id=sid, mode="exact", nfe=int(r.nfe), converged=bool(r.converged), remask_events=int(r.remask_events),
                       forced_commits=int(r.forced_commits),
                       cap=int(r.cap), variant=variant, timing=timing, safe_sizes=r.safe_sizes, wrong_sizes=r.wrong_sizes,
                       forwards=int(r.forwards), cycle_at=r.cycle_at, cycle_start=r.cycle_start, cycle_period=r.cycle_period,
                       n_commit_steps=[int(s.n_commit) for s in r.steps], meta=dict(prompt.meta), L=ctx.L,
                       o1_nfe=None if o1 is None else int(o1["nfe"]),
                       context_value=None if o1 is None else OR.context_value(r, _o1_adapter(o1)), wall_s=time.perf_counter() - t0)
            return row, None
        if info.kind == "census":
            if b0arr is None:
                return None, "no B0 npz (census needs the B0 trajectory)"
            b0tr = trace_from_decode_log(b0row, b0arr, ctx.mask_id, ctx.eos_id, ctx.device)
            st0 = OR.make_state(fwd, b0tr.steps[0].x.clone(), 0, ctx.mask_id, ctx.eos_id, forbidden_ids=forb)
            e0 = b0tr.steps[0].eligible
            check = bool((st0.x0[e0] == b0tr.steps[0].x0[e0]).all())
            if not check:  # the logged trajectory is not reproduced: recompute B0 in the oracle loop
                b0tr = OR.decode_window(fwd, OR.SequentialB0(), ctx.L, ctx.mask_id, ctx.eos_id, forbidden_ids=forb)
            cen = CEN.run_census_prompt(fwd, b0tr, ystar, ctx.mask_id, ctx.eos_id, seed=int(i), forbidden_ids=forb)
            for run in cen["runs"].values():
                if "output_ids" in run:
                    ids = run["output_ids"]
                    run["output_text"] = src.decode_text(ids)
                    run["window_full"] = not bool(run.get("eos_committed"))
                    run.pop("tokens", None)
            row = dict(base, sample_id=sid, mode="exact", nfe=int(b0tr.nfe), census=cen, b0_trace_check=check, meta=dict(prompt.meta),
                       L=ctx.L, wall_s=time.perf_counter() - t0)
            return row, None
        if info.kind == "clf":
            round_, which = info.rule
            h = src.half(i) if round_ == 0 else 1 - src.half(i)
            w, path = ctx.weights(round_, h)
            if ctx.vocab_class is None:
                raise SystemExit("classifier arms need the token classes (runs/vocab_class.npz)")
            theta = {"0": w.theta_0, "a": w.theta_a, "b": w.theta_b}[which]
            pol0 = P.ClassifierPolicy(TC.make_score_fn(w, ctx.vocab_class), float(theta), fallback="conf", label=info.name)
            res, pol, arrays = _run_decode(ctx, prompt, pol0, "exact", ystar=ystar, log_cfg=_log_cfg(info))
            row = res.to_json()
            row.update(base)
            row.update(_decode_summary(res, ctx, pol))
            row["clf"] = {"round": round_, "which": which, "train_half": h, "theta": float(theta), "weights": path, "kind": w.kind}
            return row, arrays
        raise ValueError(info.kind)
    finally:
        ctx.set_precision(ctx.precision)


# --------------------------------------------------------------------------- the stage loop
def run_stage(ctx: RunContext, stage: str, arms: List[str], n: Optional[int] = None, start: int = 0, shard=(0, 1),
              repeats: int = N_DEFAULT["repeats"], replay: bool = True, dry_run: bool = False, max_prompts: Optional[int] = None,
              fail_after: Optional[int] = None) -> Dict[str, Any]:
    """Run ``arms`` of ``stage`` on the shard's prompts, skipping (set, arm, sample_id) already logged.
    ``fail_after`` (tests) raises after that many rows to simulate a crash."""
    src = ctx.src
    infos = [arm_info(a) for a in arms]
    for info in infos:
        if info.long_only and src.set_name not in LONG_SETS + EXTRA_SETS:
            raise SystemExit(f"arm {info.name} runs on the long sets only ({', '.join(LONG_SETS)})")
    todo: Dict[str, List[int]] = {}
    for info in infos:
        idx = select_prompts(src, info.name, n if n is not None else default_n(info.name, stage), start)
        idx = [i for k, i in enumerate(idx) if in_shard(k, shard)]
        done = done_ids(ctx.runs, src.set_name, info.name)
        todo[info.name] = [i for i in idx if src.sample_id(i) not in done]
    summary = {"stage": stage, "set": src.set_name, "shard": list(shard), "arms": {a: {"todo": len(t)} for a, t in todo.items()},
               "written": 0, "skipped": []}
    log(f"{stage} {src.set_name} shard {shard[0]}/{shard[1]}: " + ", ".join(f"{a} {len(t)}" for a, t in todo.items()))
    if dry_run:
        return summary
    order = sorted(set(i for t in todo.values() for i in t))
    if max_prompts is not None:
        order = order[: int(max_prompts)]
    paths = {info.name: shard_path(ctx.runs, src.set_name, info.name, shard) for info in infos}
    locks = [ShardLock(p) for p in paths.values()]
    for lk in locks:
        lk.__enter__()
    try:
        for p in paths.values():
            repair_jsonl(p)
        for i in order:
            t0 = time.perf_counter()
            prompt = src.build(i)
            prompt_s = time.perf_counter() - t0
            for info in infos:
                if i not in todo[info.name]:
                    continue
                row, arrays = run_arm(ctx, info, prompt, i, stage, shard, prompt_s, repeats=repeats, replay=replay)
                if row is None:
                    summary["skipped"].append({"arm": info.name, "index": i, "reason": arrays})
                    log(f"skip {info.name} index {i}: {arrays}")
                    continue
                append_row(paths[info.name], row, arrays)
                summary["written"] += 1
                log(f"{info.name} index {i} sid {row['sample_id']}: nfe {row.get('nfe')} n_tokens {row.get('n_tokens')} "
                    f"wall {row.get('wall_s', 0):.1f}s")
                if fail_after is not None and summary["written"] >= fail_after:
                    raise RuntimeError("simulated crash (fail_after)")
    finally:
        for lk in locks:
            lk.__exit__(None, None, None)
    return summary


# --------------------------------------------------------------------------- CLI
def _vocab_class(llm, runs: str) -> np.ndarray:
    """runs/vocab_class.npz (token classes of the classifier features), built from the tokenizer when missing.
    Written to a per-process temporary file and moved into place with os.replace, so a process that starts while
    another one writes never reads a partial file (stage launchers start 3 processes at once; review defect 8)."""
    path = os.path.join(runs, "vocab_class.npz")
    if os.path.exists(path):
        with np.load(path) as z:
            return np.asarray(z["vocab_class"], dtype=np.int8)
    vc = F.vocab_classes(llm.tokenizer, llm.eot_id, vocab_size=llm.vocab_size, mask_id=llm.mask_id)
    os.makedirs(runs, exist_ok=True)
    tmp = os.path.join(runs, f".vocab_class.{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, vocab_class=vc)
    os.replace(tmp, path)
    return vc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="dVLM kill-test GPU stages (PREREG_draft.md section 9)")
    ap.add_argument("--stage", required=True, choices=STAGES)
    ap.add_argument("--set", required=True, choices=SETS_ALL + EXTRA_SETS)
    ap.add_argument("--arm", action="append", default=None, help="arm(s) (default: the stage's arms); a bare rule id "
                    "with --mode becomes c_<rule> (cached) or x_<rule> (exact)")
    ap.add_argument("--config", action="append", default=None, help="alias of --arm")
    ap.add_argument("--mode", choices=("exact", "cached"), default=None)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--gpu", type=int, default=None, help="physical GPU index (CUDA_VISIBLE_DEVICES is set to it)")
    ap.add_argument("--n", type=int, default=None, help="prompts per arm (default: PREREG section 9 / 4.6 / 5.3)")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--round", type=int, default=1, help="DAgger round for --stage clf (0 = state collection)")
    ap.add_argument("--repeats", type=int, default=N_DEFAULT["repeats"], help="G0(a) same-process B0 repeats")
    ap.add_argument("--no-replay", action="store_true", help="skip the O1 replay (G0(b))")
    ap.add_argument("--precision", choices=("bfloat16", "float16"), default="float16",
                    help="autocast dtype (default fp16 = the released loops' numerics, IMPLEMENTATION_NOTES S7 / D6)")
    ap.add_argument("--runs-dir", default=RUNS)
    ap.add_argument("--report-dir", default=REPORT)
    ap.add_argument("--max-gpu-mem-mb", type=float, default=MAX_IDLE_MEM_MB)
    ap.add_argument("--load-max-frac", type=float, default=0.75)
    ap.add_argument("--load-wait-s", type=float, default=21600, help="max wait for the load guard before giving up (exit 2)")
    ap.add_argument("--max-prompts", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true", help="print the plan (no model, no GPU)")
    args = ap.parse_args(argv)

    shard = parse_shard(args.shard)
    runs = os.path.join(args.runs_dir, "smoke") if args.stage == "smoke" else args.runs_dir
    arms = (args.arm or []) + (args.config or [])
    if args.mode:
        arms = [apply_mode(a, args.mode) for a in arms]
    if not arms:
        arms = stage_arms(args.stage, args.set, args.round, args.report_dir)
    if any(a in R8_PRECISION for a in arms):
        runs = args.runs_dir  # R8 readout lives with the main logs
    for a in arms:
        arm_info(a)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    if args.dry_run:
        src = RealSource(None, args.set)
        ctx = SimpleNamespace(src=src, runs=runs)
        for a in arms:
            info = arm_info(a)
            idx = [i for k, i in enumerate(select_prompts(src, a, args.n if args.n is not None else default_n(a, args.stage), args.start)) if in_shard(k, shard)]
            done = done_ids(runs, args.set, a)
            log(f"dry-run {args.stage} {args.set} {a} ({info.mode}): {len(idx)} prompts in shard, {sum(src.sample_id(i) not in done for i in idx)} to do")
        del ctx
        return 0
    if args.gpu is None:
        log("--gpu is required (physical index; GPUs 0-3 are refused)")
        return 2
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd not in (None, "", str(args.gpu)):
        log(f"CUDA_VISIBLE_DEVICES={cvd} differs from --gpu {args.gpu}")
        return 2
    ok, why = check_gpu(args.gpu, args.max_gpu_mem_mb)
    log(why)
    if not ok:
        return 2
    if not wait_for_load(args.load_max_frac, args.load_wait_s):
        return 2
    # nvidia-smi (the guard) numbers GPUs in PCI bus order; make CUDA use the same order, so the index checked is
    # the device used (homogeneous A6000s today; review nit 14). Set before the first CUDA call (the model load).
    if os.environ.get("CUDA_DEVICE_ORDER", "PCI_BUS_ID") != "PCI_BUS_ID":
        log(f"CUDA_DEVICE_ORDER={os.environ['CUDA_DEVICE_ORDER']} overridden to PCI_BUS_ID (the guard's numbering)")
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    ok, why = check_gpu(args.gpu, args.max_gpu_mem_mb)  # re-check right before the model load
    if not ok:
        log(why)
        return 2
    from vispec.dvlm import model as M

    t0 = time.time()
    llm = M.LLaDAV(device="cuda:0", autocast_dtype=args.precision)
    log(f"model loaded in {time.time() - t0:.0f}s (precision {args.precision})")
    src = RealSource(llm, args.set)
    vc = _vocab_class(llm, args.runs_dir)
    ctx = RunContext(llm, src, runs_dir=runs, precision=args.precision, report_dir=args.report_dir,
                     clf_dir=os.path.join(args.runs_dir, "clf"), vocab_class=vc, eos_id=llm.eot_id,
                     stop_sequences=llm.stop_sequences)
    summary = run_stage(ctx, args.stage, arms, n=args.n, start=args.start, shard=shard, repeats=args.repeats,
                        replay=not args.no_replay, max_prompts=args.max_prompts)
    summary["peak_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
    log("summary " + json.dumps(summary)[:2000])
    return 0


if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(main())
