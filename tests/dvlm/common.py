"""Shared CPU fixtures for tests/dvlm: environment (no GPU, Hugging Face offline, few threads), the
repository root on sys.path, a temporary directory helper and the PASS/FAIL runner used by every
test script (as tests/drafter_rl/common.py). Importing this module never imports setproctitle and
it is not a test script.

Public API
  REPO_ROOT                 repository root (inserted into sys.path)
  limit_threads(n=1)        torch.set_num_threads(n); tiny matrices are faster single-threaded
  tmp_dir()                 tempfile.TemporaryDirectory (under $DVLM_TMP when set)
  run_tests(tests, argv)    tests = [(name, fn)] or a module namespace (every test_* callable, sorted by
                            name); prints "PASS <name>" / "FAIL <name>" lines and a summary; returns the
                            exit code (1 if any test failed)
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ.setdefault(_var, "1")
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "4")

import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

import torch  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def limit_threads(n=1):
    torch.set_num_threads(int(n))


def tmp_dir():
    return tempfile.TemporaryDirectory(dir=os.environ.get("DVLM_TMP") or None)


def run_tests(tests, argv=None) -> int:
    if isinstance(tests, dict):
        tests = sorted((name, fn) for name, fn in tests.items() if name.startswith("test_") and callable(fn))
    argv = list(argv or [])
    if argv:
        tests = [(name, fn) for name, fn in tests if any(a in name for a in argv)]
    failed = []
    t_all = time.time()
    for name, fn in tests:
        t0 = time.time()
        print(f"[ RUN  ] {name}", flush=True)
        try:
            fn()
        except Exception:
            traceback.print_exc()
            failed.append(name)
            print(f"FAIL {name} ({time.time() - t0:.1f}s)", flush=True)
        else:
            print(f"PASS {name} ({time.time() - t0:.1f}s)", flush=True)
    print(
        f"{len(tests) - len(failed)} passed, {len(failed)} failed in {time.time() - t_all:.1f}s "
        f"(torch {torch.__version__}, {torch.get_num_threads()} thread(s), CUDA initialised: {torch.cuda.is_initialized()})",
        flush=True,
    )
    if failed:
        print("FAILED: " + ", ".join(failed), flush=True)
    return 1 if failed else 0
