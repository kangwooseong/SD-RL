"""Process-title rule (AGENTS.md) for vispec/dvlm and tests/dvlm, as tests/drafter_rl/test_t12_proctitle.py:
importing every module of vispec.dvlm in a fresh interpreter neither imports setproctitle nor changes the
process title, and no file under vispec/dvlm or tests/dvlm imports or calls setproctitle outside an
``if __name__ == "__main__":`` guard (static check; the entrypoints run.py, killtest.py, train_clf.py,
report.py and the test scripts set it only inside the guard).

Run from the repository root:
    CUDA_VISIBLE_DEVICES="" vispec_data/dvlm/venv/bin/python tests/dvlm/test_proctitle.py
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import ast  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402

from tests.dvlm import common  # noqa: E402

PKG_DIR = os.path.join(common.REPO_ROOT, "vispec", "dvlm")
TEST_DIR = os.path.join(common.REPO_ROOT, "tests", "dvlm")

CHILD = r"""
import json, os, sys, pkgutil, importlib
def title():
    with open("/proc/self/comm") as f:
        comm = f.read()
    with open("/proc/self/cmdline", "rb") as f:
        cmd = f.read()
    return comm, cmd
before = title()
import vispec.dvlm as pkg
names = sorted(m.name for m in pkgutil.iter_modules(pkg.__path__))
for name in names:
    importlib.import_module("vispec.dvlm." + name)
loaded = "setproctitle" in sys.modules
llava = any(m == "llava" or m.startswith("llava.") for m in sys.modules)
after = title()
import setproctitle
print(json.dumps({"modules": names, "setproctitle_loaded_by_imports": loaded, "llava_loaded_by_imports": llava,
                  "title_before": before[0].strip(), "title_after": after[0].strip(), "cmdline_same": before[1] == after[1],
                  "proctitle": setproctitle.getproctitle()}))
"""


def test_imports_leave_the_title_alone():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=common.REPO_ROOT, HF_HUB_OFFLINE="1")
    res = subprocess.run([sys.executable, "-c", CHILD], cwd=common.REPO_ROOT, env=env, capture_output=True, text=True, timeout=600)
    if res.returncode != 0:
        print(res.stdout)
        print(res.stderr)
        raise AssertionError(f"child interpreter failed with code {res.returncode}")
    info = json.loads(res.stdout.strip().splitlines()[-1])
    assert info["modules"], "no modules found in vispec.dvlm"
    for required in ("decode", "policies", "model"):
        assert required in info["modules"], f"{required} missing from {info['modules']}"
    assert info["setproctitle_loaded_by_imports"] is False, "importing vispec.dvlm.* must not import setproctitle"
    assert info["llava_loaded_by_imports"] is False, "importing vispec.dvlm.* must not import the cloned llava package"
    assert info["title_before"] == info["title_after"], f"process title changed: {info['title_before']!r} -> {info['title_after']!r}"
    assert info["cmdline_same"], "the command line (argv area) changed during the imports"
    assert "JSH" not in info["proctitle"], f"the child's title is already {info['proctitle']!r}"
    print(f"  imported {info['modules']}: setproctitle and llava not loaded, title {info['title_before']!r} unchanged")


def _guarded(node):
    t = node.test
    if not isinstance(t, ast.Compare) or len(t.comparators) != 1:
        return False
    left, right = t.left, t.comparators[0]
    names = {getattr(left, "id", None), getattr(right, "value", None)}
    return "__name__" in names and "__main__" in names


def _offenders(files):
    offenders = []
    for path in files:
        with open(path) as f:
            tree = ast.parse(f.read(), path)
        guarded_nodes = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.If) and _guarded(node):
                for sub in ast.walk(node):
                    guarded_nodes.add(id(sub))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                if any(m.split(".")[0] == "setproctitle" for m in mods) and id(node) not in guarded_nodes:
                    offenders.append(f"{os.path.relpath(path, common.REPO_ROOT)}:{node.lineno}")
            if isinstance(node, ast.Attribute) and node.attr == "setproctitle" and id(node) not in guarded_nodes:
                offenders.append(f"{os.path.relpath(path, common.REPO_ROOT)}:{node.lineno} (call)")
    return offenders


def test_static_guard_package():
    files = sorted(glob.glob(os.path.join(PKG_DIR, "*.py")))
    assert files
    offenders = _offenders(files)
    assert not offenders, f"setproctitle used outside a __main__ guard: {offenders}"
    print(f"  {len(files)} package modules: every setproctitle import / call sits inside a __main__ guard")


def test_static_guard_tests():
    files = sorted(glob.glob(os.path.join(TEST_DIR, "*.py")))
    assert files
    offenders = _offenders(files)
    assert not offenders, f"setproctitle used outside a __main__ guard: {offenders}"
    # every test script (test_*.py) sets the title inside its guard
    missing = []
    for path in files:
        if not os.path.basename(path).startswith("test_"):
            continue
        with open(path) as f:
            src = f.read()
        if 'setproctitle.setproctitle("JSH")' not in src:
            missing.append(os.path.relpath(path, common.REPO_ROOT))
    assert not missing, f"test scripts without the JSH title: {missing}"
    print(f"  {len(files)} test files: guard placement correct, every test script sets the title")


TESTS = [
    ("proctitle.imports_leave_title", test_imports_leave_the_title_alone),
    ("proctitle.static_guard_package", test_static_guard_package),
    ("proctitle.static_guard_tests", test_static_guard_tests),
]

if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(common.run_tests(TESTS, sys.argv[1:]))
