"""T12: importing every module of vispec.drafter_rl (in a fresh interpreter) neither imports
setproctitle nor changes the process title, and no module imports setproctitle outside an
``if __name__ == "__main__":`` guard (static check).

Run from the repository root (CPU):
    CUDA_VISIBLE_DEVICES="" .venv/bin/python tests/drafter_rl/test_t12_proctitle.py
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import ast  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402

from tests.drafter_rl import common  # noqa: E402

PKG_DIR = os.path.join(common.REPO_ROOT, "vispec", "drafter_rl")

CHILD = r"""
import json, os, sys, pkgutil, importlib
def title():
    with open("/proc/self/comm") as f:
        comm = f.read()
    with open("/proc/self/cmdline", "rb") as f:
        cmd = f.read()
    return comm, cmd
before = title()
import vispec.drafter_rl as pkg
names = sorted(m.name for m in pkgutil.iter_modules(pkg.__path__))
for name in names:
    importlib.import_module("vispec.drafter_rl." + name)
loaded = "setproctitle" in sys.modules
after = title()
import setproctitle
print(json.dumps({"modules": names, "setproctitle_loaded_by_imports": loaded, "title_before": before[0].strip(),
                  "title_after": after[0].strip(), "cmdline_same": before[1] == after[1], "proctitle": setproctitle.getproctitle()}))
"""


def test_imports_leave_the_title_alone():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=common.REPO_ROOT)
    res = subprocess.run([sys.executable, "-c", CHILD], cwd=common.REPO_ROOT, env=env, capture_output=True, text=True, timeout=600)
    if res.returncode != 0:
        print(res.stdout)
        print(res.stderr)
        raise AssertionError(f"child interpreter failed with code {res.returncode}")
    info = json.loads(res.stdout.strip().splitlines()[-1])
    assert info["modules"], "no modules found in vispec.drafter_rl"
    for required in ("drafter_io", "features", "unroll"):
        assert required in info["modules"], f"{required} missing from {info['modules']}"
    assert info["setproctitle_loaded_by_imports"] is False, "importing vispec.drafter_rl.* must not import setproctitle"
    assert info["title_before"] == info["title_after"], f"process title changed: {info['title_before']!r} -> {info['title_after']!r}"
    assert info["cmdline_same"], "the command line (argv area) changed during the imports"
    assert "JSH" not in info["proctitle"], f"the child's title is already {info['proctitle']!r}"
    print(f"  imported {info['modules']}: setproctitle not loaded, title {info['title_before']!r} unchanged")


def _guarded(node):
    """Is this `if` node the __main__ guard?"""
    t = node.test
    if not isinstance(t, ast.Compare) or len(t.comparators) != 1:
        return False
    left, right = t.left, t.comparators[0]
    names = {getattr(left, "id", None), getattr(right, "value", None)}
    return "__name__" in names and "__main__" in names


def test_static_guard():
    files = sorted(glob.glob(os.path.join(PKG_DIR, "*.py")))
    assert files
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
    assert not offenders, f"setproctitle used outside a __main__ guard: {offenders}"
    print(f"  {len(files)} modules: every setproctitle import / call sits inside a __main__ guard")


TESTS = [
    ("T12.imports_leave_title", test_imports_leave_the_title_alone),
    ("T12.static_guard", test_static_guard),
]

if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(common.run_tests(TESTS, sys.argv[1:]))
