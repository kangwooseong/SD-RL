"""Verifier: re-run e2a_evaluate.main() unchanged (CPU only) with every write redirected into verify/.

Checks that results.json was produced by the current e2a_evaluate.py / e2a_lib.py (the evaluate script was edited
after the logged 14:17 run). Writes verify/rerun_results.json and prints a numeric diff against results.json.
Run with PYTHONDONTWRITEBYTECODE=1 so that importing the experiment's modules writes nothing into its folder.
"""

import json
import sys
from pathlib import Path

E2A = Path("/ceph_data/jsh030809/SD-RL/results/2026-12-08_vispec_rl_review/e2a_switch")
VER = E2A / "verify"


def walk(a, b, path, out):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in set(a) | set(b):
            if k not in a or k not in b:
                out.append((path + "/" + str(k), "missing", k in a, k in b))
            else:
                walk(a[k], b[k], path + "/" + str(k), out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append((path, "len", len(a), len(b)))
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", out)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if abs(a - b) > 1e-9 * max(1.0, abs(a)):
            out.append((path, "value", a, b))
    elif a != b:
        out.append((path, "neq", a, b))


def main():
    sys.path.insert(0, "/ceph_data/jsh030809/SD-RL")
    sys.path.insert(0, str(E2A))
    import e2a_lib as L
    import e2a_evaluate as E
    orig = L.jdump

    def jdump(obj, path):
        orig(obj, VER / ("rerun_" + Path(path).name))
    L.jdump = jdump
    E.make_figures = lambda *a, **k: None
    E.write_table = lambda *a, **k: None
    E.main()
    new = json.load(open(VER / "rerun_results.json"))
    old = json.load(open(E2A / "results.json"))
    diffs = []
    walk(old["per_sigma"], new["per_sigma"], "per_sigma", diffs)
    print(f"differences in per_sigma between results.json and the re-run: {len(diffs)}")
    for d in diffs[:40]:
        print(d)


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
