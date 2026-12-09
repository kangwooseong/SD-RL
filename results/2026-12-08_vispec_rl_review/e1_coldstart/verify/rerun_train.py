"""Verifier: rerun the UNMODIFIED vispec.rl.oracle_train.train_one for one (kind, seed) and compare the
per-update log and the best checkpoint with E1's stored runs/<kind>_s<seed>.json. Writes only to verify/."""
import json
import sys
import time
import types
from pathlib import Path

ROOT = Path("/ceph_data/jsh030809/SD-RL")
E1 = ROOT / "results/2026-12-08_vispec_rl_review/e1_coldstart"
sys.path.insert(0, str(ROOT))


def main():
    import torch
    torch.set_num_threads(1)
    from vispec.rl import oracle_train as ot
    kind, seed, updates = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    split = json.loads((ROOT / "results/2026-11-25_oracle_rl/splits.json").read_bytes())["datasets"]
    data = ot.load_episodes(ROOT / "vispec_data/motivation/main", split)
    episodes = [ep for d in data["train"].values() for ep in d]
    val = data["val"]
    args = types.SimpleNamespace(updates=updates, rollout=1024, val_every=10, lr=0.005)
    t0 = time.time()
    best, logs = ot.train_one(episodes, val, kind, seed, args, None)
    stored = json.loads((E1 / f"runs/{kind}_s{seed}.json").read_text())
    n = min(len(logs), len(stored["logs"]))
    cyc_same = all(a["cycles"] == b["cycles"] for a, b in zip(logs[:n], stored["logs"][:n]))
    val_same = all(a.get("validation_vs_fixed20") == b.get("validation_vs_fixed20") for a, b in zip(logs[:n], stored["logs"][:n]))
    best_same = (best["policy"] == stored["best"]["policy"] and best["update"] == stored["best"]["update"]
                 and best["validation_vs_fixed20"] == stored["best"]["validation_vs_fixed20"])
    ck_same = all(stored["checkpoints"][str(e["update"])]["validation_vs_fixed20"] == e["validation_vs_fixed20"]
                  for e in logs[:n] if "validation_vs_fixed20" in e)
    out = {"kind": kind, "seed": seed, "updates": updates, "n_compared": n, "cycles_identical": cyc_same,
           "validation_identical": val_same, "checkpoint_validation_identical": ck_same, "best_identical": best_same,
           "best_update": best["update"], "best_validation": best["validation_vs_fixed20"],
           "stored_best_update": stored["best"]["update"], "stored_best_validation": stored["best"]["validation_vs_fixed20"],
           "train_s": time.time() - t0}
    (E1 / f"verify/rerun_{kind}_s{seed}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
