"""CPU smoke of vispec.drafter_rl.train on the tiny model: S2, S4 and R2 (and optionally S4d / R2d) for a
few steps each on synthetic Train / V / probe data (tests.drafter_rl.common_train.make_tiny_dataset),
through the command line (`python -m vispec.drafter_rl.train`, process title JSH), with the V replay
and probe hooks exercised (V at the last step, probe at steps 0 and the last step). Prints one line
per arm with the loss sequence, seconds per step, V tau / V-score and the probe summary, and exits
non-zero when a run fails or its outputs are missing.

Run from the repository root (CPU, a few minutes):
    CUDA_VISIBLE_DEVICES="" .venv/bin/python tests/drafter_rl/smoke_train_tiny.py [--steps 4] [--arms S2,S4,R2] [--keep DIR]
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402

from tests.drafter_rl import common, common_train as ct  # noqa: E402

LAMBDA = {"S4": 0.5, "R2": 0.5, "S4d": 0.5, "R2d": 0.5}


def run_arm(arm, data, ckpt, base, out_root, steps, accum, extra=()):
    out = os.path.join(out_root, arm)
    cmd = [sys.executable, "-m", "vispec.drafter_rl.train", "--arm", arm, "--lr", "1e-3", "--beta", "0.5", "--seed", "0", "--device", "cpu", "--out", out,
           "--checkpoint", ckpt, "--base-model-path", base, "--features", data["train_features"], "--manifest", data["train_manifest"],
           "--v-features", data["v_features"], "--v-manifest", data["v_manifest"], "--probe-manifest", data["probe_manifest"],
           "--steps", str(steps), "--warmup", "1", "--accum", str(accum), "--v-steps", str(steps), "--probe-steps", f"0,{steps}", "--save-steps", str(steps),
           "--v-dmax", "3", "--v-max-new-tokens", "64", "--eos-id", str(data["eos_id"]), "--eval-dtype", "float32", "--probe-trees", "4", "--log-every", "1",
           "--ratio-every", "2", "--entry-chunk", "64", "--K", "4", "--n-cuts", "8", "--max-roots", "16", "--no-resume"] + list(extra)
    if arm in LAMBDA:
        cmd += ["--lam", str(LAMBDA[arm])]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=common.REPO_ROOT)
    t0 = time.time()
    res = subprocess.run(cmd, cwd=common.REPO_ROOT, env=env, capture_output=True, text=True, timeout=3600)
    wall = time.time() - t0
    if res.returncode != 0:
        print(res.stdout[-4000:])
        print(res.stderr[-4000:])
        raise RuntimeError(f"{arm}: train.py exited with {res.returncode}")
    rows = [json.loads(l) for l in open(os.path.join(out, "train_log.jsonl")) if l.strip()]
    with open(os.path.join(out, "summary.json")) as f:
        summary = json.load(f)
    v = json.load(open(os.path.join(out, "v", f"step_{steps}.json")))
    probe0 = json.load(open(os.path.join(out, "probe", "step_0.json")))["summary"]
    probeN = json.load(open(os.path.join(out, "probe", f"step_{steps}.json")))["summary"]
    assert len(rows) == steps, f"{arm}: {len(rows)} log rows, expected {steps}"
    assert os.path.isfile(os.path.join(out, "ckpt", f"step_{steps}", "model.safetensors"))
    assert os.path.isfile(os.path.join(out, "ckpt", "last", "train_state.pt"))
    assert summary["final_fingerprint"] != summary["init_fingerprint"], f"{arm}: the weights did not change"
    assert all(r["finite"] for r in rows)
    ratio = [r["ratio"]["term_over_s2"] for r in rows if "ratio" in r]
    tau_txt = ", ".join("%s: %.3f" % (t, x["tau"]) for t, x in v["tau"]["3x30"].items())
    line = (f"{arm}: losses {[round(r['loss'], 4) for r in rows]} | L_S2 {[round(r['l_s2'], 4) for r in rows]} | "
            f"{summary['seconds_per_step']:.2f} s/step (wall {wall:.0f}s incl. hooks), data wait share {summary['data_wait_share']:.3f} | "
            f"V tau 3x30 {{{tau_txt}}} V-score {v['v_score']['3x30']} | "
            f"probe step 0 -> {steps}: A_det {probe0['A_det']:.3f} -> {probeN['A_det']:.3f}, J_beta {probe0['J_beta']:.3f} -> {probeN['J_beta']:.3f}, "
            f"A_tilde {probe0['A_tilde']:.3f} -> {probeN['A_tilde']:.3f}")
    if arm != "S2":
        line += f" | term {[round(r.get('term', float('nan')), 4) for r in rows]} ratio {[None if x is None else round(x, 3) for x in ratio]}"
    if arm.startswith("R2"):
        line += f" adv_share {[r.get('advantage_share') for r in rows]} expl_cost {[None if r.get('exploration_cost') is None else round(r['exploration_cost'], 3) for r in rows]}"
    print(line, flush=True)
    return summary


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--accum", type=int, default=6)
    p.add_argument("--arms", default="S2,S4,R2")
    p.add_argument("--keep", default=None, help="directory to keep the runs in (default: a temporary directory)")
    p.add_argument("--extra", default="", help="extra train.py arguments, e.g. '--compute-dtype bfloat16' (CPU bf16 autocast smoke)")
    args = p.parse_args(argv)
    extra = tuple(args.extra.split()) if args.extra else ()
    ctx = common.tmp_dir() if args.keep is None else None
    root = args.keep if args.keep is not None else ctx.name
    os.makedirs(root, exist_ok=True)
    try:
        data = ct.make_tiny_dataset(os.path.join(root, "data"), n_train=8, n_v=4, n_probe=2)
        ckpt, base = ct.make_tiny_checkpoint(root)
        failed = []
        for arm in args.arms.split(","):
            try:
                run_arm(arm, data, ckpt, base, os.path.join(root, "runs"), args.steps, args.accum, extra)
                print(f"PASS smoke.{arm}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"FAIL smoke.{arm}: {e}", flush=True)
                failed.append(arm)
        return 1 if failed else 0
    finally:
        if ctx is not None:
            ctx.cleanup()


if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(main())
