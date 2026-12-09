"""T11-LR0 (PREREG v3 section 12.2): on the tiny model, (1) an optimizer step at LR = 0 with the S2, S4 and
R2 losses leaves every weight bitwise unchanged (the full train.py step: unroll, tree term, backward,
clipping, AdamW update, save); (2) a run stopped after 2 of 4 steps and resumed from ckpt/last reproduces
the loss sequence of the uninterrupted run exactly (data order, roots, tree noise, optimizer state);
(3) the divergence rescue: a V-score below 0.95 (stub hook) restarts the run once at half the peak LR
from the initial checkpoint, and the restarted run completes.

Run from the repository root (CPU, about a minute):
    CUDA_VISIBLE_DEVICES="" .venv/bin/python tests/drafter_rl/test_t11_lr0.py
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import json  # noqa: E402

import torch  # noqa: E402

from tests.drafter_rl import common, common_train as ct  # noqa: E402
from vispec.drafter_rl import drafter_io, train  # noqa: E402

_FIX = {}


def _fixtures():
    if not _FIX:
        ctx = common.tmp_dir()
        _FIX["ctx"] = ctx
        root = ctx.name
        _FIX["data"] = ct.make_tiny_dataset(os.path.join(root, "data"), n_train=6, n_v=2, n_probe=1)
        _FIX["ckpt"], _FIX["base"] = ct.make_tiny_checkpoint(root)
        _FIX["root"] = root
        _FIX["n"] = 0
    return _FIX


def _args(arm, out, lr, steps, extra=()):
    f = _fixtures()
    d = f["data"]
    argv = ["--arm", arm, "--lr", str(lr), "--beta", "0.5", "--seed", "0", "--device", "cpu", "--out", out, "--checkpoint", f["ckpt"], "--base-model-path", f["base"],
            "--features", d["train_features"], "--manifest", d["train_manifest"], "--steps", str(steps), "--warmup", "1", "--accum", "2", "--v-steps", "",
            "--probe-steps", "", "--save-steps", str(steps), "--log-every", "1", "--ratio-every", "2", "--K", "4", "--n-cuts", "8", "--max-roots", "16",
            "--eos-id", str(d["eos_id"]), "--eval-dtype", "float32"] + list(extra)
    if arm != "S2":
        argv += ["--lam", "0.5"]
    return train.finalize_args(train.build_parser().parse_args(argv))


class _Quiet(train.Hooks):
    pass


class _LowScoreOnce(train.Hooks):
    """Reports a V-score of 0.5 at the first attempt (triggers the rescue), 1.0 afterwards."""

    def __init__(self):
        self.calls = []

    def v_replay(self, trainer, step):
        attempt = trainer.state["attempt"]
        self.calls.append((attempt, step))
        return {"v_score": {"3x30": 0.5 if attempt == 1 else 1.0}}


def _new_out(name):
    f = _fixtures()
    f["n"] += 1
    return os.path.join(f["root"], "runs", f"{name}_{f['n']}")


def _losses(out):
    return [json.loads(l)["loss"] for l in open(os.path.join(out, "train_log.jsonl")) if l.strip()]


def test_lr0_bitwise():
    f = _fixtures()
    init = drafter_io.read_state_dict(os.path.join(f["ckpt"], "model.safetensors"))
    for arm in ("S2", "S4", "R2"):
        out = _new_out(f"lr0_{arm}")
        tr = train.Trainer(_args(arm, out, 0.0, 2), hooks=_Quiet(), log=lambda m: None)
        tr.run()
        sd = {k: v.detach().cpu() for k, v in tr.model.state_dict().items()}
        changed = [k for k in init if not torch.equal(sd[k], init[k])]
        assert not changed, f"{arm}: LR = 0 changed {changed}"
        assert drafter_io.fingerprint(tr.model) == drafter_io.fingerprint(init)
        rows = [json.loads(l) for l in open(os.path.join(out, "train_log.jsonl")) if l.strip()]
        assert len(rows) == 2 and all(r["finite"] for r in rows) and all(r["grad_norm"] > 0 for r in rows), rows
        if arm != "S2":
            assert all("term" in r for r in rows) and rows[0]["ratio"]["term_over_s2"] is not None
        ck = drafter_io.checkpoint_fingerprint(os.path.join(out, "ckpt", "step_2"))
        assert ck == drafter_io.fingerprint(init), "the saved checkpoint must equal the initial one"
        print(f"  {arm}: 2 steps at LR = 0: 17 tensors bitwise equal to the initial checkpoint (grad norms {[round(r['grad_norm'], 3) for r in rows]}, "
              f"losses {[round(r['loss'], 4) for r in rows]}{', ratio ' + str(round(rows[0]['ratio']['term_over_s2'], 3)) if arm != 'S2' else ''})")


def test_resume_reproduces_losses():
    for arm in ("S2", "R2"):
        out_a = _new_out(f"full_{arm}")
        tr = train.Trainer(_args(arm, out_a, 1e-3, 4), hooks=_Quiet(), log=lambda m: None)
        tr.run()
        full = _losses(out_a)
        out_b = _new_out(f"split_{arm}")
        tr = train.Trainer(_args(arm, out_b, 1e-3, 4, extra=["--stop-at-step", "2"]), hooks=_Quiet(), log=lambda m: None)
        res = tr.run()
        assert res == {"stopped_at": 2} and len(_losses(out_b)) == 2
        assert os.path.isfile(os.path.join(out_b, "ckpt", "last", "train_state.pt"))
        tr2 = train.Trainer(_args(arm, out_b, 1e-3, 4), hooks=_Quiet(), log=lambda m: None)
        assert tr2.state["step"] == 2 and tr2.state["micro"] == 4, tr2.state
        tr2.run()
        split = _losses(out_b)
        assert len(full) == 4 and len(split) == 4, (full, split)
        diff = max(abs(a - b) for a, b in zip(full, split))
        assert diff == 0.0, f"{arm}: resumed losses differ: {full} vs {split} (max |diff| {diff:.3e})"
        fa = drafter_io.checkpoint_fingerprint(os.path.join(out_a, "ckpt", "final"))
        fb = drafter_io.checkpoint_fingerprint(os.path.join(out_b, "ckpt", "final"))
        assert fa == fb, f"{arm}: final weights differ after the resume"
        print(f"  {arm}: losses {[round(x, 5) for x in full]} reproduced exactly after a stop at step 2 and a resume; final fingerprints equal")


def test_rescue_on_low_vscore():
    out = _new_out("rescue_S2")
    hooks = _LowScoreOnce()
    tr = train.Trainer(_args("S2", out, 1e-3, 3, extra=["--v-steps", "1"]), hooks=hooks, log=lambda m: None)
    summary = tr.run()
    assert summary["attempt"] == 2 and summary["rescued"] and summary["lr_peak_final"] == 5e-4, summary
    assert hooks.calls == [(1, 1), (2, 1)], hooks.calls
    assert len(summary["rescue_log"]) == 1 and "V-score 0.5000" in summary["rescue_log"][0]["reason"]
    # the first attempt's log is kept aside (its checkpoint directory too, when one had been written before the rescue)
    assert os.path.isfile(os.path.join(out, "attempt1_diverged_train_log.jsonl"))
    assert not os.path.isdir(os.path.join(out, "ckpt")) or os.path.isfile(os.path.join(out, "ckpt", "final", "model.safetensors"))
    rows = [json.loads(l) for l in open(os.path.join(out, "train_log.jsonl")) if l.strip()]
    assert [r["step"] for r in rows] == [1, 2, 3] and all(r["attempt"] == 2 for r in rows), rows
    assert abs(rows[0]["lr"] - 5e-4) < 1e-12, rows[0]["lr"]
    print(f"  rescue: V-score 0.5 at step 1 -> restart at lr_peak {summary['lr_peak_final']:g} (attempt 2), run completed 3 steps; hook calls {hooks.calls}")


TESTS = [
    ("T11.lr0_bitwise", test_lr0_bitwise),
    ("T11.resume_reproduces_losses", test_resume_reproduces_losses),
    ("T11.rescue_on_low_vscore", test_rescue_on_low_vscore),
]

if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    try:
        code = common.run_tests(TESTS, sys.argv[1:])
    finally:
        if "ctx" in _FIX:
            _FIX["ctx"].cleanup()
    sys.exit(code)
