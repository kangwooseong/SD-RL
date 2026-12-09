"""run.py on the CPU tiny stand-in (PREREG_draft.md section 10 test_resume.py): sharded jsonl resume is
idempotent (crash + resume, re-sharding, torn-line repair, one writer per shard), every arm kind runs end to
end (B0 + G0(a) repeat, O1 + replay, O1+, O4, census, classifier with p_ystar logging, timing arms), the
on-device p_ystar equals labels.p_ystar_from_logits, the census's B0 trace rebuilt from the decode log equals
the oracle loop's, and the idle-GPU guard refuses GPUs 0-3 / busy GPUs.

    CUDA_VISIBLE_DEVICES="" vispec_data/dvlm/venv/bin/python tests/dvlm/test_resume.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from tests.dvlm import common  # noqa: E402  (sets CUDA_VISIBLE_DEVICES="" and the thread env)

import json  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from tests.dvlm import tiny  # noqa: E402
from vispec.dvlm import features as F  # noqa: E402
from vispec.dvlm import labels as LB  # noqa: E402
from vispec.dvlm import metrics as MET  # noqa: E402
from vispec.dvlm import oracle as OR  # noqa: E402
from vispec.dvlm import run as R  # noqa: E402
from vispec.dvlm import train_clf as TC  # noqa: E402

L = 16
N = 8


class TinySource:
    """Prompt source of run.py over tests/dvlm/tiny.py (sqa-like metadata so the long-set arms run)."""

    def __init__(self, model, n=N, set_name="sqa"):
        self.prompts = tiny.TinyPrompts(n=n, seed=0, model=model)
        self.set_name, self.L, self.family, self.n = set_name, L, "sqa", n

    def __len__(self):
        return self.n

    def sample_id(self, i):
        return self.prompts.sample_id(i)

    def score_meta(self, i):
        return {"sample_id": self.sample_id(i), "answer": "A", "choices": ["x", "y"], "image_sha256": f"img{i // 2}"}

    def group(self, i):
        return MET.group_key(self.set_name, self.score_meta(i))

    def half(self, i):
        return TC.group_half(self.group(i))

    def build(self, i):
        return self.prompts.prompt(i)

    def decode_text(self, ids):
        return " ".join(str(int(t)) for t in ids)


def _ctx(runs, model=None, **kw):
    model = model or tiny.tiny_model()
    return R.RunContext(model, TinySource(model), runs_dir=runs, eos_id=tiny.EOS_ID, stop_sequences=[[tiny.EOS_ID]], **kw)


def _rows(runs, arm, set_name="sqa"):
    return R.load_arm_rows(runs, set_name, arm)


def _all_lines(runs, arm, set_name="sqa"):
    out = []
    for p in R._jsonl_files(runs, set_name, arm):
        out += R.read_rows(p)
    return out


def test_shard_crash_resume_idempotent():
    with common.tmp_dir() as d:
        ref = os.path.join(d, "ref")
        R.run_stage(_ctx(ref), "b0", ["b0"], n=N, shard=(0, 1), repeats=2)
        want = _rows(ref, "b0")
        assert len(want) == N
        runs = os.path.join(d, "runs")
        try:
            R.run_stage(_ctx(runs), "b0", ["b0"], n=N, shard=(0, 2), repeats=2, fail_after=2)
            raise AssertionError("the simulated crash did not happen")
        except RuntimeError:
            pass
        assert len(_rows(runs, "b0")) == 2
        s = R.run_stage(_ctx(runs), "b0", ["b0"], n=N, shard=(0, 2), repeats=2)
        assert s["written"] == N // 2 - 2, s
        R.run_stage(_ctx(runs), "b0", ["b0"], n=N, shard=(1, 2), repeats=2)
        again = [R.run_stage(_ctx(runs), "b0", ["b0"], n=N, shard=sh, repeats=2)["written"] for sh in ((0, 2), (1, 2), (0, 1), (2, 3))]
        assert again == [0, 0, 0, 0], again  # idempotent, also under a different sharding
        got = _rows(runs, "b0")
        lines = _all_lines(runs, "b0")
        assert len(lines) == N and set(got) == set(want), (len(lines), sorted(got))
        for sid, r in want.items():
            g = got[sid]
            strip = lambda recs: [{k: v for k, v in x.items() if k != "forward_ms"} for x in recs]  # noqa: E731
            assert g["output_ids"] == r["output_ids"] and g["nfe"] == r["nfe"] and strip(g["steps"]) == strip(r["steps"]), sid
            assert os.path.exists(g["npz"])
        reps = [r for r in got.values() if "repeat" in r]
        assert len(reps) == 2 and all(r["repeat"]["output_identical"] and r["repeat"]["trajectory_identical"] for r in reps)
        for r in got.values():  # summary fields of the CPU contract
            assert r["n_tokens"] == r["n_output"] + int(r["found_stop"]) and r["half"] in (0, 1) and r["group"].startswith("image_sha256:")


def test_torn_line_repair_and_lock():
    with common.tmp_dir() as d:
        runs = os.path.join(d, "runs")
        R.run_stage(_ctx(runs), "b0", ["b0"], n=3, shard=(0, 1), repeats=0)
        path = R.shard_path(runs, "sqa", "b0", (0, 1))
        with open(path, "a") as f:
            f.write('{"sample_id": "tiny-003", "nfe": 1')  # torn write (no newline, unparsable)
        s = R.run_stage(_ctx(runs), "b0", ["b0"], n=5, shard=(0, 1), repeats=0)
        assert s["written"] == 2, s
        assert os.path.exists(path + ".corrupt")
        lines = R.read_rows(path)
        assert len(lines) == 5 and len({r["sample_id"] for r in lines}) == 5
        with R.ShardLock(path):
            try:
                with R.ShardLock(path):
                    raise AssertionError("second writer acquired the lock")
            except SystemExit:
                pass


def test_p_ystar_torch_equals_labels():
    g = torch.Generator().manual_seed(0)
    for _ in range(20):
        logits = torch.randn(12, 64, generator=g) * 4
        logits[:, 63] = -float("inf")
        mask = torch.rand(12, generator=g) < 0.6
        ystar = torch.randint(0, 63, (12,), generator=g)
        ystar[torch.rand(12, generator=g) < 0.2] = 63
        a = R.p_ystar_torch(logits, ystar, mask, 63).numpy()
        b = LB.p_ystar_from_logits(logits.numpy(), ystar.numpy(), mask.numpy(), mask_id=63)
        assert np.array_equal(np.isnan(a), np.isnan(b))
        ok = ~np.isnan(a)
        assert np.allclose(a[ok], b[ok], rtol=1e-10, atol=1e-12)


def test_trace_from_decode_log_equals_oracle_loop():
    with common.tmp_dir() as d:
        runs = os.path.join(d, "runs")
        model = tiny.tiny_model()
        ctx = _ctx(runs, model)
        R.run_stage(ctx, "b0", ["b0"], n=4, shard=(0, 1), repeats=0)
        for sid, row in _rows(runs, "b0").items():
            with np.load(row["npz"]) as z:
                arr = {k: z[k] for k in z.files}
            tr = R.trace_from_decode_log(row, arr, model.mask_id, tiny.EOS_ID)
            i = int(row["index"])
            fwd = OR.window_forward(model, ctx.src.build(i))
            ref = OR.decode_window(fwd, OR.SequentialB0(), L, model.mask_id, tiny.EOS_ID, forbidden_ids=model.forbidden_ids)
            assert tr.nfe == ref.nfe and torch.equal(tr.tokens, ref.tokens), sid
            for a, b in zip(tr.steps, ref.steps):
                for k in ("x", "masked", "eligible", "commit"):
                    assert torch.equal(getattr(a, k), getattr(b, k)), (sid, k)
                assert torch.equal(a.x0[a.eligible], b.x0[b.eligible])


def test_oracle_arms_run_end_to_end():
    with common.tmp_dir() as d:
        runs = os.path.join(d, "runs")
        model = tiny.tiny_model()
        R.run_stage(_ctx(runs, model), "b0", ["b0"], n=6, shard=(0, 1), repeats=0)
        R.run_stage(_ctx(runs, model), "o1", ["o1"], n=6, shard=(0, 1))
        arms = ["o1plus", "o4_all_same", "o4_all_after", "o4_c_after", "census"]
        R.run_stage(_ctx(runs, model), "o1plus", arms, n=6, shard=(0, 1))
        o1, b0 = _rows(runs, "o1"), _rows(runs, "b0")
        assert len(o1) == 6
        for sid, r in o1.items():
            assert r["equals_ystar"] and r["replay"]["output_equal"] and r["replay"]["equal_ystar"], sid
            assert r["replay"]["mismatches"] == 0 and r["nfe"] <= b0[sid]["nfe"]
        for sid, r in _rows(runs, "o1plus").items():
            assert r["equals_ystar"] and r["nfe"] <= r["o1_nfe"] and r["output_ids"] == b0[sid]["output_ids"], sid
            assert os.path.exists(r["npz"])
        for arm in arms[1:4]:
            rows = _rows(runs, arm)
            assert len(rows) == 6 and all(isinstance(r["converged"], bool) and r["context_value"] is not None for r in rows.values())
        cen = _rows(runs, "census")
        assert len(cen) == 6 and all(r["b0_trace_check"] for r in cen.values())
        assert any("positions_differing" in run for r in cen.values() for run in r["census"]["runs"].values())
        # O1 / O1+ trajectories are readable by the analysis modules (both npz layouts)
        for arm in ("o1", "o1plus"):
            path = R._jsonl_files(runs, "sqa", arm)[0]
            assert len(F.run_trajectories(path, mask_id=model.mask_id)) == len(_rows(runs, arm))


def test_classifier_and_timing_arms():
    with common.tmp_dir() as d:
        runs = os.path.join(d, "runs")
        model = tiny.tiny_model()
        R.run_stage(_ctx(runs, model), "b0", ["b0"], n=N, shard=(0, 1), repeats=0)
        R.run_stage(_ctx(runs, model), "o1", ["o1"], n=N, shard=(0, 1), replay=False)
        vc = F.vocab_classes(None, tiny.EOS_ID, vocab_size=64, mask_id=model.mask_id)
        path = R._jsonl_files(runs, "sqa", "o1")[0]
        items = [(row, tr, None) for row, tr in F.run_trajectories(path, mask_id=model.mask_id)]
        for h in (0, 1):
            ds = TC.build_dataset(items, vc, label="contraction", mask_id=model.mask_id)
            w = TC.fit("logistic", ds["X"], ds["y"], ds["feature_names"])
            th = TC.select_thetas(w.predict_proba(ds["X"]), ds["step_ids"], TC.oracle_cps_of(ds))
            w.theta, w.theta_0, w.theta_a, w.theta_b = th["theta_0"], th["theta_0"], th["theta_a"], th["theta_b"]
            for k in (0, 1):
                os.makedirs(os.path.join(runs, "clf", "sqa"), exist_ok=True)
                w.save(os.path.join(runs, "clf", "sqa", f"r{k}_h{h}.npz"))
        ctx = _ctx(runs, model, vocab_class=vc)
        R.run_stage(ctx, "clf", ["clf_r0"], n=4, shard=(0, 1))
        R.run_stage(_ctx(runs, model, vocab_class=vc), "clf", ["clf_r1a", "clf_r1b"], n=N, shard=(0, 1))
        r0 = _rows(runs, "clf_r0")
        assert len(r0) == 4 and all(r["clf"]["train_half"] == r["half"] for r in r0.values())
        r1 = _rows(runs, "clf_r1a")
        assert len(r1) == N and all(r["clf"]["train_half"] == 1 - r["half"] for r in r1.values())
        b0 = _rows(runs, "b0")
        dpath = R._jsonl_files(runs, "sqa", "clf_r0")[0]
        for row, tr in F.run_trajectories(dpath, mask_id=model.mask_id):
            assert "p_ystar" in tr
            ys = R.ystar_window(b0[str(row["sample_id"])], model.mask_id, tiny.EOS_ID).numpy()
            y, keep, st = LB.dagger_relabel(tr, ys, mask_id=model.mask_id)
            assert len(y) == len(keep) == len(F.eligible_units(tr)[0]) and st["n_undefined_units"] == int((~keep).sum())
        # timing arms read the killtest choices
        os.makedirs(os.path.join(d, "report"), exist_ok=True)
        with open(os.path.join(d, "report", "hq_choice.json"), "w") as f:
            json.dump({"sets": {"sqa": {"choice": {"0": "x_factor1", "1": "b0"}}}}, f)
        with open(os.path.join(d, "report", "clf_choice.json"), "w") as f:
            json.dump({"sets": {"sqa": {"round": 1, "choice": {"0": "a", "1": "b0"}}}}, f)
        R.run_stage(_ctx(runs, model, vocab_class=vc, report_dir=os.path.join(d, "report")), "timing",
                    ["t_b0", "t_hq", "t_clf"], n=N, shard=(0, 1))
        hq = _rows(runs, "t_hq")
        assert all(r["hq_config"] == ("x_factor1" if r["half"] == 1 else "b0") for r in hq.values())
        assert all(r["mode"] == "cached" and r.get("npz") is None for r in hq.values())


class _TableModel:
    """ForwardModel stand-in with fixed logits per window position (y* = [1, 2, 3, EOS, ...]); after
    ``flip_after`` forwards the argmax at y*'s EOS position becomes token 6 (a forward that differs from the
    logged one: the nondeterminism G0(b) exists to detect; review check_replay_divergence_crash.py)."""

    V, P, Lw = 16, 2, 8
    mask_id, eot_id, hidden_size, forbidden_ids = 15, 14, 0, ()
    device = torch.device("cpu")

    def __init__(self):
        self.calls, self.flip_after = 0, None
        tab = torch.full((self.Lw, self.V), -5.0)
        for j, (tok, lg) in enumerate([(1, 9.0), (2, 8.5), (3, 8.0), (14, 7.5), (5, 3.0), (5, 2.9), (5, 2.8), (5, 2.7)]):
            tab[j, tok] = lg
        self.tab = tab

    def embed(self, ids):
        return torch.nn.functional.one_hot(ids.long(), self.V).float()

    def forward(self, x_embeds, cache=None):
        self.calls += 1
        T = x_embeds.shape[1]
        logits = torch.zeros(1, T, self.V)
        tab = self.tab.clone()
        if self.flip_after is not None and self.calls > self.flip_after:
            tab[3, 6] = 7.6
        logits[0, self.P:self.P + self.Lw] = tab
        return logits, torch.zeros(1, T, 1)

    def slice_cache(self, cache, block_start):
        return cache


class _TableSrc:
    set_name, L, family = "sqa", 8, "sqa"

    def __len__(self):
        return 1

    def sample_id(self, i):
        return "s0"

    def score_meta(self, i):
        return {"sample_id": "s0", "answer": "A", "choices": ["x", "y"], "image_sha256": "g0"}

    def group(self, i):
        return MET.group_key(self.set_name, self.score_meta(i))

    def half(self, i):
        return TC.group_half(self.group(i))

    def build(self, i):
        from vispec.dvlm import decode as D

        return D.PromptInputs(prompt_embeds=torch.zeros(1, 2, 16), sample_id="s0", meta={})

    def decode_text(self, ids):
        return " ".join(map(str, ids))


def test_o1_replay_divergence_recorded():
    """Review defect 6: an O1 replay that does not reproduce the logged EOS used to raise "replay ran out of
    logged steps" and abort run.py; now the row records replay.output_equal False and ran_out True (G0(b) fails)."""
    with common.tmp_dir() as d:
        m = _TableModel()
        ctx = R.RunContext(m, _TableSrc(), runs_dir=d, eos_id=14, stop_sequences=[[14]])
        prompt = ctx.src.build(0)
        b0, _ = R.run_arm(ctx, R.arm_info("b0"), prompt, 0, "b0", (0, 1), 0.0, repeats=0)
        assert b0["output_ids"] == [1, 2, 3] and b0["found_stop"]
        n_b0 = m.calls
        ok, _ = R.run_arm(ctx, R.arm_info("o1"), prompt, 0, "o1", (0, 1), 0.0, replay=True)  # deterministic forward
        assert ok["replay"]["output_equal"] and ok["replay"]["equal_ystar"] and not ok["replay"]["ran_out"], ok["replay"]
        m.calls, m.flip_after = n_b0, n_b0 + 1  # O1 itself = 1 forward; the replay's forwards see the flipped argmax
        bad, _ = R.run_arm(ctx, R.arm_info("o1"), prompt, 0, "o1", (0, 1), 0.0, replay=True)  # raised before FIX-6
        rp = bad["replay"]
        assert bad["equals_ystar"] and rp["ran_out"] and not rp["output_equal"] and not rp["equal_ystar"], rp
        assert rp["steps_used"] == bad["nfe"] and json.dumps(bad)  # serialisable row
        # killtest's G0(b) reads exactly these two fields
        assert not (bool(rp.get("output_equal")) and bool(rp.get("equal_ystar")))


def test_vocab_class_written_atomically():
    """Review defect 8: run._vocab_class wrote runs/vocab_class.npz in place, so a run.py process starting while
    another one wrote it read a partial file (BadZipFile; the launchers start 3 processes at once). The file now
    appears at its final path only once complete (temporary file + os.replace)."""
    from types import SimpleNamespace

    with common.tmp_dir() as d:
        llm = SimpleNamespace(tokenizer=None, eot_id=tiny.EOS_ID, vocab_size=64, mask_id=tiny.MASK_ID)
        path = os.path.join(d, "vocab_class.npz")
        seen, real = [], np.savez_compressed

        def spy(file, *a, **kw):  # what a concurrent reader would see at the final path during the write
            seen.append(os.path.exists(path))
            real(file, *a, **kw)
            seen.append(os.path.exists(path))

        np.savez_compressed = spy
        try:
            vc = R._vocab_class(llm, d)
        finally:
            np.savez_compressed = real
        assert seen == [False, False], seen
        assert os.path.exists(path) and sorted(os.listdir(d)) == ["vocab_class.npz"], os.listdir(d)
        assert np.array_equal(R._vocab_class(None, d), vc) and vc[tiny.EOS_ID] == F.TOKEN_EOS


def test_gpu_guard():
    idle = {g: {"uuid": f"u{g}", "mem_mb": 1.0, "procs": []} for g in range(7)}
    for g in range(4):
        assert not R.check_gpu(g, table=idle)[0]
    assert R.check_gpu(4, table=idle)[0]
    busy = dict(idle)
    busy[5] = {"uuid": "u5", "mem_mb": 1.0, "procs": ["123"]}
    busy[6] = {"uuid": "u6", "mem_mb": 2048.0, "procs": []}
    assert not R.check_gpu(5, table=busy)[0] and not R.check_gpu(6, table=busy)[0] and not R.check_gpu(7, table=busy)[0]
    assert R.parse_shard("1/2") == (1, 2)
    for bad in ("2/2", "x", "1/0"):
        try:
            R.parse_shard(bad)
            raise AssertionError(bad)
        except ValueError:
            pass
    assert R.main(["--stage", "b0", "--set", "sqa", "--gpu", "2"]) == 2  # refused before any model load


if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    common.limit_threads(1)
    sys.exit(common.run_tests(globals(), sys.argv[1:]))
