"""T15: eval_tau and the live driver on the CPU.

  T15.bootstrap_synthetic   the paired prompt-cluster bootstrap (eval_tau.ClusterBootstrap / ratio_stats):
                            cluster members are drawn together, the same draw serves both arms (pairing
                            shrinks the SE of the difference), seeded reproducibility, the point estimate is the
                            log ratio of sums, percentile coverage of a known effect on synthetic prompts,
                            pooled_delta / holm / headroom_gain on known values.
  T15.analyse_tiny_replays  eval_tau.analyse on drafter-only replays (replay.replay_set) of three drafters (A0 =
                            the tiny drafter, two perturbed copies) on the same trajectories of two sets: tau
                            tables at five budgets, pairs with intervals, tau^-last, mechanism share, stop-cause
                            shift, speed frontier with a cost model, V-chosen best budget, live rows of A0 (tau by
                            the root-token rule equals the replay on identical trajectories), compare_replays,
                            ScienceQA subject readout, JSON + markdown output.
  T15.eval_live_cpu_driver  eval_live.run_set / summarise on the tiny model: rows, EOS-cut tau, losslessness
                            against the two reference formats (sweep baseline, gen_greedy target records), a
                            forced divergence is recorded with its fp32 top-2 gap, read_live_rows reads the rows.

Run from the repository root (CPU, about two minutes):
    CUDA_VISIBLE_DEVICES="" .venv/bin/python tests/drafter_rl/test_t15_eval_tau.py
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import argparse  # noqa: E402
import copy  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from tests.drafter_rl import common  # noqa: E402
from tests.motivation import tiny  # noqa: E402
from vispec.drafter_rl import eval_live, eval_tau, features, gen_greedy, replay  # noqa: E402
from vispec.motivation import runtime as rt  # noqa: E402
from vispec.motivation.store import append_jsonl, read_jsonl, write_json  # noqa: E402

DMAX = 8
MAX_NEW = 40
COST = {"draft_w": [0.001973626439761424, 0.0016297604551333362, 2.9702378920128e-06, 5.36187613145863e-06],
        "verify_w": [0.01856991881231289, 0.00022036089436261447, 0.0027816884480458097]}


# --------------------------------------------------------------------------- bootstrap
def _synthetic_arms(rng, n, delta, cycles_lo=20, cycles_hi=100, noise=0.08):
    cycles = rng.integers(cycles_lo, cycles_hi, size=n).astype(np.float64)
    tau = 2.0 + 1.5 * rng.random(n)  # strong prompt heterogeneity (paired design matters)
    ay = np.maximum(0.0, np.round(cycles * tau * (1 + noise * rng.standard_normal(n))))
    ax = np.maximum(0.0, np.round(cycles * tau * (1 + delta) * (1 + noise * rng.standard_normal(n))))
    return ax, cycles, ay, cycles.copy()


def test_bootstrap_synthetic():
    ids = [f"p{i}" for i in range(12)]
    clusters = {"p0": "c0", "p1": "c0", "p2": "c1", "p3": "c1", "p4": "c1"}
    bs = eval_tau.ClusterBootstrap(n_boot=300, seed=7)
    W, J, kid = bs.weights(ids, clusters)
    K = 12 - 1 - 2  # 9 clusters
    assert W.shape == (300, 12) and J.shape == (K, 12) and kid.max() == K - 1
    assert np.array_equal(W[:, 0], W[:, 1]) and np.array_equal(W[:, 2], W[:, 3]) and np.array_equal(W[:, 3], W[:, 4]), "cluster members must be drawn together"
    first = [list(kid).index(c) for c in range(K)]
    assert np.all(W[:, first].sum(axis=1) == K), "every replicate draws K clusters with replacement"
    assert np.all(J.sum(axis=1) >= 12 - 3) and np.all((J == 0).sum(axis=1) >= 1), "leave-one-cluster-out jackknife"
    W2, _, _ = eval_tau.ClusterBootstrap(n_boot=300, seed=7).weights(ids, clusters)
    assert np.array_equal(W, W2), "seeded draws are reproducible"
    # point estimate and pairing
    rng = np.random.default_rng(20261130)
    ax, cx, ay, cy = _synthetic_arms(rng, 80, 0.03)
    sids = [f"q{i}" for i in range(80)]
    W, J, _ = eval_tau.ClusterBootstrap(n_boot=2000, seed=1).weights(sids)
    st = eval_tau.ratio_stats(W, J, ax, cx, ay, cy)
    want = math.log(ax.sum() / cx.sum()) - math.log(ay.sum() / cy.sum())
    assert abs(st["d"] - want) < 1e-12 and abs(st["delta"] - (math.exp(want) - 1)) < 1e-12
    assert st["lb"] <= st["delta"] <= st["ub"] and st["n_replicates_finite"] == 2000
    assert np.isfinite(st["bca_lb"]) and np.isfinite(st["bca_ub"]) and st["bca_lb"] < st["bca_ub"]
    Wx, _, _ = eval_tau.ClusterBootstrap(n_boot=2000, seed=2).weights(sids)
    Wy, _, _ = eval_tau.ClusterBootstrap(n_boot=2000, seed=3).weights(sids)
    unpaired = np.std(np.log((Wx @ ax) / (Wx @ cx)) - np.log((Wy @ ay) / (Wy @ cy)))
    assert st["se"] < 0.6 * unpaired, f"pairing must shrink the SE: paired {st['se']:.4f} vs unpaired {unpaired:.4f}"
    # coverage of the percentile interval on a known effect
    true_d = math.log(1.03)
    covered, n_sets = 0, 200
    for s in range(n_sets):
        r = np.random.default_rng(1000 + s)
        ax, cx, ay, cy = _synthetic_arms(r, 60, 0.03)
        Wb, Jb, _ = eval_tau.ClusterBootstrap(n_boot=300, seed=s).weights([f"q{i}" for i in range(60)])
        stb = eval_tau.ratio_stats(Wb, Jb, ax, cx, ay, cy)
        covered += math.log1p(stb["lb"]) <= true_d <= math.log1p(stb["ub"])
    cov = covered / n_sets
    assert 0.88 <= cov <= 0.995, f"coverage {cov:.3f} of the 95 % percentile interval"
    # helpers
    assert abs(eval_tau.pooled_delta([0.05, 0.05, 0.05, 0.05]) - 0.05) < 1e-12
    assert abs(eval_tau.pooled_delta([0.1, -0.1]) - (math.sqrt(1.1 * 0.9) - 1)) < 1e-12
    h = eval_tau.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert abs(h["a"] - 0.03) < 1e-12 and abs(h["c"] - 0.06) < 1e-12 and abs(h["b"] - 0.06) < 1e-12
    assert abs(eval_tau.headroom_gain(3.0, 2.8, 3) - 0.2 / 1.2) < 1e-12
    assert eval_tau.norm_ppf(0.975) == eval_tau.norm_ppf(np.array([0.975]))[0] and abs(eval_tau.norm_ppf(0.975) - 1.959964) < 1e-5
    print(f"  clusters drawn together; paired SE {st['se']:.4f} vs unpaired {unpaired:.4f}; coverage {cov:.3f} over {n_sets} synthetic sets")


# --------------------------------------------------------------------------- tiny replays
def _perturbed(layer, seed, scale):
    other = copy.deepcopy(layer)
    gen = torch.Generator().manual_seed(int(seed))
    with torch.no_grad():
        other.fc.weight.add_(scale * torch.randn(other.fc.weight.shape, generator=gen))
        other.fc.bias.add_(scale * torch.randn(other.fc.bias.shape, generator=gen))
    other.eval()
    return other


def _make_sets(model, tmp, sets, n_prompts):
    """Features (fp32) per set: tiny greedy trajectories, half of them ending in a per-prompt 'EOS'."""
    eos_default = model.tokenizer.eos_token_id
    info = {}
    for s_i, set_name in enumerate(sets):
        task = {v: k for k, v in eval_tau.TASK_TO_SET.items()}[set_name]
        fdir = os.path.join(tmp, "features", set_name)
        os.makedirs(fdir)
        rows = []
        for i in range(n_prompts):
            seed = 100 * s_i + i
            prompt = tiny.random_prompt(seed, 14 + i % 3, model.vocab_size, eos_default)
            # trajectories cover trace_cap(MAX_NEW, DMAX) tokens so that a cap-limited rollout equals a live run;
            # every other prompt is cut at a token that occurs once (its 'EOS'), well before the cap
            tokens = tiny.greedy_reference(model, prompt, MAX_NEW + DMAX + 1, impl="kv_full")
            eos = eos_default
            if i % 2 == 0:
                cand = [j for j in range(10, MAX_NEW - 6) if tokens.count(tokens[j]) == 1 and tokens[j] not in prompt[0].tolist()]
                if cand:
                    eos = tokens[cand[-1]]
                    tokens = tokens[: cand[-1] + 1]
            sid = f"{task}:p{i}"
            samp = features.teacher_forced(model, {"input_ids": prompt}, tokens, sample_id=sid, store_dtype=torch.float32)
            samp.save(os.path.join(fdir, f"p{i}.safetensors"))
            meta = {"subject": ("natural science" if i % 3 else "social science")} if set_name == "sqa" else {}
            rows.append({"sample_id": sid, "file": f"p{i}.safetensors", "n": samp.n, "m": samp.m, "loop_start": None, "task": task, "meta": meta})
            info[sid] = {"prompt": prompt, "tokens": tokens, "eos": eos, "set": set_name}
        with open(os.path.join(fdir, "index.jsonl"), "w") as f:
            f.write("\n".join(json.dumps(r) for r in rows) + "\n")
        # bench manifest: clusters (two prompts share an image) and ScienceQA info
        man = {"samples": [{"sample_id": f"{task}:p{i}", "image_sha256": f"sha{set_name}{max(i, 1)}", "info": rows[i]["meta"]} for i in range(n_prompts)]}
        write_json(os.path.join(tmp, "bench", set_name, "manifest.json"), man)
    return info


def _replay_arm(arm, layer, head, tmp, sets, info):
    for set_name in sets:
        fdir = os.path.join(tmp, "features", set_name)
        out = os.path.join(tmp, "rep", arm, set_name)
        # one eos per prompt: replay_set takes one eos_id, so replay prompt by prompt through the index
        rows = replay.read_feature_index(fdir)
        for row in rows:
            sub = os.path.join(tmp, "feat_one", arm, set_name, replay.safe_name(row["sample_id"]))
            os.makedirs(sub, exist_ok=True)
            os.symlink(os.path.abspath(os.path.join(fdir, row["file"])), os.path.join(sub, row["file"]))
            with open(os.path.join(sub, "index.jsonl"), "w") as f:
                f.write(json.dumps(row) + "\n")
            replay.replay_set(layer, head, sub, out, dmax=DMAX, eos_id=info[row["sample_id"]]["eos"], max_new_tokens=MAX_NEW, log=None)


def test_analyse_tiny_replays():
    model = common.tiny_model(0)
    layer, head = model.spec_layer, model.base_model.lm_head
    sets = ["coco_caption", "sqa"]
    arms = {"A0": layer, "S4": _perturbed(layer, 1, 0.03), "R2": _perturbed(layer, 2, 0.06)}
    with common.tmp_dir() as tmp:
        info = _make_sets(model, tmp, sets, 5)
        for arm, lay in arms.items():
            _replay_arm(arm, lay, head, tmp, sets, info)
        write_json(os.path.join(tmp, "cost.json"), {"profile": {s: {"cost_model": COST} for s in sets}})
        # live rows of A0 (eval_live format) on the same prompts: lossless T=0 runs at 3x30 and 5x40
        saved = model.tokenizer.eos_token_id
        try:
            for set_name in sets:
                for sid, it in info.items():
                    if it["set"] != set_name:
                        continue
                    model.tokenizer.eos_token_id = it["eos"]
                    runs = {}
                    for d, t in ((3, 30), (5, 40)):
                        rt.set_budget(model, d, t)
                        res = gen_greedy.decode_spec(model, {"input_ids": it["prompt"]}, MAX_NEW)
                        runs[f"{d}x{t}"] = {"tokens_raw": res["tokens_raw"], "accept": res["accept"], "wall": res["wall"], "decode": None, "eos_id": it["eos"]}
                    append_jsonl(os.path.join(tmp, "live", "A0", set_name, "live.jsonl"), {"sample_id": sid, "runs": runs})
        finally:
            model.tokenizer.eos_token_id = saved
            rt.set_budget(model, 3, 30)
        cfg = {"replays": {a: os.path.join(tmp, "rep", a) for a in arms}, "sets": sets, "budgets": list(eval_tau.BUDGETS),
               "pairs": [("R2", "S4"), ("S4", "A0"), ("R2", "A0"), ("A0", "A0")], "g2_pair": ("R2", "S4"), "depth_pair": ("R2", "S4"),
               "cost_model": os.path.join(tmp, "cost.json"), "bench_root": os.path.join(tmp, "bench"),
               "live": {"A0": os.path.join(tmp, "live", "A0")}, "v_replays": {a: os.path.join(tmp, "rep", a, "sqa") for a in arms},
               "compare": {"g03": (os.path.join(tmp, "rep", "A0", "sqa"), os.path.join(tmp, "rep", "A0", "sqa"))},
               "n_boot": 500, "seed": 20261130, "eos_id": -1}
        res = eval_tau.analyse(cfg)
        out = eval_tau.jsonable(res)
        json.dumps(out)  # serialisable
        write_json(os.path.join(tmp, "eval_tau.json"), out)
        eval_tau.write_markdown(out, os.path.join(tmp, "eval_tau.md"))
        md = open(os.path.join(tmp, "eval_tau.md")).read()
        assert eval_tau.INTERVAL_NOTE in md and "## tau at 3x30" in md and "mechanism share" in md and "speed frontier" in md
        keys = eval_tau.BUDGET_KEYS
        for a in arms:
            for s in sets:
                for k in keys:
                    b = res["tau"][a][s][k]
                    assert b["prompts"] == 5 and b["cycles"] > 0 and 0 <= b["tau"] <= 9 and b["walk_vs_accept_table_mismatch"] == 0, (a, s, k, b)
                    assert abs(sum(b["stop_share"].values()) - 1) < 1e-9 and b["sim_decode_tok_s"] > 0
                    assert np.isfinite(b["tau_nolast"]) and b["preloop_cycles"] <= b["cycles"]
                    assert b["preloop_cycles"] < b["cycles"] or b["tau_preloop"] == b["tau"]  # tiny-vocab loops may start early
            assert res["speed"][a]["best_budget"] in keys and "v_frontier_tok_s" in res["speed"][a]
            assert res["hygiene"][a][s]["nonfinite_trees"] == 0 and res["hygiene"][a][s]["trees"] == sum(len(info[i]["tokens"]) for i in info if info[i]["set"] == s)
            assert sum(res["accuracy"][a][s]["n"]) > 0
        assert res["clusters"]["sqa"]["n_clusters"] == 4 and res["clusters"]["sqa"]["from_manifest"]
        for a in arms:
            p = res["tau"][a]["_pooled"]["3x30"]
            assert p["sets"] == 2 and p["prompts"] == 10 and p["acc"] == sum(res["tau"][a][s]["3x30"]["acc"] for s in sets) and abs(p["tau"] - p["acc"] / p["cycles"]) < 1e-12
            assert np.isfinite(p["tau_nolast"]) and abs(p["tau_nolast"] - sum(res["tau"][a][s]["3x30"]["tau_nolast"] * (res["tau"][a][s]["3x30"]["cycles"] - 5) for s in sets) / (p["cycles"] - 10)) < 1e-9
        # tau at a deeper budget never falls below the shallower nested one for the same (depth, size) ordering 3x30 <= 5x40 <= 7x50
        for a in arms:
            for s in sets:
                assert res["tau"][a][s]["3x30"]["tau"] <= res["tau"][a][s]["5x40"]["tau"] + 1e-12 <= res["tau"][a][s]["7x50"]["tau"] + 2e-12
        # pairs: A0 vs itself is exactly zero; every other pair has a finite interval containing its point estimate
        aa = res["pairs"]["A0:A0"]
        for k in keys:
            assert aa["pool"][k]["delta_pool"] == 0 and aa["pool"][k]["lb"] == 0 == aa["pool"][k]["ub"]
            for s in sets:
                p = aa["per_set"][s][k]
                assert p["delta"] == 0 and p["G"] == 0 and p["nolast"]["delta"] == 0
        for label in ("R2:S4", "S4:A0", "R2:A0"):
            e = res["pairs"][label]
            for k in keys:
                pool = e["pool"][k]
                assert pool["lb"] <= pool["delta_pool"] <= pool["ub"] and pool["sets"] == 2 and np.isfinite(pool["se"])
                assert np.isfinite(pool["nolast"]["delta_pool"])
                for s in sets:
                    p = e["per_set"][s][k]
                    assert p["lb"] <= p["delta"] <= p["ub"] and np.isfinite(p["G"]) and 0 < p["p_one_sided_vs_2pct"] <= 1
                    want = res["tau"]["R2" if label.startswith("R2") else "S4"][s][k]["tau"] / res["tau"][label.split(":")[1]][s][k]["tau"] - 1
                    assert abs(p["delta"] - want) < 1e-12
                assert set(e["holm"][k]) == set(sets)
        # mechanism share and stop-cause shift of the g2 pair at 3x30 (and the "depth" pair at 5x40), per set and pooled
        for label in ("R2:S4@3x30", "R2:S4@5x40"):
            for s in sets + ["_pooled"]:
                m = res["mechanism"][label][s]
                want = sum(res["tau"]["S4"][t][label.split("@")[1]]["cycles"] for t in (sets if s == "_pooled" else [s]))
                assert m["visited_cycles"] == want
                assert m["cut_or_beam_cycles"] <= m["failing_cycles"] <= m["visited_cycles"]
                assert (0 <= m["N_sel"] <= 1) and (not m["denominator_positive"] or np.isfinite(m["M_sel"]))
                assert not np.isfinite(m["diff"]) or m["lb"] <= m["diff"] <= m["ub"]
                sh = res["stop_shift"][label][s]
                for part in ("cut_or_beam", "miss"):
                    assert abs(sh[part]["diff"] - (sh[part]["share_x"] - sh[part]["share_y"])) < 1e-12 and sh[part]["lb"] <= sh[part]["diff"] <= sh[part]["ub"]
            pooled = res["mechanism"][label]["_pooled"]
            assert pooled["sets"] == 2 and abs(pooled["denominator"] - sum(res["mechanism"][label][s]["denominator"] for s in sets)) < 1e-9
            assert "_sums" not in res["mechanism"][label][sets[0]] and "_boots" not in res["stop_shift"][label][sets[0]]["miss"]
        # speed pairs at the V-chosen best budgets
        sp = [v for k, v in res["speed"]["pairs"].items() if k.startswith("R2@")]
        assert sp and all(v["pool"]["lb"] <= v["pool"]["delta_pool"] <= v["pool"]["ub"] for v in sp)
        # live A0 on identical trajectories: the root-token rule equals the replay (fp32 tiny model), tok/s present
        for s in sets:
            for k in ("3x30", "5x40"):
                blk = res["live"]["A0"][s][k]
                assert blk["prompts"] == 5 and blk["same_trajectory_prompts"] == 5, blk
                assert blk["same_acc_and_cycles_prompts"] == 5 and abs(blk["replay_over_live"] - 1) < 1e-12, blk
                assert blk["tok_s_wall_ratio_of_sums"] > 0 and "tok_s_decode_ratio_of_sums" not in blk
        # compare (G0.3 / G0.5 path): a replay against itself agrees everywhere
        c = res["compare"]["g03"]
        assert c["common"] == 5 and c["trajectory_mismatch"] == 0 and all(b["share"] == 1.0 for b in c["budgets"].values())
        # ScienceQA subject readout
        subj = res["subject"]["A0"]["sqa"]
        assert set(subj) == {"natural science", "social science"} and subj["social science"]["prompts"] == 2
        assert not [w for w in res["warnings"] if "dropped" in w]
    print(f"  3 arms x 2 sets x 5 prompts: tau tables, pairs, mechanism, speed, live and compare blocks consistent; "
          f"R2:S4 pooled 3x30 Delta {100 * res['pairs']['R2:S4']['pool']['3x30']['delta_pool']:+.2f} % "
          f"[{100 * res['pairs']['R2:S4']['pool']['3x30']['lb']:+.2f}, {100 * res['pairs']['R2:S4']['pool']['3x30']['ub']:+.2f}]")


# --------------------------------------------------------------------------- live driver
def test_eval_live_cpu_driver():
    model = common.tiny_model(0)
    prompts = common.TinyPrompts("t15", 4, seed=3, eos_token_id=model.tokenizer.eos_token_id)
    eos = model.tokenizer.eos_token_id
    args = argparse.Namespace(budget_list=["3x30", "5x40"], seed=0, max_new_tokens=24, warmup=1, base_model_path=None)
    with common.tmp_dir() as tmp:
        # references in both formats: the target-only decode (gen_greedy.decode_target = runtime.run_baseline)
        sweep_rows, target_rows = [], []
        for i in range(len(prompts)):
            ref = gen_greedy.decode_target(model, prompts.build_inputs(i), args.max_new_tokens)["tokens_raw"]
            sid = prompts.sample_id(i)
            if i == 3:  # a forced divergence: the reference differs from the target's own greedy output
                ref = list(ref)
                ref[5] = (ref[5] + 1) % model.vocab_size
            sweep_rows.append({"sample_id": sid, "outputs": [ref], "runs": {"baseline": {"out": 0, "wall": 1.0}}})
            target_rows.append({"sample_id": sid, "mode": "target", "tokens": ref})
        for r in sweep_rows:
            append_jsonl(os.path.join(tmp, "sweep.jsonl"), r)
        for r in target_rows:
            append_jsonl(os.path.join(tmp, "records.jsonl"), r)
        refs = {"sweep_baseline": eval_live.load_sweep_baseline(os.path.join(tmp, "sweep.jsonl"), args.max_new_tokens),
                "gen_greedy_target": eval_live.load_target_records(os.path.join(tmp, "records.jsonl"))}
        assert all(len(v) == 4 for v in refs.values())
        out = os.path.join(tmp, "live")
        n = eval_live.run_set(model, prompts, "tiny", out, args, refs, guard=False)
        assert n == 4
        assert eval_live.run_set(model, prompts, "tiny", out, args, refs, guard=False) == 0, "resumable"
        rows = read_jsonl(os.path.join(out, "tiny", "live.jsonl"))
        assert len(rows) == 4 and all(set(r["runs"]) == {"3x30", "5x40"} for r in rows)
        for r in rows:
            for k, run in r["runs"].items():
                acc, cyc, _, _ = eval_tau.root_token_rule(run["tokens_raw"], run["accept"], eos)
                assert (run["acc_eos_cut"], run["cycles_eos_cut"]) == (acc, cyc) and run["decode"] is None and run["wall"] > 0
                assert run["n_out"] == len(eval_live.eos_cut(run["tokens_raw"], eos))
                ll = r["lossless"][k]
                assert ll["reference_available"] and ll["n_references"] == 2 and ll["references_agree"]
                if r["sample_id"] == prompts.sample_id(3):
                    assert ll["diverges"] and ll["index"] == 5 and ll["gap"] > 0 and ll["ref_token"] != ll["live_token"]
                else:
                    assert ll["diverges"] is False, (r["sample_id"], k, ll)
        summary = eval_live.summarise(out, eos)
        s = summary["sets"]["tiny"]
        for k in ("3x30", "5x40"):
            assert s[k]["prompts"] == 4 and s[k]["tau_live"] == s[k]["acc"] / s[k]["cycles"]
            assert s[k]["tok_s_wall_ratio_of_sums"] > 0 and s[k]["tok_s_decode_ratio_of_sums"] is None
            assert s[k]["lossless"]["compared"] == 4 and s[k]["lossless"]["n_divergences"] == 1 and s[k]["lossless"]["divergences"][0]["index"] == 5
        live = eval_tau.read_live_rows(os.path.join(out, "tiny", "live.jsonl"))
        assert set(live) == set(prompts.sample_ids()) and set(live[prompts.sample_id(0)]) == {"3x30", "5x40"}
        # the reference helpers
        assert eval_live.first_divergence([1, 2, 3], [1, 2, 3, 4]) is None and eval_live.first_divergence([1, 2], [1, 3]) == 1
        toks, nref, agree = eval_live.reference_for({"a": {"x": [1, 2, 3]}, "b": {"x": [1, 2]}}, "x")
        assert toks == [1, 2, 3] and nref == 2 and agree
        assert eval_live.reference_for({"a": {"x": [1, 2, 3]}, "b": {"x": [1, 9]}}, "x")[2] is False
        assert eval_live.reference_for({}, "x") == (None, 0, False)
    assert getattr(model.spec_layer, "rl_controller", None) is None
    print("  4 prompts x 2 budgets: rows, EOS-cut tau, losslessness (1 forced divergence with its top-2 gap), summary, read_live_rows")


TESTS = [
    ("T15.bootstrap_synthetic", test_bootstrap_synthetic),
    ("T15.analyse_tiny_replays", test_analyse_tiny_replays),
    ("T15.eval_live_cpu_driver", test_eval_live_cpu_driver),
]

if __name__ == "__main__":
    import setproctitle

    setproctitle.setproctitle("JSH")
    sys.exit(common.run_tests(TESTS, sys.argv[1:]))
