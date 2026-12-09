"""Verifier: recompute every selection input of E2a with the independent simulator (CPU only).

1. For all 246 PPO runs: validation score of the update-0 policy and of the stored best checkpoint (the inputs of
   checkpoint and arm selection), compared with the recorded values. 120 base runs were written by an earlier
   version of e2a_ppo.py / e2a_lib.py (no "recipe" field), so this also checks that version's evaluation.
2. For all 36 CEM runs: train and validation score of the selected policy.
3. Bytecode of collect_episode / train_one in the stale __pycache__/e2a_ppo.cpython-310.pyc (13:39, the version
   that produced the 120 early runs) vs the current e2a_ppo.py source (read only; nothing is written there).
4. Bootstrap CI of S at 52 ms (sealed) and the joint-space S at 64 ms (sealed), own DP / myopic.
Writes verify/check_selection_inputs.json.
"""

import glob
import json
import marshal
import sys
import time

import numpy as np

ROOT = "/ceph_data/jsh030809/SD-RL"
E2A = ROOT + "/results/2026-12-08_vispec_rl_review/e2a_switch"


def code_objects(co, prefix=""):
    out = {prefix + co.co_name: co}
    for c in co.co_consts:
        if hasattr(c, "co_code"):
            out.update(code_objects(c, prefix + co.co_name + "."))
    return out


def same_code(a, b):
    consts = lambda co: tuple(c if not hasattr(c, "co_code") else ("<code>", c.co_name) for c in co.co_consts)
    return a.co_code == b.co_code and consts(a) == consts(b) and a.co_names == b.co_names and a.co_varnames == b.co_varnames


def main():
    sys.path.insert(0, ROOT)
    sys.path.insert(0, E2A + "/verify")
    import independent_check as I
    t0 = time.time()
    sets = I.load()
    print(f"loaded in {time.time() - t0:.0f}s", flush=True)
    val, tr, sealed = sets["val"], sets["train"], sets["sealed"]
    out = {"ppo": [], "cem": []}

    def score(items, w, b, s):
        return I.rel(items, [I.run(ep, I.linear(w, b), s)[0] for _, ep in items])
    worst = 0.0
    for f in sorted(glob.glob(f"{E2A}/ppo_runs/*.json")):
        r = json.load(open(f))
        s = r["sigma_ms"] / 1000
        b = r["best"]
        mine_best = score(val, b["policy"]["weights"], b["policy"]["bias"], s)
        row = {"run": f.split("/")[-1], "recipe": r.get("recipe"), "best_recorded": b["validation_vs_fixed20"],
               "best_mine": mine_best}
        if r.get("init_policy") is not None:
            ip = r["init_policy"]
            row["init_recorded"] = r["log"][0]["validation_vs_fixed20"]
            row["init_mine"] = score(val, ip["weights"], ip["bias"], s)
        out["ppo"].append(row)
        worst = max(worst, abs(row["best_mine"] - row["best_recorded"]),
                    abs(row.get("init_mine", 0) - row.get("init_recorded", 0)))
    out["ppo_max_abs_diff"] = worst
    print(f"PPO runs: {len(out['ppo'])}, max |val mine - recorded| = {worst:.2e}", flush=True)
    worst = 0.0
    for f in sorted(glob.glob(f"{E2A}/cem_runs/*.json")):
        r = json.load(open(f))
        s = r["sigma_ms"] / 1000
        sel = r["selected"]
        mv = score(val, sel["weights"], sel["bias"], s)
        mt = score(tr, sel["weights"], sel["bias"], s)
        out["cem"].append({"run": f.split("/")[-1], "val_recorded": sel["val"], "val_mine": mv,
                           "train_recorded": sel["train"], "train_mine": mt})
        worst = max(worst, abs(mv - sel["val"]), abs(mt - sel["train"]))
    out["cem_max_abs_diff"] = worst
    print(f"CEM runs: {len(out['cem'])}, max |score mine - recorded| = {worst:.2e}", flush=True)
    # 3. stale pyc vs current source
    with open(f"{E2A}/__pycache__/e2a_ppo.cpython-310.pyc", "rb") as fh:
        fh.read(16)
        old = code_objects(marshal.load(fh))
    new = code_objects(compile(open(f"{E2A}/e2a_ppo.py").read(), f"{E2A}/e2a_ppo.py", "exec"))
    cmp = {}
    for name in sorted(set(old) | set(new)):
        cmp[name] = "only_old" if name not in new else "only_new" if name not in old else (
            "same" if same_code(old[name], new[name]) else "differs")
    out["e2a_ppo_old_pyc_vs_current"] = cmp
    print("e2a_ppo.py old pyc vs current:", cmp, flush=True)
    # 4. bootstrap CI of S at 52 ms (sealed), stratified, own seed; joint-space S at 64 ms (sealed)
    _, _, pre, _ = I.arrays(sealed)
    ds = I.arrays(sealed)[0]
    td = np.array([I.dp_time(ep, 0.052) for _, ep in sealed])
    tm = np.array([I.myopic_time(ep, 0.052) for _, ep in sealed])
    rng = np.random.default_rng(7)
    strata = [np.flatnonzero(ds == d) for d in np.unique(ds)]
    bs = []
    for _ in range(2000):
        ix = np.concatenate([m[rng.integers(0, len(m), len(m))] for m in strata])
        bs.append(100 * (1 - (pre[ix] + td[ix]).sum() / (pre[ix] + tm[ix]).sum()))
    out["S52_sealed"] = {"S_full_pct": float(100 * (1 - (pre + td).sum() / (pre + tm).sum())),
                         "ci95": [float(x) for x in np.percentile(bs, [2.5, 97.5])]}
    print("S 52 sealed:", out["S52_sealed"], flush=True)
    from vispec.motivation.headroom import fit_cost
    from vispec.motivation.simulate import Budgets, load_trace
    from vispec.motivation.store import read_jsonl
    from vispec.rl.oracle_train import action_costs
    vdir = f"{ROOT}/vispec_data/drafter_rl/runs/replay/A0_v_seq/trace"
    mot = f"{ROOT}/vispec_data/motivation/main"
    split = json.load(open(f"{ROOT}/results/2026-11-25_oracle_rl/splits.json"))["datasets"]
    vrows = [json.loads(line) for line in open(f"{vdir}/index.jsonl")]
    pm = {"coco": "coco_caption", "sqa": "sqa", "textvqa": "textvqa", "docvqa": "docvqa"}
    costs = {}
    for ds_name in I.DATASETS:
        tr_ids = set(map(str, split[ds_name]["train"]))
        costs[ds_name] = fit_cost([r for r in read_jsonl(f"{mot}/{ds_name}/cycles.jsonl")
                                   if str(r["sample_id"]) in tr_ids])
    jt = {}
    for s_ms in (52, 60, 64):
        jt[s_ms] = [0.0, 0.0]
    k = 0
    for ds_name in I.DATASETS:
        idx = {}
        for f in sorted(glob.glob(f"{mot}/{ds_name}/trace/index*.jsonl")):
            idx.update({str(r["sample_id"]): r for r in read_jsonl(f)})
        used = {str(x) for kk in ("train", "val", "test") for x in split[ds_name][kk]}
        items = [(f"{mot}/{ds_name}/trace/{idx[sid]['file']}", idx[sid]) for sid in sorted(idx) if sid not in used]
        items += [(f"{vdir}/{info['file']}", info) for info in vrows if pm[info["file"].split("_")[0]] == ds_name]
        for path, info in items:
            trace = load_trace(path, info)
            nxt, cyc, _ = action_costs(trace, Budgets.grid(range(1, 7), range(10, 61, 10), trace.top_k), costs[ds_name])

            class E:
                pass
            e = E()
            e.next_roots, e.cycle_times = nxt, cyc
            for s_ms in jt:
                jt[s_ms][0] += pre[k] + I.dp_time(e, s_ms / 1000)
                jt[s_ms][1] += pre[k] + I.myopic_time(e, s_ms / 1000)
            k += 1
    out["joint_S_sealed"] = {str(s): float(100 * (1 - a / b)) for s, (a, b) in jt.items()}
    print("joint S sealed:", out["joint_S_sealed"], flush=True)
    with open(f"{E2A}/verify/check_selection_inputs.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
