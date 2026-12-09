"""Verifier scratch: rebuild run_t1 items on CPU, compare with T=0 index rows, check image overlap of 'unused'."""
import hashlib, json, os, sys, glob
sys.path.insert(0, "/ceph_data/jsh030809/SD-RL")
sys.path.insert(0, "/ceph_data/jsh030809/SD-RL/results/2026-12-08_vispec_rl_review/g1_t1")


def main():
    import argparse
    import run_t1
    from vispec.motivation.store import read_jsonl
    ns = argparse.Namespace(split_order="val,test,unused,train", datasets=",".join(run_t1.DATASETS),
                            data_root=os.path.join(run_t1.ROOT, "vispec_data/bench_data"), splits=run_t1.SPLITS,
                            t0_run=run_t1.T0_RUN, per_split_limit=0)
    items, sets = run_t1.build_items(ns)
    print("items", len(items))
    from collections import Counter
    print(Counter((p.name, s) for p, _, s in items))
    # T=0 index rows: same sample ids and same index i?
    for ds, ps in sets.items():
        rows = [r for f in glob.glob(os.path.join(run_t1.T0_RUN, ds, "trace", "index*.jsonl")) for r in read_jsonl(f)]
        t0 = {str(r["sample_id"]): r for r in rows}
        mism = [(i, ps.sample_id(i)) for i in range(len(ps)) if str(ps.sample_id(i)) not in t0]
        idx_mism = [(i, ps.sample_id(i), t0[str(ps.sample_id(i))]["index"]) for i in range(len(ps))
                    if str(ps.sample_id(i)) in t0 and t0[str(ps.sample_id(i))]["index"] != i]
        print(ds, "prompts", len(ps), "not in T0:", len(mism), "index differs:", len(idx_mism), idx_mism[:3])
        # image-hash overlap between splits
        lab = {str(sid): s for p, i, s in items if p.name == ds for sid in [p.sample_id(i)]}
        groups = {}
        for i in range(len(ps)):
            path = ps.image_path(i)
            h = hashlib.sha256(open(path, "rb").read()).hexdigest() if path and os.path.exists(path) else None
            groups.setdefault(h, set()).add(lab.get(str(ps.sample_id(i)), "?"))
        bad = {h[:10]: s for h, s in groups.items() if len(s) > 1}
        print(ds, "image groups", len(groups), "groups spanning >1 split:", bad)
    # order check: first 60 items
    print([(p.name[:4], s) for p, _, s in items[:12]])


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
