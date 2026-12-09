"""Scratch probe: does cold-start trace PPO escape 'always depth 6' with more updates?
Read-only on the project; writes nothing except stdout."""
import sys, time, json, math, types
sys.path.insert(0, "/ceph_data/jsh030809/SD-RL")
from pathlib import Path


def main():
    import torch
    torch.set_num_threads(1)
    from vispec.rl import oracle_train as ot
    kind = sys.argv[1]
    seed = int(sys.argv[2])
    updates = int(sys.argv[3])
    t0 = time.time()
    split = json.loads(Path("/ceph_data/jsh030809/SD-RL/results/2026-11-25_oracle_rl/splits.json").read_bytes())["datasets"]
    data = ot.load_episodes(Path("/ceph_data/jsh030809/SD-RL/vispec_data/motivation/main"), split)
    t1 = time.time()
    episodes = [ep for d in data["train"].values() for ep in d]
    val = data["val"]
    rule = {tau: ot.relative_speed(val, lambda ep, tau=tau: ot.confidence_actions(ep, tau)) for tau in ot.CONFIDENCE_THRESHOLDS}
    clair = ot.relative_speed(val, lambda ep: ep.optimal_actions)
    deep = ot.relative_speed(val, lambda ep: __import__("numpy").full(len(ep.next_roots), ot.MAX_DEPTH - 1))
    print(f"load {t1-t0:.1f}s; val rule by tau {json.dumps({k: round(v,4) for k,v in rule.items()})}; clairvoyant {clair:.4f}; always-d6 {deep:.4f}", flush=True)
    args = types.SimpleNamespace(updates=updates, rollout=1024, val_every=10, lr=0.005)
    t2 = time.time()
    best, logs = ot.train_one(episodes, val, kind, seed, args, None)
    t3 = time.time()
    for e in logs:
        if "validation_vs_fixed20" in e:
            print(f"u{e['update']:03d} cyc={e['cycles']} rpc={e['reward_per_cycle']:.3f} ent={e['depth/entropy']:.3f} val={e['validation_vs_fixed20']:.4f} dist={e.get('depth/action_dist')}", flush=True)
    print(f"train {t3-t2:.1f}s for {updates} updates ({(t3-t2)/updates:.2f}s/update); best {json.dumps(best)[:400]}", flush=True)


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
