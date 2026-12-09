"""Print the train-split cost-model coefficients per dataset (w3 range claim; 0.2 ms unit vs per-node verify cost)."""
import json
import sys

sys.path.insert(0, "/ceph_data/jsh030809/SD-RL")
sys.path.insert(0, "/ceph_data/jsh030809/SD-RL/results/2026-12-08_vispec_rl_review/e2b_coupling")


def main():
    import coupling as C
    split = json.loads(C.SPLITS.read_bytes())["datasets"]
    for ds in C.DATASETS:
        cost, _ = C._cost_and_prefix(ds, split)
        w, v = cost.draft_w * 1e3, cost.verify_w * 1e3
        print(f"{ds}: draft w0 {w[0]:.3f} w1/level {w[1]:.3f} w2/node {w[2]:.4f} w3/tok {w[3]:.4f} ms | "
              f"verify v0 {v[0]:.3f} v1/node {v[1]:.4f} v2/1k ctx {v[2]:.3f} ms")


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
