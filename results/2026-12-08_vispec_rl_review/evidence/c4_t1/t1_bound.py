"""CPU bound: how much a clairvoyant depth-SHRINK policy could save at T=1 vs T=0 (ViSpec 3x30 logs).
Uses the motivation per-dataset linear cost model; a cycle that accepted a draft tokens (0..4) needs depth >= max(a-1,1).
Saving per cycle = 1.63ms*(3 - needed_depth). Expansion side reported only as the share of depth-saturated cycles (a==4)."""
if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
import json, numpy as np
R = "/ceph_data/jsh030809/SD-RL"
cm = json.load(open(f"{R}/results/2026-11-23_motivation/results.json"))["profile"]
base = f"{R}/vispec_data/checklist/main"
for ds in ("coco_caption", "sqa", "textvqa"):
    dw = cm[ds]["cost_model"]["draft_w"]; vw = cm[ds]["cost_model"]["verify_w"]
    for tag, f in (("T0", "s0_vispec_r1/test-temperature-0.0.jsonl"), ("T1", "s1_vispec_t1/test-temperature-1.0.jsonl")):
        acc = []; walls = []; ntok = []
        for line in open(f"{base}/{ds}/{f}"):
            r = json.loads(line); c = r["choices"][0]
            acc.extend(c["acceptance_length"]); walls.append(sum(c["wall_time"])); ntok.append(sum(c["new_tokens"]))
        a = np.array(acc)
        need = np.maximum(np.maximum(a - 1, 1), 1)
        save_ms = 1e3 * dw[1] * (3 - need)
        # cycle time at 3x30, ctx ~ prompt(2200)+pos; use typical ctx 2400 for a share estimate
        cyc_ms = 1e3 * (dw[0] + dw[1] * 3 + dw[2] * 30 + vw[0] + vw[1] * 30 + vw[2] * 2.4)
        print(f"{ds:13s} {tag} cycles {len(a):6d} max_a {a.max()} mean_a {a.mean():.2f} "
              f"zero {100*np.mean(a==0):5.1f}% sat(a==4) {100*np.mean(a==4):5.1f}% "
              f"| clairvoyant shrink saving {100*save_ms.mean()/cyc_ms:4.1f}% of decode cycle time "
              f"(cycle ~{cyc_ms:.1f} ms) | wall tok/s {sum(ntok)/sum(walls):.1f}")
