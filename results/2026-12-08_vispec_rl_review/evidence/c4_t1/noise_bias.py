"""How much 'per-prompt best fixed budget' gain would a T=1 sweep show from sampling noise alone?
Inputs: plain ViSpec 3x30 T=1 logs (one sample per prompt) and target-only T=1 logs (an independent sample).
Model: K=12 configs with NO true difference; each config run is a fresh T=1 sample of the same prompt.
Per-run decode speed = n_out / (pre + cycles * t_cyc), with cycles = n_out / (1 + mean accept of that run).
Noise sources: (a) per-run mean acceptance (cycle bootstrap within prompt), (b) per-run output length
(log-length spread estimated from the two independent T=1 samples per prompt, vispec vs target-only).
Note the sweep seeds every run with torch.manual_seed(0) (sweep.py:110-111), so the A/A repeat of 3x30
replays the same sample and cannot see (a) or (b)."""
if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
import json, numpy as np
rng = np.random.default_rng(0)
base = "/ceph_data/jsh030809/SD-RL/vispec_data/checklist/main"
per_cyc = {"coco_caption": 0.0401, "sqa": 0.0349, "textvqa": 0.0400}   # fitted in percycle.py (T1)
pre = {"coco_caption": 0.603, "sqa": 0.534, "textvqa": 0.639}           # intercepts (T1)
K = 12; B = 400
for ds in per_cyc:
    V = [json.loads(l) for l in open(f"{base}/{ds}/s1_vispec_t1/test-temperature-1.0.jsonl")]
    T = {json.loads(l)["question_id"]: json.loads(l) for l in open(f"{base}/{ds}/s1_baseline_t1/test-temperature-1.0.jsonl")}
    lr = []
    for r in V:
        q = r["question_id"]
        if q in T:
            a, b = sum(r["choices"][0]["new_tokens"]), sum(T[q]["choices"][0]["idxs"])  # target-only logs store tokens in idxs (new_tokens is 0)
            if a > 0 and b > 0: lr.append(np.log(a / b))
    sd_len = np.std(lr) / np.sqrt(2)          # per-sample log-length SD
    gains_a, gains_ab, rel_sd = [], [], []
    for r in V:
        c = r["choices"][0]; acc = np.array(c["acceptance_length"], float); n = sum(c["new_tokens"])
        if len(acc) < 2: continue
        sp = []
        for _ in range(B):
            draws = []
            for k in range(K):
                m = rng.choice(acc, size=len(acc), replace=True).mean()
                nn = n * np.exp(rng.normal(0, sd_len))
                draws.append((n / (pre[ds] + n / (1 + m) * per_cyc[ds]), nn / (pre[ds] + nn / (1 + m) * per_cyc[ds])))
            d = np.array(draws)
            sp.append((d[:, 0].max() / d[0, 0] - 1, d[:, 1].max() / d[0, 1] - 1, d[:, 1].std() / d[:, 1].mean()))
        sp = np.array(sp); gains_a.append(sp[:, 0].mean()); gains_ab.append(sp[:, 1].mean()); rel_sd.append(sp[:, 2].mean())
    print(f"{ds:13s} n={len(gains_a)} per-sample log-length SD {sd_len:.2f} | per-run speed CV {100*np.mean(rel_sd):.1f}% | "
          f"spurious per-prompt best-of-{K} gain: acceptance noise only {100*np.mean(gains_a):.1f}%, "
          f"+ length noise {100*np.mean(gains_ab):.1f}%")
