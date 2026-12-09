"""Per-cycle wall time at T=0 vs T=1 for plain ViSpec 3x30 (checklist logs). Fit wall = a + b*cycles per prompt (OLS).
Also: per-prompt accepted-length means and dispersion, lag-1 autocorrelation within prompt, and how much of the
per-cycle variance at T=1 is between-prompt (predictable from prompt identity) vs within-prompt."""
if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
import json, numpy as np
base = "/ceph_data/jsh030809/SD-RL/vispec_data/checklist/main"
for ds in ("coco_caption", "sqa", "textvqa"):
    for tag, f in (("T0", "s0_vispec_r1/test-temperature-0.0.jsonl"), ("T1", "s1_vispec_t1/test-temperature-1.0.jsonl")):
        W = []; C = []; N = []; per = []
        for line in open(f"{base}/{ds}/{f}"):
            c = json.loads(line)["choices"][0]
            a = np.array(c["acceptance_length"], float)
            W.append(sum(c["wall_time"])); C.append(len(a)); N.append(sum(c["new_tokens"])); per.append(a)
        W = np.array(W); C = np.array(C, float); N = np.array(N, float)
        X = np.c_[np.ones_like(C), C]; coef, *_ = np.linalg.lstsq(X, W, rcond=None)
        allacc = np.concatenate(per); tot_var = allacc.var()
        within = np.mean(np.concatenate([p - p.mean() for p in per]) ** 2)
        lag = []
        for p in per:
            if len(p) > 3 and p.std() > 0:
                lag.append(np.corrcoef(p[:-1], p[1:])[0, 1])
        print(f"{ds:13s} {tag}: per-cycle {1e3*coef[1]:5.1f} ms, intercept {1e3*coef[0]:6.0f} ms | tok/s {N.sum()/W.sum():5.1f} | "
              f"acc mean {allacc.mean():.2f} var {tot_var:.2f}, within-prompt var {within:.2f} ({100*within/tot_var:.0f}%), "
              f"between {100*(1-within/tot_var):.0f}% | median lag1 {np.nanmedian(lag):.2f} pooled-mean lag1 {np.nanmean(lag):.2f}")
