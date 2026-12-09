"""How exact is ViSpec's T > 0 acceptance test r <= p(x) when r and p are float16?

vispec/model/utils.py evaluate_posterior draws uni_dist = torch.rand_like(candidates, dtype=logits_p.dtype),
with logits_p the float16 softmax of the target logits. This measures, on the GPU in use, the share of
float16 uniforms equal to 0 or 1 and P(r <= p) for a few p, i.e. the deviation of the acceptance
probability from p(x) that the coupling argument ignores. ~1 GB of GPU memory, a few seconds.
"""

import json
import sys

import torch


def main():
    n = 1 << 27
    out = {"torch": torch.__version__, "n_per_batch": n, "batches": 4}
    zeros = ones = 0
    probs = [0.0, 1e-6, 1e-4, 1e-3, 0.01, 0.1, 0.5, 0.9, 0.999, 0.9999]
    le = torch.zeros(len(probs), dtype=torch.float64)
    torch.manual_seed(0)
    for _ in range(4):
        r = torch.rand(n, dtype=torch.float16, device="cuda")
        zeros += int((r == 0).sum())
        ones += int((r == 1).sum())
        for k, p in enumerate(probs):
            le[k] += float((r <= torch.tensor(p, dtype=torch.float16, device="cuda")).sum())
    total = 4 * n
    out["share_r_eq_0"] = zeros / total
    out["share_r_eq_1"] = ones / total
    out["P(r<=p) - p"] = {str(p): float(le[k] / total - float(torch.tensor(p, dtype=torch.float16))) for k, p in enumerate(probs)}
    out["fp16_of_p"] = {str(p): float(torch.tensor(p, dtype=torch.float16)) for p in probs}
    print(json.dumps(out, indent=1))
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
