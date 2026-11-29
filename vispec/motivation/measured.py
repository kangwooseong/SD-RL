"""Statistics of the measured sweep (numpy only, no torch).

Throughput of a prompt = generated tokens / wall time. A configuration's throughput is
the mean over prompts, and a speed-up is a ratio of such means; this is how
vispec/evaluation/speed.py computes ViSpec's numbers. Comparisons between
configurations are paired by prompt (every prompt ran every configuration back to back).
"""

from dataclasses import dataclass

import numpy as np

from .store import config_key, parse_config_key

BASELINE = "baseline"


@dataclass
class Sweep:
    name: str
    rows: list
    keys: list  # every run key, in file order
    speed: dict  # key -> [n_prompts] tokens / second
    wall: dict
    n_out: dict
    cycles: dict  # ViSpec keys only
    default: str

    @property
    def n(self):
        return len(self.rows)

    @property
    def sample_ids(self):
        return [str(r["sample_id"]) for r in self.rows]

    @property
    def grid_keys(self):
        """ViSpec configurations without the A/A repeats."""
        return [k for k in self.keys if k != BASELINE and "#" not in k]

    @property
    def aa_keys(self):
        return [k for k in self.keys if k.startswith(self.default + "#")]

    def depths(self):
        return sorted({parse_config_key(k)[0] for k in self.grid_keys})

    def sizes(self):
        return sorted({parse_config_key(k)[1] for k in self.grid_keys})


def load_sweep(name, rows, default_depth=3, default_total_token=30):
    if not rows:
        raise ValueError(f"{name}: empty sweep")
    keys = list(rows[0]["runs"])
    rows = [r for r in rows if set(r["runs"]) == set(keys)]
    arr = lambda key, field: np.array([r["runs"][key][field] for r in rows], dtype=np.float64)
    wall = {k: arr(k, "wall") for k in keys}
    n_out = {k: arr(k, "n_out") for k in keys}
    speed = {k: n_out[k] / wall[k] for k in keys}
    cycles = {k: arr(k, "cycles") for k in keys if k != BASELINE}
    return Sweep(name, rows, keys, speed, wall, n_out, cycles,
                 config_key(default_depth, default_total_token))


# --------------------------------------------------------------------------- comparisons
def ratio_of_means(a, b):
    return float(a.mean() / b.mean())


def bootstrap_ratio(a, b, n_boot=2000, seed=0, alpha=0.05):
    """Percentile interval of mean(a) / mean(b), resampling prompts (paired)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    ratios = a[idx].mean(axis=1) / b[idx].mean(axis=1)
    lo, hi = np.quantile(ratios, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def config_table(sw, n_boot=2000, seed=0):
    """One row per ViSpec configuration."""
    base = sw.speed.get(BASELINE)
    ref = sw.speed[sw.default]
    out = []
    for key in sw.grid_keys:
        d, n, _ = parse_config_key(key)
        s = sw.speed[key]
        lo, hi = bootstrap_ratio(s, ref, n_boot, seed) if key != sw.default else (1.0, 1.0)
        out.append({
            "config": key, "depth": d, "total_token": n,
            "tokens_per_s": float(s.mean()),
            "tokens_per_s_aggregate": float(sw.n_out[key].sum() / sw.wall[key].sum()),
            "speedup_vs_baseline": ratio_of_means(s, base) if base is not None else None,
            "gain_vs_default_pct": 100 * (ratio_of_means(s, ref) - 1),
            "gain_ci_lo_pct": 100 * (lo - 1), "gain_ci_hi_pct": 100 * (hi - 1),
            "tokens_per_cycle": float(sw.n_out[key].sum() / sw.cycles[key].sum()),
            "cycles_per_prompt": float(sw.cycles[key].mean()),
            # share of prompts on which this configuration beats the default
            "win_rate_vs_default": float((s > ref).mean()),
        })
    return out


def aa_noise(sw):
    """Timing noise from the repeated default configuration (same settings, same prompts)."""
    if not sw.aa_keys:
        return None
    ref = sw.speed[sw.default]
    out = []
    for key in sw.aa_keys:
        rep = sw.speed[key]
        per_prompt = rep / ref - 1
        out.append({
            "repeat": key,
            "ratio_of_means_pct": 100 * (ratio_of_means(rep, ref) - 1),
            "per_prompt_std_pct": 100 * float(per_prompt.std(ddof=1)) if sw.n > 1 else 0.0,
            "per_prompt_abs_median_pct": 100 * float(np.median(np.abs(per_prompt))),
        })
    return out


def best_config(sw, subset=None, keys=None):
    """Configuration with the highest mean throughput on the given prompts."""
    keys = keys or sw.grid_keys
    sel = slice(None) if subset is None else subset
    means = [sw.speed[k][sel].mean() for k in keys]
    return keys[int(np.argmax(means))]


def cross_fitted_best_gain(sw, n_folds=5, repeats=20, seed=0):
    """Gain of "tune one fixed configuration on this dataset", without the winner's curse.

    The best of many noisy configurations looks better than it is on the prompts it was
    chosen on. Here it is chosen on the training folds and scored on the held-out fold.
    """
    rng = np.random.default_rng(seed)
    n = sw.n
    n_folds = max(2, min(n_folds, n))
    ref = sw.speed[sw.default]
    num, den, picks = [], [], {}
    for _ in range(repeats):
        perm = rng.permutation(n)
        for f in range(n_folds):
            test = perm[f::n_folds]
            train = np.setdiff1d(perm, test)
            key = best_config(sw, train)
            picks[key] = picks.get(key, 0) + 1
            num.append(sw.speed[key][test].sum())
            den.append(ref[test].sum())
    total = sum(picks.values())
    return {
        "gain_vs_default_pct": 100 * (float(np.sum(num) / np.sum(den)) - 1),
        "picked": {k: v / total for k, v in sorted(picks.items(), key=lambda kv: -kv[1])},
    }


def transfer_matrix(sweeps):
    """gain[X][Y]: gain over the default on dataset Y when using the configuration that is best on X.

    For X != Y the choice is independent of Y's prompts, so the number is unbiased; the
    diagonal uses the cross-fitted estimate.
    """
    names = list(sweeps)
    best = {x: best_config(sweeps[x]) for x in names}
    out = {}
    for x in names:
        out[x] = {}
        for y in names:
            sy = sweeps[y]
            if x == y:
                out[x][y] = cross_fitted_best_gain(sy)["gain_vs_default_pct"]
            elif best[x] in sy.speed:
                out[x][y] = 100 * (ratio_of_means(sy.speed[best[x]], sy.speed[sy.default]) - 1)
            else:
                out[x][y] = None
    return {"best": best, "gain_pct": out}


def global_best(sweeps):
    """One configuration for all datasets: highest geometric-mean gain over the default.

    Also the leave-one-dataset-out version: chosen on the other datasets, scored on the
    one left out (what "a well tuned fixed ViSpec" achieves on unseen data).
    """
    names = list(sweeps)
    common = [k for k in sweeps[names[0]].grid_keys if all(k in sweeps[n].speed for n in names)]

    def log_gain(name, key):
        sw = sweeps[name]
        return np.log(ratio_of_means(sw.speed[key], sw.speed[sw.default]))

    def pick(datasets):
        score = [np.mean([log_gain(n, k) for n in datasets]) for k in common]
        return common[int(np.argmax(score))]

    key = pick(names)
    out = {"config": key, "gain_pct": {n: 100 * (np.exp(log_gain(n, key)) - 1) for n in names}}
    if len(names) > 1:
        loo = {}
        for held in names:
            k = pick([n for n in names if n != held])
            loo[held] = {"config": k, "gain_pct": 100 * (np.exp(log_gain(held, k)) - 1)}
        out["leave_one_dataset_out"] = loo
    return out


def naive_per_prompt_oracle(sw):
    """Best configuration per prompt, picked and scored on the same single measurement.

    Biased upwards by timing noise; kept only to compare with the simulated oracle.
    """
    stack = np.stack([sw.speed[k] for k in sw.grid_keys])
    return 100 * (float(stack.max(axis=0).mean() / sw.speed[sw.default].mean()) - 1)


# --------------------------------------------------------------------------- acceptance
def accept_histogram(sw, key):
    """Share of cycles by number of accepted draft tokens (0 .. depth + 1)."""
    d = parse_config_key(key)[0]
    counts = np.zeros(d + 2, dtype=np.int64)
    for row in sw.rows:
        acc = np.asarray(row["runs"][key]["accept"], dtype=np.int64)
        if len(acc) > 1:
            acc = acc[:-1]  # the last cycle is cut short by EOS / the token cap
        counts += np.bincount(np.clip(acc, 0, d + 1), minlength=d + 2)
    return counts / max(counts.sum(), 1)


def waste_and_saturation(sw):
    """Per depth (at the default size): share of cycles with nothing accepted / everything accepted."""
    n = parse_config_key(sw.default)[1]
    out = []
    for d in sw.depths():
        key = config_key(d, n)
        if key not in sw.speed:
            continue
        hist = accept_histogram(sw, key)
        out.append({"depth": d, "total_token": n, "share_zero_accepted": float(hist[0]),
                    "share_full_depth": float(hist[-1]),
                    "mean_accepted": float((hist * np.arange(len(hist))).sum())})
    return out


def output_consistency(sw):
    """At temperature 0 every configuration should produce the target's greedy output."""
    multi = sum(len(r["outputs"]) > 1 for r in sw.rows)
    vs_base = None
    if BASELINE in sw.keys:
        vs_base = sum(r["runs"][BASELINE]["out"] != r["runs"][sw.default]["out"] for r in sw.rows)
    return {"prompts": sw.n, "prompts_with_differing_outputs": int(multi),
            "default_differs_from_baseline": None if vs_base is None else int(vs_base)}
