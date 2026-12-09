"""Summarise the verifier's CEM / slope-rule searches on the four degenerate settings (read-only)."""
import json

V = "/ceph_data/jsh030809/SD-RL/results/2026-12-08_vispec_rl_review/e2b_coupling/verify"


def main():
    for s in ("additive_S10", "hidden_S10", "additive_S20", "hidden_S20"):
        d = json.load(open(f"{V}/search_{s}.json"))
        print(s, "slope", d["slope_aware_rule"], "plain val", round(d["plain_rule_val"], 5))
        for r in d["cem_runs"]:
            c = r["curve"]
            print("   cem seed", r["best"]["seed"], "sel gen", r["best"]["gen"], "val", round(r["best"]["val"], 5),
                  "| train-best fit gen0/last", round(c[0][1], 4), round(c[-1][1], 4),
                  "| val(mean) max over gens", round(max(x[2] for x in c), 5), "last", round(c[-1][2], 5))


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("JSH")
    main()
