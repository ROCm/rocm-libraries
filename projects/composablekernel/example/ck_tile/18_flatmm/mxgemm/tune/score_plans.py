#!/usr/bin/env python3
"""Scores the plan helper (choose_mx_moe_layer_plan, a4w4) against a plan sweep, and searches for a refit.

usage: ./score_plans.py [--dir DIR] [--grid N] [--ref DIR]
  --dir   directory with plan_sweep_fp4xfp4.log and plan_holdout_fp4xfp4.log (default: .)
  --grid  resident grid of the persistent kernel = CUs x workgroups per CU (default: 96 x 3 = 288;
          the reference machine has 256 x 3 = 768)
  --ref   also print each plan's time on this machine relative to the reference sweep

Regret = time of the picked plan / time of the fastest of the four plans - 1.
Shape E is held out: not used to fit, only to check.
"""
import argparse
import itertools
import os
import statistics

PLANS = ["A2", "AP", "S2", "SP"]  # atomic / per-slot x two kernels / persistent
NAME = {"A2": "atomic, two kernels", "AP": "atomic, persistent",
        "S2": "per-slot, two kernels", "SP": "per-slot, persistent"}
SHAPES = {"A": (128, 8, 2048, 768), "B": (8, 2, 4096, 7168), "C": (64, 6, 2048, 1280),
          "D": (32, 4, 4096, 1536), "E": (256, 8, 7168, 2048), "F": (16, 4, 2048, 1024),
          "G": (64, 8, 4096, 4096)}
ORDER = "ACDBFGE"


def load(path):
    d = {}
    if os.path.exists(path):
        for line in open(path):
            body, _, note = line.partition("#")
            f = body.split()
            if "busy" in note and f and f[0] in SHAPES:
                print(f"warning: {' '.join(f[:2])} was timed while another process used the GPU pair")
            if len(f) == 6 and f[0] in SHAPES:
                if "-" in f[2:]:
                    PARTIAL.append(f"{f[0]} {f[1]}")  # a sweep of some plans only (--plans)
                    continue
                try:
                    d[(f[0], int(f[1]))] = [float(x) for x in f[2:]]
                except ValueError:
                    print(f"skipped (missing time): {line.strip()}")
    return d


PARTIAL = []


# MxMoeLayerPlanParams in its order: atomic_max_pairs, persistent_grid_div, persistent_max_experts,
# per_slot_persistent_min_pairs, per_slot_persistent_max_experts, per_slot_persistent_min_inter.
DEFAULT = (1536, 16, 8, 2048, 8, 7168)


def make_rule(grid, split=DEFAULT[0], wave=DEFAULT[1], e_ap=DEFAULT[2], pairs_sp=DEFAULT[3],
              e_sp=DEFAULT[4], i_sp=DEFAULT[5]):
    """choose_mx_moe_layer_plan with the thresholds of MxMoeLayerPlanParams as parameters."""
    def rule(s, t):
        e, k, h, i = SHAPES[s]
        pairs = t * k
        if pairs <= split:
            tasks = (min(e, pairs) + pairs // 32) * (2 * i // 256 + h // 256)
            return "AP" if (e <= e_ap or wave * tasks <= grid) else "A2"
        return "SP" if (pairs >= pairs_sp and (e <= e_sp or i >= i_sp)) else "S2"
    return rule


def regrets(d, rule):
    return {k: d[k][PLANS.index(rule(*k))] / min(d[k]) - 1 for k in d}


def summary(r):
    return (max(r.values()), sum(r.values()) / len(r)) if r else (0.0, 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=".")
    ap.add_argument("--grid", type=int, default=96 * 3)
    ap.add_argument("--ref", default=None)
    a = ap.parse_args()
    fit = load(os.path.join(a.dir, "plan_sweep_fp4xfp4.log"))
    ho = load(os.path.join(a.dir, "plan_holdout_fp4xfp4.log"))
    if PARTIAL:
        print(f"{len(PARTIAL)} point(s) not scored: timed with some of the four plans only (--plans)")
    if not fit:
        raise SystemExit("nothing to score: " + ("scoring needs all four plans timed" if PARTIAL else
                         "no sweep log yet (the logs are written when sweep.py finishes)"))
    alld = {**fit, **ho}

    print("Fastest plan per point (and how much slower the runner-up is):")
    toks = sorted({t for _, t in alld})
    print("shape " + "".join(f"{t:>10}" for t in toks))
    for s in ORDER:
        cells = []
        for t in toks:
            v = alld.get((s, t))
            if not v:
                cells.append(f"{'':>10}")
                continue
            b = min(range(4), key=lambda j: v[j])
            cells.append(f"{PLANS[b]} {(sorted(v)[1] / v[b] - 1) * 100:4.1f}%".rjust(10))
        print(f"{s:>5} " + "".join(cells))

    rule = make_rule(a.grid)
    rf, rh = regrets(fit, rule), regrets(ho, rule)
    w, m = summary(rf)
    print(f"\nCurrent thresholds, grid {a.grid}: fit worst {w * 100:.1f}%, mean {m * 100:.2f}% "
          f"({len(rf)} points)", end="")
    if rh:
        hw, hm = summary(rh)
        print(f"; hold-out E worst {hw * 100:.1f}%, mean {hm * 100:.2f}% ({len(rh)} points)")
    else:
        print()
    bad = sorted(((v, k) for k, v in {**rf, **rh}.items() if v > 0.02), reverse=True)
    for v, (s, t) in bad:
        tv = alld[(s, t)]
        print(f"  {s} {t:>4} tokens: picks {NAME[rule(s, t)]}, {v * 100:.1f}% slower than "
              f"{NAME[PLANS[tv.index(min(tv))]]}")
    print("(Defaults fitted: 96 CUs worst 14.0%, mean 0.80%, hold-out 10.5%; "
          "256 CUs worst 11.4%, mean 0.97%, hold-out 0.0%.)")

    # Refit: same rule family, thresholds free; rank by worst then mean regret on the fit shapes.
    res = []
    splits = [128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192]
    for p in itertools.product(splits, [1, 2, 4, 8, 16], [0, 8, 16],
                               [512, 1024, 2048, 4096, 10 ** 9], [0, 8, 16, 32, 64], [2048, 4096, 7168, 10 ** 9]):
        w2, m2 = summary(regrets(fit, make_rule(a.grid, *p)))
        res.append((round(w2, 4), round(m2, 5), p))
    res.sort()
    print("\nBest refits, as -plan_params (atomic_max_pairs, persistent_grid_div, persistent_max_experts, "
          "per_slot_persistent_min_pairs, per_slot_persistent_max_experts, per_slot_persistent_min_inter):")
    for w2, m2, p in res[:8]:
        hw, _ = summary(regrets(ho, make_rule(a.grid, *p)))
        print(f"  {p}: fit worst {w2 * 100:.1f}%, mean {m2 * 100:.2f}%; hold-out worst {hw * 100:.1f}%")
    print(f"  defaults: {DEFAULT}")

    if a.ref:
        ref = {**load(os.path.join(a.ref, "plan_sweep_fp4xfp4.log")),
               **load(os.path.join(a.ref, "plan_holdout_fp4xfp4.log"))}
        common = [k for k in alld if k in ref]
        print(f"\nThis machine / reference, layer time ({len(common)} points; above 1 = slower here):")
        for j, p in enumerate(PLANS):
            r = [alld[k][j] / ref[k][j] for k in common]
            print(f"  {NAME[p]:<22} median {statistics.median(r):.2f}x  (min {min(r):.2f}x, max {max(r):.2f}x)")


if __name__ == "__main__":
    main()
