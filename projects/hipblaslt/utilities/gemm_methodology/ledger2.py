#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""ledger2.py <logic.yaml> <tcl out dir> <campaign> [side] [--csv out.csv]: loss ledger of a library-pick campaign.

For every shape: the kernel the library ran, its measured time, the roofline, and the terms of the counted model
(cmodel.py) as a share of the measured time. The terms sum to the modeled time; `unexplained` is measured - modeled.
Run with orun.sh (needs the Origami bindings only to read the kernels' occupancy)."""
import csv, glob, statistics, sys
import cmodel, oeval

TERMS = ("wmma", "edge", "memory", "rounds", "alone", "dram", "epilogue", "store", "floor")


def rows_of(campaign, side="A"):
    for f in glob.glob(f"/scratch/rogarcia/fleet/{campaign}/master/results/*/*/*/{side}.csv"):
        for r in csv.DictReader(open(f)):
            if r["status"] == "ok":
                yield r


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out_csv = sys.argv[sys.argv.index("--csv") + 1] if "--csv" in sys.argv else None
    if out_csv: args.remove(out_csv)
    cfgs = oeval.load(args[0], args[1])
    side = args[3] if len(args) > 3 else "A"
    led, skipped = [], 0
    for r in rows_of(args[2], side):
        try:
            k = oeval.key_of(r["solution"])
        except AttributeError:
            skipped += 1; continue
        if k not in cfgs:
            skipped += 1; continue
        if r["us_min"] and float(r["us"]) > 100 and float(r["us_p90"]) / float(r["us_min"]) > 1.5:
            skipped += 1; continue  # bimodal series (board problem)
        M, N, K, us = int(r["M"]), int(r["N"]), int(r["K"]), float(r["us"])
        q = -(-2 * K // 128); sa = (q if q % 2 else q + 1) * 128
        t = cmodel.terms(M, N, K, k, cfgs[k][1][0], stride_a=sa)
        led.append(dict(M=M, N=N, K=K, kernel=f"MT{k[0]}x{k[1]}x{k[2]}_{k[3]}x{k[4]}", occ=cfgs[k][1][0], us=us,
                        roof=cmodel.roofline_us(M, N, K), model=sum(t.values()), **t))
    led.sort(key=lambda x: (x["N"], x["M"], x["K"]))
    print(f"{len(led)} shapes ({skipped} skipped: kernel not of this logic, or bimodal)")
    pct = lambda x, q: 100.0 * x[q] / x["us"]
    for x in led:
        print(f"{x['M']:6d}x{x['N']:5d}x{x['K']:6d} {x['kernel']:18s} occ{x['occ']:2d} {x['us']:9.1f} us {100*x['roof']/x['us']:5.1f}% roof | "
              + " ".join(f"{q[:4]} {pct(x, q):5.1f}" for q in TERMS) + f" | unexpl {100*(x['us']-x['model'])/x['us']:6.1f}")
    med = lambda f: statistics.median(f(x) for x in led)
    print("\nmedian over shapes: % of roofline", round(med(lambda x: 100 * x["roof"] / x["us"]), 1),
          {q: round(med(lambda x: pct(x, q)), 1) for q in TERMS}, "unexplained", round(med(lambda x: 100 * (x["us"] - x["model"]) / x["us"]), 1))
    un = sorted(abs(x["us"] - x["model"]) / x["us"] for x in led)
    print(f"|unexplained| <= 10%: {sum(u <= 0.10 for u in un)} of {len(un)}; <= 20%: {sum(u <= 0.20 for u in un)}; p90 {100*un[9*len(un)//10]:.1f}%")
    if out_csv:
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(led[0])); w.writeheader(); w.writerows(led)


if __name__ == "__main__":
    main()
