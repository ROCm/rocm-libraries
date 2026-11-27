#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""ideal12_report.py <campaign> [shapes json]: every kernel on its own ideal shape at the campaign's K values.
Per macro tile the best kernel at each K (% of the roofline: 43.0 TFLOPS, 238 GB/s), and the cost law of a round:
predicted over-roofline time = 2.97 us + (980 + 103 ab) SIMD cycles x waves per SIMD + 1.07% of the loop."""
import csv, glob, json, re, statistics, sys, collections
csv.field_size_limit(1 << 30)
camp = sys.argv[1]
info = {x["sol"]: x for x in json.load(open(sys.argv[2] if len(sys.argv) > 2 else "shapes/ideal12.json"))}
def roof(m, n, k): return max(2.0 * m * n * k / 43e6, (2.0 * k * (m + n) + 2.0 * m * n) / 238e3)
pts = {}
bad = collections.Counter()
for f in glob.glob(f"/scratch/rogarcia/fleet/{camp}/master/results/*/*/*/A.csv"):
    for r in csv.DictReader(open(f)):
        mt = re.search(r"_MT\d+x\d+x\d+_", r["solution"]); wt = re.search(r"MIWT\d+_\d+_", r["solution"])
        if not mt or not wt: bad["no name"] += 1; continue
        key = mt.group(0) + "&" + wt.group(0)
        if r["status"] != "ok": bad[r["status"]] += 1; continue
        if r["us_min"] and float(r["us_p90"]) / float(r["us_min"]) > 1.5: bad["p90/min > 1.5"] += 1; continue
        pts[(key, int(r["K"]))] = dict(us=float(r["us"]), host=r["host"], M=int(r["M"]), N=int(r["N"]))
Ks = sorted({k for _, k in pts})
print(f"{len(pts)} points ok; dropped: {dict(bad)}")
rows = []
for sol, x in info.items():
    if not all((sol, K) in pts for K in Ks): continue
    wps = x["occ"] * x["W"] / 4.0; ab = x["a"] * x["b"]
    rec = dict(x, wps=wps, ab=ab, host=pts[(sol, Ks[0])]["host"])
    for K in Ks:
        p = pts[(sol, K)]; rf = roof(p["M"], p["N"], K)
        law = 2.97 + (980 + 103 * ab) * max(wps, 1) / 2100.0 + 0.0107 * rf
        rec[f"p{K}"] = 100 * rf / p["us"]; rec[f"over{K}"] = p["us"] - rf; rec[f"law{K}"] = law
    rows.append(rec)
print(f"{len(rows)} kernels with every K; K = {Ks}")
for K in Ks:
    v = [r[f"p{K}"] for r in rows]
    print(f"K = {K}: kernels at >= 95%: {sum(x >= 95 for x in v)}; >= 90%: {sum(x >= 90 for x in v)}; median {statistics.median(v):.1f}; best {max(v):.1f}")
    d = [r[f"over{K}"] - r[f"law{K}"] for r in rows]
    print(f"   measured minus the cost law (us over the roofline): median {statistics.median(d):+.2f}, quartiles {statistics.quantiles(d, n=4)[0]:+.2f} / {statistics.quantiles(d, n=4)[2]:+.2f}")
best = {}
for r in rows:
    mt = (r["m"], r["n"])
    for K in Ks:
        if (mt, K) not in best or r[f"p{K}"] > best[(mt, K)][f"p{K}"]: best[(mt, K)] = r
mts = sorted({(r["m"], r["n"]) for r in rows})
print(f"{len(mts)} macro tiles; at >= 95% with their best kernel: " + ", ".join(f"K {K}: {sum(best[(mt, K)][f'p{K}'] >= 95 for mt in mts)}" for K in Ks))
if "-mt" in sys.argv:
    for mt in mts:
        print(f"MT{mt[0]}x{mt[1]}: " + "; ".join(f"K {K}: {best[(mt, K)][f'p{K}']:.1f}% (DU {best[(mt, K)]['du']}, {best[(mt, K)]['a']}x{best[(mt, K)]['b']} per wave, {best[(mt, K)]['W']} waves, wps {best[(mt, K)]['wps']:.1f}, {best[(mt, K)]['host'][-2:]})" for K in Ks))
json.dump(rows, open(f"ideal12_{camp}.json", "w"))
