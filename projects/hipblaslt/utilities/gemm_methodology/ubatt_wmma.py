#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""ubatt_wmma.py <campaign>: WMMA issue intervals (cycles) from the rocprofv3 thread trace of the wbank micro-benchmarks."""
import base64, csv, glob, gzip, json, statistics, sys
csv.field_size_limit(1 << 30)
for f in glob.glob(f"/scratch/rogarcia/fleet/{sys.argv[1]}/master/results/*/*/*/A.csv"):
    for r in csv.DictReader(open(f)):
        if not r.get("att"):
            print(r["bench"], r["grid"], r["status"], "no trace", (r.get("error") or "")[:200]); continue
        d = json.loads(gzip.decompress(base64.b64decode(r["att"])))
        code = sorted([c for c in d["code"] if not str(c[0]).startswith(";")], key=lambda c: c[2])
        loop = [c for c in code if c[6] > 100]
        w = [c[7] / c[6] for c in loop if c[0].startswith("v_wmma")]
        if not w: continue
        it = sum(c[7] + c[9] for c in loop) / loop[0][6]
        g = int(r["grid"]); wps = max(g / 80, 1); n = len(w)
        print(f'{r["bench"]:15s} grid {g:3d} clk {r["clk_med"]} {r["host"]}: {n} WMMAs per iteration; median wait {statistics.median(w[2:]):.2f} = {statistics.median(w[2:]) / wps:.2f} per SIMD; '
              f'iteration {it:.1f} cycles traced ({it / n / wps:.3f} per WMMA per SIMD), {float(r["ns_iter"]) * int(r["clk_med"]) / 1000:.1f} timed ({float(r["ns_iter"]) * int(r["clk_med"]) / 1000 / n / wps:.3f})')
