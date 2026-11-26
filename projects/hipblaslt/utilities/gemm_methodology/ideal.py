#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""ideal.py <logic.yaml>... : ideal shapes of the kernels of logic files (gfx1151).

A kernel with macro tile m x n (weight rows x tokens), W waves per workgroup and o workgroups resident per WGP holds
R = 20 * o workgroups on the device. Ideal shape: rows = m * i, tokens = n * j with i * j = R * r (whole tiles, r whole
device rounds), at several K (multiples of DepthU and of 64 elements):
  compute-ideal: tokens >= 512, so flops / weight byte = tokens is above the device's 43.0e12 / 238e9 = 181;
  memory-ideal:  one tile of tokens (j = 1), weights much larger than the caches.
Occupancy o = min(LDS: 131072 // roundup(LdsNumBytes, 1024), VGPR: 1536 // (roundup(256, 24) * ceil(W / 4)), 16 // ceil(W / 4))
(VGPR count unknown from the logic file: 256 assumed, the worst case)."""
import math, sys, yaml

P_WGP, LDS_POOL, VFILE = 20, 131072, 1536
KS = tuple(int(x) for x in __import__("os").environ.get("IDEAL_KS", "512,2048,8192").split(","))


def kernels(path):
    d = yaml.load(open(path), Loader=yaml.CSafeLoader)
    for s in d[5]:
        w = s["NumThreads"] // 32
        ws = math.ceil(w / 4)
        o = min(LDS_POOL // (math.ceil(s["LdsNumBytes"] / 1024) * 1024), VFILE // (264 * ws), 16 // ws)
        yield dict(m=s["MacroTile0"], n=s["MacroTile1"], du=s["DepthU"], waves=w, occ=max(o, 1), lds=s["LdsNumBytes"], name=s["SolutionNameMin"])


def shapes(k, rounds=2):
    R = P_WGP * k["occ"]
    out = []
    j = max(1, math.ceil(512 / k["n"]))
    while (R * rounds) % j:      # i * j = R * rounds with integer i
        j += 1
    i = R * rounds // j
    out.append(("compute", k["m"] * i, k["n"] * j))
    out.append(("memory", k["m"] * R * rounds, k["n"]))
    return out


if __name__ == "__main__":
    seen, rows = set(), []
    for p in sys.argv[1:]:
        for k in kernels(p):
            key = (k["m"], k["n"], k["waves"], k["occ"])
            if key in seen:
                continue
            seen.add(key)
            for kind, r, t in shapes(k):
                for K in KS:
                    rows.append((r, t, K))
            print(f"# MT{k['m']}x{k['n']}x{k['du']} waves {k['waves']} occ/WGP {k['occ']} (LDS {k['lds']}): " + ", ".join(f"{kind} {r}x{t}" for kind, r, t in shapes(k)), file=sys.stderr)
    print("rows,tokens,K")
    for r in sorted(set(rows)):
        print("%d,%d,%d" % r)
