#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""ideal12.py <logic.yaml> <assembly dir> <out.csv> [K...]: one ideal shape per kernel of a logic file, with the kernel
named in the `sol` column (pin_runner --mode all then times only that kernel on that shape).

Ideal shape = whole tiles and one whole device round: rows = m * i, tokens = n * j, i * j = 20 * occ, with tokens >= 512
when a factorization allows it (the first j that divides the round). occ = workgroups resident on a WGP =
min(LDS: 131072 // roundup(LdsNumBytes, 1024), VGPR: 1536 // (roundup(vgprs, 24) * ceil(W / 4)), 16 // ceil(W / 4)), the
VGPR count read from the kernel's assembly (.amdhsa_next_free_vgpr)."""
import glob, math, re, sys, yaml

logic, asm, out = sys.argv[1:4]
KS = [int(x) for x in sys.argv[4:]] or [576, 2112, 8256]
vg = {}
for f in glob.glob(asm + "/*.s"):
    s = open(f).read(400000)
    m = re.search(r"^\.amdhsa_kernel (\S+)", s, re.M); v = re.search(r"\.amdhsa_next_free_vgpr (\d+)", s)
    if m and v: vg[m.group(1)] = int(v.group(1))
d = yaml.load(open(logic), Loader=yaml.CSafeLoader)
sols = d["Solutions"] if isinstance(d, dict) else d[5]
rows, info = [], []
for s in sols:
    m, n, du, W = s["MacroTile0"], s["MacroTile1"], s["DepthU"], s["NumThreads"] // 32
    a, b = s["MIWaveTile"]; g0, g1 = s["MIWaveGroup"]
    name = s.get("SolutionNameMin") or s.get("KernelNameMin")
    v = vg.get(s.get("KernelNameMin") or name) or vg.get(name)
    if v is None:
        cand = [x for k, x in vg.items() if f"_MT{m}x{n}x{du}_" in k and f"MIWT{a}_{b}" in k]
        v = cand[0] if len(set(cand)) == 1 else None
    ws = math.ceil(W / 4)
    occ = max(1, min(131072 // (math.ceil(s["LdsNumBytes"] / 1024) * 1024), 1536 // (math.ceil((v or 256) / 24) * 24 * ws), 16 // ws))
    R = 20 * occ
    j = max(1, math.ceil(512 / n))
    while R % j: j += 1
    if j > R: j = R
    i = R // j
    sol = f"_MT{m}x{n}x{du}_&MIWT{a}_{b}_"
    info.append(dict(m=m, n=n, du=du, W=W, a=a, b=b, g0=g0, g1=g1, vgpr=v, lds=s["LdsNumBytes"], occ=occ, rows=m * i, tokens=n * j, sol=sol, name=name))
    for K in KS:
        rows.append((m * i, n * j, K, sol))
open(out, "w").write("rows,tokens,K,sol\n" + "".join("%d,%d,%d,%s\n" % r for r in rows))
import json; json.dump(info, open(out.replace(".csv", ".json"), "w"), indent=0)
print(len(info), "kernels,", len(rows), "points; without a VGPR count:", sum(x["vgpr"] is None for x in info),
      "; occupancy:", sorted({x["occ"] for x in info}), "; largest shape:", max((x["rows"] * x["tokens"], x["rows"], x["tokens"]) for x in info)[1:])
