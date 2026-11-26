#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Legal WMMA macro tiles on gfx115x from hardware limits (TensileLite formulas, f32 accumulate, 2-byte inputs).
MT0 = 16*a*g0, MT1 = 16*b*g1; a,b = MIWaveTile, g0,g1 = MIWaveGroup in {1,2,4}; waves W = g0*g1.
VGPR/wave = 8ab (acc) + 8(a+b)*NB (A,B from LDS) + (a*g0+b*g1)*DU/(4W) (global->LDS staging) + MISC <= 256.
LDS/workgroup >= 2*DU*(MT0+MT1) bytes (one buffer, no pad) <= 65536.
Occupancy per WGP (4 SIMDs, 16 waves/SIMD, VGPR file F per SIMD, LDS pool 131072)."""
import sys, math, collections
F = {"gfx1151": 1536, "gfx1150": 1024}[sys.argv[1] if len(sys.argv) > 1 else "gfx1151"]
MISC, MAXV, MAXLDS, POOL = 12, 256, 65536, 131072
def vgpr(a, b, g0, g1, du, nb=1):
    return 8*a*b + 8*(a+b)*nb + math.ceil((a*g0+b*g1)*du/(4*g0*g1)) + MISC
def lds(a, b, g0, g1, du, bufs=1):
    return bufs*2*du*16*(a*g0+b*g1)
def occ(v, l, W):
    v8 = math.ceil(v/8)*8; gran = F//64; w = math.ceil(W/4)
    ov = min(F // (math.ceil(v8/gran)*gran*w), 16//w)
    ol = POOL // (min(l+1023, POOL) & ~1023)
    return min(ov, ol)
legal = collections.defaultdict(list)
for g0 in (1, 2, 4):
    for g1 in (1, 2, 4):
        for a in range(1, 33):
            for b in range(1, 33):
                for du in (16, 32, 64, 128):
                    v, l = vgpr(a, b, g0, g1, du), lds(a, b, g0, g1, du)
                    if v <= MAXV and l <= MAXLDS:
                        legal[(16*a*g0, 16*b*g1)].append((g0*g1, a, b, du, v, l, occ(v, l, g0*g1)))
mts = sorted(legal)
print("legal MT count:", len(mts), " configs:", sum(len(x) for x in legal.values()))
print("max MT0:", max(m for m, _ in mts), " max MT1:", max(n for _, n in mts), " max area:", max(m*n for m, n in mts))
print("max a*b per wave:", max(a*b for x in legal.values() for (_, a, b, *_r) in x))
for W in (1, 2, 4, 8, 16):
    s = {mt for mt, x in legal.items() if any(c[0] == W for c in x)}
    if s: print(f"waves {W:2d}: {len(s):4d} MTs, MT0 up to {max(m for m,_ in s)}, MT1 up to {max(n for _,n in s)}")
# full-device residency: waves resident per WGP = occ*W ; ideal = 4 SIMDs busy with >= 1 wave each
if len(sys.argv) > 2:
    m, n = map(int, sys.argv[2].split("x"))
    for c in sorted(legal.get((m, n), [])): print(c)
