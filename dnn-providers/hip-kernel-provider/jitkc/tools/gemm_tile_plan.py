#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Macro-tile planner for std.block.gemm on CDNA: which workgroup tiles (power-of-two or not: 144, 160, 224, 288 ...)
fill a GPU's compute units in as few rounds as possible for given GEMM shapes, within the target's LDS and register
budgets. No GPU; a catalog-building aid, not a run-time selector.

  gemm_tile_plan.py --arch gfx942 --dtype f16 --shape M,N,K[,batch] [--shape ...] [--cus 304] [--top 5] [--json]
  gemm_tile_plan.py --arch gfx950 --dtype bf16 --shapes shapes.json        # [{"M":..,"N":..,"K":..,"batch":..}, ...]

For each shape, every candidate tile bm x bn (multiples of the atom's M / N times the waves; 4 or 8 waves) at bk 32
and 1 or 2 LDS stages is checked against
  - LDS: (bm + bn) x (bk + 8) x element bytes x stages <= the target's LDS (std.block.gemm's pad-8 tiles);
  - registers, std.block.gemm's estimate (block/gemm.lua reg_need): accumulators tm x tn x acc_slots, plus two K steps
    of fragments, two tiles of copy-plan loads and 48. Accumulators past what the arch VGPRs leave go to AGPRs
    (std.block.gemm acc = "agpr" or "auto": up to 256 AGPRs on gfx90a / gfx942 / gfx950, a unified file of 512 per
    lane, 256 of them arch VGPRs); every other register stays in the 256 arch VGPRs;
and scored by
  fill   = useful outputs / (rounds x CUs x bm x bn), rounds = ceil(tiles / CUs) (one workgroup a CU: the tiles this
           planner proposes take most of a CU's registers or LDS)
  reuse  = bm x bn / (bm + bn): output elements per operand element read into LDS a K step (larger: fewer LDS and
           global bytes per MFMA).
Rank: fill (to 0.01), then reuse, then fewer accumulators. The output names the knobs (bm, bn, wm, wn, stages, acc)
and the reason; the planner never runs a kernel, so a proposed tile is a candidate to time, not a result.
CU counts (--cus overrides): MI355X (gfx950) 256, MI325X / MI300X (gfx942) 304, MI210 (gfx90a) 104, MI100 (gfx908)
120 (product specifications, SOURCED).
"""
import argparse
import json
import math
import sys

ARCH = {
    # lds bytes, arch VGPRs, AGPRs for accumulators (0: none beyond the VGPRs), CUs, double-K 16-bit atom
    "gfx908": {"lds": 65536, "vgpr": 256, "agpr": 256, "cus": 120, "wide": False},
    "gfx90a": {"lds": 65536, "vgpr": 256, "agpr": 256, "cus": 104, "wide": False},
    "gfx942": {"lds": 65536, "vgpr": 256, "agpr": 256, "cus": 304, "wide": False},
    "gfx950": {"lds": 163840, "vgpr": 256, "agpr": 256, "cus": 256, "wide": True},
}
ESZ = {"f16": 2, "bf16": 2, "f32": 4}


def atoms(arch, dtype):
    """(name, m, n, k, acc_slots, fragment bytes) of the atoms std.block.gemm runs for this element type."""
    if dtype == "f32":
        return [("16x16x4", 16, 16, 4, 4, 4), ("32x32x2", 32, 32, 2, 16, 4)]
    if ARCH[arch]["wide"]:
        return [("32x32x16", 32, 32, 16, 16, 16), ("16x16x32", 16, 16, 32, 4, 16)]
    return [("32x32x8", 32, 32, 8, 16, 8), ("16x16x16", 16, 16, 16, 4, 8)]


def candidates(arch, dtype, bk=32, sizes=None):
    a = ARCH[arch]
    es = ESZ[dtype]
    sizes = sizes or [64, 96, 128, 144, 160, 192, 224, 256, 288, 320, 384, 512]
    out = []
    for name, m, n, k, slots, fbytes in atoms(arch, dtype):
        if bk % k:
            continue
        for wm, wn in ((1, 4), (2, 2), (4, 1), (2, 4), (4, 2)):
            for bm in sizes:
                for bn in sizes:
                    if bm % (m * wm) or bn % (n * wn):
                        continue
                    tm, tn = bm // (m * wm), bn // (n * wn)
                    nt = 64 * wm * wn
                    vec = 16 // es
                    chunks = -(-(bm * bk // vec) // nt) + -(-(bn * bk // vec) // nt)
                    acc = tm * tn * slots
                    other = 2 * (tm + tn) * (fbytes // 4) + 2 * chunks * 4 + 48
                    if acc + other <= a["vgpr"]:
                        accf = "vgpr"
                    elif acc <= a["agpr"] and other <= a["vgpr"]:
                        accf = "agpr"
                    else:
                        continue
                    for stages in (2, 1):
                        lds = (bm + bn) * (bk + 8) * es * stages
                        if lds <= a["lds"]:
                            out.append(
                                {
                                    "atom": name,
                                    "bm": bm,
                                    "bn": bn,
                                    "bk": bk,
                                    "wm": wm,
                                    "wn": wn,
                                    "stages": stages,
                                    "acc": accf,
                                    "acc_regs": acc,
                                    "other_regs": other,
                                    "lds": lds,
                                }
                            )
                            break
    return out


def plan(arch, dtype, shape, cus, top):
    M, N, batch = shape["M"], shape["N"], shape.get("batch", 1)
    rows = []
    for c in candidates(arch, dtype):
        tiles = math.ceil(M / c["bm"]) * math.ceil(N / c["bn"]) * batch
        rounds = math.ceil(tiles / cus)
        fill = (M * N * batch) / (rounds * cus * c["bm"] * c["bn"])
        reuse = c["bm"] * c["bn"] / (c["bm"] + c["bn"])
        rows.append(
            dict(
                c,
                tiles=tiles,
                rounds=rounds,
                fill=round(fill, 3),
                reuse=round(reuse, 1),
            )
        )
    rows.sort(key=lambda r: (-round(r["fill"], 2), -r["reuse"], r["acc_regs"]))
    return rows[:top]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arch", required=True, choices=sorted(ARCH))
    ap.add_argument("--dtype", default="f16", choices=sorted(ESZ))
    ap.add_argument("--shape", action="append", default=[], help="M,N,K[,batch]")
    ap.add_argument("--shapes", help="JSON list of {M, N, K, batch}")
    ap.add_argument("--cus", type=int)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    shapes = []
    for s in a.shape:
        v = [int(x) for x in s.split(",")]
        shapes.append(
            {"M": v[0], "N": v[1], "K": v[2], "batch": v[3] if len(v) > 3 else 1}
        )
    if a.shapes:
        shapes += json.load(open(a.shapes))
    if not shapes:
        ap.error("give --shape or --shapes")
    cus = a.cus or ARCH[a.arch]["cus"]
    res = [{"shape": s, "plan": plan(a.arch, a.dtype, s, cus, a.top)} for s in shapes]
    if a.json:
        json.dump(
            {"arch": a.arch, "dtype": a.dtype, "cus": cus, "results": res},
            sys.stdout,
            indent=1,
        )
        print()
        return
    for r in res:
        s = r["shape"]
        print(
            "%s %s M=%d N=%d K=%d batch=%d (%d CUs)"
            % (a.arch, a.dtype, s["M"], s["N"], s["K"], s.get("batch", 1), cus)
        )
        for p in r["plan"]:
            print(
                "  %3dx%-3d bk%d %s waves %dx%d stages %d acc %-4s | tiles %6d rounds %3d fill %.3f reuse %5.1f "
                "regs %d+%d lds %d"
                % (
                    p["bm"],
                    p["bn"],
                    p["bk"],
                    p["atom"],
                    p["wm"],
                    p["wn"],
                    p["stages"],
                    p["acc"],
                    p["tiles"],
                    p["rounds"],
                    p["fill"],
                    p["reuse"],
                    p["acc_regs"],
                    p["other_regs"],
                    p["lds"],
                )
            )


if __name__ == "__main__":
    main()
