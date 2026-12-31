#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# tests/parity/conv_direct_fwd_flex_mfma_emit.py -- Python reference emitter
# for the gfx950 flattened-pixel implicit-GEMM MFMA direct forward parity
# harness. Selects one of N sampled spec configs by argv[1], builds the
# FwdFlexMfmaSpec, builds the kernel via build_fwd_flex_mfma(spec, arch=<cfg
# arch>) and prints the LLVM IR to stdout so it can be byte-compared with the C
# emitter conv_direct_fwd_flex_mfma_emit.c.
#
# The problem is N=2, 20x24, C=512, K=96 with the filter / padding / stride /
# dilation of the row. Config index map (gfx950 unless noted):
#   0  bf16, 3x3 s2 pad 1, bk 256, split_c 1
#   1  fp16, 3x3 s2 pad 1, bk 128, split_c 1
#   2  bf16, 1x1 s2, bk 256, split_c 2
#   3  fp16, 2x2 s2, bk 128, split_c 4
#   4  bf16, 3x3 dil 2 pad 2, bk 128, split_c 8
#   5  fp16, 3x3 dil 12 pad 12, bk 256, split_c 1
#   6  bf16, 1x3 dil 1x3 pad 0x3, bk 256, split_c 2
#   7  fp16, 7x1 pad 3x0, bk 128, split_c 1
#   8  bf16, 1x11 dil 1x3 pad 0x15, bk 128, split_c 2
#   9  fp16, 1x7 dil 1x3 pad 0x9, bk 256, split_c 4
#  10  bf16, 3x3 dil 24 pad 24, bk 256, split_c 8
#  11  bf16, 3x3 pad 1, bk 192
#  12  rejected by both engines: gfx942 (no 16-byte LDS DMA)
#  13  rejected by both engines: C = 96 (not a multiple of 64)
#  14  rejected by both engines: K = 100 (not a multiple of 8)
#  15  rejected by both engines: split_c 16 > C / 64
#  16  rejected by both engines: 7x7 (its offset table outgrows the LDS)
#  17  rejected by both engines: bk 96
#  18  bf16, 3x3 pad 1, bk 64
#  19  fp16, 3x3 s2 pad 1, bx 128, bk 128
#  20  bf16, 3x3 pad 1, xcd, kmaj
#  21  fp16, 3x3 pad 1, C = 200, c_tail
#  22  bf16, 3x3 pad 1, K = 36, k_tail, bk 64, split_c 2
#  23  fp16, 3x3 pad 1, C = 48, flat, bk 128
#  24  bf16, 3x3 pad 1, xt8, bk 128
#  25  fp16, 3x3 pad 1, groups 2 (C 64, K 72 per group), grp, bk 64
#  26  bf16, 3x3 pad 1, sw
#  27  fp16, 3x3 pad 1, wt, bk 192
#  28  bf16, 3x3 pad 1, wt, sw
#  29  bf16, 3x3 s2 pad 1 dgrad, C = K = 128, ds, wt, bk 128
#  30  fp16, 1x1 s2 dgrad, C = K = 128, ds, wt, zf, bk 128
#  31  bf16, 1x16 s8 pad 0x4 dgrad on a 1 x 64 dX, C = K = 128, ds, h1, wt, bk 128
#  32  bf16, 3x3 pad 1, cs 4 (bx 128, bk 128)
#  33  fp16, 3x3 pad 1, cs 4, wt, split_c 2
#  34  bf16, 3x3 pad 1, cs 2 (bx 128, bk 256)
#  35  fp16, 3x3 pad 1, cs 2, wt
#  36  rejected by both engines: zf without ds
#  37  bf16, 3x3 pad 1, xcd 2, sw, kmaj, bk 128
#  38  fp16, 3x3 pad 1, xcd 3, sw
#  39  fp16, 1x1 s2 dgrad, C = 256, K = 128, ds, wt, zf, zl 8, bx 128
#  40  bf16, 1x1 s2 dgrad, C = 256, K = 264, ds, wt, zf, zl 8, c_tail, bx 128
#  41  rejected by both engines: ds with cs 4
#  42  rejected by both engines: xcd 2 without sw
#  43  fp16, 3x3 pad 1, onchw
#  44  bf16, 3x3 pad 1, cs 2, onchw
#  45  fp16, 3x3 pad 1, rb 1
#  46  bf16, 3x3 pad 1, rb 2, bk 128
#  47  fp16, 3x3 pad 1, rb 3, wt, sw
#  48  bf16, 3x3 pad 1, sw, bk 128, cold_pf 1
#  49  fp16, 3x3 pad 1, sw, wt, bk 128, cold_pf 1, xcd
#  50  bf16, 3x3 s2 pad 1 dgrad, C = K = 128, ds, wt, bk 128, cold_pf 1
#  51  fp16, 3x3 s2 pad 1 dgrad, C = K = 128, ds, wt, bx 128, bk 128, cold_pf 2
#  52  fp16, 3x3 pad 1, split_c 2, spx
#  53  bf16, 3x3 pad 1, cs 2, hcw
#  54  fp16, 3x3 pad 1, pf 1
#  55  bf16, 3x3 pad 1, pf 2, split_c 2, bk 128
#  56  fp16, 3x3 pad 1, pf 3, wt, sw
#  57  bf16, 3x3 pad 1, pf 4, cs 4
#  58  fp16, 3x3 pad 1, pf 5, cs 2
#  59  bf16, 3x3 pad 1, pf 6, wt, bk 128
#  60  fp16, 3x3 pad 1, bx 192, bk 128
#  61  bf16, 3x3 pad 1, bx 192, bk 256, xt8
#  62  fp16, 3x3 pad 1, bx 192, bk 256, split_c 2, sw
#  63  rejected by both engines: rb 4
#  64  rejected by both engines: rb 2 with cs 2
#  65  rejected by both engines: onchw with split_c 2
#  66  rejected by both engines: cold_pf 2 on sw (ds only)
#  67  rejected by both engines: spx with split_c 1
#  68  rejected by both engines: hcw with cs 1
#  69  rejected by both engines: pf 7
#  70  rejected by both engines: bx 192 with cs 2
#  71  rejected by both engines: spx under ds (ds, wt, split_c 2)
#  72  rejected by both engines: flat under ds
#  73  rejected by both engines: k_tail under ds
#  74  rejected by both engines: cs 2 under ds
#  75  bf16, 3x3 s2 dgrad, C = 256, K = 128, ds, wt, xcd, kmaj, bx 128, bk 128
#  76  rejected by both engines: cold_pf INT_MAX under ds (before the LDS sum)
#  77  rejected by both engines: pf 1 under ds
#  78  rejected by both engines: bx 192 under ds
#  79  fp16, 3x3 pad 1, C = 200, bx 192, bk 256, c_tail
#  80  bf16, 3x3 s2 dgrad, C = 256, K = 128, ds, wt, bx 128, bk 256, cold_pf 1
#  81  fp16, 3x3 pad 1, bx 192, bk 128, sw, wt, cold_pf 1
from _emit_common import run_emit
from kernels.common.conv_direct_fwd_flex_mfma import (
    FwdFlexMfmaSpec,
    build_fwd_flex_mfma,
)
from kernels.common.conv_direct_grouped import DirectConvProblem

#: Configs whose refusal is pinned to its reason (run_diff.py expected_rejections).
_EXPECTED_REJECTIONS = {
    63: r"rb: 0\.\.3",
    64: r"rb 2: cs 1 only",
    65: r"onchw: cs 1 / 2 and split_c 1, no ds, grp or k_tail",
    66: r"cold_pf 2: ds only",
    67: r"spx: split_c > 1, cs 1, no ds, grp or xcd",
    68: r"hcw: cs 2 only",
    69: r"pf: 1 to 6, no ds; cs 1: no flat, grp, zl or spx",
    70: r"bx 192: cs 1 and bk 128 / 256 only, no ds, grp or zl",
    71: r"spx: split_c > 1, cs 1, no ds, grp or xcd",
    72: r"flat: no c_tail, wt, ds or cs",
    73: r"k_tail: no cs, wt or ds",
    74: r"cs 2: bx 128 and bk 256 only, no c_tail, ds or flat",
    76: r"cold_pf: 0, 1 or 2",
    77: r"pf: 1 to 6, no ds; cs 1: no flat, grp, zl or spx",
    78: r"bx 192: cs 1 and bk 128 / 256 only, no ds, grp or zl",
}


def _p(
    *,
    KH=3,
    KW=3,
    PAD=1,
    pad_w=-1,
    stride=1,
    dil=(1, 1),
    dtype="bf16",
    C=512,
    K=96,
    H=20,
    W=24,
    groups=1,
):
    return DirectConvProblem(
        N=2,
        H=H,
        W=W,
        groups=groups,
        cpg=C,
        kpg=K,
        KH=KH,
        KW=KW,
        PAD=PAD,
        pad_w=pad_w,
        stride=stride,
        dil_h=dil[0],
        dil_w=dil[1],
        dtype=dtype,
    )


def _spec(idx: int):
    S = FwdFlexMfmaSpec
    h = "fp16"
    cfgs = {
        0: (S(problem=_p(stride=2)), "gfx950"),
        1: (S(problem=_p(stride=2, dtype=h), bk=128), "gfx950"),
        2: (S(problem=_p(KH=1, KW=1, PAD=0, stride=2), split_c=2), "gfx950"),
        3: (
            S(problem=_p(KH=2, KW=2, PAD=0, stride=2, dtype=h), bk=128, split_c=4),
            "gfx950",
        ),
        4: (S(problem=_p(PAD=2, dil=(2, 2)), bk=128, split_c=8), "gfx950"),
        5: (S(problem=_p(PAD=12, dil=(12, 12), dtype=h)), "gfx950"),
        6: (S(problem=_p(KH=1, PAD=0, pad_w=3, dil=(1, 3)), split_c=2), "gfx950"),
        7: (S(problem=_p(KH=7, KW=1, PAD=3, pad_w=0, dtype=h), bk=128), "gfx950"),
        8: (
            S(problem=_p(KH=1, KW=11, PAD=0, pad_w=15, dil=(1, 3)), bk=128, split_c=2),
            "gfx950",
        ),
        9: (
            S(problem=_p(KH=1, KW=7, PAD=0, pad_w=9, dil=(1, 3), dtype=h), split_c=4),
            "gfx950",
        ),
        10: (S(problem=_p(PAD=24, dil=(24, 24)), split_c=8), "gfx950"),
        11: (S(problem=_p(), bk=192), "gfx950"),
        12: (S(problem=_p()), "gfx942"),
        13: (S(problem=_p(C=96)), "gfx950"),
        14: (S(problem=_p(K=100)), "gfx950"),
        15: (S(problem=_p(), split_c=16), "gfx950"),
        16: (S(problem=_p(KH=7, KW=7, PAD=3)), "gfx950"),
        17: (S(problem=_p(), bk=96), "gfx950"),
        18: (S(problem=_p(), bk=64), "gfx950"),
        19: (S(problem=_p(stride=2, dtype=h), bx=128, bk=128), "gfx950"),
        20: (S(problem=_p(), xcd=True, kmaj=True), "gfx950"),
        21: (S(problem=_p(C=200, dtype=h), c_tail=True), "gfx950"),
        22: (S(problem=_p(K=36), k_tail=True, bk=64, split_c=2), "gfx950"),
        23: (S(problem=_p(C=48, dtype=h), flat=True, bk=128), "gfx950"),
        24: (S(problem=_p(), xt8=True, bk=128), "gfx950"),
        25: (S(problem=_p(groups=2, C=64, K=72, dtype=h), grp=True, bk=64), "gfx950"),
        26: (S(problem=_p(), sw=True), "gfx950"),
        27: (S(problem=_p(dtype=h), wt=True, bk=192), "gfx950"),
        28: (S(problem=_p(), wt=True, sw=True), "gfx950"),
        29: (S(problem=_p(stride=2, C=128, K=128), ds=True, wt=True, bk=128), "gfx950"),
        30: (
            S(
                problem=_p(KH=1, KW=1, PAD=0, stride=2, C=128, K=128, dtype=h),
                ds=True,
                wt=True,
                zf=True,
                bk=128,
            ),
            "gfx950",
        ),
        31: (
            S(
                problem=_p(
                    KH=1, KW=16, PAD=0, pad_w=4, stride=8, C=128, K=128, H=1, W=64
                ),
                ds=True,
                h1=True,
                wt=True,
                bk=128,
            ),
            "gfx950",
        ),
        32: (S(problem=_p(), cs=4, bx=128, bk=128), "gfx950"),
        33: (
            S(problem=_p(dtype=h), cs=4, bx=128, bk=128, wt=True, split_c=2),
            "gfx950",
        ),
        34: (S(problem=_p(), cs=2, bx=128, bk=256), "gfx950"),
        35: (S(problem=_p(dtype=h), cs=2, bx=128, bk=256, wt=True), "gfx950"),
        36: (S(problem=_p(), zf=True), "gfx950"),
        37: (S(problem=_p(), bk=128, xcd=2, sw=True, kmaj=True), "gfx950"),
        38: (S(problem=_p(dtype=h), xcd=3, sw=True), "gfx950"),
        39: (
            S(
                problem=_p(KH=1, KW=1, PAD=0, stride=2, C=256, K=128, dtype=h),
                bx=128,
                wt=True,
                ds=True,
                zf=True,
                zl=8,
            ),
            "gfx950",
        ),
        40: (
            S(
                problem=_p(KH=1, KW=1, PAD=0, stride=2, C=256, K=264),
                bx=128,
                wt=True,
                ds=True,
                zf=True,
                zl=8,
                c_tail=True,
            ),
            "gfx950",
        ),
        41: (
            S(
                problem=_p(stride=2, C=128, K=128),
                ds=True,
                wt=True,
                cs=4,
                bx=128,
                bk=128,
            ),
            "gfx950",
        ),
        42: (S(problem=_p(), xcd=2), "gfx950"),
        43: (S(problem=_p(dtype=h), onchw=True), "gfx950"),
        44: (S(problem=_p(), cs=2, bx=128, bk=256, onchw=True), "gfx950"),
        45: (S(problem=_p(dtype=h), rb=1), "gfx950"),
        46: (S(problem=_p(), rb=2, bk=128), "gfx950"),
        47: (S(problem=_p(dtype=h), rb=3, wt=True, sw=True), "gfx950"),
        48: (S(problem=_p(), sw=True, bk=128, cold_pf=1), "gfx950"),
        49: (
            S(problem=_p(dtype=h), sw=True, wt=True, bk=128, cold_pf=1, xcd=True),
            "gfx950",
        ),
        50: (
            S(problem=_p(stride=2, C=128, K=128), ds=True, wt=True, bk=128, cold_pf=1),
            "gfx950",
        ),
        51: (
            S(
                problem=_p(dtype=h, stride=2, C=128, K=128),
                ds=True,
                wt=True,
                bx=128,
                bk=128,
                cold_pf=2,
            ),
            "gfx950",
        ),
        52: (S(problem=_p(dtype=h), split_c=2, spx=True), "gfx950"),
        53: (S(problem=_p(), cs=2, bx=128, bk=256, hcw=True), "gfx950"),
        54: (S(problem=_p(dtype=h), pf=1), "gfx950"),
        55: (S(problem=_p(), pf=2, split_c=2, bk=128), "gfx950"),
        56: (S(problem=_p(dtype=h), pf=3, wt=True, sw=True), "gfx950"),
        57: (S(problem=_p(), pf=4, cs=4, bx=128, bk=128), "gfx950"),
        58: (S(problem=_p(dtype=h), pf=5, cs=2, bx=128, bk=256), "gfx950"),
        59: (S(problem=_p(), pf=6, wt=True, bk=128), "gfx950"),
        60: (S(problem=_p(dtype=h), bx=192, bk=128), "gfx950"),
        61: (S(problem=_p(), bx=192, bk=256, xt8=True), "gfx950"),
        62: (S(problem=_p(dtype=h), bx=192, bk=256, split_c=2, sw=True), "gfx950"),
        63: (S(problem=_p(), rb=4), "gfx950"),
        64: (S(problem=_p(), rb=2, cs=2, bx=128, bk=256), "gfx950"),
        65: (S(problem=_p(), onchw=True, split_c=2), "gfx950"),
        66: (S(problem=_p(), cold_pf=2, sw=True, bk=128), "gfx950"),
        67: (S(problem=_p(), spx=True), "gfx950"),
        68: (S(problem=_p(), hcw=True), "gfx950"),
        69: (S(problem=_p(), pf=7), "gfx950"),
        70: (S(problem=_p(), bx=192, cs=2, bk=256), "gfx950"),
        71: (
            S(
                problem=_p(stride=2, C=256, K=128),
                ds=True,
                wt=True,
                split_c=2,
                spx=True,
            ),
            "gfx950",
        ),
        72: (
            S(problem=_p(stride=2, C=128, K=200), ds=True, bk=128, flat=True),
            "gfx950",
        ),
        73: (
            S(problem=_p(stride=2, C=36, K=128), ds=True, bk=128, k_tail=True),
            "gfx950",
        ),
        74: (
            S(problem=_p(stride=2, C=256, K=128), ds=True, wt=True, cs=2, bx=128),
            "gfx950",
        ),
        75: (
            S(
                problem=_p(stride=2, C=256, K=128),
                ds=True,
                wt=True,
                xcd=True,
                kmaj=True,
                bx=128,
                bk=128,
            ),
            "gfx950",
        ),
        76: (
            S(
                problem=_p(stride=2, C=256, K=128),
                ds=True,
                wt=True,
                cold_pf=2147483647,
            ),
            "gfx950",
        ),
        77: (
            S(problem=_p(stride=2, C=256, K=128), ds=True, wt=True, pf=1),
            "gfx950",
        ),
        78: (
            S(problem=_p(stride=2, C=256, K=128), ds=True, wt=True, bx=192, bk=128),
            "gfx950",
        ),
        79: (S(problem=_p(dtype=h, C=200), bx=192, bk=256, c_tail=True), "gfx950"),
        80: (
            S(
                problem=_p(stride=2, C=256, K=128),
                ds=True,
                wt=True,
                bx=128,
                bk=256,
                cold_pf=1,
            ),
            "gfx950",
        ),
        81: (
            S(problem=_p(dtype=h), bx=192, bk=128, sw=True, wt=True, cold_pf=1),
            "gfx950",
        ),
    }
    if idx not in cfgs:
        raise SystemExit(f"unknown config index {idx}")
    return cfgs[idx]


def main() -> int:
    return run_emit(
        _spec,
        build_fwd_flex_mfma,
        usage="usage: conv_direct_fwd_flex_mfma_emit.py <config_index>\n",
    )


if __name__ == "__main__":
    raise SystemExit(main())
