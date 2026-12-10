#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# tests/parity/conv_fwd_small_wmma_emit.py -- Python reference emitter for the
# wave32 WMMA forward of tiny channel counts (fwd_smallc_wmma and
# fwd_smallk_wmma). Selects one of N sampled spec configs by argv[1], builds
# the FwdSmallcWmmaSpec / FwdSmallkWmmaSpec, builds the kernel via
# build_fwd_smallc_wmma / build_fwd_smallk_wmma(spec, arch=<cfg arch>) and
# prints the LLVM IR to stdout so it can be byte-compared with the C emitter
# conv_fwd_small_wmma_emit.c.
#
# Config index map (gfx1250 unless noted):
#  small C (fwd_smallc_wmma):
#   0  bf16, 3x3 s1 PAD 1, C=3, defaults (1x4 waves, 2x4 tiles, 8x32 tile)
#   1  fp16, 3x3 s1 PAD 1, C=4, 2x2 waves, 8x16 tile, tdm_store
#   2  bf16, 3x3 s2 PAD 1, C=3, 1x2 waves, 4x4 tiles, 4 tiles per block +
#      tdm_store (double-buffered window, LDS-staged output)
#   3  bf16, 7x7 s2 PAD 3, C=3, 1x1 waves, 4x4 tiles, 2x32 tile, 2 tiles per
#      block, iterative-ilp
#   4  fp16, 4x4 s4 PAD 0, C=3, 1x2 waves, 8x4 tiles, 4x32 tile, 4 tiles per
#      block + tdm_store
#   5  bf16, 14x14 s14 PAD 0, C=3, 2x2 waves, 2x4 tiles, 4x32 tile
#   6  fp16, 16x16 s16 PAD 0, C=3, 2x2 waves, 2x2 tiles, 4x16 tile, max-ilp
#   7  bf16, 3x3 s1 PAD 1, C=3, 3 tiles per block (odd tile count), custom name
#  small K (fwd_smallk_wmma):
#   8  bf16, 3x3 s1 PAD 1, K=4, 1x4 waves, 3x3 tiles, 6x16 tile, ck 64, prefetch
#   9  fp16, 3x3 s1 PAD 1, K=4, 3x2 waves, 1x5 tiles, 10x10 tile, ck 64,
#      3 stages, prefetch + max-ilp
#  10  bf16, 3x3 s1 PAD 1, K=8, 1x4 waves, 5x6 tiles, defaults otherwise
#  11  fp16, 3x3 s2 PAD 0, K=2, 1x2 waves, 2x3 tiles, 4x4 tile, 4 stages
#  12  bf16, 1x1 s1 PAD 0, K=1, 1x2 waves, 1x2 tiles, 8x8 tile, ck 96,
#      iterative-ilp
#  rejected by both engines:
#  13  fwd_smallc_wmma on gfx950 (wave64, no TDM)
#  14  fwd_smallk_wmma with C=36 (not a multiple of 8)
#  small K, K not a power of two and per-axis padding:
#  15  bf16, 3x3 s1 PAD 1, K=3 (one 96-bit Z read per tap, per-channel
#      stores), 1x3 waves, 2x3 tiles, 6x16 tile, ck 32, prefetch
#  16  fp16, 3x3 s1 PAD 1, K=3, 1x4 waves, 2x4 tiles, 6x30 tile, ck 64,
#      prefetch
#  17  bf16, 1x7 s1 PAD 0 / column PAD 3, K=1, 1x300 row, 1x2 waves, 1x2
#      tiles, 1x58 tile, ck 32, prefetch
#  18  fp16, 1x7 s1 PAD 0 / column PAD 3, K=1, 1x2 waves, 1x4 tiles, 1x122
#      tile, ck 32
#  19  bf16, 3x3 s1 PAD 1, K=5 (channel-by-channel Z reads and stores),
#      1x3 waves, 3x3 tiles, 6x16 tile, ck 32
#  20  fp16, 3x3 s1 PAD 1, K=6, 1x3 waves, 4x3 tiles, 6x16 tile, ck 32
#  rejected by both engines:
#  21  fwd_smallk_wmma 1x7 with column PAD 7 (outside 0..KW-1)
#  register-staged path (gfx1201: no TDM, 16x16x16 WMMA):
#  22  smallc bf16, 3x3 s1, C=3, 1x1 waves of 2x8 tiles, 8x16 tile, 2 tiles
#      per block, k_fast
#  23  smallc fp16, 3x3 s2, C=4, 2x2 waves of 2x2 tiles, 4x16 tile
#  24  smallc bf16, 3x3 s1, C=16 (tap-major), 2x2 waves of 2x2 tiles, 4x16
#      tile, 4 tiles per block, k_fast
#  25  smallc fp16, 3x3 s1, C=24 (tap-major, upper lane half of the last step
#      past the reduction), K=40, 1x2 waves of 2x2 tiles, 4x16 tile
#  26  smallk bf16, 3x3 s1, K=3, 1x3 waves, 2x3 tiles, 6x16 tile, ck 64,
#      prefetch
#  27  smallk fp16, 3x3 s1, K=4, C=200, 1x4 waves, 3x3 tiles, ck 32, one slot
#  28  smallk bf16, 1x7 column PAD 3, K=1, 1x2 waves, 1x4 tiles, 1x122 tile,
#      ck 32, prefetch
#  rejected by both engines:
#  29  smallc tdm_store on gfx1201
#  30  smallc k_fast on gfx1250
#  31  smallc C=16 on gfx1250
#  32  smallk 3 stages on gfx1201
#  33  smallc on gfx942 (wave64)
#  register-staged path on gfx11 RDNA (16 K-repeated halves per lane,
#  interleaved accumulator rows):
#  34  smallc bf16, 3x3 s1, C=3, 1x1 waves of 2x4 tiles, 4x16 tile, 2 tiles
#      per block, k_fast, gfx1100
#  35  as 23 (smallc C=4, stride 2), gfx11-generic
#  36  as 24 (smallc C=16 tap-major, k_fast), gfx1151
#  37  smallc fp16, 3x3 s1, C=24 (tap-major, the second run of the last step
#      past the reduction), K=40, 1x2 waves of 1x2 tiles, 4x16 tile, gfx1100
#  38  as 26 (smallk K=3, prefetch), gfx1100
#  39  as 27 (smallk K=4, one slot), gfx11-generic
#  40  as 28 (smallk 1x7 K=1), gfx1151
from _emit_common import run_emit
from kernels.common.conv_direct_grouped import DirectConvProblem
from kernels.common.conv_fwd_small_wmma import (
    FwdSmallcWmmaSpec,
    FwdSmallkWmmaSpec,
    build_fwd_smallc_wmma,
    build_fwd_smallk_wmma,
)


def _p(*, K=3, PAD=1, S=1, C=3, Kout=64, dtype="bf16", H=32, W=40, KW=None, pad_w=-1):
    return DirectConvProblem(
        N=2,
        H=H,
        W=W,
        groups=1,
        cpg=C,
        kpg=Kout,
        KH=K,
        KW=K if KW is None else KW,
        PAD=PAD,
        pad_w=pad_w,
        stride=S,
        dtype=dtype,
    )


# The gfx11 RDNA configs and their targets.
_GFX11_ARCH = {
    34: "gfx1100",
    35: "gfx11-generic",
    36: "gfx1151",
    37: "gfx1100",
    38: "gfx1100",
    39: "gfx11-generic",
    40: "gfx1151",
}


def _spec(idx: int):
    C = FwdSmallcWmmaSpec
    K = FwdSmallkWmmaSpec
    cfgs = {
        0: C(problem=_p()),
        1: C(
            problem=_p(C=4, dtype="fp16"),
            waves_k=2,
            waves_p=2,
            tiles_k=2,
            tiles_p=4,
            out_h=8,
            out_w=16,
            tdm_store=True,
        ),
        2: C(
            problem=_p(S=2),
            waves_k=1,
            waves_p=2,
            tiles_k=4,
            tiles_p=4,
            out_h=8,
            out_w=16,
            tiles_per_block=4,
            tdm_store=True,
        ),
        3: C(
            problem=_p(K=7, PAD=3, S=2),
            waves_k=1,
            waves_p=1,
            tiles_k=4,
            tiles_p=4,
            out_h=2,
            out_w=32,
            tiles_per_block=2,
            sched="iterative-ilp",
        ),
        4: C(
            problem=_p(K=4, PAD=0, S=4, dtype="fp16"),
            waves_k=1,
            waves_p=2,
            tiles_k=8,
            tiles_p=4,
            out_h=4,
            out_w=32,
            tiles_per_block=4,
            tdm_store=True,
        ),
        5: C(
            problem=_p(K=14, PAD=0, S=14, H=224, W=224),
            waves_k=2,
            waves_p=2,
            tiles_k=2,
            tiles_p=4,
            out_h=4,
            out_w=32,
        ),
        6: C(
            problem=_p(K=16, PAD=0, S=16, H=224, W=224, dtype="fp16"),
            waves_k=2,
            waves_p=2,
            tiles_k=2,
            tiles_p=2,
            out_h=4,
            out_w=16,
            sched="max-ilp",
        ),
        7: C(problem=_p(), name="rocke_fwd_smallc_wmma", tiles_per_block=3),
        8: K(
            problem=_p(C=128, Kout=4),
            waves_c=1,
            waves_p=4,
            tiles_c=3,
            tiles_p=3,
            out_h=6,
            out_w=16,
            ck=64,
            prefetch=True,
        ),
        9: K(
            problem=_p(C=128, Kout=4, dtype="fp16"),
            waves_c=3,
            waves_p=2,
            tiles_c=1,
            tiles_p=5,
            out_h=10,
            out_w=10,
            ck=64,
            stages=3,
            prefetch=True,
            sched="max-ilp",
        ),
        10: K(problem=_p(C=64, Kout=8), tiles_c=5),
        11: K(
            problem=_p(PAD=0, S=2, C=64, Kout=2, dtype="fp16"),
            waves_c=1,
            waves_p=2,
            tiles_c=2,
            tiles_p=3,
            out_h=4,
            out_w=4,
            stages=4,
        ),
        12: K(
            problem=_p(K=1, PAD=0, C=96, Kout=1),
            waves_c=1,
            waves_p=2,
            tiles_c=1,
            tiles_p=2,
            out_h=8,
            out_w=8,
            ck=96,
            sched="iterative-ilp",
        ),
        13: C(problem=_p()),
        14: K(problem=_p(C=36, Kout=4)),
        15: K(
            problem=_p(C=64, Kout=3),
            waves_c=1,
            waves_p=3,
            tiles_c=2,
            tiles_p=3,
            out_h=6,
            out_w=16,
            ck=32,
            prefetch=True,
        ),
        16: K(
            problem=_p(C=64, Kout=3, dtype="fp16"),
            waves_c=1,
            waves_p=4,
            tiles_c=2,
            tiles_p=4,
            out_h=6,
            out_w=30,
            ck=64,
            prefetch=True,
        ),
        17: K(
            problem=_p(K=1, KW=7, PAD=0, pad_w=3, C=32, Kout=1, H=1, W=300),
            waves_c=1,
            waves_p=2,
            tiles_c=1,
            tiles_p=2,
            out_h=1,
            out_w=58,
            ck=32,
            prefetch=True,
        ),
        18: K(
            problem=_p(
                K=1, KW=7, PAD=0, pad_w=3, C=32, Kout=1, H=1, W=300, dtype="fp16"
            ),
            waves_c=1,
            waves_p=2,
            tiles_c=1,
            tiles_p=4,
            out_h=1,
            out_w=122,
            ck=32,
        ),
        19: K(
            problem=_p(C=64, Kout=5),
            waves_c=1,
            waves_p=3,
            tiles_c=3,
            tiles_p=3,
            out_h=6,
            out_w=16,
            ck=32,
        ),
        20: K(
            problem=_p(C=64, Kout=6, dtype="fp16"),
            waves_c=1,
            waves_p=3,
            tiles_c=4,
            tiles_p=3,
            out_h=6,
            out_w=16,
            ck=32,
        ),
        21: K(problem=_p(K=1, KW=7, PAD=0, pad_w=7, C=32, Kout=1, H=1, W=300)),
        22: C(
            problem=_p(),
            waves_k=1,
            waves_p=1,
            tiles_k=2,
            tiles_p=8,
            out_h=8,
            out_w=16,
            tiles_per_block=2,
            k_fast=True,
        ),
        23: C(
            problem=_p(C=4, S=2, dtype="fp16"),
            waves_k=2,
            waves_p=2,
            tiles_k=2,
            tiles_p=2,
            out_h=4,
            out_w=16,
        ),
        24: C(
            problem=_p(C=16),
            waves_k=2,
            waves_p=2,
            tiles_k=2,
            tiles_p=2,
            out_h=4,
            out_w=16,
            tiles_per_block=4,
            k_fast=True,
        ),
        25: C(
            problem=_p(C=24, Kout=40, dtype="fp16"),
            waves_k=1,
            waves_p=2,
            tiles_k=2,
            tiles_p=2,
            out_h=4,
            out_w=16,
        ),
        26: K(
            problem=_p(C=64, Kout=3),
            waves_c=1,
            waves_p=3,
            tiles_c=2,
            tiles_p=3,
            out_h=6,
            out_w=16,
            ck=64,
            prefetch=True,
        ),
        27: K(
            problem=_p(C=200, Kout=4, dtype="fp16"),
            waves_c=1,
            waves_p=4,
            tiles_c=3,
            tiles_p=3,
            out_h=6,
            out_w=16,
            ck=32,
            stages=1,
        ),
        28: K(
            problem=_p(K=1, KW=7, PAD=0, pad_w=3, C=32, Kout=1, H=1, W=300),
            waves_c=1,
            waves_p=2,
            tiles_c=1,
            tiles_p=4,
            out_h=1,
            out_w=122,
            ck=32,
            prefetch=True,
        ),
        29: C(problem=_p(C=4), tdm_store=True),
        30: C(problem=_p(C=4), k_fast=True),
        31: C(problem=_p(C=16)),
        32: K(problem=_p(C=64, Kout=4), stages=3),
        33: C(problem=_p()),
        34: C(
            problem=_p(),
            waves_k=1,
            waves_p=1,
            tiles_k=2,
            tiles_p=4,
            out_h=4,
            out_w=16,
            tiles_per_block=2,
            k_fast=True,
        ),
        35: C(
            problem=_p(C=4, S=2, dtype="fp16"),
            waves_k=2,
            waves_p=2,
            tiles_k=2,
            tiles_p=2,
            out_h=4,
            out_w=16,
        ),
        36: C(
            problem=_p(C=16),
            waves_k=2,
            waves_p=2,
            tiles_k=2,
            tiles_p=2,
            out_h=4,
            out_w=16,
            tiles_per_block=4,
            k_fast=True,
        ),
        37: C(
            problem=_p(C=24, Kout=40, dtype="fp16"),
            waves_k=1,
            waves_p=2,
            tiles_k=1,
            tiles_p=2,
            out_h=4,
            out_w=16,
        ),
        38: K(
            problem=_p(C=64, Kout=3),
            waves_c=1,
            waves_p=3,
            tiles_c=2,
            tiles_p=3,
            out_h=6,
            out_w=16,
            ck=64,
            prefetch=True,
        ),
        39: K(
            problem=_p(C=200, Kout=4, dtype="fp16"),
            waves_c=1,
            waves_p=4,
            tiles_c=3,
            tiles_p=3,
            out_h=6,
            out_w=16,
            ck=32,
            stages=1,
        ),
        40: K(
            problem=_p(K=1, KW=7, PAD=0, pad_w=3, C=32, Kout=1, H=1, W=300),
            waves_c=1,
            waves_p=2,
            tiles_c=1,
            tiles_p=4,
            out_h=1,
            out_w=122,
            ck=32,
            prefetch=True,
        ),
    }
    if idx not in cfgs:
        raise SystemExit(f"unknown config index {idx}")
    if idx == 13:
        arch = "gfx950"
    elif idx == 33:
        arch = "gfx942"
    elif idx in _GFX11_ARCH:
        arch = _GFX11_ARCH[idx]
    elif 22 <= idx <= 32 and idx not in (30, 31):
        arch = "gfx1201"
    else:
        arch = "gfx1250"
    return cfgs[idx], arch


def _build(spec, arch):
    if isinstance(spec, FwdSmallcWmmaSpec):
        return build_fwd_smallc_wmma(spec, arch=arch)
    return build_fwd_smallk_wmma(spec, arch=arch)


def main() -> int:
    return run_emit(
        _spec,
        _build,
        usage="usage: conv_fwd_small_wmma_emit.py <config_index>\n",
    )


if __name__ == "__main__":
    raise SystemExit(main())
