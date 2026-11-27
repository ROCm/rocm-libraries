#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# tests/parity/conv_wgrad_smallc_mfma_emit.py -- Python reference emitter for
# the wave64 MFMA small-C stem wgrad (wgrad_smallc_mfma, fp32 / tf32). Selects
# one of N sampled spec configs by argv[1], builds the WgradSmallcMfmaSpec,
# builds the kernel via build_wgrad_smallc_mfma(spec, arch=<cfg arch>) and
# prints the LLVM IR to stdout so it can be byte-compared with the C emitter
# conv_wgrad_smallc_mfma_emit.c.
#
# Config index map (N=2, 40x48 X):
#   0  fp32, 7x7 s2 PAD 3, C=3, 4 waves x 1 tile, 4-row tiles, 8 tiles per block
#   1  tf32 (pre-split window), 7x7 s2 PAD 3, C=3, 4-row tiles, 32 tiles per block
#   2  fp32, 3x3 s1 PAD 1, C=3, 8-row tiles
#   3  tf32, 3x3 s1 PAD 1, C=4, K=32, 2 waves, 2-row tiles
#   4  fp32, 7x7 s2, 2 waves x 2 tiles, custom name
#   5  tf32, 3x3 s2 PAD 1, C=3, K=48 (a partial channel tile)
#   6  rejected: bf16 (fp32 / tf32 storage only)
#   7  rejected: gfx1250 (wave32)
from _emit_common import run_emit
from kernels.common.conv_direct_grouped import DirectConvProblem
from kernels.common.conv_wgrad_smallc_mfma import (
    WgradSmallcMfmaSpec,
    build_wgrad_smallc_mfma,
)


def _p(*, K, PAD, S, C, Kout, dtype, H, W):
    return DirectConvProblem(
        N=2,
        H=H,
        W=W,
        groups=1,
        cpg=C,
        kpg=Kout,
        KH=K,
        KW=K,
        PAD=PAD,
        stride=S,
        dtype=dtype,
    )


def _spec(idx: int):
    cfgs = {
        0: WgradSmallcMfmaSpec(
            problem=_p(K=7, PAD=3, S=2, C=3, Kout=64, dtype="fp32", H=40, W=48),
            waves=4,
            tiles_m=1,
            tile_h=4,
            tiles_per_block=8,
        ),
        1: WgradSmallcMfmaSpec(
            problem=_p(K=7, PAD=3, S=2, C=3, Kout=64, dtype="tf32", H=40, W=48),
            waves=4,
            tiles_m=1,
            tile_h=4,
            tiles_per_block=32,
        ),
        2: WgradSmallcMfmaSpec(
            problem=_p(K=3, PAD=1, S=1, C=3, Kout=64, dtype="fp32", H=40, W=48),
            waves=4,
            tiles_m=1,
            tile_h=8,
            tiles_per_block=8,
        ),
        3: WgradSmallcMfmaSpec(
            problem=_p(K=3, PAD=1, S=1, C=4, Kout=32, dtype="tf32", H=40, W=48),
            waves=2,
            tiles_m=1,
            tile_h=2,
            tiles_per_block=4,
        ),
        4: WgradSmallcMfmaSpec(
            problem=_p(K=7, PAD=3, S=2, C=3, Kout=64, dtype="fp32", H=40, W=48),
            name="rocke_wgrad_smallc_mfma",
            waves=2,
            tiles_m=2,
            tile_h=2,
            tiles_per_block=16,
        ),
        5: WgradSmallcMfmaSpec(
            problem=_p(K=3, PAD=1, S=2, C=3, Kout=48, dtype="tf32", H=40, W=48),
            waves=4,
            tiles_m=1,
            tile_h=4,
            tiles_per_block=8,
        ),
        6: WgradSmallcMfmaSpec(
            problem=_p(K=7, PAD=3, S=2, C=3, Kout=64, dtype="bf16", H=40, W=48),
            waves=4,
            tiles_m=1,
            tile_h=4,
            tiles_per_block=8,
        ),
        7: WgradSmallcMfmaSpec(
            problem=_p(K=7, PAD=3, S=2, C=3, Kout=64, dtype="fp32", H=40, W=48),
            waves=4,
            tiles_m=1,
            tile_h=4,
            tiles_per_block=8,
        ),
    }
    if idx not in cfgs:
        raise SystemExit(f"unknown config index {idx}")
    return cfgs[idx], ("gfx1250" if idx == 7 else "gfx950")


def main() -> int:
    return run_emit(
        _spec,
        build_wgrad_smallc_mfma,
        usage="usage: conv_wgrad_smallc_mfma_emit.py <config_index>\n",
    )


if __name__ == "__main__":
    raise SystemExit(main())
