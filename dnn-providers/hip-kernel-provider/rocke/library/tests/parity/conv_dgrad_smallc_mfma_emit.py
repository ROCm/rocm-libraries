#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# tests/parity/conv_dgrad_smallc_mfma_emit.py -- Python reference emitter for
# the wave64 MFMA small-C stem dgrad (dgrad_smallc_mfma, fp32 / tf32). Selects
# one of N sampled spec configs by argv[1], builds the DgradSmallcMfmaSpec,
# builds the kernel via build_dgrad_smallc_mfma(spec, arch=<cfg arch>) and
# prints the LLVM IR to stdout so it can be byte-compared with the C emitter
# conv_dgrad_smallc_mfma_emit.c.
#
# Config index map (N=2, 40x48 dX):
#   0  fp32, 7x7 s2 PAD 3, C=3, 1x8 waves, 5x3 tiles, 32x32 tile (2 column passes)
#   1  tf32, 7x7 s2 PAD 3, C=3, 1x4 waves, 5x6 tiles, 32x32 tile (2 column passes)
#   2  fp32, 3x3 s1 PAD 1, C=3, 1x3 waves, 2x7 tiles, 16x16 tile (1 pass)
#   3  tf32, 3x3 s1 PAD 1, C=4, K=32, 1x8 waves, 3x5 tiles, 16x32 tile
#   4  fp32, 7x7 s2 PAD 3, C=3, 2x4 waves, 1x6 tiles, 32x32 tile (5 passes)
#   5  tf32, 3x3 s2 PAD 1, C=3, K=48, 1x2 waves, 2x3 tiles, 16x16 tile, custom name
#   6  rejected: bf16 (fp32 / tf32 storage only)
#   7  rejected: gfx1250 (wave32)
from _emit_common import run_emit
from kernels.common.conv_direct_grouped import DirectConvProblem
from kernels.common.conv_dgrad_smallc_mfma import (
    DgradSmallcMfmaSpec,
    build_dgrad_smallc_mfma,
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
        0: DgradSmallcMfmaSpec(
            problem=_p(K=7, PAD=3, S=2, C=3, Kout=64, dtype="fp32", H=40, W=48),
            waves_c=1,
            waves_p=8,
            tiles_c=5,
            tiles_p=3,
            out_h=32,
            out_w=32,
        ),
        1: DgradSmallcMfmaSpec(
            problem=_p(K=7, PAD=3, S=2, C=3, Kout=64, dtype="tf32", H=40, W=48),
            waves_c=1,
            waves_p=4,
            tiles_c=5,
            tiles_p=6,
            out_h=32,
            out_w=32,
        ),
        2: DgradSmallcMfmaSpec(
            problem=_p(K=3, PAD=1, S=1, C=3, Kout=64, dtype="fp32", H=40, W=48),
            waves_c=1,
            waves_p=3,
            tiles_c=2,
            tiles_p=7,
            out_h=16,
            out_w=16,
        ),
        3: DgradSmallcMfmaSpec(
            problem=_p(K=3, PAD=1, S=1, C=4, Kout=32, dtype="tf32", H=40, W=48),
            waves_c=1,
            waves_p=8,
            tiles_c=3,
            tiles_p=5,
            out_h=16,
            out_w=32,
        ),
        4: DgradSmallcMfmaSpec(
            problem=_p(K=7, PAD=3, S=2, C=3, Kout=64, dtype="fp32", H=40, W=48),
            waves_c=2,
            waves_p=4,
            tiles_c=1,
            tiles_p=6,
            out_h=32,
            out_w=32,
        ),
        5: DgradSmallcMfmaSpec(
            problem=_p(K=3, PAD=1, S=2, C=3, Kout=48, dtype="tf32", H=40, W=48),
            name="rocke_dgrad_smallc_mfma",
            waves_c=1,
            waves_p=2,
            tiles_c=2,
            tiles_p=3,
            out_h=16,
            out_w=16,
        ),
        6: DgradSmallcMfmaSpec(
            problem=_p(K=7, PAD=3, S=2, C=3, Kout=64, dtype="bf16", H=40, W=48),
            waves_c=1,
            waves_p=8,
            tiles_c=5,
            tiles_p=3,
            out_h=32,
            out_w=32,
        ),
        7: DgradSmallcMfmaSpec(
            problem=_p(K=7, PAD=3, S=2, C=3, Kout=64, dtype="fp32", H=40, W=48),
            waves_c=1,
            waves_p=8,
            tiles_c=5,
            tiles_p=3,
            out_h=32,
            out_w=32,
        ),
    }
    if idx not in cfgs:
        raise SystemExit(f"unknown config index {idx}")
    return cfgs[idx], ("gfx1250" if idx == 7 else "gfx950")


def main() -> int:
    return run_emit(
        _spec,
        build_dgrad_smallc_mfma,
        usage="usage: conv_dgrad_smallc_mfma_emit.py <config_index>\n",
    )


if __name__ == "__main__":
    raise SystemExit(main())
