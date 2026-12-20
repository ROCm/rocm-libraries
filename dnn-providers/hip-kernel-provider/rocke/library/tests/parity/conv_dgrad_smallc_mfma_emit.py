#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# tests/parity/conv_dgrad_smallc_mfma_emit.py -- Python reference emitter for
# the gfx950 wave64 MFMA small-C NHWC dgrad parity harness. Selects one of N
# sampled spec configs by argv[1], builds the DgradSmallcMfmaSpec, builds the
# kernel via build_dgrad_smallc_mfma(spec, arch=<cfg arch>) and prints the
# LLVM IR to stdout so it can be byte-compared with the C emitter
# conv_dgrad_smallc_mfma_emit.c.
#
# The problem is N=2, 64x64, K=128 dY channels, stride 1, with the filter,
# padding and dX channel count of the row. Config index map (gfx950 unless
# noted; knobs waves, out_h x out_w, ck):
#   0  fp16, 3x3 p1 C4, 4, 4x16, 64 (defaults)
#   1  bf16, 3x3 p1 C16, 4, 8x16, 64
#   2  bf16, 3x3 p1 C4, 4, 8x8, 64
#   3  bf16, 3x3 p1 C4, 2, 4x16, 64
#   4  fp16, 3x3 p1 C16, 4, 8x8, 128
#   5  bf16, 5x5 p2 C8, 4, 4x16, 32, waves_per_eu 1
#   6  fp16, 3x3 p1 C4, 4, 4x32, 64
#   7  bf16, 3x3 p1 C4, 8, 8x32, 64
#   8  fp16, 3x3 p1 C4, 4, 8x8, 128
#   9  bf16, 2x2 p0 C4, K 64, 2, 1x64, 32
#  10  rejected by both engines: gfx942
#  11  rejected by both engines: C 3
#  12  rejected by both engines: stride 2
#  13  rejected by both engines: K 96 (not a multiple of ck 64)
#  14  rejected by both engines: C16 4x32 tile (accumulator registers)
#  15  rejected by both engines: C16 8 waves 8x32 tile (LDS)
from _emit_common import run_emit
from kernels.common.conv_dgrad_smallc_mfma import (
    DgradSmallcMfmaSpec,
    build_dgrad_smallc_mfma,
)
from kernels.common.conv_direct_grouped import DirectConvProblem


def _p(K=3, PAD=1, C=4, dtype="fp16", S=1, Kout=128):
    return DirectConvProblem(
        N=2,
        H=64,
        W=64,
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
    S = DgradSmallcMfmaSpec
    cfgs = {
        0: S(problem=_p()),
        1: S(problem=_p(C=16, dtype="bf16"), out_h=8),
        2: S(problem=_p(dtype="bf16"), out_h=8, out_w=8),
        3: S(problem=_p(dtype="bf16"), waves=2),
        4: S(problem=_p(C=16), out_h=8, out_w=8, ck=128),
        5: S(problem=_p(K=5, PAD=2, C=8, dtype="bf16"), ck=32, waves_per_eu=1),
        6: S(problem=_p(), out_w=32),
        7: S(problem=_p(dtype="bf16"), waves=8, out_h=8, out_w=32),
        8: S(problem=_p(), out_h=8, out_w=8, ck=128),
        9: S(
            problem=_p(K=2, PAD=0, dtype="bf16", Kout=64),
            ck=32,
            waves=2,
            out_h=1,
            out_w=64,
        ),
        10: S(problem=_p()),
        11: S(problem=_p(C=3)),
        12: S(problem=_p(S=2)),
        13: S(problem=_p(Kout=96)),
        14: S(problem=_p(C=16), out_w=32),
        15: S(problem=_p(C=16), waves=8, out_h=8, out_w=32),
    }
    if idx not in cfgs:
        raise SystemExit(f"unknown config index {idx}")
    return cfgs[idx], ("gfx942" if idx == 10 else "gfx950")


def main() -> int:
    return run_emit(
        _spec,
        build_dgrad_smallc_mfma,
        usage="usage: conv_dgrad_smallc_mfma_emit.py <config_index>\n",
    )


if __name__ == "__main__":
    raise SystemExit(main())
