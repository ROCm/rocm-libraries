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
#  16  rejected by both engines: dilation 2
#  17  rejected by both engines: a 3x5 filter
#  18  rejected by both engines: a 1x1 filter
#  19  rejected by both engines: an 8x8 filter
#  20  rejected by both engines: PAD 3 on 3x3
#  21  rejected by both engines: PAD 1, pad_w 0
#  22  rejected by both engines: ck 16
#  23  rejected by both engines: out tile 0x16
#  24  rejected by both engines: dX past the i32 offsets (1 x 8192 x 8192, C16)
#  25  rejected by both engines: the filter past the i32 offsets (K 2^25)
#  26  rejected by both engines: fp32
#  27  rejected by both engines: 65536 images (grid z)
#  28  rejected by both engines: 65537 row tiles (grid y)
from _emit_common import run_emit
from kernels.common.conv_dgrad_smallc_mfma import (
    DgradSmallcMfmaSpec,
    build_dgrad_smallc_mfma,
)
from dataclasses import replace

from kernels.common.conv_direct_grouped import DirectConvProblem

#: Configs whose refusal is pinned to its reason (run_diff.py expected_rejections).
_EXPECTED_REJECTIONS = {
    16: r"ungrouped, undilated convolutions only",
    17: r"square filters 2\.\.7",
    18: r"square filters 2\.\.7",
    19: r"square filters 2\.\.7",
    20: r"PAD 3 outside 0\.\.K-1",
    21: r"one padding for both axes \(got PAD=1x0\)",
    22: r"ck 16 not in \(32, 64, 128\)",
    23: r"out tile 0x16",
    24: r"tensors of 17179869184 B exceed the i32 byte offsets",
    25: r"tensors of 2415919104 B exceed the i32 byte offsets",
    26: r"unsupported dtype 'fp32'",
    27: r"grid 1x1x65536: y / z above 65535",
    28: r"grid 1x65537x1: y / z above 65535",
}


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
        16: S(problem=replace(_p(), dil_h=2, dil_w=2)),
        17: S(problem=replace(_p(), KW=5)),
        18: S(problem=_p(K=1, PAD=0)),
        19: S(problem=_p(K=8)),
        20: S(problem=_p(PAD=3)),
        21: S(problem=replace(_p(), pad_w=0)),
        22: S(problem=_p(), ck=16),
        23: S(problem=_p(), out_h=0),
        24: S(problem=replace(_p(C=16), N=1, H=8192, W=8192)),
        25: S(problem=replace(_p(Kout=1 << 25), N=1, H=1, W=1)),
        26: S(problem=_p(dtype="fp32")),
        27: S(problem=replace(_p(), N=65536, H=4, W=4)),
        28: S(problem=replace(_p(), N=1, H=4 * 65536 + 1, W=4)),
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
