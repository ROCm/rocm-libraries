#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# tests/parity/conv_direct_wgrad_smallk_emit.py -- Python reference emitter for
# the dense small-K direct wgrad (WgradSmallKSpec, wave32 VALU, gfx12 RDNA)
# parity harness. Selects one config by argv[1], builds the kernel with
# build_wgrad_smallk(spec, arch=<cfg arch>) and prints the LLVM IR so it can be
# byte-compared with the C emitter conv_direct_wgrad_smallk_emit.c.
#
# Config index map:
#   0  K=4 3x3 bf16, cpl 2, 4 waves, unroll 8, gfx1201
#   1  K=3 3x3 fp16, cpl 4, 4 waves, unroll 4, gfx1201
#   2  K=1 1x1 bf16, cpl 8, 2 waves, gfx1200
#   3  K=8 3x3 bf16, one wave (no block reduction), gfx12-generic
#   4  K=2 5x5 fp16, 2 waves, unroll 16, gfx1201
#   5  K=5 3x1 bf16 (K slot of 8, two stage reads per pixel), gfx1201
#   6-16  must reject: gfx950, gfx942, gfx1250, stride 2, K=16,
#         fp16 accumulators, LDS, C not a multiple of cpl, grouped, dilated,
#         a padding as wide as the filter
#  17-22  configs 0..5 on gfx11 RDNA (gfx1100, gfx11-generic, gfx1151)
from kernels.common.conv_direct_grouped import DirectConvProblem
from kernels.common.conv_direct_wgrad_smallk import (
    WgradSmallKSpec,
    build_wgrad_smallk,
)
from _emit_common import run_emit


def _p(**over) -> DirectConvProblem:
    kw = dict(
        N=2, H=12, W=20, groups=1, cpg=320, kpg=4, KH=3, KW=3, PAD=1, dtype="bf16"
    )
    kw.update(over)
    return DirectConvProblem(**kw)


def _spec(idx: int):
    s = WgradSmallKSpec
    table = {
        0: (s(problem=_p()), "gfx1201"),
        1: (
            s(problem=_p(kpg=3, dtype="fp16"), cpl=4, unroll=4, target_blocks=256),
            "gfx1201",
        ),
        2: (
            s(
                problem=_p(kpg=1, KH=1, KW=1, PAD=0, cpg=512),
                cpl=8,
                waves=2,
                target_blocks=1024,
            ),
            "gfx1200",
        ),
        3: (s(problem=_p(kpg=8, cpg=96), waves=1), "gfx12-generic"),
        4: (
            s(
                problem=_p(kpg=2, KH=5, KW=5, PAD=2, dtype="fp16", W=40),
                waves=2,
                unroll=16,
                target_blocks=256,
            ),
            "gfx1201",
        ),
        5: (s(problem=_p(kpg=5, KW=1, PAD=0), waves=2), "gfx1201"),
        6: (s(problem=_p()), "gfx950"),
        7: (s(problem=_p()), "gfx942"),
        8: (s(problem=_p()), "gfx1250"),
        9: (s(problem=_p(stride=2)), "gfx1201"),
        10: (s(problem=_p(kpg=16)), "gfx1201"),
        11: (s(problem=_p(kpg=8, dtype="fp16")), "gfx1201"),
        12: (s(problem=_p(), cpl=4, waves=4), "gfx1201"),
        13: (s(problem=_p(cpg=322), cpl=4), "gfx1201"),
        14: (s(problem=_p(groups=2, cpg=160, kpg=2)), "gfx1201"),
        15: (s(problem=_p(dil_h=2, dil_w=2)), "gfx1201"),
        16: (s(problem=_p(PAD=3)), "gfx1201"),
    }
    gfx11 = (
        "gfx1100",
        "gfx11-generic",
        "gfx1151",
        "gfx1100",
        "gfx11-generic",
        "gfx1151",
    )
    for i, arch in enumerate(gfx11):
        table[17 + i] = (table[i][0], arch)
    sel = table.get(idx)
    if sel is None:
        raise SystemExit(f"unknown config index {idx}")
    return sel


def main() -> int:
    return run_emit(
        _spec,
        build_wgrad_smallk,
        usage="usage: conv_direct_wgrad_smallk_emit.py <config_index>\n",
    )


if __name__ == "__main__":
    raise SystemExit(main())
