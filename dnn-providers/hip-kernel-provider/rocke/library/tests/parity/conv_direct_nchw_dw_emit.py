#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# tests/parity/conv_direct_nchw_dw_emit.py -- Python reference emitter for the
# native-NCHW depthwise direct convolution parity harness (forward, dgrad and
# wgrad). Selects one of N sampled spec configs by argv[1], builds the
# DirectNchwDw{Fwd,Dgrad,Wgrad}Spec, calls its builder (arch "gfx950") and
# prints lower_kernel_to_llvm to stdout so it can be byte-compared with the C
# emitter conv_direct_nchw_dw_emit.c. Keep the config table in lockstep with
# that file's make_cfg().
from kernels.common.conv_direct_grouped import DirectConvProblem
from kernels.common.conv_direct_nchw_dw_bwd import (
    DirectNchwDwDgradSpec,
    DirectNchwDwWgradSpec,
    build_direct_conv_nchw_dw_dgrad,
    build_direct_conv_nchw_dw_wgrad,
)
from kernels.common.conv_direct_nchw_dw_fwd import (
    DirectNchwDwFwdSpec,
    build_direct_conv_nchw_dw_fwd,
)
from _emit_common import run_emit

_DIRS = {
    "fwd": (DirectNchwDwFwdSpec, build_direct_conv_nchw_dw_fwd),
    "dgrad": (DirectNchwDwDgradSpec, build_direct_conv_nchw_dw_dgrad),
    "wgrad": (DirectNchwDwWgradSpec, build_direct_conv_nchw_dw_wgrad),
}


def _p(KH, KW, stride, PAD, dtype="fp16", pad_w=-1):
    return DirectConvProblem(
        N=2,
        H=32,
        W=32,
        groups=64,
        cpg=1,
        kpg=1,
        KH=KH,
        KW=KW,
        PAD=PAD,
        stride=stride,
        dtype=dtype,
        pad_w=pad_w,
    )


# idx -> (direction, problem args (KH, KW, stride, PAD, dtype, pad_w), spec
# knobs). Keep in lockstep with make_cfg() in conv_direct_nchw_dw_emit.c.
# Configs 0-21 are AOT grid geometries plus off-grid knobs (rows 4, vec 8,
# waves_per_eu, per-axis padding); 22-24 are rejected by both engines.
_CONFIGS = [
    # ---- forward ----
    # 0: fp16 3x3 s1 p1, default knobs.
    ("fwd", (3, 3, 1, 1, "fp16", -1), dict()),
    # 1: bf16 3x3 s2 p1, 8x8 tiles of 32 planes.
    ("fwd", (3, 3, 2, 1, "bf16", -1), dict(tile_h=8, tile_w=8, planes=32)),
    # 2: fp16 5x5 s2 p2, one 32x64 plane.
    ("fwd", (5, 5, 2, 2, "fp16", -1), dict(tile_h=32, tile_w=64, planes=1)),
    # 3: bf16 7x7 s1 p0, one row of 4 per plane, 64 planes.
    ("fwd", (7, 7, 1, 0, "bf16", -1), dict(tile_h=1, tile_w=4, rows=1, planes=64)),
    # 4: fp16 1x31 p0 / column pad 15 (per-axis padding), a 128-wide row.
    ("fwd", (1, 31, 1, 0, "fp16", 15), dict(tile_h=1, tile_w=128, rows=1, planes=8)),
    # 5: fp16 11x11 s1 p5, one 32x64 plane.
    ("fwd", (11, 11, 1, 5, "fp16", -1), dict(tile_h=32, tile_w=64, planes=1)),
    # 6: fp16 3x3 s1 p1, rows 4 / vec 8, waves_per_eu 2.
    (
        "fwd",
        (3, 3, 1, 1, "fp16", -1),
        dict(tile_h=16, tile_w=64, rows=4, vec=8, planes=2, waves_per_eu=2),
    ),
    # 7: fp16 3x3 s2 p0 / column pad 1, vec 8, one row per thread.
    (
        "fwd",
        (3, 3, 2, 0, "fp16", 1),
        dict(tile_h=8, tile_w=16, rows=1, vec=8, planes=8),
    ),
    # ---- dgrad ----
    # 8: fp16 3x3 s1 p1, default knobs.
    ("dgrad", (3, 3, 1, 1, "fp16", -1), dict()),
    # 9: bf16 3x3 s2 p1, vec 8.
    ("dgrad", (3, 3, 2, 1, "bf16", -1), dict(tile_h=16, tile_w=32, vec=8, planes=8)),
    # 10: fp16 5x5 s2 p2, one 32x128 plane.
    ("dgrad", (5, 5, 2, 2, "fp16", -1), dict(tile_h=32, tile_w=128, vec=8, planes=1)),
    # 11: fp16 7x7 s1 p0 (window starts above the tile).
    ("dgrad", (7, 7, 1, 0, "fp16", -1), dict(tile_h=8, tile_w=8, planes=32)),
    # 12: bf16 7x7 s1 p3, one 32x64 plane.
    ("dgrad", (7, 7, 1, 3, "bf16", -1), dict(tile_h=32, tile_w=64, planes=1)),
    # 13: fp16 3x3 s2 p0 / column pad 2, vec 8, waves_per_eu 1.
    (
        "dgrad",
        (3, 3, 2, 0, "fp16", 2),
        dict(tile_h=16, tile_w=16, vec=8, planes=4, waves_per_eu=1),
    ),
    # 14: fp16 5x5 s1 p2, rows 4 / vec 8.
    (
        "dgrad",
        (5, 5, 1, 2, "fp16", -1),
        dict(tile_h=16, tile_w=32, rows=4, vec=8, planes=4),
    ),
    # ---- wgrad ----
    # 15: fp16 3x3 s1 p1, default knobs.
    ("wgrad", (3, 3, 1, 1, "fp16", -1), dict()),
    # 16: bf16 3x3 s2 p1, 8x8 units of 32 images.
    (
        "wgrad",
        (3, 3, 2, 1, "bf16", -1),
        dict(tile_h=8, tile_w=8, planes=32, target_blocks=2048),
    ),
    # 17: fp16 5x5 s2 p2, one 32x64 unit.
    (
        "wgrad",
        (5, 5, 2, 2, "fp16", -1),
        dict(tile_h=32, tile_w=64, planes=1, target_blocks=2048),
    ),
    # 18: fp16 7x7 s1 p0, 1x4 units of 64 images.
    (
        "wgrad",
        (7, 7, 1, 0, "fp16", -1),
        dict(tile_h=1, tile_w=4, rows=1, planes=64, target_blocks=2048),
    ),
    # 19: bf16 1x31 p0 / column pad 15, a 256-wide row.
    (
        "wgrad",
        (1, 31, 1, 0, "bf16", 15),
        dict(tile_h=1, tile_w=256, rows=1, planes=4, target_blocks=2048),
    ),
    # 20: fp16 11x11 s1 p5 (121 taps).
    ("wgrad", (11, 11, 1, 5, "fp16", -1), dict(tile_h=16, tile_w=32, planes=4)),
    # 21: fp16 3x3 s1 p1, rows 4 / vec 8, waves_per_eu 2, target_blocks 64.
    (
        "wgrad",
        (3, 3, 1, 1, "fp16", -1),
        dict(
            tile_h=16,
            tile_w=64,
            rows=4,
            vec=8,
            planes=2,
            waves_per_eu=2,
            target_blocks=64,
        ),
    ),
    # ---- rejected by both engines ----
    # 22: forward vec 6 (not whole 16-byte LDS reads).
    ("fwd", (3, 3, 1, 1, "fp16", -1), dict(vec=6, tile_w=36)),
    # 23: dgrad stride 2 with vec 4 (vec / stride is not a multiple of 4).
    ("dgrad", (3, 3, 2, 1, "fp16", -1), dict()),
    # 24: wgrad target_blocks 0.
    ("wgrad", (3, 3, 1, 1, "fp16", -1), dict(target_blocks=0)),
    # ---- the opt-in packed (dot2) and Toeplitz MFMA paths ----
    # 25: fp16 3x3 s1 p1, dot2 (big geometry).
    (
        "fwd",
        (3, 3, 1, 1, "fp16", -1),
        dict(tile_h=32, tile_w=64, rows=2, vec=4, planes=1, dot2=True),
    ),
    # 26: bf16 3x3 s1 p1, dot2, 8 x 56 tiles of 32 planes (vec 8).
    (
        "fwd",
        (3, 3, 1, 1, "bf16", -1),
        dict(tile_h=8, tile_w=56, rows=4, vec=8, planes=32, dot2=True),
    ),
    # 27: fp16 3x3 s2 p1, dot2, 8 x 56 tiles (vec 8).
    (
        "fwd",
        (3, 3, 2, 1, "fp16", -1),
        dict(tile_h=8, tile_w=56, rows=2, vec=8, planes=16, dot2=True),
    ),
    # 28: bf16 5x5 s2 p2, dot2, 8 x 8 tiles of 8 planes (vertical lone-tap pairs).
    (
        "fwd",
        (5, 5, 2, 2, "bf16", -1),
        dict(tile_h=8, tile_w=8, rows=2, vec=4, planes=8, dot2=True),
    ),
    # 29: fp16 7x7 s1 p3, dot2, 28 x 32 tiles (vertical lone-tap pairs).
    (
        "fwd",
        (7, 7, 1, 3, "fp16", -1),
        dict(tile_h=28, tile_w=32, rows=4, vec=4, planes=8, dot2=True),
    ),
    # 30: bf16 7x7 s1 p3, dot2 (small geometry).
    (
        "fwd",
        (7, 7, 1, 3, "bf16", -1),
        dict(tile_h=16, tile_w=16, rows=2, vec=4, planes=8, dot2=True),
    ),
    # 31: fp16 3x3 s1 p1, Toeplitz MFMA, 32 x 32 tiles.
    (
        "fwd",
        (3, 3, 1, 1, "fp16", -1),
        dict(tile_h=32, tile_w=32, rows=1, vec=4, planes=4, mfma=True),
    ),
    # 32: bf16 3x3 s1 p1, Toeplitz MFMA, 64 x 64 tiles, 2 waves per plane.
    (
        "fwd",
        (3, 3, 1, 1, "bf16", -1),
        dict(tile_h=64, tile_w=64, rows=2, vec=4, planes=2, mfma=True),
    ),
    # 33: fp16 7x7 s1 p3, Toeplitz MFMA, 32 x 64 tiles.
    (
        "fwd",
        (7, 7, 1, 3, "fp16", -1),
        dict(tile_h=32, tile_w=64, rows=1, vec=4, planes=4, mfma=True),
    ),
    # 34: fp16 3x3 s1 p1, dot2, 8 x 56 tiles (vec 8).
    (
        "dgrad",
        (3, 3, 1, 1, "fp16", -1),
        dict(tile_h=8, tile_w=56, rows=4, vec=8, planes=32, dot2=True),
    ),
    # 35: bf16 7x7 s1 p3, dot2, 28 x 32 tiles.
    (
        "dgrad",
        (7, 7, 1, 3, "bf16", -1),
        dict(tile_h=28, tile_w=32, rows=4, vec=4, planes=8, dot2=True),
    ),
    # 36: fp16 3x3 s1 p1, Toeplitz MFMA, 32 x 64 tiles.
    (
        "dgrad",
        (3, 3, 1, 1, "fp16", -1),
        dict(tile_h=32, tile_w=64, rows=1, vec=4, planes=4, mfma=True),
    ),
    # 37: bf16 7x7 s1 p3, Toeplitz MFMA, 64 x 64 tiles, 2 waves per plane.
    (
        "dgrad",
        (7, 7, 1, 3, "bf16", -1),
        dict(tile_h=64, tile_w=64, rows=2, vec=4, planes=2, mfma=True),
    ),
    # 38: rejected by both engines: Toeplitz MFMA at stride 2.
    (
        "fwd",
        (3, 3, 2, 1, "fp16", -1),
        dict(tile_h=32, tile_w=32, rows=1, vec=4, planes=4, mfma=True),
    ),
    # 39: rejected by both engines: dot2 and mfma together.
    (
        "fwd",
        (3, 3, 1, 1, "fp16", -1),
        dict(tile_h=32, tile_w=32, rows=1, vec=4, planes=4, dot2=True, mfma=True),
    ),
    # 40: fp16 3x3 s2 p1, dot2, 8 x 16 tiles (vec 8): the stride-2 pymod / pyfloordiv window.
    (
        "dgrad",
        (3, 3, 2, 1, "fp16", -1),
        dict(tile_h=8, tile_w=16, rows=2, vec=8, planes=8, dot2=True),
    ),
    # 41: bf16 5x5 s2 p2, dot2, 8 x 16 tiles (vec 8).
    (
        "dgrad",
        (5, 5, 2, 2, "bf16", -1),
        dict(tile_h=8, tile_w=16, rows=2, vec=8, planes=8, dot2=True),
    ),
    # 42: fp16 3x3 s1 p1 / column pad 0, dot2.
    (
        "fwd",
        (3, 3, 1, 1, "fp16", 0),
        dict(tile_h=8, tile_w=8, rows=1, vec=4, planes=4, dot2=True),
    ),
    # 43: fp16 3x3 s1 p1 / column pad 0, Toeplitz MFMA.
    (
        "fwd",
        (3, 3, 1, 1, "fp16", 0),
        dict(tile_h=16, tile_w=16, rows=1, vec=4, planes=4, mfma=True),
    ),
    # 44: bf16 3x3 s1 p1 / column pad 0, Toeplitz MFMA.
    (
        "dgrad",
        (3, 3, 1, 1, "bf16", 0),
        dict(tile_h=16, tile_w=16, rows=1, vec=4, planes=4, mfma=True),
    ),
    # 45: fp16 3x3 s1 p1 / column pad 2, dot2.
    (
        "dgrad",
        (3, 3, 1, 1, "fp16", 2),
        dict(tile_h=8, tile_w=8, rows=1, vec=4, planes=4, dot2=True),
    ),
    # 46: rejected by both engines: dot2 tile origin advancing by 12 columns.
    (
        "fwd",
        (3, 3, 1, 1, "fp16", -1),
        dict(tile_h=16, tile_w=12, rows=1, vec=4, planes=4, dot2=True),
    ),
    # 47: rejected by both engines: dot2 dgrad at stride 2 with a thread column step of 2.
    (
        "dgrad",
        (3, 3, 2, 1, "fp16", -1),
        dict(tile_h=8, tile_w=16, rows=1, vec=4, planes=4, dot2=True),
    ),
]
#: Configs past the gfx950 table: config ``_N_GFX950 + j`` is config
#: ``_GFX942[j]`` built for gfx942 (its VALU, dot2 and Toeplitz paths; 26 and 31 are refused there: no bf16 dot2, no Toeplitz MFMA).
#: Keep in lockstep with k_gfx942 in conv_direct_nchw_dw_emit.c.
_N_GFX950 = len(_CONFIGS)
_GFX942 = (0, 1, 4, 8, 9, 13, 15, 16, 19, 21, 25, 26, 31, 40)
_CONFIGS = _CONFIGS + [_CONFIGS[i] for i in _GFX942]


def _cfg(idx: int):
    if idx < 0 or idx >= len(_CONFIGS):
        raise SystemExit(f"unknown config index {idx}")
    direction, pargs, knobs = _CONFIGS[idx]
    cls, build = _DIRS[direction]
    return cls(problem=_p(*pargs), **knobs), build


def _spec(idx: int):
    return _cfg(idx)[0], "gfx950" if idx < _N_GFX950 else "gfx942"


def _build(spec, arch="gfx950"):
    for cls, build in _DIRS.values():
        if type(spec) is cls:
            return build(spec, arch=arch)
    raise TypeError(type(spec).__name__)


def main() -> int:
    return run_emit(
        _spec,
        _build,
        usage="usage: conv_direct_nchw_dw_emit.py <config_index>\n",
    )


if __name__ == "__main__":
    raise SystemExit(main())
