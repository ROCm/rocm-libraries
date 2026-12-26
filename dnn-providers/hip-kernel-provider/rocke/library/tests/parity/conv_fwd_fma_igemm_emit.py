#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# tests/parity/conv_fwd_fma_igemm_emit.py -- Python reference emitter for the
# scalar-FMA implicit-GEMM forward convolution (conv_fwd_fma_igemm) parity
# harness. Selects one of N sampled spec configs by argv[1], builds the
# ConvFwdFmaIgemmSpec, builds the kernel via
# build_conv_fwd_fma_igemm(spec, arch=<cfg arch>) and prints the LLVM IR to
# stdout so it can be byte-compared with the C emitter
# conv_fwd_fma_igemm_emit.c.
#
# Config index map:
#   0  -- fp32, NHWC, tile_n 128, gfx1151
#   1  -- fp32, NCHW, tile_n 128, gfx1151
#   2  -- fp16, NHWC, tile_n 64, gfx1151
#   3  -- bf16, NCHW, tile_n 32, gfx1151
#   4  -- fp32, NHWC, tile_n 32, bias, gfx1151
#   5  -- fp16, NCHW, tile_n 64, bias, gfx1151
#   6  -- fp32, NHWC, tile_n 64, bias + activation, gfx1151
#   7  -- bf16, NCHW, tile_n 128, bias + activation, gfx1151
#   8  -- fp32, NHWC, tile_n 32, bias + activation + residual, gfx1151
#   9  -- fp16, NCHW, tile_n 64, bias + activation + residual, gfx1151
#   10 -- fp32, NHWC, tile_n 128, gfx1201
#   11 -- bf16, NHWC, tile_n 128, bias + activation + residual, gfx1100
#   12 -- dtype fp64 (rejected by both engines)
#   13 -- tile_n 48 (rejected by both engines)
#   14 -- activation without bias (rejected by both engines)
#   15 -- residual without activation (rejected by both engines)
#   16 -- dtype None / NULL (rejected by both engines, not defaulted)
from kernels.common.conv_fwd_fma_igemm import (
    ConvFwdFmaIgemmSpec,
    build_conv_fwd_fma_igemm,
)
from _emit_common import run_emit

_BIAS = dict(has_bias=True)
_ACT = dict(has_bias=True, has_act=True)
_RES = dict(has_bias=True, has_act=True, has_residual=True)

_CONFIGS = {
    0: (dict(dtype="fp32", channels_last=True, tile_n=128), "gfx1151"),
    1: (dict(dtype="fp32", channels_last=False, tile_n=128), "gfx1151"),
    2: (dict(dtype="fp16", channels_last=True, tile_n=64), "gfx1151"),
    3: (dict(dtype="bf16", channels_last=False, tile_n=32), "gfx1151"),
    4: (dict(dtype="fp32", channels_last=True, tile_n=32, **_BIAS), "gfx1151"),
    5: (dict(dtype="fp16", channels_last=False, tile_n=64, **_BIAS), "gfx1151"),
    6: (dict(dtype="fp32", channels_last=True, tile_n=64, **_ACT), "gfx1151"),
    7: (dict(dtype="bf16", channels_last=False, tile_n=128, **_ACT), "gfx1151"),
    8: (dict(dtype="fp32", channels_last=True, tile_n=32, **_RES), "gfx1151"),
    9: (dict(dtype="fp16", channels_last=False, tile_n=64, **_RES), "gfx1151"),
    10: (dict(dtype="fp32", channels_last=True, tile_n=128), "gfx1201"),
    11: (dict(dtype="bf16", channels_last=True, tile_n=128, **_RES), "gfx1100"),
    12: (dict(dtype="fp64"), "gfx1151"),
    13: (dict(tile_n=48), "gfx1151"),
    14: (dict(has_act=True), "gfx1151"),
    15: (dict(has_bias=True, has_residual=True), "gfx1151"),
    16: (dict(dtype=None), "gfx1151"),
}


def _spec(idx: int):
    if idx not in _CONFIGS:
        raise SystemExit(f"unknown config index {idx}")
    kw, arch = _CONFIGS[idx]
    return ConvFwdFmaIgemmSpec(**kw), arch


def main() -> int:
    return run_emit(
        _spec,
        build_conv_fwd_fma_igemm,
        usage="usage: conv_fwd_fma_igemm_emit.py <config_index>\n",
    )


if __name__ == "__main__":
    raise SystemExit(main())
