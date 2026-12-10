#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# tests/parity/conv_dgrad_weight_flip_emit.py -- Python reference emitter for
# the dgrad weight flip (conv_dgrad_weight_flip: W -> W', so a stride-1 dgrad
# runs through the forward kernels) parity harness. Selects one of N sampled
# spec configs by argv[1], builds the DgradWeightFlipSpec, builds the kernel via
# build_conv_dgrad_weight_flip(spec, arch=<cfg arch>) and prints the LLVM IR to
# stdout so it can be byte-compared with the C emitter
# conv_dgrad_weight_flip_emit.c.
#
# Config index map:
#   0  -- block 64 (the cached binary), gfx1201
#   1  -- block 32, gfx1200
#   2  -- block 128, gfx12-generic
#   3  -- block 256, gfx1201
#   4  -- block 64, gfx950
#   5  -- block 64, gfx1250
#   6  -- block 64, name override, gfx1201
#   7  -- block 48 (rejected by both engines)
#   8  -- block 512 (rejected by both engines)
from kernels.common.conv_dgrad_weight_flip import (
    DgradWeightFlipSpec,
    build_conv_dgrad_weight_flip,
)
from _emit_common import run_emit

_CONFIGS = {
    0: (dict(block_size=64), "gfx1201"),
    1: (dict(block_size=32), "gfx1200"),
    2: (dict(block_size=128), "gfx12-generic"),
    3: (dict(block_size=256), "gfx1201"),
    4: (dict(block_size=64), "gfx950"),
    5: (dict(block_size=64), "gfx1250"),
    6: (dict(block_size=64, name="conv_dgrad_wflip_parity"), "gfx1201"),
    7: (dict(block_size=48), "gfx1201"),
    8: (dict(block_size=512), "gfx1201"),
}


def _spec(idx: int):
    if idx not in _CONFIGS:
        raise SystemExit(f"unknown config index {idx}")
    kw, arch = _CONFIGS[idx]
    return DgradWeightFlipSpec(**kw), arch


def main() -> int:
    return run_emit(
        _spec,
        build_conv_dgrad_weight_flip,
        usage="usage: conv_dgrad_weight_flip_emit.py <config_index>\n",
    )


if __name__ == "__main__":
    raise SystemExit(main())
