#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# tests/parity/conv_dgrad_depth_fold_emit.py -- Python reference emitter for the
# depth-fold dgrad helpers (conv_dgrad_depth_fold) parity harness. Selects one
# of N spec configs by argv[1], builds the DgradDepthFoldSpec, builds the
# kernel via build_conv_dgrad_depth_fold(spec, arch=gfx950) and prints the LLVM
# IR to stdout so it can be byte-compared with conv_dgrad_depth_fold_emit.c.
#
# Config index map:
#   0  -- weights, block 256
#   1  -- overlap_add, block 256
#   2  -- weights, block 64
#   3  -- overlap_add, block 128
#   4  -- overlap_add, block 1024
#   5  -- block 96 (rejected by both engines)
#   6  -- gather, block 256
#   7  -- gather, block 64
from _emit_common import run_emit

from kernels.common.conv_dgrad_depth_fold import (
    DgradDepthFoldSpec,
    build_conv_dgrad_depth_fold,
)

_CONFIGS = {
    0: dict(kind="weights"),
    1: dict(kind="overlap_add"),
    2: dict(kind="weights", block_size=64),
    3: dict(kind="overlap_add", block_size=128),
    4: dict(kind="overlap_add", block_size=1024),
    5: dict(kind="overlap_add", block_size=96),
    6: dict(kind="gather"),
    7: dict(kind="gather", block_size=64),
}


def _spec(idx: int):
    if idx not in _CONFIGS:
        raise SystemExit(f"unknown config index {idx}")
    return DgradDepthFoldSpec(**_CONFIGS[idx]), "gfx950"


def main() -> int:
    return run_emit(
        _spec,
        build_conv_dgrad_depth_fold,
        usage="usage: conv_dgrad_depth_fold_emit.py <config_index>\n",
    )


if __name__ == "__main__":
    raise SystemExit(main())
