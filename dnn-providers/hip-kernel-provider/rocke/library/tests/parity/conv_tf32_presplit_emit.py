#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# tests/parity/conv_tf32_presplit_emit.py -- Python reference emitter for the
# TF32 global pre-split pre-pass (conv_tf32_presplit) parity harness. Selects
# one of N sampled spec configs by argv[1], builds the Tf32PresplitSpec, builds
# the kernel via build_conv_tf32_presplit(spec, arch=<cfg arch>) and prints the
# LLVM IR to stdout so it can be byte-compared with the C emitter
# conv_tf32_presplit_emit.c.
#
# Config index map:
#   0  -- group 4, vec 4, gfx950
#   1  -- group 2, vec 4, gfx950
#   2  -- group 1, vec 4, gfx950
#   3  -- group 2, vec 2, gfx950
#   4  -- group 1, vec 2, gfx950
#   5  -- group 1, vec 1 (scalar split), gfx950
#   6  -- group 4, vec 4, block 128, gfx950
#   7  -- group 4, vec 2 (rejected by both engines)
#   8  -- group 3 (rejected by both engines)
from _emit_common import run_emit

from kernels.common.conv_tf32_presplit import (
    Tf32PresplitSpec,
    build_conv_tf32_presplit,
)

_CONFIGS = {
    0: dict(group=4, vec=4),
    1: dict(group=2, vec=4),
    2: dict(group=1, vec=4),
    3: dict(group=2, vec=2),
    4: dict(group=1, vec=2),
    5: dict(group=1, vec=1),
    6: dict(group=4, vec=4, block_size=128),
    7: dict(group=4, vec=2),
    8: dict(group=3, vec=3),
}


def _spec(idx: int):
    if idx not in _CONFIGS:
        raise SystemExit(f"unknown config index {idx}")
    return Tf32PresplitSpec(**_CONFIGS[idx]), "gfx950"


def main() -> int:
    return run_emit(
        _spec,
        build_conv_tf32_presplit,
        usage="usage: conv_tf32_presplit_emit.py <config_index>\n",
    )


if __name__ == "__main__":
    raise SystemExit(main())
