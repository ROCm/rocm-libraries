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
#   9-15 -- the zero-halo image pre-pass (HaloPadSpec / build_conv_halo_pad):
#   9  -- fp32 copy, vec 4
#   10 -- pre-split, group 4, vec 4
#   11 -- pre-split, group 2, vec 4
#   12 -- pre-split, group 1, vec 1 (scalar split)
#   13 -- fp32 copy, vec 1
#   14 -- fp32 copy, vec 2, block 128
#   15 -- pre-split, group 4, vec 2 (rejected by both engines)
from _emit_common import run_emit

from kernels.common.conv_tf32_presplit import (
    HaloPadSpec,
    Tf32PresplitSpec,
    build_conv_halo_pad,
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

# Halo pre-pass configs (keep in lockstep with conv_tf32_presplit_emit.c).
_HALO_CONFIGS = {
    9: dict(group=0, vec=4),
    10: dict(group=4, vec=4),
    11: dict(group=2, vec=4),
    12: dict(group=1, vec=1),
    13: dict(group=0, vec=1),
    14: dict(group=0, vec=2, block_size=128),
    15: dict(group=4, vec=2),
}


def _spec(idx: int):
    if idx in _HALO_CONFIGS:
        return HaloPadSpec(**_HALO_CONFIGS[idx]), "gfx950"
    if idx not in _CONFIGS:
        raise SystemExit(f"unknown config index {idx}")
    return Tf32PresplitSpec(**_CONFIGS[idx]), "gfx950"


def _build(spec, arch="gfx950"):
    if isinstance(spec, HaloPadSpec):
        return build_conv_halo_pad(spec, arch=arch)
    return build_conv_tf32_presplit(spec, arch=arch)


def main() -> int:
    return run_emit(
        _spec,
        _build,
        usage="usage: conv_tf32_presplit_emit.py <config_index>\n",
    )


if __name__ == "__main__":
    raise SystemExit(main())
