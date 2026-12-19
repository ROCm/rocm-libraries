#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# Python reference emitter of the attention dropout dump parity pair: prints
# the LLVM IR of build_attention_dropout_dump for config argv[1], byte-compared
# with attention_dropout_dump_emit.c.
#
# Config index map:
#   0  -- gfx942
#   1  -- gfx950
#   2  -- gfx90a (rejected by both engines: no dump kernel there)
#   3  -- gfx950, block_threads 128
#   4  -- gfx942, block_threads 96 (rejected by both engines: not a power of two)
from kernels.common.attention_dropout_dump import (
    AttentionDropoutDumpSpec,
    build_attention_dropout_dump,
)
from _emit_common import run_emit

_CONFIGS = (
    ("gfx942", 256),
    ("gfx950", 256),
    ("gfx90a", 256),
    ("gfx950", 128),
    ("gfx942", 96),
)


# Configs both engines must reject, with the reason each one pins: run_diff
# requires the regex in both engines' stderr (BOTH_REJECTED alone accepts any
# reason, a typo included).
_EXPECTED_REJECTIONS = {
    2: r"attention dropout dump: arch must be one of gfx942, gfx950, got 'gfx90a'",
    4: r"attention dropout dump: block_threads must be a power of two in \[64, 1024\], got 96",
}


def _spec(idx: int):
    if not 0 <= idx < len(_CONFIGS):
        raise SystemExit(f"unknown config index {idx}")
    arch, block_threads = _CONFIGS[idx]
    return AttentionDropoutDumpSpec(block_threads=block_threads), arch


def main() -> int:
    return run_emit(
        _spec,
        build_attention_dropout_dump,
        usage="usage: attention_dropout_dump_emit.py <config_index>\n",
    )


if __name__ == "__main__":
    raise SystemExit(main())
