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
from kernels.common.attention_dropout_dump import (
    AttentionDropoutDumpSpec,
    build_attention_dropout_dump,
)
from _emit_common import run_emit

_ARCHS = ("gfx942", "gfx950", "gfx90a")


def _spec(idx: int):
    if not 0 <= idx < len(_ARCHS):
        raise SystemExit(f"unknown config index {idx}")
    return AttentionDropoutDumpSpec(), _ARCHS[idx]


def main() -> int:
    return run_emit(
        _spec,
        build_attention_dropout_dump,
        usage="usage: attention_dropout_dump_emit.py <config_index>\n",
    )


if __name__ == "__main__":
    raise SystemExit(main())
