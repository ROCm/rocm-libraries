# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Launch helpers of the gfx942 wgrad AOT packaging adapter
(:mod:`builders.common.convolution_backward_filter_gfx942`): the bounds a plan's
launch must fit, the by-value kernargs of a ``ConvArgs`` step, and the FNV-1a
digest a native pack compares its plan against. Host arithmetic only. (The
dgrad and gfx950 wgrad adapters share :mod:`builders.common._conv_aot_common`.)
"""

from __future__ import annotations

from collections.abc import Iterable

# The launch bounds live with the grid limit in the kernels layer, where the
# dispatcher (which may not import builders) reads them too.
from kernels.common.launch_limits import (
    INT32_MAX,
    MAX_BLOCK_THREADS,
    fits_i32,
    grid_reason,
)

__all__ = [
    "INT32_MAX",
    "MAX_BLOCK_THREADS",
    "MAX_DISPATCH_ITEMS",
    "fits_i32",
    "fnv1a64",
    "grid_reason",
    "launch_values",
]

#: gridDim.x * blockDim.x of one dispatch (HSA's 32-bit grid size).
MAX_DISPATCH_ITEMS = (1 << 32) - 1

_FNV_OFFSET = 0xCBF29CE484222325
_FNV_PRIME = 0x100000001B3
_U64 = (1 << 64) - 1

#: Kernargs a plan binds as buffers rather than passing by value: the dgrad
#: record table and the two-stage wgrad scratch.
_BOUND_POINTERS = ("sub_gemm_buf", "ws_ptr")


def launch_values(conv_args, bytes_: tuple[int, int, int], **extra) -> tuple:
    """``ConvArgs.to_launch_values`` past the operands and their sizes, as
    ``(name, value)`` pairs in ABI order -- the by-value ones: the record-table
    pointer and a two-stage launch's ``ws_ptr`` are left out (the plan binds
    them as buffers)."""
    values = conv_args.to_launch_values(0, 0, 0, *bytes_, **extra)
    names = [name for name, _ in conv_args.arg_names(two_stage="ws_ptr" in extra)]
    return tuple(
        (name, values[name]) for name in names[6:] if name not in _BOUND_POINTERS
    )


def fnv1a64(values: Iterable[int]) -> int:
    """FNV-1a 64 over ``values``, each as 8 little-endian bytes (two's
    complement)."""
    h = _FNV_OFFSET
    for value in values:
        for byte in (value & _U64).to_bytes(8, "little"):
            h = ((h ^ byte) * _FNV_PRIME) & _U64
    return h
