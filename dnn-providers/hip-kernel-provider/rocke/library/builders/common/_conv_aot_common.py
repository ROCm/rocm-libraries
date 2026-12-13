# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""What the conv AOT adapters (``convolution_backward_data``,
``convolution_backward_filter``) share: the launch bounds every plan is held
to and the digest a plan is compared with its C++ port by. The C++ mirror is
the provider's ``packs/ConvAotGeometryCommon.hpp``."""

from __future__ import annotations

from collections.abc import Iterable

INT32_MAX = (1 << 31) - 1
#: Grid y and z (and every axis of the direct compute grids).
MAX_GRID_DIM = 65535
#: A dispatch's x extent in work-items is 32-bit.
MAX_DISPATCH_ITEMS = (1 << 32) - 1
MAX_BLOCK_THREADS = 1024

_FNV_OFFSET = 0xCBF29CE484222325
_FNV_PRIME = 0x100000001B3
_U64 = (1 << 64) - 1


def fits_i32(values: Iterable[int]) -> bool:
    """Whether every value is a signed 32-bit integer."""
    return all(-INT32_MAX - 1 <= v <= INT32_MAX for v in values)


def grid_reason(grid, block: int, x_cap: int) -> str:
    """Why a ``grid`` of ``block``-thread workgroups cannot launch, or ``""``."""
    if not 1 <= block <= MAX_BLOCK_THREADS:
        return f"block of {block} threads exceeds {MAX_BLOCK_THREADS}"
    if min(grid) < 1:
        return f"empty grid {grid}"
    if grid[0] > x_cap:
        return f"grid x = {grid[0]} exceeds {x_cap}"
    # The launch's x extent in work-items (blocks times threads) is a 32-bit
    # quantity: a wide grid stays under the block-count cap and still
    # overflows it.
    if grid[0] * block > MAX_DISPATCH_ITEMS:
        return f"grid x = {grid[0]} blocks of {block} threads exceed 2^32 work-items"
    for axis, extent in zip("yz", grid[1:]):
        if extent > MAX_GRID_DIM:
            return f"grid {axis} = {extent} exceeds {MAX_GRID_DIM}"
    return ""


def fnv1a64(values: Iterable[int]) -> int:
    """FNV-1a 64 over ``values``, each as 8 little-endian bytes (two's
    complement): a plan's digest, bit for bit the C++ ``planDigest``."""
    h = _FNV_OFFSET
    for value in values:
        for byte in (value & _U64).to_bytes(8, "little"):
            h = ((h ^ byte) * _FNV_PRIME) & _U64
    return h
