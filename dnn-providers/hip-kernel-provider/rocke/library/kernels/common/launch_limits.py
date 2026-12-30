# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""HIP launch limits the host-side plans and spec validators check a grid
against. Host arithmetic only: no kernel reads them, so they never change the
emitted IR.

C twin: ``rocke/launch_limits.h`` (``ROCKE_HIP_GRID_YZ_MAX``); a test pins the
two together.
"""

from __future__ import annotations

from collections.abc import Iterable

__all__ = [
    "HIP_GRID_YZ_MAX",
    "INT32_MAX",
    "MAX_BLOCK_THREADS",
    "fits_i32",
    "grid_reason",
]

#: The largest ``gridDim.y`` / ``gridDim.z`` a HIP launch takes (x is bounded
#: by the dispatch's total work-item count instead).
HIP_GRID_YZ_MAX = 65535
#: The largest value of a signed 32-bit kernarg.
INT32_MAX = (1 << 31) - 1
#: The most threads one HIP workgroup takes.
MAX_BLOCK_THREADS = 1024


def fits_i32(values: Iterable[int]) -> bool:
    """Whether every value fits the signed 32-bit kernel ABI."""
    return all(-INT32_MAX - 1 <= v <= INT32_MAX for v in values)


def grid_reason(grid, block: int, x_cap: int, *, max_items: int | None = None) -> str:
    """Why a ``grid`` of ``block``-thread workgroups cannot launch, or ``""``.

    ``x_cap`` bounds grid x; ``max_items``, when given, also bounds
    ``grid x * block``; y and z are held to :data:`HIP_GRID_YZ_MAX`."""
    if not 1 <= block <= MAX_BLOCK_THREADS:
        return f"block of {block} threads exceeds {MAX_BLOCK_THREADS}"
    if min(grid) < 1:
        return f"empty grid {grid}"
    if grid[0] > x_cap or (max_items is not None and grid[0] * block > max_items):
        return f"grid x = {grid[0]} exceeds {x_cap}"
    for axis, extent in zip("yz", grid[1:]):
        if extent > HIP_GRID_YZ_MAX:
            return f"grid {axis} = {extent} exceeds {HIP_GRID_YZ_MAX}"
    return ""
