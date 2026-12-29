# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The signed 32-bit kernel ABI and launch limits of a packaged 2-D wgrad.

One copy of the rules both wgrad gates apply: the gfx950 wgrad AOT adapter
(``builders.common.convolution_backward_filter._problem_error``) and the
grouped-convolution dispatcher (``dispatch.grouped_convolution``), which sits
below the builders and so cannot import the adapter. The provider's C++
``deriveGeometry`` (``packs/ConvWgradAotGeometry.hpp``) mirrors them.

Every extent must be an ``int`` (a ``bool``, a float such as ``2.0`` or a
string such as ``"1"`` is refused, never coerced), so a request the adapter
refuses is never truncated into one the dispatcher admits.
"""

from __future__ import annotations

from collections.abc import Sequence

__all__ = [
    "INT32_MAX",
    "MAX_BLOCK_THREADS",
    "MAX_DISPATCH_ITEMS",
    "MAX_GRID_DIM",
    "grid_reason",
    "wgrad_abi_errors",
]

INT32_MAX = (1 << 31) - 1
#: Grid y and z (and every axis of the direct compute grids).
MAX_GRID_DIM = 65535
#: A dispatch's x extent in work-items is 32-bit.
MAX_DISPATCH_ITEMS = (1 << 32) - 1
MAX_BLOCK_THREADS = 1024

#: Bytes of one dY / X element: every wgrad catalog dtype (fp16, bf16).
_IO_ELEM_BYTES = 2


def grid_reason(grid: Sequence[int], block: int, x_cap: int) -> str:
    """Why a ``grid`` of ``block``-thread workgroups cannot launch, or ``""``."""
    if not 1 <= block <= MAX_BLOCK_THREADS:
        return f"block of {block} threads exceeds {MAX_BLOCK_THREADS}"
    if min(grid) < 1:
        return f"empty grid {tuple(grid)}"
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


def _is_int(value) -> bool:
    return type(value) is int


def wgrad_abi_errors(
    *,
    N,
    Hi,
    Wi,
    C,
    K,
    Y,
    X,
    sH,
    sW,
    pH,
    pW,
    dH,
    dW,
    groups,
) -> list[str]:
    """Why a 2-D NHWC wgrad of these extents leaves the packaged kernels'
    signed 32-bit ABI (empty when it fits), in check order.

    Checked: every extent, stride and dilation a positive ``int`` that fits
    i32, both paddings non-negative i32, ``groups`` in ``[1, 65535]`` (grid
    z) and dividing ``C`` and ``K``, the padded extents and effective filter
    within i32 descriptor arithmetic, a positive output, and the byte counts
    of dY and X (whole batch: wgrad's reduction spans ``N``, so there is no
    per-image batch slice to shrink them) and of dW at the widest (fp32)
    element width a packaged family bakes. The type and range checks come
    first; when one fails, the arithmetic after them is not attempted.
    """
    errors: list[str] = []
    for name, value in (
        ("N", N),
        ("Hi", Hi),
        ("Wi", Wi),
        ("C", C),
        ("K", K),
        ("Y", Y),
        ("X", X),
        ("sH", sH),
        ("sW", sW),
        # The dilations are labelled in full: a bare ``dW`` would read as the
        # weight-gradient tensor the byte-count refusal below calls ``dW``.
        ("dilation_h", dH),
        ("dilation_w", dW),
    ):
        if not _is_int(value) or not 0 < value <= INT32_MAX:
            errors.append(f"{name} must be a positive signed 32-bit integer")
    for name, value in (("pH", pH), ("pW", pW)):
        if not _is_int(value) or not 0 <= value <= INT32_MAX:
            errors.append(f"{name} must be a nonnegative signed 32-bit integer")
    if not _is_int(groups) or not 0 < groups <= MAX_GRID_DIM:
        errors.append(f"groups must be an integer in [1, {MAX_GRID_DIM}] (grid z)")
    if errors:
        return errors
    if C % groups:
        errors.append(f"C={C} is not divisible by groups={groups}")
    if K % groups:
        errors.append(f"K={K} is not divisible by groups={groups}")
    for label, value in (
        ("padded height", Hi + 2 * pH),
        ("padded width", Wi + 2 * pW),
        ("effective filter height", dH * (Y - 1) + 1),
        ("effective filter width", dW * (X - 1) + 1),
    ):
        if value > INT32_MAX:
            errors.append(f"{label} exceeds signed 32-bit descriptor arithmetic")
    if errors:
        return errors
    Ho = (Hi + 2 * pH - (dH * (Y - 1) + 1)) // sH + 1
    Wo = (Wi + 2 * pW - (dW * (X - 1) + 1)) // sW + 1
    if Ho <= 0 or Wo <= 0:
        return ["convolution has nonpositive output (dY) spatial dimensions"]
    for label, size in (
        ("dY", N * Ho * Wo * K * _IO_ELEM_BYTES),
        ("X", N * Hi * Wi * C * _IO_ELEM_BYTES),
        ("dW", K * Y * X * (C // groups) * 4),
    ):
        if size > INT32_MAX:
            errors.append(f"{label} byte count exceeds the signed 32-bit kernel ABI")
    return errors
