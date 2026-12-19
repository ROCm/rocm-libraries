# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Broken ``ChunkTiles`` workspaces for the direct KDA ``run_prep`` / ``run_scan``
guard tests of both arches: one tile broken in one way, every other tile right,
with the refusal ``builders.common.kda_host.check_tiles`` must raise. Stubs only:
nothing allocates, compiles or launches."""

from __future__ import annotations

from types import SimpleNamespace

TILES = ("a", "gk", "gq", "aqk", "kt", "dec")
#: Each way a tile can be refused: absent, ``None``, too few elements, a dtype
#: other than the kernel's, a right shape and dtype with too few bytes, and a
#: right shape, dtype and byte count that is not dense in memory.
KINDS = ("missing", "none", "short", "dtype", "bytes", "strided")

_END = "the kernel would read or write past its end"


def _stub(shape, dtype, nbytes, dense=True):
    return SimpleNamespace(
        shape=tuple(shape),
        dtype=dtype,
        nbytes=int(nbytes),
        is_contiguous=lambda: dense,
    )


def _numel(tile, num_tiles, chunk, head_k):
    return {
        "a": num_tiles * chunk * chunk,
        "aqk": num_tiles * chunk * chunk,
        "gk": num_tiles * chunk * head_k,
        "gq": num_tiles * chunk * head_k,
        "kt": num_tiles * chunk * head_k,
        "dec": num_tiles * head_k,
    }[tile]


def right_workspace(num_tiles, chunk, head_k):
    """The six tiles ``check_tiles`` wants for ``num_tiles`` chunks."""
    ws = {}
    for tile in TILES:
        numel = _numel(tile, num_tiles, chunk, head_k)
        dtype, itemsize = ("fp32", 4) if tile == "dec" else ("bf16", 2)
        ws[tile] = _stub((numel,), dtype, numel * itemsize)
    return ws


def broken_workspace(tile, kind, num_tiles, chunk, head_k):
    """``(ws, refusal)``: ``right_workspace`` with ``tile`` broken as ``kind``, and
    the whole text of the ``ValueError`` ``check_tiles`` raises for it."""
    ws = right_workspace(num_tiles, chunk, head_k)
    numel = _numel(tile, num_tiles, chunk, head_k)
    dtype, itemsize = ("fp32", 4) if tile == "dec" else ("bf16", 2)
    if kind == "missing":
        del ws[tile]
        return ws, f"ws is missing required tile {tile!r}"
    if kind == "none":
        ws[tile] = None
        return ws, f"ws[{tile!r}] must not be None"
    if kind == "short":
        ws[tile] = _stub((numel - 1,), dtype, (numel - 1) * itemsize)
        return ws, (
            f"{tile} holds {numel - 1} elements but the launch addresses {numel}; "
            f"{_END}"
        )
    if kind == "dtype":
        wrong, wrong_size = ("bf16", 2) if tile == "dec" else ("fp32", 4)
        ws[tile] = _stub((numel,), wrong, numel * wrong_size)
        return ws, (
            f"{tile} dtype {wrong!r} != {dtype!r}; the kernel would reinterpret "
            "these bytes"
        )
    if kind == "bytes":
        ws[tile] = _stub((numel,), dtype, numel * itemsize - 1)
        return ws, (
            f"{tile} holds {numel * itemsize - 1} bytes but the launch addresses "
            f"{numel * itemsize} bytes; {_END}"
        )
    if kind == "strided":
        ws[tile] = _stub((numel,), dtype, numel * itemsize, dense=False)
        return ws, f"{tile} must be contiguous; the kernel addresses it densely"
    raise ValueError(kind)


def refusal_pattern(text):
    """The whole refusal as a ``pytest.raises(match=...)`` pattern."""
    import re

    return f"^{re.escape(text)}$"


__all__ = [
    "KINDS",
    "TILES",
    "broken_workspace",
    "refusal_pattern",
    "right_workspace",
]
