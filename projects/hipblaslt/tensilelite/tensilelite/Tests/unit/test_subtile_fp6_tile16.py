# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Tile16K128 fp6 pre-shuffle: its sizes, its id and its place in kernel names."""

import pytest

from tensilelite.Common.Utilities import (
    C0C1_BLOCK_BYTES, C0C1_LOW_PLANE_BYTES, FP6_PRESHUFFLE_IDS, TILE16_BYTES,
    TILE16_LOW_PLANE_BYTES, TILE16_ROWS, isSubtileTile16Tensor,
)
from tensilelite.Common.DataType import DataType

pytestmark = pytest.mark.unit


def tile16Offset(row, kGroup, j, rows):
    """Byte j of the 24-byte group (row, kGroup), as the client stages it
    (SwizzleStaging.hpp tile16K128Offset)."""
    step, tile = kGroup // 4, row // TILE16_ROWS
    lane = 16 * (kGroup % 4) + row % TILE16_ROWS
    base = (step * (rows // TILE16_ROWS) + tile) * TILE16_BYTES
    return base + 16 * lane + j if j < 16 else base + TILE16_LOW_PLANE_BYTES + 8 * lane + (j - 16)


def test_a_tile16_is_a_sixteenth_of_a_col256_block():
    assert TILE16_BYTES * 16 == C0C1_BLOCK_BYTES
    assert TILE16_LOW_PLANE_BYTES * 16 == C0C1_LOW_PLANE_BYTES


def test_ids_keep_col256_as_zero():
    assert FP6_PRESHUFFLE_IDS == {"Col256R128": 0, "Tile16K128": 1}


@pytest.mark.parametrize("rows, macroTile, tileIndex", [(320, 320, 0), (1280, 192, 3), (784, 64, 5)])
def test_a_k_step_of_any_macro_tile_is_contiguous(rows, macroTile, tileIndex):
    """K step s of macro tile w is bytes [s * rows + w * MT, ... + MT) * 96, whatever MT."""
    k = 512
    for step in range(k // 128):
        got = sorted(tile16Offset(r, 4 * step + g, j, rows)
                     for r in range(tileIndex * macroTile, min((tileIndex + 1) * macroTile, rows))
                     for g in range(4) for j in range(24))
        start = (step * rows + tileIndex * macroTile) * 96
        assert got == list(range(start, start + len(got)))


def test_every_byte_lands_once():
    rows, k = 48, 256
    offsets = [tile16Offset(r, g, j, rows) for r in range(rows) for g in range(k // 32) for j in range(24)]
    assert sorted(offsets) == list(range(rows * k * 3 // 4))


@pytest.mark.parametrize("layout, dtype, swizzle, expected", [
    ("Tile16K128", "F6", True, True),
    ("Col256R128", "F6", True, False),
    ("Tile16K128", "F6", False, False),
    ("Tile16K128", "F8", True, False),
])
def test_tile16_operand(layout, dtype, swizzle, expected):
    kernel = {"UseSubtileImpl": True, "Fp6PreShuffle": layout,
              "ProblemType": {"SwizzleTensorA": swizzle, "DataTypeA": DataType(dtype)}}
    assert isSubtileTile16Tensor(kernel, "A") is expected
