# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The pre-shuffled fp6 (Tile16K128) byte layout the kernels read."""

import pytest

from tensilelite.Common.DataType import DataType
from tensilelite.Common.Utilities import (
    TILE16_BYTES, TILE16_LOW_PLANE_BYTES, TILE16_ROWS, isSubtileC0C1Tensor,
)

pytestmark = pytest.mark.unit


def tile16Offset(row, kGroup, j, rows):
    """Byte j of the 24-byte group (row, kGroup), as the client stages it
    (SwizzleStaging.hpp tile16K128Offset)."""
    step, tile = kGroup // 4, row // TILE16_ROWS
    lane = 16 * (kGroup % 4) + row % TILE16_ROWS
    base = (step * (rows // TILE16_ROWS) + tile) * TILE16_BYTES
    return base + 16 * lane + j if j < 16 else base + TILE16_LOW_PLANE_BYTES + 8 * lane + (j - 16)


def test_a_tile_is_two_planes_of_one_mfma_operand():
    assert TILE16_BYTES == 1536 and TILE16_LOW_PLANE_BYTES == 1024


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


@pytest.mark.parametrize("dtype, swizzle, subtile, expected", [
    ("F6", True, True, True),
    ("B6", True, True, True),
    ("F6", False, True, False),
    ("F8", True, True, False),
    ("F6", True, False, False),
])
def test_pre_shuffled_fp6_operand(dtype, swizzle, subtile, expected):
    kernel = {"UseSubtileImpl": subtile,
              "ProblemType": {"SwizzleTensorA": swizzle, "DataTypeA": DataType(dtype)}}
    assert isSubtileC0C1Tensor(kernel, "A") is expected
