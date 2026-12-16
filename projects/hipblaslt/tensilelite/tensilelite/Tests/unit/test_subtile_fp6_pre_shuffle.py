# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The pre-shuffled fp6 byte layout the kernels read."""

import pytest

from tensilelite.Common.DataType import DataType
from tensilelite.Common.Utilities import (
    TILE16_BYTES, TILE16_LOW_PLANE_BYTES, TILE16_ROWS, isSubtilePreShuffledFp6Tensor,
)

pytestmark = pytest.mark.unit


def preShuffledOffset(row, kGroup, j, k):
    """Byte j of the 24-byte group (row, kGroup) of an operand with k K, as the
    client stages it (SwizzleStaging.hpp preShuffledFp6Offset)."""
    step, panel = kGroup // 4, row // TILE16_ROWS
    lane = 16 * (kGroup % 4) + row % TILE16_ROWS
    base = (panel * (k // 128) + step) * TILE16_BYTES
    return base + 16 * lane + j if j < 16 else base + TILE16_LOW_PLANE_BYTES + 8 * lane + (j - 16)


def test_a_block_is_two_planes_of_one_mfma_operand():
    assert TILE16_BYTES == 1536 and TILE16_LOW_PLANE_BYTES == 1024


@pytest.mark.parametrize("k, panel", [(512, 0), (1024, 3)])
def test_a_panel_is_contiguous_and_12k_bytes(k, panel):
    """A 16-row panel's every K step, in K order, is one range of 12 * K bytes."""
    got = sorted(preShuffledOffset(r, g, j, k)
                 for r in range(panel * 16, panel * 16 + 16) for g in range(k // 32) for j in range(24))
    start = panel * 12 * k
    assert got == list(range(start, start + 12 * k))


def test_k_steps_of_a_panel_are_consecutive_blocks():
    k = 512
    for step in range(k // 128):
        offsets = [preShuffledOffset(r, 4 * step + g, j, k) for r in range(16) for g in range(4) for j in range(24)]
        assert min(offsets) == step * TILE16_BYTES and max(offsets) == (step + 1) * TILE16_BYTES - 1


def test_every_byte_lands_once():
    rows, k = 48, 256
    offsets = [preShuffledOffset(r, g, j, k) for r in range(rows) for g in range(k // 32) for j in range(24)]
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
    assert isSubtilePreShuffledFp6Tensor(kernel, "A") is expected
