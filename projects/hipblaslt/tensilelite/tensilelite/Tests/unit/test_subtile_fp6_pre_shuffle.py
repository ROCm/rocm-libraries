# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The pre-shuffled fp6 byte layouts the kernels read (Fp6PreShuffle)."""

import copy
from pathlib import Path

import pytest
import yaml

from tensilelite.Common.DataType import DataType
from tensilelite.Common.Utilities import (
    TILE16_BYTES, TILE16_LOW_PLANE_BYTES, TILE16_ROWS, isPanel16K128, isSubtileC0C1Tensor,
)
from tensilelite.Contractions import fp6PreShuffleId
from tensilelite.SolutionStructs.Naming import getKernelNameMin

pytestmark = pytest.mark.unit

_STATES = Path(__file__).resolve().parent / "test_data" / "solution_records" / "states"


def preShuffledOffset(layout, row, kGroup, j, rows, k):
    """Byte j of the 24-byte group (row, kGroup) of a rows x k operand, as the
    client stages it (SwizzleStaging.hpp preShuffledFp6Offset)."""
    step, tile = kGroup // 4, row // TILE16_ROWS
    if layout == "Col256R128":
        block = (row // 256) * (k // 128) + step
        o = 64 * ((row % 256) // 16) + 16 * (kGroup % 4) + row % 16
        base = block * 24576
        return base + 16 * o + j if j < 16 else base + 16384 + 8 * o + (j - 16)
    lane = 16 * (kGroup % 4) + row % TILE16_ROWS
    block = tile * (k // 128) + step if layout == "Panel16K128" else step * (rows // TILE16_ROWS) + tile
    base = block * TILE16_BYTES
    return base + 16 * lane + j if j < 16 else base + TILE16_LOW_PLANE_BYTES + 8 * lane + (j - 16)


def test_a_block_is_two_planes_of_one_mfma_operand():
    assert TILE16_BYTES == 1536 and TILE16_LOW_PLANE_BYTES == 1024


@pytest.mark.parametrize("layout, rows", [("Tile16K128", 48), ("Panel16K128", 48), ("Col256R128", 512)])
def test_every_byte_lands_once(layout, rows):
    k = 256
    offsets = [preShuffledOffset(layout, r, g, j, rows, k)
               for r in range(rows) for g in range(k // 32) for j in range(24)]
    assert sorted(offsets) == list(range(rows * k * 3 // 4))


@pytest.mark.parametrize("rows, r0, n", [(320, 96, 48), (64, 0, 64)])
def test_tile16_k_step_of_any_run_of_tiles_is_contiguous(rows, r0, n):
    """Tile16K128: rows [r0, r0 + n) of K step 1 are one range of n * 96 bytes."""
    got = sorted(preShuffledOffset("Tile16K128", r, g, j, rows, 512)
                 for r in range(r0, r0 + n) for g in range(4, 8) for j in range(24))
    start = rows * 96 + r0 * 96
    assert got == list(range(start, start + n * 96))


@pytest.mark.parametrize("k, panel", [(512, 0), (1024, 3)])
def test_panel16_panel_is_contiguous_and_12k_bytes(k, panel):
    """Panel16K128: a 16-row panel's every K step, in K order, is one range of 12 * K bytes."""
    got = sorted(preShuffledOffset("Panel16K128", r, g, j, 64, k)
                 for r in range(panel * 16, panel * 16 + 16) for g in range(k // 32) for j in range(24))
    start = panel * 12 * k
    assert got == list(range(start, start + 12 * k))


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


def test_the_default_order_is_tile16k128():
    assert not isPanel16K128({})
    assert not isPanel16K128({"Fp6PreShuffle": "Tile16K128"})
    assert isPanel16K128({"Fp6PreShuffle": "Panel16K128"})
    assert fp6PreShuffleId({}) == 0
    assert fp6PreShuffleId({"Fp6PreShuffle": "Tile16K128"}) == 0
    assert fp6PreShuffleId({"Fp6PreShuffle": "Panel16K128"}) == 1


def _state(fp6, layout):
    state = copy.deepcopy(yaml.safe_load(open(_STATES / "gfx950-mx.yaml")))
    if fp6:
        state["UseSubtileImpl"] = True
        fp6 = DataType("F6")
        state["ProblemType"].update(DataTypeA=fp6, DataTypeB=fp6, MacDataTypeA=fp6, MacDataTypeB=fp6,
                                    SwizzleTensorA=True)
    state["Fp6PreShuffle"] = layout
    return state


def test_only_a_non_default_order_of_a_pre_shuffled_fp6_kernel_is_named():
    """Tile16K128 names a kernel as before the parameter; Panel16K128 adds a
    token, and only where an operand is pre-shuffled fp6."""
    tile16 = getKernelNameMin(_state(True, "Tile16K128"), False)
    panel16 = getKernelNameMin(_state(True, "Panel16K128"), False)
    assert "_FPS" not in tile16
    assert "_FPSPK_" in panel16
    assert panel16.replace("_FPSPK_", "_") == tile16
    assert getKernelNameMin(_state(False, "Panel16K128"), False) \
        == getKernelNameMin(_state(False, "Tile16K128"), False)


def hipblasltCol256R128Offset(row, kGroup, j, k):
    """Byte j of the 24-byte group (row, kGroup) by hipblaslt.h's formula for
    HIPBLASLT_ORDER_COL256_R128_EXT, with the operand's rows as its columns
    and its K as its rows."""
    c, ct, rt, kg = row, row // 256, (32 * kGroup) // 128, ((32 * kGroup) % 128) // 32
    o = 64 * ((c % 256) // 16) + 16 * kg + c % 16
    start = (ct * (k // 128) + rt) * 24576
    return start + 16 * o + j if j < 16 else start + 16384 + 8 * o + (j - 16)


def test_col256r128_matches_hipblaslt():
    rows, k = 512, 384
    for r in range(rows):
        for g in range(k // 32):
            for j in range(24):
                assert preShuffledOffset("Col256R128", r, g, j, rows, k) == hipblasltCol256R128Offset(r, g, j, k)


@pytest.mark.parametrize("tile", [0, 5, 16, 31])
def test_col256r128_tile_planes(tile):
    """A 16-row tile's K step is a contiguous 1 KB c0 plane and 512 B c1 plane
    inside its block (what the kernel's paired copy reads)."""
    k, block, j = 256, tile // 16, tile % 16
    rows = range(16 * tile, 16 * tile + 16)
    c0 = sorted(preShuffledOffset("Col256R128", r, g, b, 512, k) for r in rows for g in range(4) for b in range(16))
    c1 = sorted(preShuffledOffset("Col256R128", r, g, b, 512, k) for r in rows for g in range(4) for b in range(16, 24))
    base = block * (k // 128) * 24576
    assert c0 == list(range(base + 1024 * j, base + 1024 * j + 1024))
    assert c1 == list(range(base + 16384 + 512 * j, base + 16384 + 512 * j + 512))
