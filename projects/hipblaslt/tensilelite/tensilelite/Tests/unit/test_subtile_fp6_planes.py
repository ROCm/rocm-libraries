# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Line-plane LDS layout of canonical fp6 operands (SubtileFp6Planes)."""

import pytest

from tensilelite.Components.Subtile.SubtileFp6Planes import (
    laneAddress, lrAddressGroups, planeKRange,
)

PLANE_BYTES = 32 * 1024  # 256 rows


def test_plane_k_ranges_cover_each_k_step_bytes():
    """Plane p is read by exactly the K steps whose 96 B touch its 128 B."""
    assert [planeKRange(p) for p in range(6)] == [(0, 2), (1, 3), (2, 4), (4, 6), (5, 7), (6, 8)]


@pytest.mark.parametrize("k", range(4))
@pytest.mark.parametrize("c", range(3))
def test_reads_are_bank_conflict_free(k, c):
    """Each half-wave of a b64 read touches every bank at most once."""
    for half in range(2):
        banks = {}
        for lane in range(32 * half, 32 * half + 32):
            a = laneAddress(k, c, lane, PLANE_BYTES)
            for dword in (a // 4, a // 4 + 1):
                banks.setdefault(dword % 64, set()).add(dword)
        assert max(len(d) for d in banks.values()) == 1


@pytest.mark.parametrize("numKSteps", [4, 8])
@pytest.mark.parametrize("maxImmediate", [1 << 20, 0xffff - 14 * 1024])
def test_address_groups_reproduce_every_read(numKSteps, maxImmediate):
    """A read's address is its group register plus an immediate in range.

    Twelve address patterns cover any DepthU; a bounded immediate (room for
    the tile offset under the 16-bit ds_read offset) splits groups planes
    apart."""
    reps, readMap = lrAddressGroups(numKSteps, PLANE_BYTES, maxImmediate=maxImmediate)
    if maxImmediate >= 1 << 20:
        assert len(reps) == 12
    for (k, c), (reg, imm) in readMap.items():
        rk, rc = reps[reg]
        assert 0 <= imm <= maxImmediate
        for lane in range(64):
            assert laneAddress(k, c, lane, PLANE_BYTES) == laneAddress(rk, rc, lane, PLANE_BYTES) + imm
