# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Cacheline-image LDS layout of canonical fp6 operands (SubtileFp6Cachelines)."""

import pytest

from tensilelite.Components.Subtile.SubtileFp6Cachelines import (
    laneAddress, cachelineKRange,
)

IMAGE_BYTES = 32 * 1024  # 256 rows


def test_cacheline_k_ranges_cover_each_k_step_bytes():
    """Cacheline p is read by exactly the K steps whose 96 B touch its 128 B."""
    assert [cachelineKRange(p) for p in range(6)] == [(0, 2), (1, 3), (2, 4), (4, 6), (5, 7), (6, 8)]


@pytest.mark.parametrize("k", range(4))
@pytest.mark.parametrize("c", range(3))
def test_reads_are_bank_conflict_free(k, c):
    """Each half-wave of a b64 read touches every bank at most once."""
    for half in range(2):
        banks = {}
        for lane in range(32 * half, 32 * half + 32):
            a = laneAddress(k, c, lane, IMAGE_BYTES)
            for dword in (a // 4, a // 4 + 1):
                banks.setdefault(dword % 64, set()).add(dword)
        assert max(len(d) for d in banks.values()) == 1
