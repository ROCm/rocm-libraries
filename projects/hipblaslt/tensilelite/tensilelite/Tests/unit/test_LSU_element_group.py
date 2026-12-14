################################################################################
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
################################################################################
"""Unit tests for LSUOn.findLSUElementGroup.

LocalSplitU gives LSU wave k the elements [k*idxGrp, (k+1)*idxGrp) of every block of lsu*idxGrp
elements, and stores them at wave 0's coordinate + k*(offset0, offset1). That single offset has to
hold for every group of every block, otherwise the kernel stores to the wrong places. The inputs here
are synthetic store-element coordinates; no GPU or writer is needed.
"""
import pytest

from tensilelite.Components.LSU import LSUOn

find = LSUOn.findLSUElementGroup


def _columns(rowsPerColumn, numColumns):
    """Elements enumerated column by column, as the store elements of a wave tile are."""
    c0 = [r for _ in range(numColumns) for r in rowsPerColumn]
    c1 = [c for c in range(numColumns) for _ in rowsPerColumn]
    return c0, c1


def test_lsu2_even_elements_per_column_pairs_neighbours():
    # MIWT0=6 along M: 6 elements per column, 16 rows apart. Every neighbouring pair is (+16, 0).
    c0, c1 = _columns([0, 16, 32, 48, 64, 80], 8)
    assert find(2, c0, c1) == (1, 16, 0)


def test_lsu2_odd_elements_per_column_needs_idxGrp_above_one():
    # MIWT0=3 along M (rows 0, 32, 64): the pairs (0,1) and (2,3) are (+32, 0) and (-64, +1), so
    # idxGrp=1 is not uniform. idxGrp=3 pairs element i of column 2j with element i of column 2j+1,
    # a (0, +1) offset for every element.
    c0, c1 = _columns([0, 32, 64], 16)
    assert find(2, c0, c1) == (3, 0, 1)


def test_lsu2_odd_elements_per_column_does_not_return_the_pair0_offset():
    # What the old code did: take the offset from pair (0, 1) alone and apply it to all pairs.
    c0, c1 = _columns([0, 32, 64], 16)
    assert (c0[1] - c0[0], c1[1] - c1[0]) == (32, 0)
    assert find(2, c0, c1)[1:] != (32, 0)


def test_lsu4_idxGrp_above_one_succeeds():
    # blocks of 8 = 4 waves x 2 elements; element i of wave k sits at base_i + 16*k, in column b.
    # Neighbours differ by 5, not by wave k's 16, so idxGrp=1 fails and idxGrp=2 holds.
    base = [0, 5]
    c0 = [base[i] + 16 * k for b in range(4) for k in range(4) for i in range(2)]
    c1 = [b for b in range(4) for k in range(4) for i in range(2)]
    assert find(4, c0, c1) == (2, 16, 0)


def test_lsu4_idxGrp_one_succeeds():
    c0, c1 = _columns([0, 16, 32, 48], 3)
    assert find(4, c0, c1) == (1, 16, 0)


def test_picks_smallest_valid_idxGrp():
    # Both idxGrp=1 and idxGrp=2 are uniform here; the smaller one wins.
    c0, c1 = _columns([0, 8, 16, 24], 2)
    assert find(2, c0, c1) == (1, 8, 0)


@pytest.mark.parametrize("lsu", [2, 4])
def test_no_uniform_offset_returns_none(lsu):
    # Row offsets 0, 1, 5, 2, 9, 3, 7, 4: no grouping gives every wave one constant offset.
    c0 = [0, 1, 5, 2, 9, 3, 7, 4]
    c1 = [0] * 8
    assert find(lsu, c0, c1) is None


def test_element_count_not_divisible_by_lsu_returns_none():
    assert find(2, [0, 16, 32], [0, 0, 0]) is None


def test_fewer_elements_than_waves_returns_none():
    assert find(4, [0, 16], [0, 0]) is None


def test_negative_offset_returns_none():
    # LSU wave 1 would have to store above wave 0; globalWriteIndices only adds offsets.
    assert find(2, [16, 0], [0, 0]) is None


def test_zero_offset_returns_none():
    # Two waves on the same coordinate would overwrite each other.
    assert find(2, [0, 0], [0, 0]) is None
