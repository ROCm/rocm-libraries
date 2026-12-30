################################################################################
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
################################################################################
"""Unit tests for the LSUOn local write: copy/ds_store ordering and its extra vgpr buffers."""
from types import SimpleNamespace

import pytest

from rocisa.enum import RegisterType
from rocisa.register import RegisterPool
from tensilelite.Components.LSU import LSUOn

schedule = LSUOn.localWriteSchedule


@pytest.mark.parametrize("regsPerStore", [1, 2, 4])
@pytest.mark.parametrize("numBufs", [1, 2, 3, 8, 16])
@pytest.mark.parametrize("numStores", [1, 2, 3, 4, 7, 16])
def test_stores_read_their_own_data_with_enough_wait_states(numStores, numBufs, regsPerStore):
    bufData, copyEnd, elapsed, stored = {}, {}, 0, []
    for kind, idx, buf, waitStates in schedule(numStores, numBufs, regsPerStore):
        assert buf < numBufs
        if kind == "copy":
            # the group being overwritten must already have been stored
            assert buf not in bufData or bufData[buf] in stored
            bufData[buf] = idx
            elapsed += regsPerStore
            copyEnd[buf] = elapsed
        else:
            elapsed += waitStates
            assert bufData[buf] == idx
            assert elapsed - copyEnd[buf] >= 2
            stored.append(idx)
            elapsed += 1
    assert stored == list(range(numStores))


def test_single_buffer_keeps_copy_nop_store_order():
    assert schedule(2, 1, 4) == [("copy", 0, 0, 0), ("store", 0, 0, 2),
                                 ("copy", 1, 0, 0), ("store", 1, 0, 2)]


def test_three_buffers_do_not_overwrite_the_group_just_stored():
    steps = schedule(8, 3, 4)
    for prev, cur in zip(steps, steps[1:]):
        if prev[0] == "store" and cur[0] == "copy":
            assert prev[2] != cur[2]


def _writer(free):
    pool = RegisterPool(0, RegisterType.Vgpr, defaultPreventOverflow=False, printRP=False)
    if free:
        pool.add(0, free, "free")
    return SimpleNamespace(vgprPool=pool)


def _fragmentedWriter(size, free):
    """A pool of `size` vgprs where only the ones in `free` are available."""
    writer = _writer(size)
    for v in range(size):
        assert writer.vgprPool.checkOut(1, "used") == v
    for v in free:
        writer.vgprPool.checkIn(v)
    assert writer.vgprPool.available() == len(free)
    return writer


@pytest.mark.parametrize("regsPerStore, expected", [(4, 8), (2, 16)])
def test_vgpr_budget_sets_the_buffer_count(regsPerStore, expected):
    writer = _writer(256)
    bufs, _ = LSUOn.checkOutLocalWriteVgprs(writer, regsPerStore, 1, LSUOn.maxLocalWriteVgprs // regsPerStore)
    assert len(bufs) == expected
    assert writer.vgprPool.size() == 256


# 4 vgprs per group and 1 for the address, which sits between the first and the second group.
@pytest.mark.parametrize("free, expected", [(5, 1), (11, 1), (12, 2), (16, 3), (32, 3)])
def test_buffers_use_free_vgprs_without_growing_the_pool(free, expected):
    writer = _writer(free)
    bufs, addr = LSUOn.checkOutLocalWriteVgprs(writer, 4, 1, 3)
    assert len(bufs) == expected
    assert writer.vgprPool.size() == free
    for reg in bufs + [addr]:
        writer.vgprPool.checkIn(reg)
    assert writer.vgprPool.available() == free


@pytest.mark.parametrize("free", [0, 3])
def test_first_buffer_grows_the_pool_when_nothing_fits(free):
    writer = _writer(free)
    bufs, addr = LSUOn.checkOutLocalWriteVgprs(writer, 4, 1, 3)
    assert len(bufs) == 1
    assert writer.vgprPool.size() == max(bufs[0] + 4, addr + 1)


def test_first_buffer_only_needs_store_alignment():
    # v2-v3 are free: fine for a b64 store, though not 4-aligned.
    writer = _fragmentedWriter(8, [2, 3, 5])
    assert LSUOn.checkOutLocalWriteVgprs(writer, 2, 1, 3) == ([2], 5)
    assert writer.vgprPool.size() == 8


def test_address_does_not_take_the_only_aligned_hole():
    # Checking out the address first would take v240 and grow the pool to 260 for the store data.
    writer = _fragmentedWriter(256, [240, 241, 242, 243, 248])
    assert LSUOn.checkOutLocalWriteVgprs(writer, 4, 1, 3) == ([240], 248)
    assert writer.vgprPool.size() == 256


def test_optional_buffers_do_not_starve_the_address():
    # Both holes fit a store group, but the second one is needed by the mandatory address.
    writer = _fragmentedWriter(256, [240, 241, 242, 243, 248, 249, 250, 251])
    assert LSUOn.checkOutLocalWriteVgprs(writer, 4, 1, 3) == ([240], 248)
    assert writer.vgprPool.size() == 256
