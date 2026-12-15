# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The subtile scheduler caps the main-loop copies it may unroll at MAX_UNROLL.

The deterministic operand-set assignment unrolls by the lcm of the per-tensor
set periods, which only a chunk count that is not a power of two can push past
the largest shipped value (6).  The chunk counts are known only in the
scheduler, so the check is a scheduler error and not a Solution rejection.
"""

import pytest

from tensilelite.Components.Subtile.LogicalScheduler import (
    MAX_UNROLL,
    LogicalScheduler,
    ReadGranularity,
    SchedulerConfig,
    UnschedulableKernelError,
)

pytestmark = pytest.mark.unit

# Largest copy count of any shipped kernel and of the test corpus.
_LARGEST_LEGAL_FACTOR = 6


def _config(plr, numSubIterK, lrK=1, lrScaleK=2):
    gran = ReadGranularity
    return SchedulerConfig(
        numMFMATilesM=2, numMFMATilesN=2, numSubIterK=numSubIterK,
        lrA=gran(mn=1, k=lrK), lrB=gran(mn=1, k=lrK),
        lrSA=gran(mn=2, k=lrScaleK), lrSB=gran(mn=2, k=lrScaleK),
        grA=gran(mn=1, k=2), grB=gran(mn=1, k=2),
        grSA=gran(mn=2, k=2), grSB=gran(mn=2, k=2),
        pgr=2, plr=plr)


def test_loop_copy_limit_admits_the_largest_legal_factor():
    assert _LARGEST_LEGAL_FACTOR <= MAX_UNROLL


def test_over_cap_loop_copies_raise_unschedulable():
    # Data chunk count 3 gives 4 sets (factor 4), scale chunk count 2 gives 3 sets (factor 3).
    with pytest.raises(UnschedulableKernelError, match="needs 12 copies.*limit of 8") as info:
        LogicalScheduler(_config(plr=3, numSubIterK=6, lrK=2, lrScaleK=3)).build()
    assert not isinstance(info.value, AssertionError)


@pytest.mark.parametrize("plr,numSubIterK,factor", [(2, 2, 6), (3, 4, 3)])
def test_in_range_loop_copies_still_build(plr, numSubIterK, factor):
    scheduler = LogicalScheduler(_config(plr, numSubIterK))
    scheduler.build()
    assert scheduler.unroll_factor == factor
