# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""LdsXorSwizzle geometry and the configs its addressing cannot express."""

import pytest

from tensilelite.SolutionStructs.Solution import Solution
from tensilelite.SolutionStructs.Utilities import ldsXorSwzGeometry, ldsXorSwzKeyPeriod

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "rowBytes, nChunk, keyShift, period",
    [(32, 2, 7, 256), (64, 4, 7, 512), (128, 8, 7, 1024), (256, 16, 8, 4096)],
)
def test_geometry(rowBytes, nChunk, keyShift, period):
    assert ldsXorSwzGeometry(rowBytes) == (nChunk, keyShift)
    assert ldsXorSwzKeyPeriod(rowBytes) == period


def _state(**over):
    # Shipped gfx1151 solution 376: MT128x128x64 bf16, 256 threads, GRVW 8 -> 8 rows per load pass.
    state = {"LocalSplitU": 1, "PrefetchLocalRead": 1, "ProblemType": {"IndicesSummation": [3]}}
    for tc in ("A", "B"):
        state.update({
            "_LdsXorSwzRowBytes%s" % tc: 128,
            "NumLoadsCoalesced%s" % tc: 1,
            "NumLoadsPerpendicular%s" % tc: 4,
            "LSP%s" % tc: 32,
        })
    state.update(over)
    return state


def _supported(state):
    return Solution.ldsXorSwzLayoutSupported(state, printRejectionReason=False)


def test_shipped_geometry_supported():
    state = _state()
    assert _supported(state)
    assert "Valid" not in state


@pytest.mark.parametrize(
    "over",
    [
        {"ProblemType": {"IndicesSummation": [3, 4]}},
        {"LocalSplitU": 2},
        {"PrefetchLocalRead": 2},
        {"PrefetchLocalRead": 3},
        {"NumLoadsCoalescedB": 2},
        # MT64x32 DepthU128: 256 B rows, 8 rows per store pass -> 2048 B < 4096 B key period.
        {"_LdsXorSwzRowBytesA": 256, "LSPA": 8, "NumLoadsPerpendicularA": 8},
    ],
    ids=["two_summation_indices", "lsu2", "plr2", "plr3", "nlcB2", "store_stride_below_key_period"],
)
def test_rejected(over):
    state = _state(**over)
    assert not _supported(state)
    assert state["Valid"] is False


def test_single_perpendicular_load_has_no_stride_constraint():
    # One load pass per row block never emits a second store offset.
    state = _state(_LdsXorSwzRowBytesA=256, LSPA=8, NumLoadsPerpendicularA=1)
    assert _supported(state)
