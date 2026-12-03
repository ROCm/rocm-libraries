# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Swizzled A reads must follow the rows assigned to WTCA stores."""

import pytest

import swizzled_tdm_helpers as H
import test_halfplr_streamk_rejects as halfplr
from test_swizzled_tdm_codegen import check_source
from test_swizzled_tdm_layout import simulate

_gp_gfx1250 = halfplr._gp_gfx1250
pytestmark = pytest.mark.unit


def check_contiguous_reads(params, assembler, iim):
    sol = H.derive(params, assembler, iim)
    assert sol["Valid"]
    assert sol["_WaveTileContiguousA"]
    assert sol["LDSSegInterleaveOffsets"]["pairedBuffers"]
    for tc in "AB":
        if sol["ProblemType"]["SwizzleTensor" + tc]:
            mt = sol["MacroTile0" if tc == "A" else "MacroTile1"]
            for wg in (0, 1):
                # Two complete K iterations, a tail, and a partial second M/N tile.
                assert simulate(sol, tc, mt + mt // 2 + 3,
                                2 * sol["DepthU"] + sol["MatrixInstK"] + 2, wg) > 0
    error, src, writer = H.codegen(sol, assembler)
    assert error == 0
    check_source(sol, src, writer)
    return sol, src


@pytest.mark.parametrize("dtype", ["f8", "f16", "bf16", "f4", "mxf8", "mxf4"])
@pytest.mark.parametrize("vwa", [1, 2])
@pytest.mark.parametrize("source_swap", [False, True])
def test_swizzled_contiguous_a_widths(_gp_gfx1250, gfx1250_iim, assembler, dtype, vwa, source_swap):
    params = H.swizzled_params(gfx1250_iim, "A", dtype, wt=(4, 2), VectorWidthA=vwa,
                               SourceSwap=source_swap, LDSSegmentInterleave=1)
    check_contiguous_reads(params, assembler, gfx1250_iim)


@pytest.mark.parametrize("side,dtype,fork", [
    pytest.param("A", "f8", {}, id="original_codegen_failure"),
    pytest.param("AB", "f8", {}, id="both_swizzled"),
    pytest.param("A", "f8", dict(wt=(3, 3)), id="odd_wave_tiles"),
    pytest.param("A", "f8", dict(HalfPLR=3), id="half_plr"),
    pytest.param("A", "f8", dict(PrefetchGlobalRead=1), id="pgr1"),
    pytest.param("A", "f8", dict(PrefetchLocalRead=0), id="plr0"),
    pytest.param("A", "bf16", dict(wt=(4, 2), VectorWidthA=2, DepthU=32), id="descriptor_padding"),
    pytest.param("AB", "mxf4", dict(miMN=(32, 16)), id="rectangular_ss"),
    pytest.param("A", "mxf4", dict(miMN=(32, 16), SourceSwap=False), id="rectangular_nss"),
    pytest.param("A", "mxf4", dict(miMN=(32, 16), SourceSwap=False, wt=(4, 2), VectorWidthA=2),
                 id="rectangular_vwa2"),
    pytest.param("AB", "mxf8", dict(StreamK=3, GlobalSplitU=0), id="streamk"),
    pytest.param("AB", "mxf8", dict(TileProcessingStrategy="DataParallel", WorkAssignment="StaticGrid",
                                     GlobalSplitU=0), id="persistent"),
])
def test_swizzled_contiguous_a_variants(_gp_gfx1250, gfx1250_iim, assembler, side, dtype, fork):
    params = H.swizzled_params(gfx1250_iim, side, dtype, LDSSegmentInterleave=1, **fork)
    if "TileProcessingStrategy" in fork:
        params.pop("StreamK")  # The helper's default legacy setting must not override this schedule.
    check_contiguous_reads(params, assembler, gfx1250_iim)


@pytest.mark.parametrize("side", ["", "A"])
@pytest.mark.parametrize("schedule", ["None", "StreamK", "DataParallel"])
def test_contiguous_a_retries_depth_u_when_paired_lds_exceeds_capacity(
    _gp_gfx1250, gfx1250_iim, assembler, side, schedule
):
    params = H.swizzled_params(gfx1250_iim, side, "f8", wt=(4, 2),
                               VectorWidthA=2, DepthU=-1, LDSSegmentInterleave=1)
    if schedule == "StreamK":
        params.update(StreamK=3, GlobalSplitU=0)
    elif schedule == "DataParallel":
        params.pop("StreamK")
        params.update(TileProcessingStrategy=schedule, WorkAssignment="StaticGrid", GlobalSplitU=0)

    too_large = H.derive(dict(params, DepthU=1024), assembler, gfx1250_iim)
    assert not too_large["Valid"]
    fixed = H.derive(dict(params, DepthU=512), assembler, gfx1250_iim)
    assert fixed["Valid"]
    automatic = H.derive(params, assembler, gfx1250_iim)
    assert automatic["Valid"]
    assert automatic["DepthU"] == 512
    assert automatic["_WaveTileContiguousA"]
    assert automatic["LDSSegInterleaveOffsets"]["pairedBuffers"]
    assert automatic["LdsNumBytes"] == fixed["LdsNumBytes"] <= automatic["MaxLDS"]
    assert automatic["LDSSegInterleaveOffsets"] == fixed["LDSSegInterleaveOffsets"]


def test_contiguous_a_auto_depth_u_retries_with_prefetch_across_persistent(
    _gp_gfx1250, gfx1250_iim, assembler
):
    # PAP pairs like any other StreamK kernel, so the DepthU search retries it too.
    params = H.swizzled_params(gfx1250_iim, "A", "f8", wt=(4, 2),
                               VectorWidthA=2, DepthU=-1, LDSSegmentInterleave=1,
                               StreamK=3, GlobalSplitU=0, PrefetchAcrossPersistent=1)
    sol = H.derive(params, assembler, gfx1250_iim)
    assert sol["Valid"]
    assert sol["DepthU"] == 512
    assert sol["_WaveTileContiguousA"]
    assert sol["LDSSegInterleaveOffsets"]["pairedBuffers"]
