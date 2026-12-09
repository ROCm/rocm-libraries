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


@pytest.mark.parametrize("dtype,tile,vwa,source_swap,depth", [
    pytest.param("f8", 4, 2, True, 256, id="vwa2_iterate"),
    pytest.param("f16", 8, 4, True, 32, id="vwa4_pad_interval"),
    pytest.param("mxf4", 8, 4, True, 256, id="vwa4_packed_iterate"),
    pytest.param("f8", 4, 2, False, 256, id="nss_vwa2"),
])
def test_swizzled_contiguous_a_emitted_lane_rows(
        _gp_gfx1250, gfx1250_iim, assembler, monkeypatch, dtype, tile, vwa, source_swap, depth):
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from test_segment_interleave_policy import _execute_scale_addresses

    lane_bases = []
    original = KernelWriterAssembly.lraTileAssignmentSwizzledTDM

    def capture_lane_base(writer, kernel, params):
        module = original(writer, kernel, params)
        if params["tensorChar"] == "A":
            lane_bases.append((str(module), params["gpr"]["lro"]))
        return module

    monkeypatch.setattr(KernelWriterAssembly, "lraTileAssignmentSwizzledTDM", capture_lane_base)
    params = H.swizzled_params(gfx1250_iim, "A", dtype, wt=(tile, 2), VectorWidthA=vwa,
                               SourceSwap=source_swap, DepthU=depth, LDSSegmentInterleave=1)
    sol, _ = check_contiguous_reads(params, assembler, gfx1250_iim)
    assert sol["VectorWidthA"] == vwa
    if source_swap:
        assert sol["StoreVectorWidth"] == vwa
    assert lane_bases

    # Decode the host's [nO, kO, kM, nI, kI] order directly. The captured
    # lro excludes padding and the wave component jump, which are applied later.
    source, lro = lane_bases[0]
    bpe = sol["ProblemType"]["DataTypeA"].numBytes()
    row_width = vwa
    for serial in range(sol["NumThreads"]):
        lane = serial % sol["WavefrontSize"]
        k_half, lane_row = divmod(lane, 16)
        row = lane_row * row_width
        outer_row, inner_row = divmod(row, 16)
        expected_bytes = outer_row * 16 * depth * bpe + k_half * 256 + inner_row * 16
        registers, _ = _execute_scale_addresses(source, serial)
        assert registers[f"v{lro}"] * bpe == expected_bytes, (serial, row)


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
@pytest.mark.parametrize("schedule", ["None", "StreamK", "DataParallel", "PrefetchAcrossPersistent"])
def test_contiguous_a_retries_depth_u_when_paired_lds_exceeds_capacity(
    _gp_gfx1250, gfx1250_iim, assembler, side, schedule
):
    params = H.swizzled_params(gfx1250_iim, side, "f8", wt=(4, 2),
                               VectorWidthA=2, DepthU=-1, LDSSegmentInterleave=1)
    if schedule in ("StreamK", "PrefetchAcrossPersistent"):
        # PAP pairs like any other StreamK kernel, so the DepthU search retries it too.
        params.update(StreamK=3, GlobalSplitU=0, PrefetchAcrossPersistent=int(schedule != "StreamK"))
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


@pytest.mark.parametrize("pap", [0, 1], ids=["streamk", "pap"])
def test_contiguous_a_auto_depth_u_does_not_retry_unsupported_pairing(
    _gp_gfx1250, gfx1250_iim, assembler, capsys, monkeypatch, pap
):
    # A persistent kernel that skips pairing (persistent_keeps_unpaired) cannot get it from a
    # smaller DepthU. PAP MX kernels with shadow init skip it; the StreamK one is made to.
    if not pap:
        import importlib
        monkeypatch.setattr(importlib.import_module("tensilelite.SolutionStructs.Solution"),
                            "segPersistentKeepsUnpaired", lambda state: "kept unpaired")
    params = H.swizzled_params(gfx1250_iim, "A", "mxf8", wt=(4, 2),
                               VectorWidthA=2, DepthU=-1, LDSSegmentInterleave=1,
                               StreamK=3, GlobalSplitU=0, PrefetchAcrossPersistent=pap,
                               ForceDisableShadowInit=False)
    sol = H.derive(params, assembler, gfx1250_iim)
    assert not sol["Valid"]
    assert sol["DepthU"] == 1024
    assert "requires paired LDS buffers" in capsys.readouterr().out
