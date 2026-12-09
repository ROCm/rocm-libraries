# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Interleave selects contiguous A only after resolving the ordinary VW policy."""

import pytest

from tensilelite.Common.ValidParameters import checkParametersAreValid, validParameters
from tensilelite.SolutionStructs import Naming
from tensilelite.SolutionStructs.Solution import Solution
import test_halfplr_streamk_rejects as halfplr

_gp_gfx1250 = halfplr._gp_gfx1250
pytestmark = pytest.mark.unit


@pytest.fixture
def derive(_gp_gfx1250, gfx1250_iim, assembler, capsys):
    def run(mode, **overrides):
        params = dict(mi=[16, 16, 128, 1, 1, 6, 8, 2, 2],
                      StreamK=0, GlobalSplitU=1, HalfPLR=0,
                      VectorWidthA=1, VectorWidthB=4, TDMIterateMode=-1,
                      LDSSegmentInterleave=mode, ForceDisableShadowInit=True)
        params.update(overrides)
        sol = Solution(halfplr._make_params(gfx1250_iim, **params), False, True,
                       False, assembler, gfx1250_iim)
        return sol, capsys.readouterr().out
    return run


@pytest.mark.parametrize("value", [False, True])
@pytest.mark.parametrize("key", ["WaveTileContiguousA", "_WaveTileContiguousA"])
def test_contiguous_a_is_not_a_yaml_tuning_parameter(value, key):
    with pytest.raises(Exception, match=f"Invalid parameter name: {key}"):
        checkParametersAreValid((key, [value]), validParameters)


@pytest.mark.parametrize("isa,cap_fixture", [
    ((9, 4, 2), "gfx942_iim"), ((9, 5, 0), "gfx950_iim"),
])
@pytest.mark.parametrize("mode", [0, -1, 1])
@pytest.mark.parametrize("depthu", [32, -1])
def test_other_isas_keep_original_interleave_path(
        _gp_gfx1250, request, assembler, monkeypatch, capsys, isa, cap_fixture, mode, depthu):
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import matrixInstructionToMIParameters

    iim = request.getfixturevalue(cap_fixture)
    pt = dict(OperationType="GEMM", DataType="H", DestDataType="H", ComputeDataType="s",
              HighPrecisionAccumulate=True, TransposeA=True, TransposeB=False,
              UseBeta=True, Batched=True)
    mi = [16, 16, 16, 1, 1, 4, 4, 2, 2]
    params = dict(ProblemType=pt, ISA=isa, MatrixInstruction=mi, WorkGroup=[16, 16, 1],
                  WavefrontSize=64, DepthU=depthu, VectorWidthA=1, VectorWidthB=1,
                  GlobalSplitU=1, ScheduleIterAlg=3, StoreRemapVectorWidth=0,
                  LDSSegmentInterleave=0)
    params.update(matrixInstructionToMIParameters(mi, isa, 64, pt, params["WorkGroup"], iim))

    def unexpected_selector(*args, **kwargs):
        pytest.fail("Non-gfx1250 solutions must use the original DU derivation")

    monkeypatch.setattr(Solution, "_selectLdsLayoutForDepthU", unexpected_selector)
    off = Solution(params, False, True, False, assembler, iim)
    assert off["Valid"], capsys.readouterr().out
    params["LDSSegmentInterleave"] = mode
    sol = Solution(params, False, True, False, assembler, iim)
    out = capsys.readouterr().out
    assert sol["_WaveTileContiguousA"] is False
    if mode == 1:
        assert "not applicable: not gfx1250" in out
        assert "_WaveTileContiguousA:" not in out
        if depthu != -1:
            assert not sol["Valid"]
            return
        # The original auto-DU search clears forced interleave after an LDS
        # capacity failure. Preserve that existing behavior outside gfx1250.
    assert sol["Valid"], out
    assert sol._state == off._state


@pytest.mark.parametrize("width", [-1, 1, 2])
@pytest.mark.parametrize("source_swap", [False, True])
def test_interleave_derives_contiguous_a_without_user_knob(derive, width, source_swap):
    off, out = derive(0, VectorWidthA=width, SourceSwap=source_swap)
    assert off["Valid"], out
    on, out = derive(1, VectorWidthA=width, SourceSwap=source_swap)
    assert on["Valid"], out
    assert off["_WaveTileContiguousA"] is False
    assert on["_WaveTileContiguousA"] is True
    assert on["VectorWidthA"] == off["VectorWidthA"]
    assert on["LDSSegInterleaveOffsets"]["pairedBuffers"]


@pytest.mark.parametrize("split_gsu", [False, True])
@pytest.mark.parametrize("naming", [
    Naming.getKernelNameMin, Naming.getSolutionNameMin, Naming.getSolutionNameFull,
    Naming.getKeyNoInternalArgs, Naming.getKernelCompileKey,
])
def test_interleave_and_width_distinguish_layouts_without_wtca_token(derive, naming, split_gsu):
    names = []
    for mode in (0, 1):
        for width in (1, 2):
            sol, out = derive(mode, VectorWidthA=width)
            assert sol["Valid"], out
            assert sol["_WaveTileContiguousA"] == bool(mode)
            name = naming(sol._state, split_gsu)
            assert "WTCA" not in name
            names.append(name)
    assert len(set(names)) == len(names)


@pytest.mark.parametrize("mode", [0, -1, 1])
def test_full_wave_width_does_not_need_contiguous_a(derive, mode):
    sol, out = derive(mode, VectorWidthA=2, VectorWidthB=1,
                      mi=[16, 16, 128, 1, 1, 2, 2, 2, 2])
    assert sol["Valid"], out
    assert sol["_WaveTileContiguousA"] is False


def _check_aligned_auto_paired_a(derive, **params):
    from tensilelite.SolutionStructs.segment_interleave import evaluate

    off, out = derive(0, **params)
    assert off["Valid"], out
    auto, out = derive(-1, **params)
    assert auto["Valid"], out
    assert auto["DepthU"] == off["DepthU"]
    forced, out = derive(1, **dict(params, DepthU=auto["DepthU"]))
    assert forced["Valid"], out
    assert evaluate(forced._state)["aligned"]
    assert forced["_WaveTileContiguousA"]
    assert forced["LDSSegInterleaveOffsets"]["pairedBuffers"]
    assert forced["LdsNumBytes"] < off["LdsNumBytes"]
    assert auto._state == forced._state
    return auto


@pytest.mark.parametrize("iterate", [-1, 0, 2])
@pytest.mark.parametrize("source_swap", [False, True])
def test_aligned_auto_keeps_paired_a_within_budget(derive, iterate, source_swap):
    params = dict(TDMIterateMode=iterate, SourceSwap=source_swap, VectorWidthA=-1)
    if iterate == 2:
        params.update(LdsBlockSizePerPadB=2048, LdsPadB=16)
    _check_aligned_auto_paired_a(derive, **params)


@pytest.mark.parametrize("iterate", [1, 3])
def test_explicit_a_iterate_is_not_overridden_by_internal_layout(derive, iterate):
    params = dict(TDMIterateMode=iterate, LdsBlockSizePerPadA=2048, LdsPadA=16)
    if iterate == 3:
        params.update(LdsBlockSizePerPadB=2048, LdsPadB=16)
    auto = _check_aligned_auto_paired_a(derive, **params)
    assert auto["TDMIterateMode"] == iterate
    assert auto["_TDMIterateModeA"]
    assert auto["LdsBlockSizePerPadA"] == 2048


@pytest.mark.parametrize("block,expected", [(256, 0), (1024, 0), (2048, 1)])
def test_contiguous_auto_iterate_uses_recomputed_padding_block(derive, block, expected):
    sol, out = derive(1, TDMIterateMode=-1,
                      LdsBlockSizePerPadA=block, LdsPadA=16)
    assert sol["Valid"], out
    assert sol["_WaveTileContiguousA"]
    assert sol["TDMIterateMode"] == expected
    assert bool(sol.get("_TDMIterateModeA")) == bool(expected)
    assert sol["VectorWidthA"] == 1


@pytest.mark.parametrize("iterate", [1, 3])
def test_contiguous_explicit_iterate_still_validates_padding(derive, iterate):
    sol, out = derive(1, TDMIterateMode=iterate)
    assert not sol["Valid"]
    assert "within the 1024B pad_interval limit" in out
    assert sol["TDMIterateMode"] == iterate


@pytest.mark.parametrize("iterate", [-1, 1, 3])
@pytest.mark.parametrize("source_swap", [False, True])
def test_contiguous_a_emits_iterate_descriptor(derive, assembler, iterate, source_swap):
    from codegen_harness import emit_one_kernel
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.create_library.run import generateKernelObjectsFromSolutions

    params = dict(TDMIterateMode=iterate, SourceSwap=source_swap,
                  LdsBlockSizePerPadA=2048, LdsPadA=16,
                  ProblemType={"MXBlockA": 32, "MXBlockB": 32})
    if iterate == 3:
        params.update(LdsBlockSizePerPadB=2048, LdsPadB=16)
    sol, out = derive(1, **params)
    assert sol["Valid"], out
    assert sol["_WaveTileContiguousA"] and sol["_TDMIterateModeA"]
    kernel, = generateKernelObjectsFromSolutions([sol])
    name, source, error = emit_one_kernel(KernelWriterAssembly(assembler, DebugConfig()),
                                         kernel, canonical=False)
    assert error == 0, name
    # An 8-row descriptor step covers 2048 bytes at DU256/F8. Verify that
    # the generated writer actually emits the walk, rather than just a flag.
    assert "TDM iter global_inc = strideN * tile_dim1(8)" in source
    assert sol["AssertFree0ElementMultiple"] % 8 == 0


@pytest.mark.parametrize("keeps_unpaired", [False, True])
@pytest.mark.parametrize("shadow_init", [False, True])
@pytest.mark.parametrize("pap", [0, 1])
def test_persistent_pairing_failures_are_rejected_or_fully_fallback(derive, monkeypatch, pap, shadow_init,
                                                                   keeps_unpaired):
    if keeps_unpaired:
        import importlib
        monkeypatch.setattr(importlib.import_module("tensilelite.SolutionStructs.Solution"),
                            "segPersistentKeepsUnpaired", lambda state: "kept unpaired")
    params = dict(StreamK=3, GlobalSplitU=0, PrefetchAcrossPersistent=pap,
                  ForceDisableShadowInit=not shadow_init,
                  ProblemType={"MXBlockA": 32, "MXBlockB": 32})
    off, out = derive(0, **params)
    assert off["Valid"], out
    auto, out = derive(-1, **params)
    assert auto["Valid"], out
    forced, out = derive(1, **params)
    # A persistent MX kernel pairs with PAP or with shadow init, not with both; one that
    # skips pairing (persistent_keeps_unpaired) cannot keep contiguous A.
    if keeps_unpaired or (pap and shadow_init):
        assert not forced["Valid"]
        assert "requires paired LDS buffers" in out
        assert auto._state == off._state
    else:
        assert forced["Valid"], out
        assert forced["_WaveTileContiguousA"]
        assert forced["LDSSegInterleaveOffsets"]["pairedBuffers"]
        assert forced["LdsNumBytes"] <= off["LdsNumBytes"]
        assert auto._state == forced._state


def test_auto_preserves_explicit_b_rotation_with_paired_a(derive):
    auto, out = derive(-1, LDSSegmentBRotate=1)
    assert auto["Valid"], out
    forced, out = derive(1, LDSSegmentBRotate=1)
    assert forced["Valid"], out
    assert auto["_WaveTileContiguousA"]
    assert auto["LDSSegInterleaveOffsets"]["pairedBuffers"]
    assert auto["LDSSegmentBRotate"] == 1
    assert auto._state == forced._state


def test_auto_width_reduction_precedes_contiguous_selection(derive):
    # F8 DU1024 initially selects VWA2 for WTA2. Disabling iterate reduces
    # auto VWA to 1; the new mapping decision must use that final width.
    params = dict(mi=[16, 16, 128, 1, 1, 2, 2, 2, 2], DepthU=1024,
                  VectorWidthA=-1, VectorWidthB=1, TDMIterateMode=0,
                  ProblemType={"MXBlockA": 32, "MXBlockB": 32})
    off, out = derive(0, **params)
    assert off["Valid"], out
    on, out = derive(1, **params)
    assert on["Valid"], out
    assert off["VectorWidthA"] == on["VectorWidthA"] == 1
    assert on["_WaveTileContiguousA"] is True
    assert not on.get("_TDMIterateModeA")
    assert on["LDSSegInterleaveOffsets"]["pairedBuffers"]


def test_auto_depthu_matches_paired_a_at_selected_depth(derive):
    _check_aligned_auto_paired_a(derive, DepthU=-1, VectorWidthA=-1, VectorWidthB=-1)


@pytest.mark.parametrize("mode", [0, -1, 1])
@pytest.mark.parametrize("depthu,expected", [(-1, 16), (512, 512)])
def test_depthu_search_preserves_inner_loop_retry(derive, mode, depthu, expected):
    # This explicit read width is rejected inside the original DU search.
    # Auto DU exhausts its candidates; an explicit DU must stay unchanged.
    sol, out = derive(mode, DepthU=depthu, LocalReadVectorWidthA=8)
    assert not sol["Valid"]
    assert "gfx1250 requires lrvwA == 16" in out
    assert sol["DepthU"] == expected


@pytest.mark.parametrize("operand", ["A", "B"])
@pytest.mark.parametrize("mode", [0, -1, 1])
@pytest.mark.parametrize("depthu,expected", [(-1, 16), (256, 256)])
def test_depthu_retry_preserves_explicit_global_read_width(derive, operand, mode, depthu, expected):
    # F8 GRVW32 is rejected before TDM normalizes GRVW to 1. Each retry
    # must validate the requested width again, including auto's fallback.
    sol, out = derive(mode, DepthU=depthu, **{f"GlobalReadVectorWidth{operand}": 32})
    assert not sol["Valid"], out
    assert f"GRVW{operand} * DataType{operand}.numBytes() > 24" in out
    assert sol["DepthU"] == expected


@pytest.mark.parametrize("operand", ["A", "B"])
@pytest.mark.parametrize("width", [1, 16])
def test_depthu_retry_accepts_legal_global_read_width(derive, operand, width):
    _check_aligned_auto_paired_a(derive, DepthU=-1, **{f"GlobalReadVectorWidth{operand}": width})


@pytest.mark.parametrize("mode", [0, -1, 1])
def test_depthu_search_preserves_terminal_iterate_rejection(derive, mode):
    sol, out = derive(mode, DepthU=-1, TDMIterateMode=1, LDSTrInst=True,
                      ProblemType={"TransposeA": False})
    assert not sol["Valid"]
    assert "TDMIterateMode bit for A set but UnrollMajorLDSA is False" in out
    assert sol["DepthU"] == 1024


@pytest.mark.parametrize("mx", [0, 32])
@pytest.mark.parametrize("pap", [0, 1])
def test_tight_auto_keeps_the_paired_trial(derive, mx, pap):
    params = dict(mi=[16, 16, 128, 1, 1, 8, 8, 2, 2], StreamK=3,
                  GlobalSplitU=0, PrefetchAcrossPersistent=pap,
                  ProblemType={"MXBlockA": mx, "MXBlockB": mx})
    off, out = derive(0, **params)
    assert off["Valid"], out
    auto, out = derive(-1, **params)
    assert auto["Valid"], out
    # PAP keeps the paired trial like any other StreamK kernel.
    forced, out = derive(1, **params)
    assert forced["Valid"], out
    assert auto._state == forced._state
    assert auto["_WaveTileContiguousA"]
    assert auto["LDSSegInterleaveOffsets"]["pairedBuffers"]
    assert auto["LdsNumBytes"] <= off["LdsNumBytes"]


def test_tight_auto_discards_unsupported_scale_padding(derive):
    params = dict(mi=[16, 16, 128, 1, 1, 8, 8, 2, 2],
                  LdsPadMXSA=16, LdsBlockSizePerPadMXSA=256,
                  ProblemType={"MXBlockA": 32, "MXBlockB": 32})
    off, out = derive(0, **params)
    assert off["Valid"], out
    forced, out = derive(1, **params)
    assert not forced["Valid"]
    assert forced["_WaveTileContiguousA"]
    assert "unsupported read/store layout or padding phase" in out
    auto, out = derive(-1, **params)
    assert auto["Valid"], out
    assert auto._state == off._state


@pytest.mark.parametrize("mode", [0, 1])
def test_derived_library_metadata_preserves_contiguous_layout(derive, assembler, gfx1250_iim, tmp_path, mode):
    from copy import deepcopy
    from tensilelite import LibraryIO

    original, out = derive(mode)
    assert original["Valid"], out
    restored = Solution(original._state, False, True, False, assembler, gfx1250_iim)
    assert restored["Valid"]
    assert restored["_WaveTileContiguousA"] == original["_WaveTileContiguousA"] == bool(mode)
    for key in ("LDSSegInterleaveOffsets", "StoreVectorWidth", "VectorWidthA", "LdsNumBytes"):
        assert restored[key] == original[key]

    path = tmp_path / "solutions.yaml"
    LibraryIO.writeSolutions(str(path), None, None, None, [deepcopy(original)])
    saved = LibraryIO.readYAML(path)[-1]
    assert "WaveTileContiguousA" not in saved
    assert saved["_WaveTileContiguousA"] == bool(mode)
    reloaded = Solution(saved, False, True, False, assembler, gfx1250_iim)
    assert reloaded["Valid"]
    assert reloaded["_WaveTileContiguousA"] == bool(mode)
    assert Naming.getKernelNameMin(reloaded._state, False) == Naming.getKernelNameMin(original._state, False)


def test_auto_budget_checks_buffer_growth_hidden_by_occupancy_floor(derive):
    params = dict(mi=[16, 16, 128, 1, 1, 8, 8, 2, 2], VectorWidthA=8,
                  HalfPLR=1, MaxOccupancy=1, LdsPadMXSA=16,
                  LdsBlockSizePerPadMXSA=256,
                  ProblemType={"MXBlockA": 32, "MXBlockB": 32})
    off, out = derive(0, **params)
    assert off["Valid"], out
    forced, out = derive(1, **params)
    assert forced["Valid"], out
    assert forced["LDSSegInterleaveOffsets"]["pairedBuffers"]
    assert forced["LdsNumBytes"] == off["LdsNumBytes"] == off["MaxLDS"]
    auto, out = derive(-1, **params)
    assert auto["Valid"], out
    assert auto._state == off._state


# MIWaveTile[0] == 2*VectorWidthA is `segment_interleave._port_split`'s shape, and it needs a
# split on A to be the two ports.  The same row also satisfies contiguous A, so the two layouts
# compete for the same tensor and only the split term separates them.
_PORT_SPLIT = dict(mi=[16, 16, 128, 1, 1, 8, 8, 2, 2], VectorWidthA=4, VectorWidthB=4,
                   UseLoopModel=True, ScheduleIterAlg=4)


@pytest.mark.parametrize("tc", ["A", "B"])
def test_a_split_is_not_contiguous_a_whichever_operand_carries_it(derive, tc):
    """Contiguous A is off for a split on EITHER operand, per-operand spelling included.

    Kernel-wide even though the layout is A's: contiguous A requires paired LDS buffers, and
    pairing is skipped for a split on either side.  The scalar `TDMSplit` spells only an equal
    0/1 pair, so a guard reading it would miss `TDMSplitA=1`.
    """
    sol, out = derive(1, **dict(_PORT_SPLIT, **{"TDMSplit%s" % tc: 1}))
    assert not sol["_WaveTileContiguousA"], out


def test_contiguous_a_does_not_shadow_the_interleaves_own_a_split_layout(derive):
    """`portSplitA` -- VWA == WaveTileA/2 with TDMSplitA -- stays reachable.

    It is one of the three A layouts `segment_interleave` accepts at MIWaveGroup [2,2]; selecting
    contiguous A for the same row would route it to the paired-buffer path a split skips.
    """
    base, out = derive(1, **_PORT_SPLIT)
    assert base["Valid"], out
    assert base["_WaveTileContiguousA"], "the no-split row is still contiguous A"

    split, out = derive(1, **dict(_PORT_SPLIT, TDMSplitA=1))
    assert split["Valid"], out
    assert split["LDSSegInterleaveOffsets"].get("portSplitA"), \
        "TDMSplitA at VWA == WaveTileA/2 is the interleave's port split"
    assert split["LDSSegmentInterleave"] == 1, "the interleave is kept, not dropped"
