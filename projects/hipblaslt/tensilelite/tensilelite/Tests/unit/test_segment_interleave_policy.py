# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Exercise paired-placement policy through real gfx1250 Solution derivation."""

import re

import pytest

from tensilelite.SolutionStructs.Naming import getSolutionNameFull
from tensilelite.SolutionStructs.Solution import Solution
import test_halfplr_streamk_rejects as halfplr_policy

pytestmark = pytest.mark.unit

# Expose the shared fixture for pytest discovery in this module.
_gp_gfx1250 = halfplr_policy._gp_gfx1250


@pytest.fixture
def derive(_gp_gfx1250, gfx1250_iim, assembler, capsys):
    def run(mode, **overrides):
        params = dict(
            mi=[16, 16, 128, 1, 1, 8, 8, 2, 2],
            StreamK=0, GlobalSplitU=1, SourceSwap=True,
            VectorWidthA=8, VectorWidthB=4, TDMIterateMode=-1,
            LDSSegmentInterleave=mode, LDSSegmentBRotate=0,
        )
        params.update(overrides)
        sol = Solution(halfplr_policy._make_params(gfx1250_iim, **params), False, True,
                       False, assembler, gfx1250_iim)
        return sol, capsys.readouterr().out
    return run


def _lds_configuration(sol):
    # Include every LDS-derived field, not just the resolved interleave flag.
    return {key: value for key, value in sol._state.items()
            if key.startswith(("Lds", "lds", "LDSSeg"))
            or key in ("NumLdsBlk", "StoreSwapAddr", "1LDSBuffer",
                       "ExpandPointerSwap", "TDMPlusLdsBuf", "DtlPlusLdsBuf")}


def _mxsa_component_base_code(sol):
    """The code that computes the LDS base of each M component of MXSA."""
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly

    raw_half = sol["MacroTile0"] * sol["DepthU"] // sol["ProblemType"]["MXBlockA"] // 2
    return str(KernelWriterAssembly.tdmWaveLdsAddr(
        None, sol, "MXSA", 2, raw_half, sol["LdsOffsetMXSA"],
        sol["LdsBlockSizePerPadMXSA"], sol["LdsPadMXSA"], 80, 81))


def _check_split_mxsa_addresses(sol):
    from types import SimpleNamespace
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.SolutionStructs.segment_interleave import SEG

    offsets = sol["LDSSegInterleaveOffsets"]
    assert offsets["mxsSplitA"] and offsets["pairedBuffers"]
    regions = []
    for tc in ("A", "B", "MXSA", "MXSB"):
        components = 1 if tc == "MXSB" else 2
        component_stride = (offsets["mxsaStrideBytes"] if tc == "MXSA"
                            else offsets["writeStrideBytes"])
        size = offsets["bufferStride" + tc]
        for phase in (0, 1):
            for component in range(components):
                start = offsets["ldsBase" + tc] + component * component_stride + phase * size
                regions.append((start, start + size))
            if tc == "MXSA":
                base = offsets["ldsBaseMXSA"] + phase * size
                footprint = offsets["mxsaHalfFootprintBytes"]
                segments = [set(range((base + half * component_stride) // SEG,
                                      (base + half * component_stride + footprint - 1) // SEG + 1))
                            for half in (0, 1)]
                assert segments[0].isdisjoint(segments[1])
    regions.sort()
    assert all(left[1] <= right[0] for left, right in zip(regions, regions[1:]))
    assert regions[-1][1] == offsets["pairedUsedBytes"] <= sol["LdsNumBytes"]

    # Execute the emitted TDM address instructions for both M components.
    raw_half = sol["MacroTile0"] * sol["DepthU"] // sol["ProblemType"]["MXBlockA"] // 2
    module = KernelWriterAssembly.tdmWaveLdsAddr(
        None, sol, "MXSA", 2, raw_half, sol["LdsOffsetMXSA"],
        sol["LdsBlockSizePerPadMXSA"], sol["LdsPadMXSA"], 80, 81)
    for component in (0, 1):
        registers = {"s80": component}
        for line in str(module).splitlines():
            code = line.partition("//")[0].strip()
            if not code or code.startswith("/*"):
                continue
            op, dst, *args = code.replace(",", " ").split()
            values = [registers[arg] if arg in registers else int(arg, 0) for arg in args]
            if op == "s_mul_i32":
                registers[dst] = values[0] * values[1]
            elif op == "s_add_u32":
                registers[dst] = values[0] + values[1]
            else:
                pytest.fail(f"Unsupported TDM address instruction: {line}")
        expected = offsets["ldsBaseMXSA"] + component * offsets["mxsaStrideBytes"]
        assert registers["s80"] == expected
        for phase in (0, 1):
            actual = registers["s80"] + phase * offsets["bufferStrideMXSA"]
            assert actual + offsets["mxsaHalfFootprintBytes"] <= sol["LdsNumBytes"]

    # The reader must advance through K groups inside one M half.
    states = SimpleNamespace(inTailLoop=False, localReadDoCntA=0, localReadDoCntB=0,
                             localReadDoCntMXSA=0, localReadDoCntMXSB=0,
                             localReadDoCntMetadata=0)
    writer = SimpleNamespace(do={"LocalReadMXSA": True, "LocalReadMXSB": True}, states=states)
    for tc, rows in (("MXSA", sol["MacroTile0"] // 2), ("MXSB", sol["MacroTile1"])):
        params = dict(tensorChar=tc, localReadInstruction=SimpleNamespace(numOffsets=1),
                      localReadOffset=0)
        mx_unit = sol["MatrixInstK"] // sol["ProblemType"]["MXBlock" + tc[-1]]
        for group in range(1, sol["DepthU"] // sol["MatrixInstK"]):
            KernelWriterAssembly.localReadInc(writer, sol, 0, params)
            assert params["localReadOffset"] == group * rows * mx_unit


@pytest.mark.parametrize("tile", [4, 8])
@pytest.mark.parametrize("pad", [0, 16])
@pytest.mark.parametrize("mode,rotate", [(1, 0), (1, 1), (2, 0)])
@pytest.mark.parametrize("pgr", [1, 2])
def test_mxsa_m_halves_separate_both_buffer_phases(derive, tile, pad, mode, rotate, pgr):
    from tensilelite.SolutionStructs.lds_layout import format_lds_layout
    from tensilelite.SolutionStructs.segment_interleave import SEG, paired_buffer_layout_reason

    sol, out = derive(mode, mi=[16, 16, 128, 1, 1, tile, tile, 2, 2],
                      VectorWidthA=tile, VectorWidthB=tile // 2,
                      HalfPLR=1 if tile == 8 else 0, PrefetchGlobalRead=pgr,
                      LDSSegmentBRotate=rotate, LdsPadMXSA=pad,
                      LdsBlockSizePerPadMXSA=256 if pad else 0,
                      ProblemType={"MXBlockA": 32, "MXBlockB": 32})
    assert sol["Valid"], out
    o = sol["LDSSegInterleaveOffsets"]
    assert o["mxsSplitA"] is True
    assert sol["MIWaveGroup"] == [2, 2]
    assert sol["_WaveTileContiguousB"] is (mode == 2)
    assert bool(o.get("pairedBuffers")) is (tile == 8 or mode == 2)
    if mode == 2:
        _check_split_mxsa_addresses(sol)
    stride = o.get("bufferStrideMXSA", sol["LdsOffsetA_Blk"])
    for phase in (0, 1):
        starts = [o["ldsBaseMXSA"] + half * o["mxsaStrideBytes"] + phase * stride
                  for half in (0, 1)]
        ranges = [set(range(start // SEG, (start + o["mxsaHalfFootprintBytes"] - 1) // SEG + 1))
                  for start in starts]
        assert ranges[0].isdisjoint(ranges[1])
        assert max(starts) + o["mxsaHalfBytes"] <= sol["LdsNumBytes"]
    if tile == 8:
        assert paired_buffer_layout_reason(sol._state, o) is None
        assert sol["LdsNumBytes"] == (274432 if pad else 273408)
        assert o["mxsaStrideBytes"] == (135168 if pad else 134656)
        if rotate:
            assert o["readStrideBytesB"] == 66304
    text = format_lds_layout(sol._state, "MXSA split")
    assert "MXSA0 ping" in text and "MXSA1 pong" in text
    assert "MXSA ping" not in text


@pytest.mark.parametrize("pad", [0, 16])
def test_mxsa_auto_compares_final_split_layout_with_ordinary(derive, pad):
    overrides = dict(HalfPLR=1, LdsPadMXSA=pad, LdsBlockSizePerPadMXSA=256 if pad else 0,
                     ProblemType={"MXBlockA": 32, "MXBlockB": 32})
    off, out = derive(0, **overrides)
    assert off["Valid"], out
    forced, out = derive(1, **overrides)
    assert forced["Valid"], out
    assert forced["LDSSegInterleaveOffsets"]["mxsSplitA"] is True
    auto, out = derive(-1, **overrides)
    assert auto["Valid"], out
    if pad:
        assert forced["LdsNumBytes"] == off["LdsNumBytes"] + 512
        # Discard the complete candidate, rather than keeping unsplit paired.
        assert auto["LDSSegmentInterleave"] == 0
        assert _lds_configuration(auto) == _lds_configuration(off)
    else:
        assert forced["LdsNumBytes"] == off["LdsNumBytes"]
        assert auto["LDSSegmentInterleave"] == 1
        assert _lds_configuration(auto) == _lds_configuration(forced)


def test_mxsa_split_budget_is_checked_before_committing_paired(derive):
    # Unsplit paired and ordinary both need 273920 B; splitting needs 274432 B.
    overrides = dict(HalfPLR=1, MaxLDS=273920, LdsPadMXSA=16,
                     LdsBlockSizePerPadMXSA=256,
                     ProblemType={"MXBlockA": 32, "MXBlockB": 32})
    off, out = derive(0, **overrides)
    assert off["Valid"], out
    auto, out = derive(-1, **overrides)
    assert auto["Valid"], out
    assert _lds_configuration(auto) == _lds_configuration(off)
    for mode, rotate in ((1, 0), (-1, 1)):
        sol, out = derive(mode, LDSSegmentBRotate=rotate, **overrides)
        assert not sol["Valid"]
        assert "requires paired LDS placement: layout exceeds MaxLDS" in out


@pytest.mark.parametrize("pad", [0, 16])
def test_mxsa_nonpaired_tight_split_reuses_trailing_scale_slot(derive, monkeypatch, pad):
    import importlib
    module = importlib.import_module("tensilelite.SolutionStructs.segment_interleave")
    # A persistent kernel that skips pairing keeps the unpaired interleave.
    monkeypatch.setattr(importlib.import_module("tensilelite.SolutionStructs.Solution"),
                        "segPersistentKeepsUnpaired", lambda state: "kept unpaired")
    overrides = dict(StreamK=3, GlobalSplitU=0, HalfPLR=1,
                     LdsPadMXSA=pad, LdsBlockSizePerPadMXSA=256 if pad else 0,
                     ProblemType={"MXBlockA": 32, "MXBlockB": 32})
    split, out = derive(1, **overrides)
    assert split["Valid"], out
    o = split["LDSSegInterleaveOffsets"]
    assert o["mxsSplitA"] is True and not o.get("pairedBuffers")
    assert o["mxsaHalfBytes"] == (1088 if pad else 1024)
    monkeypatch.setattr(module, "_mxsa_half_layout", lambda *args, **kwargs: None)
    original, out = derive(1, **overrides)
    assert original["Valid"], out
    old = original["LDSSegInterleaveOffsets"]
    assert o["writeStrideBytes"] == old["writeStrideBytes"] + o["mxsaHalfBytes"]
    assert old["ldsBaseMXSB"] - o["ldsBaseMXSB"] == (128 if pad else 0)
    assert split["LdsNumBytes"] == original["LdsNumBytes"]


@pytest.mark.parametrize("paired,slot", [(False, 1088), (True, 1280)])
def test_mxsa_half_slot_does_not_depend_on_full_buffer_alignment(derive, paired, slot):
    from tensilelite.SolutionStructs.segment_interleave import (
        _mxsa_half_layout, evaluate, paired_buffer_offsets,
    )
    sol, out = derive(1, HalfPLR=1, LdsPadMXSA=16, LdsBlockSizePerPadMXSA=256,
                      ProblemType={"MXBlockA": 32, "MXBlockB": 32})
    assert sol["Valid"], out
    state = dict(sol._state)
    expected = dict(mxsSplitA=True, mxsaHalfBytes=slot, mxsaHalfFootprintBytes=1088)
    placement = paired_buffer_offsets(state) if paired else evaluate(state)
    for fullSize in (0, 2304, 8192, None):
        if fullSize is None:
            state.pop("LdsNumElementsAlignedMXSA", None)
        else:
            state["LdsNumElementsAlignedMXSA"] = fullSize
        assert _mxsa_half_layout(state, paired) == expected
        assert (paired_buffer_offsets(state) if paired else evaluate(state)) == placement


@pytest.mark.parametrize("pad_b,pad_mxsa,span,auto_interleave", [
    (0, 0, 65536, 1),
    (16, 16, 65856, 0),
])
def test_mxsa_slot_can_make_the_complete_component_tight(
    derive, pad_b, pad_mxsa, span, auto_interleave
):
    from tensilelite.SolutionStructs.segment_interleave import evaluate, SEG

    overrides = dict(mi=[16, 16, 128, 1, 1, 8, 4, 2, 2],
                     VectorWidthA=8, VectorWidthB=2, DepthU=256, HalfPLR=0,
                     TDMIterateMode=0,
                     LdsPadA=240, LdsBlockSizePerPadA=512,
                     LdsPadB=pad_b, LdsBlockSizePerPadB=1024,
                     LdsPadMXSA=pad_mxsa, LdsBlockSizePerPadMXSA=256 if pad_mxsa else 0,
                     ProblemType={"MXBlockA": 32, "MXBlockB": 32})
    sol, out = derive(1, **overrides)
    assert sol["Valid"], out
    # A0+B0 alone is below 64 KiB; MXSA0 reaches or crosses the boundary.
    assert 48128 + 16384 + 16 * pad_b < SEG
    layout = evaluate(sol._state)
    assert layout["aligned"] is False
    assert layout["offsets"]["writeStrideBytes"] == span
    assert sol["LDSSegInterleaveOffsets"]["pairedBuffers"] is True
    assert sol["LDSSegInterleaveOffsets"]["mxsSplitA"] is True
    # Auto still compares the final paired reservation with ordinary once.
    auto, out = derive(-1, **overrides)
    assert auto["Valid"], out
    off, out = derive(0, **overrides)
    assert off["Valid"], out
    assert auto["LDSSegmentInterleave"] == auto_interleave
    assert _lds_configuration(auto) == _lds_configuration(sol if auto_interleave else off)


@pytest.mark.parametrize("overrides", [
    {"MIWaveGroup": [4, 1]}, {"TDMFuse": 1}, {"TDMSplit": True},
    {"MXScaleFormat": "NoSwizzle"}, {"DirectToVgprMXSA": True},
    {"ProblemType": {"MXBlockFreeA": 128}},
    {"LdsBlockSizePerPadMXSA": 768},
])
def test_mxsa_split_leaves_incompatible_layouts_unchanged(derive, overrides):
    from copy import deepcopy
    from tensilelite.SolutionStructs.segment_interleave import _mxsa_half_layout
    sol, out = derive(1, HalfPLR=1, LdsPadMXSA=16, LdsBlockSizePerPadMXSA=256,
                      ProblemType={"MXBlockA": 32, "MXBlockB": 32})
    assert sol["Valid"], out
    state = deepcopy(sol._state)
    overrides = deepcopy(overrides)
    state["ProblemType"].state.update(overrides.pop("ProblemType", {}))
    state.update(overrides)
    before = deepcopy(state["LDSSegInterleaveOffsets"])
    assert _mxsa_half_layout(state) is None
    assert state["LDSSegInterleaveOffsets"] == before


@pytest.mark.parametrize("pad", [0, 16])
@pytest.mark.parametrize("pgr", [1, 2])
@pytest.mark.parametrize("streamk,mode", [(0, -1), (0, 1), (0, 2), (3, -1), (3, 1), (3, 2)])
def test_mxsa_split_with_contiguous_or_whole_b(derive, pad, pgr, streamk, mode):
    from tensilelite.SolutionStructs.segment_interleave import SEG, paired_buffer_layout_reason

    overrides = dict(mi=[16, 16, 128, 1, 1, 8, 6, 2, 2],
                     VectorWidthA=8, VectorWidthB=2, HalfPLR=1,
                     StreamK=streamk, GlobalSplitU=0 if streamk else 1,
                     PrefetchGlobalRead=pgr, LdsPadMXSA=pad,
                     LdsBlockSizePerPadMXSA=256 if pad else 0,
                     ProblemType={"MXBlockA": 32, "MXBlockB": 32})
    sol, out = derive(mode, **overrides)
    assert sol["Valid"], out
    off, out = derive(0, **overrides)
    assert off["Valid"], out
    o = sol["LDSSegInterleaveOffsets"]
    assert sol["_WaveTileContiguousB"] is (mode == 2)
    assert bool(o.get("bBaseline")) is (mode != 2)
    assert o["mxsSplitA"]
    # A persistent kernel pairs here exactly as the non-persistent one does.
    assert o.get("pairedBuffers") is True
    stride = o.get("bufferStrideMXSA", sol["LdsOffsetA_Blk"])
    for phase in (0, 1):
        start = o["ldsBaseMXSA"] + phase * stride
        other = start + o["mxsaStrideBytes"]
        first = set(range(start // SEG, (start + o["mxsaHalfFootprintBytes"] - 1) // SEG + 1))
        second = set(range(other // SEG, (other + o["mxsaHalfFootprintBytes"] - 1) // SEG + 1))
        assert first.isdisjoint(second)
        assert other + o["mxsaHalfBytes"] <= sol["LdsNumBytes"]
    assert paired_buffer_layout_reason(sol._state, o) is None
    if mode == 2 and streamk:
        # The (0, 2) case checks these addresses; this kernel has the same layout and base code.
        reference, out = derive(mode, **dict(overrides, StreamK=0, GlobalSplitU=1))
        assert reference["Valid"], out
        assert _lds_configuration(sol) == _lds_configuration(reference)
        assert _mxsa_component_base_code(sol) == _mxsa_component_base_code(reference)
    elif mode == 2:
        _check_split_mxsa_addresses(sol)
    assert sol["LdsNumBytes"] == (241664 if pad else 240640)
    # The final split can grow beyond old paired while still fitting ordinary.
    assert sol["LdsNumBytes"] < off["LdsNumBytes"]


@pytest.mark.parametrize("mode", [-1, 1])
@pytest.mark.parametrize("rotate", [0, 1])
@pytest.mark.parametrize("pgr", [1, 2])
def test_tight_interleave_requires_paired(derive, mode, rotate, pgr):
    sol, out = derive(mode, LDSSegmentBRotate=rotate, PrefetchGlobalRead=pgr)
    assert sol["Valid"], out
    assert sol["LDSSegmentInterleave"] == 1
    assert sol["LDSSegInterleaveOffsets"]["pairedBuffers"] is True


def test_unavailable_paired_rejects_forced_but_auto_matches_off(derive):
    overrides = dict(PrefetchGlobalRead=1, HalfPLR=0, ExpandPointerSwap=True)
    off, out = derive(0, **overrides)
    assert off["Valid"], out
    auto, out = derive(-1, **overrides)
    assert auto["Valid"], out
    assert auto["LDSSegmentInterleave"] == 0
    assert auto["LDSSegInterleaveOffsets"] == {}
    assert _lds_configuration(auto) == _lds_configuration(off)
    forced, out = derive(1, **overrides)
    assert not forced["Valid"]
    assert "LDSSegmentInterleave=1 requires paired LDS placement" in out
    assert "ExpandPointerSwap is not supported" in out


@pytest.mark.parametrize("mode", [-1, 1])
def test_scaffold_tdmfuse_1_keeps_unpaired_placement(derive, mode):
    # The scaffold's paired emit does not carry a TDMFuse=1 set, so it keeps develop's rule.
    off, out = derive(0, TDMFuse=1)
    assert off["Valid"], out
    sol, out = derive(mode, TDMFuse=1)
    if mode == 1:
        assert not sol["Valid"]
        assert "LDSSegmentInterleave=1 requires paired LDS placement: TDMFuse=1 is not supported" in out
    else:
        assert sol["Valid"], out
        assert not sol["LDSSegInterleaveOffsets"].get("pairedBuffers")


def test_paired_buffers_take_tdmfuse_1_only_under_the_loop_model():
    from tensilelite.SolutionStructs.segment_interleave import paired_buffer_reason
    state = {"LDSSegmentInterleave": 1, "NumLdsBlk": 2, "1LDSBuffer": 0,
             "PrefetchGlobalRead": 2, "WavefrontSize": 32, "TDMFuse": 1}
    assert paired_buffer_reason(state) == "TDMFuse=1 is not supported"
    assert paired_buffer_reason(dict(state, UseLoopModel=True)) is None
    assert paired_buffer_reason(dict(state, TDMFuse=2, UseLoopModel=True)) == "TDMFuse=2 is not supported"


@pytest.mark.parametrize("pgr", [1, 2])
@pytest.mark.parametrize("mx_block", [16, 32])
@pytest.mark.parametrize("mode", [-1, 1])
def test_fp4_uses_paired_placement(derive, pgr, mx_block, mode):
    sol, out = derive(mode, PrefetchGlobalRead=pgr, DepthU=512, ProblemType={
        "DataType": "F4", "DestDataType": "s", "MXBlockA": mx_block, "MXBlockB": mx_block,
    })
    assert sol["Valid"], out
    assert sol["LDSSegmentInterleave"] == 1
    assert sol["LDSSegInterleaveOffsets"]["pairedBuffers"] is True


def _rectangular_mxf4(derive, mode=1):
    # SourceSwap turns MI32x16 into effective M=16, N=32. B's two
    # 64-column instruction subtiles together fill one 128-column component.
    sol, out = derive(mode, mi=[32, 16, 128, 1, 1, 8, 4, 2, 2],
                      SourceSwap=True, VectorWidthA=8, VectorWidthB=4,
                      DepthU=512, HalfPLR=1, ProblemType={
                          "DataType": "F4", "DestDataType": "F8",
                          "MXBlockA": 32, "MXBlockB": 32,
                      })
    assert sol["Valid"], out
    return sol


@pytest.mark.parametrize("mode", [-1, 1])
def test_rectangular_mxf4_splits_b_without_growing_lds(derive, mode):
    sol = _rectangular_mxf4(derive, mode)
    assert (sol["MatrixInstM"], sol["MatrixInstN"]) == (16, 32)
    assert (sol["MacroTile0"], sol["MacroTile1"]) == (256, 256)
    o = sol["LDSSegInterleaveOffsets"]
    assert o["pairedBuffers"] and o["mxsSplitA"]
    assert not o.get("bBaseline", False)
    assert o["bufferStrideB"] == 33280
    assert o["ldsBaseB"] == 66048
    assert o["writeStrideBytes"] == 137216
    assert sol["LdsNumBytes"] == 282624


@pytest.mark.parametrize("width_a,mode", [(4, 1), (8, 1), (8, 2)])
def test_rectangular_mxf4_b_placement_with_incomplete_groups(derive, width_a, mode):
    # N=192 has 96 columns/half. M-first waves cannot split a 64-column vIdx
    # group across that boundary. Contiguous B keeps each wave inside its half.
    sol, out = derive(mode, mi=[32, 16, 128, 1, 1, 8, 3, 2, 2],
                      VectorWidthA=width_a, VectorWidthB=1, DepthU=512, HalfPLR=1, ProblemType={
                          "DataType": "F4", "DestDataType": "F8",
                          "MXBlockA": 32, "MXBlockB": 32,
                      })
    assert sol["Valid"], out
    assert sol["MacroTile1"] == 192
    assert sol["_WaveTileContiguousB"] is (mode == 2)
    o = sol["LDSSegInterleaveOffsets"]
    assert o["pairedBuffers"]
    assert bool(o.get("bBaseline")) is (mode != 2)


@pytest.mark.parametrize("pgr", [1, 2])
@pytest.mark.parametrize("a,b", [("F4", "F8"), ("F8", "F4")])
@pytest.mark.parametrize("mode", [1, 2])
def test_mixed_fp4_b_placement(derive, pgr, a, b, mode):
    sol, out = derive(mode, PrefetchGlobalRead=pgr, ProblemType={
        "DataType": "F8", "DestDataType": "s", "MXBlockA": 32, "MXBlockB": 32,
        "DataTypeA": a, "DataTypeB": b, "MacDataTypeA": a, "MacDataTypeB": b,
    })
    assert sol["Valid"], out
    assert sol["LDSSegmentInterleave"] == mode
    assert sol["_WaveTileContiguousB"] is (mode == 2)
    assert not sol["_WaveTileContiguousA"]
    if mode == 2:
        _check_split_mxsa_addresses(sol)
    else:
        assert not sol["LDSSegInterleaveOffsets"].get("pairedBuffers")


@pytest.mark.parametrize("pgr", [1, 2])
def test_auto_skips_wtcb_even_when_paired_b_fits_budget(derive, pgr):
    overrides = dict(mi=[16, 16, 128, 1, 1, 4, 4, 2, 2],
                     VectorWidthA=4, VectorWidthB=1, HalfPLR=0, PrefetchGlobalRead=pgr)
    off, out = derive(0, **overrides)
    assert off["Valid"], out
    auto, out = derive(-1, **overrides)
    assert auto["Valid"], out
    original, out = derive(1, **overrides)
    assert original["Valid"] and original["LdsNumBytes"] == 230656, out
    assert not original["LDSSegInterleaveOffsets"].get("pairedBuffers")
    forced, out = derive(2, **overrides)
    assert forced["Valid"], out
    assert forced["_WaveTileContiguousB"]
    assert forced["LDSSegInterleaveOffsets"]["pairedBuffers"]
    assert not forced["LDSSegInterleaveOffsets"].get("aBaseline")
    assert not forced["LDSSegInterleaveOffsets"].get("bBaseline")
    # Existing A/B split pairs: A half=16640, B half=17408, component stride=80384.
    assert forced["LdsNumBytes"] == 148480 < off["LdsNumBytes"]
    assert auto._state == off._state


@pytest.mark.parametrize("mx", [False, True])
def test_aligned_wtcb_requires_explicit_mode_regardless_of_budget(derive, mx):
    from tensilelite.SolutionStructs.segment_interleave import evaluate

    params = dict(mi=[16, 16, 128, 1, 1, 4, 4, 2, 2], DepthU=128,
                  VectorWidthA=4, VectorWidthB=2, HalfPLR=0, TDMIterateMode=0)
    if mx:
        params["ProblemType"] = {"MXBlockA": 32, "MXBlockB": 32}
    off, out = derive(0, **params)
    assert off["Valid"], out
    forced, out = derive(2, **params)
    assert forced["Valid"], out
    assert evaluate(forced._state)["aligned"]
    assert forced["_WaveTileContiguousB"]
    assert forced["LDSSegInterleaveOffsets"]["pairedBuffers"]
    auto, out = derive(-1, **params)
    assert auto["Valid"], out
    assert auto._state == off._state
    if mx:
        assert forced["LdsNumBytes"] > off["LdsNumBytes"]
    else:
        assert forced["LdsNumBytes"] == off["LdsNumBytes"]


def test_auto_aligned_original_mapping_still_matches_off(derive):
    from tensilelite.SolutionStructs.segment_interleave import evaluate

    params = dict(mi=[16, 16, 128, 1, 1, 4, 4, 2, 2],
                  VectorWidthA=4, VectorWidthB=4, HalfPLR=0)
    forced, out = derive(1, **params)
    assert forced["Valid"], out
    assert not forced["_WaveTileContiguousA"] and not forced["_WaveTileContiguousB"]
    assert evaluate(forced._state)["aligned"]
    off, out = derive(0, **params)
    assert off["Valid"], out
    auto, out = derive(-1, **params)
    assert auto["Valid"], out
    assert auto._state == off._state


@pytest.mark.parametrize("pgr", [1, 2])
@pytest.mark.parametrize("mode,rotate", [(1, 0), (1, 1), (2, 0)])
@pytest.mark.parametrize("vwb,expected", [(1, 230656), (2, 230144)])
def test_aligned_layout_respects_requested_priority(
    derive, monkeypatch, pgr, mode, rotate, vwb, expected
):
    import importlib
    solution_module = importlib.import_module("tensilelite.SolutionStructs.Solution")
    if mode == 1:
        monkeypatch.setattr(solution_module, "segPairedOffsets",
                            lambda state: pytest.fail("A-priority aligned placement must not be paired"))
    sol, out = derive(mode, mi=[16, 16, 128, 1, 1, 4, 4, 2, 2],
                      VectorWidthA=4, VectorWidthB=vwb, HalfPLR=0,
                      PrefetchGlobalRead=pgr, LDSSegmentBRotate=rotate)
    assert sol["Valid"], out
    assert sol["LDSSegmentBRotate"] == rotate
    assert sol["NumLdsBlk"] == 2
    assert sol["_WaveTileContiguousB"] == (mode == 2)
    if mode == 2:
        from tensilelite.SolutionStructs.segment_interleave import paired_buffer_layout_reason
        offsets = sol["LDSSegInterleaveOffsets"]
        assert offsets["pairedBuffers"]
        assert not offsets.get("aBaseline") and not offsets.get("bBaseline")
        assert paired_buffer_layout_reason(sol._state, offsets) is None
        assert offsets["pairedUsedBytes"] <= sol["LdsNumBytes"] <= sol["MaxLDS"]
        return
    assert sol["LDSSegInterleaveOffsets"] == {
        "ldsBaseB": 16640, "writeStrideBytes": 65536, "footprintPacked": True,
    }
    assert sol["StoreSwapAddr"] is False
    assert sol["LdsOffsetA_Blk"] == 131072
    assert sol["LdsNumBytes"] == expected


@pytest.mark.parametrize("tile,wg,shared,paired", [
    ([4, 7], [2, 2], None, True),
    ([4, 4], [4, 1], "bBaseline", False),
    ([4, 4], [1, 4], "aBaseline", False),
])
def test_aligned_contiguous_operands_retain_their_grouping(derive, tile, wg, shared, paired):
    from tensilelite.SolutionStructs.segment_interleave import evaluate
    mi = [16, 16, 128, 1, 1, *tile, *wg]
    sol, out = derive(2 if paired else 1, mi=mi, DepthU=128, HalfPLR=0,
                      VectorWidthA=4, VectorWidthB=1 if tile[1] == 7 else 4)
    assert sol["Valid"], out
    assert evaluate(sol._state)["aligned"] is True
    if shared:
        assert sol["LDSSegInterleaveOffsets"][shared] is True
    else:
        assert not sol["LDSSegInterleaveOffsets"].get("aBaseline")
        assert not sol["LDSSegInterleaveOffsets"].get("bBaseline")
    assert bool(sol["LDSSegInterleaveOffsets"].get("pairedBuffers")) is paired
    assert sol["_WaveTileContiguousB"] is paired


def test_paired_budget_failure_obeys_requested_mode(derive, monkeypatch):
    import importlib
    solution_module = importlib.import_module("tensilelite.SolutionStructs.Solution")
    off, out = derive(0)
    assert off["Valid"], out
    # Exercise the caller's failure policy independently of the chosen geometry.
    # The offset generator returns None when its placement exceeds MaxLDS.
    monkeypatch.setattr(solution_module, "segPairedOffsets", lambda state: None)
    auto, out = derive(-1)
    assert auto["Valid"], out
    assert _lds_configuration(auto) == _lds_configuration(off)
    forced, out = derive(1)
    assert not forced["Valid"]
    assert "requires paired LDS placement: layout exceeds MaxLDS" in out
    rotated, out = derive(-1, LDSSegmentBRotate=1)
    assert not rotated["Valid"]
    assert "LDSSegmentBRotate requires paired LDS placement" in out


def test_auto_cannot_commit_a_layout_that_grows_lds(derive, monkeypatch):
    import importlib
    solution_module = importlib.import_module("tensilelite.SolutionStructs.Solution")
    generate_offsets = solution_module.segPairedOffsets
    off, out = derive(0)
    assert off["Valid"], out

    def with_extra_reservation(state):
        offsets = generate_offsets(state)
        # Model additional padding that fits MaxLDS but exceeds the ordinary
        # reservation. The automatic policy must discard the entire placement.
        offsets["pairedUsedBytes"] += 16
        return offsets

    monkeypatch.setattr(solution_module, "segPairedOffsets", with_extra_reservation)
    auto, out = derive(-1)
    assert auto["Valid"], out
    assert _lds_configuration(auto) == _lds_configuration(off)
    forced, out = derive(1)
    assert forced["Valid"], out
    assert forced["LDSSegInterleaveOffsets"]["pairedBuffers"] is True
    assert forced["LdsNumBytes"] > off["LdsNumBytes"]


@pytest.mark.parametrize("mode", [-1, 1])
def test_brotate_cannot_fall_back_to_unpaired(derive, mode):
    sol, out = derive(mode, LDSSegmentBRotate=1,
                      PrefetchGlobalRead=1, HalfPLR=0, ExpandPointerSwap=True)
    assert not sol["Valid"]
    assert "LDSSegmentBRotate: needs ExpandPointerSwap=0" in out


def test_tdmsplit_remains_disabled(derive):
    sol, out = derive(1, TDMSplit=True)
    assert not sol["Valid"]
    assert "TDMSplit is currently disabled" in out


@pytest.mark.parametrize("occupancy,amax,dest,expected", [
    (40, False, "s", 265216),
    (1, False, "s", 327680),
    (40, True, "F8", 265344),
])
def test_paired_capacity_includes_only_final_layout_and_other_lds_users(
    derive, occupancy, amax, dest, expected
):
    sol, out = derive(1,
                      LDSSegmentBRotate=1, MaxOccupancy=occupancy,
                      ProblemType={"DestDataType": dest, "OutputAmaxD": amax})
    assert sol["Valid"], out
    # This tight tile needs 259 KiB for paired A/B data; occupancy and amax
    # can require more than the final data footprint.
    assert sol["LDSSegInterleaveOffsets"]["pairedUsedBytes"] == 265216
    assert sol["LdsNumBytes"] == expected


def _derive_shipped_streamk(derive, mode, mx=True, **overrides):
    # Match the MXFP8 StreamK geometry shipped in the gfx1250 Origami logic.
    scales = {"MXBlockA": 32, "MXBlockB": 32} if mx else {"DataType": "F8"}
    params = dict(mi=[16, 16, 128, 1, 1, 1, 5, 2, 2],
                  StreamK=3, GlobalSplitU=0, SourceSwap=False, HalfPLR=0,
                  VectorWidthA=1, VectorWidthB=1, DepthU=512,
                  PrefetchGlobalRead=2,
                  ProblemType={"DestDataType": "s", **scales})
    params.update(overrides)
    return derive(mode, **params)


@pytest.mark.parametrize("strategy", ["StreamK", "DataParallel"])
@pytest.mark.parametrize("mode,mx,shadow_init", [
    pytest.param(-1, True, True, id="mx-shadow-init-auto"),
    pytest.param(1, True, True, id="mx-shadow-init-forced"),
    pytest.param(-1, True, False, id="mx-no-shadow-init"),
    pytest.param(-1, False, True, id="fp8-shadow-init"),
])
def test_persistent_pairs_with_and_without_mx_shadow_init(derive, strategy, mode, mx, shadow_init):
    params = dict(ForceDisableShadowInit=not shadow_init,
                  StreamKForceDPOnly=int(strategy == "DataParallel"))
    sol, out = _derive_shipped_streamk(derive, mode, mx, **params)
    assert sol["Valid"], out
    assert sol["TileProcessingStrategy"] == strategy
    assert sol["LDSSegmentInterleave"] == 1
    assert not sol["_WaveTileContiguousB"]
    assert sol["NumLdsBlk"] == 2
    offsets = sol["LDSSegInterleaveOffsets"]
    assert offsets["pairedBuffers"] is True
    assert sol["StoreSwapAddr"] is True
    assert offsets["pairedUsedBytes"] <= sol["LdsNumBytes"] <= sol["MaxLDS"]
    # The layout is the non-persistent kernel's: same offsets, same bytes.
    reference, out = _derive_shipped_streamk(derive, mode, mx, StreamK=0, GlobalSplitU=1,
                                             ForceDisableShadowInit=not shadow_init)
    assert reference["Valid"], out
    assert _lds_configuration(sol) == _lds_configuration(reference)
    if mx:
        assert sol["LdsNumBytes"] == 208896


def test_persistent_mx_shadow_init_stays_unpaired_without_vgprs_for_the_swap(derive):
    from tensilelite.SolutionStructs.segment_interleave import (
        PERSISTENT_PAIRED_ACCUMULATOR_LIMIT, persistent_keeps_unpaired)

    # MacroTile 128x608, the shipped MXFP8 StreamK geometry that fills all 1024
    # VGPRs unpaired: the four local-read swap addresses of the paired layout do not fit.
    full = dict(mi=[16, 16, 128, 1, 1, 4, 19, 2, 2], VectorWidthA=4, VectorWidthB=1,
                DepthU=128)
    sol, out = _derive_shipped_streamk(derive, 1, **full)
    assert sol["Valid"], out
    assert sol["ThreadTile0"] * sol["ThreadTile1"] == 608 >= PERSISTENT_PAIRED_ACCUMULATOR_LIMIT
    assert sol["LDSSegmentInterleave"] == 1
    assert not sol["LDSSegInterleaveOffsets"].get("pairedBuffers")
    assert sol["StoreSwapAddr"] is False
    assert "accumulator VGPRs" in persistent_keeps_unpaired(sol._state)
    # Two tiles narrower pairs (an even MIWaveTile[1] is segment-aligned and never
    # pairs); so does the same kernel without shadow init.
    for overrides in (dict(full, mi=[16, 16, 128, 1, 1, 4, 17, 2, 2]),
                      dict(full, ForceDisableShadowInit=True)):
        sol, out = _derive_shipped_streamk(derive, 1, **overrides)
        assert sol["Valid"], out
        assert sol["LDSSegInterleaveOffsets"]["pairedBuffers"] is True, overrides
        assert persistent_keeps_unpaired(sol._state) is None


def test_persistent_mx_shadow_init_pairs_up_to_the_accumulator_limit(derive, assembler):
    from codegen_harness import emit_one_kernel
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.create_library.run import generateKernelObjectsFromSolutions

    # 576 accumulators, the closest valid shape found below the limit, pair and generate.
    sol, out = _derive_shipped_streamk(derive, 1, mi=[16, 16, 128, 1, 1, 8, 9, 2, 2],
                                       VectorWidthA=4, VectorWidthB=1, DepthU=128)
    assert sol["Valid"], out
    assert sol["ThreadTile0"] * sol["ThreadTile1"] == 576
    assert sol["LDSSegInterleaveOffsets"]["pairedBuffers"] is True
    kernel, = generateKernelObjectsFromSolutions([sol])
    writer = KernelWriterAssembly(assembler, DebugConfig())
    name, _, error = emit_one_kernel(writer, kernel, canonical=False)
    assert error == 0 and writer.states.overflowedResources == 0, name
    assert writer.vgprPool.size() <= writer.states.regCaps["MaxVgpr"]
    # Exactly at the limit nothing pairs; this tile needs pairing, so it is rejected with the reason.
    sol, out = _derive_shipped_streamk(derive, 1, mi=[16, 16, 128, 1, 1, 5, 15, 2, 2],
                                       VectorWidthA=1, VectorWidthB=1, DepthU=128)
    assert not sol["Valid"]
    assert "600 accumulator VGPRs leave no room for the paired swap addresses" in out


@pytest.mark.parametrize("streamk,assignment", [(4, "DynamicWorkQueue"), (5, "Hybrid")])
def test_dynamic_mx_shadow_init_stays_unpaired(derive, streamk, assignment):
    sol, out = _derive_shipped_streamk(derive, 1, StreamK=streamk)
    assert sol["Valid"], out
    assert sol["WorkAssignment"] == assignment and sol["LDSSegmentInterleave"] == 1
    assert not sol["LDSSegInterleaveOffsets"].get("pairedBuffers")
    assert sol["StoreSwapAddr"] is False
    # Only shadow init keeps it unpaired.
    sol, out = _derive_shipped_streamk(derive, 1, StreamK=streamk, ForceDisableShadowInit=True)
    assert sol["Valid"], out
    assert sol["LDSSegInterleaveOffsets"]["pairedBuffers"] is True


@pytest.mark.parametrize("mxA,mxB", [(32, 0), (0, 32)], ids=["mxa-only", "mxb-only"])
def test_one_sided_mx_shadow_init_follows_the_same_pairing_rules(derive, mxA, mxB):
    problem = {"DataType": "F8", "DestDataType": "s", "MXBlockA": mxA, "MXBlockB": mxB}
    sol, out = _derive_shipped_streamk(derive, 1, ProblemType=problem)
    assert sol["Valid"], out
    assert sol["LDSSegInterleaveOffsets"]["pairedBuffers"] is True
    for overrides in (dict(StreamK=4),
                      dict(mi=[16, 16, 128, 1, 1, 4, 19, 2, 2], VectorWidthA=4, VectorWidthB=1, DepthU=128)):
        sol, out = _derive_shipped_streamk(derive, 1, ProblemType=problem, **overrides)
        assert sol["Valid"], out
        assert sol["LDSSegmentInterleave"] == 1
        assert not sol["LDSSegInterleaveOffsets"].get("pairedBuffers"), overrides


@pytest.mark.parametrize("strategy", ["StreamK", "DataParallel"])
def test_persistent_mx_shadow_init_with_pap_stays_unpaired(derive, strategy):
    from tensilelite.SolutionStructs.segment_interleave import persistent_keeps_unpaired

    # PrefetchAcrossPersistent keeps the swap masks live across the tile handoff, so an MX
    # kernel with shadow init keeps the unpaired interleave; without shadow init it pairs.
    params = dict(PrefetchAcrossPersistent=1, StreamKForceDPOnly=int(strategy == "DataParallel"))
    sol, out = _derive_shipped_streamk(derive, 1, **params)
    assert sol["Valid"], out
    assert sol["TileProcessingStrategy"] == strategy and sol["PrefetchAcrossPersistent"] == 1
    assert sol["LDSSegmentInterleave"] == 1
    assert not sol["LDSSegInterleaveOffsets"].get("pairedBuffers")
    assert sol["StoreSwapAddr"] is False
    assert "PrefetchAcrossPersistent" in persistent_keeps_unpaired(sol._state)
    sol, out = _derive_shipped_streamk(derive, 1, ForceDisableShadowInit=True, **params)
    assert sol["Valid"], out
    assert sol["LDSSegInterleaveOffsets"]["pairedBuffers"] is True
    assert persistent_keeps_unpaired(sol._state) is None


@pytest.mark.parametrize("strategy", ["StreamK", "DataParallel"])
@pytest.mark.parametrize("mx,shadow_init", [
    pytest.param(False, True, id="fp8"),
    pytest.param(True, False, id="mx-no-shadow-init"),
    pytest.param(True, True, id="mx-shadow-init"),
])
def test_persistent_tight_brotate_uses_paired_buffers(derive, strategy, mx, shadow_init):
    problem = {"MXBlockA": 32, "MXBlockB": 32} if mx else {}
    common = dict(LDSSegmentBRotate=1, ForceDisableShadowInit=not shadow_init, ProblemType=problem)
    sol, out = derive(1, StreamK=3, GlobalSplitU=0,
                      StreamKForceDPOnly=int(strategy == "DataParallel"), **common)
    assert sol["Valid"], out
    assert sol["TileProcessingStrategy"] == strategy
    assert sol["LDSSegInterleaveOffsets"]["pairedBuffers"] is True
    reference, out = derive(1, **common)
    assert reference["Valid"], out
    assert _lds_configuration(sol) == _lds_configuration(reference)


def test_persistent_tight_brotate_rejects_a_kernel_that_stays_unpaired(derive, monkeypatch):
    import importlib
    solution_module = importlib.import_module("tensilelite.SolutionStructs.Solution")
    # Tight B rotation cannot run unpaired, so a kernel that skips pairing is rejected with the reason.
    monkeypatch.setattr(solution_module, "segPersistentKeepsUnpaired", lambda state: "no room for the swap")
    sol, out = derive(1, LDSSegmentBRotate=1, StreamK=3, GlobalSplitU=0,
                      ProblemType={"MXBlockA": 32, "MXBlockB": 32})
    assert not sol["Valid"]
    assert "LDSSegmentBRotate on a tight layout requires paired LDS buffers: no room for the swap" in out


@pytest.mark.parametrize("mode", [-1, 1])
@pytest.mark.parametrize("mx", [False, True], ids=["fp8", "mxfp8"])
@pytest.mark.parametrize("strategy", ["StreamK", "DataParallel"])
def test_persistent_prefetch_pairs_interleave(derive, mode, mx, strategy):
    # Disable shadow init so MX kernels exercise the pairing attempt too.
    sol, out = _derive_shipped_streamk(
        derive, mode, mx, ForceDisableShadowInit=True, PrefetchAcrossPersistent=1,
        StreamKForceDPOnly=int(strategy == "DataParallel"))
    assert sol["Valid"], out
    assert sol["LDSSegmentInterleave"] == 1
    assert sol["TileProcessingStrategy"] == strategy
    assert sol["NumLdsBlk"] == 2
    assert sol["LDSSegInterleaveOffsets"]["pairedBuffers"] is True
    assert sol["StoreSwapAddr"] is True


@pytest.mark.parametrize("mode", [-1, 1])
def test_persistent_paired_budget_failure_keeps_unpaired_interleave(derive, monkeypatch, mode):
    import importlib
    solution_module = importlib.import_module("tensilelite.SolutionStructs.Solution")
    # The same persistent geometry keeps the layout of an unsupported pairing if pairing exceeds MaxLDS.
    with monkeypatch.context() as unsupported:
        unsupported.setattr(solution_module, "segPairedReason", lambda state: "unsupported")
        reference, out = _derive_shipped_streamk(derive, mode, mx=False)
    assert reference["Valid"], out
    assert not reference["LDSSegInterleaveOffsets"].get("pairedBuffers")
    monkeypatch.setattr(solution_module, "segPairedOffsets", lambda state: None)
    sol, out = _derive_shipped_streamk(derive, mode, mx=False)
    assert sol["Valid"], out
    assert sol["LDSSegmentInterleave"] == 1
    assert not sol["_WaveTileContiguousB"]
    assert _lds_configuration(sol) == _lds_configuration(reference)
    forced, out = _derive_shipped_streamk(derive, 2, mx=False)
    assert not forced["Valid"] and "LDSSegmentInterleave=2 requires paired LDS placement" in out


@pytest.mark.parametrize("problem_index", [0, 1, 2, 3],
                         ids=["bf16", "fp8", "mxfp8", "mxfp8-shadow-init"])
def test_persistent_yaml_reaches_paired_tail_reset(problem_index, monkeypatch):
    import importlib
    from pathlib import Path
    from config_harness import solutions_from_config, emit_kernels_from_config

    # These kernels tail-fold; a persistent kernel that cannot fold keeps the tail loop and its paired reset.
    monkeypatch.setattr(importlib.import_module("tensilelite.SolutionStructs.Solution"), "tailFoldable",
                        lambda state: False)
    # derive in this process: pool workers would not see the patch
    monkeypatch.setattr(importlib.import_module("tensilelite.Common.Parallel"), "CPUThreadCount", lambda enable=True: 1)

    config = (Path(__file__).resolve().parents[1] / "common" / "streamk" /
              "gfx1250" / "core" / "paired_lds_tail.yaml")
    # The shadow-init problem forks over interleave modes 1 and 2 as well.
    modes = (1, 2) if problem_index == 3 else (2,)
    forks = 4 * len(modes)
    solutions = solutions_from_config(config, arch="gfx1250", problem_index=problem_index,
                                     expected_fork_count=forks)
    # A supported YAML fork must not disappear or silently use the old layout.
    assert len(solutions) == forks
    assert sorted((s["TileProcessingStrategy"], s["PrefetchGlobalRead"], s["LDSSegmentInterleave"])
                  for s in solutions) == sorted(
        (strategy, pgr, mode) for strategy in ("StreamK", "DataParallel") for pgr in (1, 2) for mode in modes)
    for sol in solutions:
        assert sol["_WaveTileContiguousB"] is (sol["LDSSegmentInterleave"] == 2)
        assert sol["LDSSegInterleaveOffsets"]["pairedBuffers"] is True
        assert sol["PrefetchAcrossPersistent"] == 0
        assert sol["ForceDisableShadowInit"] is (problem_index != 3)
        # MX scales require block-aligned K, but must still retain a K tail.
        assert sol["AssertSummationElementMultiple"] == (32 if problem_index >= 2 else 1)
        assert sol["AssertSummationElementMultiple"] < sol["DepthU"]

    emitted = emit_kernels_from_config(config, arch="gfx1250", limit=None, canonical=False,
                                       problem_index=problem_index, expected_fork_count=forks)
    assert len(emitted) == forks
    # Known gap: with shadow init on and the tail loop kept, as here, the four StreamK forks
    # run out of SGPRs (110 of 106; the unpaired mode-1 layout overflows too, at 109) and
    # stop in code generation. Tail-folded, as the configuration runs, they fit at 106.
    overflowed = [name for name, _, error in emitted if error]
    assert len(overflowed) == (4 if problem_index == 3 else 0), overflowed
    for name, source, error in emitted:
        if error:
            continue
        instructions = [line.split("//", 1)[0].replace(",", " ").split()
                        for line in source.splitlines()]
        instructions = [inst for inst in instructions if inst]
        resets = [(instructions[i - 1], inst) for i, inst in enumerate(instructions)
                  if i and inst[0] == "s_min_u32" and inst[1].startswith("s[sgprtdm")]
        assert resets, name
        for swap, reset in resets:
            opcode, tmp, descriptor, mask = swap
            assert opcode == "s_xor_b32", swap
            assert reset[1:] == [descriptor, descriptor, tmp], reset
            is_scale = descriptor.startswith("s[sgprtdmMXS")
            expected_mask = "PairedTDMScaleSwap" if is_scale else "PairedTDMSwap"
            assert mask == f"s[sgpr{expected_mask}]", swap
        if problem_index >= 2:
            assert any(reset[1].startswith("s[sgprtdmMXS") for _, reset in resets), name


_PAIRED_PAP_YAML = ("common", "streamk", "gfx1250", "core", "paired_lds_pap.yaml")
_MX_TCS = ("A", "B", "MXSA", "MXSB")


def _instructions(source):
    """(operands, comment) per instruction line, operands split on commas and spaces."""
    out = []
    for line in source.splitlines():
        code, _, comment = line.partition("//")
        if code.split():
            out.append((code.replace(",", " ").split(), comment))
    return out


def _paired_strides(config, **kwargs):
    from config_harness import solutions_from_config

    solutions = solutions_from_config(config, arch="gfx1250", **kwargs)
    offsets = [s["LDSSegInterleaveOffsets"] for s in solutions]
    assert offsets and all(o["pairedBuffers"] for o in offsets)
    mx = all(s["ProblemType"]["MXBlockA"] and s["ProblemType"]["MXBlockB"] for s in solutions)
    strides = {tc: {str(o["bufferStride" + tc]) for o in offsets} for tc in (_MX_TCS if mx else "AB")}
    assert all(len(s) == 1 for s in strides.values()), strides
    return {tc: s.pop() for tc, s in strides.items()}


@pytest.mark.parametrize("problem_index", [0, 1, 2], ids=["bf16", "fp8-shared-B", "mxfp8"])
def test_pap_yaml_pairs_every_fork(problem_index):
    """Every fork of every problem in paired_lds_pap.yaml pairs its buffers under PAP."""
    from pathlib import Path
    from config_harness import solutions_from_config

    config = Path(__file__).resolve().parents[1].joinpath(*_PAIRED_PAP_YAML)
    solutions = solutions_from_config(config, arch="gfx1250", problem_index=problem_index,
                                      expected_fork_count=4)
    assert {(s["TileProcessingStrategy"], s["PrefetchGlobalRead"]) for s in solutions} == {
        (strategy, pgr) for strategy in ("StreamK", "DataParallel") for pgr in (1, 2)
    }
    assert all(s["PrefetchAcrossPersistent"] == 1 for s in solutions)
    strides = _paired_strides(config, problem_index=problem_index, expected_fork_count=4)
    assert set(strides) == (set(_MX_TCS) if problem_index == 2 else set("AB")), strides


def test_pap_yaml_moves_primed_tiles_with_the_paired_swap():
    from pathlib import Path
    from config_harness import emit_kernels_from_config

    config = Path(__file__).resolve().parents[1].joinpath(*_PAIRED_PAP_YAML)
    strides = _paired_strides(config, problem_index=2, expected_fork_count=4)
    emitted = emit_kernels_from_config(config, arch="gfx1250", limit=None, canonical=False,
                                       problem_index=2, expected_fork_count=4)
    assert len(emitted) == 4
    for name, source, error in emitted:
        assert error == 0, name
        lines = [inst for inst, _ in _instructions(source)]
        # The PAP bank is recorded from the descriptor's paired swap, not a block offset.
        saves = [i for i, inst in enumerate(lines) if inst[0] == "s_xor_b32"
                 and inst[2:] == ["s[sgprtdmAGroup0+1]", "s[sgprPairedTDMSwap]"]]
        assert any(["s_cmp_lt_u32", lines[i][1], "s[sgprtdmAGroup0+1]"] in lines[i + 1:] for i in saves), name
        # A primed tile moves each descriptor set with its own mask and each local read by its buffer stride.
        restore = lines.index(["s_cbranch_scc1", "label_SkipPapBankRestore"])
        restore = lines[restore + 1:lines.index(["label_SkipPapBankRestore:"], restore)]
        assert ["s_xor_b32", "s[sgprtdmAGroup0+1]", "s[sgprtdmAGroup0+1]", "s[sgprPairedTDMSwap]"] in restore, name
        assert ["s_xor_b32", "s[sgprtdmMXSAGroup0+1]", "s[sgprtdmMXSAGroup0+1]",
                "s[sgprPairedTDMScaleSwap]"] in restore, name
        for tc in _MX_TCS:
            lra = "v[vgprLocalReadAddr%s]" % tc
            assert ["v_add_nc_u32", lra, lra, strides[tc]] in restore, (name, tc)
        assert not [inst for inst in lines if inst[0] == "s_add_u32" and inst[1].startswith("s[sgprtdm")
                    and inst[1].endswith("Group0+1]")], name


@pytest.mark.parametrize("strategy", ["DataParallel", "StreamK"])
def test_pap_yaml_tail_writes_and_reads_opposite_pap_by_the_paired_swap(monkeypatch, tmp_path, strategy):
    """A PAP kernel that cannot tail-fold keeps the tail loop. Its TDM writes move to the paired buffer
    opposite PAP through each set's own swap mask, and its local reads by each tensor's buffer stride.
    The YAML kernels fold, so folding is turned off here to reach the tail, on each strategy's fork."""
    import importlib
    from pathlib import Path
    from config_harness import emit_kernels_from_config

    monkeypatch.setattr(importlib.import_module("tensilelite.SolutionStructs.Solution"), "tailFoldable",
                        lambda state: False)
    # derive in this process: pool workers would not see the patch
    monkeypatch.setattr(importlib.import_module("tensilelite.Common.Parallel"), "CPUThreadCount", lambda enable=True: 1)
    source = Path(__file__).resolve().parents[1].joinpath(*_PAIRED_PAP_YAML).read_text()
    fork = "    - TileProcessingStrategy: [StreamK, DataParallel]\n"
    assert fork in source
    config = tmp_path / "paired_lds_pap_one_strategy.yaml"
    config.write_text(source.replace(fork, "    - TileProcessingStrategy: [%s]\n" % strategy))
    strides = _paired_strides(config, problem_index=2, limit_solutions=1)
    (name, source, error), = emit_kernels_from_config(config, arch="gfx1250", limit=1, canonical=False,
                                                      problem_index=2)
    assert error == 0, name
    insts = _instructions(source)
    lines = [inst for inst, _ in insts]
    assert ["label_TailLoopBeginL:"] in lines, "the kernel folded its tail"
    tagged = lambda text: [i for i, (_, comment) in enumerate(insts) if text in comment]
    writer = lambda reg, end: next(lines[i] for i in range(end - 1, -1, -1) if lines[i][1:2] == [reg])

    # paired layouts select an all-ones bank mask
    selects = tagged("tail uses opposite physical LDS bank")
    assert selects and all(lines[i][0] == "s_cselect_b32" and lines[i][2] == "-1" for i in selects), name
    moved = set()
    for i in tagged("set TDM tail write buffer opposite PAP"):
        op, descriptor, src, swap = lines[i]
        tc = re.fullmatch(r"s\[sgprtdm(\w+)Group0\+1\]", descriptor).group(1)
        mask = "s[sgprPairedTDMScaleSwap]" if tc.startswith("MXS") else "s[sgprPairedTDMSwap]"
        assert (op, src) == ("s_xor_b32", descriptor), lines[i]
        assert writer(swap, i)[:3] == ["s_and_b32", swap, mask], (tc, writer(swap, i))
        moved.add(tc)
    assert moved == set(_MX_TCS), moved
    for tc in _MX_TCS:
        lra = "v[vgprLocalReadAddr%s]" % tc
        shifts = [i for i in tagged("shift tail LocalReadAddr%s to TDM write bank" % tc) if lines[i][1] == lra]
        assert shifts, tc
        for i in shifts:
            assert writer(lines[i][3], i)[0::3] == ["s_and_b32", strides[tc]], (tc, writer(lines[i][3], i))


@pytest.mark.parametrize("pgr", [1, 2])
@pytest.mark.parametrize("fold_tail", [False, True], ids=["tail-loop", "tail-folded"])
@pytest.mark.parametrize("strategy", ["StreamK", "DataParallel"])
def test_persistent_mx_shadow_init_paired_swap_state(derive, assembler, monkeypatch, strategy, fold_tail, pgr):
    import importlib
    import re
    from codegen_harness import emit_one_kernel
    from config_harness import assert_assembles
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.create_library.run import generateKernelObjectsFromSolutions

    if not fold_tail:
        # A persistent kernel that cannot fold its tail keeps the tail loop and the paired reset.
        monkeypatch.setattr(importlib.import_module("tensilelite.SolutionStructs.Solution"),
                            "tailFoldable", lambda state: False)
    sol, out = _derive_shipped_streamk(derive, 1, ForceDisableShadowInit=False, PrefetchGlobalRead=pgr,
                                       StreamKForceDPOnly=int(strategy == "DataParallel"))
    assert sol["Valid"], out
    assert sol["TileProcessingStrategy"] == strategy
    assert sol["LDSSegInterleaveOffsets"]["pairedBuffers"] is True
    assert bool(sol["NoTailLoop"]) is fold_tail

    kernel, = generateKernelObjectsFromSolutions([sol])
    writer = KernelWriterAssembly(assembler, DebugConfig())
    name, source, error = emit_one_kernel(writer, kernel, canonical=False)
    # StreamK with the tail loop kept is the tightest of the four: 106 of 106 SGPRs, with the
    # masks defined after the WaveIdx release and removeStagger on two temporaries.
    assert error == 0, name
    assert writer.sgprPool.size() <= writer.states.regCaps["MaxSgpr"]
    assert_assembles(source, name)

    lines = source.splitlines()
    tile_start = next(i for i, line in enumerate(lines) if line.startswith("label_PersistentLoopStart:"))
    instructions = [(i, line.split("//", 1)[0].replace(",", " ").split()) for i, line in enumerate(lines)]
    instructions = [(i, inst) for i, inst in instructions if inst and not inst[0].startswith(".")]
    for mask, descriptor in (("s[sgprPairedTDMSwap]", "s[sgprtdm"), ("s[sgprPairedTDMScaleSwap]", "s[sgprtdmMXS")):
        uses = [(i, inst) for i, inst in instructions if mask in inst]
        assert uses, mask
        # Nothing carries a mask into the tile loop: every tile computes it before any swap reads it.
        first, inst = uses[0]
        assert first > tile_start, (mask, lines[first])
        assert inst[0] == "s_add_u32" and inst[1] == mask and mask not in inst[2:], lines[first]
        assert uses[1][1][:3] == ["s_xor_b32", mask, mask], lines[uses[1][0]]
        writes = [i for i, inst in uses if inst[1] == mask]
        reads = [(i, inst) for i, inst in uses if mask in inst[2:] and inst[1] != mask]
        assert reads and min(i for i, _ in reads) > max(writes), mask
        # A reader is either an in-loop swap of its own descriptor set or the tail reset's probe.
        for i, inst in reads:
            assert inst[0] == "s_xor_b32" and inst[3] == mask, lines[i]
            swapsInPlace = inst[1] == inst[2] and inst[1].startswith(descriptor)
            assert swapsInPlace or inst[2].startswith(descriptor), lines[i]
    # The tail reset takes the lower of a descriptor's two paired addresses, which is ping
    # whichever phase the main loop ended in.
    resets = [(instructions[k - 1][1], inst) for k, (_, inst) in enumerate(instructions)
              if k and inst[0] == "s_min_u32" and inst[1].startswith("s[sgprtdm")]
    if fold_tail:
        assert not resets
    else:
        assert any(reset[1].startswith("s[sgprtdmMXS") for _, reset in resets), name
        assert any(not reset[1].startswith("s[sgprtdmMXS") for _, reset in resets), name
        for probe, reset in resets:
            opcode, tmp, descriptor, mask = probe
            assert opcode == "s_xor_b32"
            assert reset[1:] == [descriptor, descriptor, tmp], reset
            scale = descriptor.startswith("s[sgprtdmMXS")
            assert mask == ("s[sgprPairedTDMScaleSwap]" if scale else "s[sgprPairedTDMSwap]"), probe
    assert re.search(r"^label_PersistentLoopStart:", source, re.M)


@pytest.mark.parametrize("wave_tile,width", [(7, 1), (6, 1), (6, 2)])
@pytest.mark.parametrize("source_swap", [False, True])
@pytest.mark.parametrize("width_b", [2, 4, 8])
def test_contiguous_a_waves_preserve_data_writer_and_choose_native_stores(derive, wave_tile, width, source_swap, width_b):
    overrides = dict(mi=[16, 16, 128, 1, 1, wave_tile, 8, 2, 2],
                     VectorWidthA=width, VectorWidthB=width_b, HalfPLR=0,
                     SourceSwap=source_swap, StoreVectorWidth=-1,
                     StoreRemapVectorWidth=0, LDSTrInst=False,
                     LdsPadA=16, LdsPadB=16,
                     LdsBlockSizePerPadA=256 * width, LdsBlockSizePerPadB=256 * width_b,
                     ProblemType={"MXBlockA": 32, "MXBlockB": 32})
    baseline, out = derive(0, **overrides)
    assert baseline["Valid"], out
    assert baseline["StoreVectorWidth"] == (width if source_swap else 8 * width)
    assert baseline["VectorWidthMXSA"] == width
    interleaved, out = derive(1, **overrides)
    assert interleaved["Valid"], out
    assert interleaved["_WaveTileContiguousA"]
    assert baseline["VectorWidthA"] == interleaved["VectorWidthA"] == width
    assert interleaved["VectorWidthMXSA"] == width
    assert interleaved["VectorWidthB"] == baseline["VectorWidthB"] == width_b
    assert interleaved["VectorWidthMXSB"] == baseline["VectorWidthMXSB"]
    assert interleaved["StoreVectorWidth"] == (width if source_swap else 8 * width)
    offsets = interleaved["LDSSegInterleaveOffsets"]
    assert offsets["pairedBuffers"]
    assert bool(offsets.get("mxsSplitA")) is (wave_tile == 6)
    assert offsets["pairedUsedBytes"] <= interleaved["LdsNumBytes"]
    for phase in (0, 1):
        starts = [offsets["ldsBaseA"] + component * offsets["writeStrideBytes"]
                  + phase * offsets["bufferStrideA"] for component in (0, 1)]
        size = offsets["bufferStrideA"]
        segments = [set(range(start // 65536, (start + size - 1) // 65536 + 1))
                    for start in starts]
        assert segments[0].isdisjoint(segments[1])


@pytest.mark.parametrize("tile,half_row_bytes,split", [
    (5, 320, False), (6, 384, True), (7, 448, False), (8, 512, True), (10, 640, True),
])
@pytest.mark.parametrize("source_swap", [False, True])
@pytest.mark.parametrize("dtype,depth_u", [("F8", 256), ("F4", 512)])
def test_mxsa_split_preserves_128_byte_m_boundary(
        derive, monkeypatch, tile, half_row_bytes, split, source_swap, dtype, depth_u):
    import tensilelite.SolutionStructs.segment_interleave as layout

    params = dict(mi=[16, 16, 128, 1, 1, tile, 2, 2, 2],
                  SourceSwap=source_swap, VectorWidthA=1, VectorWidthB=1,
                  HalfPLR=0, DepthU=depth_u,
                  LDSSegmentBRotate=1, TDMIterateMode=0,
                  ProblemType={"DataType": dtype, "DestDataType": "S",
                               "MXBlockA": 32, "MXBlockB": 32})
    sol, out = derive(1, **params)
    assert sol["Valid"], out
    assert sol["_WaveTileContiguousA"] and sol["LDSSegmentInterleave"] == 1
    assert sol["LDSSegmentBRotate"] == 1
    offsets = sol["LDSSegInterleaveOffsets"]
    assert bool(offsets.get("mxsSplitA")) is split
    assert sol["MacroTile0"] // 2 * 4 == half_row_bytes
    if split:
        _check_split_mxsa_addresses(sol)
        for component in (0, 1):
            for phase in (0, 1):
                base = (offsets["ldsBaseMXSA"] + component * offsets["mxsaStrideBytes"]
                        + phase * offsets["bufferStrideMXSA"])
                assert base % 128 == 0
    else:
        # Fall back to the full existing layout, including A/B and both buffers.
        monkeypatch.setattr(layout, "_mxsa_half_layout", lambda *args, **kwargs: None)
        ordinary, out = derive(1, **params)
        assert ordinary["Valid"], out
        assert _lds_configuration(sol) == _lds_configuration(ordinary)


@pytest.mark.parametrize("tile,width,half_plr", [(6, -1, 1), (6, 1, 1), (6, 2, 1),
                                               (7, -1, 2), (7, 1, 2)])
@pytest.mark.parametrize("source_swap", [False, True])
@pytest.mark.parametrize("dtype,mx,depth_u,pad", [("F8", 0, 256, 16),
                                               ("F8", 32, 256, 16),
                                               ("F4", 32, 512, 32),
                                               ("F4", 32, 256, 32)])
def test_contiguous_a_auto_padding_matches_row_padded_writer(
        derive, tile, width, half_plr, source_swap, dtype, mx, depth_u, pad):
    overrides = dict(mi=[16, 16, 128, 1, 1, tile, 8, 2, 2],
                     SourceSwap=source_swap, VectorWidthA=width, VectorWidthB=4,
                     HalfPLR=half_plr, DepthU=depth_u,
                     LDSSegmentBRotate=1, TDMIterateMode=0,
                     ProblemType={"DataType": dtype, "DestDataType": "S",
                                  "MXBlockA": mx, "MXBlockB": mx,
                                  "DataTypeMXSA": "E8", "DataTypeMXSB": "E8"})
    automatic, out = derive(1, **overrides)
    assert automatic["Valid"], out
    expected_width = (2 if tile == 6 else 1) if width == -1 else width
    row_bytes = depth_u // 2 if dtype == "F4" else depth_u
    rows_per_pad = expected_width
    block_a = max(256, row_bytes * rows_per_pad)
    block_b = row_bytes * 4
    explicit, out = derive(1, LdsPadA=pad, LdsPadB=pad,
                           LdsBlockSizePerPadA=block_a, LdsBlockSizePerPadB=block_b,
                           **overrides)
    assert explicit["Valid"], out
    # Vectorized lanes keep a row pair together before the next padding gap.
    assert automatic["LdsBlockSizePerPadA"] == block_a
    assert automatic["LdsBlockSizePerPadB"] == block_b
    assert automatic["LdsPadA"] == automatic["LdsPadB"] == pad
    assert automatic["VectorWidthA"] == expected_width
    if mx:
        assert automatic["VectorWidthMXSA"] == expected_width
        assert automatic["LdsPadMXSA"] == automatic["LdsBlockSizePerPadMXSA"] == 0
    assert _lds_configuration(automatic) == _lds_configuration(explicit)


@pytest.mark.parametrize("width", [1, 2])
def test_original_a_auto_padding_keeps_vector_width_stride(derive, width):
    sol, out = derive(0, mi=[16, 16, 128, 1, 1, 6, 8, 2, 2],
                      VectorWidthA=width, VectorWidthB=4,
                      TDMIterateMode=0, ProblemType={"MXBlockA": 0, "MXBlockB": 0})
    assert sol["Valid"], out
    assert sol["LdsBlockSizePerPadA"] == 256 * width
    assert sol["LdsBlockSizePerPadB"] == 1024


@pytest.mark.parametrize("iterate_mode", [-1, 0, 1, 2, 3])
@pytest.mark.parametrize("tile,width,half_plr", [(6, -1, 1), (6, 1, 1), (6, 2, 1), (7, -1, 2)])
@pytest.mark.parametrize("source_swap", [False, True])
def test_contiguous_a_preserves_explicit_iterate(derive, iterate_mode, tile, width, half_plr, source_swap):
    params = dict(mi=[16, 16, 128, 1, 1, tile, 8, 2, 2],
                  VectorWidthA=width, VectorWidthB=4, HalfPLR=half_plr,
                  SourceSwap=source_swap,
                  LDSSegmentBRotate=1, ProblemType={"MXBlockA": 32, "MXBlockB": 32})
    expected_mode = 0 if iterate_mode == -1 else iterate_mode
    if expected_mode & 1:
        params.update(LdsBlockSizePerPadA=2048, LdsPadA=16)
    if expected_mode & 2:
        params.update(LdsBlockSizePerPadB=2048, LdsPadB=16)
    sol, out = derive(1, TDMIterateMode=iterate_mode, **params)
    assert sol["Valid"], out
    assert sol["TDMIterateMode"] == expected_mode
    assert bool(sol.get("_TDMIterateModeA", False)) == bool(expected_mode & 1)
    assert bool(sol.get("_TDMIterateModeB", False)) == bool(expected_mode & 2)
    expected_width = (2 if tile == 6 else 1) if width == -1 else width
    assert sol["VectorWidthA"] == sol["VectorWidthMXSA"] == expected_width
    assert sol["LdsBlockSizePerPadA"] == (2048 if expected_mode & 1 else 256 * expected_width)
    reference, out = derive(1, TDMIterateMode=expected_mode, **params)
    assert reference["Valid"], out
    assert _lds_configuration(sol) == _lds_configuration(reference)
    assert getSolutionNameFull(sol, False) == getSolutionNameFull(reference, False)


@pytest.mark.parametrize("iterate_mode", [-1, 0, 1])
def test_equal_auto_width_preserves_original_iterate_and_width_fallback(derive, iterate_mode):
    # Interleave off always keeps the ordinary VW/iterate policy, even if
    # fresh solution input contains stale WTCA metadata.
    params = dict(mi=[16, 16, 128, 1, 1, 2, 2, 2, 2],
                  VectorWidthA=-1, VectorWidthB=1, DepthU=1024, HalfPLR=0,
                  SourceSwap=False, TDMIterateMode=iterate_mode,
                  ProblemType={"MXBlockA": 32, "MXBlockB": 32})
    original, out = derive(0, _WaveTileContiguousA=False, **params)
    assert original["Valid"], out
    enabled, out = derive(0, **params)
    assert enabled["Valid"], out
    assert enabled["_WaveTileContiguousA"] is False
    assert enabled["VectorWidthA"] == (1 if iterate_mode == 0 else 2)
    assert enabled._state == original._state
    assert getSolutionNameFull(enabled, False) == getSolutionNameFull(original, False)


@pytest.mark.parametrize("tile,width", [(4, 4), (8, 8), (4, -1), (8, -1)])
@pytest.mark.parametrize("source_swap", [False, True])
@pytest.mark.parametrize("dtype,mx,depth_u", [("F8", 0, 256), ("F8", 32, 256), ("F4", 32, 512)])
def test_equal_wave_tile_width_uses_original_solution(derive, tile, width, source_swap, dtype, mx, depth_u):
    params = dict(mi=[16, 16, 128, 1, 1, tile, 8, 2, 2],
                  VectorWidthA=width, VectorWidthB=4, DepthU=depth_u, HalfPLR=2,
                  SourceSwap=source_swap, TDMIterateMode=-1, LDSSegmentBRotate=1,
                  ProblemType={"DataType": dtype, "DestDataType": "S",
                               "MXBlockA": mx, "MXBlockB": mx,
                               "DataTypeMXSA": "E8", "DataTypeMXSB": "E8"})
    original, out = derive(1, _WaveTileContiguousA=False, **params)
    assert original["Valid"], out
    enabled, out = derive(1, **params)
    assert enabled["Valid"], out
    assert enabled["VectorWidthA"] == tile
    assert enabled["_WaveTileContiguousA"] is False
    # Covers padding, scale grouping, TDM, store width, LDS placement and naming.
    assert enabled._state == original._state
    assert getSolutionNameFull(enabled, False) == getSolutionNameFull(original, False)


@pytest.mark.parametrize("source_swap,mx", [(False, 0), (True, 32)])
def test_equal_auto_width_emits_original_assembly(derive, assembler, source_swap, mx):
    import re
    from codegen_harness import emit_one_kernel
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.create_library.run import generateKernelObjectsFromSolutions

    sources = []
    for enabled in (False, True):
        sol, out = derive(0, mi=[16, 16, 128, 1, 1, 2, 2, 2, 2],
                          VectorWidthA=-1, VectorWidthB=1, HalfPLR=0,
                          SourceSwap=source_swap, _WaveTileContiguousA=enabled,
                          ProblemType={"MXBlockA": mx, "MXBlockB": mx})
        assert sol["Valid"], out
        kernel, = generateKernelObjectsFromSolutions([sol])
        name, source, error = emit_one_kernel(KernelWriterAssembly(assembler, DebugConfig()),
                                             kernel, canonical=False)
        assert error == 0, name
        labels = {}
        sources.append(re.sub(r"label_skipCBPreSignal(?:_LCL)?_[A-Za-z0-9]{16}\b",
                              lambda match: labels.setdefault(match[0], f"label_cluster_{len(labels)}"),
                              source))
    assert sources[0] == sources[1]


@pytest.mark.parametrize("tile,width", [(6, -1), (6, 2), (6, 3), (7, -1),
                                      (8, 4), (12, 6), (16, 8)])
@pytest.mark.parametrize("source_swap", [False, True])
@pytest.mark.parametrize("dtype,mx,depth_u", [("F8", 0, 128), ("F8", 32, 128), ("F4", 32, 256)])
def test_contiguous_a_widths_follow_padding_constraints(derive, tile, width, source_swap, dtype, mx, depth_u):
    # Smaller B/DepthU keep the wider inputs inside the LDS budget.
    params = dict(mi=[16, 16, 128, 1, 1, tile, 2, 2, 2],
                  VectorWidthB=1, HalfPLR=0, DepthU=depth_u,
                  SourceSwap=source_swap,
                  ProblemType={"DataType": dtype, "DestDataType": "S",
                               "MXBlockA": mx, "MXBlockB": mx})
    sol, out = derive(1, VectorWidthA=width, **params)
    expected_width = (2 if tile == 6 else 1) if width == -1 else width
    assert sol["VectorWidthA"] == expected_width
    if expected_width in (3, 6):
        assert not sol["Valid"]
        assert sol["_WaveTileContiguousA"] is True
        assert f"VectorWidthA {expected_width} is not a power of two" in out
        return
    read_width = expected_width
    block = ((128 * read_width + 255) // 256) * 256
    assert sol["LdsBlockSizePerPadA"] == block
    assert sol["Valid"], out
    assert sol["_WaveTileContiguousA"] is True
    assert sol["StoreVectorWidth"] == (read_width if source_swap else 8)
    assert not sol.get("_TDMIterateModeA", False)
    if mx:
        assert sol["VectorWidthMXSA"] == expected_width
        assert (sol["LdsPadMXSA"], sol["LdsBlockSizePerPadMXSA"]) == (
            (16, 256) if expected_width == 8 else (0, 0))
    # VectorWidthA affects auto padding. Compare physical placement with
    # scalar reads of the same explicit writer layout, not a different pad.
    reference, out = derive(1, VectorWidthA=1, LdsPadA=sol["LdsPadA"],
                            LdsBlockSizePerPadA=sol["LdsBlockSizePerPadA"], **params)
    assert reference["Valid"], out
    # Physical placement stays contiguous while the requested grouping remains
    # in the solution and its name.
    comparison = sol
    if sol["LdsPadMXSA"]:
        # Scalar scale reads cannot use the wider row group's MX padding.
        # Compare placement with both scale layouts explicitly unpadded.
        comparison, out = derive(1, VectorWidthA=width, LdsPadMXSA=0,
                                 LdsBlockSizePerPadMXSA=0, **params)
        assert comparison["Valid"], out
    assert _lds_configuration(comparison) == _lds_configuration(reference)
    assert (getSolutionNameFull(sol, False) == getSolutionNameFull(reference, False)) == (expected_width == 1)



@pytest.mark.parametrize("dtype,matrix_k,base_depth,mx", [
    ("H", 32, 256, 0), ("F8", 128, 512, 0), ("F8", 128, 512, 32),
])
@pytest.mark.parametrize("depth_factor", [1, 2])
@pytest.mark.parametrize("explicit_padding", [False, True])
def test_contiguous_a_large_depth_rejects_single_buffer(
        derive, dtype, matrix_k, base_depth, mx, depth_factor, explicit_padding):
    params = dict(mi=[16, 16, matrix_k, 1, 1, 4, 1, 2, 2],
                  SourceSwap=True, VectorWidthA=2, VectorWidthB=1,
                  DepthU=base_depth * depth_factor, HalfPLR=0,
                  PrefetchGlobalRead=1,
                  PrefetchLocalRead=0, ScheduleIterAlg=3,
                  TDMIterateMode=0, NumElementsPerBatchStore=16,
                  ProblemType={"DataType": dtype, "DestDataType": "S",
                               "MXBlockA": mx, "MXBlockB": mx})
    params["1LDSBuffer"] = 1
    if explicit_padding:
        params.update(LdsPadA=8 if dtype == "H" else 16, LdsBlockSizePerPadA=1024)
    sol, out = derive(1, **params)
    assert not sol["Valid"]
    assert "1LDSBuffer" in out



@pytest.mark.parametrize("tile,width", [(6, 1), (6, 2), (8, 4), (16, 8)])
@pytest.mark.parametrize("block", [64, 128, 256])
def test_contiguous_a_scale_padding_checks_effective_scale_groups(derive, tile, width, block):
    params = dict(mi=[16, 16, 128, 1, 1, tile, 2, 2, 2],
                  VectorWidthA=width, VectorWidthB=1, HalfPLR=0, DepthU=128,
                  # Isolate MX padding from A's automatic pad_interval constraints.
                  LdsPadA=0, LdsBlockSizePerPadA=0,
                  ProblemType={"MXBlockA": 32, "MXBlockB": 32})
    automatic, out = derive(1, **params)
    assert automatic["Valid"], out
    assert automatic["VectorWidthA"] == automatic["VectorWidthMXSA"] == width
    assert (automatic["LdsPadMXSA"], automatic["LdsBlockSizePerPadMXSA"]) == (
        (16, 256) if width == 8 else (0, 0))
    padded, out = derive(1, LdsPadMXSA=16, LdsBlockSizePerPadMXSA=block, **params)
    if width in (4, 8) and block == 256:
        # At VectorWidthA=4 or 8, the scale row group aligns with the 256-byte
        # padding boundary used by both the descriptor and reader.
        assert padded["Valid"], out
        assert padded["LdsPadMXSA"] == 16
        assert padded["LdsBlockSizePerPadMXSA"] == 256
        return
    assert not padded["Valid"]
    if block == 256:
        # This row group does not preserve the 256-byte padding phase.
        assert "_WaveTileContiguousA" in out and "padding phase" in out
    else:
        assert "is not a pair the MX scale layout offers" in out


@pytest.mark.parametrize("source_swap", [False, True])
@pytest.mark.parametrize("dtype,matrix_k,depth", [("H", 32, 256), ("F8", 128, 512)])
@pytest.mark.parametrize("padding,block,mode,expected_mode", [
    (-1, -1, -1, 1),    # Auto uses DU * bytes * VWA, beyond pad_interval.
    (16, 2048, 1, 1),   # Explicit A iterate retains the requested block.
    (0, 2048, -1, 0),   # A zero pad disables even an explicit large block.
    (0, -1, -1, 0),     # No pad must work without an explicit block/mask fixup.
    (0, 2048, 2, 2),    # No A padding with independently requested B iterate.
    (16, 512, -1, 0),   # This block supports VectorWidthA=4 without iterate.
    (-1, -1, 0, None),  # Reject an unencodable block instead of changing the row layout.
])
def test_contiguous_a_vector_width_resolves_padding_and_iterate(
        derive, assembler, source_swap, dtype, matrix_k, depth, padding, block, mode, expected_mode):
    from codegen_harness import emit_one_kernel
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.create_library.run import generateKernelObjectsFromSolutions

    params = dict(mi=[16, 16, matrix_k, 1, 1, 8, 1, 2, 2],
                  SourceSwap=source_swap, VectorWidthA=4, VectorWidthB=1, DepthU=depth,
                  HalfPLR=1, NumElementsPerBatchStore=16,
                  TDMIterateMode=mode, LdsPadA=padding, LdsBlockSizePerPadA=block,
                  ProblemType={"DataType": dtype, "DestDataType": "S",
                               "MXBlockA": 0, "MXBlockB": 0})
    if mode & 2 and mode != -1:
        params.update(LdsPadB=16, LdsBlockSizePerPadB=2048)
    sol, out = derive(1, **params)
    if expected_mode is None:
        assert not sol["Valid"]
        assert "LdsBlockSizePerPadA=2048" in out and "pad_interval" in out
        return
    assert sol["Valid"], out
    assert sol["1LDSBuffer"] == 0
    assert sol["StoreVectorWidth"] == (4 if source_swap else 8)
    assert sol["TDMIterateMode"] == expected_mode
    assert bool(sol.get("_TDMIterateModeA")) == bool(expected_mode & 1)
    assert bool(sol.get("_TDMIterateModeB")) == bool(expected_mode & 2)
    assert sol["LdsBlockSizePerPadA"] == (0 if padding == 0 else (block if block != -1 else 2048))
    kernel, = generateKernelObjectsFromSolutions([sol])
    assert sol["_WaveTileContiguousA"] and kernel["_WaveTileContiguousA"]
    name, source, error = emit_one_kernel(KernelWriterAssembly(assembler, DebugConfig()),
                                          kernel, canonical=False)
    assert error == 0, name
    assert "v_wmma" in source



@pytest.mark.parametrize("width", [2, 4])
def test_contiguous_a_explicit_iterate_block_can_exceed_row_group(derive, width):
    sol, out = derive(1, mi=[16, 16, 32, 1, 1, 8, 1, 2, 2],
                      SourceSwap=True, VectorWidthA=width, VectorWidthB=1, DepthU=128,
                      HalfPLR=1, TDMIterateMode=-1,
                      LdsPadA=16, LdsBlockSizePerPadA=2048,
                      ProblemType={"DataType": "H", "DestDataType": "S",
                                   "MXBlockA": 0, "MXBlockB": 0})
    assert sol["Valid"], out
    assert sol["TDMIterateMode"] == 1
    assert sol["LdsBlockSizePerPadA"] == 2048
    assert sol["StoreVectorWidth"] == width



@pytest.mark.parametrize("contiguous_a", [False, True])
@pytest.mark.parametrize("mode", [1, 2, 3])
@pytest.mark.parametrize("block", [512, 1024])
def test_contiguous_a_explicit_iterate_rejects_small_blocks(derive, contiguous_a, mode, block):
    operand = "B" if mode == 2 else "A"
    sol, out = derive(int(contiguous_a), mi=[16, 16, 32, 1, 1, 8, 1, 2, 2],
                      SourceSwap=True, VectorWidthA=4, VectorWidthB=1, DepthU=128,
                      HalfPLR=1, TDMIterateMode=mode,
                      LdsPadA=16, LdsBlockSizePerPadA=block,
                      LdsPadB=16, LdsBlockSizePerPadB=block,
                      ProblemType={"DataType": "H", "DestDataType": "S",
                                   "MXBlockA": 0, "MXBlockB": 0})
    assert not sol["Valid"]
    assert sol["TDMIterateMode"] == mode
    assert f"TDMIterateMode set for {operand}" in out
    assert "within the 1024B pad_interval limit" in out



@pytest.mark.parametrize("block_a,width_b,expected_mode", [
    (1024, 1, 0), (2048, 1, 1), (1024, 4, 2), (2048, 4, 3),
])
def test_contiguous_a_auto_iterate_checks_operands_independently(
        derive, block_a, width_b, expected_mode):
    sol, out = derive(1, mi=[16, 16, 32, 1, 1, 4, width_b, 2, 2],
                      SourceSwap=True, VectorWidthA=2, VectorWidthB=width_b, DepthU=256,
                      HalfPLR=1, TDMIterateMode=-1,
                      LdsPadA=16, LdsBlockSizePerPadA=block_a,
                      ProblemType={"DataType": "H", "DestDataType": "S",
                                   "MXBlockA": 0, "MXBlockB": 0})
    assert sol["Valid"], out
    assert sol["TDMIterateMode"] == expected_mode
    assert bool(sol.get("_TDMIterateModeA")) == bool(expected_mode & 1)
    assert bool(sol.get("_TDMIterateModeB")) == bool(expected_mode & 2)
    assert sol["LdsBlockSizePerPadA"] == block_a
    assert sol["LdsBlockSizePerPadB"] == 512 * width_b



@pytest.mark.parametrize("interleave", [0, 1, 2])
def test_fp16_zero_lds_pad_clears_auto_iterate(derive, interleave):
    sol, out = derive(interleave, mi=[16, 16, 32, 1, 1, 4, 3, 2, 2],
                      SourceSwap=True, VectorWidthA=4, VectorWidthB=1, DepthU=256,
                      HalfPLR=1, TDMIterateMode=-1, LdsPadA=0,
                      ProblemType={"DataType": "H", "DestDataType": "H",
                                   "MXBlockA": 0, "MXBlockB": 0})
    assert sol["Valid"], out
    assert sol["_WaveTileContiguousB"] == (interleave == 2)
    assert sol["LdsPadA"] == sol["LdsBlockSizePerPadA"] == 0
    assert sol["TDMIterateMode"] == 0
    assert not sol.get("_TDMIterateModeA", False)


@pytest.mark.parametrize("wta,wtb", [(8, 1), (4, 3)])
@pytest.mark.parametrize("mode", [1, 3])
def test_explicit_iterate_rejects_no_padding(derive, mode, wta, wtb):
    sol, out = derive(1 if wta == 8 else 2, mi=[16, 16, 32, 1, 1, wta, wtb, 2, 2],
                      SourceSwap=True, VectorWidthA=4, VectorWidthB=1, DepthU=256,
                      HalfPLR=1, TDMIterateMode=mode,
                      LdsPadA=0, LdsBlockSizePerPadA=2048,
                      LdsPadB=16, LdsBlockSizePerPadB=2048 if mode & 2 else 512,
                      ProblemType={"DataType": "H", "DestDataType": "S",
                                   "MXBlockA": 0, "MXBlockB": 0})
    assert not sol["Valid"]
    assert sol["TDMIterateMode"] == mode
    assert "TDMIterateMode set for A but LdsBlockSizePerPadA=0" in out



@pytest.mark.parametrize("contiguous_a", [False, True])
@pytest.mark.parametrize("operand", ["A", "B"])
def test_tdm_rejects_per_row_padding(derive, contiguous_a, operand):
    sol, out = derive(int(contiguous_a), mi=[16, 16, 32, 1, 1, 8, 1, 2, 2],
                      SourceSwap=True, VectorWidthA=4, VectorWidthB=1, DepthU=128,
                      HalfPLR=1, TDMIterateMode=0,
                      ProblemType={"DataType": "H", "DestDataType": "S",
                                   "MXBlockA": 0, "MXBlockB": 0},
                      **{f"LdsPad{operand}": 16, f"LdsBlockSizePerPad{operand}": 0})
    assert not sol["Valid"]
    assert f"LdsPad{operand}=16 with LdsBlockSizePerPad{operand}=0 is not supported" in out



@pytest.mark.parametrize("schedule,buffer", [(4, 0), (3, 1), (2, 1)])
@pytest.mark.parametrize("width", [1, 2, 4, 8])
def test_contiguous_a_vector_width_does_not_depend_on_schedule(derive, schedule, buffer, width):
    sol, out = derive(1, mi=[16, 16, 32, 1, 1, 2 * width, 1, 2, 2],
                      SourceSwap=True, VectorWidthA=width, VectorWidthB=1,
                      DepthU=64, HalfPLR=0,
                      ScheduleIterAlg=schedule, PrefetchGlobalRead=1, PrefetchLocalRead=1,
                      ProblemType={"DataType": "H", "DestDataType": "H",
                                   "MXBlockA": 0, "MXBlockB": 0},
                      **{"1LDSBuffer": buffer})
    if buffer:
        assert not sol["Valid"]
        assert "1LDSBuffer" in out
        return
    assert sol["Valid"], out
    assert sol["_WaveTileContiguousA"]
    assert sol["StoreVectorWidth"] == width
    assert sol["TDMIterateMode"] == 0



@pytest.mark.parametrize("width", [1, 4])
def test_contiguous_a_scale_read_metadata_preserves_vgpr_interleave(derive, assembler, width):
    from codegen_harness import emit_one_kernel
    from rocisa.instruction import DSLoadB32, DSLoadB128
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.create_library.run import generateKernelObjectsFromSolutions

    sol, out = derive(1, mi=[16, 16, 128, 1, 1, 12, 4, 2, 2],
                      VectorWidthA=width, VectorWidthB=2, HalfPLR=1, DepthU=256,
                      SourceSwap=False, LDSSegmentBRotate=1,
                      NumElementsPerBatchStore=16,
                      ProblemType={"DataType": "F4", "DestDataType": "S",
                                   "MXBlockA": 32, "MXBlockB": 32})
    assert sol["Valid"], out
    kernel, = generateKernelObjectsFromSolutions([sol])
    writer = KernelWriterAssembly(assembler, DebugConfig())
    name, source, error = emit_one_kernel(writer, kernel, canonical=False)
    assert error == 0, name
    instruction = writer.tPA["MX"]["localReadInstruction"]
    assert instruction.getInst() is (DSLoadB32 if width == 1 else DSLoadB128)
    assert instruction.blockWidth == width
    assert writer.states.mxsInterleave is not None
    scale_loads = [line for line in source.splitlines()
                   if line.strip().startswith("ds_load_") and "v[vgprValuMXSA" in line]
    assert scale_loads
    assert all(line.strip().startswith(f"ds_load_b{32 * width} ") for line in scale_loads)


def _execute_scale_addresses(source, serial):
    import re

    def normalized(operand):
        operand = re.sub(r"-(?:256|512|768)\]", "]", operand)
        return re.sub(r"((?:\+\d+)+)\]",
                      lambda m: f"+{sum(map(int, m[1].split('+')[1:]))}]",
                      operand).replace("+0]", "]")

    registers = {}

    def value(operand):
        if "vgprSerial" in operand:
            return serial
        return registers[operand] if operand in registers else int(operand, 0)

    for line in source.splitlines():
        code = line.partition("//")[0].strip()
        if not code or code.startswith("/*"):
            continue
        op, *args = map(normalized, code.replace(",", " ").split())
        if op == "s_set_vgpr_msb":
            continue
        dst, *src = args
        if op == "v_add_co_u32":
            src = src[1:]
        values = [value(s) for s in src]
        if op in ("s_mov_b32", "v_mov_b32"):
            result = values[0]
        elif op == "v_cmp_eq_u32":
            # This interpreter evaluates the predicate for one lane at a time.
            result = int(values[0] == values[1])
        elif op in ("v_and_b32", "s_and_b32"):
            result = values[0] & values[1]
        elif op in ("v_xor_b32", "s_xor_b32"):
            result = values[0] ^ values[1]
        elif op == "v_lshrrev_b32":
            result = values[1] >> values[0]
        elif op == "s_lshr_b32":
            result = values[0] >> values[1]
        elif op == "v_lshlrev_b32":
            result = values[1] << values[0]
        elif op == "v_lshl_add_u32":
            result = (values[0] << values[1]) + values[2]
        elif op in ("v_add_u32", "v_add_nc_u32", "v_add_co_u32", "s_add_u32"):
            result = values[0] + values[1]
        elif op in ("v_mul_lo_u32", "s_mul_i32"):
            result = values[0] * values[1]
        elif op == "v_mad_u32_u24":
            result = (values[0] & 0xffffff) * (values[1] & 0xffffff) + values[2]
        else:
            pytest.fail(f"Unsupported scale address instruction: {line}")
        registers[dst] = result & 0xffffffff
    return registers, normalized


@pytest.mark.parametrize("width,pad,block", [
    (3, -1, -1), (6, 16, 512), (3, 0, 0), (6, 0, 0),
])
@pytest.mark.parametrize("source_swap", [False, True])
def test_contiguous_a_rejects_non_power_of_two_width_with_scalar_stores(
        derive, width, pad, block, source_swap):
    sol, out = derive(1, mi=[16, 16, 128, 1, 1, 2 * width, 1, 2, 2],
                      VectorWidthA=width, VectorWidthB=1, DepthU=128, HalfPLR=0,
                      SourceSwap=source_swap, StoreVectorWidth=1,
                      LdsPadA=pad, LdsBlockSizePerPadA=block)
    assert sol["_WaveTileContiguousA"] is True
    assert not sol["Valid"]
    assert f"VectorWidthA {width} is not a power of two" in out


@pytest.mark.parametrize("tile,width", [
    (6, 1), (6, 2), (7, 1), (8, 2), (8, 4), (16, 8),
])
@pytest.mark.parametrize("source_swap", [False, True])
# Rectangular gfx1250 WMMA is available only for FP4.
@pytest.mark.parametrize("dtype,depth_u,mx_block,rectangular", [
    ("F8", 128, 32, False), ("F4", 256, 32, False), ("F4", 256, 16, False),
    ("F4", 256, 32, True), ("F4", 256, 16, True),
])
def test_contiguous_a_scale_loads_match_wmma_rows(
        derive, assembler, monkeypatch, tile, width, source_swap, dtype, depth_u, mx_block, rectangular,
        mx_padding=False, swizzled=False):
    import re
    from codegen_harness import emit_one_kernel
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.Components.LocalRead import LocalReadMFMA
    from tensilelite.Components.LraTileAssignment import LraTileAssignmentMFMA
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.create_library.run import generateKernelObjectsFromSolutions

    init, loads = {}, []
    original_assignment = LraTileAssignmentMFMA.__call__

    def assignment(self, writer, kernel, tp):
        result = original_assignment(self, writer, kernel, tp)
        if tp["tensorChar"] == "MXSA":
            init.setdefault("assignment", str(result))
        return result

    monkeypatch.setattr(LraTileAssignmentMFMA, "__call__", assignment)
    for method in ("lraFinalOffset", "lraDeclareAddresses", "lraSwapAddressesForDTLPad"):
        original = getattr(KernelWriterAssembly, method)

        def address(self, kernel, *args, _original=original, _method=method, **kwargs):
            result = _original(self, kernel, *args, **kwargs)
            tp = next((arg for arg in args if isinstance(arg, dict) and "tensorChar" in arg), {})
            if tp.get("tensorChar") == "MXSA":
                init.setdefault(_method, str(result))
            return result

        monkeypatch.setattr(KernelWriterAssembly, method, address)
    original_read = LocalReadMFMA.localReadMX

    def local_read(self, writer, kernel, buffer_idx, iui, epsi, tp):
        result = original_read(self, writer, kernel, buffer_idx, iui, epsi, tp)
        if tp["tensorChar"] == "MXSA":
            loads.append((tp["localReadOffset"], str(result[0])))
        return result

    monkeypatch.setattr(LocalReadMFMA, "localReadMX", local_read)
    sol, out = derive(1, mi=[32 if rectangular else 16, 16, 128, 1, 1, tile, 1 if rectangular else 2, 2, 2],
                      VectorWidthA=width, VectorWidthB=1, DepthU=depth_u, HalfPLR=0,
                      SourceSwap=source_swap,
                      LDSSegmentBRotate=0 if rectangular or swizzled else 1, NumElementsPerBatchStore=16,
                      # This oracle checks MX reads independently of A padding and stores.
                      LdsPadA=0, LdsBlockSizePerPadA=0, StoreVectorWidth=1,
                      LdsPadMXSA=16 if mx_padding else -1,
                      LdsBlockSizePerPadMXSA=256 if mx_padding else -1,
                      ProblemType={"DataType": dtype, "DestDataType": "S",
                                   "SwizzleTensorA": swizzled,
                                   "MXBlockA": mx_block, "MXBlockB": mx_block,
                                   "DataTypeMXSA": "F8" if mx_block == 16 else "E8",
                                   "DataTypeMXSB": "F8" if mx_block == 16 else "E8"})
    assert sol["Valid"], out
    assert sol["VectorWidthA"] == sol["VectorWidthMXSA"] == width
    # Larger VectorWidthA values may need MX padding; the address oracle checks
    # every emitted dword against the padded writer layout.
    if width in (4, 8):
        assert (sol["LdsPadMXSA"] == 0) == (sol["LdsBlockSizePerPadMXSA"] == 0)
    else:
        assert sol["LdsPadMXSA"] == sol["LdsBlockSizePerPadMXSA"] == 0
    kernel, = generateKernelObjectsFromSolutions([sol])
    writer = KernelWriterAssembly(assembler, DebugConfig())
    name, _, error = emit_one_kernel(writer, kernel, canonical=False)
    assert error == 0, name
    assert len(init) == 4 and loads
    matrix_m = sol["MatrixInstM"]
    # Derive the expected wave ownership independently of the production helper.
    read_width = width
    scale_bytes = 128 // mx_block
    registers_per_tile = scale_bytes // 4
    paired = matrix_m == 16 and (tile // read_width) % 2 == 0
    group_registers = read_width * registers_per_tile
    read_registers = next(n for n in (6, 4, 2, 1) if group_registers % n == 0)
    count = tile // read_width // (2 if paired else 1) * group_registers // read_registers
    register_count = tile * registers_per_tile // (2 if paired else 1)
    assert writer.states.mxsa.numVgprValuPerBlock == register_count
    assert writer.states.numReadsPerIterMXSA == count
    assert writer.tPA["MX"]["localReadInstruction"].blockWidth == read_registers
    source = "\n".join(init[key] for key in (
        "assignment", "lraFinalOffset", "lraDeclareAddresses", "lraSwapAddressesForDTLPad"))
    lane_regs = [_execute_scale_addresses(source, serial)[0] for serial in range(128)]
    _, normalized = _execute_scale_addresses(source, 0)
    offsets = sol["LDSSegInterleaveOffsets"]
    split = bool(offsets.get("mxsSplitA"))
    assert split is (matrix_m * tile * scale_bytes % 128 == 0)
    buffer_stride = offsets.get("bufferStrideMXSA", sol["LdsOffsetA_Blk"])
    pad = sol["LdsPadMXSA"]
    pad_block = sol["LdsBlockSizePerPadMXSA"]

    def padded(address):
        return address + (address // pad_block) * pad if pad_block else address

    for k_offset, module in set(loads):
        assert k_offset % (tile * matrix_m * scale_bytes) == 0
        instructions = [line for line in module.splitlines() if line.startswith("ds_load_")]
        # The six-register pseudo-read expands to b128 + b64.
        assert len(instructions) == count * (2 if read_registers == 6 else 1)
        by_register = {}
        for line in instructions:
            bits, dest, addr, immediate = re.search(
                r"ds_load_b(\d+) (v\[[^]]+\]), (v\[[^]]+\]) offset:(\d+)", line).groups()
            assert int(bits) in ((128, 64) if read_registers == 6 else (32 * read_registers,))
            first = dest[2:-1].split(":")[0]
            match = re.fullmatch(r"v\[vgprValuMXSA_X\d+_I\d+(?:\+(\d+))?\]", normalized(f"v[{first}]"))
            assert match, dest
            register = int(match[1] or 0)
            for dword in range(int(bits) // 32):
                assert register + dword not in by_register
                by_register[register + dword] = normalized(addr), int(immediate) + 4 * dword
        assert set(by_register) == set(range(register_count))
        for logical_tile in range(tile):
            register, selector = writer.mxsTileSpanScaleSel(kernel, writer.tPA["MX"], logical_tile)
            expected_selector = logical_tile // read_width % 2 if paired else 0
            assert selector == expected_selector
            for wave in range(4):
                for row_in_tile in range(matrix_m):
                    regs = lane_regs[wave * 32 + row_in_tile + selector * 16]
                    row = (logical_tile // read_width * matrix_m * read_width
                           + row_in_tile * read_width + logical_tile % read_width)
                    for dword in range(registers_per_tile):
                        addr, immediate = by_register[register * registers_per_tile + dword]
                        for phase in (0, 1):
                            actual = regs[addr]
                            if phase:
                                actual ^= regs["v[vgprLocalReadSwapAddrMXSA]"]
                            actual += immediate
                            expected = offsets["ldsBaseMXSA"] + phase * buffer_stride
                            scale_row = row
                            if split:
                                expected += (wave % 2) * offsets["mxsaStrideBytes"]
                            else:
                                scale_row += (wave % 2) * tile * matrix_m
                            expected += padded(k_offset + scale_row * scale_bytes + 4 * dword)
                            # Check every dword, including both halves of an NVFP4 scale row.
                            assert list(range(actual, actual + 4)) == list(range(expected, expected + 4))


@pytest.mark.parametrize("tile,width", [(6, 4), (7, 2), (10, 4)])
def test_contiguous_a_still_requires_integral_operand_groups(derive, tile, width):
    sol, out = derive(0, mi=[16, 16, 128, 1, 1, tile, 8, 2, 2],
                      VectorWidthA=width, HalfPLR=0)
    assert not sol["Valid"]
    assert f"MIWaveTile0({tile}) should be multiple of VectorWidthA({width})" in out


@pytest.mark.parametrize("contiguous_a", [False, True])
@pytest.mark.parametrize("iterate_mode", [0, 1])
def test_contiguous_a_large_explicit_block_needs_iterate(derive, contiguous_a, iterate_mode):
    sol, out = derive(int(contiguous_a), mi=[16, 16, 128, 1, 1, 6, 8, 2, 2],
                      VectorWidthA=2, VectorWidthB=4, HalfPLR=1,
                      TDMIterateMode=iterate_mode,
                      LdsBlockSizePerPadA=2048, LdsPadA=16)
    if not iterate_mode:
        assert not sol["Valid"]
        assert sol["TDMIterateMode"] == 0
        assert "LdsBlockSizePerPadA=2048" in out and "pad_interval" in out
    else:
        assert sol["Valid"], out
        assert sol["TDMIterateMode"] == 1
        assert sol["_TDMIterateModeA"]



def test_contiguous_a_explicit_scale_padding_matches_rows(derive, assembler, monkeypatch):
    test_contiguous_a_scale_loads_match_wmma_rows(
        derive, assembler, monkeypatch, 8, 4, True, "F8", 128, 32, False, mx_padding=True)


@pytest.mark.parametrize("source_swap", [False, True])
@pytest.mark.parametrize("tile,width", [(6, 2), (8, 4)])
def test_swizzled_contiguous_a_scale_loads_match_rows(derive, assembler, monkeypatch, tile, width, source_swap):
    test_contiguous_a_scale_loads_match_wmma_rows(
        derive, assembler, monkeypatch, tile, width, source_swap, "F8", 128, 32, False, swizzled=True)



def test_contiguous_a_scale_padding_phase_must_match_component_writer(derive):
    # Without splitting, Wave1 starts at byte384 in a 768-byte scale component.
    # M-half splitting removes that base offset, but the 384-byte K step still
    # does not preserve the padding phase required by the reader.
    overrides = dict(mi=[16, 16, 128, 1, 1, 6, 8, 2, 2],
                     VectorWidthA=1, VectorWidthB=8, HalfPLR=0,
                     StoreRemapVectorWidth=0, LDSTrInst=False,
                     LdsBlockSizePerPadMXSA=256, LdsPadMXSA=16,
                     ProblemType={"MXBlockA": 32, "MXBlockB": 32})
    baseline, out = derive(0, **overrides)
    assert baseline["Valid"], out
    contiguous_a, out = derive(1, **overrides)
    assert not contiguous_a["Valid"]
    assert "_WaveTileContiguousA" in out and "padding phase" in out


@pytest.mark.parametrize("tile,width,half_plr", [(6, 1, 1), (6, 2, 1), (7, 1, 2)])
@pytest.mark.parametrize("width_b,rotate", [(2, 0), (2, 1), (4, 0), (4, 1), (8, 0)])
@pytest.mark.parametrize("source_swap", [False, True])
def test_contiguous_a_with_original_b_and_rotate(derive, tile, width, half_plr, width_b, rotate, source_swap):
    sol, out = derive(1, mi=[16, 16, 128, 1, 1, tile, 8, 2, 2],
                      SourceSwap=source_swap, VectorWidthA=width, VectorWidthB=width_b,
                      HalfPLR=half_plr,
                      LDSSegmentBRotate=rotate, LdsPadA=16, LdsPadB=16,
                      LdsBlockSizePerPadA=256, LdsBlockSizePerPadB=1024,
                      TDMIterateMode=0, ProblemType={"MXBlockA": 0, "MXBlockB": 0})
    assert sol["Valid"], out
    offsets = sol["LDSSegInterleaveOffsets"]
    assert offsets["pairedBuffers"]
    assert not offsets.get("aBaseline") and not offsets.get("bBaseline")
    assert sol["StoreVectorWidth"] == (width if source_swap else 8 * width)
    assert sol["VectorWidthB"] == width_b
    if rotate:
        from tensilelite.SolutionStructs.segment_interleave import b_rotate_reason
        assert b_rotate_reason(sol._state) is None


@pytest.mark.parametrize("source_swap,store_width,valid", [
    (False, 1, True), (False, 2, True), (False, 4, True), (False, 8, True),
    (False, 16, True), (False, 32, False), (True, 1, True), (True, 2, True), (True, 4, False),
])
def test_contiguous_a_store_width_is_explicit_and_lane_local(derive, source_swap, store_width, valid):
    sol, out = derive(1, mi=[16, 16, 128, 1, 1, 6, 8, 2, 2],
                      SourceSwap=source_swap, VectorWidthA=2, VectorWidthB=4,
                      HalfPLR=1,
                      StoreVectorWidth=store_width, LDSSegmentBRotate=1,
                      LdsPadA=16, LdsPadB=16,
                      LdsBlockSizePerPadA=256, LdsBlockSizePerPadB=1024,
                      TDMIterateMode=0, ProblemType={"MXBlockA": 0, "MXBlockB": 0})
    assert bool(sol["Valid"]) == valid, out
    assert sol["StoreVectorWidth"] == store_width
    if not valid:
        assert "_WaveTileContiguousA requires StoreVectorWidth" in out
        assert "for direct stores" in out


@pytest.mark.parametrize("source_swap", [False, True])
@pytest.mark.parametrize("case", ["compact", "data-parallel", "stream-k", "int8"])
def test_contiguous_a_preserves_supported_execution_paths(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, source_swap, case):
    integer = case == "int8"
    params = halfplr_policy._make_params(
        gfx1250_iim, mi=[16, 16, 64 if integer else 128, 1, 1, 6, 8, 2, 2],
        GlobalSplitU=1, SourceSwap=source_swap, VectorWidthA=1, VectorWidthB=4,
        HalfPLR=1, TDMIterateMode=0,
        LDSSegmentInterleave=0 if integer else 1, CompactLoopStore=case == "compact",
        ProblemType={"DataType": "I8" if integer else "F8",
                     "DestDataType": "I" if integer else "F8",
                     "ComputeDataType": "I" if integer else "S"})
    params.pop("StreamK")
    strategy = {"data-parallel": "DataParallel", "stream-k": "StreamK"}.get(case, "None")
    params.update(TileProcessingStrategy=strategy, WorkAssignment="StaticGrid")
    sol = Solution(params, False, True, False, assembler, gfx1250_iim)
    assert sol["Valid"], capsys.readouterr().out
    assert sol["_WaveTileContiguousA"] is not integer
    assert sol["TileProcessingStrategy"] == strategy
    assert sol["CompactLoopStore"] == (case == "compact")
    assert sol["ProblemType"]["ComputeDataType"].isInt32() == integer
    assert not sol["PostLoopStoreInNll"]


@pytest.mark.parametrize("contiguous", [False, True])
def test_contiguous_a_gradient_scalar_e_uses_loaded_half(derive, assembler, contiguous):
    import re
    from codegen_harness import emit_one_kernel
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.create_library.run import generateKernelObjectsFromSolutions

    sol, out = derive(int(contiguous), mi=[16, 16, 32, 1, 1, 6, 8, 2, 2],
                      DepthU=128, VectorWidthA=1, VectorWidthB=4, HalfPLR=1,
                      SourceSwap=True,
                      NumElementsPerBatchStore=16, GroupLoadStore=False,
                      ProblemType={"DataType": "H", "DestDataType": "H",
                                   "Gradient": True, "UseE": True, "DataTypeE": "H",
                                   "Activation": True, "ActivationType": "hipblaslt_all"})
    assert sol["Valid"], out
    assert sol["StoreVectorWidth"] == 1
    kernel, = generateKernelObjectsFromSolutions([sol])
    writer = KernelWriterAssembly(assembler, DebugConfig())
    name, source, error = emit_one_kernel(writer, kernel, canonical=False)
    assert error == 0, name
    loads = [line for line in source.splitlines() if "// load E" in line]
    conversions = [line for line in source.splitlines()
                   if "v_cvt_f32_f16" in line and "gwvw 1, elementIdx" in line]
    assert loads and conversions
    assert all("buffer_load_d16_b16 " in line for line in loads)
    # Every scalar E load targets the low half, including odd batch elements.
    assert any("elementIdx 1" in line for line in conversions)
    assert all(re.search(r"\.l\s*//", line) for line in conversions)


@pytest.mark.parametrize("overrides,reason", [
    ({"VectorWidthB": 8, "LDSSegmentBRotate": 1}, "MIWaveTile[1]/VectorWidthB must be even"),
    ({"ProblemType": {"MXBlockA": 32, "MXBlockB": 32, "MXBlockFreeA": 2}},
     "2D MX scale for A supports MXBlockFreeA 128 only, got 2"),
])
def test_contiguous_a_rejects_unimplemented_combinations(derive, overrides, reason):
    params = dict(mi=[16, 16, 128, 1, 1, 6, 8, 2, 2], SourceSwap=False,
                  VectorWidthA=1, VectorWidthB=4, HalfPLR=1,
                  TDMIterateMode=0,
                  LdsPadA=16, LdsPadB=16, LdsBlockSizePerPadA=256,
                  LdsBlockSizePerPadB=1024, ProblemType={"MXBlockA": 0, "MXBlockB": 0})
    params.update(overrides)
    sol, out = derive(1, **params)
    assert not sol["Valid"], out
    assert reason in out


@pytest.mark.parametrize("tile,width,half_plr", [(6, -1, 1), (6, 1, 1), (6, 2, 1),
                                               (7, -1, 2), (7, 1, 2)])
@pytest.mark.parametrize("source_swap", [False, True])
@pytest.mark.parametrize("dtype,depth_u,pad", [("F8", 256, 16), ("F4", 512, 32)])
def test_contiguous_a_mx_selects_scale_layout_and_preserves_b_rotate(derive, tile, width, half_plr,
                                                                  source_swap, dtype, depth_u, pad):
    overrides = dict(mi=[16, 16, 128, 1, 1, tile, 8, 2, 2],
                     SourceSwap=source_swap, VectorWidthA=width, VectorWidthB=4,
                     HalfPLR=half_plr,
                     LdsPadA=pad, LdsPadB=pad, DepthU=depth_u,
                     LdsBlockSizePerPadA=256, LdsBlockSizePerPadB=1024,
                     TDMIterateMode=0,
                     ProblemType={"DataType": dtype, "DestDataType": "S",
                                  "MXBlockA": 32, "MXBlockB": 32,
                                  "DataTypeMXSA": "E8", "DataTypeMXSB": "E8"})
    reference, out = derive(1, LDSSegmentBRotate=0, **overrides)
    assert reference["Valid"], out
    rotated, out = derive(1, LDSSegmentBRotate=1, **overrides)
    assert rotated["Valid"], out
    # BRotate changes reader deltas; the TDM writer and allocation stay fixed.
    writer_keys = [key for key in reference._state if key.startswith("Lds")]
    assert {key: reference[key] for key in writer_keys} == {
        key: rotated[key] for key in writer_keys}
    reference_offsets = reference["LDSSegInterleaveOffsets"]
    offsets = rotated["LDSSegInterleaveOffsets"]
    for key in ("ldsBaseA", "ldsBaseB", "ldsBaseMXSA", "ldsBaseMXSB",
                "bufferStrideA", "bufferStrideB", "bufferStrideMXSA", "bufferStrideMXSB",
                "writeStrideBytes", "pairedUsedBytes"):
        assert reference_offsets[key] == offsets[key]
    assert bool(offsets.get("mxsSplitA")) is (tile == 6)
    if tile == 6:
        _check_split_mxsa_addresses(rotated)
    assert offsets["pairedUsedBytes"] <= rotated["LdsNumBytes"] <= rotated["MaxLDS"]
    expected_width = (2 if tile == 6 else 1) if width == -1 else width
    expected_store = expected_width if source_swap else 8
    assert rotated["StoreVectorWidth"] == expected_store
    # VW2 A scales pack neighboring rows; B keeps its VWB4 scale group.
    from tensilelite.Components.LocalRead import LocalReadMFMA
    assert rotated["VectorWidthA"] == rotated["VectorWidthMXSA"] == expected_width
    assert rotated["VectorWidthMXSB"] == 4
    caps = {"HasWMMA_V3": True}
    scale_a = LocalReadMFMA.getMxsTileSpanInfo(rotated, "MXSA", 0, caps)
    scalar_pairs = tile == 6 and expected_width == 1
    assert scale_a == ({"vectorWidth": 1, "numGroups": 3} if scalar_pairs else None)
    assert LocalReadMFMA.getMxsTileSpanInfo(rotated, "MXSB", 1, caps) == {
        "vectorWidth": 4, "numGroups": 1}
    from tensilelite.SolutionStructs.segment_interleave import b_rotate_reason
    assert b_rotate_reason(rotated._state) is None


@pytest.mark.parametrize("source_swap", [False, True])
def test_mxsa_split_preserves_b_rotate_encoding_across_segment_boundary(derive, source_swap):
    sol, out = derive(
        1, mi=[16, 16, 128, 1, 1, 6, 8, 2, 2],
        SourceSwap=source_swap, VectorWidthA=1, VectorWidthB=4,
        HalfPLR=1, DepthU=512, LDSSegmentBRotate=1,
        LdsPadA=128, LdsPadB=64, LdsBlockSizePerPadA=256, LdsBlockSizePerPadB=1024,
        TDMIterateMode=0,
        ProblemType={"DataType": "F4", "DestDataType": "S", "MXBlockA": 32, "MXBlockB": 32})
    assert sol["Valid"], out
    _check_split_mxsa_addresses(sol)
    offsets = sol["LDSSegInterleaveOffsets"]
    # MXSA pushes the component past 64 KiB; B keeps its A/B-only read encoding.
    ab_bytes = offsets["bufferStrideA"] + offsets["bufferStrideB"]
    assert ab_bytes == 64512
    assert ab_bytes + offsets["mxsaHalfBytes"] > 65536
    assert offsets["readStrideBytesB"] == 65536
    assert offsets["writeStrideBytes"] != offsets["readStrideBytesB"]
    from tensilelite.SolutionStructs.segment_interleave import b_rotate_reason
    assert b_rotate_reason(sol._state) is None


@pytest.mark.parametrize("source_swap", [False, True])
def test_contiguous_a_mxsa_split_budget_keeps_auto_fallback_intact(derive, source_swap):
    params = dict(mi=[16, 16, 128, 1, 1, 6, 8, 2, 2],
                  SourceSwap=source_swap, VectorWidthA=1, VectorWidthB=4,
                  HalfPLR=0, DepthU=128,
                  TDMIterateMode=0,
                  ProblemType={"MXBlockA": 32, "MXBlockB": 32})
    ordinary, out = derive(0, **params)
    assert ordinary["Valid"], out
    forced, out = derive(1, **params)
    assert forced["Valid"], out
    assert forced["LDSSegInterleaveOffsets"]["mxsSplitA"]
    assert forced["LdsNumBytes"] > ordinary["LdsNumBytes"]
    automatic, out = derive(-1, **params)
    assert automatic["Valid"], out
    assert automatic._state == ordinary._state
    params["MaxLDS"] = ordinary["LdsNumBytes"]
    automatic, out = derive(-1, **params)
    assert automatic["Valid"], out
    assert automatic["LDSSegmentInterleave"] == 0
    assert _lds_configuration(automatic) == _lds_configuration(ordinary)
    for mode, rotate in ((1, 0), (1, 1), (-1, 1)):
        rejected, out = derive(mode, LDSSegmentBRotate=rotate, **params)
        assert not rejected["Valid"]
        assert "requires paired LDS placement: layout exceeds MaxLDS" in out
        if mode == -1:
            assert "LDSSegmentBRotate requires active interleave" in out


@pytest.mark.parametrize("source_swap,tile,width,depth_u,half_plr,mt", [
    (False, [10, 4], -1, 256, 1, (640, 128)),
    (True, [10, 4], -1, 512, 1, (320, 256)),
    (True, [10, 4], -1, 256, 1, (320, 256)),
    (False, [4, 10], 2, 512, 1, (256, 320)),
    (False, [4, 10], 2, 256, 1, (256, 320)),
    (True, [4, 10], 2, 256, 2, (128, 640)),
])
@pytest.mark.parametrize("mode", [0, 1])
@pytest.mark.parametrize("mx_block,scale_type", [(16, "F8"), (32, "E8"), (128, "E8")])
def test_contiguous_a_rectangular_mxf4_derivation(derive, source_swap, tile, width, depth_u, half_plr, mt, mode, mx_block, scale_type):
    sol, out = derive(mode, mi=[32, 16, 128, 1, 1, *tile, 2, 2],
                      VectorWidthA=width, VectorWidthB=2, DepthU=depth_u, HalfPLR=half_plr,
                      SourceSwap=source_swap,
                      LDSSegmentBRotate=0, ClusterDim=[4, 4], ClusterAIDMapping=-2,
                      ProblemType={"DataType": "F4", "DestDataType": "F8",
                                   "MXBlockA": mx_block, "MXBlockB": mx_block,
                                   "DataTypeMXSA": scale_type, "DataTypeMXSB": scale_type})
    if mx_block == 16 and depth_u == 512:
        assert not sol["Valid"]
        assert "exceeds MaxLDS" in out or "bytes of LDS" in out
        return
    assert sol["Valid"], out
    assert sol["_WaveTileContiguousA"] == bool(mode)
    assert sol["LDSSegmentInterleave"] == mode
    expected_store = sol["VectorWidthA"] if source_swap else 8 * sol["VectorWidthA"]
    assert sol["StoreVectorWidth"] == expected_store
    assert (sol["MacroTile0"], sol["MacroTile1"]) == mt
    assert sol["LdsNumBytes"] <= sol["MaxLDS"]


def _emit_paired_streamk(derive, assembler, mxA, mxB, **overrides):
    from codegen_harness import emit_one_kernel
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.create_library.run import generateKernelObjectsFromSolutions

    problem = {"DataType": "F8", "DestDataType": "s", "MXBlockA": mxA, "MXBlockB": mxB}
    sol, out = _derive_shipped_streamk(derive, 1, ProblemType=problem, **overrides)
    assert sol["Valid"], out
    assert sol["LDSSegInterleaveOffsets"]["pairedBuffers"] is True
    kernel, = generateKernelObjectsFromSolutions([sol])
    name, source, error = emit_one_kernel(KernelWriterAssembly(assembler, DebugConfig()), kernel, canonical=False)
    assert error == 0, name
    code = [line.split("//", 1)[0].strip() for line in source.splitlines()]
    return sol["LDSSegInterleaveOffsets"], [line for line in code if line and not line.startswith("/*")]


@pytest.mark.parametrize("mxA,mxB", [(32, 32), (32, 0), (0, 32), (0, 0)],
                         ids=["both-scales", "mxa-only", "mxb-only", "no-scale"])
def test_persistent_swap_masks_come_from_each_waves_own_descriptor(derive, assembler, mxA, mxB):
    """mask = (LDS address + buffer stride) ^ LDS address, of the tensor that the wave loads: even
    waves load A and MXSA, odd waves B and MXSB, and a scale without a partner rides every wave."""
    offsets, code = _emit_paired_streamk(derive, assembler, mxA, mxB)

    def compute(mask, tc):
        address = "s[sgprtdm%sGroup0+1]" % tc
        return ["s_add_u32 s[sgpr%s], %s, %u" % (mask, address, offsets["bufferStride" + tc]),
                "s_xor_b32 s[sgpr%s], s[sgpr%s], %s" % (mask, mask, address)]

    def by_parity(mask, even, odd):
        return ["s_bitcmp1_b32 s[sgprArgType], 8", "s_cbranch_scc1 label_PairedSwapMask" + odd,
                *compute(mask, even), "s_branch label_PairedSwapMask%s%sEnd" % (even, odd),
                "label_PairedSwapMask%s:" % odd, *compute(mask, odd),
                "label_PairedSwapMask%s%sEnd:" % (even, odd)]

    scales = [tc for tc, mx in (("MXSA", mxA), ("MXSB", mxB)) if mx]
    expected = by_parity("PairedTDMSwap", "A", "B")
    if len(scales) == 2:
        expected += by_parity("PairedTDMScaleSwap", *scales)
    elif scales:
        expected += compute("PairedTDMScaleSwap", *scales)
    # The masks take registers that the tile setup releases, WaveIdx last. ArgType bit 8 then
    # holds the wave parity.
    masks = [i for i, line in enumerate(code)
             if line.startswith(".set sgprPairedTDM") and not line.endswith("UNDEF")]
    assert len(masks) == 1 + bool(scales)
    assert code[masks[0] - 1] == ".set sgprWaveIdx, UNDEF"
    parity = code.index("s_or_b32 s[sgprArgType], s[sgprArgType], 0x100")
    assert code[parity - 2].startswith("s_bitcmp1_b32 s[sgprWaveIdx], 0")
    assert code[parity - 1].startswith("s_cbranch_scc0 ") and parity < masks[0]
    start = masks[-1] + 1
    assert code[start:start + len(expected)] == expected
    # Nothing else in the kernel writes a mask.
    writes = [line for line in code if line.startswith("s_") and "], " in line
              and line.split(None, 1)[1].startswith("s[sgprPairedTDM")]
    assert len(writes) == sum(line.startswith(("s_add_u32", "s_xor_b32")) for line in expected)


def test_prefetch_across_persistent_keeps_the_swap_masks_through_the_tile_setup(derive, assembler):
    # The tile handoff reads the masks before the point where other kernels compute them.
    _, code = _emit_paired_streamk(derive, assembler, 32, 32, PrefetchAcrossPersistent=1,
                                   ForceDisableShadowInit=True)
    assert not any(line.startswith("label_PairedSwapMask") for line in code)
    tile = code.index("label_PersistentLoopStart:")
    for mask in ("PairedTDMSwap", "PairedTDMScaleSwap"):
        assert any(line.startswith(".set sgpr%s," % mask) for line in code[:tile]), mask
