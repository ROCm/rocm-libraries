# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""B-priority waves: real solution derivation, LDS placement and generated reads."""

from pathlib import Path

import pytest

from tensilelite.SolutionStructs.Solution import Solution
from tensilelite.SolutionStructs.segment_interleave import SEG, paired_buffer_layout_reason
import test_halfplr_streamk_rejects as halfplr

pytestmark = pytest.mark.unit
_gp_gfx1250 = halfplr._gp_gfx1250
_SEGMENT_CONFIG = Path(__file__).resolve().parents[1] / "common/gemm/gfx12/wave_tile_contiguous_a_gfx1250.yaml"
_FP8_VWA4_GROUP = 8
_MXFP4_VWA4_GROUP = 10
_MXFP8_2D_A_GROUP = 11


@pytest.fixture
def derive(_gp_gfx1250, gfx1250_iim, assembler, capsys):
    def run(**overrides):
        params = dict(mi=[16, 16, 128, 1, 1, 2, 8, 2, 2],
                      StreamK=0, GlobalSplitU=1, HalfPLR=0,
                      VectorWidthA=2, VectorWidthB=2, TDMIterateMode=-1,
                      LDSSegmentInterleave=2,
                      ForceDisableShadowInit=True)
        params.update(overrides)
        sol = Solution(halfplr._make_params(gfx1250_iim, **params), False, True,
                       False, assembler, gfx1250_iim)
        return sol, capsys.readouterr().out
    return run


@pytest.mark.parametrize("tile,width", [(7, 1), (6, 2), (8, 2), (8, 4)])
@pytest.mark.parametrize("source_swap", [False, True])
@pytest.mark.parametrize("pgr", [1, 2])
def test_b_priority_reuses_split_ab_placement(derive, tile, width, source_swap, pgr):
    sol, out = derive(mi=[16, 16, 128, 1, 1, 2, tile, 2, 2],
                      VectorWidthB=width, SourceSwap=source_swap, PrefetchGlobalRead=pgr)
    assert sol["Valid"], out
    assert sol["_WaveTileContiguousB"] and not sol["_WaveTileContiguousA"]
    assert sol["VectorWidthB"] == width
    o = sol["LDSSegInterleaveOffsets"]
    assert o["pairedBuffers"]
    assert not o.get("aBaseline") and not o.get("bBaseline")
    assert paired_buffer_layout_reason(sol._state, o) is None
    assert o["ldsBaseA"] < o["ldsBaseB"] < o["ldsBaseA"] + o["writeStrideBytes"]
    for tc in ("A", "B"):
        for phase in (0, 1):
            starts = [o["ldsBase" + tc] + component * o["writeStrideBytes"]
                      + phase * o["bufferStride" + tc] for component in (0, 1)]
            footprints = [set(range(start // SEG, (start + o["bufferStride" + tc] - 1) // SEG + 1))
                          for start in starts]
            assert footprints[0].isdisjoint(footprints[1])
    assert o["pairedUsedBytes"] <= sol["LdsNumBytes"]


def test_b_priority_rejects_split_layout_when_lds_does_not_fit(derive):
    params = dict(mi=[16, 16, 128, 1, 1, 2, 2, 2, 2], VectorWidthB=1,
                  DepthU=128, MaxLDS=65536)
    off, out = derive(LDSSegmentInterleave=0, **params)
    assert off["Valid"], out
    forced, out = derive(**params)
    assert not forced["Valid"]
    assert forced["_WaveTileContiguousB"]
    assert "requires paired LDS placement: layout exceeds MaxLDS" in out
    auto, out = derive(LDSSegmentInterleave=-1, **params)
    assert auto["Valid"], out
    assert auto._state == off._state


def test_b_priority_accepts_auto_remap_when_resolved_width_is_zero(derive):
    sol, out = derive(mi=[16, 16, 128, 1, 1, 1, 8, 2, 2],
                      VectorWidthA=1, VectorWidthB=1, SourceSwap=True,
                      StoreRemapVectorWidth=-1, ProblemType={"DestDataType": "S"})
    assert sol["Valid"], out
    assert sol["StoreRemapVectorWidth"] == 0
    assert sol["_WaveTileContiguousB"] and not sol["_WaveTileContiguousA"]


@pytest.mark.parametrize("remap", [-1, 2])
def test_b_priority_rejects_active_store_remap(derive, remap):
    params = dict(mi=[16, 16, 128, 1, 1, 1, 8, 2, 2],
                      VectorWidthA=1, VectorWidthB=1, SourceSwap=False,
                      StoreRemapVectorWidth=remap, ProblemType={"DestDataType": "S"})
    sol, out = derive(LDSSegmentInterleave=1, **params)
    assert sol["Valid"], out
    assert sol["StoreRemapVectorWidth"] == 2
    assert not sol["_WaveTileContiguousB"]
    forced, out = derive(**params)
    assert not forced["Valid"] and "StoreRemapVectorWidth=0" in out


@pytest.mark.parametrize("overrides", [
    {"UseLoopModel": True, "TDMSplitA": 1},
    {"UseLoopModel": True, "TDMSplitB": 1},
    {"UseLoopModel": True, "TDMSplit": True},
    {"LDSSegmentBRotate": 1},
    {"StreamK": 3, "GlobalSplitU": 0, "PrefetchAcrossPersistent": 1},
])
def test_b_priority_rejects_unsupported_combinations_without_fallback(derive, overrides):
    sol, out = derive(LDSSegmentInterleave=1, **overrides)
    assert sol["Valid"], out
    assert not sol["_WaveTileContiguousB"]
    if "LDSSegmentBRotate" in overrides:
        assert sol["LDSSegmentBRotate"] == 1
    forced, out = derive(**overrides)
    assert not forced["Valid"] and "LDSSegmentInterleave=2 requires WTCB" in out
    if "LDSSegmentBRotate" in overrides:
        auto, out = derive(LDSSegmentInterleave=-1, **overrides)
        assert not auto["_WaveTileContiguousB"]
        assert auto["LDSSegmentBRotate"] == 1


@pytest.mark.parametrize("layout,wta,wtb,vwb", [("A", 4, 8, 4), ("B", 2, 6, 2)])
@pytest.mark.parametrize("bias_src,half_plr,loop_model,valid", [
    ("A", 0, False, True), ("B", 0, False, True),
    ("A", 0, True, False), ("B", 0, True, False),
    ("A", 1, False, False), ("B", 2, False, False),
    ("A", 2, False, True), ("B", 1, False, True),
    ("A", 3, False, False), ("B", 3, False, False),
    ("D", 0, True, True), ("D", 3, False, True),
])
def test_contiguous_waves_require_a_supported_bias_reduction(
    derive, layout, wta, wtb, vwb, bias_src, half_plr, loop_model, valid
):
    # Only the input being reduced needs the full register layout. D uses neither input sum.
    sol, out = derive(mi=[16, 16, 128, 1, 1, wta, wtb, 2, 2], VectorWidthB=vwb,
                      LDSSegmentInterleave=1 if layout == "A" else 2,
                      HalfPLR=half_plr, UseLoopModel=loop_model,
                      ProblemType={"DestDataType": "S", "Gradient": True, "UseBias": 1,
                                   "BiasSrc": bias_src, "BiasDataTypeList": ["S"],
                                   "SwizzleTensorA": True, "SwizzleTensorB": True})
    assert sol["_WaveTileContiguous" + layout], out
    assert sol["Valid"] == valid, out
    if not valid:
        assert f"WTC{layout} bias gradient" in out
        assert f"BiasSrc={bias_src}" in out


@pytest.mark.parametrize("mode,wta,wtb,expected", [
    (1, 4, 8, "A"), (1, 4, 2, "A"), (1, 2, 2, None),
    (0, 2, 8, None), (1, 2, 8, None), (2, 2, 8, "B"), (2, 4, 8, "B"),
])
def test_mapping_uses_requested_priority_and_final_widths(derive, mode, wta, wtb, expected):
    sol, out = derive(mi=[16, 16, 128, 1, 1, wta, wtb, 2, 2], LDSSegmentInterleave=mode)
    assert sol["Valid"], out
    assert sol["_WaveTileContiguousA"] == (expected == "A")
    assert sol["_WaveTileContiguousB"] == (expected == "B")
    assert sol["LDSSegmentInterleave"] == mode


@pytest.mark.parametrize("wta,vwa,wtb,vwb,reason", [
    (6, 2, 8, 4, "one or an even number of A vector groups"),
    (5, 1, 8, 4, "one or an even number of A vector groups"),
    (7, 2, 8, 4, "multiple of VectorWidthA"),
    (2, 2, 2, 2, "B-priority requires VectorWidthB"),
])
def test_b_priority_rejects_incompatible_wave_tile(derive, wta, vwa, wtb, vwb, reason):
    sol, out = derive(mi=[16, 16, 128, 1, 1, wta, wtb, 2, 2], VectorWidthA=vwa, VectorWidthB=vwb)
    assert not sol["Valid"] and reason in out


@pytest.mark.parametrize("source_swap", [False, True])
@pytest.mark.parametrize("wta,vwa", [(2, 2), (4, 2)])
@pytest.mark.parametrize("wtb,vwb", [(8, 2), (6, 2), (7, 1)])
def test_a_priority_preserves_b_rotate(derive, source_swap, wta, vwa, wtb, vwb):
    sol, out = derive(mi=[16, 16, 128, 1, 1, wta, wtb, 2, 2],
                      VectorWidthA=vwa, VectorWidthB=vwb,
                      SourceSwap=source_swap, LDSSegmentInterleave=1, LDSSegmentBRotate=1)
    assert sol["Valid"], out
    assert sol["LDSSegmentBRotate"] == 1
    assert sol["_WaveTileContiguousA"] == (wta > vwa)
    assert not sol["_WaveTileContiguousB"]


def test_invalid_explicit_b_rotation_is_not_silently_disabled(derive):
    # Odd vIdx counts >= 3 now support rotation; a single group still cannot rotate.
    sol, out = derive(mi=[16, 16, 128, 1, 1, 2, 2, 2, 2], LDSSegmentInterleave=1, LDSSegmentBRotate=1)
    assert not sol["Valid"]
    assert sol["LDSSegmentBRotate"] == 1 and not sol["_WaveTileContiguousB"]
    assert "LDSSegmentBRotate: MIWaveTile[1]/VectorWidthB must be even or an odd count >= 3" in out


def test_b_selection_follows_auto_width_reduction(derive):
    sol, out = derive(mi=[16, 16, 128, 1, 1, 1, 2, 2, 2], DepthU=1024,
                      VectorWidthA=1, VectorWidthB=-1, TDMIterateMode=0)
    assert sol["Valid"], out
    assert sol["VectorWidthB"] == 1 and sol["_WaveTileContiguousB"]
    assert not sol["_WaveTileContiguousA"]


@pytest.mark.parametrize("iterate", [-1, 2])
def test_b_priority_preserves_b_iterate(derive, iterate):
    sol, out = derive(TDMIterateMode=iterate, LdsBlockSizePerPadB=2048, LdsPadB=16)
    assert sol["Valid"], out
    assert sol["TDMIterateMode"] == 2 and sol["_TDMIterateModeB"]


@pytest.mark.parametrize("key", ["LDSSegmentInterleaveAxis", "WaveTileContiguousB",
                                  "_WaveTileContiguousB"])
def test_b_priority_does_not_add_a_yaml_parameter(key):
    from tensilelite.Common.ValidParameters import checkParametersAreValid, validParameters

    with pytest.raises(Exception, match=f"Invalid parameter name: {key}"):
        checkParametersAreValid((key, [1]), validParameters)


@pytest.mark.parametrize("tile,vwa,vwb,depth,expected,wtca", [
    ((4, 4), 4, 2, 256, 0, False),  # Only WTCB fits, but it requires explicit mode 2.
    ((2, 4), 2, 2, 128, 0, False),
    ((4, 6), 4, 2, 256, 1, False),  # A larger B tile does not change the priority.
    ((8, 6), 8, 2, 256, 1, False),
    ((8, 8), 8, 2, 256, 1, False),
    ((4, 8), 2, 4, 256, 1, True),   # Both WTCA and WTCB are supported.
    ((6, 8), 2, 4, 256, 1, True),   # Three A vector groups still support WTCA.
])
def test_auto_selects_only_off_or_a_priority(derive, tile, vwa, vwb, depth, expected, wtca):
    params = dict(mi=[16, 16, 128, 1, 1, *tile, 2, 2], VectorWidthA=vwa, VectorWidthB=vwb, DepthU=depth)
    off, a, auto = [derive(LDSSegmentInterleave=mode, **params)[0] for mode in (0, 1, -1)]
    assert all(sol["Valid"] for sol in (off, a, auto))
    assert auto["LDSSegmentInterleave"] == expected
    assert auto["_WaveTileContiguousA"] == wtca
    assert not auto["_WaveTileContiguousB"]
    assert auto["LdsNumBytes"] <= off["LdsNumBytes"]
    assert auto._state == (off, a)[expected]._state


@pytest.mark.parametrize("modes,mx,tiles,expected", [
    ([0], 0, [2, 8], [None]), ([1], 0, [2, 8], [None]), ([2], 0, [2, 8], ["B"]),
    ([1], 0, [4, 8], ["A"]), ([-1], 0, [2, 2], [None]), ([2], 32, [2, 8], ["B"]),
    ([1, 2], 0, [2, 8], [None, "B"]), ([1, 2], 0, [4, 8], ["A", "B"]),
    ([1, 2], 0, [6, 8], ["A"]), ([-1], 0, [4, 8], ["A"]),
])
def test_fork_tuning_keeps_distinct_supported_mappings(tmp_path, modes, mx, tiles, expected):
    from tensilelite.SolutionStructs import Naming
    import yaml
    from config_harness import solutions_from_config

    config = yaml.safe_load(_SEGMENT_CONFIG.read_text())
    problem, group = config["BenchmarkProblems"][_FP8_VWA4_GROUP]
    config["BenchmarkProblems"] = [[problem, group]]
    problem.update(DestDataType="S", MXBlockA=mx, MXBlockB=mx)
    group["ForkParameters"] = [p for p in group["ForkParameters"] if "Groups" not in p]
    group["ForkParameters"].append({"MatrixInstruction": [[16, 16, 128, 1, 1, *tiles, 2, 2]]})
    for param in group["BenchmarkCommonParameters"] + group["ForkParameters"]:
        for key, value in {"LDSSegmentInterleave": modes, "SourceSwap": [False],
                           "VectorWidthA": [2], "VectorWidthB": [2], "StoreVectorWidth": [-1],
                           "StoreRemapVectorWidth": [0], "DepthU": [256], "PrefetchGlobalRead": [2]}.items():
            if key in param:
                param[key] = value
    config["GlobalParameters"]["CpuThreads"] = 1
    candidate = tmp_path / "candidate.yaml"
    candidate.write_text(yaml.safe_dump(config, sort_keys=False))
    solutions = solutions_from_config(candidate, arch="gfx1250")
    assert len(solutions) == len(expected)
    assert len({Naming.getKernelCompileKey(sol._state, False) for sol in solutions}) == len(expected)
    assert len({Naming.getKernelNameMin(sol._state, False) for sol in solutions}) == len(expected)
    for sol, layout in zip(sorted(solutions, key=lambda s: s["LDSSegmentInterleave"]), expected):
        assert sol["_WaveTileContiguousA"] == (layout == "A")
        assert sol["_WaveTileContiguousB"] == (layout == "B")
    assert all(sol["Valid"] and "LDSSegmentInterleaveAxis" not in sol for sol in solutions)


def test_segment_config_selects_wtcb_for_both_rectangular_orientations():
    from config_harness import solutions_from_config

    solutions = solutions_from_config(_SEGMENT_CONFIG, arch="gfx1250", problem_index=_MXFP4_VWA4_GROUP)
    shapes = {
        (sol["SourceSwap"], sol["MatrixInstM"], sol["MatrixInstN"])
        for sol in solutions
        if sol["_WaveTileContiguousB"] and sol["MIWaveTile"] == [4, 6]
    }
    assert shapes == {(False, 32, 16), (True, 16, 32)}


def test_segment_config_selects_wtcb_with_2d_a_scales():
    from config_harness import solutions_from_config

    solutions = solutions_from_config(_SEGMENT_CONFIG, arch="gfx1250", problem_index=_MXFP8_2D_A_GROUP,
                                      expected_fork_count=6)
    assert len(solutions) == 6
    assert {(tuple(sol["MIWaveTile"]), sol["DepthU"], sol["SourceSwap"]) for sol in solutions} == {
        (tile, depth, swap) for tile, depth in (((2, 6), 256), ((8, 6), 128), ((8, 6), 256))
        for swap in (False, True)
    }
    for sol in solutions:
        assert sol["_WaveTileContiguousB"] and not sol["_WaveTileContiguousA"]
        assert sol["LDSSegmentInterleave"] == 2 and sol["LDSSegInterleaveOffsets"]["pairedBuffers"]
        assert sol["ProblemType"]["MXBlockFreeA"] == 128
        assert sol["ProblemType"]["MXBlockFreeB"] == 1


@pytest.mark.parametrize("group,layout,bias_src,span,width,rotates", [
    (12, "B", "A", 32, 2, (0,)), (13, "B", "B", 128, 2, (0,)),  # FP16
    (14, "B", "A", 32, 2, (0,)), (15, "B", "B", 128, 2, (0,)),  # FP8
    (16, "B", "A", 32, 2, (0,)), (17, "B", "B", 96, 2, (0,)),   # swizzled FP8
    (18, "A", "A", 64, 2, (0, 1)), (19, "A", "B", 128, 4, (0, 1)),  # WTCA FP8
    (20, "A", "A", 96, 1, (1,)),
    (21, "A", "A", 64, 2, (0,)), (22, "A", "B", 128, 4, (0,)),     # swizzled A
    (23, "A", "A", 64, 2, (0, 1)), (24, "A", "B", 128, 4, (0, 1)), # swizzled B
    (25, "A", "A", 64, 2, (0,)), (26, "A", "B", 128, 4, (0,)),     # swizzled A/B
])
def test_contiguous_bias_gradient_writes_each_partial_once(monkeypatch, group, layout, bias_src, span, width, rotates):
    """Check both the address and the wave mask of each bias partial sum."""
    import re
    from config_harness import emit_kernels_from_config
    from test_segment_interleave_policy import _execute_scale_addresses
    from tensilelite.Components.SumUnroll import SumUnrollMfma

    stores = {}
    original = SumUnrollMfma.storeSumLDS

    def capture(self, writer, kernel, tp):
        module = original(self, writer, kernel, tp)
        assert kernel["_WaveTileContiguous" + layout] and kernel["ProblemType"]["BiasSrc"] == bias_src
        assert kernel["VectorWidth" + bias_src] == width and kernel["HalfPLR"] == 0
        stores[kernel["SourceSwap"], kernel["LDSSegmentBRotate"]] = (kernel["LdsOffsetBias"], str(module))
        return module

    monkeypatch.setattr(SumUnrollMfma, "storeSumLDS", capture)
    count = 2 * len(rotates)
    results = emit_kernels_from_config(_SEGMENT_CONFIG, arch="gfx1250", problem_index=group,
                                       expected_fork_count=count, canonical=False)
    assert len(results) == count and all(err == 0 for _, _, err in results)
    assert set(stores) == {(swap, rotate) for swap in (False, True) for rotate in rotates}

    # W0/W1 write the fast axis. W0/W2 write the slow axis.
    writers = (0, 1) if layout == bias_src else (0, 2)
    group_span = 16 * width
    # The B groups in WTCA alternate between the two N waves. BRotate
    # changes the B reads of odd waves, which do not write BiasSrc=B.
    interleaved_b = layout == "A" and bias_src == "B"
    wave_stride = group_span if interleaved_b else span
    vector_stride = (2 if interleaved_b else 1) * group_span
    for base, source in stores.values():
        setup = "\n".join(line for line in source.partition("ds_store_b32")[0].splitlines()
                          if not line.startswith(("s_wait_", "s_barrier_")))
        writes = re.findall(r"ds_store_b32 (\S+), v\[vgprValuSum\+(\d+)[^]]*\] offset:(\d+)", source)
        assert len(writes) == span // 16
        seen = set()
        for serial in range(128):
            wave, lane = divmod(serial, 32)
            regs, normalize = _execute_scale_addresses(setup, serial)
            assert bool(regs["exec_lo"]) == (wave in writers)
            if wave not in writers:
                continue
            for reg, index, offset in writes:
                vector, element = divmod(int(index), width)
                row = writers.index(wave) * wave_stride + vector * vector_stride + (lane % 16) * width + element
                # Each half-wave supplies one FP32 partial per row or column.
                address = regs[normalize(reg)] + int(offset)
                assert address == base + (row * 2 + lane // 16) * 4
                assert address not in seen
                seen.add(address)
        assert len(seen) == 2 * span * 2


def test_b_priority_library_metadata_preserves_selected_layout(derive, assembler, gfx1250_iim, tmp_path):
    from copy import deepcopy
    from tensilelite import LibraryIO
    from tensilelite.SolutionStructs import Naming

    original, out = derive()
    assert original["Valid"], out
    path = tmp_path / "solutions.yaml"
    LibraryIO.writeSolutions(str(path), None, None, None, [deepcopy(original)])
    saved = LibraryIO.readYAML(path)[-1]
    assert "LDSSegmentInterleaveAxis" not in saved
    assert saved["LDSSegmentInterleave"] == 2 and saved["_WaveTileContiguousB"]
    reloaded = Solution(saved, False, True, False, assembler, gfx1250_iim)
    assert reloaded["Valid"] and reloaded["_WaveTileContiguousB"]
    assert reloaded["LDSSegmentInterleave"] == 2
    assert reloaded["LDSSegInterleaveOffsets"] == original["LDSSegInterleaveOffsets"]
    assert Naming.getKernelCompileKey(reloaded._state, False) == Naming.getKernelCompileKey(original._state, False)


@pytest.mark.parametrize("source_swap", [False, True])
@pytest.mark.parametrize("dtype,inst_k,du", [("F8", 128, 256), ("H", 32, 128),
                                           ("B", 32, 128), ("F4", 128, 256)])
def test_b_priority_emits_complete_kernel(derive, assembler, source_swap, dtype, inst_k, du):
    from codegen_harness import emit_one_kernel
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.create_library.run import generateKernelObjectsFromSolutions

    sol, out = derive(SourceSwap=source_swap, mi=[16, 16, inst_k, 1, 1, 4, 8, 2, 2],
                      DepthU=du, VectorWidthA=4, ProblemType={"DataType": dtype, "DestDataType": "S"})
    assert sol["Valid"], out
    kernel, = generateKernelObjectsFromSolutions([sol])
    name, source, error = emit_one_kernel(KernelWriterAssembly(assembler, DebugConfig()),
                                         kernel, canonical=False)
    assert error == 0, name
    assert "ds_load" in source and "tensor_load" in source


def test_b_priority_tdm_store_preserves_explicit_b_rotate(derive):
    sol, out = derive(TDMStoreInst=True, LDSSegmentInterleave=1, LDSSegmentBRotate=1,
                      ProblemType={"DestDataType": "S"})
    assert sol["Valid"], out
    assert sol["TDMStoreInst"] and sol["LDSSegmentBRotate"]
    assert not sol["_WaveTileContiguousB"]


@pytest.mark.parametrize("source_swap", [False, True])
@pytest.mark.parametrize("dtype,dest,inst_k,depth_u,mx_block", [
    ("F8", "F8", 128, 256, 0),
    ("H", "H", 32, 128, 0),
    ("B", "B", 32, 128, 0),
    ("F4", "H", 128, 256, 32),
    ("H", "S", 32, 128, 0),
    ("B8", "B8", 128, 256, 0),
    ("F8", "B", 128, 256, 0),
    ("F8", "S", 128, 256, 32),
])
def test_b_priority_tdm_store_stages_converted_types(derive, assembler, source_swap,
                                                       dtype, dest, inst_k, depth_u, mx_block):
    from codegen_harness import emit_one_kernel
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.create_library.run import generateKernelObjectsFromSolutions

    problem = {"DataType": dtype, "DestDataType": dest, "MXBlockA": mx_block, "MXBlockB": mx_block}
    if mx_block:
        problem.update(DataTypeMXSA="E8", DataTypeMXSB="E8")
    sol, out = derive(TDMStoreInst=True, SourceSwap=source_swap,
                      mi=[16, 16, inst_k, 1, 1, 4, 8, 2, 2],
                      DepthU=depth_u, VectorWidthA=4, ProblemType=problem)
    assert sol["Valid"], out
    assert sol["TDMStoreInst"] and sol["_WaveTileContiguousB"]
    bpe = int(sol["ProblemType"]["DestDataType"].numBytes())
    pitch = sol["MacroTile0"] + sol["_TDMStoreLdsPad"]
    assert sol["_TDMStoreLdsOffset"] + bpe * pitch * sol["MacroTile1"] <= sol["LdsNumBytes"]

    kernel, = generateKernelObjectsFromSolutions([sol])
    name, source, error = emit_one_kernel(KernelWriterAssembly(assembler, DebugConfig()),
                                         kernel, canonical=False)
    assert error == 0, name
    epilogue = source.rsplit("all waves are done with the main-loop LDS", 1)[1]
    assert "tensor_store_from_lds" in epilogue and "v_swap_b32" not in epilogue
    assert epilogue.index("wait for the TDM load of C") < epilogue.index("every wave has staged its part of the tile")


@pytest.mark.parametrize("tile,half_plr", [(6, 2), (7, 1)])
@pytest.mark.parametrize("source_swap", [False, True])
def test_b_priority_tdm_store_stages_the_whole_output(derive, assembler, tile, half_plr, source_swap):
    from codegen_harness import emit_one_kernel
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.create_library.run import generateKernelObjectsFromSolutions

    sol, out = derive(mi=[16, 16, 128, 1, 1, 8, tile, 2, 2],
                      VectorWidthA=-1, VectorWidthB=-1, HalfPLR=half_plr,
                      SourceSwap=source_swap, PrefetchGlobalRead=1,
                      TDMStoreInst=True, StoreVectorWidth=8, ProblemType={"DestDataType": "S"})
    assert sol["Valid"], out
    assert sol["TDMStoreInst"] and sol["_WaveTileContiguousB"]
    pitch = sol["MacroTile0"] + sol["_TDMStoreLdsPad"]
    assert sol["_TDMStoreLdsOffset"] + 4 * pitch * sol["MacroTile1"] <= sol["LdsNumBytes"]
    kernel, = generateKernelObjectsFromSolutions([sol])
    name, source, error = emit_one_kernel(KernelWriterAssembly(assembler, DebugConfig()),
                                          kernel, canonical=False)
    assert error == 0, name
    # The beta path reuses main-loop LDS for C and D and covers the full output tile.
    epilogue = source.rsplit("all waves are done with the main-loop LDS", 1)[1]
    assert "v_swap_b32" not in epilogue
    stages = ("tensor_load_to_lds", "wait for the TDM load of C", "ds_load_b128",
              "ds_store_b128", "every wave has staged its part of the tile", "tensor_store_from_lds")
    positions = [epilogue.index(stage) for stage in stages]
    assert positions == sorted(positions)
    for instruction in ("ds_load_b128", "ds_store_b128"):
        assert epilogue.count(instruction) * 16 * sol["NumThreads"] == 4 * sol["MacroTile0"] * sol["MacroTile1"]


@pytest.mark.parametrize("tile,expected", [
    ((6, 8), "A"), ((7, 8), "A"), ((8, 6), "B"), ((8, 7), "B"),
])
@pytest.mark.parametrize("source_swap", [False, True])
@pytest.mark.parametrize("tdm_store", [False, True])
def test_auto_widths_with_both_stores(derive, tile, expected, source_swap, tdm_store):
    sol, out = derive(mi=[16, 16, 128, 1, 1, *tile, 2, 2],
                      LDSSegmentInterleave=1 if expected == "A" else 2,
                      VectorWidthA=-1, VectorWidthB=-1, SourceSwap=source_swap,
                      PrefetchGlobalRead=1, TDMStoreInst=tdm_store, ProblemType={"DestDataType": "S"})
    assert sol["Valid"], out
    assert sol["_WaveTileContiguousA"] == (expected == "A")
    assert sol["_WaveTileContiguousB"] == (expected == "B")


@pytest.mark.parametrize("tile,half_plr,width", [(6, 2, 2), (7, 1, 1)])
@pytest.mark.parametrize("source_swap", [False, True])
def test_b_priority_allocates_only_used_read_windows(derive, assembler, tile, half_plr,
                                                    width, source_swap):
    import re
    from codegen_harness import emit_one_kernel
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.create_library.run import generateKernelObjectsFromSolutions

    sol, out = derive(mi=[16, 16, 128, 1, 1, 8, tile, 2, 2],
                      VectorWidthA=-1, VectorWidthB=-1, SourceSwap=source_swap,
                      HalfPLR=half_plr, PrefetchGlobalRead=1,
                      StoreVectorWidth=1 if source_swap else 8,
                      ProblemType={"DestDataType": "S"})
    assert sol["Valid"], out
    assert sol["_WaveTileContiguousB"]
    assert (sol["VectorWidthA"], sol["VectorWidthB"]) == (8, width)
    kernel, = generateKernelObjectsFromSolutions([sol])
    name, source, error = emit_one_kernel(KernelWriterAssembly(assembler, DebugConfig()),
                                         kernel, canonical=False)
    assert error == 0, name
    b_loads = [line for line in source.splitlines()
               if line.startswith("ds_load_") and "vgprLocalReadAddrB" in line]
    assert b_loads
    # Check every generated load, including the HalfPLR loop copies and tail.
    # The wave's component selection is already part of its base address.
    used = {int(re.search(r"vgprLocalReadAddrB(?:\+(\d+))?", line)[1] or 0)
            for line in b_loads}
    assert used == {0}
    assert not re.search(r"vgprLocalReadAddrB\+[1-9]\d*", source)
    assert sol["LDSSegInterleaveOffsets"]["readAddressWindowsB"] == [0]


@pytest.mark.parametrize("source_swap", [False, True])
def test_b_priority_retains_used_window_inside_large_component(derive, assembler, source_swap):
    import re
    from codegen_harness import emit_one_kernel
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.create_library.run import generateKernelObjectsFromSolutions

    sol, out = derive(mi=[16, 16, 128, 1, 1, 1, 9, 2, 2], DepthU=512,
                      VectorWidthA=1, VectorWidthB=1, LdsPadA=0, LdsPadB=0,
                      SourceSwap=source_swap, PrefetchGlobalRead=1,
                      ProblemType={"DestDataType": "S"})
    assert sol["Valid"], out
    assert sol["_WaveTileContiguousB"]
    kernel, = generateKernelObjectsFromSolutions([sol])
    name, source, error = emit_one_kernel(KernelWriterAssembly(assembler, DebugConfig()),
                                         kernel, canonical=False)
    assert error == 0, name
    b_loads = [line for line in source.splitlines()
               if line.startswith("ds_load_") and "vgprLocalReadAddrB" in line]
    used = {int(re.search(r"vgprLocalReadAddrB(?:\+(\d+))?", line)[1] or 0)
            for line in b_loads}
    # The ninth B tile is 64 KiB from this wave's component base, so its
    # emitted loads must retain a second register even with component-local reads.
    assert used == {0, 1}
    assert sol["LDSSegInterleaveOffsets"]["readAddressWindowsB"] == [0, 1]
    assert {int(index) for index in re.findall(r"vgprLocalReadAddrB\+(\d+)", source)} == used


@pytest.mark.parametrize("wta,vwa,tile,width,du,pad,block", [
    (4, 4, 7, 1, 256, 16, 256), (4, 4, 6, 2, 256, 16, 512),
    (4, 4, 8, 4, 256, 16, 1024), (4, 4, 7, 1, 256, 0, 0),
    (1, 1, 9, 1, 512, 0, 0),  # A legal B component whose reads span two windows.
    # Interleaved A crosses components after one, two or three vector groups.
    (4, 2, 8, 4, 256, 16, 1024), (8, 2, 6, 2, 256, 16, 512), (6, 1, 8, 4, 256, 16, 1024),
])
@pytest.mark.parametrize("source_swap", [False, True])
def test_b_priority_emitted_reads_match_tdm_writes(derive, assembler, monkeypatch,
                                                 wta, vwa, tile, width, du, pad, block, source_swap):
    import re
    from codegen_harness import emit_one_kernel
    from test_segment_interleave_policy import _execute_scale_addresses
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.Components.LocalRead import LocalReadMFMA
    from tensilelite.Components.LraTileAssignment import LraTileAssignmentMFMA
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.create_library.run import generateKernelObjectsFromSolutions

    init, loads = {tc: {} for tc in ("A", "B")}, {}
    original_assignment = LraTileAssignmentMFMA.__call__

    def assignment(self, writer, kernel, tp):
        result = original_assignment(self, writer, kernel, tp)
        if tp["tensorChar"] in init:
            init[tp["tensorChar"]].setdefault("assignment", str(result))
        return result

    monkeypatch.setattr(LraTileAssignmentMFMA, "__call__", assignment)
    methods = ("lraFinalOffset", "lraDeclareAddresses", "lraSwapAddressesForDTLPad")
    for method in (*methods, "localReadSwapOffsets"):
        original = getattr(KernelWriterAssembly, method)

        def address(self, kernel, *args, _original=original, _method=method, **kwargs):
            result = _original(self, kernel, *args, **kwargs)
            tp = next((a for a in args if isinstance(a, dict) and "tensorChar" in a), {})
            if tp.get("tensorChar") in init:
                init[tp["tensorChar"]].setdefault(_method, str(result))
            return result

        monkeypatch.setattr(KernelWriterAssembly, method, address)
    original_read = LocalReadMFMA.__call__

    def read(self, writer, kernel, buffer_idx, iui, epsi, tp):
        result = original_read(self, writer, kernel, buffer_idx, iui, epsi, tp)
        if tp["tensorChar"] in init and not writer.states.inTailLoop:
            loads.setdefault(tp["tensorChar"], str(result[0]))
        return result

    monkeypatch.setattr(LocalReadMFMA, "__call__", read)
    sol, out = derive(mi=[16, 16, 128, 1, 1, wta, tile, 2, 2], SourceSwap=source_swap,
                      VectorWidthA=vwa, VectorWidthB=width, DepthU=du,
                      LdsPadA=0 if du == 512 else -1,
                      LdsPadB=pad, LdsBlockSizePerPadB=block)
    assert sol["Valid"], out
    kernel, = generateKernelObjectsFromSolutions([sol])
    writer = KernelWriterAssembly(assembler, DebugConfig())
    name, _, error = emit_one_kernel(writer, kernel, canonical=False)
    assert error == 0, name
    offsets = sol["LDSSegInterleaveOffsets"]
    for idx, tc in enumerate(("A", "B")):
        source = "\n".join(init[tc][key] for key in ("assignment", *methods))
        # Execute the real ping/pong swap, which swaps the base and then
        # regenerates +64 KiB windows. XORing each window by the base mask
        # would be incorrect when a component itself crosses 64 KiB.
        lane_regs = [[_execute_scale_addresses(phase_source, serial)[0]
                      for serial in range(128)]
                     for phase_source in (source, source + "\n" + init[tc]["localReadSwapOffsets"])]
        _, normalize = _execute_scale_addresses(source, 0)
        vw, du = sol["VectorWidth" + tc], sol["DepthU"]
        half_rows = sol["MacroTile%u" % idx] // 2
        pad_block, pad_bytes = sol["LdsBlockSizePerPad" + tc], sol["LdsPad" + tc]
        # TDM still partitions each tensor into two physical producer pieces.
        # Execute its emitted component base independently of the reader.
        bases = []
        for component in (0, 1):
            module = KernelWriterAssembly.tdmWaveLdsAddr(
                None, sol, tc, 2, half_rows * du, sol["LdsOffset" + tc],
                pad_block, pad_bytes, 80, 81)
            regs, _ = _execute_scale_addresses(f"s_mov_b32 s80, {component}\n{module}", 0)
            bases.append(regs["s80"])
        instructions = [line for line in loads[tc].splitlines() if line.startswith("ds_load_")]
        assert instructions
        for line in instructions:
            bits, addr, immediate = re.search(
                r"ds_load_b(\d+) v\[[^]]+\], (v\[[^]]+\]) offset:(\d+)", line).groups()
            fields = dict((k, int(v)) for k, v in re.findall(r"(\w+)=(\d+)", line))
            assert int(bits) == 128 and fields["lro"] == fields["swapByteOffset"] == 0
            for serial in range(128):
                wave, lane = divmod(serial, 32)
                # FP8 WMMA: each half-wave takes alternating 16-byte K chunks.
                row = (lane % 16) * vw + fields["eIdx"]
                row += ((wave // 2 + 2 * fields["vIdx"]) * 16 * vw if tc == "A"
                        else (wave % 2) * half_rows + fields["vIdx"] * 16 * vw)
                k = (lane // 16) * 16 + fields["rIdx"] * 32
                component, within_row = divmod(row, half_rows)
                raw = within_row * du + k
                padded = raw + (raw // pad_block * pad_bytes if pad_block else 0)
                for phase in (0, 1):
                    actual = lane_regs[phase][serial][normalize(addr)] + int(immediate)
                    expected = bases[component] + padded + phase * offsets["bufferStride" + tc]
                    assert actual == expected, (tc, wave, lane, phase, line)
                    assert actual + 16 <= sol["LdsNumBytes"]
