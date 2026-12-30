# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""LDSSegmentInterleave with LocalSplitU>1 in persistent StaticGrid kernels on gfx1250.

DataParallel and StreamK kernels take the layouts of the non-persistent kernel, whose
addresses test_segment_interleave_lsu.py checks. These tests check what a persistent
kernel derives: which combinations are accepted, the resolved values and the LDS layout.
The GPU config gemm/gfx12/lsu_gfx1250.yaml checks the results of the generated kernels.
"""

import pytest

from tensilelite.SolutionStructs.segment_interleave import (
    _footprint, _tensor_footprint, paired_buffer_layout_reason)
from test_segment_interleave_lsu import _BF16, _LSU_CONFIGS, _MXF8
from test_segment_interleave_policy import _lds_configuration, derive  # noqa: F401
from test_halfplr_streamk_rejects import _gp_gfx1250  # noqa: F401

pytestmark = pytest.mark.unit

_MODES = {
    "DataParallel": dict(StreamK=3, GlobalSplitU=0, StreamKForceDPOnly=1),
    "StreamK": dict(StreamK=3, GlobalSplitU=0, StreamKForceDPOnly=0),
}
# Every MIWaveGroup, with and without paired buffers and MX scales.
_NAMES = ["1x2_lsu2", "1x1_lsu4", "2x1_lsu2_paired",
          "mx_2x1_lsu2", "mx_1x1_lsu4", "mx_1x2_lsu2_paired"]
_VECTORS = {"UseBias": 1, "BiasDataTypeList": ["s"], "UseScaleAlphaVec": 1}


def _derive(derive, mode, lsi, name, vectors=False, **extra):
    params = dict(_LSU_CONFIGS[name])
    problemType = dict(params.pop("ProblemType", _BF16))
    if vectors:
        problemType.update(_VECTORS)
    params.update(_MODES.get(mode, {}))
    params.update(extra)
    return derive(lsi, HalfPLR=0, ProblemType=problemType, **params)


@pytest.mark.parametrize("name", _NAMES)
@pytest.mark.parametrize("mode", _MODES)
def test_forced_interleave_takes_the_non_persistent_layout(derive, mode, name):
    # ForceDisableShadowInit lets a persistent MX kernel pair, as the non-persistent one does.
    extra = dict(ForceDisableShadowInit=True) if name.startswith("mx_") else {}
    reference, out = _derive(derive, None, 1, name, **extra)
    assert reference["Valid"], out
    sol, out = _derive(derive, mode, 1, name, **extra)
    assert sol["Valid"], out
    assert sol["TileProcessingStrategy"] == mode and sol["WorkAssignment"] == "StaticGrid"
    assert sol["LDSSegmentInterleave"] == 1
    assert bool(sol["LDSSegInterleaveOffsets"].get("pairedBuffers")) is name.endswith("_paired")
    assert _lds_configuration(sol) == _lds_configuration(reference)


@pytest.mark.parametrize("name", _NAMES)
@pytest.mark.parametrize("mode", _MODES)
def test_auto_interleave_follows_the_non_persistent_choice(derive, mode, name):
    reference, out = _derive(derive, None, -1, name)
    assert reference["Valid"], out
    sol, out = _derive(derive, mode, -1, name)
    assert sol["Valid"], out
    # Auto takes the layouts that do not grow LDS.
    assert (sol["LDSSegmentInterleave"] == reference["LDSSegmentInterleave"]
            == int(name.endswith("_paired")))


@pytest.mark.parametrize("mode", _MODES)
def test_prefetch_across_persistent_stays_rejected(derive, mode):
    # A geometry whose PrefetchAcrossPersistent kernel is valid without interleave.
    overrides = dict(PrefetchAcrossPersistent=1, DepthU=64)
    base, out = _derive(derive, mode, 0, "1x2_lsu2", **overrides)
    assert base["Valid"] and base["PrefetchAcrossPersistent"] == 1, out
    forced, out = _derive(derive, mode, 1, "1x2_lsu2", **overrides)
    assert not forced["Valid"]
    assert "LocalSplitU>1 with PrefetchAcrossPersistent" in out
    auto, out = _derive(derive, mode, -1, "1x2_lsu2", **overrides)
    assert auto["Valid"] and auto["LDSSegmentInterleave"] == 0, out


def _component_regions(sol, buffer):
    """(start, end, name) of every A/B component and scale block in one of the two buffers."""
    state, o = dict(sol._state), sol["LDSSegInterleaveOffsets"]
    regions = []
    for tc in ("A", "B", "MXSA", "MXSB"):
        if tc in ("A", "B"):
            whole = o.get("aBaseline" if tc == "A" else "bBaseline", False)
            size = _tensor_footprint(state, tc) if whole else _footprint(state, tc)
            components = 1 if whole else 2
        elif "ldsBase" + tc in o:
            size, components = int(sol["LdsNumElementsAligned" + tc]), 1
        else:
            continue
        for comp in range(components):
            start = (o.get("ldsBase" + tc, sol["LdsOffsetA"]) + comp * o["writeStrideBytes"]
                     + buffer * sol["LdsOffsetA_Blk"])
            regions.append((start, start + size, "%s%d buffer %d" % (tc, comp, buffer)))
    return sorted(regions)


@pytest.mark.parametrize("name", _NAMES)
@pytest.mark.parametrize("mode", _MODES)
def test_lds_regions_fit_and_do_not_overlap(derive, mode, name):
    sol, out = _derive(derive, mode, 1, name, vectors=True)
    assert sol["Valid"], out
    o = sol["LDSSegInterleaveOffsets"]
    if o.get("pairedBuffers"):
        assert paired_buffer_layout_reason(dict(sol._state), o) is None
    else:
        first, second = (_component_regions(sol, buffer) for buffer in (0, 1))
        regions = first + second
        for left, right in zip(regions, regions[1:]):
            assert left[1] <= right[0], (left, right)
        # The tail loop tells the buffers apart by comparing an address with the buffer size.
        assert first[-1][1] <= sol["LdsOffsetA_Blk"]
        assert second[-1][1] <= sol["LdsNumBytes"]
    # The reduction scratch and the epilogue vectors reuse the component storage in turn.
    reduction = (sol["LocalSplitU"] * sol["MacroTile0"] * sol["MacroTile1"]
                 * int(sol["ProblemType"]["ComputeDataType"].numBytes()))
    assert sol["LocalSplitUReuseLDS"] == 1 and sol["LdsOffsetLSU"] == 0
    assert reduction <= sol["LdsNumBytes"] <= sol["MaxLDS"]
    assert sol["_PersistentVectorEpilogueLds"] and sol["LdsOffsetBias"] == 0


def test_data_parallel_kernel_with_epilogue_vectors_generates(derive, assembler):
    # The reduction and the vector stores share a basic block in a DataParallel tile.
    # StinkyTofu aborts on a block that mixes LDS accesses with and without a memory token.
    from codegen_harness import emit_one_kernel
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.create_library.run import generateKernelObjectsFromSolutions

    sol, out = _derive(derive, "DataParallel", 1, "1x2_lsu2", vectors=True)
    assert sol["Valid"], out
    kernel, = generateKernelObjectsFromSolutions([sol])
    name, _, error = emit_one_kernel(KernelWriterAssembly(assembler, DebugConfig()), kernel,
                                     canonical=False)
    assert error == 0, name


# ---- A and B segment rotation ([1,2] and [2,1] with LSU=2) ----

_MI_1X2 = [16, 16, 128, 1, 1, 8, 4, 1, 2]
_MI_2X1 = [16, 16, 128, 1, 1, 8, 4, 2, 1]
# name: (mi, VectorWidthA, VectorWidthB, LDSSegmentARotate, LDSSegmentBRotate, ProblemType)
_ROTATE_CONFIGS = {
    "a_only": (_MI_1X2, 4, 4, 1, 0, {}),
    "b_only_2x1": (_MI_2X1, 8, 1, 0, 1, {}),
    "mx_a_and_b": (_MI_1X2, 4, 1, 1, 1, _MXF8),
}


def _derive_rotate(derive, mode, name, **extra):
    mi, vwa, vwb, rotateA, rotateB, problemType = _ROTATE_CONFIGS[name]
    params = dict(mi=mi, WorkGroup=[16, 16, 2], VectorWidthA=vwa, VectorWidthB=vwb,
                  LDSSegmentARotate=rotateA, LDSSegmentBRotate=rotateB,
                  ForceDisableShadowInit=bool(problemType), ProblemType=dict(problemType))
    params.update(_MODES.get(mode, {}))
    params.update(extra)
    return derive(1, HalfPLR=0, **params)


@pytest.mark.parametrize("name", _ROTATE_CONFIGS)
@pytest.mark.parametrize("mode", _MODES)
def test_rotation_resolves_with_the_non_persistent_layout(derive, mode, name):
    reference, out = _derive_rotate(derive, None, name)
    assert reference["Valid"], out
    sol, out = _derive_rotate(derive, mode, name)
    assert sol["Valid"], out
    assert sol["TileProcessingStrategy"] == mode and sol["LocalSplitU"] == 2
    assert (sol["LDSSegmentARotate"], sol["LDSSegmentBRotate"]) == _ROTATE_CONFIGS[name][3:5]
    assert _lds_configuration(sol) == _lds_configuration(reference)


@pytest.mark.parametrize("mode", _MODES)
def test_auto_rotation_follows_the_non_persistent_choice(derive, mode):
    auto = dict(VectorWidthA=-1, VectorWidthB=-1, LDSSegmentARotate=-1, LDSSegmentBRotate=-1)
    reference, out = _derive_rotate(derive, None, "a_only", **auto)
    assert reference["Valid"], out
    sol, out = _derive_rotate(derive, mode, "a_only", **auto)
    assert sol["Valid"], out
    for key in ("LDSSegmentARotate", "LDSSegmentBRotate", "VectorWidthA", "VectorWidthB"):
        assert sol[key] == reference[key], key
    assert (sol["LDSSegmentARotate"], sol["LDSSegmentBRotate"]) == (1, 0)


@pytest.mark.parametrize("mode", _MODES)
def test_rotation_with_prefetch_across_persistent_stays_rejected(derive, mode):
    sol, out = _derive_rotate(derive, mode, "a_only", PrefetchAcrossPersistent=1)
    assert not sol["Valid"]
    assert "LocalSplitU>1 with PrefetchAcrossPersistent" in out
