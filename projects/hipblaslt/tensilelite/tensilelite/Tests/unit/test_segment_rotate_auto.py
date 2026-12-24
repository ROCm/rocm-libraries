# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import copy

import pytest

from tensilelite.Common.GlobalParameters import defaultSolution, globalParameters
from tensilelite.Common.ValidParameters import validParameters
from tensilelite.SolutionStructs.Solution import Solution

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def _gp_gfx1250(gfx1250_iim):
    from tensilelite.Common.GlobalParameters import assignGlobalParameters

    saved = (copy.deepcopy(dict(globalParameters)), copy.deepcopy(dict(validParameters)),
             copy.deepcopy(dict(defaultSolution)))
    assignGlobalParameters({}, gfx1250_iim)
    yield
    for target, state in zip((globalParameters, validParameters, defaultSolution), saved):
        target.clear()
        target.update(state)


MI_1X4 = [16, 16, 128, 1, 1, 8, 2, 1, 4]
MI_2X2 = [16, 16, 128, 1, 1, 4, 4, 2, 2]


def _params(iim, mi, vwa, vwb, rotate_a, rotate_b, lsi=1, **ovr):
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import (
        matrixInstructionToMIParameters,
    )

    isa = gfxToIsa("gfx1250")
    problem_type = {
        "OperationType": "GEMM", "DataType": "F8", "DestDataType": "s", "ComputeDataType": "s",
        "HighPrecisionAccumulate": True, "TransposeA": True, "TransposeB": False,
        "UseBeta": True, "Batched": True,
    }
    params = {
        "ProblemType": problem_type, "ISA": isa, "MatrixInstruction": mi,
        "WorkGroup": [16, 16, 1], "WavefrontSize": 32, "DepthU": 256,
        "KernelLanguage": "Assembly", "PrefetchGlobalRead": 2, "PrefetchLocalRead": 1,
        "ScheduleIterAlg": 4, "StaggerU": 0, "GlobalSplitU": 1, "InnerUnroll": 1,
        "TransposeLDS": -1, "LdsPadA": -1, "LdsPadB": -1,
        "LdsBlockSizePerPadA": -1, "LdsBlockSizePerPadB": -1, "1LDSBuffer": 0,
        "VectorWidthA": vwa, "VectorWidthB": vwb, "StoreVectorWidth": -1,
        "GlobalReadVectorWidthA": -1, "GlobalReadVectorWidthB": -1, "LocalReadVectorWidth": -1,
        "SourceSwap": True, "ExpandPointerSwap": False,
        "GlobalSplitUAlgorithm": "MultipleBuffer", "TDMInst": 3, "TDMIterateMode": -1,
        "HalfPLR": 0, "TDMSplit": False, "LDSTrInst": False, "LDSSegmentInterleave": lsi,
        "LDSSegmentARotate": rotate_a, "LDSSegmentBRotate": rotate_b,
        "StreamK": 0, "PrefetchAcrossPersistent": 0,
        "UseSubtileImpl": False, "StoreRemapVectorWidth": 0, "DirectToVgprA": False,
        "DirectToVgprB": False, "DirectToVgprSparseMetadata": False, "WorkGroupMapping": 1,
        "UseSgprForGRO": 0, "ForceDisableShadowInit": True,
    }
    params.update(ovr)
    params.update(matrixInstructionToMIParameters(
        mi, isa, params["WavefrontSize"], problem_type, params["WorkGroup"], iim))
    return params


@pytest.fixture(scope="module")
def build(_gp_gfx1250, gfx1250_iim, assembler):
    def make(*args, **kwargs):
        return Solution(_params(gfx1250_iim, *args, **kwargs), False, True, False, assembler, gfx1250_iim)

    return make


def _resolved(sol):
    return sol["LDSSegmentARotate"], sol["LDSSegmentBRotate"]


@pytest.mark.parametrize("vwb, rotate_a, rotate_b, expected", [
    (1, -1, -1, (1, 1)),
    (1, 0, -1, (0, 1)),
    (1, -1, 1, (1, 1)),
    (1, 1, -1, (1, 1)),
    (1, 0, 1, (0, 1)),
    (2, -1, 0, (1, 0)),
    (2, 0, 0, (0, 0)),
])
def test_auto_resolution_on_1x4(build, vwb, rotate_a, rotate_b, expected):
    sol = build(MI_1X4, 4, vwb, rotate_a, rotate_b)
    assert sol["Valid"]
    assert _resolved(sol) == expected


def test_auto_falls_back_when_gate_fails(build):
    sol = build(MI_1X4, 8, 2, -1, -1)
    assert sol["Valid"]
    assert _resolved(sol) == (0, 0)
    sol = build(MI_1X4, 8, 1, -1, -1)
    assert sol["Valid"]
    assert _resolved(sol) == (0, 1)


def test_auto_never_rejects_but_forced_a_does(build):
    assert build(MI_1X4, 4, 2, 0, -1)["Valid"]
    assert not build(MI_1X4, 8, 2, 1, -1)["Valid"]


def test_forced_a_with_auto_b_falls_back_to_a_only(build):
    sol = build(MI_1X4, 4, 2, 1, -1)
    assert sol["Valid"]
    assert _resolved(sol) == (1, 0)
    sol = build(MI_1X4, 4, 1, 1, -1)
    assert sol["Valid"]
    assert _resolved(sol) == (1, 1)


def test_auto_picks_a_only_when_b_is_coarse(build):
    sol = build(MI_1X4, 4, 2, -1, -1)
    assert sol["Valid"]
    assert _resolved(sol) == (1, 0)


def test_auto_caps_auto_vector_widths_on_1x4(build):
    sol = build(MI_1X4, -1, -1, -1, -1)
    assert sol["Valid"]
    assert _resolved(sol) == (1, 1)
    assert (sol["VectorWidthA"], sol["VectorWidthB"]) == (4, 1)


def test_auto_keeps_explicit_vector_widths(build):
    sol = build(MI_1X4, 8, -1, -1, -1)
    assert sol["Valid"]
    assert _resolved(sol) == (0, 1)
    assert sol["VectorWidthA"] == 8


def test_auto_prefers_a_only_on_1x2_lsu2(build):
    sol = build([16, 16, 128, 1, 1, 8, 4, 1, 2], -1, -1, -1, -1, WorkGroup=[16, 16, 2], LocalSplitU=2)
    assert sol["Valid"]
    assert _resolved(sol) == (1, 0)
    assert (sol["VectorWidthA"], sol["VectorWidthB"]) == (4, 4)


def test_auto_on_2x2_caps_vwb_for_b_only(build):
    sol = build(MI_2X2, -1, -1, -1, -1)
    assert sol["Valid"]
    assert _resolved(sol) == (0, 1)
    assert sol["VectorWidthB"] == 2


def test_auto_on_2x2_uses_b_only(build):
    sol = build(MI_2X2, 4, 1, -1, -1)
    assert sol["Valid"]
    assert _resolved(sol) == (0, 1)


@pytest.mark.parametrize("lsi", [0, -1])
def test_auto_is_off_without_forced_interleave(build, lsi):
    sol = build(MI_1X4, 4, 2, -1, -1, lsi=lsi)
    assert sol["Valid"]
    assert _resolved(sol) == (0, 0)


def test_auto_matches_explicit_kernel(build):
    from tensilelite.SolutionStructs.Naming import getKernelNameMin

    auto = build(MI_1X4, 4, 1, -1, -1)
    explicit = build(MI_1X4, 4, 1, 1, 1)
    assert getKernelNameMin(auto, {}) == getKernelNameMin(explicit, {})


def test_rotate_auto_candidate_order():
    order = Solution._rotateAutoCandidates
    base = {"MIWaveGroup": [1, 4], "LocalSplitU": 1}
    assert order({**base, "LDSSegmentARotate": -1, "LDSSegmentBRotate": -1}) == [(1, 1), (1, 0), (0, 1), (0, 0)]
    assert order({**base, "LDSSegmentARotate": 0, "LDSSegmentBRotate": -1}) == [(0, 1), (0, 0)]
    assert order({**base, "LDSSegmentARotate": 1, "LDSSegmentBRotate": -1}) == [(1, 1), (1, 0)]
    assert order({**base, "LDSSegmentARotate": 1, "LDSSegmentBRotate": 0}) is None
    lsu2 = {"MIWaveGroup": [1, 2], "LocalSplitU": 2, "LDSSegmentARotate": -1, "LDSSegmentBRotate": -1}
    assert order(lsu2) == [(1, 0), (1, 1), (0, 1), (0, 0)]


def test_cap_rotate_vector_width_only_touches_auto_widths():
    def cand(**ovr):
        c = {"MIWaveTile": [8, 2], "VectorWidthA": 8, "VectorWidthB": 2, "_inputVWA_was_auto": True,
             "_inputVWB_was_auto": True, "ProblemType": {"MXBlockA": 32}, "DirectToVgprA": False}
        c.update(ovr)
        return c
    c = cand()
    Solution._capRotateVectorWidth(c, 1, 1)
    assert (c["VectorWidthA"], c["VectorWidthB"], c["VectorWidthMXSA"]) == (4, 1, 4)
    c = cand(_inputVWA_was_auto=False)
    Solution._capRotateVectorWidth(c, 1, 0)
    assert (c["VectorWidthA"], c["VectorWidthB"]) == (8, 2)
    c = cand(MIWaveTile=[6, 2], VectorWidthA=2)
    Solution._capRotateVectorWidth(c, 1, 0)
    assert c["VectorWidthA"] == 2
