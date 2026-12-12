# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""gfx11 WMMA: VectorWidth > 1 on an M/N-major operand is rejected with ConvertAfterDS.

The gfx11 M/N-major VectorWidth repack (KernelWriter.wmmaV1VWPack) only handles plain
16-bit LDS data, so Solution validation rejects the ConvertAfterDS combination instead
of miscompiling it. Builds real gfx1151 Solutions in-process and checks both the reject
and the neighbouring combinations (including gfx1201) that must stay valid.
"""

import contextlib
import copy

import pytest

from tensilelite.Common.GlobalParameters import defaultSolution
from tensilelite.SolutionStructs.Solution import Solution

pytestmark = pytest.mark.unit

_PRISTINE_DEFAULT_SOLUTION = copy.deepcopy(dict(defaultSolution))

_REASON = "gfx11 WMMA: VectorWidth%s > 1 on an M/N-major operand is not supported with ConvertAfterDS"


@contextlib.contextmanager
def _globalsFor(iim):
    """Assign process-global parameters for ``iim``; restore the previous state after."""
    from tensilelite.Common.GlobalParameters import globalParameters, assignGlobalParameters
    from tensilelite.Common.ValidParameters import validParameters

    saved_gp = copy.deepcopy(dict(globalParameters))
    saved_vp = copy.deepcopy(dict(validParameters))
    saved_ds = copy.deepcopy(dict(defaultSolution))
    defaultSolution.clear()
    defaultSolution.update(copy.deepcopy(_PRISTINE_DEFAULT_SOLUTION))
    assignGlobalParameters({}, iim)
    try:
        yield
    finally:
        globalParameters.clear()
        globalParameters.update(saved_gp)
        validParameters.clear()
        validParameters.update(saved_vp)
        defaultSolution.clear()
        defaultSolution.update(saved_ds)


@pytest.fixture(scope="module")
def gfx1151_iim():
    from toolchain_test_helpers import shared_isa_info_map_or_skip

    return shared_isa_info_map_or_skip("gfx1151")


@pytest.fixture(scope="module")
def _gp_gfx1151(gfx1151_iim):
    with _globalsFor(gfx1151_iim):
        yield


def _derive(iim, assembler, capsys, problemType, mi, arch="gfx1151", **overrides):
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import (
        matrixInstructionToMIParameters,
    )

    isa = gfxToIsa(arch)
    pt = {
        "OperationType": "GEMM",
        "DataType": "h",
        "DataTypeA": "s",
        "DataTypeB": "s",
        "DestDataType": "h",
        "ComputeDataType": "s",
        "HighPrecisionAccumulate": True,
        "TransposeA": False,
        "TransposeB": False,
        "UseBeta": True,
        "Batched": True,
    }
    pt.update(problemType)
    params = {
        "ProblemType": pt,
        "ISA": isa,
        "MatrixInstruction": mi,
        "WorkGroup": [64, 2, 1],
        "WavefrontSize": 32,
        "DepthU": 32,
        "KernelLanguage": "Assembly",
        "PrefetchGlobalRead": 1,
        "PrefetchLocalRead": 1,
        "ScheduleIterAlg": 3,
        "LocalReadVectorWidth": 16,
        "SourceSwap": True,
        "ClusterLocalRead": 0,
        "ConvertAfterDS": True,
        "VectorWidthA": 1,
        "VectorWidthB": 1,
    }
    params.update(overrides)
    params.update(matrixInstructionToMIParameters(mi, isa, 32, pt, params["WorkGroup"], iim))
    sol = Solution(params, False, True, False, assembler, iim)
    return sol, capsys.readouterr().out


# MIWaveTile [2,1] gives room for VectorWidthA=2, [1,2] for VectorWidthB=2.
_MI_A = [16, 16, 16, 1, 1, 2, 1, 4, 1]
_MI_B = [16, 16, 16, 1, 1, 1, 2, 4, 1]


@pytest.mark.parametrize(
    "tc, problemType, mi",
    [
        ("A", {}, _MI_A),                                        # NN: A is M-major
        ("A", {"DataType": "h", "DataTypeA": "F8", "DataTypeB": "h"}, _MI_A),
        ("B", {"TransposeB": True}, _MI_B),                      # NT: B is N-major
    ],
    ids=["A_s2h", "A_f8", "B_s2h"],
)
def test_mn_major_vw2_with_convertafterds_is_rejected(
    _gp_gfx1151, gfx1151_iim, assembler, capsys, tc, problemType, mi
):
    sol, out = _derive(gfx1151_iim, assembler, capsys, problemType, mi, **{"VectorWidth%s" % tc: 2})
    assert sol.get("Valid") is False
    assert _REASON % tc in out, out


@pytest.mark.parametrize(
    "problemType, mi, overrides",
    [
        ({}, _MI_A, {"VectorWidthA": 1}),                        # VW=1: nothing to repack
        ({}, _MI_A, {"VectorWidthA": 2, "ConvertAfterDS": False}),
        ({"TransposeA": True}, _MI_A, {"VectorWidthA": 2}),      # A is K-major
        ({}, _MI_B, {"VectorWidthB": 2}),                        # B is K-major
        ({}, _MI_A, {"VectorWidthA": 2, "TransposeLDS": 2}),
    ],
    ids=["vw1", "no_cads", "A_kmajor", "B_kmajor", "tlds2"],
)
def test_neighbouring_combinations_stay_valid(
    _gp_gfx1151, gfx1151_iim, assembler, capsys, problemType, mi, overrides
):
    sol, out = _derive(gfx1151_iim, assembler, capsys, problemType, mi, **overrides)
    assert sol.get("Valid") is True, out
    # The requested VectorWidth survives, so the case really exercises VW > 1.
    for key in ("VectorWidthA", "VectorWidthB"):
        if key in overrides:
            assert sol[key] == overrides[key]


def test_non_gfx11_wmma_is_not_rejected(assembler, capsys):
    """The repack limitation is gfx11-only: gfx1201 (WMMA v2) keeps the combination."""
    from toolchain_test_helpers import shared_isa_info_map_or_skip

    iim = shared_isa_info_map_or_skip("gfx1201")
    with _globalsFor(iim):
        sol, out = _derive(iim, assembler, capsys, {}, _MI_A, arch="gfx1201",
                           VectorWidthA=2, ClusterLocalRead=1)
    assert sol.get("Valid") is True, out
    assert sol["VectorWidthA"] == 2
