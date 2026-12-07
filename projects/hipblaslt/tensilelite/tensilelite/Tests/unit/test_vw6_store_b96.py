# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""VectorWidthA 6 is accepted on gfx11 and gfx12, and only there.

Vector widths must be powers of two (see ``test_f6_vector_width``), with one
exception: on gfx11 (WMMA_V1) and gfx12 (WMMA_V2) VectorWidthA may be 6. The
store coordinate code multiplies by a width that is not a power of two instead
of shifting, and six elements are written with 96-bit stores. When A is
tile-major in LDS, gfx12 reads six 16-bit elements with one 96-bit ds_load;
gfx11 does not accept the width with that layout.
StoreVectorWidth may then be 6 too, unless AdaptiveGemm is on, because its
halved edge-store width of 3 cannot be loaded or stored.

``Tests/common/gemm/gfx11/vw6_store_b96_gfx11.yaml`` and
``Tests/common/gemm/gfx12/vw6_store_b96_gfx12.yaml`` check the results of these
kernels on a GPU; this file only checks which solutions are accepted.
"""

import copy

import pytest

from tensilelite.Common.GlobalParameters import defaultSolution
from tensilelite.SolutionStructs.Solution import Solution
from toolchain_test_helpers import shared_isa_info_map_or_skip

pytestmark = pytest.mark.unit

_PRISTINE_DEFAULT_SOLUTION = copy.deepcopy(dict(defaultSolution))


# LocalReadVectorWidth each target's bf16 tests use.
_LOCAL_READ_VECTOR_WIDTH = {"gfx1151": 16, "gfx1201": 8}


@pytest.fixture(scope="module", params=sorted(_LOCAL_READ_VECTOR_WIDTH))
def arch(request):
    return request.param


@pytest.fixture(scope="module")
def iim(arch):
    return shared_isa_info_map_or_skip(arch)


@pytest.fixture(scope="module")
def _gp(iim):
    from tensilelite.Common.GlobalParameters import globalParameters, assignGlobalParameters
    from tensilelite.Common.ValidParameters import validParameters

    saved = [(params, copy.deepcopy(dict(params)))
             for params in (globalParameters, validParameters, defaultSolution)]
    defaultSolution.clear()
    defaultSolution.update(copy.deepcopy(_PRISTINE_DEFAULT_SOLUTION))
    assignGlobalParameters({}, iim)
    yield
    for params, snapshot in saved:
        params.clear()
        params.update(snapshot)


def _derive(arch, iim, assembler, capsys, mi=None, **overrides):
    """bf16 TN GEMM with fp32 accumulation; default MT192x32 (MIWaveTile [6, 1])."""
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import (
        matrixInstructionToMIParameters,
    )

    isa = gfxToIsa(arch)
    if mi is None:
        mi = [16, 16, 16, 1, 1, 6, 1, 2, 2]
    problem_type = {
        "OperationType": "GEMM",
        "DataType": "B",
        "DestDataType": "B",
        "ComputeDataType": "s",
        "HighPrecisionAccumulate": True,
        "TransposeA": True,
        "TransposeB": False,
        "UseBeta": True,
        "Batched": True,
    }
    params = {
        "ProblemType": problem_type,
        "ISA": isa,
        "MatrixInstruction": mi,
        "WorkGroup": [16, 8, 1],
        "WavefrontSize": 32,
        "DepthU": 32,
        "KernelLanguage": "Assembly",
        "PrefetchGlobalRead": 2,
        "PrefetchLocalRead": 1,
        "ClusterLocalRead": 1,
        "LocalReadVectorWidth": _LOCAL_READ_VECTOR_WIDTH[arch],
        "ScheduleIterAlg": 3,
        "ExpandPointerSwap": False,
        "TransposeLDS": 1,
        "LdsBlockSizePerPadA": 0,
        "VectorWidthA": 6,
        "VectorWidthB": 1,
        "StoreVectorWidth": 6,
        "SourceSwap": True,
        "GlobalSplitU": 1,
        "GlobalSplitUAlgorithm": "MultipleBuffer",
    }
    params.update(overrides)
    params.update(matrixInstructionToMIParameters(
        mi, isa, params["WavefrontSize"], problem_type, params["WorkGroup"], iim
    ))
    sol = Solution(params, False, True, False, assembler, iim)
    return sol, capsys.readouterr().out


@pytest.mark.parametrize("source_swap", [False, True])
@pytest.mark.parametrize("store_vector_width", [-1, 6, 2])
def test_vector_width_a_6_is_accepted(
    _gp, arch, iim, assembler, capsys, source_swap, store_vector_width
):
    sol, out = _derive(arch, iim, assembler, capsys,
                       SourceSwap=source_swap, StoreVectorWidth=store_vector_width)
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
    assert sol["VectorWidthA"] == 6
    if store_vector_width != -1:
        assert sol["StoreVectorWidth"] == store_vector_width


def test_adaptive_gemm_rejects_store_vector_width_6(_gp, arch, iim, assembler, capsys):
    sol, out = _derive(arch, iim, assembler, capsys, AdaptiveGemm=1)
    assert sol.get("Valid") is False
    assert "AdaptiveGemm needs a power-of-two StoreVectorWidth, got 6" in out


def test_adaptive_gemm_accepts_vector_width_a_6_with_narrow_store(
    _gp, arch, iim, assembler, capsys
):
    sol, out = _derive(arch, iim, assembler, capsys, AdaptiveGemm=1, StoreVectorWidth=2)
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"


# The exception covers VectorWidthA 6 only.
@pytest.mark.parametrize("mi, overrides, message", [
    ([16, 16, 16, 1, 1, 3, 1, 2, 2], {"VectorWidthA": 3, "StoreVectorWidth": -1},
     "VectorWidthA 3 is not a power of two"),
    ([16, 16, 16, 1, 1, 1, 6, 2, 2], {"VectorWidthA": 1, "VectorWidthB": 6, "StoreVectorWidth": -1},
     "VectorWidthB 6 is not a power of two"),
    ([16, 16, 16, 1, 1, 6, 1, 2, 2], {"StoreVectorWidth": 3},
     "StoreVectorWidth 3 is not a power of two"),
])
def test_other_non_power_of_two_widths_stay_rejected(
    _gp, arch, iim, assembler, capsys, mi, overrides, message
):
    sol, out = _derive(arch, iim, assembler, capsys, mi=mi, **overrides)
    assert sol.get("Valid") is False
    assert message in out, out


# TransposeLDS 0 stores A tile-major in LDS, where each LDS read takes
# VectorWidthA elements. gfx12 reads six elements with one ds_load_b96. On gfx11
# the tile-major layout computes wrong results for any VectorWidthA above 1, so
# the width of 6 is not accepted there.
def test_vector_width_a_6_with_tile_major_lds(_gp, arch, iim, assembler, capsys):
    sol, out = _derive(arch, iim, assembler, capsys, TransposeLDS=0)
    if arch == "gfx1201":
        assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
        assert not sol["UnrollMajorLDSA"]
    else:
        assert sol.get("Valid") is False
        assert "VectorWidthA 6 is not a power of two" in out, out
