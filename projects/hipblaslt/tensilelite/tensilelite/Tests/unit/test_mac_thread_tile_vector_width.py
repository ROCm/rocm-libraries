# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Solution accepts a MAC kernel only if each thread tile side is a multiple of the vector width.

A kernel without a matrix instruction (a MAC kernel) reads and stores each side of a thread tile
in ``ThreadTile // VectorWidthA`` vectors of ``VectorWidthA`` elements. A side that is not a
multiple of the vector width loses its remainder. The kernel never reads those rows or columns of
a macro tile from LDS and never writes them to D.

The kernels are the gfx942 fp32 NT kernels of ``shiftvector.yaml`` under
``characterization/_codegen``, with the thread tile, the vector widths and DepthU varied. At that
file's DepthU of 16 the 3x2 tile at vector width 2 fails the global read check as well, because
the 384 global read vectors of A, of 2 elements each, do not divide over 256 threads. At DepthU 32
the 768 vectors of A do, which leaves the thread tile rule as the only check that rejects it.
"""

import copy

import pytest

from tensilelite.Common.GlobalParameters import defaultSolution
from tensilelite.SolutionStructs.Solution import Solution

pytestmark = pytest.mark.unit

# Taken at import, before other unit tests change defaultSolution in place.
_PRISTINE_DEFAULT_SOLUTION = copy.deepcopy(dict(defaultSolution))

_ARCH = "gfx942"


@pytest.fixture(scope="module")
def _gp_gfx942(gfx942_iim):
    """Set up global parameters and defaultSolution for gfx942 and restore them afterwards."""
    from tensilelite.Common.GlobalParameters import assignGlobalParameters, globalParameters
    from tensilelite.Common.ValidParameters import validParameters

    saved = [(params, copy.deepcopy(dict(params)))
             for params in (globalParameters, validParameters, defaultSolution)]
    try:
        defaultSolution.clear()
        defaultSolution.update(copy.deepcopy(_PRISTINE_DEFAULT_SOLUTION))
        assignGlobalParameters({}, gfx942_iim)
        yield
    finally:
        for params, snapshot in saved:
            params.clear()
            params.update(snapshot)


def _params(thread_tile, vector_width, global_read_width, depth_u):
    """``vector_width`` None leaves VectorWidthA and VectorWidthB unset."""
    from tensilelite.Common.Architectures import gfxToIsa

    params = {
        "ProblemType": {
            "OperationType": "GEMM",
            "DataType": "s",
            "ComputeDataType": "s",
            "TransposeA": False,
            "TransposeB": True,
            "UseBeta": True,
            "Batched": True,
        },
        "ISA": gfxToIsa(_ARCH),
        "KernelLanguage": "Assembly",
        "MaxOccupancy": 40,
        "WavefrontSize": 64,
        "MatrixInstruction": [],
        "EnableMatrixInstruction": False,
        "WorkGroup": [16, 16, 1],
        "ThreadTile": list(thread_tile),
        "GlobalReadVectorWidthA": global_read_width,
        "GlobalReadVectorWidthB": global_read_width,
        "PrefetchGlobalRead": 1,
        "PrefetchLocalRead": 1,
        "DepthU": depth_u,
        "ScheduleIterAlg": 1,
        "GlobalSplitU": 1,
        "AssertFree0ElementMultiple": 1,
    }
    if vector_width is not None:
        params.update(VectorWidthA=vector_width, VectorWidthB=vector_width)
    return params


def _derive(iim, assembler, capsys, *kernel):
    """Return the Solution built with reject printing on, and what it printed."""
    sol = Solution(_params(*kernel), False, True, False, assembler, iim)
    return sol, capsys.readouterr().out


def _rejections(out):
    return [line for line in out.splitlines() if line.startswith("reject: ")]


def _assert_accepted(sol, out, thread_tile, vector_width, global_read_width, depth_u):
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
    assert _rejections(out) == []
    assert sol["EnableMatrixInstruction"] is False
    assert (sol["ThreadTile0"], sol["ThreadTile1"]) == thread_tile
    assert (sol["VectorWidthA"], sol["VectorWidthB"]) == (vector_width, vector_width)
    assert sol["DepthU"] == depth_u
    # Derived after the thread tile check.
    widths = (sol["GlobalReadVectorWidthA"], sol["GlobalReadVectorWidthB"])
    assert widths == (global_read_width, global_read_width)
    assert sol["GlobalWriteVectorWidth"] == vector_width
    assert sol["NumGlobalWriteVectorsPerThread"] == thread_tile[0] * thread_tile[1] // vector_width
    assert sol["AssignedDerivedParameters"] is True


def _id(kernel):
    return "tt%dx%d-vw%d-grvw%d-du%d" % (*kernel[0], *kernel[1:4])


# (ThreadTile, VectorWidth, GlobalReadVectorWidth, DepthU)
_WHOLE_VECTORS = [
    # The kernels of shiftvector.yaml and shiftvector2.yaml.
    ((4, 4), 2, 2, 16), ((4, 8), 2, 2, 16), ((8, 4), 2, 2, 16),
    ((4, 4), 4, 4, 16), ((4, 8), 4, 4, 16), ((8, 4), 4, 4, 16),
    # The _PARTIAL_VECTOR kernels with the tile rounded to whole vectors.
    ((2, 2), 2, 2, 32), ((4, 2), 2, 2, 32), ((2, 4), 2, 2, 32), ((4, 2), 2, 1, 32),
    ((4, 2), 2, 2, 16),
    ((4, 4), 4, 4, 32), ((8, 4), 4, 4, 32), ((4, 8), 4, 4, 32),
    # The _PARTIAL_VECTOR tiles with a vector width that divides both sides.
    ((3, 2), 1, 1, 32), ((2, 3), 1, 1, 32),
    ((6, 4), 2, 2, 32), ((4, 6), 2, 2, 32), ((6, 6), 2, 2, 32),
]

# (ThreadTile, VectorWidth, GlobalReadVectorWidth, DepthU, reason)
_PARTIAL_VECTOR = [
    ((3, 2), 2, 2, 32, "ThreadTile0(3) should be multiple of VectorWidthA(2)"),
    ((2, 3), 2, 2, 32, "ThreadTile1(3) should be multiple of VectorWidthB(2)"),
    ((6, 4), 4, 4, 32, "ThreadTile0(6) should be multiple of VectorWidthA(4)"),
    ((4, 6), 4, 4, 32, "ThreadTile1(6) should be multiple of VectorWidthB(4)"),
    # Both sides leave a remainder. ThreadTile0 is checked first.
    ((6, 6), 4, 4, 32, "ThreadTile0(6) should be multiple of VectorWidthA(4)"),
    # A side below the vector width gets no vector at all.
    ((1, 2), 2, 2, 32, "ThreadTile0(1) should be multiple of VectorWidthA(2)"),
    ((2, 1), 2, 2, 32, "ThreadTile1(1) should be multiple of VectorWidthB(2)"),
    # Global reads of single elements do not lift the rule.
    ((3, 2), 2, 1, 32, "ThreadTile0(3) should be multiple of VectorWidthA(2)"),
    # This DepthU also fails the global read check. Only the thread tile reason is printed.
    ((3, 2), 2, 2, 16, "ThreadTile0(3) should be multiple of VectorWidthA(2)"),
]


@pytest.mark.parametrize("kernel", _WHOLE_VECTORS, ids=_id)
def test_mac_tile_of_whole_vectors_is_accepted(_gp_gfx942, gfx942_iim, assembler, capsys, kernel):
    sol, out = _derive(gfx942_iim, assembler, capsys, *kernel)
    _assert_accepted(sol, out, *kernel)


@pytest.mark.parametrize("kernel", _PARTIAL_VECTOR, ids=_id)
def test_mac_tile_with_a_partial_vector_is_rejected(_gp_gfx942, gfx942_iim, assembler, capsys,
                                                    kernel):
    sol, out = _derive(gfx942_iim, assembler, capsys, *kernel[:4])
    assert sol.get("Valid") is False
    assert _rejections(out) == ["reject: " + kernel[4]]
    assert sol["AssignedDerivedParameters"] is False


def test_mac_default_vector_width_is_one(_gp_gfx942, gfx942_iim, assembler, capsys):
    """VectorWidthA and VectorWidthB left unset become 1, which divides every tile."""
    sol, out = _derive(gfx942_iim, assembler, capsys, (3, 2), None, 1, 32)
    _assert_accepted(sol, out, (3, 2), 1, 1, 32)
