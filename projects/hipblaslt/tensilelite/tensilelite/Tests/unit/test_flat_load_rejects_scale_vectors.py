# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Tests that ``Solution`` refuses a scale vector without buffer loads (``BufferLoad: False``).

A kernel without buffer loads ("flat loads") reads A and B through 64-bit addresses held in
VGPR pairs. With ``UseScaleAlphaVec`` or ``UseScaleAB: "Vector"`` its epilogue also loads a
scale vector, and only the buffer form of that load is complete. The flat vector load takes
its 32-bit offset register and the next one as its address. The base pointer is never added,
and a null vector is not suppressed before the load. The kernel then does not assemble or reads
the wrong memory, so ``Solution.assignDerivedParameters`` refuses the combination.

Each refusal test turns one feature on in a flat-load kernel that is valid without it and
asserts the specific reason, so a kernel refused earlier for another reason fails the test.
The controls are the same feature with buffer loads and, without buffer loads, the epilogue
features that need no vector load. The refusal has to leave both alone.

The base is the flat-load kernel of ``characterization/_codegen/data/test_data/_designed/
gfx942/s07_non_bufferload_flat_global_read.yaml`` (fp32 NN, MT 64x64, DepthU 16,
PrefetchGlobalRead 1), targeted at gfx950.
"""

import pytest

from tensilelite.SolutionStructs.Solution import Solution

pytestmark = pytest.mark.unit

_ARCH = "gfx950"

# MT 64x64 is MIWaveTile [2, 2] x MatrixInstM/N 16 x MIWaveGroup [2, 2].
_MI = [16, 16, 4, 1, 1, 2, 2, 2, 2]


def _params(iim, **overrides):
    """Parameters of the base kernel. ``overrides`` replace solution parameters, and a
    ``ProblemType`` among them updates the problem type."""
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import (
        matrixInstructionToMIParameters,
    )

    isa = gfxToIsa(_ARCH)
    problem_type = {
        "OperationType": "GEMM",
        "DataType": "s",
        "DestDataType": "s",
        "ComputeDataType": "s",
        "TransposeA": False,
        "TransposeB": False,
        "UseBeta": True,
        "Batched": True,
    }
    problem_type.update(overrides.pop("ProblemType", {}))

    params = {
        "ProblemType": problem_type,
        "ISA": isa,
        "MatrixInstruction": list(_MI),
        "WorkGroup": [16, 16, 1],   # only [2] is consumed; [0]/[1] are derived.
        "WavefrontSize": 64,
        "DepthU": 16,
        "KernelLanguage": "Assembly",
        "PrefetchGlobalRead": 1,
        "GlobalSplitU": 1,
        "BufferLoad": False,
    }
    params.update(overrides)
    params.update(matrixInstructionToMIParameters(
        params["MatrixInstruction"], isa, params["WavefrontSize"], problem_type,
        params["WorkGroup"], iim,
    ))
    return params


def _derive(iim, assembler, capsys, **overrides):
    """Construct a Solution with reject printing on and return (sol, stdout)."""
    sol = Solution(_params(iim, **overrides), False, True, False, assembler, iim)
    return sol, capsys.readouterr().out


def _assert_kept(sol, buffer_load, problem_type=None):
    """Assert that a control's derived state has the load form and every problem-type key the
    control asked for. A data type is kept as a DataType, whose character is the upper-case name."""
    assert sol["BufferLoad"] is buffer_load
    for key, value in (problem_type or {}).items():
        kept = sol["ProblemType"][key]
        if hasattr(kept, "toChar"):
            kept, value = kept.toChar(), value.upper()
        assert kept == value, key


def test_flat_load_base_is_accepted(gp_gfx950, gfx950_iim, assembler, capsys):
    """The base kernel derives as valid. Otherwise the refusal tests below could all pass on
    a base that is rejected for an unrelated reason."""
    sol, out = _derive(gfx950_iim, assembler, capsys)
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
    assert sol["BufferLoad"] is False


# ---------------------------------------------------------------------------
# A scale vector in the epilogue is rejected. UseScaleAlphaVec 1, 2 and 3 are the vector along
# M, along N and along both. Values 5, 6 and 7 add the device scalar and derive on gfx1250 only.
# ---------------------------------------------------------------------------
# (problem type, how the reason names it)
_SCALE_VECTORS = {
    "UseScaleAlphaVec-1": ({"UseScaleAlphaVec": 1}, "UseScaleAlphaVec"),
    "UseScaleAlphaVec-2": ({"UseScaleAlphaVec": 2}, "UseScaleAlphaVec"),
    "UseScaleAlphaVec-3": ({"UseScaleAlphaVec": 3}, "UseScaleAlphaVec"),
    "UseScaleAB-Vector": ({"UseScaleAB": "Vector"}, "UseScaleAB=Vector"),
}

# Epilogue features without a vector load. Scalars are loaded through their pointers.
_NO_VECTOR_LOAD = {
    "UseScaleAB-Scalar": {"UseScaleAB": "Scalar"},
    "UseScaleCD": {"UseScaleCD": True},
    "Activation": {"Activation": True, "ActivationType": "hipblaslt_all"},
    "UseE": {"UseE": True, "Activation": True, "ActivationType": "hipblaslt_all"},
    "OutputAmaxD": {"OutputAmaxD": True},
}


@pytest.mark.parametrize("scale", list(_SCALE_VECTORS))
def test_flat_load_rejects_scale_vector(gp_gfx950, gfx950_iim, assembler, capsys, scale):
    problem_type, name = _SCALE_VECTORS[scale]
    sol, out = _derive(gfx950_iim, assembler, capsys, ProblemType=problem_type)
    assert sol.get("Valid") is False
    assert "BufferLoad=0 does not support " + name in out


@pytest.mark.parametrize("scale", list(_SCALE_VECTORS))
def test_scale_vector_is_accepted_with_buffer_loads(gp_gfx950, gfx950_iim, assembler, capsys,
                                                    scale):
    problem_type, _ = _SCALE_VECTORS[scale]
    sol, out = _derive(gfx950_iim, assembler, capsys, BufferLoad=True, ProblemType=problem_type)
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
    _assert_kept(sol, True, problem_type)


@pytest.mark.parametrize("feature", list(_NO_VECTOR_LOAD))
def test_flat_load_accepts_epilogue_without_vector_load(gp_gfx950, gfx950_iim, assembler, capsys,
                                                        feature):
    """A refusal that is too wide would take these kernels away."""
    problem_type = _NO_VECTOR_LOAD[feature]
    sol, out = _derive(gfx950_iim, assembler, capsys, ProblemType=problem_type)
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
    _assert_kept(sol, False, problem_type)
