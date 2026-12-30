# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Tests that ``Solution`` refuses a mirrored index without buffer loads (``BufferLoad: False``).

A kernel without buffer loads ("flat loads") reads A and B through 64-bit addresses held in
VGPR pairs. A problem type can mirror indices of A or B (``MirrorDimsA`` / ``MirrorDimsB``),
and the flat read-address code gets a mirrored index wrong. The flat start offset of a mirrored
index that is not the operand's first gets a wrong upper word, the flat step of a mirrored
summation index is not negated, and a mirrored batch index fails an assertion in the kernel
writer. So ``Solution.assignDerivedParameters`` refuses a mirrored index without buffer
loads.

Each refusal test mirrors one index in a flat-load kernel that is valid without it and
asserts the specific reason, so a kernel refused earlier for another reason fails the test.
The controls are the same problem types with buffer loads and the flat-load kernel without a
mirrored index. The refusal has to leave both alone.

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
# A mirrored index is rejected, whatever its kind. In a batched GEMM, 3 is the summation index,
# 0 the free index of A, 1 the free index of B and 2 the batch index.
# ---------------------------------------------------------------------------
_MIRRORED = {
    "summation-A": {"MirrorDimsA": [3]},
    "summation-B": {"MirrorDimsB": [3]},
    "free-A": {"MirrorDimsA": [0]},
    "free-B": {"MirrorDimsB": [1]},
    # A mirrored batch index that got past the validator would fail an assertion in the writer.
    "batch-A": {"MirrorDimsA": [2]},
    "batch-B": {"MirrorDimsB": [2]},
}


@pytest.mark.parametrize("index", list(_MIRRORED))
def test_flat_load_rejects_mirrored_index(gp_gfx950, gfx950_iim, assembler, capsys, index):
    sol, out = _derive(gfx950_iim, assembler, capsys, ProblemType=_MIRRORED[index])
    assert sol.get("Valid") is False
    assert "BufferLoad=0 does not support MirrorDims" in out


@pytest.mark.parametrize("index", list(_MIRRORED))
def test_mirrored_index_is_accepted_with_buffer_loads(gp_gfx950, gfx950_iim, assembler, capsys,
                                                      index):
    sol, out = _derive(gfx950_iim, assembler, capsys, BufferLoad=True,
                       ProblemType=_MIRRORED[index])
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
    problem_type = sol["ProblemType"]
    # What the cases call the summation index, the free indices and the batch index.
    assert problem_type["IndexUnroll"] == 3
    assert (problem_type["IndicesFree"], problem_type["IndicesBatch"]) == ([0, 1], [2])
    _assert_kept(sol, True, _MIRRORED[index])
