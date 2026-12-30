# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Tests that ``Solution`` rejects sub-dword reads without buffer loads (``BufferLoad: False``).

A kernel without buffer loads ("flat loads") reads A and B through 64-bit addresses held in
VGPR pairs. ``Solution.assignDerivedParameters`` rejects such a kernel for a data type of less
than four bytes, for which flat addressing is not validated (the comment at the check names
wrong edge and tail reads). The kernel reads A and B as ``DataTypeA`` and ``DataTypeB``, which
a problem type can set apart from ``DataType``, so the rejection holds for them too.

Each rejection test derives a flat-load kernel that reads A or B in a type of less than four
bytes and asserts the specific reason, so a kernel rejected earlier for another reason fails
the test. The controls are the same kernels with buffer loads and flat-load kernels whose
reads all have four bytes or more. The rejection has to leave both alone. A sub-dword
``DataType`` whose reads are dwords is rejected too.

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
    """The base kernel derives as valid. Otherwise the rejection tests below could all pass on
    a base that is rejected for an unrelated reason."""
    sol, out = _derive(gfx950_iim, assembler, capsys)
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
    assert sol["BufferLoad"] is False


# ---------------------------------------------------------------------------
# Reads of less than four bytes are rejected, also where DataType itself has four or more.
# The kernel reads A and B as DataTypeA and DataTypeB, which default to the MAC types.
# ---------------------------------------------------------------------------
_FP64 = {"DataType": "d", "DestDataType": "d", "ComputeDataType": "d"}
_HPA = {"ComputeDataType": "s", "HighPrecisionAccumulate": True}
_MI_K16 = {"MatrixInstruction": [16, 16, 16, 1, 1, 2, 2, 2, 2], "DepthU": 32}

# (problem type, solution parameters). DataType is fp32 unless named. A, B or both are narrower.
_NARROW_READS = {
    "A-h": ({"DataTypeA": "h"}, {}),
    "B-h": ({"DataTypeB": "h"}, {}),
    "AB-h": ({"DataTypeA": "h", "DataTypeB": "h"}, {}),
    "AB-b": ({"DataTypeA": "b", "DataTypeB": "b"}, {}),
    "AB-I8": ({"DataTypeA": "I8", "DataTypeB": "I8"}, {}),
    "AB-F8": ({"DataTypeA": "F8", "DataTypeB": "F8"}, {}),
    "fp64-AB-h": (dict(_FP64, DataTypeA="h", DataTypeB="h"), {"DepthU": 32}),
    "mac-h": (dict(_HPA, MacDataTypeA="h", MacDataTypeB="h", DestDataType="s"), _MI_K16),
    "mac-h-dest-h": (dict(_HPA, MacDataTypeA="h", MacDataTypeB="h", DestDataType="h"), _MI_K16),
    "mac-b": (dict(_HPA, MacDataTypeA="b", MacDataTypeB="b", DestDataType="s"), _MI_K16),
    "mac-F8": (dict(_HPA, MacDataTypeA="F8", MacDataTypeB="F8", DestDataType="s"), _MI_K16),
    "mac-I8": ({"MacDataTypeA": "I8", "MacDataTypeB": "I8", "DestDataType": "I",
                "ComputeDataType": "I", "HighPrecisionAccumulate": True}, _MI_K16),
    # The subtile body has geometries for sub-dword A and B only, and no flat global read.
    "subtile-AB-h": ({"DataTypeA": "h", "DataTypeB": "h", "TransposeA": True},
                     {"UseSubtileImpl": True, "PrefetchLocalRead": 0, "ScheduleIterAlg": 3,
                      "MatrixInstruction": [16, 16, 32, 1, 1, 4, 4, 2, 2], "DepthU": 64}),
}

# (problem type, solution parameters) whose reads all have four bytes or more. The base is fp32.
_WIDE_READS = {
    "fp64": (_FP64, {"DepthU": 32}),
    "complex-fp32": ({"DataType": "c", "DestDataType": "c", "ComputeDataType": "c"}, {}),
    "complex-fp64": ({"DataType": "z", "DestDataType": "z", "ComputeDataType": "z"}, {}),
    "AB-d": ({"DataTypeA": "d", "DataTypeB": "d"}, {}),
    "fp64-AB-s": (dict(_FP64, DataTypeA="s", DataTypeB="s"), {"DepthU": 32}),
}

_READ_TYPES = ("DataType", "DataTypeA", "DataTypeB")


@pytest.mark.parametrize("types", list(_NARROW_READS))
def test_flat_load_rejects_sub_dword_reads(gp_gfx950, gfx950_iim, assembler, capsys, types):
    problem_type, solution = _NARROW_READS[types]
    sol, out = _derive(gfx950_iim, assembler, capsys, ProblemType=problem_type, **solution)
    assert sol.get("Valid") is False
    assert "BufferLoad=0 does not support sub-dword data types" in out


@pytest.mark.parametrize("types", list(_NARROW_READS))
def test_sub_dword_reads_are_accepted_with_buffer_loads(gp_gfx950, gfx950_iim, assembler, capsys,
                                                        types):
    problem_type, solution = _NARROW_READS[types]
    sol, out = _derive(gfx950_iim, assembler, capsys, BufferLoad=True, ProblemType=problem_type,
                       **solution)
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
    _assert_kept(sol, True, problem_type)
    assert sol["UseSubtileImpl"] is solution.get("UseSubtileImpl", False)
    # Each case has a DataType of four bytes or more and a read type of fewer than four.
    num_bytes = [sol["ProblemType"][key].numBytes() for key in _READ_TYPES]
    assert num_bytes[0] >= 4 and min(num_bytes[1:]) < 4


@pytest.mark.parametrize("types", list(_WIDE_READS))
def test_flat_load_accepts_reads_of_four_bytes_or_more(gp_gfx950, gfx950_iim, assembler, capsys,
                                                       types):
    problem_type, solution = _WIDE_READS[types]
    sol, out = _derive(gfx950_iim, assembler, capsys, ProblemType=problem_type, **solution)
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
    _assert_kept(sol, False, problem_type)
    assert min(sol["ProblemType"][key].numBytes() for key in _READ_TYPES) >= 4


def test_flat_load_rejects_sub_dword_data_type_read_as_dwords(gp_gfx950, gfx950_iim, assembler,
                                                              capsys):
    """A bf16 kernel that reads A and B as fp32 is rejected. Every read is a dword, but no flat
    kernel of a sub-dword DataType has been validated."""
    problem_type = dict(_HPA, DataType="b", DestDataType="b", DataTypeA="s", DataTypeB="s")
    sol, out = _derive(gfx950_iim, assembler, capsys, ProblemType=problem_type, **_MI_K16)
    assert sol.get("Valid") is False
    assert "BufferLoad=0 does not support sub-dword data types" in out
