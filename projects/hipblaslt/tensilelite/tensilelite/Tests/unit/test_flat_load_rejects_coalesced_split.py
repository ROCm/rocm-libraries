# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Tests that ``Solution`` refuses ``GlobalSplitUCoalesced`` on kernels without buffer loads.

A kernel without buffer loads (``BufferLoad: False``, "flat loads") reads A and B through
64-bit addresses held in VGPR pairs. With ``GlobalSplitU`` the splits share the K range, and
``GlobalSplitUCoalesced`` (bit 0x8000 of the packed split argument) gives each split one
contiguous run of ``DepthU`` slices instead of every GSU-th slice. The flat start offset of a
split is ``GSUSumIdx * DepthU`` whatever the coalesced bit says, while the flat step follows
the bit, so with two or more splits and more ``DepthU`` slices in K than splits, the splits
walk overlapping K ranges and the last ranges are never read.
``Solution.assignDerivedParameters`` refuses the combination.

The refusal test turns the parameter on in a flat-load kernel that is valid without it and
asserts the specific reason, so a kernel refused earlier for another reason fails the test.
The controls are the same parameter with buffer loads and the flat-load kernel without the
parameter. The refusal has to leave both alone.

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
# GlobalSplitUCoalesced is rejected for every split. -1 is chosen at run time, 2 is constant,
# and a caller's split takes the place of 1.
# ---------------------------------------------------------------------------
_SPLITS = [-1, 1, 2]


@pytest.mark.parametrize("split", _SPLITS)
def test_flat_load_rejects_coalesced_split(gp_gfx950, gfx950_iim, assembler, capsys, split):
    sol, out = _derive(gfx950_iim, assembler, capsys, GlobalSplitU=split,
                       GlobalSplitUCoalesced=True)
    assert sol.get("Valid") is False
    assert "BufferLoad=0 does not support GlobalSplitUCoalesced" in out


@pytest.mark.parametrize("split", _SPLITS)
def test_coalesced_split_is_accepted_with_buffer_loads(gp_gfx950, gfx950_iim, assembler, capsys,
                                                       split):
    sol, out = _derive(gfx950_iim, assembler, capsys, BufferLoad=True, GlobalSplitU=split,
                       GlobalSplitUCoalesced=True)
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
    _assert_kept(sol, True)
    assert sol["GlobalSplitU"] == split
    assert sol["GlobalSplitUCoalesced"] is True


@pytest.mark.parametrize("split", [-1, 2])   # 1 is the base
def test_flat_load_split_is_accepted_without_coalescing(gp_gfx950, gfx950_iim, assembler, capsys,
                                                        split):
    sol, out = _derive(gfx950_iim, assembler, capsys, GlobalSplitU=split)
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
    _assert_kept(sol, False)
    assert sol["GlobalSplitU"] == split
    assert sol["GlobalSplitUCoalesced"] is False
