# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Tests that ``Solution`` refuses a persistent kernel without buffer loads (``BufferLoad: False``).

A kernel without buffer loads ("flat loads") reads A and B through 64-bit addresses held in
VGPR pairs. The flat address setup reads split registers, which only a kernel with
``GlobalSplitU`` defines, and a persistent ``TileProcessingStrategy`` (DataParallel, and StreamK
with every ``WorkAssignment``) forces ``GlobalSplitU`` to 0. A persistent flat-load kernel
therefore names registers that nothing defines and does not assemble, so
``Solution.assignDerivedParameters`` refuses it.

The refusal test turns the persistent strategy on in a flat-load kernel that is valid without it
and asserts the specific reason, so a kernel refused earlier for another reason fails the test.
The controls are the same strategy with buffer loads and the flat-load kernel without it. The
refusal has to leave both alone.

The base is the flat-load kernel of ``characterization/_codegen/data/test_data/_designed/
gfx942/s07_non_bufferload_flat_global_read.yaml`` (fp32 NN, MT 64x64, DepthU 16,
PrefetchGlobalRead 1), targeted at gfx950.
"""

import pytest

from config_harness import assert_assembles
from emit_test_helpers import emit_asm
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
# A persistent TileProcessingStrategy is rejected.
# ---------------------------------------------------------------------------
_PERSISTENT = [
    {"TileProcessingStrategy": "DataParallel", "WorkAssignment": "StaticGrid"},
    {"TileProcessingStrategy": "StreamK", "WorkAssignment": "StaticGrid"},
    {"TileProcessingStrategy": "StreamK", "WorkAssignment": "DynamicWorkQueue"},
    {"TileProcessingStrategy": "StreamK", "WorkAssignment": "Hybrid"},
]


def _policy_id(policy):
    return "-".join(policy.values()) or "None"


@pytest.mark.parametrize("policy", _PERSISTENT, ids=_policy_id)
def test_flat_load_rejects_persistent_strategy(gp_gfx950, gfx950_iim, assembler, capsys, policy):
    sol, out = _derive(gfx950_iim, assembler, capsys, **policy)
    assert sol.get("Valid") is False
    assert "BufferLoad=0 does not support a persistent TileProcessingStrategy" in out


@pytest.mark.parametrize("policy", _PERSISTENT, ids=_policy_id)
def test_persistent_strategy_is_accepted_with_buffer_loads(gp_gfx950, gfx950_iim, assembler, capsys,
                                                           policy):
    sol, out = _derive(gfx950_iim, assembler, capsys, BufferLoad=True, **policy)
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
    _assert_kept(sol, True)
    assert sol["TileProcessingStrategy"] == policy["TileProcessingStrategy"]
    assert sol["WorkAssignment"] == policy["WorkAssignment"]


@pytest.mark.parametrize("policy", [{}] + _PERSISTENT, ids=_policy_id)
def test_flat_load_kernel_that_derives_assembles(gp_gfx950, gfx950_iim, assembler, policy):
    """A flat-load kernel that derives has to assemble. A derived persistent one would read
    split registers that only a kernel with GlobalSplitU defines, and the assembler refuses
    such text. So a flat-load kernel with a persistent strategy is refused, or it assembles
    as the one without does."""
    _, asm = emit_asm(gfx950_iim, assembler, _params(gfx950_iim, **policy))
    if asm is None:
        assert policy, "the flat-load kernel without a persistent strategy has to derive"
    else:
        assert_assembles(asm, "flat-load kernel, TileProcessingStrategy " + _policy_id(policy))
