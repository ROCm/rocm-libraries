# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Guards the reject(state, printReason, *messages) call convention."""

import pytest

from tensilelite.SolutionStructs.Solution import Solution
from tensilelite.SolutionStructs.Utilities import reject


def test_printsNameAndReason(capsys):
    state = {"SolutionNameMin": "my_sol", "Valid": True}
    assert reject(state, True, "some reason") is True
    out = capsys.readouterr().out
    assert "reject: " in out and "some reason" in out
    assert "  rejected solution: my_sol" in out
    assert state["Valid"] is False


def test_printsCompactKeyWithoutName(capsys):
    state = {"MatrixInstruction": [32, 32, 8, 1], "DepthU": 64, "Valid": True}
    assert reject(state, True, "why") is True
    out = capsys.readouterr().out
    assert "why" in out
    assert "  rejected solution: MatrixInstruction=[32, 32, 8, 1] DepthU=64" in out


class _StubDataType:
    def numBytes(self):
        return 2


def _directToVgprState():
    # SolutionIndex puts reject() on its logic-file path, which raises when printing.
    problemType = {
        "MacDataTypeA": _StubDataType(),
        "DataTypeA": _StubDataType(),
        "SwizzleTensorA": False,
    }
    return {
        "ProblemType": problemType,
        "EnableMatrixInstruction": True,
        "LocalReadVectorWidthA": 1,
        "MIInputPerThread": 4,
        "SolutionIndex": 3,
        "SolutionNameMin": "logic_sol",
        "Valid": True,
    }


def test_solutionRejectionHonoursSilentFlag(capsys):
    # A real Solution.py call site: the old reject(state, "message") form printed and raised here.
    state = _directToVgprState()
    assert Solution.isDirectToVgprDoable(state, "A", False, {}) is False
    assert capsys.readouterr().out == ""
    assert state["Valid"] is False


def test_solutionRejectionPrintsReasonWhenFlagTrue(capsys):
    state = _directToVgprState()
    with pytest.raises(Exception, match="not expected"):
        Solution.isDirectToVgprDoable(state, "A", True, {})
    assert "LocalReadVectorWidth < MIInputPerThread 4" in capsys.readouterr().out
