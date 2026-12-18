# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Guards the reject(state, printReason, *messages) call convention."""

import ast
import os

import pytest

from tensilelite.SolutionStructs.Utilities import reject

_TENSILELITE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SKIPPED_DIRS = {"Tests", "build", "__pycache__"}


def _sourceFiles():
    for root, dirs, files in os.walk(_TENSILELITE_DIR):
        dirs[:] = [d for d in dirs if d not in _SKIPPED_DIRS and not d.endswith(".egg-info")]
        for f in files:
            if f.endswith(".py"):
                yield os.path.join(root, f)


def _isRejectCall(node):
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if isinstance(func, ast.Name):
        return func.id == "reject"
    return isinstance(func, ast.Attribute) and func.attr == "reject"


def _isMessageLike(node):
    if isinstance(node, (ast.JoinedStr, ast.BinOp)):
        return True
    if isinstance(node, ast.Constant):
        return isinstance(node.value, str)
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == "format":
            return True
        return isinstance(func, ast.Name) and func.id == "str"
    return False


def test_noMessageInFlagSlot():
    scanned = 0
    offenders = []
    for path in _sourceFiles():
        with open(path, encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=path)
        for node in ast.walk(tree):
            if not _isRejectCall(node):
                continue
            scanned += 1
            if len(node.args) >= 2 and _isMessageLike(node.args[1]):
                offenders.append("%s:%d" % (path, node.lineno))
    assert scanned >= 20, "scanned only %d reject calls" % scanned
    assert not offenders, "message passed in the flag slot of reject: " + ", ".join(offenders)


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


def test_silentWhenFlagFalse(capsys):
    state = {"Valid": True}
    assert reject(state, False, "quiet") is True
    assert capsys.readouterr().out == ""
    assert state["Valid"] is False


def test_noRejectKeepsStateValid():
    state = {"NoReject": True, "Valid": True}
    assert reject(state, False, "ignored") is False
    assert state["Valid"] is True


def test_logicFileRejectionRaisesOnlyWhenPrinting():
    state = {"SolutionIndex": 3, "SolutionNameMin": "logic_sol", "Valid": True}
    assert reject(state, False, "quiet") is True
    state = {"SolutionIndex": 3, "SolutionNameMin": "logic_sol", "Valid": True}
    with pytest.raises(Exception, match="not expected"):
        reject(state, True, "loud")
