# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The activation copies of a gfx1250 global write that loads its epilogue vectors from LDS.

With UserArgs the kernel writes the bias and scaleAlpha vectors of the external epilogue struct to
LDS, and every activation copy of the global write reads them back. The copies are exclusive arms:
the dispatch jumps to one of them, by a long branch once the copies before it are too long for a
short one, and a copy leaves for the end by a long branch too. A long branch ends in s_setpc_b64,
which names its target in longBranchLabel and always jumps. Every copy needs a barrier between the
writes and its reads, which the token barrier pass gives it only when it follows both. CPU-only:
nothing runs on a GPU.
"""

import os
import re

import pytest

from config_harness import emit_kernels_from_config

pytestmark = pytest.mark.unit

_CONFIG = os.path.join(
    os.path.dirname(__file__),
    "data",
    "test_data",
    "_designed",
    "gfx1250",
    "activation_long_branch_barrier.yaml",
)

_COPY = re.compile(r"^(label_Activation_(?!End)[A-Za-z]+(?:_\d+)?):")
_END = re.compile(r"^label_Activation_End(?:_\d+)?:")


@pytest.fixture(scope="module")
def lines():
    results = emit_kernels_from_config(_CONFIG, limit=1, arch="gfx1250", problem_index=0)
    assert len(results) == 1
    _base, source, error = results[0]
    assert error == 0
    return source.splitlines()


def _op(line):
    return line.split("//")[0].strip()


def _copies(lines):
    """`(label, index of the label, index of its first ds_load or None)` of every activation
    copy, up to the next copy or its group's end label."""
    copies, current = [], None
    for index, line in enumerate(lines):
        start, end = _COPY.match(line), _END.match(line)
        if start or end:
            if current:
                copies.append(tuple(current))
            current = [start.group(1), index, None] if start else None
        elif current and current[2] is None and _op(line).startswith("ds_load"):
            current[2] = index
    return copies


def _jump(lines, label):
    """The index of the jump to `label`: a short branch naming it, or the target offset of a long
    branch."""
    for index, line in enumerate(lines):
        operands = _op(line).replace(",", " ").split()
        if operands and operands[0].startswith(("s_cbranch", "s_add_i32")) and label in operands:
            return index
    return None


_BRANCH_PREFIXES = ("s_branch", "s_cbranch", "s_setpc", "s_swappc")


def _is_ds_drain(op):
    parts = op.split()
    if len(parts) == 2 and parts[0] == "s_wait_dscnt":
        return parts[1] in ("0", "0x0")
    return parts[:1] == ["s_waitcnt"] and "lgkmcnt(0)" in op


def _barrier_id(op, mnemonic):
    parts = op.split()
    if len(parts) == 2 and parts[0] == mnemonic and parts[1] in ("-1", "0xffffffff"):
        return "-1"
    return None


def _straight_line_fence(segment):
    """True iff `segment` is branch-free and runs a complete workgroup LDS-store fence
    (drain ds_store -> s_barrier_signal -1 -> matching s_barrier_wait -1) with no
    intervening ds_store afterward."""
    drained = False
    signaled = None
    fenced = False
    for line in segment:
        op = _op(line)
        if not op:
            continue
        if op.startswith(_BRANCH_PREFIXES):
            return False
        if op.startswith("ds_store"):
            drained = False
            signaled = None
            fenced = False
        elif _is_ds_drain(op):
            drained = True
        elif (bid := _barrier_id(op, "s_barrier_signal")) is not None:
            if drained:
                signaled = bid
        elif (bid := _barrier_id(op, "s_barrier_wait")) is not None:
            if signaled == bid:
                fenced = True
    return fenced


def test_the_dispatch_and_the_copies_take_long_branches(lines):
    copies = _copies(lines)
    assert len(copies) >= 6
    longTargets = {operand for line in lines for operand in _op(line).replace(",", " ").split()
                   if _op(line).startswith("s_add_i32") and operand.startswith("label_Activation_")}
    assert any(not target.startswith("label_Activation_End") for target in longTargets), \
        "no copy is reached by a long branch any longer"
    assert any(target.startswith("label_Activation_End") for target in longTargets), \
        "no copy leaves for the end by a long branch any longer"


def test_every_copy_meets_a_barrier_between_the_lds_writes_and_its_reads(lines):
    unfenced = []
    for label, start, load in _copies(lines):
        if load is None or _straight_line_fence(lines[start:load]):
            continue
        jump = _jump(lines, label)
        store = max((index for index in range(jump or 0) if _op(lines[index]).startswith("ds_store")),
                    default=None)
        has_copy_store = any(_op(line).startswith("ds_store") for line in lines[start:load])
        if store is None or has_copy_store or not _straight_line_fence(lines[store + 1:jump]):
            unfenced.append(label)
    assert not unfenced, (
        "missing straight-line ds_store drain + workgroup barrier (s_barrier_signal/-1 -> "
        "s_barrier_wait/-1) before the epilogue LDS reads of %s" % unfenced
    )
