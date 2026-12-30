# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The control-flow and scalar-memory predicates shared by the subtile schedulers."""

import pytest

from rocisa.code import Label
from rocisa.container import sgpr, vgpr
from rocisa.instruction import SAddU32, SBranch, SCBranchSCC0, SLoadB32, SSetPCB64, VAddU32

from tensilelite.Components.Subtile.InstructionPredicates import _isControlFlow, _isSmem

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("make,isControlFlow", [
    (lambda: SBranch(labelName="L"), True),
    (lambda: SCBranchSCC0(labelName="L"), True),
    (lambda: SSetPCB64(src=sgpr(0, 2)), True),
    (lambda: Label("L", ""), True),
    (lambda: SAddU32(dst=sgpr(0), src0=sgpr(1), src1=2), False),
], ids=["branch", "cond-branch", "setpc", "label", "salu"])
def test_control_flow_predicate(make, isControlFlow):
    assert _isControlFlow(make()) is isControlFlow


def test_scalar_memory_predicate():
    assert _isSmem(SLoadB32(dst=sgpr(0), base=sgpr(4, 2), soffset=0))
    assert not _isSmem(VAddU32(dst=vgpr(0), src0=vgpr(1), src1=2))
