# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Unit coverage for the power-of-two shortcut of the workgroup-mapping divisions.

``DefaultWGM`` divides three times per tile with ``scalarUInt24DivideAndRemainder``, an f64
reciprocal on every lane of the wave. On gfx11 ``_wgmDivide`` puts a scalar shortcut in front:
when the divisor is a power of two at run time the quotient is ``dividend >> ff1(divisor)``;
otherwise the general division runs. Other targets get the general division alone.
"""

import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_test_helpers import init_rocisa  # noqa: E402

from rocisa.container import ContinuousRegister  # noqa: E402
from rocisa.functions import scalarUInt24DivideAndRemainder  # noqa: E402
from tensilelite.Components.WorkGroupMappingAlgos import _wgmDivide  # noqa: E402

pytestmark = pytest.mark.unit


class _Labels:
    def __init__(self):
        self.n = 0

    def getNameInc(self, name):
        self.n += 1
        return f"{name}_{self.n}"


def _args():
    return dict(qReg=20, dReg=21, divReg=22, rReg=23, tmpVgprRes=ContinuousRegister(idx=6, size=4), wavewidth=32, doRemainder=False)


def _lines(module):
    return [ln.split("//")[0].strip() for ln in str(module).splitlines() if ln.strip() and not ln.strip().startswith("//")]


def test_gfx11_gets_the_shortcut_in_front_of_the_general_division():
    init_rocisa("gfx1151", 32)
    writer = SimpleNamespace(labels=_Labels())
    lines = _lines(_wgmDivide(writer, {"ISA": (11, 5, 1)}, **_args()))
    general = _lines(scalarUInt24DivideAndRemainder(**_args()))
    assert lines[0] == "s_sub_u32 s20, s22, 1"
    assert lines[1] == "s_and_b32 s20, s20, s22"
    assert lines[2].startswith("s_cbranch_scc1 label_WGMDivGeneral")
    assert lines[3] == "s_ff1_i32_b32 s20, s22"
    assert lines[4] == "s_lshr_b32 s20, s21, s20"
    assert lines[5].startswith("s_branch label_WGMDivEnd")
    # the general division follows, unchanged, between its two labels
    assert lines[7:7 + len(general)] == general
    assert lines[-1].startswith("label_WGMDivEnd")


def test_other_targets_keep_the_general_division_only():
    init_rocisa("gfx942", 64)
    writer = SimpleNamespace(labels=_Labels())
    args = dict(_args(), wavewidth=64)
    assert _lines(_wgmDivide(writer, {"ISA": (9, 4, 2)}, **args)) == _lines(scalarUInt24DivideAndRemainder(**args))
    assert writer.labels.n == 0


@pytest.mark.parametrize("divisor", [1, 2, 4, 8, 16, 64, 512])
@pytest.mark.parametrize("dividend", [0, 1, 7, 8, 9, 63, 1000, 65535, (1 << 24) - 1])
def test_the_shortcut_arithmetic_is_the_quotient(divisor, dividend):
    # what the three scalar instructions compute for a power-of-two divisor
    assert (divisor - 1) & divisor == 0
    ff1 = (divisor & -divisor).bit_length() - 1
    assert dividend >> ff1 == dividend // divisor
