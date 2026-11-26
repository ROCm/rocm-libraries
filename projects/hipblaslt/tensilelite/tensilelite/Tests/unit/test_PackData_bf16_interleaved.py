# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Unit coverage for the interleaved f32 -> bf16 pack of PackData_BF16.

Targets without a bf16 conversion instruction round each element with four dependent
vector ALU instructions. The sequential path sends every element through one temporary
and one lane mask. Given a temporary per element and a second lane mask
(``vgprBf16TempExtra`` / ``sgprBf16Mask2``, set for gfx11) the elements of one store are
emitted interleaved. Both paths must emit the same instructions on the same inputs.
"""

import os
import re
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_test_helpers import init_rocisa  # noqa: E402

from tensilelite.Components.PackData import PackData_BF16  # noqa: E402

pytestmark = pytest.mark.unit

_ARCH = "gfx1151"


def _emit(gwvw, interleaved):
    init_rocisa(_ARCH, 32)
    struct = SimpleNamespace(vgprBf16Temp=40, vgprBf16Mask=41, vgprFp32Nan=42, vgprBf16Inc=43,
                             vgprBf16TempExtra=44 if interleaved else -1, sgprBf16Mask2=31 if interleaved else -1)
    module = PackData_BF16()(gwvw=gwvw, destIdx=8, elementSumIdx=8, bf16CVTVgprStruct=struct, tmpS01=30, laneSGPRC=1)
    return [ln.split("//")[0].strip() for ln in str(module).splitlines() if ln.strip() and not ln.strip().startswith("//")]


def _ops(lines):
    return sorted(ln.split()[0] for ln in lines)


@pytest.mark.parametrize("gwvw", [2, 4])
def test_interleaved_emits_the_same_instruction_set(gwvw):
    seq, ilv = _emit(gwvw, False), _emit(gwvw, True)
    assert _ops(seq) == _ops(ilv)
    assert len(ilv) == 5 * gwvw


@pytest.mark.parametrize("gwvw", [2, 4])
def test_interleaved_uses_one_temporary_per_element_and_two_masks(gwvw):
    ilv = _emit(gwvw, True)
    bfe_dst = [re.match(r"v_bfe_u32 v(\d+),", ln).group(1) for ln in ilv if ln.startswith("v_bfe_u32")]
    assert len(set(bfe_dst)) == gwvw                      # no element waits for another's temporary
    masks = {re.match(r"v_cmp_u_f32 s(\d+),", ln).group(1) for ln in ilv if ln.startswith("v_cmp_u_f32")}
    assert masks == {"30", "31"}
    # every rounding-bit extract comes before the first add: the chains are interleaved
    first_add = next(i for i, ln in enumerate(ilv) if ln.startswith("v_add3_u32"))
    assert all(ln.startswith("v_bfe_u32") for ln in ilv[:first_add]) and first_add == gwvw


def test_sequential_path_is_unchanged_without_the_extra_registers():
    seq = _emit(4, False)
    # one element after the other: NaN test, rounding bit, add, select per element, in that order
    assert [ln.split()[0] for ln in seq[:4]] == ["v_cmp_u_f32", "v_bfe_u32", "v_add3_u32", "v_cndmask_b32"]
    assert len({re.match(r"v_bfe_u32 v(\d+),", ln).group(1) for ln in seq if ln.startswith("v_bfe_u32")}) == 1


def test_gwvw_1_is_not_interleaved():
    assert _emit(1, True) == _emit(1, False)
