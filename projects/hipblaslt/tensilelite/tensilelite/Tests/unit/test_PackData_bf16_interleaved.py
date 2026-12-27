# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Unit coverage for the interleaved f32 -> bf16 pack of PackData_BF16.

Targets without a bf16 conversion instruction round each element with four dependent
vector ALU instructions. The sequential path sends every element through one temporary
and one lane mask. Given a temporary per element and a second lane mask
(``vgprBf16TempExtra`` / ``sgprBf16Mask2``, set for RDNA) the elements of one store are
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


@pytest.mark.parametrize("gwvw", [2, 4, 6, 8])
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


# ---- several stores converted together (the stores of one or two elements) ----

def _struct():
    return SimpleNamespace(vgprBf16Temp=40, vgprBf16Mask=41, vgprFp32Nan=42, vgprBf16Inc=43,
                           vgprBf16TempExtra=44, sgprBf16Mask2=31)


def _lines(module):
    return [ln.split("//")[0].strip() for ln in str(module).splitlines() if ln.strip() and not ln.strip().startswith("//")]


def _emit_stores(gwvw, sums):
    init_rocisa(_ARCH, 32)
    return _lines(PackData_BF16().interleaved(gwvw, list(sums), list(sums), _struct(), 30, 1))


def _emit_one_by_one(gwvw, sums):
    init_rocisa(_ARCH, 32)
    seq = SimpleNamespace(vgprBf16Temp=40, vgprBf16Mask=41, vgprFp32Nan=42, vgprBf16Inc=43,
                          vgprBf16TempExtra=-1, sgprBf16Mask2=-1)
    out = []
    for s in sums:
        out += _lines(PackData_BF16()(gwvw=gwvw, destIdx=s, elementSumIdx=s, bf16CVTVgprStruct=seq, tmpS01=30, laneSGPRC=1))
    return out


# ---- what the emitted instructions compute, one lane ----

_MASK, _NAN, _INC = 0xffff0000, 0x7fc00000, 0x7fff          # the constants the store keeps in v41, v42, v43
_INPUTS = [0x00000000, 0x80000000, 0x3f800000, 0x3f808000, 0x3f818000, 0x3f807fff, 0x3f808001, 0x3f80ffff,
           0x7f7fffff, 0x7f800000, 0xff800000, 0x7fc00000, 0x7f800001, 0xffc12345, 0x00008000, 0x12345678]


def _is_nan(bits):
    return (bits & 0x7f800000) == 0x7f800000 and (bits & 0x007fffff) != 0


def _bf16(bits):
    """f32 bits rounded to nearest even to bf16; the NaN constant for a NaN."""
    return (_NAN if _is_nan(bits) else (bits + ((bits >> 16) & 1) + _INC) & 0xffffffff) >> 16


def _run(lines, values):
    """Executes the conversion instructions on one lane. ``values``: register -> f32 bits."""
    v = dict(values)
    v.update({41: _MASK, 42: _NAN, 43: _INC})
    s = {}
    reg = lambda op: int(op[1:])
    for ln in lines:
        mnemonic, rest = ln.split(None, 1)
        ops = [op.strip() for op in rest.split(",")]
        if mnemonic == "v_bfe_u32":
            v[reg(ops[0])] = (v[reg(ops[1])] >> int(ops[2], 0)) & ((1 << int(ops[3], 0)) - 1)
        elif mnemonic == "v_add3_u32":
            v[reg(ops[0])] = (v[reg(ops[1])] + v[reg(ops[2])] + v[reg(ops[3])]) & 0xffffffff
        elif mnemonic == "v_cmp_u_f32":
            s[reg(ops[0])] = _is_nan(v[reg(ops[1])]) or _is_nan(v[reg(ops[2])])
        elif mnemonic == "v_cndmask_b32":
            v[reg(ops[0])] = v[reg(ops[2])] if s[reg(ops[3])] else v[reg(ops[1])]
        elif mnemonic == "v_lshrrev_b32":
            v[reg(ops[0])] = v[reg(ops[2])] >> int(ops[1], 0)
        elif mnemonic == "v_and_or_b32":
            v[reg(ops[0])] = (v[reg(ops[1])] & v[reg(ops[2])]) | v[reg(ops[3])]
        else:
            raise AssertionError("unexpected instruction: " + ln)
    return v


def _inputs(registers, shift):
    """A different input per register, so a value taken from the wrong element shows."""
    return {r: _INPUTS[(i * 5 + shift) % len(_INPUTS)] for i, r in enumerate(registers)}


@pytest.mark.parametrize("gwvw,sums", [(1, (8, 9, 10, 11)), (1, (8, 12, 20)), (1, (8,)), (2, (8, 16)), (2, (8,))])
@pytest.mark.parametrize("shift", range(len(_INPUTS)))
def test_stores_together_compute_the_rounded_value_of_their_own_element(gwvw, sums, shift):
    values = _inputs([s + i for s in sums for i in range(gwvw)], shift)
    together, one_by_one = _run(_emit_stores(gwvw, sums), values), _run(_emit_one_by_one(gwvw, sums), values)
    for s in sums:
        want = _bf16(values[s]) if gwvw == 1 else (_bf16(values[s + 1]) << 16) | _bf16(values[s])
        assert together[s] == want == one_by_one[s]


@pytest.mark.parametrize("gwvw", [2, 4, 6, 8])
@pytest.mark.parametrize("shift", range(len(_INPUTS)))
def test_one_wide_store_computes_the_rounded_value_of_every_element(gwvw, shift):
    values = _inputs(range(8, 8 + gwvw), shift)
    interleaved, sequential = _run(_emit(gwvw, True), values), _run(_emit(gwvw, False), values)
    for pair in range(gwvw // 2):
        want = (_bf16(values[8 + 2 * pair + 1]) << 16) | _bf16(values[8 + 2 * pair])
        assert interleaved[8 + pair] == want == sequential[8 + pair]


def test_stores_together_convert_operation_by_operation():
    lines = _emit_stores(1, (8, 9, 10, 11))
    assert [ln.split()[0] for ln in lines] == (["v_bfe_u32"] * 4 + ["v_add3_u32"] * 4
                                               + ["v_cmp_u_f32"] * 2 + ["v_cndmask_b32"] * 2
                                               + ["v_cmp_u_f32"] * 2 + ["v_cndmask_b32"] * 2 + ["v_lshrrev_b32"] * 4)
