# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Assembly helpers in rocisa.functions: branch, saturate-cast, LDS init and
static multiply helpers."""

import pytest

from rocisa.code import Label
from rocisa.container import ContinuousRegister, sgpr, vgpr
from rocisa.enum import DataTypeEnum as DataType
from rocisa.enum import SaturateCastType
from rocisa.functions import (BranchIfNotZero, BranchIfZero, DSInit, VSaturateCastInt,
                              scalarStaticMultiply64, vectorAddMultiplyBpe,
                              vectorStaticMultiply, vectorStaticMultiplyAdd)

pytestmark = pytest.mark.usefixtures("use_isa")


def _asm(module):
    """Instruction text without comments (comment-only lines are dropped)."""
    lines = [line.split("//")[0].rstrip() for line in str(module).splitlines()]
    return [line for line in lines if line]


LABEL = Label("Skip", "")


@pytest.mark.parametrize("dtype,expected", [
    (DataType.ComplexDouble, [
        "v_cmp_eq_f64 s[40:41], s[sgprBeta:sgprBeta+1], 0.0",
        "v_cmp_eq_f64 vcc, s[sgprBeta+2:sgprBeta+2+1], 0.0",
        "s_and_b64 s[40:41], vcc, s[40:41]",
        "s_cmp_eq_u64 s[40:41], 0",
        "s_cbranch_scc0 label_Skip"]),
    (DataType.Double, [
        "v_cmp_eq_f64 vcc, s[sgprBeta:sgprBeta+1], 0.0",
        "s_cbranch_vccnz label_Skip"]),
    (DataType.ComplexFloat, [
        "v_cmp_eq_f32 s[40:41], s[sgprBeta], 0.0",
        "v_cmp_eq_f32 vcc, s[sgprBeta+1], 0.0",
        "s_and_b64 s[40:41], vcc, s[40:41]",
        "s_cmp_eq_u64 s[40:41], 0",
        "s_cbranch_scc0 label_Skip"]),
    (DataType.Float, ["v_cmp_eq_f32 vcc, s[sgprBeta], 0.0", "s_cbranch_vccnz label_Skip"]),
    (DataType.Half, ["v_cmp_eq_f32 vcc, s[sgprBeta], 0.0", "s_cbranch_vccnz label_Skip"]),
    (DataType.BFloat16, ["v_cmp_eq_f32 vcc, s[sgprBeta], 0.0", "s_cbranch_vccnz label_Skip"]),
    (DataType.Int32, ["s_cmp_eq_u32 s[sgprBeta], 0", "s_cbranch_scc1 label_Skip"]),
    (DataType.Int64, ["s_cmp_eq_u64 s[sgprBeta:sgprBeta+1], 0", "s_cbranch_scc1 label_Skip"]),
])
def test_branch_if_zero_wave64(dtype, expected):
    assert _asm(BranchIfZero("Beta", dtype, 40, 2, LABEL, 64)) == expected


@pytest.mark.parametrize("dtype,width", [(DataType.ComplexFloat, 1), (DataType.ComplexDouble, 2)])
def test_branch_if_zero_complex_wave32(dtype, width):
    # Wave32 uses 32-bit masks; a numeric base index is offset numerically for
    # the imaginary part.
    lines = _asm(BranchIfZero("20", dtype, 40, 1, LABEL, 32))
    assert lines[2] == "s_and_b32 s40, vcc, s40"
    assert lines[3] == "s_cmp_eq_u32 s40, 0"
    assert lines[4] == "s_cbranch_scc0 label_Skip"
    # A numeric name is a real register index (s20), not a symbol called sgpr20.
    real = "s20" if width == 1 else "s[20:21]"
    imag = "s21" if width == 1 else "s[22:23]"
    assert lines[0].split(", ")[1] == real
    assert lines[1].split(", ")[1] == imag
    assert "sgpr20" not in "\n".join(lines)


def test_branch_if_zero_unsupported_type():
    with pytest.raises(RuntimeError, match="Unsupported compute data type"):
        BranchIfZero("Beta", DataType.Int8, 40, 2, LABEL, 64)


@pytest.mark.parametrize("dtype,expected", [
    (DataType.ComplexDouble, [
        "v_cmp_eq_f64 vcc, s[sgprAlpha:sgprAlpha+1], 0.0",
        "s_cbranch_vccz label_Skip",
        "v_cmp_eq_f64 vcc, s[sgprAlpha+2:sgprAlpha+2+1], 0.0",
        "s_cbranch_vccz label_Skip"]),
    (DataType.Double, ["v_cmp_eq_f64 vcc, s[sgprAlpha:sgprAlpha+1], 0.0",
                       "s_cbranch_vccz label_Skip"]),
    (DataType.ComplexFloat, [
        "v_cmp_eq_f32 vcc, s[sgprAlpha], 0.0",
        "s_cbranch_vccz label_Skip",
        "v_cmp_eq_f32 vcc, s[sgprAlpha+1], 0.0",
        "s_cbranch_vccz label_Skip"]),
    (DataType.Float, ["v_cmp_eq_f32 vcc, s[sgprAlpha], 0.0", "s_cbranch_vccz label_Skip"]),
    (DataType.Half, ["v_cmp_eq_f32 vcc, s[sgprAlpha], 0.0", "s_cbranch_vccz label_Skip"]),
    (DataType.Int64, ["s_cmp_eq_u64 s[sgprAlpha:sgprAlpha+1], 0", "s_cbranch_scc0 label_Skip"]),
    (DataType.Int32, ["s_cmp_eq_u32 s[sgprAlpha], 0", "s_cbranch_scc0 label_Skip"]),
    (DataType.Int8, ["s_cmp_eq_u32 s[sgprAlpha], 0", "s_cbranch_scc0 label_Skip"]),
])
def test_branch_if_not_zero(dtype, expected):
    assert _asm(BranchIfNotZero("Alpha", dtype, LABEL)) == expected


def test_saturate_cast_int():
    assert _asm(VSaturateCastInt(vgpr(3), 4, 5, -128, 127)) == [
        "s_movk_i32 s5, -128",
        "v_mov_b32 v4, 127",
        "v_med3_i32 v3, v3, s5, v4",
    ]
    assert _asm(VSaturateCastInt(vgpr(3), 4, 5, -128, 127, SaturateCastType.NORMAL, False)) == [
        "v_med3_i32 v3, v3, s5, v4",
    ]
    assert _asm(VSaturateCastInt(vgpr(3), 4, 5, -128, 127, SaturateCastType.DO_NOTHING)) == []
    assert _asm(VSaturateCastInt(vgpr(3), 4, 5, -128, 127, SaturateCastType.UPPER)) == [
        "v_min_i32 v3, 127, v3",
    ]
    assert _asm(VSaturateCastInt(vgpr(3), 4, 5, 0, 255, SaturateCastType.LOWER)) == [
        "v_max_i32 v3, 0, v3",
    ]


def test_ds_init_requires_two_tmp_vgprs():
    with pytest.raises(RuntimeError, match="greater than 1"):
        DSInit(ContinuousRegister(10, 1), 256, 4096)


def test_ds_init_module():
    mod = DSInit(ContinuousRegister(10, 2), 256, 4096, 7)
    lines = _asm(mod)
    assert lines[2] == "v_mov_b32 v10, 7"
    assert sum(1 for line in lines if line.startswith("ds_write_b32")) == 4


@pytest.mark.parametrize("mult,expected", [
    (0, ["v_mov_b32 v1, 0"]),
    (8, ["v_lshlrev_b32 v1, 3, v2"]),
    (1, ["v_lshlrev_b32 v1, 0, v2"]),
    (12, ["v_mul_lo_u32 v1, 12, v2"]),
    (-12, ["v_mul_lo_u32 v1, -12, v2"]),
    (100, ["s_mov_b32 s7, 100", "v_mul_lo_u32 v1, s7, v2"]),
])
def test_vector_static_multiply(mult, expected):
    assert _asm(vectorStaticMultiply(vgpr(1), vgpr(2), mult, ContinuousRegister(7, 1))) == expected


def test_vector_static_multiply_identity_and_errors():
    assert _asm(vectorStaticMultiply(vgpr(1), vgpr(1), 1)) == []
    with pytest.raises(RuntimeError, match="Invalid tmpSgprRes"):
        vectorStaticMultiply(vgpr(1), vgpr(2), 100)


@pytest.mark.parametrize("mult,expected", [
    (0, ["v_mov_b32 v1, v3"]),
    (1, ["v_add_u32 v1, v2, v3"]),
    (4, ["v_lshl_add_u32 v1, v2, 2, v3"]),
    (12, ["v_mad_u32_u24 v1, 12, v2, v3"]),
    (100, ["s_mov_b32 s7, 100", "v_mad_u32_u24 v1, s7, v2, v3"]),
])
def test_vector_static_multiply_add(mult, expected):
    mod = vectorStaticMultiplyAdd(vgpr(1), vgpr(2), mult, vgpr(3), ContinuousRegister(7, 1))
    assert _asm(mod) == expected


def test_vector_static_multiply_add_requires_tmp_sgpr():
    with pytest.raises(RuntimeError, match="Invalid tmpSgprRes"):
        vectorStaticMultiplyAdd(vgpr(1), vgpr(2), 100, vgpr(3))


def test_scalar_static_multiply64():
    assert _asm(scalarStaticMultiply64(sgpr(4, 2), sgpr(6, 2), 16)) == [
        "s_lshl_b64 s[4:5], s[6:7], 4"]
    assert _asm(scalarStaticMultiply64(sgpr(4, 2), sgpr(4, 2), 1)) == []
    with pytest.raises(RuntimeError, match="power of 2"):
        scalarStaticMultiply64(sgpr(4, 2), sgpr(6, 2), 6)
    # Multiplying by zero is just a zeroing move, with no shift by log2(0) after it.
    assert _asm(scalarStaticMultiply64(sgpr(4, 2), sgpr(6, 2), 0)) == ["s_mov_b64 s[4:5], 0"]


@pytest.mark.parametrize("bpe,expected", [
    (0.5, ["v_add_u32 v1, v2, v3", "v_lshrrev_b32 v1, 1, v1"]),
    (0.75, ["v_add_u32 v1, v2, v3", "v_mul_lo_u32 v1, 6, v1", "v_lshrrev_b32 v1, 3, v1"]),
    (1.0, ["v_add_u32 v1, v2, v3"]),
    (4.0, ["v_add_lshl_u32 v1, v2, v3, 2"]),
])
def test_vector_add_multiply_bpe(bpe, expected):
    assert _asm(vectorAddMultiplyBpe(1, 2, 3, bpe, "x")) == expected


def test_branch_if_zero_numeric_register_scalar_types():
    # Integer compares on a numeric register use that register directly.
    assert _asm(BranchIfZero("20", DataType.Int32, 40, 1, LABEL, 64))[0] == "s_cmp_eq_u32 s20, 0"
    assert _asm(BranchIfNotZero("20", DataType.Int64, LABEL))[0] == "s_cmp_eq_u64 s[20:21], 0"
