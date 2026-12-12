# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Magic division stays exact for dividends near 2**31.

``do_magic_division`` and ``do_magic_division_dynamic`` compute
``(umul_hi(n, multiplier) + n) >> shift``. For a dividend below 2**31 the sum
can pass the signed i32 maximum (from 1,610,612,736 for divisor 3) while
staying below 2**32, so it must be a no-unsigned-wrap add: a no-signed-wrap add
would make the quotient poison inside the range the helpers document.

These tests check the emitted LLVM text (the sum is ``add nuw``, never
``add nsw``) and, when a GPU is present, the quotients the hardware computes
for dividends on both sides of that point against numpy.
"""

from __future__ import annotations

import ctypes
import re
import struct

import numpy as np
import pytest

from rocke.core.ir import I32, IRBuilder, PtrType
from rocke.core.ir_serialize import serialize
from rocke.core.lower_llvm import LLVM_FLAVORS, _lower_kernel_to_llvm_python
from rocke.helpers.magic_division import (
    calculate_magic_numbers,
    calculate_magic_numbers_u31,
    do_magic_division,
    do_magic_division_dynamic,
    do_magic_division_u31_dynamic,
)
from rocke.tests.engines import native_engine_or_skip

FLAVORS = LLVM_FLAVORS
DIVIDENDS = (2**30 - 1, 2**30, 1_610_612_736, 2**31 - 1)
DIVISORS = (3, 9, 1025, 64)

# One divisor per class the docstring promises: 1 (identity), a power of two,
# an odd non-power, and the largest 31-bit value.
U31_DIVISORS = (1, 2, 64, 3, 9, 1025, 2**31 - 1)
U31_DIVIDENDS = (0, 1, 2, 3, 63, 64, 1024, 1025, 2**30, 2**31 - 2, 2**31 - 1)


def _static_kernel(divisor):
    """Lane i writes ``n[i] // divisor`` with the divisor's constants baked in."""
    b = IRBuilder(f"magic_div_static_{divisor}")
    dividends = b.param("n", PtrType(I32, "global"))
    out = b.param("q", PtrType(I32, "global"))
    lane = b.thread_id_x()
    multiplier, shift = calculate_magic_numbers(divisor)
    quotient = do_magic_division(
        b, b.global_load(dividends, lane, I32), multiplier, shift
    )
    b.store(quotient, out, lane)
    b.ret()
    return b.kernel


def _dynamic_kernel():
    """Lane i writes ``n[i] // d[i]`` from the runtime magic pair of ``d[i]``."""
    b = IRBuilder("magic_div_dynamic")
    ptrs = [b.param(name, PtrType(I32, "global")) for name in ("n", "mult", "shift")]
    out = b.param("q", PtrType(I32, "global"))
    lane = b.thread_id_x()
    dividend, multiplier, shift = (b.global_load(p, lane, I32) for p in ptrs)
    b.store(do_magic_division_dynamic(b, dividend, multiplier, shift), out, lane)
    b.ret()
    return b.kernel


def _sum_lines(text):
    """The ``add`` lines of the lowered magic-division sequence."""
    return [line.strip() for line in text.splitlines() if re.search(r"= add ", line)]


# --------------------------------------------------------------------------
# IR text
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kernel", [_static_kernel(3), _dynamic_kernel()], ids=["static", "dynamic"]
)
def test_the_sum_is_a_no_unsigned_wrap_add(kernel):
    for flavor in FLAVORS:
        text = _lower_kernel_to_llvm_python(kernel, arch="gfx942", llvm_flavor=flavor)
        lines = _sum_lines(text)
        assert lines, text
        assert all(
            line.split("=", 1)[1].startswith(" add nuw ") for line in lines
        ), lines
        assert "add nsw" not in text


@pytest.mark.parametrize(
    "kernel", [_static_kernel(3), _dynamic_kernel()], ids=["static", "dynamic"]
)
def test_both_engines_emit_the_same_text(kernel):
    native = native_engine_or_skip()
    ir = serialize(kernel)
    for flavor in FLAVORS:
        python_text = _lower_kernel_to_llvm_python(
            kernel, arch="gfx942", llvm_flavor=flavor
        )
        assert (
            native.lower_serialized_ir(ir, arch="gfx942", flavor=flavor) == python_text
        )


# --------------------------------------------------------------------------
# u31 (round-up, no add) magic division
# --------------------------------------------------------------------------


def _u31_quotient(dividend, multiplier, shift):
    """Host simulation of ``do_magic_division_u31_dynamic``'s
    ``umul_hi(dividend, multiplier) >> shift``, with the ``multiplier == 0``
    (divisor-of-1) case returning ``dividend`` unchanged."""
    if multiplier == 0:
        return dividend
    return ((dividend * multiplier) >> 32) >> shift


@pytest.mark.parametrize("divisor", U31_DIVISORS)
def test_calculate_magic_numbers_u31_matches_floor_division(divisor):
    multiplier, shift = calculate_magic_numbers_u31(divisor)
    if divisor == 1:
        assert (multiplier, shift) == (0, 0)
    for dividend in U31_DIVIDENDS:
        assert _u31_quotient(dividend, multiplier, shift) == dividend // divisor, (
            divisor,
            dividend,
        )


@pytest.mark.parametrize("divisor", [d for d in U31_DIVISORS if d > 1])
def test_calculate_magic_numbers_u31_pair_is_in_range(divisor):
    multiplier, shift = calculate_magic_numbers_u31(divisor)
    assert 0 < multiplier < (1 << 32)
    assert 0 <= shift <= 31


def test_u31_without_one_returns_zero_for_a_divisor_of_one():
    """``one=False`` drops the multiplier == 0 select, so divisor 1 yields 0 (the documented
    caller contract); divisors >= 2 are unaffected."""
    multiplier, shift = calculate_magic_numbers_u31(1)
    assert ((((1 << 31) - 1) * multiplier) >> 32) >> shift == 0
    multiplier, shift = calculate_magic_numbers_u31(7)
    assert ((((1 << 31) - 1) * multiplier) >> 32) >> shift == ((1 << 31) - 1) // 7


def test_calculate_magic_numbers_u31_rejects_a_divisor_below_one():
    with pytest.raises(ValueError):
        calculate_magic_numbers_u31(0)


def _u31_dynamic_kernel(one: bool = True):
    """Lane i writes ``n[i] // d[i]`` from the runtime round-up magic pair of ``d[i]``."""
    b = IRBuilder("magic_div_u31_dynamic")
    ptrs = [b.param(name, PtrType(I32, "global")) for name in ("n", "mult", "shift")]
    out = b.param("q", PtrType(I32, "global"))
    lane = b.thread_id_x()
    dividend, multiplier, shift = (b.global_load(p, lane, I32) for p in ptrs)
    b.store(
        do_magic_division_u31_dynamic(b, dividend, multiplier, shift, one=one),
        out,
        lane,
    )
    b.ret()
    return b.kernel


def test_u31_dynamic_selects_the_dividend_when_the_divisor_is_one():
    text = _lower_kernel_to_llvm_python(
        _u31_dynamic_kernel(), arch="gfx942", llvm_flavor=FLAVORS[0]
    )
    assert "select" in text


def test_u31_dynamic_without_one_emits_no_select():
    text = _lower_kernel_to_llvm_python(
        _u31_dynamic_kernel(one=False), arch="gfx942", llvm_flavor=FLAVORS[0]
    )
    assert "select" not in text


def test_u31_dynamic_both_engines_emit_the_same_text():
    native = native_engine_or_skip()
    kernel = _u31_dynamic_kernel()
    ir = serialize(kernel)
    for flavor in FLAVORS:
        python_text = _lower_kernel_to_llvm_python(
            kernel, arch="gfx942", llvm_flavor=flavor
        )
        assert (
            native.lower_serialized_ir(ir, arch="gfx942", flavor=flavor) == python_text
        )


# --------------------------------------------------------------------------
# GPU values
# --------------------------------------------------------------------------


def _run(arch, kernel, inputs):
    """Launch ``kernel`` on one wave over ``inputs``; return its i32 output."""
    from rocke.runtime.comgr import build_hsaco_from_llvm_ir
    from rocke.runtime.hip_module import Runtime

    blob, _ = build_hsaco_from_llvm_ir(
        _lower_kernel_to_llvm_python(kernel, arch=arch),
        isa=f"amdgcn-amd-amdhsa--{arch}",
    )
    runtime = Runtime()
    module = runtime.load_module(blob)
    out = np.full_like(inputs[0], -7)
    arrays = [np.ascontiguousarray(a).copy() for a in inputs] + [out]
    ptrs = []
    try:
        for array in arrays:
            ptr = runtime.alloc(array.nbytes)
            ptrs.append(ptr)
            buf = (ctypes.c_ubyte * array.nbytes).from_buffer(array)
            runtime.memcpy_h2d(ptr, buf, array.nbytes)
        runtime.launch_blocking(
            module.get_function(kernel.name),
            (1, 1, 1),
            (len(out), 1, 1),
            struct.pack(f"{len(ptrs)}Q", *ptrs),
        )
        buf = (ctypes.c_ubyte * out.nbytes).from_buffer(out)
        runtime.memcpy_d2h(buf, ptrs[-1], out.nbytes)
    finally:
        for ptr in ptrs:
            runtime.free(ptr)
        module.unload()
    return out


@pytest.fixture(scope="module")
def gpu_arch():
    from rocke.tests.gpu import current_device_arch

    arch = current_device_arch()
    return arch


@pytest.mark.gpu
@pytest.mark.parametrize("divisor", DIVISORS)
def test_static_quotients_match_numpy(gpu_arch, divisor):
    dividends = np.array(DIVIDENDS, dtype=np.int32)
    got = _run(gpu_arch, _static_kernel(divisor), [dividends])
    np.testing.assert_array_equal(got, dividends // divisor)


@pytest.mark.gpu
def test_dynamic_quotients_match_numpy(gpu_arch):
    cases = [(n, d) for d in DIVISORS for n in DIVIDENDS]
    dividends = np.array([n for n, _ in cases], dtype=np.int32)
    magic = [calculate_magic_numbers(d) for _, d in cases]
    multipliers = np.array([m for m, _ in magic], dtype=np.uint32).view(np.int32)
    shifts = np.array([s for _, s in magic], dtype=np.int32)
    divisors = np.array([d for _, d in cases], dtype=np.int32)
    got = _run(gpu_arch, _dynamic_kernel(), [dividends, multipliers, shifts])
    np.testing.assert_array_equal(got, dividends // divisors)


@pytest.mark.gpu
def test_u31_dynamic_quotients_match_numpy(gpu_arch):
    cases = [(n, d) for d in U31_DIVISORS for n in U31_DIVIDENDS]
    dividends = np.array([n for n, _ in cases], dtype=np.int32)
    magic = [calculate_magic_numbers_u31(d) for _, d in cases]
    multipliers = np.array([m for m, _ in magic], dtype=np.uint32).view(np.int32)
    shifts = np.array([s for _, s in magic], dtype=np.int32)
    divisors = np.array([d for _, d in cases], dtype=np.int32)
    got = _run(gpu_arch, _u31_dynamic_kernel(), [dividends, multipliers, shifts])
    np.testing.assert_array_equal(got, dividends // divisors)
