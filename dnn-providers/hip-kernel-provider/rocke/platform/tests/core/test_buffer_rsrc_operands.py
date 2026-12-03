# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The operands ``buffer_rsrc`` refuses in the LLVM and HIP lowerings of both engines.

``buffer_rsrc(ptr, num_bytes)`` lowers to ``@llvm.amdgcn.make.buffer.rsrc``,
whose ``p1`` overload names ``ptr addrspace(1)``:

- a pointer parameter declared ``addr_space="constant"`` is
  ``ptr addrspace(4)`` in the kernel header, so the call would not match the
  header. It is refused at every flavor, with the text the global-pointer ops
  use.
- llvm20's intrinsic takes an i32 ``num_records``; an i64 ``num_bytes`` would be
  printed as an i32 operand that does not match its own definition. It is
  refused at llvm20, with the fix in the message. llvm22 and later take an i64
  and zero-extend an i32, so both widths still lower there.

Before these refusals both engines emitted the call anyway, and an LLVM 20
``llc`` rejects the module ("'%X' defined with type 'ptr addrspace(4)' but
expected 'ptr addrspace(1)'"; "'%n' defined with type 'i64' but expected
'i32'").

The HIP lowering calls ``__builtin_amdgcn_make_buffer_rsrc`` with
``num_records`` cast to ``(int)`` (ROCm 7.1's builtin takes an ``int`` there,
later clang a 64-bit integer: ``int64_t`` in LLVM 22, ``uint64_t`` after). The
cast would truncate an i64 ``num_bytes``, so the HIP lowering refuses any width
but i32. It keeps a constant-space pointer: the HIP signature declares every
pointer parameter the same way, and the builtin takes a ``void*``.

Each case runs per engine, so the Python engine is checked in every lane; the
C++ cases skip where the ``rocke_engine`` binding is not built. There,
``future_intrinsic_lowering``'s ``buffer_rsrc_refusals`` CTest case checks the
C++ engine's refusals and its i32 / i64 lowerings.
"""

from __future__ import annotations

import pytest
from rocke.core.ir import F32, I32, I64, IRBuilder, PtrType
from rocke.core.lower_llvm import LLVM_FLAVORS
from rocke.tests.engines import (
    ENGINES,
    assert_engine_rejects,
    assert_engine_rejects_hip,
    lower_hip_with_engine,
    lower_with_engine,
)

FLAVORS_AFTER_LLVM20 = tuple(f for f in LLVM_FLAVORS if f != "llvm20")
ARCH = "gfx942"


def _rsrc_kernel(name, *, constant, num_bytes_type):
    """A buffer_rsrc over ``X`` with a ``num_bytes`` parameter of
    ``num_bytes_type``, and one load through it; ``X`` is declared
    ``addr_space="constant"`` when ``constant`` is set."""
    b = IRBuilder(name)
    space = {"addr_space": "constant"} if constant else {}
    x = b.param("X", PtrType(F32, "global"), **space)
    y = b.param("Y", PtrType(F32, "global"))
    n = b.param("n", num_bytes_type)
    rsrc = b.buffer_rsrc(x, n)
    value = b.buffer_load_vN(rsrc, b.const_i32(0), b.const_i32(0), F32, 1)
    b.global_store(y, b.const_i32(0), b.vec_extract(value, 0))
    b.ret()
    return b.kernel


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("flavor", LLVM_FLAVORS)
def test_the_llvm_lowering_refuses_a_constant_space_pointer(flavor, engine):
    kernel = _rsrc_kernel("rsrc_constant", constant=True, num_bytes_type=I32)
    assert_engine_rejects(
        kernel,
        ARCH,
        engine=engine,
        error_type=TypeError,
        message="buffer_rsrc ptr must be a global pointer, got ptr addrspace(4) "
        "(its parameter's addr_space)",
        llvm_flavor=flavor,
    )


@pytest.mark.parametrize("engine", ENGINES)
def test_the_llvm_lowering_refuses_an_i64_num_bytes_at_llvm20(engine):
    kernel = _rsrc_kernel("rsrc_i64", constant=False, num_bytes_type=I64)
    assert_engine_rejects(
        kernel,
        ARCH,
        engine=engine,
        error_type=ValueError,
        message="buffer_rsrc num_bytes must be i32 at llvm20, got i64; the llvm20 "
        "make.buffer.rsrc takes an i32 num_records, so pass the byte count as i32",
        llvm_flavor="llvm20",
    )


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("flavor", LLVM_FLAVORS)
def test_an_i32_num_bytes_lowers_at_every_flavor(flavor, engine):
    kernel = _rsrc_kernel("rsrc_i32", constant=False, num_bytes_type=I32)
    ir = lower_with_engine(kernel, ARCH, engine=engine, llvm_flavor=flavor)
    if flavor == "llvm20":
        assert (
            "@llvm.amdgcn.make.buffer.rsrc.p1(ptr addrspace(1) %X, i16 0, i32 %n," in ir
        )
    else:
        assert "= zext i32 %n to i64" in ir
        assert (
            "@llvm.amdgcn.make.buffer.rsrc.p8.p1(ptr addrspace(1) %X, i16 0, i64 %"
            in ir
        )


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("flavor", FLAVORS_AFTER_LLVM20)
def test_an_i64_num_bytes_lowers_after_llvm20(flavor, engine):
    kernel = _rsrc_kernel("rsrc_i64", constant=False, num_bytes_type=I64)
    ir = lower_with_engine(kernel, ARCH, engine=engine, llvm_flavor=flavor)
    assert (
        "@llvm.amdgcn.make.buffer.rsrc.p8.p1(ptr addrspace(1) %X, i16 0, i64 %n," in ir
    )


@pytest.mark.parametrize("engine", ENGINES)
def test_the_hip_lowering_refuses_an_i64_num_bytes(engine):
    kernel = _rsrc_kernel("rsrc_i64", constant=False, num_bytes_type=I64)
    assert_engine_rejects_hip(
        kernel,
        ARCH,
        engine=engine,
        error_type=ValueError,
        message="buffer_rsrc num_bytes must be i32 in the HIP lowering, got i64; "
        "the HIP lowering casts num_records to (int), so a wider byte count "
        "would be truncated; pass it as i32",
    )


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("constant", (False, True))
def test_the_hip_lowering_keeps_an_i32_num_bytes_and_a_constant_space_pointer(
    constant, engine
):
    kernel = _rsrc_kernel("rsrc_hip", constant=constant, num_bytes_type=I32)
    hip = lower_hip_with_engine(kernel, ARCH, engine=engine)
    assert "void rsrc_hip(float* __restrict__ X, float* __restrict__ Y, int n)" in hip
    assert (
        "__builtin_amdgcn_make_buffer_rsrc((void*)X, /*stride=*/(short)0, "
        "/*num_records=*/(int)n, " in hip
    )


# -- word3: an explicit per-resource DWORD3 overrides the target's default ---

_WORD3_OVERRIDE = 0x00020000  # hipBLASLt's / CK's gfx94x/gfx950 DATA_FORMAT value


def _rsrc_kernel_word3(name, *, word3):
    """Like ``_rsrc_kernel`` but passes ``word3`` through to ``buffer_rsrc``."""
    b = IRBuilder(name)
    x = b.param("X", PtrType(F32, "global"))
    y = b.param("Y", PtrType(F32, "global"))
    n = b.param("n", I32)
    rsrc = b.buffer_rsrc(x, n, word3=word3)
    value = b.buffer_load_vN(rsrc, b.const_i32(0), b.const_i32(0), F32, 1)
    b.global_store(y, b.const_i32(0), b.vec_extract(value, 0))
    b.ret()
    return b.kernel


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("flavor", LLVM_FLAVORS)
def test_word3_override_replaces_the_default_in_the_llvm_lowering(flavor, engine):
    kernel = _rsrc_kernel_word3("rsrc_word3", word3=_WORD3_OVERRIDE)
    ir = lower_with_engine(kernel, ARCH, engine=engine, llvm_flavor=flavor)
    assert f"i32 {_WORD3_OVERRIDE})" in ir


@pytest.mark.parametrize("engine", ENGINES)
def test_word3_override_replaces_the_default_in_the_hip_lowering(engine):
    kernel = _rsrc_kernel_word3("rsrc_word3_hip", word3=_WORD3_OVERRIDE)
    hip = lower_hip_with_engine(kernel, ARCH, engine=engine)
    assert f"/*flags=*/(int)0x{_WORD3_OVERRIDE:08X});" in hip


@pytest.mark.parametrize(
    ("word3", "error_type", "message"),
    [
        (1 << 32, ValueError, "buffer_rsrc failed - word3=4294967296, expected a u32"),
        (-1, ValueError, "buffer_rsrc failed - word3=-1, expected a u32"),
        (159744.0, TypeError, "buffer_rsrc failed - word3=float, expected an integer"),
        (True, TypeError, "buffer_rsrc failed - word3=bool, expected an integer"),
    ],
)
def test_the_builder_refuses_a_word3_that_is_not_a_u32(word3, error_type, message):
    b = IRBuilder("rsrc_word3_bad")
    x = b.param("X", PtrType(F32, "global"))
    n = b.const_i32(0)
    with pytest.raises(error_type) as error:
        b.buffer_rsrc(x, n, word3=word3)
    assert error.value.args[0] == message


# IR can reach the lowerers without IRBuilder.buffer_rsrc (hand-built or
# deserialized), so each lowerer of each engine refuses a bad word3 itself,
# never wrapping it into a different DWORD3 or falling back to the default.
_BAD_WORD3 = [
    (1 << 32, ValueError, "tile.buffer_rsrc failed - word3=4294967296, expected a u32"),
    (-1, ValueError, "tile.buffer_rsrc failed - word3=-1, expected a u32"),
    (159744.0, TypeError, "tile.buffer_rsrc failed - word3=float, expected an integer"),
    (True, TypeError, "tile.buffer_rsrc failed - word3=bool, expected an integer"),
]


def _rsrc_kernel_raw_word3(name, word3):
    """``_rsrc_kernel_word3`` with ``word3`` written onto the op unchecked."""
    kernel = _rsrc_kernel_word3(name, word3=None)
    (op,) = [op for op in kernel.body.ops if op.name == "tile.buffer_rsrc"]
    op.attrs["word3"] = word3
    return kernel


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("flavor", LLVM_FLAVORS)
@pytest.mark.parametrize(("word3", "error_type", "message"), _BAD_WORD3)
def test_the_llvm_lowering_refuses_a_word3_that_is_not_a_u32(
    word3, error_type, message, flavor, engine
):
    kernel = _rsrc_kernel_raw_word3("rsrc_word3_bad", word3)
    assert_engine_rejects(
        kernel,
        ARCH,
        engine=engine,
        error_type=error_type,
        message=message,
        llvm_flavor=flavor,
    )


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(("word3", "error_type", "message"), _BAD_WORD3)
def test_the_hip_lowering_refuses_a_word3_that_is_not_a_u32(
    word3, error_type, message, engine
):
    kernel = _rsrc_kernel_raw_word3("rsrc_word3_bad_hip", word3)
    assert_engine_rejects_hip(
        kernel, ARCH, engine=engine, error_type=error_type, message=message
    )


# A word with bit 31 set prints unsigned in both engines, never negative.
_WORD3_HIGH = 0x80027000


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("flavor", LLVM_FLAVORS)
def test_a_word3_with_bit_31_set_prints_unsigned_in_the_llvm_lowering(flavor, engine):
    kernel = _rsrc_kernel_word3("rsrc_word3_high", word3=_WORD3_HIGH)
    ir = lower_with_engine(kernel, ARCH, engine=engine, llvm_flavor=flavor)
    assert f"i32 {_WORD3_HIGH})" in ir


@pytest.mark.parametrize("engine", ENGINES)
def test_a_word3_with_bit_31_set_prints_unsigned_in_the_hip_lowering(engine):
    kernel = _rsrc_kernel_word3("rsrc_word3_high_hip", word3=_WORD3_HIGH)
    hip = lower_hip_with_engine(kernel, ARCH, engine=engine)
    assert f"/*flags=*/(int)0x{_WORD3_HIGH:08X});" in hip
