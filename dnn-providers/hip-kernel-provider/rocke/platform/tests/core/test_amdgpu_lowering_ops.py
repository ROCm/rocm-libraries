# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Core-lowering unit tests for the AMDGPU op additions that back the gfx950
grouped / ragged GEMM family.

These are engine-level (not kernel-family) contracts, so they live in
``tests/core``:

* ``lower_hip._op_tile_inline_asm`` -- general GCC-style inline asm in the HIP
  backend, with LLVM ``$N`` -> GCC ``%N`` placeholder translation and a memory
  clobber for side-effecting asm.
* ``lower_hip`` typed vector loads/stores -- the element-type prefix map must
  honor i32/f32/i8 for both the LDS and the global vN ops (the prior f16-only
  map silently reinterpreted them as f16), and reject anything unmapped.
* ``lower_hip`` arch seam -- an explicitly passed arch must resolve in the arch
  catalog; only an omitted arch falls back to the gfx950 baseline.
* f64 ops without an f64 lowering (transcendental math, ``fma``, ``fmax3``,
  ``fmin3``, ``vector_fma``) -- raise in both ``lower_hip`` and ``lower_llvm``
  instead of computing through f32. f64 ``fabs`` has one and stays in double.
* ``lower_llvm`` f64 ``vector_add`` / ``vector_sub`` / ``vector_mul`` -- emit
  ``fadd`` / ``fsub`` / ``fmul`` on ``<N x double>``, not the integer ops.
* ``lower_llvm._op_memref_global_atomic_add_pk_bf16`` -- lowers to a generic
  ``atomicrmw fadd <2 x bfloat>`` (the ``llvm.amdgcn.global.atomic.fadd.v2bf16``
  intrinsic does not exist in the shipping ROCm LLVM).
* ``lower_llvm._op_memref_global_atomic_add_pk_f16`` -- the same generic
  ``atomicrmw fadd`` on ``<2 x half>``, at the op's ordering, pinned to
  ``syncscope("agent")`` so it matches what the HIP engine's
  ``__builtin_amdgcn_global_atomic_fadd_v2f16`` already compiles to. The
  legacy ``llvm.amdgcn.global.atomic.fadd.v2f16`` intrinsic auto-upgrades to
  an agent-scope ``seq_cst`` atomic, which fences every add with an L2
  writeback and invalidate.
* ``IRBuilder.ds_read_tr16_*`` result-name hint -- must be ``dtr16`` (not
  ``tr16``) so the fresh-name counter can never collide with an ``arith.trunc``
  result (``tr`` + id).
* ``lower_llvm._op_tile_ds_read_tr_b8`` -- for gfx950, at every LLVM flavor, for
  every element type and in both engines, a call of
  ``llvm.amdgcn.ds.read.tr8.b64`` at the element's LDS address, declared, with
  no inline assembly, carrying the allocation's alias scopes when the kernel
  asks for them; compiled for gfx950, the result is waited for before its first
  use (LLVM knows nothing of what assembly reads, so the old form got no wait);
  for gfx942, which lacks the instruction, refused in the arch-domain lane's
  ``error`` mode.

No GPU: text lowering (``lower_kernel_to_hip`` / ``lower_kernel_to_llvm``),
IRBuilder-level checks, and one compile to gfx950 code with the host's clang
(skipped, naming why, where none can compile it).

Run:  PYTHONPATH=python python3 tests/core/test_amdgpu_lowering_ops.py
"""

from __future__ import annotations

import re
import unittest
from typing import ClassVar

import pytest
from rocke.core.arch import domain as arch_domain
from rocke.core.ir import (
    BF8E5M2,
    BF16,
    F16,
    F64,
    FP8E4M3,
    I8,
    I32,
    IRBuilder,
    PtrType,
    VectorType,
)
from rocke.core.lower_hip import lower_kernel_to_hip
from rocke.core.lower_llvm import LLVM_FLAVORS, ArchDomainError, lower_kernel_to_llvm
from rocke.tests.engines import (
    assert_engine_rejects,
    available_engines,
    lower_with_engine,
)
from rocke.tests.ir_validity import require_arbiter_llvm_flavor, target_instructions


class TestPackedBf16AtomicLowering(unittest.TestCase):
    def _kernel(self):
        b = IRBuilder("pk_bf16_atomic")
        p = b.param("p", PtrType(BF16, "global"))
        idx = b.param("idx", I32)
        val = b.global_load_vN(p, idx, BF16, 2, align=4)  # <2 x bf16>
        b.global_atomic_add_pk_bf16(p, idx, val)
        b.ret()
        return b.kernel

    def test_lowers_to_generic_atomicrmw(self):
        ir = lower_kernel_to_llvm(self._kernel(), arch="gfx950")
        self.assertIn("atomicrmw fadd ptr addrspace(1)", ir)
        self.assertIn("<2 x bfloat>", ir)
        # Device-local HBM contract metadata drives HW pk_add selection.
        self.assertIn("amdgpu.no.fine.grained.memory", ir)
        # Unscoped (system scope), unlike the f16 sibling below: left as-is
        # since this predates the f16 scope fix and nothing flagged a
        # cross-engine mismatch for it.
        self.assertNotIn("syncscope", ir)

    def test_does_not_emit_nonexistent_intrinsic(self):
        # This intrinsic is not in the shipping ROCm LLVM; emitting it was the bug.
        ir = lower_kernel_to_llvm(self._kernel(), arch="gfx950")
        self.assertNotIn("llvm.amdgcn.global.atomic.fadd.v2bf16", ir)


class TestPackedF16AtomicLowering(unittest.TestCase):
    def _kernel(self):
        b = IRBuilder("pk_f16_atomic")
        p = b.param("p", PtrType(F16, "global"))
        idx = b.param("idx", I32)
        val = b.global_load_vN(p, idx, F16, 2, align=4)  # <2 x f16>
        b.global_atomic_add_pk_f16(p, idx, val)
        b.ret()
        return b.kernel

    def test_lowers_to_relaxed_atomicrmw(self):
        ir = lower_kernel_to_llvm(self._kernel(), arch="gfx950")
        line = next(ln for ln in ir.splitlines() if "atomicrmw fadd" in ln)
        self.assertIn("<2 x half>", line)
        self.assertIn(" monotonic", line)
        self.assertIn("amdgpu.no.fine.grained.memory", line)
        # Pinned to agent scope (not left at LLVM's system default): the HIP
        # engine's __builtin_amdgcn_global_atomic_fadd_v2f16 already compiles
        # to syncscope("agent"), and the split-K buffer it adds into is
        # device-local, so agent scope keeps both engines' ISA in agreement.
        self.assertIn('syncscope("agent")', line)

    def test_does_not_emit_fencing_intrinsic(self):
        # The legacy intrinsic is upgraded to a seq_cst agent-scope atomic:
        # buffer_wbl2 / buffer_inv around every packed add.
        ir = lower_kernel_to_llvm(self._kernel(), arch="gfx950")
        self.assertNotIn("llvm.amdgcn.global.atomic.fadd.v2f16", ir)
        self.assertNotIn("seq_cst", ir)


class TestInlineAsmHipLowering(unittest.TestCase):
    def test_emits_volatile_and_translates_placeholders(self):
        b = IRBuilder("asm_probe")
        out = b.param("out", PtrType(I32, "global"))
        raw = b.inline_asm(
            "ds_read_b32 $0, $1 offset:0",
            "=v,v",
            [b.const_i32(0)],
            result_type=I32,
            sideeffect=True,
        )
        b.store(raw, out, b.const_i32(0))
        b.ret()

        hip = lower_kernel_to_hip(b.kernel, arch="gfx950")
        self.assertIn("asm volatile", hip)
        # LLVM $N placeholders must be rewritten to GCC-style %N.
        self.assertIn("%0", hip)
        self.assertIn("%1", hip)
        self.assertNotIn("$0", hip)
        # Side-effecting asm gets a memory clobber so it orders vs LDS traffic.
        self.assertIn('"memory"', hip)


class TestSmemTypedVectorLoadHip(unittest.TestCase):
    def _i32_roundtrip_kernel(self):
        b = IRBuilder("smem_i32")
        out = b.param("out", PtrType(I32, "global"))
        buf = b.smem_alloc(I32, [16, 4], name_hint="s")
        v = b.global_load_vN(out, b.const_i32(0), I32, 4, align=16)  # <4 x i32>
        b.smem_store_vN(buf, [b.const_i32(0), b.const_i32(0)], v, 4)
        loaded = b.smem_load_vN(buf, b.const_i32(0), b.const_i32(0), dtype=I32, n=4)
        b.global_store_vN(out, b.const_i32(0), loaded, n=4, align=16)
        b.ret()
        return b.kernel

    def test_i32_lds_vector_load_uses_i32_prefix_not_f16(self):
        hip = lower_kernel_to_hip(self._i32_roundtrip_kernel(), arch="gfx950")
        # The i32 LDS buffer must be loaded through an i32 vector view, not
        # reinterpreted as f16 (the prior f16-only prefix map's bug). Target the
        # LDS load specifically (`f16x` alone always appears in the prologue
        # typedefs, so a bare absence check would be meaningless).
        self.assertIn("__shared__ int s", hip)  # i32 LDS storage
        self.assertIn("reinterpret_cast<const i32x4*>", hip)  # typed i32 LDS load
        self.assertNotIn("reinterpret_cast<const f16x4*>(&s", hip)  # not as f16

    def test_i32_global_vector_ops_use_i32_prefix_not_f16(self):
        # Same contract on the global side: viewing an i32 load as f16x4 and then
        # assigning it to an i32x4 lvalue *converts* the four values instead of
        # moving the bytes.
        hip = lower_kernel_to_hip(self._i32_roundtrip_kernel(), arch="gfx950")
        self.assertIn("reinterpret_cast<const i32x4*>(out + ", hip)
        self.assertIn("reinterpret_cast<i32x4*>(out + ", hip)
        self.assertNotIn("f16x4*>(out + ", hip)

    def test_bf16_global_vector_ops_use_bf16_prefix(self):
        b = IRBuilder("global_bf16")
        p = b.param("p", PtrType(BF16, "global"))
        v = b.global_load_vN(p, b.const_i32(0), BF16, 4, align=8)
        b.global_store_vN(p, b.const_i32(0), v, n=4, align=8)
        b.ret()

        hip = lower_kernel_to_hip(b.kernel, arch="gfx950")
        self.assertIn("reinterpret_cast<const bf16x4*>(p + ", hip)
        self.assertIn("reinterpret_cast<bf16x4*>(p + ", hip)

    def test_unsupported_elem_type_raises_instead_of_falling_back(self):
        from rocke.core.lower_hip import _vec_prefix

        with self.assertRaises(NotImplementedError) as cm:
            _vec_prefix("u8", "global_load_vN")
        self.assertIn("global_load_vN", str(cm.exception))
        self.assertIn("u8", str(cm.exception))


class TestHipArchSeamValidation(unittest.TestCase):
    """An arch the caller passed explicitly must resolve or fail loudly; only an
    omitted arch takes the gfx950 baseline."""

    def _kernel(self):
        b = IRBuilder("arch_seam")
        out = b.param("out", PtrType(I32, "global"))
        b.store(b.const_i32(1), out, b.const_i32(0))
        b.ret()
        return b.kernel

    def test_unknown_arch_raises(self):
        with self.assertRaises(KeyError):
            lower_kernel_to_hip(self._kernel(), arch="gfx999")

    def test_empty_arch_raises(self):
        with self.assertRaises(ValueError):
            lower_kernel_to_hip(self._kernel(), arch="")

    def test_omitted_arch_uses_baseline(self):
        self.assertEqual(
            lower_kernel_to_hip(self._kernel()),
            lower_kernel_to_hip(self._kernel(), arch="gfx950"),
        )


class TestHipF64Rejection(unittest.TestCase):
    """f64 ops without an f64 lowering fail explicitly in both lowerers."""

    def _kernel(self, op_name):
        b = IRBuilder(f"{op_name}_f64")
        out = b.param("out", PtrType(F64, "global"))
        idx = b.const_i32(0)
        if op_name == "vector_fma":
            v = b.global_load_vN(out, idx, F64, 2, align=16)
            b.global_store_vN(out, idx, b.vector_fma(v, v, v), n=2, align=16)
        else:
            x = b.global_load(out, idx, F64, align=8)
            args = (x, x, x) if op_name in ("fma", "fmax3", "fmin3") else (x,)
            b.global_store(out, idx, getattr(b, op_name)(*args), align=8)
        b.ret()
        return b.kernel

    # Each op's exact rejection message: (HIP lowerer, LLVM lowerer).
    _REJECTIONS: ClassVar[dict[str, tuple[str, str]]] = {
        "exp2": ("math.exp2 does not support f64", "math.exp2 currently supports f32"),
        "log2": ("math.log2 does not support f64", "math.log2 currently supports f32"),
        "sqrt": ("math.sqrt does not support f64", "math.sqrt currently supports f32"),
        "rsqrt": (
            "math.rsqrt does not support f64",
            "math.rsqrt currently supports f32",
        ),
        "rcp_fast": (
            "math.rcp_fast does not support f64",
            "math.rcp_fast currently supports f32",
        ),
        "fma": ("arith.fma does not support f64", "fma: unsupported FP type 'f64'"),
        "fmax3": (
            "arith.fmax3 does not support f64",
            "fmax3: unsupported FP type 'f64'",
        ),
        "fmin3": (
            "arith.fmin3 does not support f64",
            "fmin3: unsupported FP type 'f64'",
        ),
        "vector_fma": (
            "vector.fma does not support f64",
            "vector_fma: unsupported element type 'f64'",
        ),
    }

    def test_unsupported_ops_raise(self):
        # The whole message is pinned, not just the exception type, so a
        # rejection raised for an unrelated reason cannot pass; the LLVM
        # refusal is checked on every engine this run drives.
        for op_name, (hip_msg, llvm_msg) in self._REJECTIONS.items():
            with self.subTest(op=op_name):
                kernel = self._kernel(op_name)
                with self.assertRaisesRegex(
                    NotImplementedError, rf"^{re.escape(hip_msg)}$"
                ):
                    lower_kernel_to_hip(kernel, arch="gfx942")
                for engine in available_engines():
                    assert_engine_rejects(
                        kernel,
                        "gfx942",
                        engine=engine,
                        error_type=NotImplementedError,
                        message=llvm_msg,
                    )

    def test_fabs_stays_in_double(self):
        # The f32 helper would round the value to f32; both lowerings keep it
        # in double: LLVM through llvm.fabs.f64, HIP through the double fabs.
        kernel = self._kernel("fabs")
        ll = lower_kernel_to_llvm(kernel, arch="gfx942")
        self.assertIn("declare double @llvm.fabs.f64(double)", ll)
        self.assertRegex(ll, r"= call double @llvm\.fabs\.f64\(double %")
        hip = lower_kernel_to_hip(kernel, arch="gfx942")
        self.assertRegex(hip, r"double \S+ = fabs\(")
        self.assertNotIn("fabsf", hip)

    def test_rcp_divides_in_double(self):
        hip = lower_kernel_to_hip(self._kernel("rcp"), arch="gfx942")
        self.assertIn("= 1.0 / ", hip)
        self.assertNotIn("__builtin_amdgcn_rcpf", hip)


class TestF64VectorArith(unittest.TestCase):
    def test_vector_binops_use_float_ops(self):
        for op_name, llvm_op in (
            ("vector_add", "fadd"),
            ("vector_sub", "fsub"),
            ("vector_mul", "fmul"),
        ):
            with self.subTest(op=op_name):
                b = IRBuilder(f"{op_name}_f64")
                out = b.param("out", PtrType(F64, "global"))
                idx = b.const_i32(0)
                v = b.global_load_vN(out, idx, F64, 2, align=16)
                r = getattr(b, op_name)(v, v)
                b.global_store_vN(out, idx, r, n=2, align=16)
                b.ret()
                ir = lower_kernel_to_llvm(b.kernel, arch="gfx942")
                self.assertIn(f"{r.name} = {llvm_op} <2 x double>", ir)


class TestDsReadTr16NameHint(unittest.TestCase):
    def test_tr16_result_name_avoids_trunc_collision(self):
        b = IRBuilder("tr16_name")
        buf = b.smem_alloc(BF16, [16, 32], name_hint="s")
        v = b.ds_read_tr16_b64(buf, b.const_i32(0), b.const_i32(0), dtype=BF16)
        # Hint is "dtr16", so the name can never collide with a trunc result
        # ("tr" + id): e.g. trunc id 16631 and tr16 id 631 both -> "tr16631".
        self.assertTrue(v.name.startswith("%dtr16"), v.name)
        self.assertFalse(v.name.startswith("%tr16"))


# ``tile.ds_read_tr_b8`` is LLVM's transposing read, not inline assembly. LLVM
# waits (``s_waitcnt lgkmcnt``) for a read it can see before the result's first
# use; a read hidden in inline assembly gets no wait, so a VALU could read the
# result registers before the LDS data lands.

_TR8_KEY = "ds.read.tr8.b64"
_TR8_DECLARATION = "declare <2 x i32> @llvm.amdgcn.ds.read.tr8.b64(ptr addrspace(3))"
# The read's address: the element of the [64 x 16] allocation it indexes.
_TR8_ADDRESS = re.compile(
    r"^  (%[\w.]+) = getelementptr inbounds \[64 x \[16 x i8\]\], "
    r"ptr addrspace\(3\) ",
    re.MULTILINE,
)
_TR8_CALL = re.compile(
    r"^  (%[\w.]+) = call <2 x i32> @llvm\.amdgcn\.ds\.read\.tr8\.b64\("
    r"ptr addrspace\(3\) (%[\w.]+)\)(.*)$",
    re.MULTILINE,
)
# The element types tile.ds_read_tr_b8 accepts, by name.
_TR8_ELEMENT_TYPES = {"i8": I8, "fp8e4m3": FP8E4M3, "bf8e5m2": BF8E5M2}
_VGPR_RANGE = re.compile(r"\bv\[(\d+):(\d+)\]")
_VGPR = re.compile(r"\bv(\d+)\b")


def _transposing_byte_read_kernel(element_type, *, lds_alias_scopes=False):
    """Each thread reads eight transposed bytes of a [64 x 16] LDS tile and
    stores them, so the read has a use. Returns the kernel and the read."""
    b = IRBuilder("transposing_byte_read")
    out = b.param("out", PtrType(element_type, "global"))
    thread = b.thread_id_x()
    rows = b.smem_alloc(element_type, [64, 16], name_hint="rows")
    read = b.ds_read_tr_b8(rows, thread, b.const_i32(0), dtype=element_type)
    b.global_store_vN(out, thread, read, n=8, align=8)
    b.ret()
    b.kernel.attrs["lds_alias_scopes"] = lds_alias_scopes
    return b.kernel, read


def _vgprs(operands: str) -> set[int]:
    """The VGPRs named in ``operands``, ranges included."""
    registers = set()
    for low, high in _VGPR_RANGE.findall(operands):
        registers.update(range(int(low), int(high) + 1))
    registers.update(int(v) for v in _VGPR.findall(_VGPR_RANGE.sub("", operands)))
    return registers


def _source_vgprs(instruction: str) -> set[int]:
    """The VGPRs a disassembled instruction reads: every operand of a store,
    every operand after the first (the destination) otherwise."""
    mnemonic, _, operands = instruction.partition(" ")
    if mnemonic.startswith(("global_store", "buffer_store", "ds_write")):
        return _vgprs(operands)
    return _vgprs(operands.partition(",")[2])


@pytest.mark.parametrize("lds_alias_scopes", [False, True])
@pytest.mark.parametrize("element_type", sorted(_TR8_ELEMENT_TYPES))
@pytest.mark.parametrize("flavor", LLVM_FLAVORS)
def test_ds_read_tr_b8_calls_the_llvm_intrinsic_at_the_element_address(
    flavor, element_type, lds_alias_scopes
):
    """For gfx950, every engine lowers the read to a call of
    llvm.amdgcn.ds.read.tr8.b64 at the address of the element its indices
    select, declares it and emits no inline assembly; the result reinterprets
    the call's <2 x i32> as its eight bytes, and the call carries the
    allocation's alias scopes only when the kernel asks for them."""
    kernel, read = _transposing_byte_read_kernel(
        _TR8_ELEMENT_TYPES[element_type], lds_alias_scopes=lds_alias_scopes
    )
    for engine in available_engines():
        ir = lower_with_engine(kernel, "gfx950", engine=engine, llvm_flavor=flavor)
        assert "ds_read_b64_tr_b8" not in ir
        assert " asm " not in ir
        assert _TR8_DECLARATION in ir
        address = _TR8_ADDRESS.search(ir)
        call = _TR8_CALL.search(ir)
        assert address is not None and call is not None, ir
        assert call.group(2) == address.group(1)
        assert f"  {read.name} = bitcast <2 x i32> {call.group(1)} to <8 x i8>" in ir
        assert (", !alias.scope !" in call.group(3)) == lds_alias_scopes


@pytest.mark.parametrize("flavor", LLVM_FLAVORS)
def test_ds_read_tr_b8_is_refused_for_gfx942_in_error_mode(flavor, monkeypatch):
    """gfx942 has no ds_read_b64_tr_b8: the committed arch-domain column
    measures the intrinsic arch_absent there, so with ROCKE_ARCH_DOMAIN=error
    the backend of every engine refuses the read with the lane's
    ArchDomainError and message. ROCKE_CPP_STRICT keeps the C++ backend from
    falling back to the Python lowerer."""
    table = arch_domain.load(flavor)
    assert table is not None, f"no arch-domain column for {flavor}"
    cell = table.lookup(_TR8_KEY, "gfx942")
    assert cell is not None and cell.status == arch_domain.STATUS_ARCH_ABSENT, cell
    message = arch_domain.message(
        _TR8_KEY, "gfx942", table.flavor, cell.status, cell.evidence
    )
    monkeypatch.setenv(arch_domain.MODE_ENV, arch_domain.MODE_ERROR)
    monkeypatch.setenv("ROCKE_CPP_STRICT", "1")
    kernel, _ = _transposing_byte_read_kernel(I8)
    for engine in available_engines():
        monkeypatch.setenv("ROCKE_BACKEND", engine)
        with pytest.raises(ArchDomainError) as refused:
            lower_kernel_to_llvm(kernel, arch="gfx942", llvm_flavor=flavor)
        assert refused.value.args[0] == message, engine


def test_ds_read_tr_b8_result_is_waited_for_before_its_first_use():
    """Compiled for gfx950 at the arbiter's LLVM, an ``s_waitcnt lgkmcnt(0)``
    comes between the read and the first instruction that reads its result.
    The kernel adds the read's two words before any other wait, so that wait
    is the read's own: the inline-assembly read had none."""
    flavor = require_arbiter_llvm_flavor()
    b = IRBuilder("transposing_byte_read_sum")
    out = b.param("out", PtrType(I32, "global"))
    thread = b.thread_id_x()
    rows = b.smem_alloc(I8, [64, 16], name_hint="rows")
    words = b.bitcast(
        b.ds_read_tr_b8(rows, thread, b.const_i32(0), dtype=I8), VectorType(I32, 2)
    )
    total = b.add(b.vec_extract(words, 0), b.vec_extract(words, 1))
    b.global_store(out, thread, total)
    b.ret()
    texts = {
        lower_with_engine(b.kernel, "gfx950", engine=engine, llvm_flavor=flavor)
        for engine in available_engines()
    }
    (ir,) = texts
    instructions = [
        line.split("//")[0].strip() for line in target_instructions(ir, "gfx950")
    ]
    (read_at,) = [
        i
        for i, text in enumerate(instructions)
        if text.startswith("ds_read_b64_tr_b8 ")
    ]
    result = _vgprs(instructions[read_at].partition(" ")[2].partition(",")[0])
    use_at = next(
        i
        for i in range(read_at + 1, len(instructions))
        if result & _source_vgprs(instructions[i])
    )
    between = instructions[read_at + 1 : use_at]
    assert any(
        text.startswith("s_waitcnt") and "lgkmcnt(0)" in text for text in between
    ), "\n".join(instructions[read_at : use_at + 1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
