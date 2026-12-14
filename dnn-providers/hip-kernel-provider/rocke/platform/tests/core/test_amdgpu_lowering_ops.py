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

No GPU: pure text lowering (``lower_kernel_to_hip`` / ``lower_kernel_to_llvm``)
and IRBuilder-level checks.

Run:  PYTHONPATH=python python3 tests/core/test_amdgpu_lowering_ops.py
"""

from __future__ import annotations

import re
import unittest
from typing import ClassVar

from rocke.core.ir import BF16, F16, F64, I32, IRBuilder, PtrType
from rocke.core.lower_hip import lower_kernel_to_hip
from rocke.core.lower_llvm import lower_kernel_to_llvm
from rocke.tests.engines import assert_engine_rejects, available_engines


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
    """f64 ops lower in double; those without an f64 form fail explicitly."""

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

    # Each op's exact rejection message: (HIP lowerer, LLVM lowerer). The
    # single-instruction approximations have no f64 form.
    _REJECTIONS: ClassVar[dict[str, tuple[str, str]]] = {
        "rcp_fast": (
            "math.rcp_fast does not support f64",
            "math.rcp_fast currently supports f32",
        ),
    }

    # Ops that compute in f64: (a declaration the LLVM module must carry, the
    # HIP double-precision spelling).
    _F64_LOWERED: ClassVar[dict[str, tuple[str, str]]] = {
        "exp2": ("declare double @llvm.ldexp.f64.i32(double, i32)", "= exp2("),
        "log2": ("declare { double, i32 } @llvm.frexp.f64.i32(double)", "= log2("),
        "sqrt": ("declare double @llvm.sqrt.f64(double)", "= sqrt("),
        "rsqrt": ("declare double @llvm.sqrt.f64(double)", "= 1.0 / sqrt("),
        "fma": ("declare double @llvm.fma.f64(double, double, double)", "= fma("),
        "fmax3": ("declare double @llvm.maxnum.f64(double, double)", "= fmax("),
        "fmin3": ("declare double @llvm.minnum.f64(double, double)", "= fmin("),
        "vector_fma": (
            "declare <2 x double> @llvm.fma.v2f64(<2 x double>, <2 x double>, <2 x double>)",
            "] = fma(",
        ),
    }

    def test_f64_ops_lower_in_double(self):
        for op_name, (decl, hip_form) in self._F64_LOWERED.items():
            with self.subTest(op=op_name):
                kernel = self._kernel(op_name)
                ll = lower_kernel_to_llvm(kernel, arch="gfx942")
                self.assertIn(decl, ll)
                self.assertNotIn(" float ", ll.split("define")[1])
                hip = lower_kernel_to_hip(kernel, arch="gfx942")
                self.assertIn(hip_form, hip)
                self.assertNotIn("(float)", hip)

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
