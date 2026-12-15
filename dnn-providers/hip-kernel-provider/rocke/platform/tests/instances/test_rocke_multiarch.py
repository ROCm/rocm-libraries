# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Unit tests for rocke multi-arch support (Phase F gates).

Covers the polymorphic-core foundation (ArchTarget + MMA catalog + ISA backend),
the GEMM family policy, the gfx950 byte-identical guarantee, the hybrid-layout
back-compat shim, and the architectural isolation rules from
``dsl_docs/architecture/multi_arch_data_layout.md`` ("Review Rules").

Run:  PYTHONPATH=python python3 tests/instances/test_rocke_multiarch.py
These tests need no GPU.
"""

from __future__ import annotations

import os
import pathlib
import unittest
from unittest import mock

from rocke.core.arch import (
    ArchTarget,
    known_arches,
    listed_arch_for,
    normalize_dtype,
    validate_arch,
)
from rocke.core.isa import (
    BACKEND_REGISTRY,
    Gfx9MfmaBackend,
    Gfx11RdnaBackend,
    Gfx950Backend,
    backend_for,
)

_ROCKE_ROOT = pathlib.Path(__file__).resolve().parents[2] / "python" / "rocke"


class TestArchTarget(unittest.TestCase):
    def test_known_arches(self):
        # CDNA MFMA (gfx908 CDNA1, gfx90a CDNA2, gfx942/gfx950 CDNA3/4) + RDNA
        # WMMA/wave32 (gfx11-generic and each of its members, gfx12-generic and
        # each of its members) + gfx1250-class CDNA/GFX12 WMMA.
        self.assertEqual(
            set(known_arches()),
            {
                "gfx908",
                "gfx90a",
                "gfx942",
                "gfx950",
                "gfx1100",
                "gfx1101",
                "gfx1102",
                "gfx1103",
                "gfx1150",
                "gfx1151",
                "gfx1152",
                "gfx1153",
                "gfx1154",
                "gfx1200",
                "gfx1201",
                "gfx1250",
                "gfx11-generic",
                "gfx12-generic",
            },
        )

    def test_gfx908_facts(self):
        # gfx908 is wave64 MFMA like gfx90a, but its VGPR and AGPR files are
        # separate 256-entry files per lane where gfx90a has one unified
        # 512-entry file; kernels size their register budget from these limits.
        t = ArchTarget.from_gfx("gfx908")
        self.assertEqual(t.family, "cdna")
        self.assertEqual(t.wave_size, 64)
        self.assertEqual(t.lds_capacity_bytes, 65536)
        self.assertEqual(t.vmcnt_bits, 6)
        self.assertEqual(t.limits.vgprs, 256)
        self.assertEqual(t.limits.agprs, 256)
        self.assertEqual(t.limits.sgprs, 102)
        self.assertEqual(ArchTarget.from_gfx("gfx90a").limits.vgprs, 512)
        self.assertEqual(
            sorted(op.op_id for op in t.mma.ops),
            [
                "mfma_f32_16x16x16_f16",
                "mfma_f32_16x16x4_f32",
                "mfma_f32_16x16x8_bf16",
                "mfma_f32_32x32x2_f32",
                "mfma_f32_32x32x4_bf16",
                "mfma_f32_32x32x8_f16",
                "mfma_f32_4x4x4_f16",
                "mfma_i32_16x16x16_i8",
                "mfma_i32_32x32x8_i8",
            ],
        )
        self.assertIsInstance(backend_for("gfx908"), Gfx9MfmaBackend)

    def test_gfx1250_facts(self):
        t = ArchTarget.from_gfx("gfx1250")
        self.assertEqual(t.wave_size, 32)
        self.assertEqual(t.family, "cdna")
        self.assertEqual(t.target_family, "gfx12_cdna")
        self.assertEqual(t.isa_triple, "amdgcn-amd-amdhsa--gfx1250")
        # WMMA catalog (no MFMA): primary fp16/bf16 atom is 16x16x32 (K=32),
        # distinct from gfx1201's 16x16x16.
        self.assertEqual(
            t.mma.enumerate(a_dtype="fp16", b_dtype="fp16", c_dtype="fp32"), []
        )
        wmma = t.mma.enumerate(
            family="wmma", a_dtype="fp16", b_dtype="fp16", c_dtype="fp32"
        )
        self.assertEqual([o.shape for o in wmma], [(16, 16, 32)])
        # The 8-bit atoms double K to 64, and all four operand pairings exist --
        # a mixed fp8/bf8 GEMM is a catalog lookup, not a special case. Pinning
        # all four keeps a dtype-pair typo in the catalog from resolving to the
        # homogeneous atom and reinterpreting one operand's exponent width.
        # Every pairing also has a K=128 instruction (the dedicated fp8 / bf8
        # forms), so each carries two shapes.
        for a_dtype, b_dtype, shapes in (
            ("fp8", "fp8", [(16, 16, 64), (16, 16, 128)]),
            ("bf8", "bf8", [(16, 16, 64), (16, 16, 128)]),
            ("fp8", "bf8", [(16, 16, 64), (16, 16, 128)]),
            ("bf8", "fp8", [(16, 16, 64), (16, 16, 128)]),
        ):
            with self.subTest(a=a_dtype, b=b_dtype):
                ops = t.mma.enumerate(
                    family="wmma", a_dtype=a_dtype, b_dtype=b_dtype, c_dtype="fp32"
                )
                self.assertEqual([o.shape for o in ops], shapes)
        # supports_dtype_combo defaults to family="mma", which gfx1250 has none
        # of -- so the fp8 combo reads False here and True one line down. A
        # caller that omits the family on a WMMA-only arch gets "unsupported"
        # for an atom the catalog carries.
        self.assertFalse(t.supports_dtype_combo("fp8", "fp8", "fp32"))
        self.assertTrue(t.supports_dtype_combo("fp8", "fp8", "fp32", family="wmma"))
        # The capacity is the one knob a tile-size search consults without ever
        # naming it: understate it and legal tiles are silently rejected,
        # overstate it and the rejection moves to the compiler. Neither shows up
        # as a wrong answer, so pin the number.
        self.assertEqual(t.lds_capacity_bytes, 327680)
        from rocke.core.isa import backend_for
        from rocke.core.isa.backend import Gfx1250Backend

        self.assertIsInstance(backend_for("gfx1250"), Gfx1250Backend)

    def test_gfx1151_rdna_facts(self):
        t = ArchTarget.from_gfx("gfx1151")
        self.assertEqual(t.wave_size, 32)
        self.assertEqual(t.family, "rdna")
        # WMMA catalog, not MFMA: no 'mma'-family atoms, has 'wmma' 16x16x16.
        self.assertEqual(
            t.mma.enumerate(a_dtype="fp16", b_dtype="fp16", c_dtype="fp32"), []
        )
        wmma = t.mma.enumerate(
            family="wmma", a_dtype="fp16", b_dtype="fp16", c_dtype="fp32"
        )
        self.assertEqual([o.shape for o in wmma], [(16, 16, 16)])
        from rocke.core.isa import backend_for, Gfx11RdnaBackend

        self.assertIsInstance(backend_for("gfx1151"), Gfx11RdnaBackend)

    def test_unknown_arch_raises(self):
        with self.assertRaises(KeyError):
            ArchTarget.from_gfx("gfx999")

    def test_facts(self):
        t942 = ArchTarget.from_gfx("gfx942")
        t950 = ArchTarget.from_gfx("gfx950")
        self.assertEqual(t942.isa_triple, "amdgcn-amd-amdhsa--gfx942")
        self.assertEqual(t942.wave_size, 64)
        self.assertEqual(t942.lds_capacity_bytes, 65536)
        self.assertEqual(t950.lds_capacity_bytes, 163840)
        self.assertFalse(t942.memory.has_ds_read_tr)
        self.assertTrue(t950.memory.has_ds_read_tr)

    def test_vmcnt_field_width(self):
        # Pins the s_waitcnt VMCNT field width of each target whose width was
        # measured with the assembler (how: "_comment_vmcnt_bits" in
        # arch_specs.json). case_vmcnt_bits in future_intrinsic_lowering.cpp
        # checks the C++ engine's copy against the same table.
        measured = {
            "gfx90a": 6,
            "gfx942": 6,
            "gfx950": 6,
            "gfx1151": 6,
            "gfx11-generic": 6,
        }
        for gfx, bits in measured.items():
            with self.subTest(gfx=gfx):
                self.assertEqual(ArchTarget.from_gfx(gfx).vmcnt_bits, bits)

    def test_predicates(self):
        t942 = ArchTarget.from_gfx("gfx942")
        self.assertTrue(t942.fits_lds(65536))
        self.assertFalse(t942.fits_lds(65537))
        self.assertTrue(t942.supports_dtype_combo("fp16", "fp16", "fp32"))
        # gfx942 (CDNA3) ships fp8/bf8 MFMA, so the fp8 dtype combo IS
        # supported on it. The dense fp4 combo is gfx950-only: its f8f6f4 MFMA
        # reads fp4 x fp4, so use it for the negative case. gfx950 also lists
        # fp4 in its scaled family; gfx942 has neither.
        self.assertTrue(t942.supports_dtype_combo("fp8", "fp8", "fp32"))
        self.assertFalse(t942.supports_dtype_combo("fp4", "fp4", "fp32"))
        self.assertFalse(
            t942.supports_dtype_combo("fp4", "fp4", "fp32", family="mfma_scaled")
        )
        t950 = ArchTarget.from_gfx("gfx950")
        self.assertTrue(t950.supports_dtype_combo("fp4", "fp4", "fp32"))
        self.assertTrue(
            t950.supports_dtype_combo("fp4", "fp4", "fp32", family="mfma_scaled")
        )
        self.assertEqual(t942.max_threads_per_block, 1024)

    def test_dtype_normalization(self):
        self.assertEqual(normalize_dtype("f16"), "fp16")
        self.assertEqual(normalize_dtype("half"), "fp16")
        self.assertEqual(normalize_dtype("bf16"), "bf16")
        self.assertEqual(normalize_dtype("f32"), "fp32")

    def test_validate_arch_none(self):
        """`validate_arch` should raise ValueError when arch is None."""
        with self.assertRaises(ValueError) as ctx:
            validate_arch(None)
        self.assertIn("Could not detect", str(ctx.exception))
        self.assertIn("Pass in an explicit", str(ctx.exception))

    def test_validate_arch_unknown(self):
        """`validate_arch` should raise ValueError for unknown arch."""
        with self.assertRaises(ValueError) as ctx:
            validate_arch("gfx9999")
        self.assertIn("Unknown GPU architecture", str(ctx.exception))
        self.assertIn("Known architectures include", str(ctx.exception))

    def test_validate_arch_valid(self):
        """`validate_arch` should not raise for known arches."""
        for arch in known_arches():
            # Should not raise
            validate_arch(arch)


class TestMmaCatalog(unittest.TestCase):
    def test_f16_atom_divergence(self):
        f = lambda gfx: sorted(  # noqa: E731
            op.shape
            for op in ArchTarget.from_gfx(gfx).mma.enumerate(
                a_dtype="fp16", b_dtype="fp16", c_dtype="fp32"
            )
        )
        # gfx942 narrow CDNA3 atoms only; gfx950 adds the wide CDNA4 atoms. Both
        # list the batched 4x4x4 atom (16 independent 4 x 4 blocks).
        self.assertEqual(f("gfx942"), [(4, 4, 4), (16, 16, 16), (32, 32, 8)])
        self.assertEqual(
            f("gfx950"),
            [(4, 4, 4), (16, 16, 16), (16, 16, 32), (32, 32, 8), (32, 32, 16)],
        )

    def test_wide_atom_absent_on_gfx942(self):
        t = ArchTarget.from_gfx("gfx942")
        self.assertFalse(
            t.mma.has_shape(
                a_dtype="fp16", b_dtype="fp16", c_dtype="fp32", m=16, n=16, k=32
            )
        )
        self.assertTrue(
            ArchTarget.from_gfx("gfx950").mma.has_shape(
                a_dtype="fp16", b_dtype="fp16", c_dtype="fp32", m=16, n=16, k=32
            )
        )

    def test_select_largest_k(self):
        op942 = ArchTarget.from_gfx("gfx942").mma.select_largest_k(
            a_dtype="fp16", b_dtype="fp16", c_dtype="fp32", m=16, n=16
        )
        op950 = ArchTarget.from_gfx("gfx950").mma.select_largest_k(
            a_dtype="fp16", b_dtype="fp16", c_dtype="fp32", m=16, n=16
        )
        self.assertEqual(op942.k, 16)  # gfx942 max is 16x16x16
        self.assertEqual(op950.k, 32)  # gfx950 has the wide 16x16x32
        self.assertEqual(op950.op_id, "mfma_f32_16x16x32_f16")

    def test_select_returns_none_for_unsupported(self):
        t = ArchTarget.from_gfx("gfx942")
        # fp8 IS on gfx942 now (16x16x32 / 32x32x16); fp4/MX is the
        # genuinely gfx950-only family, so it must select to None on gfx942.
        self.assertIsNone(
            t.mma.select_largest_k(
                a_dtype="fp4", b_dtype="fp4", c_dtype="fp32", m=16, n=16
            )
        )
        # ...and resolve to the fp8 hero atom on gfx942 (it's shipped).
        op_fp8 = t.mma.select_largest_k(
            a_dtype="fp8", b_dtype="fp8", c_dtype="fp32", m=16, n=16
        )
        self.assertIsNotNone(op_fp8)
        self.assertEqual(op_fp8.op_id, "mfma_f32_16x16x32_fp8")


class TestISABackend(unittest.TestCase):
    def test_backend_selection(self):
        self.assertIsInstance(backend_for("gfx942"), Gfx9MfmaBackend)
        self.assertIsInstance(backend_for("gfx950"), Gfx950Backend)

    def test_unknown_backend_raises(self):
        with self.assertRaises(KeyError) as ctx:
            backend_for("gfx999")
        # The C++ engine's rocke_backend_for reports the same text
        # (tests/core/isa_backend_targets.cpp).
        self.assertEqual(
            ctx.exception.args[0],
            f"no ISA backend registered for 'gfx999'; known: {list(known_arches())}",
        )

    def test_every_known_target_gets_a_backend_under_its_own_name(self):
        """A target whose row takes its facts from a generic target has no
        registry row: it gets its generic's backend class, built on its own
        ArchTarget, so lowering keeps the target's name."""
        self.assertNotIn("gfx1100", BACKEND_REGISTRY)
        self.assertIsInstance(backend_for("gfx1100"), Gfx11RdnaBackend)
        for arch in known_arches():
            with self.subTest(arch=arch):
                backend = backend_for(arch)
                self.assertEqual(backend.arch.gfx, arch)
                entry = listed_arch_for(arch, BACKEND_REGISTRY)
                self.assertIs(type(backend), BACKEND_REGISTRY[entry])

    def test_preamble_and_waitcnt_shared_for_cdna(self):
        from rocke.core.lower_llvm import LLVM_FLAVOR_LLVM22

        b942, b950 = backend_for("gfx942"), backend_for("gfx950")
        # datalayout/triple/waitcnt are hardware-verified identical across these
        # CDNA targets today (see multi_arch_data_layout.md "ISA Backend").
        # datalayout is LLVM-keyed (not gfx-keyed), so compare under the same flavor.
        self.assertEqual(
            b942.module_preamble(LLVM_FLAVOR_LLVM22),
            b950.module_preamble(LLVM_FLAVOR_LLVM22),
        )
        self.assertIn("target datalayout", b942.module_preamble(LLVM_FLAVOR_LLVM22))
        self.assertIn("amdgcn-amd-amdhsa", b942.triple)
        self.assertEqual(b942.encode_waitcnt(0, -1, 0), b950.encode_waitcnt(0, -1, 0))


class TestGfx950ByteIdentical(unittest.TestCase):
    def _kernel(self):
        from rocke.instances.common.gemm_universal import (
            UniversalGemmSpec,
            TileSpec,
            TraitSpec,
            DataSpec,
            build_universal_gemm,
        )

        spec = UniversalGemmSpec(
            name="byteid",
            tile=TileSpec(
                tile_m=128,
                tile_n=128,
                tile_k=32,
                warp_m=2,
                warp_n=2,
                warp_k=1,
                warp_tile_m=16,
                warp_tile_n=16,
                warp_tile_k=16,
            ),
            trait=TraitSpec(
                pipeline="compv4", scheduler="intrawave", epilogue="cshuffle"
            ),
            data=DataSpec(dtype_a="fp16", dtype_b="fp16", dtype_c="fp16"),
        )
        return build_universal_gemm(spec)

    def test_omitting_the_target_raises(self):
        """A caller that does not name a target gets an error, not a guess.

        Both engines are covered: the default was removed from both, and a
        fallback returning on only one side is exactly the drift the
        byte-identity invariant exists to catch.
        """
        from rocke.core.lower_llvm import lower_kernel_to_llvm

        k = self._kernel()
        for backend in ("python", "cpp"):
            with (
                self.subTest(backend=backend),
                mock.patch.dict(os.environ, {"ROCKE_BACKEND": backend}),
            ):
                with self.assertRaises((TypeError, ValueError)):
                    lower_kernel_to_llvm(k)
                with self.assertRaises((TypeError, ValueError)):
                    lower_kernel_to_llvm(k, arch=None)

    def test_the_same_target_lowers_deterministically(self):
        """Two lowerings of one kernel at one target are byte-identical.

        The control for the test above: it shows the kernel lowers at all, so
        a raise there is the missing target and not a broken fixture.
        """
        from rocke.core.lower_llvm import lower_kernel_to_llvm

        k = self._kernel()
        self.assertEqual(
            lower_kernel_to_llvm(k, arch="gfx950"),
            lower_kernel_to_llvm(k, arch="gfx950"),
        )

    def test_arch_param_default_is_cdna_byte_identical(self):
        # The new ``arch`` parameter on build_universal_gemm must default to the
        # CDNA behaviour: building with arch="gfx950" (and the gfx942-legal
        # 16x16x16 atom for gfx942) must produce byte-identical LLVM to the
        # historical no-arg build, across the (pipeline, epilogue) matrix.
        from rocke.core.lower_llvm import lower_kernel_to_llvm
        from rocke.instances.common.gemm_universal import (
            UniversalGemmSpec,
            TileSpec,
            TraitSpec,
            DataSpec,
            build_universal_gemm,
        )

        for pl in ("mem", "compv3", "compv4"):
            for ep in ("default", "cshuffle"):
                spec = UniversalGemmSpec(
                    name="archid",
                    tile=TileSpec(
                        tile_m=128,
                        tile_n=128,
                        tile_k=32,
                        warp_m=2,
                        warp_n=2,
                        warp_k=1,
                        warp_tile_m=16,
                        warp_tile_n=16,
                        warp_tile_k=16,
                    ),
                    trait=TraitSpec(pipeline=pl, scheduler="intrawave", epilogue=ep),
                    data=DataSpec(dtype_a="fp16", dtype_b="fp16", dtype_c="fp16"),
                )
                legacy = lower_kernel_to_llvm(build_universal_gemm(spec), arch="gfx950")
                explicit = lower_kernel_to_llvm(
                    build_universal_gemm(spec, arch="gfx950"), arch="gfx950"
                )
                self.assertEqual(legacy, explicit, f"{pl}/{ep} drifted on gfx950")

    def test_emit_sched_hints_arch_resolution(self):
        # emit_sched_hints=None (default) is arch-resolved: gfx950 OMITS the
        # compv4 sched_group_barrier/sched_barrier schedule (the measured +2%
        # uplift; see optimization/utilities/skills/empirical-case-studies.md
        # Case Study 7) while gfx942 keeps the historical emission. Explicit
        # True/False overrides the arch default on either arch.
        from rocke.core.lower_llvm import lower_kernel_to_llvm
        from rocke.instances.common.gemm_universal import (
            UniversalGemmSpec,
            TileSpec,
            TraitSpec,
            DataSpec,
            build_universal_gemm,
        )

        def n_hints(arch, hints):
            spec = UniversalGemmSpec(
                name="sched",
                tile=TileSpec(
                    tile_m=128,
                    tile_n=128,
                    tile_k=32,
                    warp_m=2,
                    warp_n=2,
                    warp_k=1,
                    warp_tile_m=16,
                    warp_tile_n=16,
                    warp_tile_k=16,
                ),
                trait=TraitSpec(
                    pipeline="compv4",
                    scheduler="intrawave",
                    epilogue="default",
                    emit_sched_hints=hints,
                ),
                data=DataSpec(dtype_a="fp16", dtype_b="fp16", dtype_c="fp16"),
            )
            ir = lower_kernel_to_llvm(build_universal_gemm(spec, arch=arch), arch=arch)
            return ir.count("sched.group.barrier") + ir.count("sched.barrier")

        # gfx950 default takes the uplift (no schedule hints emitted).
        self.assertEqual(n_hints("gfx950", None), 0)
        # gfx942 default preserves the historical compv4 schedule.
        self.assertGreater(n_hints("gfx942", None), 0)
        # Explicit override forces the choice regardless of the arch default.
        self.assertGreater(n_hints("gfx950", True), 0)
        self.assertEqual(n_hints("gfx950", False), 0)
        self.assertEqual(n_hints("gfx942", False), 0)


class TestUnifiedGfx1151Gemm(unittest.TestCase):
    """The MMA-contract unification: the SAME GEMM body emits WMMA on gfx1151."""

    def _spec(self, pipeline="mem", epilogue="default"):
        from rocke.instances.common.gemm_universal import (
            UniversalGemmSpec,
            TileSpec,
            TraitSpec,
            DataSpec,
        )

        return UniversalGemmSpec(
            name="ugemm1151",
            tile=TileSpec(
                tile_m=32,
                tile_n=32,
                tile_k=16,
                warp_m=2,
                warp_n=2,
                warp_k=1,
                warp_tile_m=16,
                warp_tile_n=16,
                warp_tile_k=16,
            ),
            trait=TraitSpec(
                pipeline=pipeline,
                scheduler="intrawave",
                epilogue=epilogue,
                pad_m=True,
                pad_n=True,
                pad_k=True,
            ),
            data=DataSpec(dtype_a="fp16", dtype_b="fp16", dtype_c="fp16"),
            wave_size=32,
        )

    def test_unified_body_emits_wmma(self):
        # build_universal_gemm(spec, arch="gfx1151") must produce a wave32 WMMA
        # kernel (the same builder that emits MFMA on CDNA).
        from rocke.core.lower_llvm import lower_kernel_to_llvm
        from rocke.instances.common.gemm_universal import build_universal_gemm

        ir = lower_kernel_to_llvm(
            build_universal_gemm(self._spec(), arch="gfx1151"), arch="gfx1151"
        )
        self.assertIn("wmma.f32.16x16x16.f16", ir)
        self.assertIn("<16 x half>", ir)  # WMMA operand fragment
        self.assertIn("<8 x float>", ir)  # WMMA accumulator fragment

    def test_unified_body_rejects_unsupported_wmma_configs(self):
        # The WMMA path is gated to mem + default + 16x16x16; richer configs
        # must reject cleanly (no silent wrong-ISA emission).
        from rocke.instances.common.gemm_universal import is_valid_spec

        ok, why = is_valid_spec(self._spec(pipeline="compv4"), arch="gfx1151")
        self.assertFalse(ok)
        self.assertIn("WMMA", why)
        ok, why = is_valid_spec(self._spec(epilogue="cshuffle"), arch="gfx1151")
        self.assertFalse(ok)
        self.assertIn("WMMA", why)

    def test_wave64_spec_rejected_on_gfx1151(self):
        # A wave64 spec must not build on the wave32 target.
        from rocke.instances.common.gemm_universal import (
            UniversalGemmSpec,
            TileSpec,
            TraitSpec,
            DataSpec,
            is_valid_spec,
        )

        spec = UniversalGemmSpec(
            name="w64",
            wave_size=64,
            tile=TileSpec(
                tile_m=32,
                tile_n=32,
                tile_k=16,
                warp_m=2,
                warp_n=2,
                warp_k=1,
                warp_tile_m=16,
                warp_tile_n=16,
                warp_tile_k=16,
            ),
            trait=TraitSpec(pipeline="mem", epilogue="default"),
            data=DataSpec(dtype_a="fp16", dtype_b="fp16", dtype_c="fp16"),
        )
        ok, why = is_valid_spec(spec, arch="gfx1151")
        self.assertFalse(ok)
        self.assertIn("wave_size", why)


class TestGemmPolicy(unittest.TestCase):
    def _spec(self, wtm, wtn, wtk, dt="fp16"):
        from rocke.instances.common.gemm_universal import (
            UniversalGemmSpec,
            TileSpec,
            TraitSpec,
            DataSpec,
        )

        return UniversalGemmSpec(
            name="p",
            tile=TileSpec(
                tile_m=4 * wtm,
                tile_n=4 * wtn,
                tile_k=max(32, wtk),
                warp_m=2,
                warp_n=2,
                warp_k=1,
                warp_tile_m=wtm,
                warp_tile_n=wtn,
                warp_tile_k=wtk,
            ),
            trait=TraitSpec(pipeline="mem", epilogue="default"),
            data=DataSpec(dtype_a=dt, dtype_b=dt, dtype_c=dt),
        )

    def test_arch_aware_validate(self):
        from rocke.instances.common.gemm_policy import GemmPipelinePolicy

        pol = GemmPipelinePolicy()
        t942, t950 = ArchTarget.from_gfx("gfx942"), ArchTarget.from_gfx("gfx950")
        # 16x16x16 legal on both; the wide 16x16x32 only on gfx950.
        self.assertTrue(pol.validate(t942, self._spec(16, 16, 16)).ok)
        self.assertTrue(pol.validate(t950, self._spec(16, 16, 16)).ok)
        self.assertFalse(pol.validate(t942, self._spec(16, 16, 32)).ok)
        self.assertTrue(pol.validate(t950, self._spec(16, 16, 32)).ok)

    def test_valid_warp_tiles_from_catalog(self):
        from rocke.instances.common.gemm_policy import GemmPipelinePolicy

        pol = GemmPipelinePolicy()
        self.assertEqual(
            pol.valid_warp_tiles(
                ArchTarget.from_gfx("gfx942"), ("fp16", "fp16", "fp32")
            ),
            [(4, 4, 4), (16, 16, 16), (32, 32, 8)],
        )


class TestHybridLayoutShim(unittest.TestCase):
    def test_canonical_layout_public_api(self):
        # The back-compat shims at the old flat paths have been removed; the
        # canonical hybrid-layout module is the single source of truth and the
        # public package API re-exports from it.
        from rocke.instances import build_universal_gemm as public_build
        from rocke.instances.common import gemm_universal as impl

        self.assertIs(public_build, impl.build_universal_gemm)
        # private helpers still live on the canonical module (sibling instances
        # depend on them)
        for name in ("_emit_mfma", "_choose_load_vec", "_storage_dtype"):
            self.assertTrue(hasattr(impl, name))
        # the old flat shim path must be gone
        import importlib

        with self.assertRaises(ModuleNotFoundError):
            importlib.import_module("rocke.instances.gemm_universal")


class TestDeviceArchAndFusionTargeting(unittest.TestCase):
    """The launch-path fix: device-arch detection + arch-aware fusion atoms."""

    def test_get_device_arch_importable(self):
        from rocke.runtime.hip_module import get_device_arch

        v = get_device_arch()
        self.assertTrue(v is None or (isinstance(v, str) and v.startswith("gfx")))

    def test_get_device_name_importable(self):
        from rocke.runtime.hip_module import get_device_name

        v = get_device_name()
        self.assertTrue(v is None or (isinstance(v, str) and len(v) > 0))

    def test_get_device_count_importable(self):
        from rocke.runtime.hip_module import get_device_count

        v = get_device_count()
        self.assertIsInstance(v, int)
        self.assertGreaterEqual(v, 0)

    def test_fusion_gemm_atoms_are_catalog_legal_per_arch(self):
        # The GemmEpilogueLowerer must pick warp-tile K from the target's MMA
        # catalog so it never emits a gfx950-only atom (e.g. 32x32x16 f16) on
        # gfx942. Drive candidates() with the device resolved to each arch and
        # assert every emitted spec validates on that arch.
        import unittest.mock as mock
        from rocke.helpers import (
            FusionOp,
            FusionTensor,
            GemmEpilogueLowerer,
            GreedyFusionScheduler,
            build_graph,
        )
        from rocke.instances.common.gemm_universal import is_valid_spec

        graph = build_graph(
            tensors=[
                FusionTensor("A", (256, 256), "fp16", is_input=True),
                FusionTensor("B", (256, 256), "fp16", is_input=True),
                FusionTensor("mm", (256, 256), "fp16", is_output=True),
            ],
            ops=[FusionOp("mm0", "matmul", ("A", "B"), ("mm",))],
            inputs=("A", "B"),
            outputs=("mm",),
        )
        region = GreedyFusionScheduler().schedule(graph).regions[0]
        low = GemmEpilogueLowerer()
        for gfx in ("gfx942", "gfx950"):
            with mock.patch(
                "rocke.runtime.hip_module.get_device_arch", return_value=gfx
            ):
                cfgs = low.candidates(graph, region)
            self.assertTrue(cfgs, f"no candidates for {gfx}")
            for c in cfgs:
                ok, why = is_valid_spec(c.spec, arch=gfx)
                self.assertTrue(ok, f"{gfx}: illegal spec emitted: {why}")
            # On gfx942 none may use the gfx950-only wide f16 atoms.
            if gfx == "gfx942":
                for c in cfgs:
                    self.assertNotIn(
                        (
                            c.spec.tile.warp_tile_m,
                            c.spec.tile.warp_tile_n,
                            c.spec.tile.warp_tile_k,
                        ),
                        {(16, 16, 32), (32, 32, 16)},
                    )


class TestDeviceQueryParsing(unittest.TestCase):
    """Read named HIP property fields without a GPU."""

    @staticmethod
    def _props(name: bytes, gcn_arch: bytes | None):
        from rocke.runtime._hip_device_properties import HipDevicePropR0600

        props = HipDevicePropR0600()
        props.name = name
        if gcn_arch is not None:
            props.gcnArchName = gcn_arch
        return props

    def test_arch_strips_feature_flags(self):
        import unittest.mock as mock
        from rocke.runtime import hip_module

        raw = self._props(b"Marketing Name", b"gfx000:sramecc+:xnack-")
        with mock.patch.object(hip_module, "_device_props", return_value=raw):
            self.assertEqual(hip_module.get_device_arch(0), "gfx000")

    def test_arch_keeps_letter_suffix(self):
        import unittest.mock as mock
        from rocke.runtime import hip_module

        raw = self._props(b"Marketing Name", b"gfx00a:sramecc+:xnack-")
        with mock.patch.object(hip_module, "_device_props", return_value=raw):
            self.assertEqual(hip_module.get_device_arch(0), "gfx00a")

    def test_name_read_from_name_field(self):
        import unittest.mock as mock
        from rocke.runtime import hip_module

        raw = self._props(b"Marketing Name", b"gfx000")
        with mock.patch.object(hip_module, "_device_props", return_value=raw):
            self.assertEqual(hip_module.get_device_name(0), "Marketing Name")

    def test_empty_target_yields_none_arch(self):
        import unittest.mock as mock
        from rocke.runtime import hip_module

        raw = self._props(b"Marketing Name", None)
        with mock.patch.object(hip_module, "_device_props", return_value=raw):
            self.assertIsNone(hip_module.get_device_arch(0))

    def test_missing_props_yields_none(self):
        import unittest.mock as mock
        from rocke.runtime import hip_module

        with mock.patch.object(hip_module, "_device_props", return_value=None):
            self.assertIsNone(hip_module.get_device_arch(0))
            self.assertIsNone(hip_module.get_device_name(0))


class TestArchitecturalIsolation(unittest.TestCase):
    """Review-rule gates from the design doc."""

    # Sources are UTF-8 whatever the host locale is: reading them with the
    # Windows default (cp1252) fails on the non-ASCII a few modules carry.
    def _read(self, rel):
        return (_ROCKE_ROOT / rel).read_text(encoding="utf-8")

    def test_core_arch_no_dispatcher_import(self):
        # Catch real imports of dispatcher, not the word in docstrings/comments.
        import re

        pat = re.compile(r"^\s*(from|import)\s+\S*dispatcher", re.MULTILINE)
        for p in (_ROCKE_ROOT / "core" / "arch").rglob("*.py"):
            self.assertIsNone(
                pat.search(p.read_text(encoding="utf-8")),
                f"{p} must not import from dispatcher/",
            )

    def test_core_arch_no_pipeline_vocabulary(self):
        # Pipeline/scheduler names are instance-side policy, never in core/arch.
        blob = "\n".join(
            p.read_text(encoding="utf-8")
            for p in (_ROCKE_ROOT / "core" / "arch").rglob("*.py")
        )
        for tok in ("compv4", "compv3", "intrawave", "interwave", "qr_ks_vs"):
            self.assertNotIn(tok, blob, f"pipeline token {tok!r} leaked into core/arch")

    def test_core_arch_no_llvm_intrinsic_text(self):
        blob = "\n".join(
            p.read_text(encoding="utf-8")
            for p in (_ROCKE_ROOT / "core" / "arch").rglob("*.py")
        )
        self.assertNotIn(
            "llvm.amdgcn", blob, "core/arch must not contain intrinsic text"
        )


class TestDatalayoutDriftGuard(unittest.TestCase):
    """Drift guard: assert rocke's hardcoded datalayout matches the toolchain.

    The LLVM IR datalayout is LLVM-version-keyed (not gfx-keyed): ROCm 7.2
    ships ``p8:128:128:128:48`` (llvm22), ROCm 7.13+ ships the same layout
    under llvm23, while 7.0/7.1 shipped ``p8:128:128`` (llvm20). The
    difference is auto-upgraded away when compiling textual IR through comgr,
    so a wrong-but-well-formed hardcoded string compiles fine — but relying
    on that parser leniency is fragile across ingestion paths.

    This test re-derives the ground truth from the project's own ``amdclang++``:
    it lowers a tiny kernel to HIP C++, runs ``amdclang++ --offload-arch=<arch>
    -S -emit-llvm --offload-device-only`` (the same toolchain that compiles
    real kernels), extracts the ``target datalayout`` line, and asserts
    rocke's flavor-keyed constant matches byte-for-byte.

    When ROCm bumps the canonical datalayout (or a new drift item appears),
    this fails with a clear "regenerate the constant" message on any dev/CI
    box with amdclang++, instead of silently leaning on comgr's override.

    Skipped cleanly when amdclang++ is absent (e.g., pure-Python test envs).
    """

    def _find_hip_compiler(self) -> bool:
        """Return whether amdclang++ is in PATH."""
        import shutil

        return shutil.which("amdclang++") is not None

    def _extract_datalayout_from_ir(self, ir_text: str) -> str:
        """Extract 'target datalayout = "..."' from LLVM IR text."""
        import re

        for line in ir_text.splitlines():
            m = re.match(r'^target datalayout = "([^"]+)"', line)
            if m:
                return m.group(1)
        raise ValueError("no target datalayout line found in IR")

    def test_datalayout_matches_hip_compiler_emitted_ir(self):
        """Assert rocke's hardcoded datalayout matches amdclang++'s emitted IR."""
        if not self._find_hip_compiler():
            self.skipTest("amdclang++ not in PATH")

        from rocke.core.ir import F32, KernelDef, Param, PtrType, Region
        from rocke.core.isa.backend import wired_arches
        from rocke.core.lower_llvm import (
            LLVM_FLAVOR_LLVM23,
            LLVM_FLAVOR_LLVM24,
            _datalayout_for_flavor,
            _emission_profile,
            _flavor_for_llvm,
        )
        from rocke.helpers.compile import emit_device_llvm_ir_via_hip

        # Build a minimal kernel (any wired arch works; datalayout is gfx-invariant).
        kernel = KernelDef(
            name="drift_guard",
            params=[Param("p", PtrType(F32, "global"))],
            body=Region([]),
            attrs={},
        )

        # This reference is amdclang++ on PATH, which may differ from loaded COMGR.
        # Query that executable rather than assigning /opt/rocm's package
        # metadata to an unrelated compiler selected by an environment module.
        import re
        import subprocess

        version = subprocess.run(
            ["amdclang++", "--version"], capture_output=True, text=True, timeout=30
        )
        match = re.search(r"clang version (\d+)", version.stdout + version.stderr)
        if version.returncode or not match:
            self.skipTest("cannot determine reference amdclang++'s LLVM version")
        detected_flavor = _flavor_for_llvm(int(match[1]))
        rocke_dl = _datalayout_for_flavor(detected_flavor)
        uses_llvm23_profile = _emission_profile(detected_flavor) is _emission_profile(
            LLVM_FLAVOR_LLVM23
        )
        # The address spaces LLVM gained in 5bf967cb132b; the llvm23 relation and
        # the older-build layouts below read it.
        expected_p10_p15 = (
            "-p10:32:32-p11:32:32-p12:32:32-p13:32:32-p14:32:32-p15:32:32"
        )

        if uses_llvm23_profile:
            # rocKE's llvm23 constant is the llvm22 one with TWO independent
            # additions -- the ELF symbol-mangling spec `m:e` after the leading
            # endianness field, and address spaces p10-p15 (upstream
            # 5bf967cb132b) after p9 -- and identical otherwise. Pin that exact
            # relationship (derived from the llvm22 constant, not a second copy)
            # so a stray edit to either constant is caught here, not only by the
            # toolchain diff below.
            #
            # p10-p15 is the half that bites: on a staging clang that no longer
            # overwrites the supplied module DataLayout, the short form fails
            # codegen and every attention kernel with it. Assert it explicitly so
            # a regression names the field rather than dumping two long strings.
            self.assertIn(
                "-p9:192:256:256:32" + expected_p10_p15 + "-i64:64",
                rocke_dl,
                "llvm23 datalayout must carry address spaces p10-p15 between p9 "
                "and i64; without them codegen rejects the module outright",
            )
            self.assertEqual(
                rocke_dl,
                _datalayout_for_flavor("llvm22")
                .replace("e-", "e-m:e-", 1)
                .replace("-i64:64", expected_p10_p15 + "-i64:64", 1),
                "llvm23 datalayout must be the llvm22 layout plus the m:e "
                "symbol-mangling spec and address spaces p10-p15",
            )

        # The layouts older compiler builds of the detected lane emit, each with
        # what sets it apart: build variation, not drift. An llvm23 or LLVM 24
        # build older than upstream 5bf967cb132b omits the p10-p15 block (the
        # ROCm 10.1 release's LLVM 24 build does). An LLVM 24 build older than
        # upstream b1d84248e1d8 ("[AMDGPU] Reserve address space 12") emits the
        # llvm23 layout, p12 included (the ROCm 10.2 release's build does).
        # Failing on either would push someone to "fix" the constant into an
        # older form, which a current build of the lane no longer emits.
        older_build_differences: dict[str, str] = {}
        no_p10_p15 = "omits the p10-p15 block (upstream 5bf967cb132b)"
        if uses_llvm23_profile:
            older_build_differences[rocke_dl.replace(expected_p10_p15, "", 1)] = (
                no_p10_p15
            )
        elif detected_flavor == LLVM_FLAVOR_LLVM24:
            llvm23_dl = _datalayout_for_flavor(LLVM_FLAVOR_LLVM23)
            older_build_differences[llvm23_dl] = (
                "still sizes p12 (upstream b1d84248e1d8 reserves address space 12)"
            )
            older_build_differences[llvm23_dl.replace(expected_p10_p15, "", 1)] = (
                no_p10_p15
            )
        # A form equal to rocKE's own layout is a match, never a variation.
        older_build_differences.pop(rocke_dl, None)

        # Test across all wired arches to confirm datalayout really is gfx-invariant
        # (the assumption the flavor split rests on). An arch that emits an older
        # build's form is collected rather than failed; the test is skipped as a
        # whole below only when every arch emitted the same older form.
        emitted_arches = []
        older_build_layouts = {}  # arch -> the older build's layout it emitted
        drifted_arches = []
        for arch in wired_arches():
            with self.subTest(arch=arch):
                try:
                    ir = emit_device_llvm_ir_via_hip(kernel, arch=arch, timeout_s=60)
                except Exception as e:
                    # amdclang++ on this box may not support every wired arch (e.g. a
                    # newer GFX12 target like gfx1250 on an older ROCm toolchain).
                    # That is a toolchain limitation, NOT a datalayout drift, so
                    # skip this arch rather than fail -- the other arches still
                    # prove the gfx-invariant datalayout the flavor split needs.
                    self.skipTest(
                        f"amdclang++ cannot target {arch} on this toolchain: {e}"
                    )
                emitted_arches.append(arch)
                toolchain_dl = self._extract_datalayout_from_ir(ir)
                if toolchain_dl in older_build_differences:
                    older_build_layouts[arch] = toolchain_dl
                    continue
                if toolchain_dl != rocke_dl:
                    drifted_arches.append(arch)
                self.assertEqual(
                    rocke_dl,
                    toolchain_dl,
                    f"Datalayout drift detected for {arch} under {detected_flavor}.\n"
                    f"  rocke constant: {rocke_dl}\n"
                    f"  amdclang++ emitted: {toolchain_dl}\n"
                    f"Regenerate _DATALAYOUT_{detected_flavor.upper()} in "
                    f"core/llvm_profile.py and its C++ twin in cpp/core/llvm_profile.cpp "
                    f"from:\n"
                    f'  echo "" | /opt/rocm/llvm/bin/clang -target amdgcn-amd-amdhsa '
                    f"-mcpu={arch} -emit-llvm -S - -o - | grep 'target datalayout'",
                )
        if older_build_layouts and not drifted_arches:
            forms = set(older_build_layouts.values())
            not_invariant = (
                f"an older build's datalayout form must be gfx-invariant too: "
                f"{older_build_layouts}"
            )
            self.assertEqual(list(older_build_layouts), emitted_arches, not_invariant)
            self.assertEqual(len(forms), 1, not_invariant)
            # The ONLY difference is the older build's form of the layout; every
            # other field matches. Compiler builds vary here -- a box can pair a
            # new-numbered ROCm with a clang that predates the upstream change --
            # so treat it as build variation, not drift.
            #
            # Note what this comparison does and does not show: it only says the
            # two strings differ by that field. It says nothing about whether
            # this build's backend enforces DataLayout compatibility against the
            # module we hand it, so do not read the skip as a proof that rocKE's
            # form is accepted here (see the rationale on _DATALAYOUT_LLVM23 and
            # _DATALAYOUT_LLVM24 in core/llvm_profile.py).
            self.skipTest(
                f"amdclang++ emits a datalayout that differs from rocKE's "
                f"{detected_flavor} constant only in that it "
                f"{older_build_differences[forms.pop()]}; treated as "
                f"compiler-build variation, not drift"
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
