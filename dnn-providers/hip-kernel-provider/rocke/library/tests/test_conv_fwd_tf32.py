# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Host-side gate for TF32 compute in the forward implicit-GEMM conv.

TF32 here means ``ConvDataSpec(dtype_a="fp32", dtype_b="fp32", mma_dtype="tf32")``:
fp32 storage everywhere, with each LDS fragment reinterpreted as ``vec<tf32xN>``
for the catalog's TF32 atom. On gfx942 that atom is native XF32. On gfx950 it is
emulated by three BF16 MFMAs.

No GPU is needed. Everything here is spec validation, the built kernel, and the
lowered LLVM IR. One comgr compile per atom checks the ISA. The numerical
counterpart is the ``fp32`` / ``tf32`` axis of ``test_conv_fwd_correctness.py``.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
from dataclasses import replace

from kernels.common._conv_implicit_gemm_common import ConvDataSpec, ConvProblem
from kernels.common.conv_implicit_gemm import (
    ImplicitGemmConvSpec,
    _build_implicit_gemm_conv_impl,
    build_implicit_gemm_conv,
    is_valid_spec,
)
from rocke.core.lower_llvm import lower_kernel_to_llvm
from rocke.tests.llc import find_llvm_tool

_TF32 = ConvDataSpec("fp32", "fp32", "fp32", mma_dtype="tf32")

# (arch, warp tile m=n, k, physical MFMA intrinsic, is emulated)
_ATOMS = (
    ("gfx950", 16, 32, "llvm.amdgcn.mfma.f32.16x16x32.bf16", True),
    ("gfx950", 32, 16, "llvm.amdgcn.mfma.f32.32x32x16.bf16", True),
    ("gfx942", 16, 8, "llvm.amdgcn.mfma.f32.16x16x8.xf32", False),
    ("gfx942", 32, 4, "llvm.amdgcn.mfma.f32.32x32x4.xf32", False),
)

_PROBLEMS = {
    "2d": ConvProblem(N=2, Hi=14, Wi=14, C=32, K=64, Y=3, X=3, pH=1, pW=1),
    "3d": ConvProblem(
        N=1, Hi=6, Wi=6, C=32, K=32, Y=3, X=3, pH=1, pW=1, Di=4, Z=3, sD=1, pD=1, dD=1
    ),
    "pointwise": ConvProblem(N=2, Hi=14, Wi=14, C=64, K=64, Y=1, X=1),
    "grouped": ConvProblem(N=2, Hi=8, Wi=8, C=64, K=64, Y=3, X=3, pH=1, pW=1, groups=2),
}

# Every MFMA K-loop: the plain scf.for body (mem/compv3/compv4), the split
# basic body, the hand-unrolled double buffer, and the async-DMA pipeline.
# ``basic`` + ``async_dma`` is not a legal pair for any dtype.
_PIPELINES = (
    ("mem", {}),
    ("compv3", {}),
    ("compv4", {}),
    ("basic", {}),
    ("mem", {"unroll_k": True}),
    ("compv4", {"unroll_k": True}),
    ("mem", {"async_dma": True}),
    ("compv3", {"async_dma": True}),
)
_EPILOGUES = ("default", "cshuffle")


def _spec(
    arch_m: int, k: int, *, problem="2d", pipeline="mem", epilogue="cshuffle", **kw
):
    p = _PROBLEMS[problem] if isinstance(problem, str) else problem
    base = dict(
        problem=p,
        name="tf32_gate",
        data=_TF32,
        tile_m=64,
        tile_n=64,
        tile_k=32,
        warp_m=2,
        warp_n=2,
        warp_tile_m=arch_m,
        warp_tile_n=arch_m,
        warp_tile_k=k,
        pipeline=pipeline,
        epilogue=epilogue,
        vector_size_c=1 if epilogue == "default" else None,
        groups=p.groups,
    )
    base.update(kw)
    return ImplicitGemmConvSpec(**base)


def _walk(region):
    for op in region.ops:
        yield op
        for sub in op.regions:
            yield from _walk(sub)


def _logical_mmas(kernel):
    return [op for op in _walk(kernel.body) if op.name == "tile.mma"]


def _tf32_bitcasts(kernel):
    return [
        op
        for op in _walk(kernel.body)
        if op.name == "arith.bitcast" and "tf32" in str(op.result.type)
    ]


class TestConvFwdTf32Build(unittest.TestCase):
    """Every pipeline x epilogue x problem builds and lowers on every TF32 atom."""

    def _check_one(self, arch, m, k, intrinsic, emulated, problem, pipe, extra, epi):
        spec = _spec(m, k, problem=problem, pipeline=pipe, epilogue=epi, **extra)
        ok, why = is_valid_spec(spec, arch)
        self.assertTrue(ok, why)
        kernel = build_implicit_gemm_conv(spec, arch=arch)
        ir = lower_kernel_to_llvm(kernel, arch=arch)

        mmas = _logical_mmas(kernel)
        self.assertTrue(mmas, "no tile.mma in the kernel")
        if emulated and not extra.get("async_dma"):
            self._check_presplit(kernel, ir, mmas, intrinsic)
            return
        for op in mmas:
            for operand in op.operands[:2]:
                self.assertIn("tf32", str(operand.type), "MMA operand is not TF32")

        # One reinterpretation per LDS fragment, shared by every (mi, ni) MMA
        # that reads it -- never one per MMA.
        casts = _tf32_bitcasts(kernel)
        cast_results = {id(op.result) for op in casts}
        used = {id(v) for op in mmas for v in op.operands[:2]}
        self.assertEqual(used, cast_results)
        self.assertEqual(len({id(op.operands[0]) for op in casts}), len(casts))

        calls = re.findall(r"call [^@\n]*@(llvm\.amdgcn\.mfma[\w.]*)\(", ir)
        self.assertTrue(calls)
        self.assertEqual(set(calls), {intrinsic}, "unexpected MFMA intrinsic")
        self.assertEqual(len(calls), (3 if emulated else 1) * len(mmas))
        if not emulated:
            self.assertNotIn("bfloat", ir)

        # LDS stays fp32: every operand load reads float, never bf16 or half,
        # and none claims more than the 16 bytes a ds_read_b128 needs.
        lds_loads = re.findall(
            r"load (?:volatile )?(<\d+ x [\w]+>|[\w]+), "
            r"ptr addrspace\(3\)[^\n]*align (\d+)",
            ir,
        )
        self.assertTrue(lds_loads)
        for ty, align in lds_loads:
            self.assertIn("float", ty, f"non-fp32 LDS load {ty}")
            self.assertLessEqual(int(align), 16, f"LDS load {ty} over-claims align")

    def _check_presplit(self, kernel, ir, mmas, intrinsic):
        """Pre-split TF32 tiles (gfx950 BF16x3, register-staged loads): the
        bf16 halves come out of LDS and each logical MMA is the three physical
        BF16 MMAs, so no TF32 operand and no reinterpretation is left."""
        for op in mmas:
            for operand in op.operands[:2]:
                self.assertIn("bf16", str(operand.type), "MMA operand is not bf16")
        self.assertEqual(len(mmas) % 3, 0)
        self.assertFalse(_tf32_bitcasts(kernel))
        calls = re.findall(r"call [^@\n]*@(llvm\.amdgcn\.mfma[\w.]*)\(", ir)
        self.assertEqual(set(calls), {intrinsic}, "unexpected MFMA intrinsic")
        self.assertEqual(len(calls), len(mmas))
        # Fragment reads are bf16 (the cshuffle epilogue still reads float),
        # none claiming more than a ds_read_b128's 16 bytes.
        lds_loads = re.findall(
            r"load (?:volatile )?(<\d+ x [\w]+>|[\w]+), "
            r"ptr addrspace\(3\)[^\n]*align (\d+)",
            ir,
        )
        self.assertTrue(any("bfloat" in ty for ty, _ in lds_loads))
        for ty, align in lds_loads:
            self.assertTrue("bfloat" in ty or "float" in ty, f"LDS load {ty}")
            self.assertLessEqual(int(align), 16, f"LDS load {ty} over-claims align")

    def test_matrix(self):
        n = 0
        for arch, m, k, intrinsic, emulated in _ATOMS:
            for problem in _PROBLEMS:
                for pipe, extra in _PIPELINES:
                    for epi in _EPILOGUES:
                        with self.subTest(
                            arch=arch,
                            atom=(m, m, k),
                            problem=problem,
                            pipeline=pipe,
                            extra=extra,
                            epilogue=epi,
                        ):
                            self._check_one(
                                arch,
                                m,
                                k,
                                intrinsic,
                                emulated,
                                problem,
                                pipe,
                                extra,
                                epi,
                            )
                            n += 1
        self.assertEqual(
            n, len(_ATOMS) * len(_PROBLEMS) * len(_PIPELINES) * len(_EPILOGUES)
        )

    def test_depthwise_group_merge(self):
        p = ConvProblem(N=2, Hi=14, Wi=14, C=64, K=64, Y=3, X=3, pH=1, pW=1, groups=64)
        for arch, m, k, intrinsic, emulated in _ATOMS:
            if m != 16:
                continue
            with self.subTest(arch=arch):
                self._check_one(
                    arch,
                    m,
                    k,
                    intrinsic,
                    emulated,
                    p,
                    "mem",
                    {"group_merge": 4},
                    "cshuffle",
                )

    def test_scheduling_hints_count_physical_instructions(self):
        # compv4 64x64x32 w2x2 on 16x16 atoms: 2x2 MMAs per K atom.
        # gfx950: 4 fragments x 2 ds_read_b128, 4 MMAs x 3 bf16 MFMAs.
        # gfx942: 4 fragments x 1 ds_read_b64,  4 native MFMAs.
        for arch, k, ds, mfma in (("gfx950", 32, 8, 12), ("gfx942", 8, 4, 4)):
            with self.subTest(arch=arch):
                spec = _spec(16, k, pipeline="compv4")
                ir = lower_kernel_to_llvm(
                    build_implicit_gemm_conv(spec, arch=arch), arch=arch
                )
                hints = re.findall(r"sched\.group\.barrier\(i32 (\d+), i32 (\d+)", ir)
                self.assertTrue(hints)
                self.assertEqual(set(hints), {("256", str(ds)), ("8", str(mfma))})


class TestConvFwdTf32Rejections(unittest.TestCase):
    def _rejected(self, spec, arch, needle):
        ok, why = is_valid_spec(spec, arch)
        self.assertFalse(ok, f"{arch} admitted a spec it must reject")
        self.assertIn(needle, why)
        with self.assertRaises(ValueError):
            lower_kernel_to_llvm(build_implicit_gemm_conv(spec, arch=arch), arch=arch)

    def test_tf32_needs_fp32_storage(self):
        data = ConvDataSpec("fp16", "fp16", "fp16", mma_dtype="tf32")
        spec = _spec(16, 32, data=data)
        self._rejected(spec, "gfx950", "fp32 A and B storage")
        with self.assertRaises(ValueError):
            spec.validate()

    def test_tf32_is_not_a_storage_dtype(self):
        # Every spelling rocke.core.dtypes resolves to tf32, any case.
        for spelling in ("tf32", "xf32", "TF32"):
            with self.subTest(spelling=spelling):
                spec = _spec(16, 32, data=ConvDataSpec(spelling, spelling, "fp32"))
                self._rejected(spec, "gfx950", "compute mode")

    def test_unknown_mma_dtype(self):
        data = ConvDataSpec("fp32", "fp32", "fp32", mma_dtype="bf16")
        spec = _spec(16, 32, data=data)
        self._rejected(spec, "gfx950", "mma_dtype")

    def test_non_tf32_atom_shapes(self):
        for arch, m, k in (
            ("gfx950", 16, 4),  # the fp32 atom
            ("gfx950", 16, 8),  # gfx942's TF32 atom
            ("gfx942", 16, 32),  # gfx950's emulated atom
            ("gfx942", 32, 16),
        ):
            with self.subTest(arch=arch, atom=(m, m, k)):
                self._rejected(_spec(m, k), arch, "not a TF32 atom")

    def test_arch_without_tf32(self):
        self._rejected(_spec(16, 8), "gfx90a", "has no TF32 MFMA atom")

    def test_wmma_targets(self):
        for arch in ("gfx1151", "gfx1201", "gfx1250"):
            with self.subTest(arch=arch):
                spec = _spec(16, 16, warp_m=1, warp_n=1, wave_size=32)
                self._rejected(spec, arch, "MFMA-only")

    def test_misaligning_lds_row_stride(self):
        # 8-wide fragment (gfx950): row stride must be a multiple of 4 floats.
        self._rejected(_spec(16, 32, lds_k_pad=2), "gfx950", "LDS row stride")
        self._rejected(_spec(32, 16, lds_k_pad=6), "gfx950", "LDS row stride")
        # 2-wide fragment (gfx942): a multiple of 2.
        self._rejected(_spec(16, 8, lds_k_pad=1), "gfx942", "LDS row stride")

    def test_aligned_lds_row_strides_build(self):
        for arch, m, k, pad in (
            ("gfx950", 16, 32, 4),
            ("gfx950", 16, 32, 0),
            ("gfx950", 32, 16, 16),
            ("gfx942", 16, 8, 2),
            ("gfx942", 32, 4, 0),
        ):
            with self.subTest(arch=arch, pad=pad):
                spec = _spec(m, k, lds_k_pad=pad)
                ok, why = is_valid_spec(spec, arch)
                self.assertTrue(ok, why)
                ir = lower_kernel_to_llvm(
                    build_implicit_gemm_conv(spec, arch=arch), arch=arch
                )
                aligns = re.findall(r"ptr addrspace\(3\)[^\n]*align (\d+)", ir)
                self.assertTrue(aligns)
                self.assertLessEqual(max(int(a) for a in aligns), 16)

    def test_a_operand_override(self):
        def _override(*_args):  # pragma: no cover - never reached
            raise AssertionError("override called for a rejected spec")

        with self.assertRaisesRegex(ValueError, "a_operand_override"):
            _build_implicit_gemm_conv_impl(
                _spec(16, 32), arch="gfx950", a_operand_override=_override
            )


class TestConvFwdTf32Name(unittest.TestCase):
    def test_default_name_unchanged(self):
        spec = _spec(16, 32, data=ConvDataSpec())
        self.assertEqual(
            spec.kernel_name(),
            "tf32_gate_N2H14W14C32_K64Y3X3_t64x64x32_w2x2_a16x16x32_mem_cshuffle",
        )
        fp32 = _spec(16, 4, data=ConvDataSpec("fp32", "fp32", "fp32"))
        self.assertFalse(fp32.kernel_name().endswith("tf32"))

    def test_tf32_name_is_tagged_last(self):
        tf32 = _spec(16, 32, unroll_k=True)
        plain = replace(tf32, data=ConvDataSpec("fp32", "fp32", "fp32"))
        self.assertEqual(tf32.kernel_name(), plain.kernel_name() + "_tf32")


class TestConvFwdTf32SpecDict(unittest.TestCase):
    """The dict the C++ engine builds from carries ``spec.data``'s dtypes.

    Host-only (no ``rocke_library_engine``), so it runs in CI where the
    engine tests skip: a dict that dropped them would make the engine build
    its fp16 default under the spec's name.
    """

    def test_tf32_dict_carries_storage_and_mma_dtype(self):
        from kernels.conv.engine_bridge import conv_implicit_gemm_spec_to_dict

        d = conv_implicit_gemm_spec_to_dict(_spec(16, 32))
        self.assertEqual(
            (d["dtype_a"], d["dtype_b"], d["dtype_d"]), ("fp32", "fp32", "fp32")
        )
        self.assertEqual(d["mma_dtype"], "tf32")

    def test_storage_dtypes_without_tf32(self):
        from kernels.conv.engine_bridge import conv_implicit_gemm_spec_to_dict

        for dt in ("fp32", "bf16"):
            with self.subTest(dtype=dt):
                d = conv_implicit_gemm_spec_to_dict(
                    _spec(16, 32, data=ConvDataSpec(dt, dt, dt))
                )
                self.assertEqual((d["dtype_a"], d["dtype_b"], d["dtype_d"]), (dt,) * 3)
                self.assertNotIn("mma_dtype", d)


# ---------------------------------------------------------------------------
# ISA: one comgr compile per atom
# ---------------------------------------------------------------------------


class TestConvFwdFp32KPack(unittest.TestCase):
    """The K-packed fp32 MFMA phase (``_fwd_f32_k_pack``): fp32 storage and
    compute on gfx950 read K_PACK K columns per lane in one wide LDS load and
    issue every atom; other arches, TF32 compute and 16-bit data are untouched.
    """

    _FP32 = ConvDataSpec("fp32", "fp32", "fp32")

    def _f32(self, m=16, k=4, **kw):
        return _spec(m, k, data=self._FP32, **kw)

    def test_degree(self):
        from kernels.common.conv_implicit_gemm import _fwd_f32_k_pack

        # 16x16x4: 8 atoms per 32-deep tile, 2 per 8-deep one, 1 per 4-deep one.
        self.assertEqual(_fwd_f32_k_pack(self._f32(), "gfx950"), 4)
        self.assertEqual(_fwd_f32_k_pack(self._f32(tile_k=8), "gfx950"), 2)
        self.assertEqual(_fwd_f32_k_pack(self._f32(tile_k=4), "gfx950"), 1)
        # 32x32x2: 16 atoms per 32-deep tile.
        self.assertEqual(_fwd_f32_k_pack(self._f32(32, 2), "gfx950"), 4)
        # A row stride that only keeps 8-byte reads aligned.
        self.assertEqual(_fwd_f32_k_pack(self._f32(lds_k_pad=2), "gfx950"), 2)
        # Other arches and TF32 compute keep one atom per step.
        self.assertEqual(_fwd_f32_k_pack(self._f32(), "gfx942"), 1)
        self.assertEqual(_fwd_f32_k_pack(_spec(16, 32), "gfx950"), 1)

    def _smem_load_widths(self, kernel):
        return sorted(
            {
                op.results[0].type.count
                for op in _walk(kernel.body)
                if op.name == "tile.smem_load_vN"
            }
        )

    def test_packed_phase_reads_wide_and_issues_every_atom(self):
        for m, k, pipeline in ((16, 4, "mem"), (32, 2, "compv4")):
            with self.subTest(atom=(m, k), pipeline=pipeline):
                # The direct epilogue, so every LDS read is a fragment read.
                spec = self._f32(m, k, pipeline=pipeline, epilogue="default")
                kernel = build_implicit_gemm_conv(spec, arch="gfx950")
                # Every atom of every K tile is still issued, in the plain
                # K loop and in the W-axis halo loop built next to it.
                from kernels.common.conv_implicit_gemm import fwd_whalo_applies

                phases = 2 if fwd_whalo_applies(spec, "gfx950") else 1
                self.assertEqual(
                    len(_logical_mmas(kernel)),
                    phases
                    * spec.mfmas_per_warp_m
                    * spec.mfmas_per_warp_n
                    * spec.k_atoms_per_tile_k,
                )
                # One ds_read_b128 per fragment: four K columns per lane.
                self.assertEqual(self._smem_load_widths(kernel), [4])

    def test_plain_phase_elsewhere(self):
        spec = self._f32(epilogue="default")
        kernel = build_implicit_gemm_conv(spec, arch="gfx942")
        self.assertEqual(self._smem_load_widths(kernel), [1])


class TestConvFwdTf32Presplit(unittest.TestCase):
    """Pre-split TF32 tiles (``_tf32_presplit_applies``) on gfx950."""

    def test_clamps_equal_the_lowering_cap(self):
        # The BF16x3 lowering caps a rounded bf16 pattern p at sign(p) | 0x7f7f
        # when p is past it; the pre-split store clamps the widened word p << 16
        # unsigned at 0xff7f0000, then signed at 0x7f7f0000. Every pattern.
        from kernels.common._conv_implicit_gemm_common import (
            _PRESPLIT_NEG_CAP,
            _PRESPLIT_POS_CAP,
        )

        neg_cap = _PRESPLIT_NEG_CAP & 0xFFFFFFFF
        for p in range(1 << 16):
            cap = (p & 0x8000) | 0x7F7F
            want = min(p, cap)
            word = min(p << 16, neg_cap)
            signed = word - (1 << 32) if word >= 1 << 31 else word
            got = min(signed, _PRESPLIT_POS_CAP) & 0xFFFFFFFF
            self.assertEqual(got & 0xFFFF, 0)
            self.assertEqual(got >> 16, want, hex(p))

    def test_layout(self):
        from kernels.common._conv_implicit_gemm_common import _tf32_presplit_layout

        # 32-wide atoms: the longest row of 4 (mod 8) dwords within the fp32
        # row that holds both halves; small right after it.
        self.assertEqual(_tf32_presplit_layout(32, 32, 40), (72, 40))
        self.assertEqual(_tf32_presplit_layout(32, 16, 24), (40, 24))
        self.assertEqual(_tf32_presplit_layout(32, 64, 72), (136, 72))
        # 16-wide atoms keep the fp32 row, small at the fp32 stride.
        self.assertEqual(_tf32_presplit_layout(16, 32, 40), (80, 40))
        for atom, tk, stride in ((32, 32, 40), (32, 16, 24), (16, 64, 72)):
            row, small = _tf32_presplit_layout(atom, tk, stride)
            self.assertLessEqual(row, 2 * stride)  # within the fp32 bytes
            self.assertGreaterEqual(small, tk)
            self.assertLessEqual(small + tk, row)
            self.assertEqual(small % 8, 0)  # 16-byte aligned halves
            self.assertEqual(row % 8, 0)

    def test_applies(self):
        def pre(spec):
            k = build_implicit_gemm_conv(spec, arch="gfx950")
            return any("bf16" in str(op.operands[0].type) for op in _logical_mmas(k))

        self.assertTrue(pre(_spec(16, 32)))
        self.assertTrue(pre(_spec(32, 16, pipeline="compv4", unroll_k=True)))
        # Async DMA writes LDS without a register stop.
        self.assertFalse(pre(_spec(32, 16, async_dma=True)))
        # A row stride of 36 would misalign the small half's 16-byte reads.
        self.assertFalse(pre(_spec(16, 32, lds_k_pad=4)))


class TestConvFwdTf32GlobalPresplit(unittest.TestCase):
    """``tf32_global_presplit_a`` / ``_b``: operands read as pre-split images
    (``conv_tf32_presplit``) on gfx950; GPU bit-exactness is in
    ``test_conv_fwd_correctness.TestConvFwdTf32GlobalPresplitBitExact``."""

    @staticmethod
    def _splits(kernel):
        # One packed round per lane pair of every split; the unpack has none.
        return sum(
            1 for op in _walk(kernel.body) if op.name.startswith("vector.trunc_f32_to")
        )

    def test_name_tags_each_operand_before_tf32(self):
        name = _spec(16, 32, tf32_global_presplit_b=True).kernel_name()
        self.assertTrue(name.endswith("_gpsb_tf32"), name)
        self.assertNotIn("gpsa", name)
        name = _spec(
            16, 32, tf32_global_presplit_a=True, tf32_global_presplit_b=True
        ).kernel_name()
        self.assertTrue(name.endswith("_gpsa_gpsb_tf32"), name)
        self.assertNotIn("gps", _spec(16, 32).kernel_name())

    def test_operands_drop_their_split(self):
        base = self._splits(build_implicit_gemm_conv(_spec(16, 32), arch="gfx950"))
        self.assertGreater(base, 0)
        both = _spec(16, 32, tf32_global_presplit_a=True, tf32_global_presplit_b=True)
        self.assertEqual(self._splits(build_implicit_gemm_conv(both, arch="gfx950")), 0)
        for flag in ("tf32_global_presplit_a", "tf32_global_presplit_b"):
            one = build_implicit_gemm_conv(_spec(16, 32, **{flag: True}), arch="gfx950")
            self.assertLess(0, self._splits(one))
            self.assertLess(self._splits(one), base)

    def test_groups_are_the_loader_widths(self):
        from kernels.common.conv_implicit_gemm import tf32_global_presplit_groups

        spec = _spec(16, 32, vector_size_a=2, vector_size_b=4)
        self.assertEqual(tf32_global_presplit_groups(spec), (None, None))
        self.assertEqual(
            tf32_global_presplit_groups(
                _spec(
                    16,
                    32,
                    vector_size_a=2,
                    vector_size_b=4,
                    tf32_global_presplit_a=True,
                    tf32_global_presplit_b=True,
                )
            ),
            (2, 4),
        )

    def test_aot_twins(self):
        from rocke.core.arch import ArchTarget

        from kernels.conv import aot_jobs as aj
        from kernels.conv.kernel_identity import KernelIdentity

        target = ArchTarget.from_gfx("gfx950")
        atom = target.mma.select_largest_k(
            family="mma", a_dtype="tf32", b_dtype="tf32", c_dtype="fp32", m=32, n=32
        )
        geo = [(64, 128, 32, 2, 2, 32, "compv3", "cshuffle", atom)]
        jobs = list(aj._fwd_jobs("gfx950", "tf32", 64, "mma", target, geometries=geo))
        gps = {j.identity for j in jobs if j.identity.tf32_global_presplit_b}
        want = {
            replace(j.identity, tf32_global_presplit_b=True)
            for j in jobs
            if not j.identity.tf32_global_presplit_b
            and not j.identity.async_dma
            and j.identity.vector_size_a == 4
            and not j.identity.split_k_cluster
            and j.identity.group_merge == 1
        }
        # A filter pre-split twin next to every 16-byte register-staged kernel
        # and variant, split-K too; no input pre-split twin.
        self.assertEqual(gps, want)
        self.assertTrue(any(i.split_k > 1 for i in gps))
        self.assertFalse(any(j.identity.tf32_global_presplit_a for j in jobs))
        for job in [j for j in jobs if j.identity in gps][:4]:
            self.assertIn("-gpsb-", job.identity.label())
            self.assertEqual(
                KernelIdentity.from_label(job.identity.label()), job.identity
            )
            self.assertEqual(aj.job_for_identity(job.identity), job)
        # fp32 compute has no twins.
        f32_atom = target.mma.select_largest_k(
            family="mma", a_dtype="fp32", b_dtype="fp32", c_dtype="fp32", m=32, n=32
        )
        f32_geo = [(64, 128, 32, 2, 2, 32, "compv3", "cshuffle", f32_atom)]
        f32 = list(
            aj._fwd_jobs("gfx950", "fp32", 64, "mma", target, geometries=f32_geo)
        )
        self.assertFalse(any(j.identity.tf32_global_presplit_b for j in f32))

    def test_aot_twins_wide_default(self):
        from rocke.core.arch import ArchTarget

        from kernels.conv import aot_jobs as aj
        from kernels.conv.kernel_identity import KernelIdentity

        target = ArchTarget.from_gfx("gfx950")
        atom = target.mma.select_largest_k(
            family="mma", a_dtype="tf32", b_dtype="tf32", c_dtype="fp32", m=32, n=32
        )
        geo = [(256, 256, 32, 4, 4, 32, "mem", "default", atom)]
        jobs = list(aj._fwd_jobs("gfx950", "tf32", 64, "mma", target, geometries=geo))
        base = [
            j.identity
            for j in jobs
            if not j.identity.tf32_global_presplit_b
            and not j.identity.prefetch_global_regs
            and not j.identity.async_dma
            and j.identity.vector_size_a == 4
        ]
        self.assertTrue(any(i.unroll_k for i in base))
        self.assertTrue(any(not i.unroll_k for i in base))
        pgr = (
            {"prefetch_global_regs": True},
            {"prefetch_global_regs": True, "uniform_k_decode": True},
        )
        want = {
            replace(i, tf32_global_presplit_b=True, **extra)
            for i in base
            for extra in (pgr if i.unroll_k else ({},) + pgr)
        }
        # The 256 x 256 tiles have no cshuffle form: their default-epilogue
        # kernels get the filter pre-split twins of the plain loop and of the
        # register-prefetch loops (with and without the uniform reduction
        # decode), and no other variant.
        variants = {
            j.identity
            for j in jobs
            if j.identity not in set(base)
            and not j.identity.async_dma
            and not j.identity.is_pointwise
            and j.identity.vector_size_a == 4
        }
        self.assertEqual(variants, want)
        for job in [j for j in jobs if j.identity in want][:6]:
            self.assertIn("-gpsb-", job.identity.label())
            self.assertEqual(
                KernelIdentity.from_label(job.identity.label()), job.identity
            )
            self.assertEqual(aj.job_for_identity(job.identity), job)
        # A narrower default-epilogue tile keeps no twins.
        narrow = [(128, 128, 32, 2, 2, 32, "mem", "default", atom)]
        jobs = list(
            aj._fwd_jobs("gfx950", "tf32", 64, "mma", target, geometries=narrow)
        )
        self.assertFalse(any(j.identity.tf32_global_presplit_b for j in jobs))

    def test_rejections(self):
        for kw, needle in (
            ({"data": ConvDataSpec("fp32", "fp32", "fp32"), "warp_tile_k": 4}, "TF32"),
            ({"async_dma": True}, "async_dma"),
            ({"lds_k_pad": 4}, "pre-split LDS tiles"),
        ):
            with self.subTest(knob=sorted(kw)):
                spec = replace(_spec(16, 32), tf32_global_presplit_b=True, **kw)
                ok, why = is_valid_spec(spec, "gfx950")
                self.assertFalse(ok)
                self.assertIn(needle, why)
                with self.assertRaisesRegex(ValueError, needle):
                    build_implicit_gemm_conv(spec, arch="gfx950")


class TestConvFwdNontemporalStore(unittest.TestCase):
    """``nontemporal_store``: streaming fp32 output stores in the cshuffle
    epilogue, and the variants the AOT grid builds."""

    def test_stores_carry_the_streaming_policy(self):
        for tf32 in (False, True):
            with self.subTest(tf32=tf32):
                spec = (
                    _spec(32, 16)
                    if tf32
                    else _spec(16, 4, data=ConvDataSpec("fp32", "fp32", "fp32"))
                )
                plain = lower_kernel_to_llvm(
                    build_implicit_gemm_conv(spec, arch="gfx950"), arch="gfx950"
                )
                nts = lower_kernel_to_llvm(
                    build_implicit_gemm_conv(
                        replace(spec, nontemporal_store=True), arch="gfx950"
                    ),
                    arch="gfx950",
                )
                pat = r"call void @llvm\.amdgcn\.raw\.ptr\.buffer\.store\.v\d+i32\(.*, i32 (\d+)\)"
                self.assertEqual(set(re.findall(pat, plain)), {"0"})
                self.assertEqual(set(re.findall(pat, nts)), {"2"})

    def test_needs_cshuffle_with_fp32_output(self):
        ok, why = is_valid_spec(
            _spec(32, 16, epilogue="default", nontemporal_store=True), "gfx950"
        )
        self.assertFalse(ok)
        self.assertIn("nontemporal_store", why)
        self.assertEqual(
            _spec(32, 16, nontemporal_store=True).kernel_name().count("nts"), 1
        )

    def test_aot_variants(self):
        from rocke.core.arch import ArchTarget

        from kernels.conv import aot_jobs as aj
        from kernels.conv.kernel_identity import KernelIdentity

        target = ArchTarget.from_gfx("gfx950")
        atom = target.mma.select_largest_k(
            family="mma", a_dtype="tf32", b_dtype="tf32", c_dtype="fp32", m=32, n=32
        )
        geo = [(64, 128, 32, 2, 2, 32, "compv3", "cshuffle", atom)]
        jobs = list(aj._fwd_jobs("gfx950", "tf32", 64, "mma", target, geometries=geo))
        nts = [j.identity for j in jobs if j.identity.nontemporal_store]
        self.assertTrue(nts)
        for ident in nts:
            self.assertEqual(ident.vector_size_c, 4)
            self.assertEqual(ident.split_k, 1)
            self.assertFalse(ident.async_dma)
            self.assertIn("-nts-", ident.label())
            self.assertEqual(KernelIdentity.from_label(ident.label()), ident)
            aj.job_for_identity(ident)


class TestConvFwdUniformKDecode(unittest.TestCase):
    """``uniform_k_decode``: the per-tile (y, x, c0) decode on the uniform
    tile offset, its validation and launch rule, and the AOT variants."""

    def test_loads_take_no_per_lane_division(self):
        # The plain addressing divides each lane's k by cpg and X (two
        # magic multiplies per operand); the uniform decode divides the
        # tile offset once, with no lane term in it.
        for kw in ({}, {"prefetch_global_regs": True}):
            with self.subTest(**kw):
                spec = _spec(32, 16, **kw)
                plain = lower_kernel_to_llvm(
                    build_implicit_gemm_conv(spec, arch="gfx950"), arch="gfx950"
                )
                ukd_spec = replace(spec, uniform_k_decode=True)
                ukd = lower_kernel_to_llvm(
                    build_implicit_gemm_conv(ukd_spec, arch="gfx950"), arch="gfx950"
                )
                self.assertNotEqual(plain, ukd)
                self.assertEqual(ukd_spec.kernel_name().count("ukd"), 1)
                self.assertNotIn("ukd", spec.kernel_name())

    def test_rejections(self):
        from kernels.common.conv_implicit_gemm import is_valid_spec_for_problem

        ok, why = is_valid_spec(
            _spec(32, 16, problem="pointwise", uniform_k_decode=True), "gfx950"
        )
        self.assertFalse(ok)
        self.assertIn("pointwise", why)
        for problem in ("3d", "grouped"):
            with self.subTest(problem=problem):
                spec = _spec(32, 16, problem=problem, uniform_k_decode=True)
                self.assertTrue(is_valid_spec(spec, "gfx950")[0])
        # A K tile must lie inside one filter tap: cpg % tile_k == 0.
        spec = _spec(32, 16, uniform_k_decode=True)
        self.assertTrue(is_valid_spec_for_problem(spec, spec.problem, "gfx950")[0])
        odd = ConvProblem(N=2, Hi=14, Wi=14, C=48, K=64, Y=3, X=3, pH=1, pW=1)
        ok, why = is_valid_spec_for_problem(spec, odd, "gfx950")
        self.assertFalse(ok)
        self.assertIn("cpg % tile_k", why)

    def test_aot_variants_and_launch_rule(self):
        from rocke.core.arch import ArchTarget

        from kernels.conv import aot_jobs as aj
        from kernels.conv.kernel_identity import (
            KernelIdentity,
            identity_supports_problem,
        )

        target = ArchTarget.from_gfx("gfx950")
        atom = target.mma.select_largest_k(
            family="mma", a_dtype="tf32", b_dtype="tf32", c_dtype="fp32", m=32, n=32
        )
        geo = [(64, 128, 32, 2, 2, 32, "compv3", "cshuffle", atom)]
        jobs = list(aj._fwd_jobs("gfx950", "tf32", 64, "mma", target, geometries=geo))
        ukd = [j for j in jobs if j.identity.uniform_k_decode]
        plain = {
            replace(j.identity, uniform_k_decode=True)
            for j in jobs
            if not j.identity.uniform_k_decode
            and not j.identity.async_dma
            and not j.identity.is_pointwise
            and j.identity.vector_size_a == 4
            and j.identity.prefetch_global_regs
        }
        # One twin next to every 16-byte register-prefetch kernel, split-K too.
        self.assertEqual({j.identity for j in ukd}, plain)
        self.assertTrue(any(j.identity.split_k > 1 for j in ukd))
        good = ConvProblem(N=2, Hi=14, Wi=14, C=64, K=128, Y=3, X=3, pH=1, pW=1)
        bad = replace(good, C=48)
        for job in ukd[:4]:
            ident = job.identity
            self.assertIn("-ukd-", ident.label())
            self.assertEqual(KernelIdentity.from_label(ident.label()), ident)
            self.assertEqual(aj.job_for_identity(ident), job)
            flavor = ident.llvm_flavor
            self.assertTrue(identity_supports_problem(ident, good, flavor)[0])
            ok, why = identity_supports_problem(ident, bad, flavor)
            self.assertFalse(ok)
            self.assertIn("uniform_k_decode", why)
            # The 3-D copy keeps the decode, with a depth axis.
            lifted = aj._lift_3d(job, "gfx950")
            self.assertTrue(lifted.identity.is_3d and lifted.identity.uniform_k_decode)


class TestConvFwdTf32OverlappedPrefetch(unittest.TestCase):
    """The overlapped register-prefetch K loop (``prefetch_global_regs`` with
    ``unroll_k``): validity and the AOT grid variant."""

    def test_valid_without_split_k(self):
        spec = _spec(
            32, 16, pipeline="compv4", unroll_k=True, prefetch_global_regs=True
        )
        self.assertTrue(is_valid_spec(spec, "gfx950")[0])
        ok, why = is_valid_spec(replace(spec, split_k=2), "gfx950")
        self.assertFalse(ok)
        self.assertIn("unroll_k under split-K", why)

    def test_aot_variant_on_wide_tiles_only(self):
        from rocke.core.arch import ArchTarget

        from kernels.conv import aot_jobs as aj
        from kernels.conv.kernel_identity import KernelIdentity

        target = ArchTarget.from_gfx("gfx950")
        atom = target.mma.select_largest_k(
            family="mma", a_dtype="tf32", b_dtype="tf32", c_dtype="fp32", m=32, n=32
        )
        for tile, want in (((128, 256, 32, 2, 8), True), ((128, 128, 32, 2, 4), False)):
            geo = [(*tile, 32, "compv4", "cshuffle", atom)]
            jobs = list(
                aj._fwd_jobs("gfx950", "tf32", 64, "mma", target, geometries=geo)
            )
            ov = [
                j.identity
                for j in jobs
                if j.identity.prefetch_global_regs and j.identity.unroll_k
            ]
            self.assertEqual(bool(ov), want, tile)
            for ident in ov:
                self.assertEqual(ident.vector_size_a, 4)
                self.assertIn("-unroll-pgr", ident.label())
                self.assertEqual(KernelIdentity.from_label(ident.label()), ident)
                aj.job_for_identity(ident)
        self.assertFalse(aj._fwd_pgr_unroll("fp32", (128, 256, 32)))


def _compile(ir: str, arch: str) -> bytes:
    """comgr code object; skips only when comgr cannot target ``arch``."""
    try:
        from rocke.runtime import comgr
    except ImportError as exc:  # pragma: no cover - environment-dependent
        raise unittest.SkipTest(f"comgr unavailable: {exc}") from exc
    isa = f"amdgcn-amd-amdhsa--{arch}"
    try:
        isas = comgr.supported_isas()
    except comgr.ComgrError as exc:  # pragma: no cover - environment-dependent
        raise unittest.SkipTest(f"comgr unavailable: {exc}") from exc
    if isa not in isas:  # pragma: no cover - environment-dependent
        raise unittest.SkipTest(f"the loaded comgr cannot target {arch}")
    hsaco, _ = comgr.build_hsaco_from_llvm_ir(ir, isa=isa)
    return hsaco


def _disassemble(hsaco: bytes):
    """``(mnemonics, notes)``; skips when llvm-objdump is missing."""
    from rocke.analysis.isa import _extract_mnemonic, _instruction_lines

    objdump = find_llvm_tool("llvm-objdump")
    if objdump is None:
        raise unittest.SkipTest("llvm-objdump not found; cannot inspect the ISA")
    readelf = find_llvm_tool("llvm-readelf")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "kernel.hsaco"
        path.write_bytes(hsaco)
        dis = subprocess.run(
            [objdump, "-d", str(path)], capture_output=True, text=True, check=True
        ).stdout
        notes = (
            subprocess.run(
                [readelf, "--notes", str(path)],
                capture_output=True,
                text=True,
                check=False,
            ).stdout
            if readelf
            else ""
        )
    return [_extract_mnemonic(line) for line in _instruction_lines(dis)], notes


class TestConvFwdTf32Isa(unittest.TestCase):
    """The TF32 kernels compile to the instructions the design rests on."""

    def test_one_config_per_atom(self):
        for arch, m, k, _intrinsic, emulated in _ATOMS:
            with self.subTest(arch=arch, atom=(m, m, k)):
                spec = _spec(m, k, pipeline="compv4")
                kernel = build_implicit_gemm_conv(spec, arch=arch)
                n_mma = len(_logical_mmas(kernel))
                hsaco = _compile(lower_kernel_to_llvm(kernel, arch=arch), arch)
                self.assertTrue(hsaco)
                seen, notes = _disassemble(hsaco)
                mfmas = [s for s in seen if s.startswith("v_mfma")]
                if emulated:
                    phys = f"v_mfma_f32_{m}x{m}x{k}_bf16"
                    self.assertEqual(set(mfmas), {phys})
                    # Pre-split tiles already carry the three physical BF16
                    # MMAs per logical one in the IR; the emulated lowering
                    # expands each TF32 MMA into three.
                    presplit = any(
                        "bf16" in str(op.operands[0].type)
                        for op in _logical_mmas(kernel)
                    )
                    self.assertEqual(len(mfmas), (1 if presplit else 3) * n_mma)
                    self.assertIn("v_cvt_pk_bf16_f32", seen)
                    # 8-wide fragments: 128-bit reads (two per fp32 fragment,
                    # one per bf16 half of a pre-split one).
                    self.assertIn("ds_read_b128", seen)
                else:
                    self.assertEqual(set(mfmas), {f"v_mfma_f32_{m}x{m}x{k}_xf32"})
                    self.assertEqual(len(mfmas), n_mma)
                    self.assertNotIn("v_cvt_pk_bf16_f32", seen)
                scratch = re.search(r"\.private_segment_fixed_size:\s+(\d+)", notes)
                if scratch:
                    self.assertEqual(int(scratch.group(1)), 0, "TF32 kernel spills")


@unittest.skipIf(
    importlib.util.find_spec("rocke_library_engine") is None,
    "rocke_library_engine extension not importable",
)
class TestConvFwdTf32CrossEngine(unittest.TestCase):
    """The C++ conv builder builds TF32 specs too: every TF32 atom, pipeline,
    epilogue and problem of the build matrix lowers to the same ``.ll``
    through ``lower_conv_implicit_gemm`` with ``backend="python"`` and
    ``backend="cpp"`` (named on each call, so the lane the suite runs in does
    not matter), and the C++ kernel issues the TF32 atom, not a 16-bit one."""

    def test_python_and_cpp_builders_agree(self):
        from kernels.conv.engine_bridge import lower_conv_implicit_gemm
        from rocke.core import backend as bk

        n = 0
        for arch, m, k, intrinsic, _emulated in _ATOMS:
            for problem in _PROBLEMS:
                for pipe, extra in _PIPELINES:
                    for epi in _EPILOGUES:
                        spec = _spec(
                            m, k, problem=problem, pipeline=pipe, epilogue=epi, **extra
                        )
                        if not is_valid_spec(spec, arch)[0]:
                            continue
                        with self.subTest(
                            arch=arch, m=m, problem=problem, pipe=pipe, epi=epi, **extra
                        ):
                            py = lower_conv_implicit_gemm(
                                spec, arch=arch, backend="python"
                            )
                            cpp = lower_conv_implicit_gemm(
                                spec, arch=arch, backend="cpp"
                            )
                            self.assertEqual(
                                (py.backend, cpp.backend),
                                (bk.BACKEND_PYTHON, bk.BACKEND_CPP),
                            )
                            calls = set(
                                re.findall(
                                    r"call [^@\n]*@(llvm\.amdgcn\.mfma[\w.]*)\(",
                                    cpp.llvm_text,
                                )
                            )
                            self.assertEqual(calls, {intrinsic})
                            self.assertEqual(cpp.llvm_text, py.llvm_text)
                            n += 1
        self.assertGreater(n, 0)


if __name__ == "__main__":
    unittest.main()
