# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Host-side gate for the RDNA3 (gfx11) implicit-GEMM wgrad and dgrad paths.

No GPU and no comgr: the arch flag, the spec gates on the gfx11 targets, the
lowered IR of the gfx11-only pieces, and the gfx11-generic AOT grid rows. The
numerical checks are the GPU classes of ``test_conv_wgrad_correctness.py`` /
``test_conv_dgrad_correctness.py`` on a gfx11 device and
``--run-from-cache --verify`` of the cached kernels.
"""

from __future__ import annotations

import re
import unittest

_GFX11 = ("gfx11-generic", "gfx1100", "gfx1151")


def _wgrad(**kw):
    from kernels.common._conv_implicit_gemm_common import ConvDataSpec, ConvProblem
    from kernels.common.conv_implicit_gemm_wgrad import WgradConvSpec

    base = dict(
        problem=ConvProblem(N=2, Hi=14, Wi=14, C=64, K=64, Y=3, X=3, pH=1, pW=1),
        data=ConvDataSpec(dtype_a="fp16", dtype_b="fp16", dtype_d="fp16"),
        tile_m=128,
        tile_n=128,
        tile_k=32,
        warp_m=4,
        warp_n=2,
        warp_tile_m=16,
        warp_tile_n=16,
        warp_tile_k=16,
        wave_size=32,
        vector_size_a=4,
        vector_size_b=4,
        vector_size_c=1,
        reg_transpose=True,
    )
    base.update(kw)
    return WgradConvSpec(**base)


def _wgrad_ll(spec, arch="gfx11-generic"):
    from kernels.common.conv_implicit_gemm_wgrad import build_implicit_gemm_conv_wgrad
    from rocke.core.lower_llvm import _lower_kernel_to_llvm_python

    return _lower_kernel_to_llvm_python(
        build_implicit_gemm_conv_wgrad(spec, arch=arch), arch=arch
    )


class TestRdna3ArchFlag(unittest.TestCase):
    def test_scalar_f32_atomic_without_the_packed_forms(self):
        from rocke.core.arch import ArchTarget

        for arch in _GFX11 + ("gfx1101", "gfx1102"):
            mem = ArchTarget.from_gfx(arch).memory
            self.assertTrue(mem.has_global_f32_atomic_add, arch)
            self.assertFalse(mem.has_global_float_atomic_add, arch)
        # Every target with the packed forms has the scalar one too.
        for arch in ("gfx1201", "gfx1200", "gfx12-generic", "gfx1250"):
            mem = ArchTarget.from_gfx(arch).memory
            self.assertTrue(mem.has_global_f32_atomic_add, arch)
            self.assertTrue(mem.has_global_float_atomic_add, arch)
        # MFMA targets do not consult it.
        for arch in ("gfx942", "gfx950"):
            self.assertFalse(ArchTarget.from_gfx(arch).memory.has_global_f32_atomic_add)


class TestRdna3WgradGates(unittest.TestCase):
    def test_two_stage_only_split_k(self):
        from kernels.common.conv_implicit_gemm_wgrad import is_valid_wgrad_spec

        for arch in _GFX11:
            for regt in (False, True):
                ts = _wgrad(reg_transpose=regt, split_k=2, two_stage=True)
                self.assertEqual(is_valid_wgrad_spec(ts, arch), (True, "ok"), arch)
                ok, why = is_valid_wgrad_spec(
                    _wgrad(reg_transpose=regt, split_k=2), arch
                )
                self.assertFalse(ok)
                self.assertIn("has_global_float_atomic_add", why)
        # The paired-lane atomic needs the packed atomic split-K.
        ok, _ = is_valid_wgrad_spec(
            _wgrad(split_k=2, wmma_atomic_pair=True), "gfx11-generic"
        )
        self.assertFalse(ok)

    def test_regt_knobs_valid(self):
        from kernels.common.conv_implicit_gemm_wgrad import is_valid_wgrad_spec

        for arch in _GFX11:
            for kw in (
                dict(),
                dict(regt_addr_step=True),
                dict(regt_prefetch=3),
                dict(regt_prefetch=3, regt_addr_step=True),
                dict(regt_prefetch=3, split_k=2, two_stage=True),
            ):
                with self.subTest(arch=arch, **kw):
                    self.assertEqual(
                        is_valid_wgrad_spec(_wgrad(**kw), arch), (True, "ok")
                    )

    def test_two_stage_lowers_scalar_f32_atomics_only(self):
        ll = _wgrad_ll(_wgrad(split_k=2, two_stage=True))
        self.assertIn("atomicrmw fadd", ll)
        self.assertNotRegex(ll, r"atomicrmw fadd ptr addrspace\(1\) [^,]*, <2 x ")
        self.assertNotIn("global.atomic.fadd.v2", ll)

    def test_rtp3_takes_the_gfx11_barrier(self):
        # The two in-loop barriers of mode 3 are the gfx11 LDS-only asm.
        three = _wgrad_ll(_wgrad(regt_prefetch=3))
        plain = _wgrad_ll(_wgrad())
        self.assertEqual(
            len(re.findall(r"s_waitcnt lgkmcnt\(0\)\\0As_barrier", three)), 2
        )
        self.assertNotIn("s_barrier_signal", three)
        self.assertNotIn("asm sideeffect", plain)
        self.assertIn("llvm.amdgcn.sched.barrier", three)


class TestRdna3WgradGrid(unittest.TestCase):
    ARCH = "gfx11-generic"

    def _jobs(self, geos=None, dtype="fp16"):
        from kernels.conv.aot_jobs import (
            CACHE_WGRAD_SPLIT_KS,
            _geometry_list,
            _wgrad_jobs,
        )
        from rocke.core.arch import ArchTarget

        target = ArchTarget.from_gfx(self.ARCH)
        geo = geos or _geometry_list(target, dtype, "wgrad")
        return list(
            _wgrad_jobs(
                self.ARCH,
                dtype,
                32,
                "wmma",
                target,
                CACHE_WGRAD_SPLIT_KS,
                geometries=geo,
            )
        )

    def test_new_kernels_are_listed(self):
        from kernels.conv.rdna3_wgrad_kernels import (
            CACHE_WGRAD_RDNA3_REGT_KERNELS,
            CACHE_WGRAD_RDNA3_TWO_STAGE_KERNELS,
        )

        regt = mouter_ts = 0
        for j in self._jobs():
            i = j.identity
            g = (i.tile_m, i.tile_n, i.tile_k, i.warp_m, i.warp_n, i.warp_tile_m)
            self.assertFalse(i.wmma_atomic_pair, i.label())
            self.assertFalse(i.x_run, i.label())
            if i.reg_transpose:
                regt += 1
                v = (
                    i.vector_size_a,
                    i.vector_size_b,
                    i.split_k,
                    i.regt_prefetch,
                    i.two_stage,
                    i.regt_addr_step,
                    i.wmma_atomic_pair,
                )
                self.assertIn(g + v, CACHE_WGRAD_RDNA3_REGT_KERNELS, i.label())
            elif i.two_stage and i.group_merge <= 1:
                # (The group-merged jobs are walked but refused on WMMA.)
                mouter_ts += 1
                self.assertIn(
                    g + (i.vector_size_a, i.vector_size_b),
                    CACHE_WGRAD_RDNA3_TWO_STAGE_KERNELS,
                    i.label(),
                )
        self.assertTrue(regt)
        self.assertTrue(mouter_ts)
        # Every listed split-K kernel is two-stage (no packed atomic on RDNA3).
        for k in CACHE_WGRAD_RDNA3_REGT_KERNELS:
            self.assertEqual(k[10], k[8] > 1, k)
            self.assertFalse(k[12], k)

    def test_tile_k_128_axis_is_listed_regt_only(self):
        from kernels.conv.aot_jobs import (
            CACHE_WGRAD_DEEPK_GEOMETRIES,
            _geometry_list,
            _wgrad_regt_listed_geometries,
        )
        from rocke.core.arch import ArchTarget

        listed = _wgrad_regt_listed_geometries(self.ARCH)
        target = ArchTarget.from_gfx(self.ARCH)
        geos = [
            g
            for g in _geometry_list(target, "fp16", "wgrad")
            if g[2] == 128 and tuple(g[:5]) not in CACHE_WGRAD_DEEPK_GEOMETRIES
        ]
        self.assertTrue(geos)
        for g in geos:
            self.assertIn(tuple(g[:6]), listed)
        jobs = self._jobs(geos=geos)
        self.assertTrue(jobs)
        self.assertTrue(all(j.identity.reg_transpose for j in jobs))
        for direction in ("fwd", "dgrad"):
            self.assertFalse(
                [g for g in _geometry_list(target, "fp16", direction) if g[2] == 128]
            )

    def test_count_jobs_matches_the_walk(self):
        from kernels.conv.aot_jobs import (
            CACHE_DGRAD_MAX_SUB_GEMMS,
            CACHE_WGRAD_SPLIT_KS,
            _direction_jobs,
            count_jobs,
        )
        from rocke.core.arch import ArchTarget

        target = ArchTarget.from_gfx(self.ARCH)
        for dtype in ("fp16", "bf16"):
            n = sum(
                1
                for _ in _direction_jobs(
                    "wgrad",
                    self.ARCH,
                    dtype,
                    target,
                    CACHE_WGRAD_SPLIT_KS,
                    CACHE_DGRAD_MAX_SUB_GEMMS,
                )
            )
            self.assertEqual(
                n, count_jobs(dtype=dtype, target=target, directions=("wgrad",))
            )

    def test_twin_helpers(self):
        from kernels.conv.aot_jobs import (
            _regt_prefetch_modes,
            _wgrad_atomic_pairs,
            _wgrad_regt_addr_steps,
            _wgrad_regt_kernels,
        )

        self.assertEqual(
            _regt_prefetch_modes((64, 64, 64, 2, 4, 16), self.ARCH), (0, 3)
        )
        self.assertEqual(_regt_prefetch_modes((64, 64, 64, 2, 4, 16), "gfx1201"), (0,))
        self.assertEqual(_wgrad_regt_addr_steps(self.ARCH, 256, 64), (True, False))
        self.assertEqual(_wgrad_atomic_pairs(self.ARCH, 2, False, "fp16"), (False,))
        self.assertIsNotNone(_wgrad_regt_kernels(self.ARCH))
        self.assertIsNone(_wgrad_regt_kernels("gfx1250"))


if __name__ == "__main__":
    unittest.main()
