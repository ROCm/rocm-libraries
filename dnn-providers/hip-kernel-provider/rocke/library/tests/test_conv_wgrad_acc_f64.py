# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Host-side gate for wgrad ``acc_f64`` (f64 accumulators in the K loop).

No GPU and no comgr: the spec gate, the name, the identity round trip, the
gfx942 AOT grid's twins, the emitted K loop and the gfx942 engine's split-K
degree (the Python mirror of the pack). The engine's long-reduction rule is
test_conv_wgrad_long_reduction.py's.
"""

from __future__ import annotations

import unittest
from dataclasses import replace


def _identity(**kw):
    from kernels.conv.kernel_identity import KernelIdentity

    base = dict(
        arch="gfx942",
        direction="wgrad",
        algorithm="implicit_gemm",
        dtype_a="bf16",
        dtype_b="bf16",
        dtype_d="bf16",
        tile_m=128,
        tile_n=128,
        tile_k=16,
        warp_m=4,
        warp_n=4,
        warp_tile_m=16,
        warp_tile_n=16,
        warp_tile_k=16,
        pipeline="compv3",
        epilogue="default",
        wave_size=64,
        vector_size_a=8,
        vector_size_b=8,
        vector_size_c=1,
        split_k=2,
        two_stage=True,
        ws_replicas=8,
    )
    base.update(kw)
    return KernelIdentity(**base)


def _problem(n, hw, c=64, k=64):
    from kernels.common._conv_implicit_gemm_common import ConvProblem

    return ConvProblem(N=n, Hi=hw, Wi=hw, C=c, K=k, Y=1, X=1)


def _jobs(geometry):
    from kernels.conv import aot_jobs as aj
    from rocke.core.arch import ArchTarget

    target = ArchTarget.from_gfx("gfx942")
    atom = target.mma.select_largest_k(
        family="mma", a_dtype="bf16", b_dtype="bf16", c_dtype="fp32", m=16, n=16
    )
    return [
        j
        for j in aj._wgrad_jobs(
            "gfx942",
            "bf16",
            target.wave_size,
            "mma",
            target,
            aj.CACHE_WGRAD_SPLIT_KS,
            geometries=[(*geometry, atom)],
        )
        if aj._spec_is_valid(j, "gfx942", "bf16")
    ]


class TestAccF64Spec(unittest.TestCase):
    def test_name_identity_and_label(self):
        from kernels.conv.kernel_identity import KernelIdentity

        plain = _identity()
        f64 = replace(plain, acc_f64=True)
        self.assertNotIn("-a64-", plain.label())
        self.assertIn("-a64-", f64.label())
        self.assertNotEqual(plain.stable_hash(), f64.stable_hash())
        self.assertEqual(KernelIdentity.from_label(f64.label()), f64)
        self.assertEqual(KernelIdentity.from_label(plain.label()), plain)

    def test_only_the_plain_k_loop_takes_it(self):
        from kernels.common.conv_implicit_gemm_wgrad import _acc_f64_conflict
        from types import SimpleNamespace

        base = dict(
            acc_f64=True,
            two_stage=True,
            unroll_k=False,
            async_dma=False,
            prefetch_addr=False,
            prefetch_global_regs=False,
            register_prefetch=False,
            streamk="off",
        )
        self.assertEqual(_acc_f64_conflict(SimpleNamespace(**base)), "")
        self.assertEqual(
            _acc_f64_conflict(
                SimpleNamespace(**dict(base, acc_f64=False, unroll_k=True))
            ),
            "",
        )
        for flag in (
            "unroll_k",
            "async_dma",
            "prefetch_addr",
            "prefetch_global_regs",
            "register_prefetch",
        ):
            with self.subTest(flag=flag):
                self.assertIn(
                    flag,
                    _acc_f64_conflict(SimpleNamespace(**dict(base, **{flag: True}))),
                )
        self.assertIn(
            "stream-K",
            _acc_f64_conflict(SimpleNamespace(**dict(base, streamk="persistent"))),
        )

    def test_single_stage_is_refused(self):
        from kernels.common._conv_implicit_gemm_common import ConvDataSpec
        from kernels.common.conv_implicit_gemm_wgrad import (
            WgradConvSpec,
            is_valid_wgrad_spec,
        )

        def spec(**kw):
            return WgradConvSpec(
                problem=_problem(2, 14),
                data=ConvDataSpec(dtype_a="bf16", dtype_b="bf16", dtype_d="bf16"),
                tile_m=128,
                tile_n=128,
                tile_k=16,
                warp_m=4,
                warp_n=4,
                warp_tile_m=16,
                warp_tile_n=16,
                warp_tile_k=16,
                wave_size=64,
                pipeline="compv3",
                vector_size_a=8,
                vector_size_b=8,
                lds_k_pad=4,
                acc_f64=True,
                **kw,
            )

        two_stage = spec(split_k=2, two_stage=True, ws_replicas=8, epilogue="default")
        two_stage.validate()
        self.assertEqual(is_valid_wgrad_spec(two_stage, arch="gfx942")[0], True)
        for kw in (
            dict(split_k=1, epilogue="cshuffle"),
            dict(split_k=2, epilogue="cshuffle"),
        ):
            with self.subTest(**kw):
                single = spec(**kw)
                with self.assertRaisesRegex(ValueError, "two_stage"):
                    single.validate()
                ok, why = is_valid_wgrad_spec(single, arch="gfx942")
                self.assertFalse(ok)
                self.assertIn("two_stage", why)


class TestAccF64Grid(unittest.TestCase):
    def test_the_cover_builds_twins_and_they_rebuild(self):
        from kernels.conv import aot_jobs as aj

        jobs = [
            j
            for j in _jobs((128, 128, 16, 4, 4, 16, "compv3", "default"))
            if j.identity.acc_f64
        ]
        self.assertTrue(jobs)
        for j in jobs:
            i = j.identity
            self.assertTrue(i.two_stage)
            self.assertFalse(i.prefetch_addr or i.prefetch_global_regs or i.kgroup)
        for j in jobs[:4]:
            self.assertEqual(aj.job_for_identity(j.identity).identity, j.identity)

    def test_outside_the_cover_no_twin(self):
        for geometry in (
            (256, 256, 16, 4, 4, 16, "compv3", "default"),
            (128, 128, 64, 2, 4, 16, "mem", "cshuffle"),
        ):
            with self.subTest(geometry=geometry):
                self.assertFalse([j for j in _jobs(geometry) if j.identity.acc_f64])

    def test_the_k_loop_carries_f64_sums(self):
        from kernels.conv import aot_jobs as aj
        from rocke.core.ir_print import print_ir

        jobs = _jobs((64, 64, 64, 2, 2, 16, "mem", "default"))
        f64 = next(j for j in jobs if j.identity.acc_f64)
        plain = next(
            j
            for j in jobs
            if not j.identity.acc_f64
            and j.identity.two_stage
            and not j.identity.prefetch_addr
            and not j.identity.prefetch_global_regs
            and (j.identity.vector_size_a, j.identity.vector_size_b)
            == (f64.identity.vector_size_a, f64.identity.vector_size_b)
        )
        f64_ir = print_ir(aj.kernel_for_job(f64, "gfx942", "bf16")[0])
        plain_ir = print_ir(aj.kernel_for_job(plain, "gfx942", "bf16")[0])
        self.assertIn("cvt_f32_to_f64", f64_ir)
        self.assertIn("cvt_f64_to_f32", f64_ir)
        self.assertNotIn("cvt_f32_to_f64", plain_ir)


class TestAccF64SplitDegree(unittest.TestCase):
    def test_no_numerics_floor_for_the_f64_kernels(self):
        from dispatch import grouped_convolution as gc

        long = _problem(8, 768, c=256, k=256)
        plain = _identity()
        f64 = replace(plain, acc_f64=True)
        floor = gc.gfx942_two_stage_numerics_floor(long)
        self.assertEqual(floor, gc.GFX942_TWO_STAGE_NUMERICS_MAX_SPLIT_K)
        self.assertGreaterEqual(gc.resolve_wgrad_split_k(plain, long), floor)
        self.assertLess(gc.resolve_wgrad_split_k(f64, long), floor)


if __name__ == "__main__":
    unittest.main()
