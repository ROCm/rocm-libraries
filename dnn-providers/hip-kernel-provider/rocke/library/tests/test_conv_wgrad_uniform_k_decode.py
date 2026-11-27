# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Host-side gate for wgrad ``uniform_k_decode`` (the per-tile reduction decode).

No GPU and no comgr: spec construction, the validity gates, the lowered IR,
the kernel identity's serving rule and the AOT grid. The numerical counterpart
is ``TestConvWgradUniformKDecode`` in ``test_conv_wgrad_correctness.py``; the
two-engine counterpart is configs 120-124 of the wgrad parity emitters.
"""

from __future__ import annotations

import re
import unittest
from dataclasses import replace


def _p3(**kw):
    from kernels.common._conv_implicit_gemm_common import ConvProblem

    base = dict(
        N=2, Di=5, Hi=4, Wi=20, C=16, K=32, Z=3, Y=3, X=3,
        sD=1, pD=1, dD=1, pH=1, pW=1,
    )  # fmt: skip
    base.update(kw)
    return ConvProblem(**base)


def _spec(**kw):
    from kernels.common._conv_implicit_gemm_common import ConvDataSpec
    from kernels.common.conv_implicit_gemm_wgrad import WgradConvSpec

    base = dict(
        problem=_p3(),
        data=ConvDataSpec("fp32", "fp32", "fp32"),
        tile_m=64,
        tile_n=64,
        tile_k=16,
        warp_m=2,
        warp_n=2,
        warp_tile_m=16,
        warp_tile_n=16,
        warp_tile_k=4,
        pipeline="compv4",
        lds_k_outer=True,
        split_k=4,
        prefetch_addr=True,
    )
    base.update(kw)
    return WgradConvSpec(**base)


def _loop_body(ll: str) -> str:
    """The prefetch_addr K loop body: the block after the carried offsets."""
    header = ll.index("%pfa_off0 = phi")
    start = ll.index("\nfor.body", ll.index("br i1", header))
    return ll[start : ll.index("for.latch", start + 1)]


def _lower(spec, arch="gfx950") -> str:
    from rocke.core.lower_llvm import lower_kernel_to_llvm

    from kernels.common.conv_implicit_gemm_wgrad import build_implicit_gemm_conv_wgrad

    return lower_kernel_to_llvm(
        build_implicit_gemm_conv_wgrad(spec, arch=arch), arch=arch
    )


class TestWgradUniformKDecodeGate(unittest.TestCase):
    def test_default_is_off_and_untagged(self):
        spec = _spec()
        self.assertFalse(spec.uniform_k_decode)
        self.assertNotIn("ukd", spec.kernel_name())
        self.assertTrue(
            replace(spec, uniform_k_decode=True).kernel_name().endswith("_ukd")
        )

    def test_refusals(self):
        from kernels.common._conv_implicit_gemm_common import ConvProblem
        from kernels.common.conv_implicit_gemm_wgrad import is_valid_wgrad_spec

        on = _spec(uniform_k_decode=True)
        self.assertTrue(is_valid_wgrad_spec(on, "gfx950")[0])
        bad = {
            "Wo < tile_k": replace(on, problem=_p3(Wi=8)),
            "pointwise": replace(
                on, problem=ConvProblem(N=2, Hi=16, Wi=16, C=16, K=32, Y=1, X=1)
            ),
            "async_dma": replace(on, async_dma=True, prefetch_addr=False),
            "stream-K": replace(on, streamk="dp_sk", split_k=1, prefetch_addr=False),
        }
        for why, spec in bad.items():
            with self.subTest(why=why):
                ok, reason = is_valid_wgrad_spec(spec, "gfx950")
                self.assertFalse(ok)
                with self.assertRaises(ValueError):
                    spec.validate()
        ok, reason = is_valid_wgrad_spec(bad["Wo < tile_k"], "gfx950")
        self.assertIn("Wo >= tile_k", reason)

    def test_fewer_divisions_in_the_k_loop(self):
        """The plain loop decodes every loaded row's k_wg with three magic
        divisions (a 64-bit multiply each); the per-tile decode divides the
        tile base once and keeps only the loop-invariant column decodes, which
        LLVM hoists. Bounds become one unsigned compare per coordinate."""
        off = _loop_body(_lower(_spec()))
        on = _loop_body(_lower(_spec(uniform_k_decode=True)))

        def count(pat: str, body: str) -> int:
            return len(re.findall(pat, body))

        self.assertLess(count(r"= mul i64", on), count(r"= mul i64", off))
        self.assertEqual(count(r"= icmp ult", off), 0)
        self.assertGreater(count(r"= icmp ult", on), 0)


class TestWgradUniformKDecodeServing(unittest.TestCase):
    def _identity(self, **kw):
        from kernels.conv.kernel_identity import KernelIdentity

        base = dict(
            arch="gfx950",
            direction="wgrad",
            algorithm="implicit_gemm",
            llvm_flavor="llvm23",
            dtype_a="fp32",
            dtype_b="fp32",
            dtype_d="fp32",
            is_3d=True,
            grouped=True,
            tile_m=32,
            tile_n=192,
            tile_k=32,
            warp_m=2,
            warp_n=2,
            warp_tile_m=16,
            warp_tile_n=16,
            warp_tile_k=4,
            pipeline="compv4",
            epilogue="default",
            vector_size_a=4,
            vector_size_b=4,
            vector_size_c=1,
            split_k=2,
            lds_k_outer=True,
            prefetch_addr=True,
            wave_size=64,
        )
        base.update(kw)
        return KernelIdentity(**base)

    def test_serves_wo_at_least_tile_k(self):
        from kernels.conv.kernel_identity import identity_supports_problem

        ident = self._identity(uniform_k_decode=True)
        plain = self._identity()
        self.assertIn("-ukd-", ident.label())
        self.assertNotEqual(ident.stable_hash(), plain.stable_hash())
        for wi, served in ((32, True), (31, False), (160, True)):
            p = _p3(N=1, C=64, K=32, Di=8, Hi=8, Wi=wi, groups=1)
            with self.subTest(Wo=p.Wo):
                self.assertEqual(identity_supports_problem(ident, p)[0], served)
                self.assertTrue(identity_supports_problem(plain, p)[0])

    def test_xcd_tile_order_gate(self):
        from kernels.common.conv_implicit_gemm_wgrad import is_valid_wgrad_spec

        on = _spec(uniform_k_decode=True, xcd_tile_order=True)
        self.assertTrue(on.kernel_name().endswith("_ukd_xcd"))
        self.assertTrue(is_valid_wgrad_spec(on, "gfx950")[0])
        self.assertFalse(is_valid_wgrad_spec(on, "gfx942")[0])
        bad = replace(on, chiplet_swizzle=True)
        self.assertFalse(is_valid_wgrad_spec(bad, "gfx950")[0])
        with self.assertRaises(ValueError):
            bad.validate()

    def test_aot_grid_builds_a_3d_twin(self):
        from kernels.conv.aot_jobs import job_for_identity, spec_for_job

        plain = self._identity()
        twin = replace(plain, uniform_k_decode=True, xcd_tile_order=True)
        self.assertIn("-ukd-xcd-", twin.label())
        job = job_for_identity(twin)
        self.assertTrue(job.spec_kwargs["uniform_k_decode"])
        self.assertTrue(job.spec_kwargs["xcd_tile_order"])
        spec = spec_for_job(job, "fp32")
        self.assertTrue(spec.uniform_k_decode)
        self.assertGreaterEqual(spec.problem.Wo, 64)
        # 2-D jobs get no twin.
        with self.assertRaises(LookupError):
            job_for_identity(replace(twin, is_3d=False))
        # The gfx950 twin always takes the XCD walk.
        with self.assertRaises(LookupError):
            job_for_identity(replace(twin, xcd_tile_order=False))


if __name__ == "__main__":
    unittest.main(verbosity=2)
