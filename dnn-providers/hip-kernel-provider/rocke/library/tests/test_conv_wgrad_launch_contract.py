# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Launch contracts of the wgrad kernels that drop a safety net (host only).

* ``uniform_k_decode`` serves Wo >= tile_k only, and ``x_halo_image`` drops its
  bounds masks on top of it: a narrower problem is refused by the Python spec
  validators, ``identity_supports_problem`` and the launch plan. The C++
  validator and launch predicates are pinned in the ctest
  ``rocke_wgrad_launch_contract_host`` with the same cases.
* ``x_halo_image``: the X kernarg must be the zero-halo image of the launched
  problem with its pads (pre-split when ``tf32_global_presplit_b``); the launch
  plan refuses any other buffer.
* ``zero_flag``: the ready-word buffer holds two words per tile, every launch
  draws a fresh token from a monotonic 64-bit counter, and a captured or
  second-stream launch is refused.
"""

from __future__ import annotations

import threading
import unittest
from dataclasses import replace

from kernels.common._conv_implicit_gemm_common import ConvDataSpec, ConvProblem
from kernels.common.conv_implicit_gemm_wgrad import (
    WgradConvSpec,
    ZeroFlagBuffer,
    ZeroFlagLaunchRefused,
    ZeroFlagTokenCounter,
    is_valid_wgrad_spec,
    wgrad_uniform_k_decode_problem_reason,
    wgrad_zero_flag_workspace_nbytes,
    zero_flag_tokens,
)
from kernels.common.conv_tf32_presplit import (
    HALO_INT32_MAX,
    HaloImage,
    halo_image_nbytes,
    halo_problem,
)
from kernels.conv.kernel_identity import KernelIdentity, identity_supports_problem

_P3 = ConvProblem(
    N=2, Di=5, Hi=4, Wi=20, C=16, K=32, Z=3, Y=3, X=3,
    sD=1, pD=1, dD=1, pH=1, pW=1,
)  # fmt: skip
_NARROW = replace(_P3, Wi=8)  # Wo = 8 < tile_k = 16


def _spec(problem, **kw):
    base = dict(
        problem=problem,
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
        split_k=2,
        prefetch_addr=True,
        uniform_k_decode=True,
    )
    base.update(kw)
    return WgradConvSpec(**base)


def _identity(**kw):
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
        tile_m=64,
        tile_n=64,
        tile_k=16,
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
        uniform_k_decode=True,
        wave_size=64,
    )
    base.update(kw)
    return KernelIdentity(**base)


class TestUniformDecodeNeedsWideOutput(unittest.TestCase):
    def test_predicate(self):
        self.assertIsNone(wgrad_uniform_k_decode_problem_reason(16, _P3))
        self.assertIsNone(
            wgrad_uniform_k_decode_problem_reason(_P3.Wo, _P3)
        )  # Wo == tile_k
        why = wgrad_uniform_k_decode_problem_reason(16, _NARROW)
        self.assertEqual(why, "uniform_k_decode needs Wo >= tile_k; Wo=8, tile_k=16")

    def test_spec_validators_refuse_a_narrow_output(self):
        self.assertTrue(is_valid_wgrad_spec(_spec(_P3), "gfx950")[0])
        spec = _spec(_NARROW)
        with self.assertRaisesRegex(ValueError, "uniform_k_decode needs Wo >= tile_k"):
            spec.validate()
        ok, why = is_valid_wgrad_spec(spec, "gfx950")
        self.assertFalse(ok)
        self.assertIn("uniform_k_decode needs Wo >= tile_k", why)
        # x_halo_image rides on it: the same refusal.
        ok, why = is_valid_wgrad_spec(replace(spec, x_halo_image=True), "gfx950")
        self.assertFalse(ok)
        self.assertIn("Wo >= tile_k", why)

    def test_identity_refuses_a_narrow_output_at_launch(self):
        ident = _identity()
        ok, why = identity_supports_problem(ident, _P3)
        self.assertTrue(ok, why)
        ok, why = identity_supports_problem(ident, _NARROW)
        self.assertFalse(ok)
        self.assertEqual(why, "uniform_k_decode needs Wo >= tile_k; Wo=8, tile_k=16")
        # The halo copy needs it too (its loader has no bounds mask left).
        ok, why = identity_supports_problem(_identity(x_halo_image=True), _NARROW)
        self.assertFalse(ok)

    def test_launch_plan_refuses_a_narrow_output(self):
        from benchmarks.common import benchmark_implicit_gemm_conv as bic

        ident = _identity()
        ptrs, sizes = (1, 2, 3), (4, 4, 4)
        self.assertIsNone(
            bic._wgrad_launch_contract_reason("wgrad", _P3, ident, ptrs, sizes, None)
        )
        why = bic._wgrad_launch_contract_reason(
            "wgrad", _NARROW, ident, ptrs, sizes, None
        )
        self.assertIn("Wo >= tile_k", why)
        # _cached_bind returns None before it touches the runtime.
        self.assertIsNone(
            bic._cached_bind(
                "wgrad", _NARROW, ident, {}, None, None, "fp32", 2, ptrs, sizes,
                "gfx950", {}, None, None, [],
            )
        )  # fmt: skip

    def test_k_tile_crossing_a_batch_boundary_carries_into_the_next_image(self):
        # The per-tile decode of the K tile base (n, ho, wo) and its carried
        # next row: with Wo >= tile_k a tile spans at most one wo carry, and the
        # next row of the last row of image n is the first row of image n + 1.
        # Reference: decode every k_wg of the tile directly.
        p = ConvProblem(N=3, Hi=5, Wi=21, C=16, K=32, Y=3, X=3, pH=1, pW=1)
        ho_n, wo_n, tile_k = p.Ho, p.Wo, 16
        rows = ho_n * wo_n
        total = p.N * rows
        crossed = 0
        for k0 in range(0, total, tile_k):
            n0, rem = divmod(k0, rows)
            ho0, wo0 = divmod(rem, wo_n)
            # the carried next row of the tile decode
            ho1, n1 = ho0 + 1, n0
            if ho1 >= ho_n:
                ho1, n1 = 0, n0 + 1
            wo1 = wo0 - wo_n
            for r in range(tile_k):
                k = k0 + r
                if k >= total:
                    break
                want = divmod(k, rows)
                want_n, rem = want
                want_ho, want_wo = divmod(rem, wo_n)
                if wo0 + r < wo_n:
                    got = (n0, ho0, wo0 + r)
                else:
                    got = (n1, ho1, wo1 + r)
                    crossed += got[0] != n0
                self.assertEqual(got, (want_n, want_ho, want_wo), (k0, r))
        self.assertGreater(crossed, 0, "no tile crossed an image boundary")


class TestHaloImageContract(unittest.TestCase):
    def test_plan_accepts_exactly_the_halo_image(self):
        nb = halo_image_nbytes(_P3)
        img = HaloImage.plan(_P3, 0x1000, nb)
        self.assertEqual(img.kernel_problem, halo_problem(_P3))
        # the unhaloed tensor (4 bytes per element) is refused
        plain = 4 * _P3.N * _P3.Di * _P3.Hi * _P3.Wi * _P3.C
        self.assertLess(plain, nb)
        with self.assertRaisesRegex(ValueError, "not the halo image"):
            HaloImage.plan(_P3, 0x1000, plain)
        with self.assertRaisesRegex(ValueError, "not the halo image"):
            HaloImage.plan(_P3, 0x1000, nb + 256)

    def test_image_past_i32_is_refused(self):
        big = replace(_P3, N=1 << 14, Hi=64, Wi=64, C=256)
        self.assertGreater(halo_image_nbytes(big), HALO_INT32_MAX)
        with self.assertRaisesRegex(ValueError, "exceeds i32"):
            HaloImage.plan(big, 0x1000, halo_image_nbytes(big))

    def test_check_launch(self):
        nb = halo_image_nbytes(_P3)
        img = HaloImage.plan(_P3, 0x1000, nb)
        kp = img.kernel_problem
        img.check_launch(kp, 0x1000, nb)
        with self.assertRaisesRegex(ValueError, "haloed problem"):
            img.check_launch(_P3, 0x1000, nb)  # the plain problem: pads still set
        with self.assertRaisesRegex(ValueError, "haloed problem"):
            # an image built with other pads
            img.check_launch(halo_problem(replace(_P3, pH=0)), 0x1000, nb)
        with self.assertRaisesRegex(ValueError, "not the halo image"):
            img.check_launch(kp, 0x2000, nb)
        with self.assertRaisesRegex(ValueError, "not the halo image"):
            img.check_launch(kp, 0x1000, nb - 256)

    def test_presplit_must_match_the_kernel(self):
        nb = halo_image_nbytes(_P3)
        plain = HaloImage.plan(_P3, 0x1000, nb, 0)
        split = HaloImage.plan(_P3, 0x1000, nb, 4)
        kp = plain.kernel_problem
        ident = _identity(x_halo_image=True)
        plain.check_launch(kp, 0x1000, nb, ident)
        with self.assertRaisesRegex(ValueError, "disagree on the X pre-split"):
            split.check_launch(kp, 0x1000, nb, ident)
        with self.assertRaisesRegex(ValueError, "disagree on the X pre-split"):
            plain.check_launch(
                kp,
                0x1000,
                nb,
                _identity(x_halo_image=True, tf32_global_presplit_b=True),
            )

    def test_launch_plan_refuses_a_wrong_shape_buffer(self):
        from benchmarks.common import benchmark_implicit_gemm_conv as bic

        ident = _identity(x_halo_image=True)
        nb = halo_image_nbytes(_P3)
        img = HaloImage.plan(_P3, 0x1000, nb)
        kp = img.kernel_problem
        ptrs = (0x10, 0x1000, 0x20)
        reason = bic._wgrad_launch_contract_reason
        self.assertIsNone(reason("wgrad", kp, ident, ptrs, (8, nb, 8), img))
        # no image at all: the kernel arg is not reachable
        self.assertIn(
            "needs the halo image", reason("wgrad", kp, ident, ptrs, (8, nb, 8), None)
        )
        # the unhaloed X on the plain problem
        plain_bytes = 4 * _P3.N * _P3.Di * _P3.Hi * _P3.Wi * _P3.C
        self.assertIn(
            "haloed problem",
            reason("wgrad", _P3, ident, (0x10, 0x30, 0x20), (8, plain_bytes, 8), img),
        )
        # the haloed problem with a buffer of the wrong size
        self.assertIn(
            "not the halo image",
            reason("wgrad", kp, ident, (0x10, 0x30, 0x20), (8, plain_bytes, 8), img),
        )
        # a halo image given to a kernel that does not read one
        self.assertIn(
            "does not read one",
            reason("wgrad", kp, _identity(), ptrs, (8, nb, 8), img),
        )
        # the same through the bind entry point: refused (None), nothing launched
        self.assertIsNone(
            bic._cached_bind(
                "wgrad", kp, ident, {}, None, None, "fp32", 2,
                (0x10, 0x30, 0x20), (8, plain_bytes, 8), "gfx950", {}, None, None, [],
                halo=img,
            )
        )  # fmt: skip
        self.assertIsNone(
            bic._cached_bind(
                "wgrad", kp, ident, {}, None, None, "fp32", 2,
                ptrs, (8, nb, 8), "gfx950", {}, None, None, [],
            )
        )  # fmt: skip


class TestZeroFlagContract(unittest.TestCase):
    def test_buffer_size_is_enforced(self):
        p = ConvProblem(N=16, Hi=25, Wi=25, C=256, K=3, Y=1, X=1)
        need = wgrad_zero_flag_workspace_nbytes(p, 16, 64)
        self.assertEqual(need, 32)  # 1 x 4 tiles of two i32 words
        ZeroFlagBuffer(0x1000, need, need)
        ZeroFlagBuffer(0x1000, need + 64, need)
        for have in (need - 4, 0, need + 2):
            with self.subTest(have=have):
                with self.assertRaisesRegex(ValueError, "two i32 words per tile"):
                    ZeroFlagBuffer(0x1000, have, need)
        with self.assertRaisesRegex(ValueError, "two i32 words per tile"):
            ZeroFlagBuffer(0x1000, 4, 4)  # fewer than two words per tile

    def test_tokens_are_a_monotonic_64_bit_counter(self):
        c = ZeroFlagTokenCounter()
        toks = c.take(1000)
        vals = [((t["zf_tok_hi"] & 0xFFFFFFFF) << 32) | (t["zf_tok_lo"] & 0xFFFFFFFF)
                for t in toks]  # fmt: skip
        for a, b in zip(vals, vals[1:]):
            self.assertEqual((b - a) & (2**64 - 1), 1)
        self.assertEqual(len(set(vals)), len(vals))
        for t in toks:
            self.assertTrue(-(2**31) <= t["zf_tok_lo"] < 2**31)
            self.assertTrue(-(2**31) <= t["zf_tok_hi"] < 2**31)

    def test_counter_carries_into_the_high_word(self):
        c = ZeroFlagTokenCounter()
        c._value = (7 << 32) | 0xFFFFFFFF
        (t,) = c.take(1)
        self.assertEqual((t["zf_tok_hi"], t["zf_tok_lo"]), (8, 0))

    def test_buffers_draw_independent_counters_and_never_repeat(self):
        a, b = ZeroFlagBuffer(1, 64, 8), ZeroFlagBuffer(2, 64, 8)
        ta, tb = a.tokens(5), b.tokens(5)
        self.assertEqual(len({tuple(t.values()) for t in ta}), 5)
        self.assertNotEqual(ta, tb)
        # the process-wide counter (no buffer) never repeats either
        p = zero_flag_tokens(50)
        self.assertEqual(len({tuple(t.values()) for t in p}), 50)

    def test_concurrent_draws_are_unique(self):
        buf = ZeroFlagBuffer(1, 64, 8)
        got = []

        def draw():
            got.extend(tuple(t.values()) for t in buf.tokens(200))

        threads = [threading.Thread(target=draw) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(len(set(got)), 1600)

    def test_launch_guard_refuses_capture_and_a_second_stream(self):
        buf = ZeroFlagBuffer(1, 64, 8)
        buf.check_launch(11)
        buf.check_launch(11)  # the same stream again is fine
        with self.assertRaisesRegex(ZeroFlagLaunchRefused, "being captured"):
            buf.check_launch(11, capturing=True)
        with self.assertRaisesRegex(ZeroFlagLaunchRefused, "one stream"):
            buf.check_launch(12)
        fresh = ZeroFlagBuffer(1, 64, 8)
        with self.assertRaisesRegex(ZeroFlagLaunchRefused, "being captured"):
            fresh.check_launch(11, capturing=True)


if __name__ == "__main__":
    unittest.main()
