# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Zero-halo X image of the wgrad uniform-decode loader (``x_halo_image``).

CPU: the name tag, the refusal without ``uniform_k_decode``, the haloed
problem. GPU (gfx950): the halo pre-pass writes the zero-padded tensor (plain
fp32 and BF16x3 pre-split), and dW of a halo-image kernel on the haloed
problem equals, bit for bit, dW of the same kernel on the plain tensor.
"""

from __future__ import annotations

import ctypes
import functools
import unittest
from dataclasses import replace

import numpy as np

from kernels.common._conv_implicit_gemm_common import ConvDataSpec, ConvProblem
from kernels.common.conv_tf32_presplit import (
    HaloPadSpec,
    build_conv_halo_pad,
    halo_image_nbytes,
    halo_pad_launch_values,
    halo_pad_problem_grid,
    halo_pad_signature,
    halo_pad_spec_for,
    halo_problem,
)
from tests import test_conv_wgrad_correctness as wc

_P3 = ConvProblem(
    N=2, Di=5, Hi=4, Wi=20, C=16, K=32, Z=3, Y=3, X=3,
    sD=1, pD=1, dD=1, pH=1, pW=1,
)  # fmt: skip
_P3W = replace(_P3, Wi=40)
# ragged reduction (N * Do * Ho * Wo is not a multiple of tile_k)
_P3R = replace(_P3, N=1, Di=3, Hi=5, Wi=19)
_P3RW = replace(_P3, N=1, Di=3, Hi=5, Wi=37)
_P2 = ConvProblem(N=2, Hi=6, Wi=18, C=32, K=32, Y=3, X=3, pH=1, pW=1)


def _spec(p, **kw):
    kw.setdefault("uniform_k_decode", True)
    kw.setdefault("tile_k", 16)
    kw.setdefault("lds_k_outer", True)
    kw.setdefault("data", ConvDataSpec("fp32", "fp32", "fp32"))
    return wc._tf32_spec(p, kw.pop("atom", (16, 4)), **kw)


class TestXHaloSpec(unittest.TestCase):
    def test_tag_and_default_name(self):
        base = _spec(_P3, prefetch_addr=True)
        hlo = replace(base, x_halo_image=True)
        self.assertEqual(base.kernel_name() + "_hlo", hlo.kernel_name())
        self.assertNotIn("hlo", base.kernel_name())

    def test_needs_uniform_k_decode(self):
        with self.assertRaisesRegex(ValueError, "x_halo_image needs uniform_k_decode"):
            replace(_spec(_P3, uniform_k_decode=False), x_halo_image=True).validate()

    def test_halo_problem(self):
        hp = halo_problem(_P3)
        self.assertEqual((hp.Di, hp.Hi, hp.Wi), (7, 6, 22))
        self.assertEqual((hp.pD, hp.pH, hp.pW), (0, 0, 0))
        self.assertEqual((hp.Do, hp.Ho, hp.Wo), (_P3.Do, _P3.Ho, _P3.Wo))
        s = replace(_P3, sD=2, sH=2, sW=2, Di=7, Hi=7, Wi=37)
        hs = halo_problem(s)
        self.assertEqual((hs.Do, hs.Ho, hs.Wo), (s.Do, s.Ho, s.Wo))
        self.assertEqual(halo_image_nbytes(_P2) % 256, 0)


class TestXHaloAotTwins(unittest.TestCase):
    """The AOT grid builds the halo copies on the 3-D uniform-decode kernels
    only: fp32 register-prefetch loops at (4, 4) loads, TF32 on the X
    pre-split twins (X alone and X with dY)."""

    @staticmethod
    @functools.lru_cache(maxsize=None)
    def _jobs(dtype):
        from kernels.conv import aot_jobs as aj
        from rocke.core.arch import ArchTarget

        t = ArchTarget.from_gfx("gfx950")
        return aj, list(
            aj._spatial_jobs("wgrad", "gfx950", dtype, t, aj.CACHE_WGRAD_SPLIT_KS, 4, 3)
        )

    def test_twins(self):
        for dtype in ("fp32", "tf32"):
            aj, jobs = self._jobs(dtype)
            halo = [j for j in jobs if j.identity.x_halo_image]
            self.assertTrue(halo, dtype)
            labels = {j.identity.label() for j in jobs}
            for j in halo[:: max(1, len(halo) // 40)]:
                i = j.identity
                self.assertTrue(i.is_3d and i.uniform_k_decode)
                self.assertEqual((i.vector_size_a, i.vector_size_b), (4, 4))
                if dtype == "tf32":
                    self.assertTrue(i.tf32_global_presplit_b)
                else:
                    self.assertTrue(i.prefetch_global_regs)
                # next to its plain sibling
                self.assertIn(replace(i, x_halo_image=False).label(), labels)
                self.assertIn("-hlo-", i.label())
                self.assertEqual(aj.job_for_identity(i).identity, i)
                self.assertTrue(aj.spec_for_job(j, dtype).x_halo_image)
                # valid exactly where the plain sibling is
                sib = replace(
                    j,
                    identity=replace(i, x_halo_image=False),
                    spec_kwargs={
                        k: v for k, v in j.spec_kwargs.items() if k != "x_halo_image"
                    },
                )
                self.assertEqual(
                    aj._spec_is_valid(j, "gfx950", dtype),
                    aj._spec_is_valid(sib, "gfx950", dtype),
                    i.label(),
                )

    def test_hash_of_plain_identities_is_unchanged(self):
        aj, jobs = self._jobs("fp32")
        plain = next(j.identity for j in jobs if not j.identity.x_halo_image)
        self.assertNotEqual(
            plain.stable_hash(), replace(plain, x_halo_image=True).stable_hash()
        )

    def test_offered_only_where_taps_reuse_each_element(self):
        from kernels.conv.kernel_identity import identity_supports_problem

        aj, jobs = self._jobs("fp32")
        i = next(j.identity for j in jobs if j.identity.x_halo_image)
        ok, why = identity_supports_problem(i, _P3W, i.llvm_flavor)
        self.assertTrue(ok, why)
        thin = replace(_P3W, Z=1, Y=1, X=1, pD=0, pH=0, pW=0)
        ok, why = identity_supports_problem(i, thin, i.llvm_flavor)
        self.assertFalse(ok)
        self.assertIn("filter taps per input element", why)


@unittest.skipUnless(not wc._SKIP_REASON and wc.GPU_ARCH == "gfx950", "gfx950 GPU")
class TestXHaloGpu(unittest.TestCase):
    @staticmethod
    def _run_pad(x, p, spec):
        from rocke import compile_kernel
        from rocke.runtime.hip_module import Runtime
        from rocke.runtime.launcher import KernelLauncher, LaunchConfig

        art = compile_kernel(build_conv_halo_pad(spec), arch="gfx950")
        launcher = KernelLauncher(
            hsaco=art.hsaco,
            kernel_name=art.kernel_name,
            signature=halo_pad_signature(spec),
        )
        x = np.ascontiguousarray(x, dtype=np.float32)
        ws_bytes = halo_image_nbytes(p)
        out = np.empty(ws_bytes // 4, dtype=np.float32)
        rt = Runtime()
        src, ws = rt.alloc(x.nbytes), rt.alloc(ws_bytes)
        try:
            rt.memcpy_h2d(src, (ctypes.c_uint8 * x.nbytes).from_buffer(x), x.nbytes)
            rt.memset(ws, 0x7F, ws_bytes)
            launcher(
                halo_pad_launch_values(p, int(src), int(ws), x.nbytes, ws_bytes),
                config=LaunchConfig(
                    grid=halo_pad_problem_grid(p),
                    block=(spec.block_size, 1, 1),
                    fence=True,
                ),
            )
            rt.memcpy_d2h(
                (ctypes.c_uint8 * out.nbytes).from_buffer(out), ws, out.nbytes
            )
        finally:
            rt.free(src)
            rt.free(ws)
        return out

    @staticmethod
    def _padded(X, p):
        import torch.nn.functional as F

        if p.is_3d:
            return F.pad(X, (0, 0, p.pW, p.pW, p.pH, p.pH, p.pD, p.pD))
        return F.pad(X, (0, 0, p.pW, p.pW, p.pH, p.pH))

    def test_pad_kernel(self):
        from tests.test_conv_tf32_presplit import image_reference

        for p in (_P3, _P2, replace(_P3, C=12, pD=2, pH=0, Di=3)):
            X, _, _ = wc._tf32_tensors(p)
            xp = self._padded(X, p).numpy().reshape(-1)
            for group in (0, 1, 2, 4):
                with self.subTest(C=p.C, d=p.is_3d, group=group):
                    if group and p.C % group:
                        continue
                    spec = halo_pad_spec_for(p.C, group)
                    got = self._run_pad(X.numpy(), p, spec)
                    if group:
                        want = image_reference(xp, group).view(np.float32)
                        # the image carries xp.size elements of 4 bytes
                        got = got[: xp.size]
                    else:
                        want = xp
                    n = min(len(want), len(got))
                    self.assertTrue(
                        np.array_equal(
                            got[:n].view(np.uint32), want[:n].view(np.uint32)
                        )
                    )
                    self.assertGreaterEqual(len(got), xp.size)

    def test_conv_bit_exact(self):
        import torch

        ov = dict(prefetch_global_regs=True, unroll_k=True)
        cases = (
            (_P3, "fp32", dict(prefetch_addr=True)),
            (_P3, "fp32", dict(ov, xcd_tile_order=True)),
            (_P3, "fp32", dict(split_k=3, two_stage=True, prefetch_global_regs=True,
                               pipeline="compv3")),
            (_P2, "fp32", dict(prefetch_addr=True)),
            # several images whose reduction (N * Ho * Wo) is not a multiple of
            # tile_k: K tiles cross the batch boundary, 2-D and 3-D
            (replace(_P2, N=3, Hi=5, Wi=19), "fp32", dict(prefetch_addr=True)),
            (replace(_P3, N=3, Di=3, Hi=5, Wi=19), "fp32", dict(prefetch_addr=True)),
            (replace(_P3, sD=2, sH=2, sW=2, Di=7, Hi=7, Wi=37), "fp32",
             dict(prefetch_addr=True)),
            (_P3R, "fp32", dict(split_k=3, two_stage=True, prefetch_addr=True)),
            (_P3R, "fp32", dict(ov)),
            (_P3RW, "tf32", dict(ov, split_k=2, tile_k=32, atom=(32, 16))),
            (_P3W, "tf32", dict(prefetch_addr=True, tile_k=32, atom=(32, 16))),
            (_P3W, "tf32", dict(ov, xcd_tile_order=True, tile_k=32, atom=(32, 16))),
        )  # fmt: skip
        for p, dt, knobs in cases:
            with self.subTest(dt=dt, knobs=knobs, is_3d=p.is_3d):
                kn = dict(knobs)
                if dt == "tf32":
                    kn["data"] = ConvDataSpec("fp32", "fp32", "fp32", mma_dtype="tf32")
                spec = _spec(p, **kn)
                if dt == "tf32":
                    spec = replace(spec, tf32_global_presplit_b=True)
                halo = replace(spec, problem=halo_problem(p), x_halo_image=True)
                X, dY, dW = wc._tf32_tensors(p)
                want, _ = wc._run_tf32(spec, wc.GPU_ARCH, tensors=(X, dY, dW))
                got, _ = wc._run_tf32(
                    halo, wc.GPU_ARCH, tensors=(self._padded(X, p).contiguous(), dY, dW)
                )
                self.assertTrue(
                    torch.equal(got.view(torch.int32), want.view(torch.int32)),
                    "halo-image dW differs from the plain-image kernel",
                )
                if dt == "fp32":
                    # and both are dW (K tiles that cross an image boundary
                    # included), not just equal to each other
                    ref = wc._wgrad_reference_nd(X, dY, p)
                    torch.testing.assert_close(
                        got.reshape(ref.shape).cpu(), ref.cpu(), rtol=1e-4, atol=1e-3
                    )


if __name__ == "__main__":
    unittest.main()
