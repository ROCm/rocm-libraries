# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Gate for the depth-folded dgrad of a one-channel 3x3x3 convolution.

Host side (no GPU, no comgr): the fold's arithmetic against torch's 3-D
reference -- the 2-D stem dgrad over ``N * D`` planes of ``Z`` channels plus
the depth overlap-add -- and the shapes that must refuse (a different channel
count, groups, filter depth, depth stride, padding or dilation, a 2-D problem).
``GpuNumericsTest`` runs the two helper kernels against numpy.
"""

from __future__ import annotations

import ctypes
import importlib.util
import unittest

import numpy as np

_HAS_TORCH = importlib.util.find_spec("torch") is not None


def _problem(**kw):
    from kernels.common._conv_implicit_gemm_common import ConvProblem

    base = dict(
        N=2,
        Hi=6,
        Wi=7,
        C=1,
        K=4,
        Y=3,
        X=3,
        pH=1,
        pW=1,
        Di=5,
        Z=3,
        sD=1,
        pD=1,
        dD=1,
    )
    base.update(kw)
    return ConvProblem(**base)


def _overlap_add_reference(z: np.ndarray, n: int, depth: int, pix: int) -> np.ndarray:
    """dX[n, d, p] = sum over taps t of Z[n * D + d + 1 - t, p, t] in range."""
    z = z.reshape(n, depth, pix, 3)
    dx = np.zeros((n, depth, pix), dtype=z.dtype)
    for t in range(3):
        for d in range(depth):
            e = d + 1 - t
            if 0 <= e < depth:
                dx[:, d] += z[:, e, :, t]
    return dx.reshape(-1)


def _gather_reference(x: np.ndarray, n: int, depth: int, pix: int) -> np.ndarray:
    """X'[n * D + d, p, t] = X[n, d + t - 1, p], zero outside the volume."""
    x = x.reshape(n, depth, pix)
    xs = np.zeros((n, depth, pix, 3), dtype=x.dtype)
    for t in range(3):
        for d in range(depth):
            e = d + t - 1
            if 0 <= e < depth:
                xs[:, d, :, t] = x[:, e]
    return xs.reshape(-1)


class DepthFoldDgradShape(unittest.TestCase):
    def test_folds_depth_into_the_batch_and_the_taps_into_channels(self):
        from kernels.common.conv_dgrad_depth_fold import dgrad_depth_fold_problem

        p = _problem()
        q = dgrad_depth_fold_problem(p)
        self.assertFalse(q.is_3d)
        self.assertEqual((q.N, q.C, q.K, q.Hi, q.Wi), (2 * 5, 3, 4, 6, 7))
        self.assertEqual((q.Y, q.X, q.pH, q.pW, q.sH, q.sW), (3, 3, 1, 1, 1, 1))
        self.assertEqual((q.Ho, q.Wo), (p.Ho, p.Wo))

    def test_refuses_what_does_not_fold(self):
        from kernels.common.conv_dgrad_depth_fold import (
            dgrad_depth_fold_problem,
            dgrad_depth_fold_reason,
        )

        self.assertIsNone(dgrad_depth_fold_reason(_problem()))
        for kw in (
            dict(C=2, K=4),  # more than one channel
            dict(C=2, K=4, groups=2),  # grouped
            dict(Z=1, pD=0),  # a pointwise depth
            dict(Z=5, pD=2),  # a deeper filter
            dict(sD=2),  # depth stride
            dict(pD=0),  # no depth padding
            dict(pD=2),  # more depth padding
            dict(dD=2),  # depth dilation
        ):
            p = _problem(**kw)
            with self.subTest(**kw):
                self.assertIsNotNone(dgrad_depth_fold_reason(p))
                with self.assertRaises(ValueError):
                    dgrad_depth_fold_problem(p)
        flat = _problem(Di=None, Z=None, sD=None, pD=None, dD=None)
        self.assertIsNotNone(dgrad_depth_fold_reason(flat))


@unittest.skipUnless(_HAS_TORCH, "torch is optional")
class DepthFoldDgradNumbers(unittest.TestCase):
    """The folded plan is the 3-D dgrad, element for element."""

    def test_matches_the_3d_reference(self):
        import torch

        from kernels.common.conv_dgrad_depth_fold import dgrad_depth_fold_problem

        for kw in (
            dict(),
            dict(Di=1),  # one plane: only the middle tap
            dict(Di=2, N=3),
            dict(Hi=5, Wi=9, K=7, Di=6),
            dict(pH=0, pW=0, Hi=8, Wi=8),
            dict(sH=2, sW=2, Hi=9, Wi=9),
        ):
            p = _problem(**kw)
            q = dgrad_depth_fold_problem(p)
            g = torch.Generator().manual_seed(11)
            dy = torch.randn(
                p.N, p.Do, p.Ho, p.Wo, p.K, generator=g, dtype=torch.float64
            )
            w = torch.randn(p.K, 3, p.Y, p.X, 1, generator=g, dtype=torch.float64)

            ref = torch.nn.grad.conv3d_input(
                (p.N, 1, p.Di, p.Hi, p.Wi),
                w.permute(0, 4, 1, 2, 3).contiguous(),
                dy.permute(0, 4, 1, 2, 3).contiguous(),
                stride=(p.sD, p.sH, p.sW),
                padding=(p.pD, p.pH, p.pW),
            )  # N, 1, D, H, W
            ref = ref.reshape(-1).numpy()

            # The weight pass: W[k, d, y, x] -> W'[k, y, x, d].
            wt = w.reshape(p.K, 3, p.Y, p.X).permute(0, 2, 3, 1).contiguous()
            # The 2-D stem dgrad over N * D planes of 3 channels (same bytes as dY).
            dy2 = dy.reshape(q.N, q.Ho, q.Wo, q.K).permute(0, 3, 1, 2).contiguous()
            z = torch.nn.grad.conv2d_input(
                (q.N, q.C, q.Hi, q.Wi),
                wt.permute(0, 3, 1, 2).contiguous(),
                dy2,
                stride=(q.sH, q.sW),
                padding=(q.pH, q.pW),
            )  # N * D, 3, H, W
            z = z.permute(0, 2, 3, 1).contiguous().reshape(-1).numpy()
            got = _overlap_add_reference(z, p.N, p.Di, p.Hi * p.Wi)
            with self.subTest(**kw):
                np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-10)


@unittest.skipUnless(_HAS_TORCH, "torch is optional")
class DepthFoldFwdNumbers(unittest.TestCase):
    """The folded forward (gather + 2-D stem forward) is the 3-D forward."""

    def test_matches_the_3d_reference(self):
        import torch

        from kernels.common.conv_dgrad_depth_fold import fwd_depth_fold_problem

        for kw in (
            dict(),
            dict(Di=1),
            dict(Di=2, N=3),
            dict(Hi=5, Wi=9, K=7, Di=6),
            dict(pH=0, pW=0, Hi=8, Wi=8),
            dict(sH=2, sW=2, Hi=9, Wi=9),
        ):
            p = _problem(**kw)
            q = fwd_depth_fold_problem(p)
            g = torch.Generator().manual_seed(5)
            x = torch.randn(p.N, p.Di, p.Hi, p.Wi, 1, generator=g, dtype=torch.float64)
            w = torch.randn(p.K, 3, p.Y, p.X, 1, generator=g, dtype=torch.float64)
            ref = torch.nn.functional.conv3d(
                x.permute(0, 4, 1, 2, 3).contiguous(),
                w.permute(0, 4, 1, 2, 3).contiguous(),
                stride=(p.sD, p.sH, p.sW),
                padding=(p.pD, p.pH, p.pW),
            )  # N, K, D, H, W
            ref = ref.permute(0, 2, 3, 4, 1).reshape(-1).numpy()

            xs = _gather_reference(x.reshape(-1).numpy(), p.N, p.Di, p.Hi * p.Wi)
            xs = torch.from_numpy(xs).reshape(q.N, q.Hi, q.Wi, q.C)
            wt = w.reshape(p.K, 3, p.Y, p.X).permute(0, 2, 3, 1).contiguous()
            y = torch.nn.functional.conv2d(
                xs.permute(0, 3, 1, 2).contiguous(),
                wt.permute(0, 3, 1, 2).contiguous(),
                stride=(q.sH, q.sW),
                padding=(q.pH, q.pW),
            )  # N * D, K, Ho, Wo
            got = y.permute(0, 2, 3, 1).reshape(-1).numpy()
            with self.subTest(**kw):
                np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-10)


class DepthFoldSweepCache(unittest.TestCase):
    """The sweep's depth-fold plans come from the cache and compile nothing."""

    def _cache(self):
        import tempfile
        from pathlib import Path

        from benchmarks.common.kernel_cache import KernelCache

        return KernelCache(Path(tempfile.mkdtemp()), "gfx950")

    def test_helpers_missing_from_cache_skip_without_compiling(self):
        from unittest import mock

        from benchmarks.common import direct_kernel_sweep as dks

        with mock.patch(
            "kernels.common.conv_dgrad_depth_fold.compile_depth_fold",
            side_effect=AssertionError("must not compile"),
        ):
            plans, rejected = dks.depth_fold_dgrad_plans(
                self._cache(), _problem(), "fp32", "gfx950"
            )
        self.assertEqual((plans, rejected), ([], []))

    def test_only_fp32_storage_folds(self):
        from benchmarks.common import direct_kernel_sweep as dks

        cache = self._cache()
        for kind in dks._DEPTH_FOLD_KINDS:
            cache.put_blob(dks._depth_fold_blob_key(kind, "gfx950"), b"x", kind)
        for dtype in ("fp16", "bf16"):
            self.assertEqual(
                dks.depth_fold_dgrad_plans(cache, _problem(), dtype, "gfx950"),
                ([], []),
            )
        self.assertIsNotNone(dks._depth_fold_hsaco(cache, "weights", "gfx950"))


class DepthFoldKernelBuild(unittest.TestCase):
    def test_kernels_build_and_validate(self):
        from kernels.common.conv_dgrad_depth_fold import (
            DEPTH_FOLD_KINDS,
            DgradDepthFoldSpec,
            build_conv_dgrad_depth_fold,
            depth_fold_overlap_add_grid,
            depth_fold_signature,
            depth_fold_weights_grid,
        )

        for kind in DEPTH_FOLD_KINDS:
            spec = DgradDepthFoldSpec(kind=kind)
            k = build_conv_dgrad_depth_fold(spec)
            self.assertIn(kind, k.name)
            names = [e["name"] for e in depth_fold_signature(spec)]
            self.assertEqual(names[2:][-2:], [names[-2], names[-1]])
        self.assertEqual(
            depth_fold_weights_grid(DgradDepthFoldSpec(kind="weights"), 257), (2, 1, 1)
        )
        self.assertEqual(
            depth_fold_overlap_add_grid(DgradDepthFoldSpec(), 2, 7, 513), (3, 7, 2)
        )
        with self.assertRaises(ValueError):
            build_conv_dgrad_depth_fold(DgradDepthFoldSpec(block_size=96))
        with self.assertRaises(ValueError):
            build_conv_dgrad_depth_fold(DgradDepthFoldSpec(kind="other"))


def _gpu_skip() -> str:
    """Why the helper-kernel launches cannot run here, or ``""``."""
    if not _HAS_TORCH:
        return "torch is optional"
    from rocke.runtime.hip_module import get_device_arch

    try:
        arch = get_device_arch(0)
    except Exception as exc:  # noqa: BLE001 -- no device or runtime
        return f"no GPU ({exc})"
    return "" if arch == "gfx950" else f"needs gfx950 (got {arch!r})"


@unittest.skipIf(_gpu_skip(), _gpu_skip())
class GpuNumericsTest(unittest.TestCase):
    def _launch(self, spec, grid, names, values, src, out_elems):
        from rocke import compile_kernel
        from rocke.runtime.hip_module import Runtime
        from rocke.runtime.launcher import KernelLauncher, LaunchConfig

        from kernels.common.conv_dgrad_depth_fold import (
            build_conv_dgrad_depth_fold,
            depth_fold_signature,
        )

        art = compile_kernel(build_conv_dgrad_depth_fold(spec), arch="gfx950")
        launcher = KernelLauncher(
            hsaco=art.hsaco,
            kernel_name=art.kernel_name,
            signature=depth_fold_signature(spec),
        )
        src = np.ascontiguousarray(src, dtype=np.float32)
        out = np.full(out_elems, np.nan, dtype=np.float32)
        rt = Runtime()
        a, d = rt.alloc(src.nbytes), rt.alloc(out.nbytes)
        try:
            rt.memcpy_h2d(a, (ctypes.c_uint8 * src.nbytes).from_buffer(src), src.nbytes)
            rt.memset(d, 0xFF, out.nbytes)
            launcher(
                {**values, names[0]: int(a), names[1]: int(d)},
                config=LaunchConfig(
                    grid=grid, block=(spec.block_size, 1, 1), fence=True
                ),
            )
            rt.memcpy_d2h(
                (ctypes.c_uint8 * out.nbytes).from_buffer(out), d, out.nbytes
            )
        finally:
            rt.free(a)
            rt.free(d)
        return out

    def test_weight_transpose(self):
        from kernels.common.conv_dgrad_depth_fold import (
            DgradDepthFoldSpec,
            depth_fold_weights_grid,
        )

        spec = DgradDepthFoldSpec(kind="weights", block_size=64)
        for k, y, x in ((32, 3, 3), (5, 3, 1), (1, 1, 3)):
            rng = np.random.default_rng(k)
            w = rng.standard_normal((k, 3, y, x)).astype(np.float32)
            n = w.size
            got = self._launch(
                spec,
                depth_fold_weights_grid(spec, n),
                ("w_ptr", "wt_ptr"),
                {
                    "elems": n,
                    "taps": 3,
                    "yx": y * x,
                    "w_bytes": 4 * n,
                    "wt_bytes": 4 * n,
                },
                w,
                n,
            )
            np.testing.assert_array_equal(
                got, w.transpose(0, 2, 3, 1).reshape(-1), err_msg=f"{k}x{y}x{x}"
            )

    def test_gather(self):
        from kernels.common.conv_dgrad_depth_fold import (
            DgradDepthFoldSpec,
            depth_fold_overlap_add_grid,
        )

        spec = DgradDepthFoldSpec(kind="gather", block_size=128)
        for n, depth, pix in ((2, 5, 130), (1, 1, 7), (3, 2, 256)):
            x = np.random.default_rng(depth).standard_normal(n * depth * pix)
            x = x.astype(np.float32)
            got = self._launch(
                spec,
                depth_fold_overlap_add_grid(spec, n, depth, pix),
                ("x_ptr", "xs_ptr"),
                {
                    "pix": pix,
                    "depth": depth,
                    "x_bytes": x.nbytes,
                    "xs_bytes": 3 * x.nbytes,
                },
                x,
                3 * n * depth * pix,
            )
            np.testing.assert_array_equal(
                got, _gather_reference(x, n, depth, pix), err_msg=f"{n}x{depth}x{pix}"
            )

    def test_overlap_add(self):
        from kernels.common.conv_dgrad_depth_fold import (
            DgradDepthFoldSpec,
            depth_fold_overlap_add_grid,
        )

        spec = DgradDepthFoldSpec(kind="overlap_add", block_size=128)
        for n, depth, pix in ((2, 5, 130), (1, 1, 7), (3, 2, 256)):
            z = np.random.default_rng(depth).standard_normal(n * depth * pix * 3)
            z = z.astype(np.float32)
            got = self._launch(
                spec,
                depth_fold_overlap_add_grid(spec, n, depth, pix),
                ("z_ptr", "dx_ptr"),
                {
                    "pix": pix,
                    "depth": depth,
                    "z_bytes": z.nbytes,
                    "dx_bytes": 4 * n * depth * pix,
                },
                z,
                n * depth * pix,
            )
            np.testing.assert_allclose(
                got,
                _overlap_add_reference(z, n, depth, pix),
                rtol=1e-6,
                atol=1e-6,
                err_msg=f"{n}x{depth}x{pix}",
            )


if __name__ == "__main__":
    unittest.main()
