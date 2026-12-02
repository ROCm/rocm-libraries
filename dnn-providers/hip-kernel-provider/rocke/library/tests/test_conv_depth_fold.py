# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Host-side gate for the depth fold (``fold_depth``): a pointwise 3-D
convolution is the 2-D convolution of height ``D * H``, in all three
directions, on the same bytes.

No GPU and no comgr: the fold's arithmetic against a 3-D torch reference on
the CPU (when torch is installed) and the shapes that must refuse.
"""

from __future__ import annotations

import importlib.util
import unittest

_HAS_TORCH = importlib.util.find_spec("torch") is not None


def _problem(**kw):
    from kernels.common._conv_implicit_gemm_common import ConvProblem

    base = dict(
        N=2,
        Hi=5,
        Wi=6,
        C=4,
        K=3,
        Y=1,
        X=1,
        Di=4,
        Z=1,
        sD=1,
        pD=0,
        dD=1,
    )
    base.update(kw)
    return ConvProblem(**base)


class DepthFoldShape(unittest.TestCase):
    def test_folds_depth_into_height(self):
        from kernels.common.conv_implicit_gemm_dgrad import fold_depth

        p = _problem()
        q = fold_depth(p)
        self.assertFalse(q.is_3d)
        self.assertEqual((q.Hi, q.Wi, q.C, q.K, q.N), (4 * 5, 6, 4, 3, 2))
        self.assertEqual((q.Ho, q.Wo), (p.Do * p.Ho, p.Wo))
        self.assertEqual(q.M, p.M)
        self.assertEqual(q.flops, p.flops)
        self.assertTrue(q.is_pointwise)

    def test_a_2d_problem_is_returned_as_is(self):
        from kernels.common.conv_implicit_gemm_dgrad import fold_depth

        q = _problem(Di=None, Z=None, sD=None, pD=None, dD=None)
        self.assertIs(fold_depth(q), q)

    def test_dilation_of_a_one_tap_filter_is_irrelevant(self):
        from kernels.common.conv_implicit_gemm_dgrad import fold_depth

        self.assertFalse(fold_depth(_problem(dD=2, dH=3, dW=2)).is_3d)

    def test_refuses_what_couples_planes_or_changes_the_layout(self):
        from kernels.common.conv_implicit_gemm_dgrad import (
            depth_fold_applies,
            fold_depth,
        )

        for kw in (
            dict(Z=3, pD=1),  # a deeper filter
            dict(Z=3),
            dict(sD=2),  # depth stride
            dict(pD=1),  # depth padding
            dict(sH=2),  # any stride or padding changes the output extents
            dict(sW=2),
            dict(pH=1),
            dict(pW=1),
            dict(Y=3, pH=1),
            dict(X=3, pW=1),
            dict(C=4, K=4, groups=2),  # grouped
        ):
            p = _problem(**kw)
            self.assertFalse(depth_fold_applies(p), kw)
            self.assertIs(fold_depth(p), p, kw)


class DepthFoldLaunchProblem(unittest.TestCase):
    """The benchmark launches the fold only when asked to."""

    def test_launch_problem_folds_on_request(self):
        from benchmarks.common.benchmark_implicit_gemm_conv import _launch_problem
        from kernels.common.conv_implicit_gemm_dgrad import fold_depth

        p = _problem()
        for direction in ("fwd", "dgrad", "wgrad"):
            self.assertIs(_launch_problem(direction, p), p)
            self.assertEqual(
                _launch_problem(direction, p, depth_fold=True), fold_depth(p)
            )
        deep = _problem(Z=3, pD=1, Y=3, X=3, pH=1, pW=1)
        self.assertIs(_launch_problem("fwd", deep, depth_fold=True), deep)


@unittest.skipUnless(_HAS_TORCH, "torch is optional")
class DepthFoldNumbers(unittest.TestCase):
    """The folded 2-D convolution is the 3-D reference, element for element."""

    def _tensors(self, p, seed):
        import torch

        g = torch.Generator().manual_seed(seed)
        x = torch.randn(p.N, p.Di, p.Hi, p.Wi, p.C, generator=g, dtype=torch.float64)
        w = torch.randn(p.K, 1, 1, 1, p.C, generator=g, dtype=torch.float64)
        dy = torch.randn(p.N, p.Do, p.Ho, p.Wo, p.K, generator=g, dtype=torch.float64)
        return x, w, dy

    def test_all_three_directions(self):
        import torch
        import torch.nn.functional as F

        from kernels.common.conv_implicit_gemm_dgrad import fold_depth

        for kw in (
            dict(),
            dict(N=1, Di=1, Hi=3, Wi=3, C=1, K=5),
            dict(N=3, Di=7, Hi=2, Wi=9, C=8, K=2),
        ):
            p = _problem(**kw)
            q = fold_depth(p)
            x, w, dy = self._tensors(p, seed=7)

            # 3-D reference (NCDHW through torch).
            x3 = x.permute(0, 4, 1, 2, 3).contiguous()
            w3 = w.permute(0, 4, 1, 2, 3).contiguous()
            dy3 = dy.permute(0, 4, 1, 2, 3).contiguous()
            y_ref = F.conv3d(x3, w3)
            dx_ref = torch.nn.grad.conv3d_input(x3.shape, w3, dy3)
            dw_ref = torch.nn.grad.conv3d_weight(x3, w3.shape, dy3)

            # The same flat NDHWC bytes, read as the 2-D problem's NHWC.
            x2 = x.reshape(q.N, q.Hi, q.Wi, q.C).permute(0, 3, 1, 2).contiguous()
            w2 = w.reshape(q.K, q.Y, q.X, q.C).permute(0, 3, 1, 2).contiguous()
            dy2 = dy.reshape(q.N, q.Ho, q.Wo, q.K).permute(0, 3, 1, 2).contiguous()
            y2 = F.conv2d(x2, w2)
            dx2 = torch.nn.grad.conv2d_input(x2.shape, w2, dy2)
            dw2 = torch.nn.grad.conv2d_weight(x2, w2.shape, dy2)

            def flat3(t):  # NCDHW -> flat NDHWC
                return t.permute(0, 2, 3, 4, 1).reshape(-1)

            def flat2(t):  # NCHW -> flat NHWC
                return t.permute(0, 2, 3, 1).reshape(-1)

            torch.testing.assert_close(flat2(y2), flat3(y_ref))
            torch.testing.assert_close(flat2(dx2), flat3(dx_ref))
            torch.testing.assert_close(flat2(dw2), flat3(dw_ref))


if __name__ == "__main__":
    unittest.main()
