# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Stride-1 dgrad through the forward kernels (``--dgrad-via-fwd``), host side.

* the flipped forward problem of a dgrad problem and the problems it refuses;
* the identity it relies on: dX equals the forward convolution of dY with the
  filter the weight-flip kernel writes (NumPy, float64, groups, padding,
  dilation, rectangular and 5x5 filters);
* the weight-flip kernel (``conv_dgrad_weight_flip``): spec validation, name,
  grid, signature, the AOT aux name and the targets that cache it;
* with ``rocke_library_engine``: the C++ validator, grid and support check
  match Python's, and both engines lower the same ``.ll`` on every RDNA4
  target.

The byte-level parity is gated by ``tests/parity/conv_dgrad_weight_flip_emit``;
the GPU numerics are in ``test_conv_dgrad_via_fwd_gpu.py``.
"""

from __future__ import annotations

import importlib.util
import unittest

import numpy as np

from benchmarks.common import benchmark_implicit_gemm_conv as B
from kernels.common._conv_implicit_gemm_common import ConvProblem
from kernels.common.conv_dgrad_weight_flip import (
    DgradWeightFlipSpec,
    build_conv_dgrad_weight_flip,
    dgrad_weight_flip_grid,
    dgrad_weight_flip_signature,
    dgrad_weight_flip_supported,
)

_HAS_ENGINE = importlib.util.find_spec("rocke_library_engine") is not None
_RDNA4 = ("gfx1200", "gfx1201", "gfx12-generic")


def flip_like_kernel(w: np.ndarray, groups: int) -> np.ndarray:
    """W [G*kpg][Y][X][cpg] -> W' [G*cpg][Y][X][kpg], as the kernel writes it."""
    K, Y, X, cpg = w.shape
    kpg = K // groups
    w = w.reshape(groups, kpg, Y, X, cpg)[:, :, ::-1, ::-1, :]
    return np.ascontiguousarray(w.transpose(0, 4, 2, 3, 1)).reshape(
        groups * cpg, Y, X, kpg
    )


def conv_fwd_s1(x: np.ndarray, w: np.ndarray, p: ConvProblem) -> np.ndarray:
    """Stride-1 forward: Y [N][Ho][Wo][K] of X [N][Hi][Wi][C], W [K][Y][X][cpg]."""
    kpg = p.K // p.groups
    xp = np.zeros((p.N, p.Hi + 2 * p.pH, p.Wi + 2 * p.pW, p.C))
    xp[:, p.pH : p.pH + p.Hi, p.pW : p.pW + p.Wi] = x
    y = np.zeros((p.N, p.Ho, p.Wo, p.K))
    for g in range(p.groups):
        cs, ks = slice(g * p.cpg, (g + 1) * p.cpg), slice(g * kpg, (g + 1) * kpg)
        for r in range(p.Y):
            for s in range(p.X):
                win = xp[:, r * p.dH : r * p.dH + p.Ho, s * p.dW : s * p.dW + p.Wo, cs]
                y[..., ks] += win @ w[ks, r, s, :].T
    return y


def conv_dgrad_s1(dy: np.ndarray, w: np.ndarray, p: ConvProblem) -> np.ndarray:
    """Stride-1 dgrad by scatter: dX [N][Hi][Wi][C] of dY [N][Ho][Wo][K]."""
    kpg = p.K // p.groups
    dxp = np.zeros((p.N, p.Hi + 2 * p.pH, p.Wi + 2 * p.pW, p.C))
    for g in range(p.groups):
        cs, ks = slice(g * p.cpg, (g + 1) * p.cpg), slice(g * kpg, (g + 1) * kpg)
        for r in range(p.Y):
            for s in range(p.X):
                dxp[:, r * p.dH : r * p.dH + p.Ho, s * p.dW : s * p.dW + p.Wo, cs] += (
                    dy[..., ks] @ w[ks, r, s, :]
                )
    return dxp[:, p.pH : p.pH + p.Hi, p.pW : p.pW + p.Wi]


class TestViaFwdProblem(unittest.TestCase):
    def test_problem_mapping(self):
        p = ConvProblem(N=2, Hi=13, Wi=11, C=40, K=48, Y=3, X=3, pH=1, pW=1)
        q = B._dgrad_via_fwd_problem(p)
        self.assertEqual((q.C, q.K, q.Hi, q.Wi, q.pH, q.pW), (48, 40, 13, 11, 1, 1))
        self.assertEqual((q.Ho, q.Wo), (p.Hi, p.Wi))
        d = ConvProblem(N=1, Hi=17, Wi=15, C=32, K=64, Y=3, X=3, pH=2, pW=2, dH=2, dW=2)
        q = B._dgrad_via_fwd_problem(d)
        self.assertEqual((q.pH, q.pW, q.dH, q.dW), (2, 2, 2, 2))

    def test_refused(self):
        base = dict(N=1, Hi=16, Wi=16, C=32, K=32, Y=3, X=3, pH=1, pW=1)
        for kw in (dict(sH=2, sW=2), dict(pH=3), dict(C=36), dict(K=44)):
            with self.subTest(**kw):
                p = ConvProblem(**{**base, **kw})
                self.assertIsNone(B._dgrad_via_fwd_problem(p))

    def test_identity_matches_dgrad(self):
        rng = np.random.default_rng(0)
        for groups, pad, dil, (Y, X) in (
            (1, 1, 1, (3, 3)),
            (2, 1, 1, (3, 3)),
            (1, 2, 2, (3, 3)),
            (1, 0, 1, (3, 1)),
            (1, 2, 1, (5, 5)),
        ):
            with self.subTest(groups=groups, pad=pad, dil=dil, filt=(Y, X)):
                p = ConvProblem(
                    N=2, Hi=9, Wi=8, C=16, K=32, Y=Y, X=X, pH=pad,
                    pW=0 if X == 1 else pad, dH=dil, dW=dil, groups=groups,
                )  # fmt: skip
                q = B._dgrad_via_fwd_problem(p)
                self.assertIsNotNone(q)
                w = rng.standard_normal((p.K, Y, X, p.cpg))
                dy = rng.standard_normal((p.N, p.Ho, p.Wo, p.K))
                ref = conv_dgrad_s1(dy, w, p)
                out = conv_fwd_s1(dy, flip_like_kernel(w, groups), q)
                np.testing.assert_allclose(out, ref, rtol=1e-12, atol=1e-12)

    def test_flat_index_map_matches_tensor_form(self):
        """The kernel's flat index map (W [G][kpg][T][cpg] -> W' [G][cpg][T][kpg],
        tap t written to T - 1 - t) is the tensor flip above."""
        groups, kpg, cpg, Y, X = 2, 8, 16, 3, 2
        taps = Y * X
        w = np.arange(groups * kpg * taps * cpg, dtype=np.int64)
        flat = np.empty_like(w)
        for g in range(groups):
            for k in range(kpg):
                for t in range(taps):
                    for c in range(cpg):
                        src = ((g * kpg + k) * taps + t) * cpg + c
                        dst = ((g * cpg + c) * taps + (taps - 1 - t)) * kpg + k
                        flat[dst] = w[src]
        tensor = flip_like_kernel(w.reshape(groups * kpg, Y, X, cpg), groups)
        np.testing.assert_array_equal(flat, tensor.reshape(-1))


class TestWeightFlipKernel(unittest.TestCase):
    def test_spec(self):
        self.assertEqual(
            DgradWeightFlipSpec().kernel_name(), "conv_dgrad_wflip_b64_b16"
        )
        for bs in (32, 64, 128, 256):
            DgradWeightFlipSpec(block_size=bs).validate()
        for bs in (0, 48, 512):
            with self.assertRaisesRegex(
                ValueError, r"block_size must be 32, 64, 128 or 256 \(got"
            ):
                DgradWeightFlipSpec(block_size=bs).validate()

    def test_supported(self):
        self.assertTrue(dgrad_weight_flip_supported(16, 8))
        self.assertFalse(dgrad_weight_flip_supported(12, 16))
        self.assertFalse(dgrad_weight_flip_supported(16, 4))

    def test_grid_and_signature(self):
        spec = DgradWeightFlipSpec()
        self.assertEqual(dgrad_weight_flip_grid(spec, 2, 1024, 512, 9), (2, 64, 18))
        self.assertEqual(dgrad_weight_flip_grid(spec, 1, 8, 8, 1), (1, 1, 1))
        names = [e["name"] for e in dgrad_weight_flip_signature(spec)]
        self.assertEqual(
            names, ["w_ptr", "wt_ptr", "kpg", "cpg", "taps", "w_bytes", "wt_bytes"]
        )

    def test_builds_on_rdna4(self):
        for arch in _RDNA4:
            k = build_conv_dgrad_weight_flip(DgradWeightFlipSpec(), arch=arch)
            self.assertEqual(k.name, "conv_dgrad_wflip_b64_b16")

    def test_aux_targets(self):
        self.assertEqual(B.DGRAD_VIA_FWD_ARCHS, _RDNA4)
        self.assertEqual(B._DGRAD_WFLIP_AUX, "dgrad_wflip_b16")

    def test_via_fwd_label(self):
        calls = []
        run, label = B._via_fwd_bound(
            (lambda: calls.append("fwd"), "fwd-implicit_gemm-fp16-2d-t64"),
            lambda: calls.append("flip"),
        )
        self.assertEqual(label, "dgrad-viafwd-implicit_gemm-fp16-2d-t64")
        run()
        self.assertEqual(calls, ["flip", "fwd"])


@unittest.skipUnless(
    _HAS_ENGINE, "rocke_library_engine (the conv C++ extension) is not built"
)
class TestWeightFlipCrossEngine(unittest.TestCase):
    def setUp(self):
        import rocke_library_engine

        from kernels.conv.engine_bridge import conv_dgrad_weight_flip_spec_to_dict

        self.eng = rocke_library_engine
        self.to_dict = conv_dgrad_weight_flip_spec_to_dict

    def test_validator_matches(self):
        for bs in (16, 32, 48, 64, 128, 256, 512):
            spec = DgradWeightFlipSpec(block_size=bs)
            try:
                spec.validate()
                py = (True, "ok")
            except ValueError as e:
                py = (False, str(e))
            cpp = self.eng.conv_dgrad_weight_flip_is_valid_spec(
                self.to_dict(spec), "gfx1201"
            )
            self.assertEqual(tuple(cpp), py)

    def test_grid_and_support_match(self):
        for bs in (32, 64, 256):
            spec = DgradWeightFlipSpec(block_size=bs)
            d = self.to_dict(spec)
            for g, kpg, cpg, taps in (
                (1, 8, 8, 1),
                (2, 1024, 512, 9),
                (3, 520, 64, 25),
            ):
                self.assertEqual(
                    tuple(self.eng.conv_dgrad_weight_flip_grid(d, g, kpg, cpg, taps)),
                    dgrad_weight_flip_grid(spec, g, kpg, cpg, taps),
                )
        for kpg, cpg in ((8, 8), (12, 16), (16, 4), (64, 40)):
            self.assertEqual(
                self.eng.conv_dgrad_weight_flip_supported(kpg, cpg),
                dgrad_weight_flip_supported(kpg, cpg),
            )

    def test_same_ll(self):
        from kernels.conv.engine_bridge import lower_conv_dgrad_weight_flip

        for arch in _RDNA4:
            for bs in (32, 64, 256):
                spec = DgradWeightFlipSpec(block_size=bs)
                py = lower_conv_dgrad_weight_flip(spec, arch=arch, backend="python")
                cpp = lower_conv_dgrad_weight_flip(spec, arch=arch, backend="cpp")
                self.assertEqual(py.llvm_text, cpp.llvm_text, (arch, bs))

    def test_both_engines_refuse(self):
        from kernels.conv.engine_bridge import lower_conv_dgrad_weight_flip

        spec = DgradWeightFlipSpec(block_size=48)
        for backend in ("python", "cpp"):
            with self.assertRaisesRegex(
                Exception, "block_size must be 32, 64, 128 or 256"
            ):
                lower_conv_dgrad_weight_flip(spec, arch="gfx1201", backend=backend)


if __name__ == "__main__":
    unittest.main()
