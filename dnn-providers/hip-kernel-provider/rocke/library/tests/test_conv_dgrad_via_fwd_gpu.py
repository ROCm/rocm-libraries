# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""GPU numerics of the stride-1 dgrad through the forward kernels on RDNA4,
against NumPy.

* ``conv_dgrad_weight_flip``: W -> W' is a pure permutation of 16-bit words,
  so the device result must equal the host flip bit for bit (groups, 1 to 25
  taps, channel counts that leave the last x block partly idle, every block
  size).
* The whole path: the weight flip, then an implicit-GEMM forward kernel of
  the RDNA4 forward AOT grid (a Winograd K3 label) on the flipped problem,
  gives dX of the dgrad problem (fp16 and bf16, groups, padding, dilation).

Each case poisons its output first. Off gfx12 RDNA the GPU class skips; the
host class checks that every case is valid on gfx1201.

Run:
    PYTHONPATH=rocke/platform/python:rocke/library python -m pytest \\
        rocke/library/tests/test_conv_dgrad_via_fwd_gpu.py -v
"""

from __future__ import annotations

import ctypes
import unittest

import numpy as np
from rocke.core.arch import ArchTarget
from rocke.numeric.bf16 import bf16_to_f32, f32_to_bf16
from rocke.runtime.hip_module import get_device_arch

from benchmarks.common import benchmark_implicit_gemm_conv as B
from benchmarks.common import benchmark_winograd_aot as A
from kernels.common._conv_implicit_gemm_common import ConvProblem
from kernels.common.conv_dgrad_weight_flip import (
    DgradWeightFlipSpec,
    build_conv_dgrad_weight_flip,
    dgrad_weight_flip_grid,
    dgrad_weight_flip_signature,
    dgrad_weight_flip_supported,
)

GPU_ARCH = get_device_arch(0)

# (groups, kpg, cpg, Y, X, block_size)
_FLIP_CASES = (
    (1, 64, 32, 3, 3, 64),
    (2, 24, 16, 3, 3, 64),
    (1, 1032, 8, 1, 1, 64),
    (3, 8, 40, 5, 5, 32),
    (1, 520, 64, 3, 1, 128),
    (1, 2056, 16, 1, 3, 256),
)

# (dgrad problem kwargs, dtype); the forward kernel is the first K3 label.
_VIA_FWD_CASES = (
    (dict(N=2, Hi=14, Wi=13, C=64, K=96, Y=3, X=3, pH=1, pW=1), "fp16"),
    (dict(N=2, Hi=14, Wi=13, C=64, K=96, Y=3, X=3, pH=1, pW=1), "bf16"),
    (dict(N=1, Hi=17, Wi=15, C=32, K=64, Y=3, X=3, pH=2, pW=2, dH=2, dW=2), "fp16"),
    (dict(N=2, Hi=9, Wi=11, C=64, K=64, Y=3, X=3, pH=1, pW=1, groups=2), "bf16"),
    (dict(N=1, Hi=12, Wi=10, C=32, K=48, Y=5, X=5, pH=2, pW=2), "fp16"),
)


def _gpu_skip() -> str:
    if GPU_ARCH is None:
        return "no GPU"
    try:
        target = ArchTarget.from_gfx(GPU_ARCH)
    except KeyError:
        return f"rocke does not model {GPU_ARCH!r}"
    if target.target_family != "gfx12_rdna":
        return f"needs a gfx12 RDNA GPU (got {GPU_ARCH!r})"
    return ""


def _to_bits(x: np.ndarray, dtype: str) -> np.ndarray:
    if dtype == "bf16":
        return f32_to_bf16(x)
    return x.astype(np.float16).view(np.uint16)


def _to_f32(bits: np.ndarray, dtype: str) -> np.ndarray:
    if dtype == "bf16":
        return bf16_to_f32(bits)
    return bits.view(np.float16).astype(np.float32)


def _host_flip(w: np.ndarray, groups: int, kpg: int, cpg: int, Y: int, X: int):
    """W [G*kpg][Y][X][cpg] -> W' [G*cpg][Y][X][kpg] (the kernel's map)."""
    w = w.reshape(groups, kpg, Y, X, cpg)[:, :, ::-1, ::-1, :]
    return np.ascontiguousarray(w.transpose(0, 4, 2, 3, 1)).reshape(-1)


def _dgrad_reference(dy: np.ndarray, w: np.ndarray, p: ConvProblem) -> np.ndarray:
    """Stride-1 dX [N][Hi][Wi][C] of dY [N][Ho][Wo][K], W [K][Y][X][cpg]."""
    kpg = p.K // p.groups
    dxp = np.zeros((p.N, p.Hi + 2 * p.pH, p.Wi + 2 * p.pW, p.C), np.float64)
    for g in range(p.groups):
        cs, ks = slice(g * p.cpg, (g + 1) * p.cpg), slice(g * kpg, (g + 1) * kpg)
        for r in range(p.Y):
            for s in range(p.X):
                dxp[:, r * p.dH : r * p.dH + p.Ho, s * p.dW : s * p.dW + p.Wo, cs] += (
                    dy[..., ks] @ w[ks, r, s, :]
                )
    return dxp[:, p.pH : p.pH + p.Hi, p.pW : p.pW + p.Wi]


def _k3_ident(dtype: str, arch: str):
    """The identity / job of the first RDNA4 Winograd K3 label, in ``dtype``."""
    geo = A.WINO_RDNA_K3_GEOMETRIES[arch][0]
    return A._rdna_k3_job(A._rdna_k3_label(geo, dtype, arch))


def _flip_launcher(spec: DgradWeightFlipSpec):
    from rocke import compile_kernel
    from rocke.runtime.launcher import KernelLauncher

    art = compile_kernel(
        build_conv_dgrad_weight_flip(spec, arch=GPU_ARCH), arch=GPU_ARCH
    )
    return KernelLauncher(
        hsaco=art.hsaco,
        kernel_name=art.kernel_name,
        signature=dgrad_weight_flip_signature(spec),
    )


def _launch_flip(lau, spec, w_ptr, wt_ptr, nbytes, groups, kpg, cpg, taps):
    from rocke.runtime.launcher import LaunchConfig

    lau(
        dict(
            w_ptr=int(w_ptr),
            wt_ptr=int(wt_ptr),
            kpg=kpg,
            cpg=cpg,
            taps=taps,
            w_bytes=nbytes,
            wt_bytes=nbytes,
        ),
        config=LaunchConfig(
            grid=dgrad_weight_flip_grid(spec, groups, kpg, cpg, taps),
            block=(spec.block_size, 1, 1),
            fence=True,
        ),
    )


@unittest.skipUnless(not _gpu_skip(), _gpu_skip() or "no GPU")
class TestDgradViaFwdGpu(unittest.TestCase):
    def test_weight_flip_bit_exact(self):
        from rocke.runtime import synchronize_and_release
        from rocke.runtime.hip_module import Runtime

        rng = np.random.default_rng(0)
        rt = Runtime()
        for groups, kpg, cpg, Y, X, bs in _FLIP_CASES:
            with self.subTest(groups=groups, kpg=kpg, cpg=cpg, filt=(Y, X), block=bs):
                spec = DgradWeightFlipSpec(block_size=bs)
                lau = _flip_launcher(spec)
                w = rng.integers(
                    0, 1 << 16, groups * kpg * Y * X * cpg, dtype=np.uint16
                )
                bufs = [rt.alloc(w.nbytes) for _ in range(2)]
                try:
                    rt.memcpy_h2d(bufs[0], w.ctypes.data_as(ctypes.c_void_p), w.nbytes)
                    rt.memset(bufs[1], 0x7F, w.nbytes)
                    _launch_flip(lau, spec, *bufs, w.nbytes, groups, kpg, cpg, Y * X)
                    out = np.empty_like(w)
                    rt.memcpy_d2h(
                        out.ctypes.data_as(ctypes.c_void_p), bufs[1], w.nbytes
                    )
                finally:
                    for b in bufs:
                        rt.free(b)
                    synchronize_and_release(0)
                np.testing.assert_array_equal(
                    out, _host_flip(w, groups, kpg, cpg, Y, X)
                )

    def test_dgrad_through_forward_kernel(self):
        from rocke import compile_kernel
        from rocke.runtime import synchronize_and_release
        from rocke.runtime.hip_module import Runtime
        from rocke.runtime.launcher import KernelLauncher, LaunchConfig

        from benchmarks.common.kernel_sweep import _launch_values_for
        from kernels.conv.aot_jobs import kernel_for_job, spec_launch_block_size
        from kernels.conv.aot_jobs import spec_for_job

        rng = np.random.default_rng(1)
        rt = Runtime()
        flip_spec = DgradWeightFlipSpec()
        flip = _flip_launcher(flip_spec)
        for pkw, dtype in _VIA_FWD_CASES:
            with self.subTest(problem=pkw, dtype=dtype):
                p = ConvProblem(**pkw)
                q = B._dgrad_via_fwd_problem(p)
                ident, job = _k3_ident(dtype, GPU_ARCH)
                kernel, _ = kernel_for_job(job, GPU_ARCH, dtype)
                art = compile_kernel(kernel, arch=GPU_ARCH)
                fwd = KernelLauncher(
                    hsaco=art.hsaco,
                    kernel_name=art.kernel_name,
                    signature=B._signature_for_identity(ident, dtype),
                )
                block = spec_launch_block_size(spec_for_job(job, dtype))
                dy_b = _to_bits(
                    rng.uniform(-1, 1, (p.N, p.Ho, p.Wo, p.K)).astype(np.float32), dtype
                )
                w_b = _to_bits(
                    rng.uniform(-1, 1, (p.K, p.Y, p.X, p.cpg)).astype(np.float32), dtype
                )
                ref = _dgrad_reference(
                    _to_f32(dy_b, dtype).astype(np.float64),
                    _to_f32(w_b, dtype).astype(np.float64),
                    p,
                )
                dx_bytes = p.N * p.Hi * p.Wi * p.C * 2
                sizes = (dy_b.nbytes, w_b.nbytes, dx_bytes)
                dy, w, wt, dx = (
                    rt.alloc(n) for n in (*sizes[:2], w_b.nbytes, dx_bytes)
                )
                extras = None
                try:
                    rt.memcpy_h2d(dy, dy_b.ctypes.data_as(ctypes.c_void_p), dy_b.nbytes)
                    rt.memcpy_h2d(w, w_b.ctypes.data_as(ctypes.c_void_p), w_b.nbytes)
                    rt.memset(wt, 0x7F, w_b.nbytes)
                    rt.memset(dx, 0x7F, dx_bytes)
                    _launch_flip(
                        flip, flip_spec, w, wt, w_b.nbytes,
                        p.groups, p.K // p.groups, p.cpg, p.Y * p.X,
                    )  # fmt: skip
                    extras, grid = B._extras_and_grid("fwd", q, ident, rt, dtype)
                    vals = _launch_values_for(
                        "fwd", q, ident, (int(dy), int(wt), int(dx)), sizes, extras
                    )
                    fwd(
                        vals,
                        config=LaunchConfig(grid=grid, block=(block, 1, 1), fence=True),
                    )
                    out = np.empty(dx_bytes // 2, np.uint16)
                    rt.memcpy_d2h(out.ctypes.data_as(ctypes.c_void_p), dx, dx_bytes)
                finally:
                    for b in (dy, w, wt, dx):
                        rt.free(b)
                    synchronize_and_release(0)
                got = _to_f32(out, dtype).reshape(ref.shape)
                err = float(np.abs(got - ref).max() / np.abs(ref).max())
                self.assertLess(err, 1e-2, f"{ident.label()}: rel err {err:.3g}")


class TestCasesAreValid(unittest.TestCase):
    """Host side: every GPU case is one the path serves on gfx1201, so the GPU
    class never skips a case on a gfx12 RDNA device."""

    def test_flip_cases(self):
        for groups, kpg, cpg, Y, X, bs in _FLIP_CASES:
            DgradWeightFlipSpec(block_size=bs).validate()
            self.assertTrue(dgrad_weight_flip_supported(kpg, cpg))
            self.assertLess(groups * Y * X, 65536)

    def test_via_fwd_cases(self):
        from kernels.conv.kernel_identity import identity_supports_problem

        for pkw, dtype in _VIA_FWD_CASES:
            with self.subTest(problem=pkw, dtype=dtype):
                q = B._dgrad_via_fwd_problem(ConvProblem(**pkw))
                self.assertIsNotNone(q)
                ident, _ = _k3_ident(dtype, "gfx1201")
                ok, why = identity_supports_problem(ident, q)
                self.assertTrue(ok, why)

    def test_reference_matches_a_direct_loop(self):
        p = ConvProblem(N=1, Hi=5, Wi=4, C=4, K=6, Y=3, X=3, pH=2, pW=1, dH=2, groups=2)
        rng = np.random.default_rng(2)
        dy = rng.standard_normal((p.N, p.Ho, p.Wo, p.K))
        w = rng.standard_normal((p.K, p.Y, p.X, p.cpg))
        kpg = p.K // p.groups
        want = np.zeros((p.N, p.Hi, p.Wi, p.C))
        for n, ho, wo, k in np.ndindex(dy.shape):
            g = k // kpg
            for r, s, c in np.ndindex(p.Y, p.X, p.cpg):
                hi = ho - p.pH + r * p.dH
                wi = wo - p.pW + s * p.dW
                if 0 <= hi < p.Hi and 0 <= wi < p.Wi:
                    want[n, hi, wi, g * p.cpg + c] += dy[n, ho, wo, k] * w[k, r, s, c]
        np.testing.assert_allclose(_dgrad_reference(dy, w, p), want, rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
