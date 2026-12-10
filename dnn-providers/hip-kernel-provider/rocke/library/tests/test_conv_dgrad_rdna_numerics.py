# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""GPU numerics of the RDNA4 implicit-GEMM dgrad paths (gfx1200 / gfx1201).

Each case builds one ``DgradConvSpec`` (WMMA 16x16x16, wave32), launches it
in-process through the dgrad ABI (``ConvArgs`` launch values, the tilde
records packed for the launched problem) and compares dX with an fp32 NumPy
reference: the largest error relative to the largest reference value must stay
under the dtype's tolerance. dX is filled with 0xFF bytes (NaN) before the
launch, so an element the kernel never writes fails too.

Covered, in fp16 and bf16: the WMMA tap-outer K loop (``tapk``), its dY halo
mode (``halo2``), the dilated tap-outer binary (built for a dilated problem,
launched on that dilation, another one and dilation 1), the register-transpose
B load (``regt``) on the tilde and tap-outer loops and the halo, and its
stepped address decode (``ras``) on both sides of its run-time switch (kpg a
multiple of 8, and not).

Skipped without a gfx1200 / gfx1201 GPU, so it does not run in CI on other
targets. Run as a script or under pytest:
    PYTHONPATH=rocke/platform/python:rocke/library python3 \\
        rocke/library/tests/test_conv_dgrad_rdna_numerics.py
"""

from __future__ import annotations

import ctypes
import unittest
from dataclasses import replace

import numpy as np

from rocke.runtime.hip_module import get_device_arch

try:
    GPU_ARCH = get_device_arch(0)
except Exception:  # noqa: BLE001 - no HIP runtime: the GPU cases skip
    GPU_ARCH = None
_RDNA4 = ("gfx1200", "gfx1201")
_DTYPES = ("fp16", "bf16")
_TOL = {"fp16": 1e-2, "bf16": 2e-2}


def _to_bf16_bits(x: np.ndarray) -> np.ndarray:
    """fp32 -> bf16 bit patterns (round to nearest even)."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    rounded = u + 0x7FFF + ((u >> 16) & 1)
    return (rounded >> 16).astype(np.uint16)


def _from_bf16_bits(b: np.ndarray) -> np.ndarray:
    return (b.astype(np.uint32) << 16).view(np.float32)


def _quantize(x: np.ndarray, dtype: str):
    """(device array, its fp32 value) of ``x`` stored as ``dtype``."""
    if dtype == "fp16":
        h = x.astype(np.float16)
        return h, h.astype(np.float32)
    b = _to_bf16_bits(x)
    return b, _from_bf16_bits(b)


def _dgrad_reference(p, dY: np.ndarray, W: np.ndarray) -> np.ndarray:
    """fp32 dX (NHWC) of dY (NHWK) and the per-group packed W (K, Y, X, cpg)."""
    dX = np.zeros((p.N, p.Hi, p.Wi, p.C), dtype=np.float32)
    cpg, kpg = p.C // p.groups, p.K // p.groups
    for g in range(p.groups):
        dy_g = dY[..., g * kpg : (g + 1) * kpg]
        for y in range(p.Y):
            for x in range(p.X):
                w = W[g * kpg : (g + 1) * kpg, y, x, :]  # (kpg, cpg)
                contrib = dy_g @ w  # (N, Ho, Wo, cpg)
                for ho in range(p.Ho):
                    hi = ho * p.sH - p.pH + y * p.dH
                    if not 0 <= hi < p.Hi:
                        continue
                    wo = np.arange(p.Wo)
                    wi = wo * p.sW - p.pW + x * p.dW
                    ok = (wi >= 0) & (wi < p.Wi)
                    dX[:, hi, wi[ok], g * cpg : (g + 1) * cpg] += contrib[:, ho, ok, :]
    return dX


def _problem(**kw):
    from kernels.common._conv_implicit_gemm_common import ConvProblem

    base = dict(N=2, Hi=12, Wi=12, C=64, K=64, Y=3, X=3, pH=1, pW=1)
    base.update(kw)
    return ConvProblem(**base)


def _spec(dtype, problem, **kw):
    from kernels.common._conv_implicit_gemm_common import ConvDataSpec
    from kernels.common.conv_implicit_gemm_dgrad import DgradConvSpec

    base = dict(
        problem=problem,
        data=ConvDataSpec(dtype_a=dtype, dtype_b=dtype, dtype_d=dtype),
        tile_m=64,
        tile_n=64,
        tile_k=32,
        warp_m=2,
        warp_n=2,
        warp_tile_m=16,
        warp_tile_n=16,
        warp_tile_k=16,
        wave_size=32,
        pipeline="mem",
        epilogue="cshuffle",
    )
    base.update(kw)
    return DgradConvSpec(**base)


def _run(spec, dtype, problem=None, seed=0):
    """Launch ``spec`` (built on its own problem) on ``problem``; returns
    (dX, reference) as fp32 NHWC arrays."""
    from kernels.common.conv_abi import conv_args_signature
    from kernels.common.conv_args import ConvArgs
    from kernels.common.conv_implicit_gemm_dgrad import (
        build_implicit_gemm_conv_dgrad,
        is_valid_dgrad_spec,
        pack_sub_gemm_buffer,
    )
    from rocke import compile_kernel
    from rocke.runtime.hip_module import Runtime
    from rocke.runtime.launcher import KernelLauncher, LaunchConfig

    ok, why = is_valid_dgrad_spec(spec, arch=GPU_ARCH)
    if not ok:
        raise AssertionError(f"invalid spec on {GPU_ARCH}: {why}")
    p = spec.problem if problem is None else problem
    rng = np.random.default_rng(seed)
    dY_dev, dY = _quantize(rng.uniform(-1, 1, (p.N, p.Ho, p.Wo, p.K)), dtype)
    W_dev, W = _quantize(rng.uniform(-1, 1, (p.K, p.Y, p.X, p.C // p.groups)), dtype)
    out = np.empty((p.N, p.Hi, p.Wi, p.C), dtype=dY_dev.dtype)

    artifact = compile_kernel(
        build_implicit_gemm_conv_dgrad(spec, arch=GPU_ARCH), arch=GPU_ARCH
    )
    rt = Runtime()

    def _u8(a):
        return (ctypes.c_uint8 * a.nbytes).from_buffer(a)

    dY_d, W_d, dX_d = (
        rt.alloc(dY_dev.nbytes),
        rt.alloc(W_dev.nbytes),
        rt.alloc(out.nbytes),
    )
    rt.memcpy_h2d(dY_d, _u8(dY_dev), dY_dev.nbytes)
    rt.memcpy_h2d(W_d, _u8(W_dev), W_dev.nbytes)
    rt.memset(dX_d, 0xFF, out.nbytes)  # NaN: an unwritten element fails
    sub_gemms = replace(spec, problem=p).compute_sub_gemms()
    buf = pack_sub_gemm_buffer(sub_gemms, spec.tile_m, spec.tile_n)
    raw = (ctypes.c_int32 * len(buf))(*buf)
    sg_d = rt.alloc(ctypes.sizeof(raw))
    rt.memcpy_h2d(sg_d, raw, ctypes.sizeof(raw))
    launcher = KernelLauncher(
        hsaco=artifact.hsaco,
        kernel_name=artifact.kernel_name,
        signature=conv_args_signature(dtype, direction="dgrad"),
    )
    launcher(
        ConvArgs.from_problem(
            p, direction="dgrad", tile_m=spec.tile_m, tile_n=spec.tile_n
        ).to_launch_values(
            int(dY_d),
            int(W_d),
            int(dX_d),
            dY_dev.nbytes,
            W_dev.nbytes,
            out.nbytes,
            sub_gemm_buf=int(sg_d),
            num_sub_gemms=len(sub_gemms),
        ),
        config=LaunchConfig(
            grid=(sub_gemms[-1].block_end, p.groups, spec.split_k),
            block=(spec.launch_block_size, 1, 1),
            fence=True,
        ),
    )
    rt.memcpy_d2h(_u8(out), dX_d, out.nbytes)
    for d in (dY_d, W_d, dX_d, sg_d):
        rt.free(d)
    got = out.astype(np.float32) if dtype == "fp16" else _from_bf16_bits(out)
    return got, _dgrad_reference(p, dY, W)


@unittest.skipUnless(GPU_ARCH in _RDNA4, f"needs a {'/'.join(_RDNA4)} GPU")
class TestDgradRdnaNumerics(unittest.TestCase):
    def _check(self, spec, dtype, problem=None):
        got, ref = _run(spec, dtype, problem)
        self.assertTrue(
            np.isfinite(got).all(), "dX has unwritten or non-finite elements"
        )
        scale = float(np.abs(ref).max())
        self.assertGreater(scale, 1e-6, "reference is zero: nothing was compared")
        rel = float(np.abs(got - ref).max()) / scale
        self.assertLess(rel, _TOL[dtype], f"rel_err={rel:.3e}")

    def _cases(self, cases):
        for dtype in _DTYPES:
            for name, problem, kw in cases:
                with self.subTest(case=name, dtype=dtype):
                    self._check(_spec(dtype, problem, **kw), dtype)

    def test_tap_outer(self):
        self._cases(
            (
                ("tapk", _problem(), dict(tap_outer_k=True)),
                ("tapk_5x5", _problem(Y=5, X=5, pH=2, pW=2), dict(tap_outer_k=True)),
                (
                    "tapk_grouped_default_epi",
                    _problem(C=128, K=128, groups=2),
                    dict(tap_outer_k=True, epilogue="default", vector_size_c=1),
                ),
            )
        )

    def test_dy_halo(self):
        self._cases(
            (
                (
                    "halo2",
                    _problem(),
                    dict(tap_outer_k=True, dy_halo=2, halo_max_wo=16),
                ),
                (
                    "halo2_narrower_wo",
                    _problem(Hi=9, Wi=11),
                    dict(tap_outer_k=True, dy_halo=2, halo_max_wo=16, tile_m=128),
                ),
                (
                    "halo1_5x5",
                    _problem(Hi=10, Wi=20, Y=5, X=5, pH=2, pW=2),
                    dict(tap_outer_k=True, dy_halo=1, halo_max_wo=32),
                ),
            )
        )

    def test_dilated_tap_outer(self):
        # One binary built for a dilated problem serves every dilation.
        probe = _problem(Hi=14, Wi=14, pH=2, pW=2, dH=2, dW=2)
        for dtype in _DTYPES:
            spec = _spec(dtype, probe, tap_outer_k=True)
            for name, problem in (
                ("d2", probe),
                ("d3", _problem(Hi=15, Wi=13, pH=3, pW=3, dH=3, dW=3)),
                ("d1", _problem()),
            ):
                with self.subTest(case=name, dtype=dtype):
                    self._check(spec, dtype, problem)

    def test_reg_transpose(self):
        self._cases(
            (
                ("regt_s2", _problem(sH=2, sW=2), dict(reg_transpose=True)),
                ("regt_s1_vec4", _problem(), dict(reg_transpose=True, vector_size_b=4)),
                (
                    "regt_tapk_wide",
                    _problem(C=128, K=128),
                    dict(
                        reg_transpose=True,
                        tap_outer_k=True,
                        tile_m=128,
                        tile_n=128,
                        tile_k=64,
                        warp_m=4,
                        warp_n=2,
                    ),
                ),
                (
                    "regt_halo2",
                    _problem(),
                    dict(
                        reg_transpose=True,
                        tap_outer_k=True,
                        dy_halo=2,
                        halo_max_wo=16,
                        tile_m=128,
                    ),
                ),
            )
        )

    def test_regt_addr_step(self):
        self._cases(
            (
                # kpg % 8 == 0: the stepped decode runs.
                (
                    "ras_s2",
                    _problem(sH=2, sW=2),
                    dict(reg_transpose=True, regt_addr_step=True),
                ),
                (
                    "ras_grouped_s1",
                    _problem(C=128, K=128, groups=2),
                    dict(reg_transpose=True, regt_addr_step=True),
                ),
                # kpg = 36: the per-column decode branch.
                (
                    "ras_kpg36_s2",
                    _problem(K=36, sH=2, sW=2),
                    dict(reg_transpose=True, regt_addr_step=True),
                ),
                (
                    "ras_tapk_dilated",
                    _problem(Hi=14, Wi=14, pH=2, pW=2, dH=2, dW=2),
                    dict(reg_transpose=True, regt_addr_step=True, tap_outer_k=True),
                ),
            )
        )


class TestDgradRdnaReference(unittest.TestCase):
    """Host-side check of the NumPy reference against a direct loop."""

    def test_reference_matches_loop(self):
        p = _problem(
            N=1, Hi=5, Wi=6, C=4, K=6, Y=3, X=2, sH=2, sW=1, pH=1, pW=0, groups=2
        )
        rng = np.random.default_rng(1)
        dY = rng.uniform(-1, 1, (p.N, p.Ho, p.Wo, p.K)).astype(np.float32)
        W = rng.uniform(-1, 1, (p.K, p.Y, p.X, p.C // p.groups)).astype(np.float32)
        want = np.zeros((p.N, p.Hi, p.Wi, p.C), dtype=np.float32)
        cpg, kpg = p.C // p.groups, p.K // p.groups
        for n, ho, wo, k, y, x, c in np.ndindex(p.N, p.Ho, p.Wo, p.K, p.Y, p.X, cpg):
            hi, wi = ho * p.sH - p.pH + y * p.dH, wo * p.sW - p.pW + x * p.dW
            if 0 <= hi < p.Hi and 0 <= wi < p.Wi:
                g = k // kpg
                want[n, hi, wi, g * cpg + c] += dY[n, ho, wo, k] * W[k, y, x, c]
        np.testing.assert_allclose(
            _dgrad_reference(p, dY, W), want, rtol=1e-5, atol=1e-5
        )

    def test_bf16_round_trip(self):
        x = np.array([1.0, -2.5, 3.0e-3, 65504.0], dtype=np.float32)
        np.testing.assert_allclose(_from_bf16_bits(_to_bf16_bits(x)), x, rtol=1e-2)


if __name__ == "__main__":
    unittest.main()
