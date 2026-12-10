# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""GPU numerics of the RDNA3 (gfx11) implicit-GEMM wgrad and dgrad paths.

Each case builds one ``WgradConvSpec`` / ``DgradConvSpec`` (WMMA 16x16x16,
wave32), launches it in-process through the conv ABI and compares the result
with an fp32 NumPy reference: the largest error relative to the largest
reference value must stay under the dtype's tolerance. The output is filled
with 0xFF bytes (NaN) before a launch that writes every element, so an
element the kernel never writes fails too.

Covered, in fp16 and bf16:

* wgrad: the register-transpose loads (``regt``), their stepped address
  decode (``ras``), the register-prefetch K loop (``rtp3``, the gfx11
  LDS-only barrier), and two-stage split-K (the f32 workspace, the only
  split-K RDNA3 has) over the register-transpose and the default loaders;
* dgrad: the WMMA tap-outer K loop, its dY halo mode, the dilated tap-outer
  binary, the register-transpose B load, and the register-prefetch tap-outer
  loop (``rtp3``, gfx11 only), plain, grouped, dilated (one binary launched on
  several dilations) and under full participation.

Skipped without a gfx11 RDNA GPU (gfx1100 / gfx1101 / gfx1102 / gfx1151), so
it does not run in CI on other targets. Run as a script or under pytest:
    PYTHONPATH=rocke/platform/python:rocke/library python3 \\
        rocke/library/tests/test_conv_rdna3_numerics.py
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
_RDNA3 = ("gfx1100", "gfx1101", "gfx1102", "gfx1151")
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


def _to_f32(a: np.ndarray, dtype: str) -> np.ndarray:
    return a.astype(np.float32) if dtype == "fp16" else _from_bf16_bits(a)


def _u8(a: np.ndarray):
    return (ctypes.c_uint8 * a.nbytes).from_buffer(a)


def _taps(p):
    """Per filter tap (y, x) of ``p``: the in-image (ho, hi) row pairs and the
    matching in-image wo / wi columns, for its stride, pad and dilation."""
    for y in range(p.Y):
        for x in range(p.X):
            wo = np.arange(p.Wo)
            wi = wo * p.sW - p.pW + x * p.dW
            ok = (wi >= 0) & (wi < p.Wi)
            rows = [
                (ho, ho * p.sH - p.pH + y * p.dH)
                for ho in range(p.Ho)
                if 0 <= ho * p.sH - p.pH + y * p.dH < p.Hi
            ]
            yield y, x, rows, wo[ok], wi[ok]


def _wgrad_reference(p, X: np.ndarray, dY: np.ndarray) -> np.ndarray:
    """fp32 dW (K, Y, X, cpg) of X (NHWC) and dY (NHWK)."""
    cpg, kpg = p.C // p.groups, p.K // p.groups
    dW = np.zeros((p.K, p.Y, p.X, cpg), dtype=np.float32)
    for g in range(p.groups):
        xs = X[..., g * cpg : (g + 1) * cpg]
        dys = dY[..., g * kpg : (g + 1) * kpg]
        for y, x, rows, wo, wi in _taps(p):
            acc = np.zeros((kpg, cpg), dtype=np.float32)
            for ho, hi in rows:
                # (N, Wo', kpg)^T @ (N, Wo', cpg)
                a = dys[:, ho, wo, :].reshape(-1, kpg)
                b = xs[:, hi, wi, :].reshape(-1, cpg)
                acc += a.T @ b
            dW[g * kpg : (g + 1) * kpg, y, x, :] = acc
    return dW


def _dgrad_reference(p, dY: np.ndarray, W: np.ndarray) -> np.ndarray:
    """fp32 dX (NHWC) of dY (NHWK) and the per-group packed W (K, Y, X, cpg)."""
    dX = np.zeros((p.N, p.Hi, p.Wi, p.C), dtype=np.float32)
    cpg, kpg = p.C // p.groups, p.K // p.groups
    for g in range(p.groups):
        dy_g = dY[..., g * kpg : (g + 1) * kpg]
        for y, x, rows, wo, wi in _taps(p):
            w = W[g * kpg : (g + 1) * kpg, y, x, :]  # (kpg, cpg)
            for ho, hi in rows:
                dX[:, hi, wi, g * cpg : (g + 1) * cpg] += dy_g[:, ho, wo, :] @ w
    return dX


def _problem(**kw):
    from kernels.common._conv_implicit_gemm_common import ConvProblem

    base = dict(N=2, Hi=12, Wi=12, C=64, K=64, Y=3, X=3, pH=1, pW=1)
    base.update(kw)
    return ConvProblem(**base)


def _data(dtype):
    from kernels.common._conv_implicit_gemm_common import ConvDataSpec

    return ConvDataSpec(dtype_a=dtype, dtype_b=dtype, dtype_d=dtype)


_GEOMETRY = dict(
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
)


def _wgrad_spec(dtype, problem, **kw):
    from kernels.common.conv_implicit_gemm_wgrad import WgradConvSpec

    base = dict(problem=problem, data=_data(dtype), epilogue="default", vector_size_c=1)
    base.update(_GEOMETRY)
    base.update(kw)
    return WgradConvSpec(**base)


def _dgrad_spec(dtype, problem, **kw):
    from kernels.common.conv_implicit_gemm_dgrad import DgradConvSpec

    base = dict(problem=problem, data=_data(dtype), epilogue="cshuffle")
    base.update(_GEOMETRY)
    base.update(kw)
    return DgradConvSpec(**base)


def _run_wgrad(spec, dtype, seed=0):
    """Launch wgrad ``spec`` (two-stage through its Stage 1 + Stage 2
    pipeline); returns (dW, reference) as fp32 arrays."""
    from kernels.common.conv_abi import conv_args_signature
    from kernels.common.conv_args import ConvArgs
    from kernels.common.conv_implicit_gemm_wgrad import (
        build_implicit_gemm_conv_wgrad,
        is_valid_wgrad_spec,
    )
    from rocke import compile_kernel
    from rocke.runtime.hip_module import Runtime
    from rocke.runtime.launcher import KernelLauncher, LaunchConfig

    ok, why = is_valid_wgrad_spec(spec, arch=GPU_ARCH)
    if not ok:
        raise AssertionError(f"invalid spec on {GPU_ARCH}: {why}")
    p = spec.problem
    rng = np.random.default_rng(seed)
    X_dev, X = _quantize(rng.uniform(-1, 1, (p.N, p.Hi, p.Wi, p.C)), dtype)
    dY_dev, dY = _quantize(rng.uniform(-1, 1, (p.N, p.Ho, p.Wo, p.K)), dtype)
    out = np.empty((p.K, p.Y, p.X, p.C // p.groups), dtype=X_dev.dtype)
    rt = Runtime()
    dY_d, X_d, dW_d = (
        rt.alloc(dY_dev.nbytes),
        rt.alloc(X_dev.nbytes),
        rt.alloc(out.nbytes),
    )
    rt.memcpy_h2d(dY_d, _u8(dY_dev), dY_dev.nbytes)
    rt.memcpy_h2d(X_d, _u8(X_dev), X_dev.nbytes)
    grid = (
        (spec.grid_N + spec.tile_n - 1) // spec.tile_n,
        (spec.grid_M + spec.tile_m - 1) // spec.tile_m,
        spec.grid_groups * spec.split_k,
    )
    block = (spec.block_size, 1, 1)
    bufs = [dY_d, X_d, dW_d]
    try:
        if spec.two_stage and spec.split_k > 1:
            from kernels.common.conv_implicit_gemm_wgrad_two_stage import (
                build_implicit_gemm_conv_wgrad_two_stage,
                wgrad_stage1_launch_values,
            )
            from kernels.common.conv_wgrad_workspace_reduce import (
                WgradReduceSpec,
                wgrad_reduce_grid,
            )

            pipeline, ws_nbytes = build_implicit_gemm_conv_wgrad_two_stage(
                spec, arch=GPU_ARCH
            )
            ws_d = rt.alloc(ws_nbytes)
            bufs.append(ws_d)
            rt.memset(ws_d, 0, ws_nbytes)
            rt.memset(dW_d, 0xFF, out.nbytes)  # Stage 2 writes every element
            s2 = WgradReduceSpec(
                problem=p,
                dtype_d=spec.data.dtype_d,
                groups=p.groups,
                ws_replicas=spec.ws_replicas,
            )
            s1_vals = wgrad_stage1_launch_values(
                spec,
                dY_ptr=int(dY_d),
                X_ptr=int(X_d),
                dW_ptr=int(dW_d),
                dY_bytes=dY_dev.nbytes,
                X_bytes=X_dev.nbytes,
                dW_bytes=out.nbytes,
                ws_ptr=int(ws_d),
                ws_bytes=ws_nbytes,
            )
            s2_vals = {
                "ws_ptr": ws_d,
                "dw_ptr": dW_d,
                "wg_M": spec.wg_M,
                "wg_N": spec.wg_N,
                "ws_bytes": ws_nbytes,
                "dw_bytes": out.nbytes,
                "groups": p.groups,
            }
            pipeline(
                values_per_stage=[s1_vals, s2_vals],
                configs_per_stage=[
                    LaunchConfig(grid=grid, block=block, stream=0, fence=False),
                    LaunchConfig(
                        grid=wgrad_reduce_grid(s2),
                        block=(s2.block_size, 1, 1),
                        stream=0,
                        fence=True,
                    ),
                ],
                stream=0,
            )
        else:
            rt.memset(dW_d, 0xFF, out.nbytes)  # an unwritten element fails
            artifact = compile_kernel(
                build_implicit_gemm_conv_wgrad(spec, arch=GPU_ARCH), arch=GPU_ARCH
            )
            launcher = KernelLauncher(
                hsaco=artifact.hsaco,
                kernel_name=artifact.kernel_name,
                signature=conv_args_signature(dtype, direction="wgrad"),
            )
            launcher(
                ConvArgs.from_problem(
                    p,
                    direction="wgrad",
                    tile_m=spec.tile_m,
                    tile_n=spec.tile_n,
                    tile_k=spec.tile_k,
                ).to_launch_values(
                    int(dY_d),
                    int(X_d),
                    int(dW_d),
                    dY_dev.nbytes,
                    X_dev.nbytes,
                    out.nbytes,
                    split_k=1,
                ),
                config=LaunchConfig(grid=grid, block=block, fence=True),
            )
        rt.memcpy_d2h(_u8(out), dW_d, out.nbytes)
    finally:
        for d in bufs:
            rt.free(d)
    return _to_f32(out, dtype), _wgrad_reference(p, X, dY)


def _run_dgrad(spec, dtype, problem=None, seed=0):
    """Launch dgrad ``spec`` (built on its own problem) on ``problem``;
    returns (dX, reference) as fp32 NHWC arrays."""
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
    try:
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
    finally:
        for d in (dY_d, W_d, dX_d, sg_d):
            rt.free(d)
    return _to_f32(out, dtype), _dgrad_reference(p, dY, W)


class _Check(unittest.TestCase):
    def _assert_close(self, got, ref, dtype):
        self.assertTrue(np.isfinite(got).all(), "unwritten or non-finite elements")
        scale = float(np.abs(ref).max())
        self.assertGreater(scale, 1e-6, "reference is zero: nothing was compared")
        rel = float(np.abs(got - ref).max()) / scale
        self.assertLess(rel, _TOL[dtype], f"rel_err={rel:.3e}")


@unittest.skipUnless(GPU_ARCH in _RDNA3, f"needs a {'/'.join(_RDNA3)} GPU")
class TestWgradRdna3Numerics(_Check):
    def _cases(self, cases):
        for dtype in _DTYPES:
            for name, problem, kw in cases:
                with self.subTest(case=name, dtype=dtype):
                    spec = _wgrad_spec(dtype, problem, **kw)
                    self._assert_close(*_run_wgrad(spec, dtype), dtype)

    def test_reg_transpose(self):
        # Wo = 16 (a multiple of 8): the stepped decode's run path runs.
        stepped = _problem(Hi=16, Wi=16)
        self._cases(
            (
                ("regt", _problem(), dict(reg_transpose=True)),
                ("regt_ras", stepped, dict(reg_transpose=True, regt_addr_step=True)),
                ("rtp3", _problem(), dict(reg_transpose=True, regt_prefetch=3)),
                (
                    "rtp3_ras_wide",
                    stepped,
                    dict(
                        reg_transpose=True,
                        regt_prefetch=3,
                        regt_addr_step=True,
                        tile_m=128,
                        tile_n=128,
                        tile_k=64,
                        warp_m=2,
                        warp_n=4,
                        vector_size_a=8,
                        vector_size_b=8,
                    ),
                ),
            )
        )

    def test_two_stage(self):
        self._cases(
            (
                ("ts_default_loader", _problem(), dict(split_k=2, two_stage=True)),
                (
                    "ts_regt",
                    _problem(),
                    dict(reg_transpose=True, split_k=2, two_stage=True),
                ),
                (
                    "ts_rtp3_ras",
                    _problem(Hi=16, Wi=16),
                    dict(
                        reg_transpose=True,
                        regt_prefetch=3,
                        regt_addr_step=True,
                        split_k=2,
                        two_stage=True,
                    ),
                ),
                (
                    "ts_grouped",
                    _problem(C=128, K=128, groups=2),
                    dict(split_k=2, two_stage=True),
                ),
            )
        )


@unittest.skipUnless(GPU_ARCH in _RDNA3, f"needs a {'/'.join(_RDNA3)} GPU")
class TestDgradRdna3Numerics(_Check):
    def _cases(self, cases):
        for dtype in _DTYPES:
            for name, problem, kw in cases:
                with self.subTest(case=name, dtype=dtype):
                    spec = _dgrad_spec(dtype, problem, **kw)
                    self._assert_close(*_run_dgrad(spec, dtype), dtype)

    def test_rdna_paths(self):
        self._cases(
            (
                ("tapk", _problem(), dict(tap_outer_k=True)),
                (
                    "halo2",
                    _problem(),
                    dict(tap_outer_k=True, dy_halo=2, halo_max_wo=16),
                ),
                ("regt_s2", _problem(sH=2, sW=2), dict(reg_transpose=True)),
                (
                    "regt_ras_tapk",
                    _problem(),
                    dict(reg_transpose=True, regt_addr_step=True, tap_outer_k=True),
                ),
            )
        )

    def test_regt_prefetch(self):
        rtp = dict(reg_transpose=True, tap_outer_k=True, regt_prefetch=3)
        self._cases(
            (
                ("rtp3", _problem(), rtp),
                ("rtp3_ras", _problem(), dict(rtp, regt_addr_step=True)),
                ("rtp3_5x5", _problem(Y=5, X=5, pH=2, pW=2), rtp),
                (
                    "rtp3_grouped_default_epi",
                    _problem(C=128, K=128, groups=2),
                    dict(rtp, epilogue="default", vector_size_c=1),
                ),
                (
                    "rtp3_vec2_full_participation",
                    _problem(),
                    dict(rtp, vector_size_b=2, tile_m=128),
                ),
                (
                    "rtp3_wide",
                    _problem(C=128, K=128),
                    dict(
                        rtp,
                        tile_m=128,
                        tile_n=128,
                        tile_k=64,
                        warp_m=4,
                        warp_n=2,
                    ),
                ),
            )
        )

    def test_regt_prefetch_dilated(self):
        # One binary built for a dilated problem serves every dilation.
        probe = _problem(Hi=14, Wi=14, pH=2, pW=2, dH=2, dW=2)
        rtp = dict(reg_transpose=True, tap_outer_k=True, regt_prefetch=3)
        for dtype in _DTYPES:
            spec = _dgrad_spec(dtype, probe, **rtp)
            for name, problem in (
                ("d2", probe),
                ("d3", _problem(Hi=15, Wi=13, pH=3, pW=3, dH=3, dW=3)),
                ("d1", _problem()),
            ):
                with self.subTest(case=name, dtype=dtype):
                    self._assert_close(*_run_dgrad(spec, dtype, problem), dtype)


class TestRdna3References(unittest.TestCase):
    """Host-side check of the NumPy references against direct loops."""

    def test_wgrad_reference_matches_loop(self):
        p = _problem(
            N=1, Hi=5, Wi=6, C=4, K=6, Y=3, X=2, sH=2, sW=1, pH=1, pW=0, groups=2
        )
        rng = np.random.default_rng(1)
        X = rng.uniform(-1, 1, (p.N, p.Hi, p.Wi, p.C)).astype(np.float32)
        dY = rng.uniform(-1, 1, (p.N, p.Ho, p.Wo, p.K)).astype(np.float32)
        want = np.zeros((p.K, p.Y, p.X, p.C // p.groups), dtype=np.float32)
        cpg, kpg = p.C // p.groups, p.K // p.groups
        for n, ho, wo, k, y, x, c in np.ndindex(p.N, p.Ho, p.Wo, p.K, p.Y, p.X, cpg):
            hi, wi = ho * p.sH - p.pH + y * p.dH, wo * p.sW - p.pW + x * p.dW
            if 0 <= hi < p.Hi and 0 <= wi < p.Wi:
                g = k // kpg
                want[k, y, x, c] += dY[n, ho, wo, k] * X[n, hi, wi, g * cpg + c]
        np.testing.assert_allclose(
            _wgrad_reference(p, X, dY), want, rtol=1e-5, atol=1e-5
        )

    def test_dgrad_reference_matches_loop(self):
        p = _problem(
            N=1, Hi=6, Wi=5, C=4, K=6, Y=3, X=3, pH=2, pW=2, dH=2, dW=2, groups=2
        )
        rng = np.random.default_rng(2)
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

    def test_specs_are_valid_on_gfx11(self):
        # Every GPU case is a valid gfx11-generic spec (caught here without a
        # device).
        from kernels.common.conv_implicit_gemm_dgrad import is_valid_dgrad_spec
        from kernels.common.conv_implicit_gemm_wgrad import is_valid_wgrad_spec

        rtp = dict(reg_transpose=True, tap_outer_k=True, regt_prefetch=3)
        for dtype in _DTYPES:
            for kw in (
                dict(reg_transpose=True, regt_prefetch=3),
                dict(split_k=2, two_stage=True),
                dict(reg_transpose=True, split_k=2, two_stage=True),
            ):
                spec = _wgrad_spec(dtype, _problem(), **kw)
                self.assertEqual(
                    is_valid_wgrad_spec(spec, "gfx11-generic"), (True, "ok")
                )
            for kw in (rtp, dict(rtp, vector_size_b=2, tile_m=128)):
                spec = _dgrad_spec(dtype, _problem(), **kw)
                self.assertEqual(
                    is_valid_dgrad_spec(spec, "gfx11-generic"), (True, "ok")
                )


if __name__ == "__main__":
    unittest.main()
