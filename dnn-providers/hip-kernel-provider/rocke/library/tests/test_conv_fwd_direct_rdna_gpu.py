# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""GPU numerics of the register-staged RDNA path of the wave32 WMMA direct
forward families, against a numpy reference.

Every register-staged body runs on a gfx12 RDNA device (gfx1200 / gfx1201)
and on a gfx11 RDNA one (gfx1100 / gfx1151; there the cases whose register
blocks exceed the VGPR budget of 16-half fragments run with smaller blocks,
and the group stream covers 8 to 32 channels per group):

* ``conv_direct_fwd_wmma``: one and two LDS slots, edges and ragged tiles,
  groups, PAD 0, a 5x5 filter, several images per block, prefetch, stride 2,
  dilation, the epilogue in passes (6 channel tiles over 8 waves), packed
  small groups, and a 1 x R dilated filter on a 1-D signal;
* ``conv_direct_fwd_tapouter_wmma``: dilations 2 .. 24, one and two slots,
  16-channel k-steps with prefetch, a grouped layer;
* ``conv_direct_fwd_gstream_wmma``: 8 / 16 / 32 / 64 channels per group, the
  padded 56, one and two slots, stride 2;
* ``conv_fwd_small_wmma``: small C element by element (stride 1 / 2, 7x7,
  several tiles per block, k_fast) and tap-major (C 8 .. 32); small K with
  one and two slots, prefetch, K = 3 / 4 / 1 (1 x 7, column padding 3);
* one knob row of every RDNA AOT table entry of the GPU's family (gfx12 or
  gfx11), built on its cache probe problem (``direct_aot_jobs.probe_problem``)
  and launched on another shape, as the cache does.

Each case poisons the output, launches the kernel built by the Python engine
and compares every element with the reference (relative error below 1e-2).
Off RDNA the module skips.

Run:
    PYTHONPATH=rocke/platform/python:rocke/library python -m pytest \\
        rocke/library/tests/test_conv_fwd_direct_rdna_gpu.py -v
"""

from __future__ import annotations

import ctypes
import dataclasses
import unittest

import numpy as np
from rocke.core.arch import ArchTarget
from rocke.numeric.bf16 import bf16_to_f32, f32_to_bf16
from rocke.runtime.hip_module import get_device_arch

from kernels.common.conv_direct_fwd_gstream_wmma import (
    FwdGstreamWmmaSpec,
    build_fwd_gstream_wmma,
    fwd_gstream_reason,
)
from kernels.common.conv_direct_fwd_tapouter_wmma import (
    DirectFwdTapOuterSpec,
    build_direct_fwd_tapouter_wmma,
    tapouter_reason,
)
from kernels.common.conv_direct_fwd_wmma import (
    DirectFwdWmmaSpec,
    build_direct_fwd_wmma,
    fwd_wmma_reason,
)
from kernels.common.conv_direct_grouped import DirectConvProblem
from kernels.common.conv_fwd_small_wmma import (
    FwdSmallcWmmaSpec,
    FwdSmallkWmmaSpec,
    build_fwd_smallc_wmma,
    build_fwd_smallk_wmma,
    fwd_smallc_reason,
    fwd_smallk_reason,
)

GPU_ARCH = get_device_arch(0)


def _gpu_skip() -> str:
    if GPU_ARCH is None:
        return "no GPU"
    try:
        target = ArchTarget.from_gfx(GPU_ARCH)
    except KeyError:
        return f"rocke does not model {GPU_ARCH!r}"
    if target.target_family not in ("gfx12_rdna", "gfx11_rdna"):
        return f"needs a gfx12 or gfx11 RDNA GPU (got {GPU_ARCH!r})"
    return ""


def _gfx11() -> bool:
    return ArchTarget.from_gfx(GPU_ARCH).target_family == "gfx11_rdna"


def _p(
    N=2,
    H=13,
    W=21,
    C=64,
    K=96,
    groups=1,
    KH=3,
    KW=None,
    PAD=1,
    pad_w=-1,
    stride=1,
    dil_h=1,
    dil_w=1,
    dtype="bf16",
):
    return DirectConvProblem(
        N=N,
        H=H,
        W=W,
        groups=groups,
        cpg=C // groups,
        kpg=K // groups,
        KH=KH,
        KW=KH if KW is None else KW,
        PAD=PAD,
        pad_w=pad_w,
        stride=stride,
        dil_h=dil_h,
        dil_w=dil_w,
        dtype=dtype,
    )


def _to_bits(x: np.ndarray, dtype: str) -> np.ndarray:
    if dtype == "bf16":
        return f32_to_bf16(x)
    return x.astype(np.float16).view(np.uint16)


def _to_f32(bits: np.ndarray, dtype: str) -> np.ndarray:
    if dtype == "bf16":
        return bf16_to_f32(bits)
    return bits.view(np.float16).astype(np.float32)


def _reference(x: np.ndarray, w: np.ndarray, p) -> np.ndarray:
    """Y[n, ho, wo, g * kpg + k] = sum over (r, s, c) of
    X[n, ho * stride - PAD + r * dil_h, wo * stride - PAD_W + s * dil_w,
    g * cpg + c] * W[g * kpg + k, r, s, c] (NHWC / KRSC, zero padding)."""
    y = np.zeros((p.N, p.Ho, p.Wo, p.total_k), np.float32)
    ho, wo = np.arange(p.Ho), np.arange(p.Wo)
    for g in range(p.groups):
        xg = x[..., g * p.cpg : (g + 1) * p.cpg]
        wg = w[g * p.kpg : (g + 1) * p.kpg]
        yg = y[..., g * p.kpg : (g + 1) * p.kpg]
        for r in range(p.KH):
            hi = ho * p.stride - p.PAD + r * p.dil_h
            mh = (hi >= 0) & (hi < p.H)
            for s in range(p.KW):
                wi = wo * p.stride - p.PAD_W + s * p.dil_w
                mw = (wi >= 0) & (wi < p.W)
                if not (mh.any() and mw.any()):
                    continue
                patch = xg[:, hi[mh]][:, :, wi[mw]]  # (N, h, w, cpg)
                yg[:, mh[:, None] & mw[None, :]] += (
                    patch.reshape(p.N, -1, p.cpg) @ wg[:, r, s, :].T
                ).reshape(p.N, -1, p.kpg)
    return y


def _run(spec, build, reason, problem=None):
    """Build ``spec`` on the device and launch it on ``problem`` (default:
    the spec's own); return (output, reference)."""
    from rocke import compile_kernel
    from rocke.runtime import synchronize_and_release
    from rocke.runtime.hip_module import Runtime
    from rocke.runtime.launcher import KernelLauncher, LaunchConfig

    from kernels.common.conv_abi import conv_direct_args_signature
    from kernels.common.conv_args import ConvArgs

    why = reason(spec, GPU_ARCH)
    if why is not None:
        raise AssertionError(f"not valid on {GPU_ARCH}: {why}")
    art = compile_kernel(build(spec, GPU_ARCH), arch=GPU_ARCH)
    if problem is not None:
        spec = dataclasses.replace(spec, problem=problem)
    p = spec.problem
    rng = np.random.default_rng(0)
    x_b = _to_bits(
        rng.uniform(-1, 1, (p.N, p.H, p.W, p.total_c)).astype(np.float32), p.dtype
    )
    w_b = _to_bits(
        rng.uniform(-1, 1, (p.total_k, p.KH, p.KW, p.cpg)).astype(np.float32), p.dtype
    )
    ref = _reference(_to_f32(x_b, p.dtype), _to_f32(w_b, p.dtype), p)
    y_bytes = p.N * p.Ho * p.Wo * p.total_k * 2
    rt = Runtime()
    bufs = [rt.alloc(n) for n in (x_b.nbytes, w_b.nbytes, y_bytes)]
    try:
        rt.memcpy_h2d(bufs[0], x_b.ctypes.data_as(ctypes.c_void_p), x_b.nbytes)
        rt.memcpy_h2d(bufs[1], w_b.ctypes.data_as(ctypes.c_void_p), w_b.nbytes)
        rt.memset(bufs[2], 0x7F, y_bytes)  # poison: every element is written
        vals = ConvArgs.from_problem(p, direction="fwd").to_launch_values(
            *(int(b) for b in bufs), x_b.nbytes, w_b.nbytes, y_bytes
        )
        KernelLauncher(
            hsaco=art.hsaco,
            kernel_name=art.kernel_name,
            signature=conv_direct_args_signature(p.dtype, direction="fwd"),
        )(
            vals,
            config=LaunchConfig(
                grid=spec.grid(), block=(spec.threads_per_block, 1, 1), fence=True
            ),
        )
        out = np.empty(y_bytes // 2, np.uint16)
        rt.memcpy_d2h(out.ctypes.data_as(ctypes.c_void_p), bufs[2], y_bytes)
    finally:
        for b in bufs:
            rt.free(b)
        synchronize_and_release(0)
    return _to_f32(out, p.dtype).reshape(ref.shape), ref


_FWD_WMMA_CASES = (
    (dict(), dict(waves_k=1, waves_p=2, tiles_k=1, tiles_p=1, ck=16)),
    (dict(dtype="fp16"), dict(waves_k=1, waves_p=4, tiles_k=2, tiles_p=2, ck=16)),
    (
        dict(N=1, H=18, W=33, C=256, K=128),
        dict(tiles_k=2, tiles_p=2, ck=16, stages=1),
    ),
    (dict(H=8, W=8, groups=2), dict(tiles_k=1, tiles_p=2, tile_w=8, ck=16)),
    (
        dict(N=3, H=7, W=9, C=40, K=32, PAD=0),
        dict(tiles_k=1, tiles_p=2, tile_w=8, ck=16),
    ),
    (
        dict(N=3, H=7, W=9, C=40, K=32, KH=5, PAD=2),
        dict(waves_k=1, tiles_k=1, tiles_p=2, ck=16, stages=1),
    ),
    (
        dict(N=5, H=7, W=9, C=64, K=64),
        dict(tiles_k=2, tiles_p=2, tile_w=8, tile_n=2, ck=16),
    ),
    (
        dict(N=2, H=9, W=12, C=96, K=64, groups=2),
        dict(tiles_k=1, tiles_p=2, ck=16),
    ),
    (dict(N=2, H=13, W=21, C=64, K=96, stride=2), dict(tiles_k=1, tiles_p=2, ck=16)),
    (
        dict(N=2, H=13, W=21, C=32, K=64, PAD=2, dil_w=2),
        dict(tiles_k=1, tiles_p=2, ck=16),
    ),
    (
        dict(N=2, H=33, W=20, C=200, K=96),
        dict(waves_k=1, waves_p=8, tiles_k=4, tiles_p=4, ck=16, stages=1),
    ),
    (
        dict(N=2, H=30, W=28, C=64, K=96, dtype="fp16"),
        dict(waves_k=1, waves_p=8, tiles_k=6, tiles_p=3, ck=16, stages=1),
    ),
    (
        dict(N=2, H=30, W=28, C=64, K=64),
        dict(
            waves_k=1,
            waves_p=7,
            tiles_k=4,
            tiles_p=2,
            tile_w=28,
            ck=16,
            prefetch=True,
            sched="iterative-ilp",
        ),
    ),
    (
        dict(N=2, H=9, W=11, C=32, K=32, groups=8, dtype="fp16"),
        dict(
            waves_k=1,
            waves_p=8,
            tiles_k=2,
            tiles_p=2,
            tile_w=16,
            tile_n=2,
            ck=32,
            stages=1,
            pack_groups=8,
        ),
    ),
    (
        dict(N=2, H=1, W=300, C=32, K=64, KH=1, KW=11, PAD=0, pad_w=25, dil_w=5),
        dict(waves_k=1, waves_p=4, tiles_k=2, tiles_p=4, tile_w=256, ck=16),
    ),
)

_TAPOUTER_CASES = (
    (
        dict(N=2, H=33, W=37, PAD=12, dil_h=12, dil_w=12),
        dict(waves_k=1, waves_p=8, tiles_k=4, tiles_p=2, ck=32, stages=2),
    ),
    (
        dict(N=2, H=33, W=37, C=48, K=72, PAD=6, dil_h=6, dil_w=6, dtype="fp16"),
        dict(waves_k=2, waves_p=4, tiles_k=2, tiles_p=4, ck=32, stages=2),
    ),
    (
        dict(N=1, H=40, W=29, C=40, K=64, PAD=24, dil_h=24, dil_w=24),
        dict(waves_k=1, waves_p=8, tiles_k=2, tiles_p=4, ck=32, stages=1),
    ),
    (
        dict(N=2, H=20, W=21, C=96, K=64, groups=2, PAD=2, dil_h=2, dil_w=2),
        dict(
            waves_k=1, waves_p=8, tiles_k=4, tiles_p=2, ck=16, stages=2, prefetch=True
        ),
    ),
)


def _gs(c, g, *, N=2, H=19, W=23, stride=1, dtype="bf16"):
    return dict(N=N, H=H, W=W, C=c * g, K=c * g, groups=g, stride=stride, dtype=dtype)


def _gk(wk, wp, tk, tp, tw, walk, st=2, **kw):
    return dict(
        waves_k=wk,
        waves_p=wp,
        tiles_k=tk,
        tiles_p=tp,
        tile_w=tw,
        walk=walk,
        stages=st,
        **kw,
    )


_GSTREAM_CASES = (
    (_gs(8, 8, N=3), _gk(2, 2, 1, 2, 16, 4)),
    (_gs(16, 8, N=3, dtype="fp16"), _gk(1, 4, 1, 2, 16, 4, st=1)),
    (_gs(32, 4), _gk(2, 4, 1, 1, 16, 8)),
    (_gs(64, 4), _gk(4, 2, 1, 2, 16, 4)),
    (_gs(56, 4), _gk(8, 1, 1, 2, 16, 4)),
    (_gs(8, 8, H=21, W=25, stride=2), _gk(2, 2, 1, 2, 8, 4)),
    (_gs(16, 8, H=21, W=25, stride=2), _gk(2, 2, 2, 1, 16, 8, pf_depth=2)),
)


def _sp(N=2, H=37, W=45, C=3, K=64, KH=3, KW=None, S=1, PAD=1, pad_w=-1, dtype="bf16"):
    return dict(
        N=N,
        H=H,
        W=W,
        C=C,
        K=K,
        KH=KH,
        KW=KW,
        stride=S,
        PAD=PAD,
        pad_w=pad_w,
        dtype=dtype,
    )


_SMALLC_CASES = (
    (
        _sp(),
        dict(waves_k=1, waves_p=1, tiles_k=2, tiles_p=8, out_h=8, out_w=16),
    ),
    (
        _sp(N=3, dtype="fp16"),
        dict(
            waves_k=2,
            waves_p=2,
            tiles_k=2,
            tiles_p=4,
            out_h=8,
            out_w=16,
            tiles_per_block=2,
        ),
    ),
    (_sp(S=2), dict(waves_k=1, waves_p=1, tiles_k=2, tiles_p=8, out_h=8, out_w=16)),
    (
        _sp(K=32, S=2, PAD=0),
        dict(waves_k=2, waves_p=1, tiles_k=1, tiles_p=4, out_h=4, out_w=16),
    ),
    (
        _sp(H=57, W=61, KH=7, S=2, PAD=3),
        dict(waves_k=1, waves_p=1, tiles_k=2, tiles_p=4, out_h=4, out_w=16),
    ),
    (
        _sp(H=36, W=50, C=4, K=40),
        dict(waves_k=1, waves_p=2, tiles_k=4, tiles_p=2, out_h=4, out_w=16),
    ),
    (
        _sp(C=4, K=200),
        dict(
            waves_k=2,
            waves_p=2,
            tiles_k=2,
            tiles_p=2,
            out_h=4,
            out_w=16,
            tiles_per_block=4,
            k_fast=True,
        ),
    ),
    (
        _sp(C=16, K=96),
        dict(
            waves_k=2,
            waves_p=2,
            tiles_k=2,
            tiles_p=2,
            out_h=4,
            out_w=16,
            tiles_per_block=4,
            k_fast=True,
        ),
    ),
    (
        _sp(H=29, W=35, C=24, K=40, dtype="fp16"),
        dict(waves_k=1, waves_p=2, tiles_k=2, tiles_p=2, out_h=4, out_w=16),
    ),
    (
        _sp(C=8, K=24, S=2, PAD=0),
        dict(waves_k=2, waves_p=1, tiles_k=1, tiles_p=4, out_h=4, out_w=16),
    ),
    (
        _sp(N=1, H=23, W=40, C=32, K=64, dtype="fp16"),
        dict(waves_k=2, waves_p=1, tiles_k=2, tiles_p=2, out_h=2, out_w=16),
    ),
)

_SMALLK_CASES = (
    (
        _sp(C=64, K=3),
        dict(waves_c=1, waves_p=4, tiles_c=2, tiles_p=3, out_h=6, out_w=16, ck=64),
    ),
    (
        _sp(C=200, K=4),
        dict(
            waves_c=1,
            waves_p=4,
            tiles_c=3,
            tiles_p=3,
            out_h=6,
            out_w=16,
            ck=32,
            stages=1,
        ),
    ),
    (
        _sp(C=128, K=3, dtype="fp16"),
        dict(
            waves_c=2,
            waves_p=2,
            tiles_c=1,
            tiles_p=5,
            out_h=10,
            out_w=10,
            ck=64,
            prefetch=True,
            sched="iterative-ilp",
        ),
    ),
    (
        _sp(C=96, K=1, H=1, W=300, KH=1, KW=7, PAD=0, pad_w=3),
        dict(waves_p=4, tiles_c=1, tiles_p=4, out_h=1, out_w=48, ck=32),
    ),
)


# gfx11 RDNA: the cases above that fit its VGPR budget (16-half fragments),
# the others with smaller register blocks, and group streams of 8 to 32
# channels per group (the weights of wider groups do not fit).
_FWD_WMMA_CASES_GFX11 = (
    _FWD_WMMA_CASES[:10]
    + (
        (
            dict(N=2, H=33, W=20, C=200, K=96),
            dict(waves_k=1, waves_p=8, tiles_k=4, tiles_p=2, ck=16, stages=1),
        ),
        (
            dict(N=2, H=30, W=28, C=64, K=96, dtype="fp16"),
            dict(waves_k=1, waves_p=8, tiles_k=6, tiles_p=1, ck=16, stages=1),
        ),
    )
    + _FWD_WMMA_CASES[12:]
)
_GSTREAM_CASES_GFX11 = (
    (_gs(8, 8, N=3), _gk(2, 2, 1, 2, 16, 4)),
    (_gs(16, 8, N=3, dtype="fp16"), _gk(1, 4, 1, 2, 16, 4, st=1)),
    (_gs(32, 4), _gk(2, 4, 1, 1, 16, 8)),
    (_gs(8, 8, H=21, W=25, stride=2), _gk(2, 2, 1, 2, 8, 4)),
    (_gs(16, 8, H=21, W=25, stride=2), _gk(2, 2, 1, 1, 16, 8, pf_depth=2)),
    (_gs(8, 8, H=21, W=25, stride=2, dtype="fp16"), _gk(2, 1, 1, 2, 8, 2, st=1)),
)
_SMALLC_CASES_GFX11 = (
    (_sp(), dict(waves_k=1, waves_p=1, tiles_k=2, tiles_p=4, out_h=4, out_w=16)),
    _SMALLC_CASES[1],
    (_sp(S=2), dict(waves_k=1, waves_p=1, tiles_k=2, tiles_p=4, out_h=4, out_w=16)),
    _SMALLC_CASES[3],
    (
        _sp(H=57, W=61, KH=7, S=2, PAD=3),
        dict(waves_k=1, waves_p=1, tiles_k=1, tiles_p=4, out_h=4, out_w=16),
    ),
    (
        _sp(H=36, W=50, C=4, K=40),
        dict(waves_k=1, waves_p=2, tiles_k=2, tiles_p=2, out_h=4, out_w=16),
    ),
    _SMALLC_CASES[6],
    _SMALLC_CASES[7],
    (
        _sp(H=29, W=35, C=24, K=40, dtype="fp16"),
        dict(waves_k=1, waves_p=2, tiles_k=1, tiles_p=2, out_h=4, out_w=16),
    ),
    _SMALLC_CASES[9],
    (
        _sp(N=1, H=23, W=40, C=32, K=64, dtype="fp16"),
        dict(waves_k=2, waves_p=1, tiles_k=1, tiles_p=2, out_h=2, out_w=16),
    ),
)


def _family_cases(gfx12, gfx11):
    return gfx11 if _gfx11() else gfx12


@unittest.skipUnless(not _gpu_skip(), _gpu_skip() or "no GPU")
class TestFwdDirectRdnaGpu(unittest.TestCase):
    def _check(self, spec, build, reason, problem=None):
        y, ref = _run(spec, build, reason, problem)
        err = float(np.abs(y - ref).max() / np.abs(ref).max())
        self.assertLess(err, 1e-2, f"{spec.kernel_name()}: rel err {err:.3g}")

    def test_fwd_wmma(self):
        for pkw, knobs in _family_cases(_FWD_WMMA_CASES, _FWD_WMMA_CASES_GFX11):
            with self.subTest(problem=pkw, knobs=knobs):
                spec = DirectFwdWmmaSpec(problem=_p(**pkw), **knobs)
                self._check(spec, build_direct_fwd_wmma, fwd_wmma_reason)

    def test_tapouter(self):
        for pkw, knobs in _TAPOUTER_CASES:
            with self.subTest(problem=pkw, knobs=knobs):
                spec = DirectFwdTapOuterSpec(problem=_p(**pkw), **knobs)
                self._check(spec, build_direct_fwd_tapouter_wmma, tapouter_reason)

    def test_gstream(self):
        for pkw, knobs in _family_cases(_GSTREAM_CASES, _GSTREAM_CASES_GFX11):
            with self.subTest(problem=pkw, knobs=knobs):
                spec = FwdGstreamWmmaSpec(problem=_p(**pkw), **knobs)
                self._check(spec, build_fwd_gstream_wmma, fwd_gstream_reason)

    def test_smallc(self):
        for pkw, knobs in _family_cases(_SMALLC_CASES, _SMALLC_CASES_GFX11):
            with self.subTest(problem=pkw, knobs=knobs):
                spec = FwdSmallcWmmaSpec(problem=_p(**pkw), **knobs)
                self._check(spec, build_fwd_smallc_wmma, fwd_smallc_reason)

    def test_smallk(self):
        for pkw, knobs in _SMALLK_CASES:
            with self.subTest(problem=pkw, knobs=knobs):
                spec = FwdSmallkWmmaSpec(problem=_p(**pkw), **knobs)
                self._check(spec, build_fwd_smallk_wmma, fwd_smallk_reason)

    def test_aot_rows_serve_other_shapes(self):
        """One knob row of every RDNA table entry of the GPU's family, built
        on its cache probe problem and launched on another shape of the same
        capability row."""
        from kernels.conv.direct_aot_jobs import (
            DIRECT_CAPABILITIES,
            _knob_grid,
            probe_problem,
        )
        from kernels.conv.direct_variants import make_direct_spec

        builds = {
            "direct_fwd_wmma": (build_direct_fwd_wmma, fwd_wmma_reason),
            "direct_fwd_tapouter_wmma": (
                build_direct_fwd_tapouter_wmma,
                tapouter_reason,
            ),
            "direct_fwd_gstream_wmma": (build_fwd_gstream_wmma, fwd_gstream_reason),
            "direct_fwd_smallc_wmma": (build_fwd_smallc_wmma, fwd_smallc_reason),
            "direct_fwd_smallk_wmma": (build_fwd_smallk_wmma, fwd_smallk_reason),
        }
        for variant, (build, reason) in builds.items():
            _, caps_list = DIRECT_CAPABILITIES[variant]
            for caps in caps_list:
                # The first row the cache builds for this capability row (the
                # validator drops the rows a cell does not fit).
                probe = probe_problem(caps, "bf16", variant)
                specs = (
                    make_direct_spec(variant, probe, knobs)
                    for knobs in _knob_grid(variant, GPU_ARCH, "bf16", caps)
                )
                spec = next((s for s in specs if reason(s, GPU_ARCH) is None), None)
                if spec is None:
                    continue
                other = dataclasses.replace(
                    probe,
                    N=3,
                    H=probe.H + 3,
                    W=probe.W + 2 * probe.stride + 1,
                )
                with self.subTest(variant=variant, caps=caps):
                    self._check(spec, build, reason, other)


class TestCasesAreValid(unittest.TestCase):
    """Host side: every GPU case is a valid gfx1201 spec and every gfx11 case
    a valid gfx1100 / gfx1151 one (so the GPU class never skips a case on an
    RDNA device), and the reference agrees with a direct loop on a small
    problem."""

    def test_cases_validate_on_gfx1201(self):
        for arch, lists in (
            (
                "gfx1201",
                (_FWD_WMMA_CASES, _TAPOUTER_CASES, _GSTREAM_CASES, _SMALLC_CASES),
            ),
            (
                "gfx1100",
                (
                    _FWD_WMMA_CASES_GFX11,
                    _TAPOUTER_CASES,
                    _GSTREAM_CASES_GFX11,
                    _SMALLC_CASES_GFX11,
                ),
            ),
            (
                "gfx1151",
                (
                    _FWD_WMMA_CASES_GFX11,
                    _TAPOUTER_CASES,
                    _GSTREAM_CASES_GFX11,
                    _SMALLC_CASES_GFX11,
                ),
            ),
        ):
            for cls, reason, cases in (
                (DirectFwdWmmaSpec, fwd_wmma_reason, lists[0]),
                (DirectFwdTapOuterSpec, tapouter_reason, lists[1]),
                (FwdGstreamWmmaSpec, fwd_gstream_reason, lists[2]),
                (FwdSmallcWmmaSpec, fwd_smallc_reason, lists[3]),
                (FwdSmallkWmmaSpec, fwd_smallk_reason, _SMALLK_CASES),
            ):
                for pkw, knobs in cases:
                    with self.subTest(
                        arch=arch, spec=cls.__name__, problem=pkw, knobs=knobs
                    ):
                        self.assertIsNone(reason(cls(problem=_p(**pkw), **knobs), arch))

    def test_reference_matches_a_direct_loop(self):
        p = _p(N=1, H=5, W=6, C=4, K=4, groups=2, PAD=2, stride=2, dil_w=2)
        rng = np.random.default_rng(1)
        x = rng.uniform(-1, 1, (p.N, p.H, p.W, p.total_c)).astype(np.float32)
        w = rng.uniform(-1, 1, (p.total_k, p.KH, p.KW, p.cpg)).astype(np.float32)
        want = np.zeros((p.N, p.Ho, p.Wo, p.total_k), np.float32)
        for n, oh, ow, k in np.ndindex(want.shape):
            g = k // p.kpg
            for r, s, c in np.ndindex(p.KH, p.KW, p.cpg):
                h = oh * p.stride - p.PAD + r * p.dil_h
                v = ow * p.stride - p.PAD_W + s * p.dil_w
                if 0 <= h < p.H and 0 <= v < p.W:
                    want[n, oh, ow, k] += x[n, h, v, g * p.cpg + c] * w[k, r, s, c]
        np.testing.assert_allclose(_reference(x, w, p), want, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
