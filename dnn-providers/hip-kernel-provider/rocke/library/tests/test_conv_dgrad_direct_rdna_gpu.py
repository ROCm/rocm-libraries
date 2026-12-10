# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""GPU numerics of the register-staged RDNA path of the wave32 WMMA direct
dgrad families and of the fdot2 windowed depthwise dgrad there, against a
numpy reference.

Every register-staged body runs on a gfx12 RDNA device (gfx1200 / gfx1201)
and on a gfx11 RDNA one (gfx1100 / gfx1151; there the direct_dgrad_wmma
cases whose 4x4 tile blocks exceed the VGPR budget of 16-half fragments run
with 4x2 / 2x2 blocks):

* ``conv_direct_dgrad_wmma``: one and two LDS slots, 16- and 32-channel
  chunks, edges and ragged tiles, groups, PAD 0, several images per block,
  prefetch, packed small groups, stride 2 (3x3 and the 2x2 patch merge),
  dilation, bf16 and fp16, the epilogue in passes;
* ``conv_dgrad_patch_wmma``: 16 x 16 / 14 x 14 / 4 x 4 patches with an
  uncovered border, one and two LDS slots, scalar and vector shuffle stores;
* ``conv_dgrad_smallc_wmma``: the 3x3 C = 4, 3x3 stride-2 and 7x7 stride-2
  stems, one and two slots;
* the windowed depthwise dgrad with fdot2 tap pairing (5x5, 7x7);
* one knob row of every RDNA AOT table entry of the GPU's family (gfx12 or
  gfx11), built on its cache probe problem (``direct_aot_jobs.probe_problem``)
  and launched on another shape, as the cache does.

Each case poisons dX, launches the kernel built by the Python engine and
compares every element with the reference (relative error below 1e-2). Off
RDNA the module skips.

Run:
    PYTHONPATH=rocke/platform/python:rocke/library python -m pytest \\
        rocke/library/tests/test_conv_dgrad_direct_rdna_gpu.py -v
"""

from __future__ import annotations

import ctypes
import dataclasses
import unittest

import numpy as np
from rocke.core.arch import ArchTarget
from rocke.numeric.bf16 import bf16_to_f32, f32_to_bf16
from rocke.runtime.hip_module import get_device_arch

from kernels.common.conv_dgrad_patch_wmma import (
    DgradPatchWmmaSpec,
    build_dgrad_patch_wmma,
    dgrad_patch_reason,
)
from kernels.common.conv_dgrad_smallc_wmma import (
    DgradSmallcWmmaSpec,
    build_dgrad_smallc_wmma,
    dgrad_smallc_reason,
)
from kernels.common.conv_direct_dgrad_wmma import (
    DirectDgradWmmaSpec,
    build_direct_dgrad_wmma,
    dgrad_wmma_reason,
)
from kernels.common.conv_direct_grouped import (
    DirectConvProblem,
    DirectDepthwiseDgradWindowedSpec,
    build_direct_depthwise_dgrad_windowed,
    is_valid_depthwise_dgrad_win_spec,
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
    PAD=1,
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
        KW=KH,
        PAD=PAD,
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


def _reference(dy: np.ndarray, w: np.ndarray, p) -> np.ndarray:
    """dX[n, ho * stride - PAD + r * dil_h, wo * stride - PAD + s * dil_w,
    g * cpg + c] += dY[n, ho, wo, g * kpg + k] * W[g * kpg + k, r, s, c]
    (NHWC / KRSC; taps past the image drop out)."""
    dx = np.zeros((p.N, p.H, p.W, p.total_c), np.float32)
    ho, wo = np.arange(p.Ho), np.arange(p.Wo)
    for g in range(p.groups):
        dyg = dy[..., g * p.kpg : (g + 1) * p.kpg]
        wg = w[g * p.kpg : (g + 1) * p.kpg]
        for r in range(p.KH):
            hi = ho * p.stride - p.PAD + r * p.dil_h
            mh = (hi >= 0) & (hi < p.H)
            for s in range(p.KW):
                wi = wo * p.stride - p.PAD + s * p.dil_w
                mw = (wi >= 0) & (wi < p.W)
                if not (mh.any() and mw.any()):
                    continue
                part = dyg[:, mh][:, :, mw] @ wg[:, r, s, :]  # (N, h, w, cpg)
                rows, cols = hi[mh], wi[mw]
                dx[:, rows[:, None], cols[None, :], g * p.cpg : (g + 1) * p.cpg] += part
    return dx


def _run(spec, build, reason, problem=None):
    """Build ``spec`` on the device and launch it on ``problem`` (default:
    the spec's own); return (dX, reference)."""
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
    dy_b = _to_bits(
        rng.uniform(-1, 1, (p.N, p.Ho, p.Wo, p.total_k)).astype(np.float32), p.dtype
    )
    w_b = _to_bits(
        rng.uniform(-1, 1, (p.total_k, p.KH, p.KW, p.cpg)).astype(np.float32), p.dtype
    )
    ref = _reference(_to_f32(dy_b, p.dtype), _to_f32(w_b, p.dtype), p)
    dx_bytes = p.N * p.H * p.W * p.total_c * 2
    rt = Runtime()
    bufs = [rt.alloc(n) for n in (dy_b.nbytes, w_b.nbytes, dx_bytes)]
    try:
        rt.memcpy_h2d(bufs[0], dy_b.ctypes.data_as(ctypes.c_void_p), dy_b.nbytes)
        rt.memcpy_h2d(bufs[1], w_b.ctypes.data_as(ctypes.c_void_p), w_b.nbytes)
        rt.memset(bufs[2], 0x7F, dx_bytes)  # poison: every element is written
        vals = ConvArgs.from_problem(p, direction="dgrad").to_launch_values(
            *(int(b) for b in bufs), dy_b.nbytes, w_b.nbytes, dx_bytes
        )
        KernelLauncher(
            hsaco=art.hsaco,
            kernel_name=art.kernel_name,
            signature=conv_direct_args_signature(p.dtype, direction="dgrad"),
        )(
            vals,
            config=LaunchConfig(
                grid=spec.grid(), block=(spec.threads_per_block, 1, 1), fence=True
            ),
        )
        out = np.empty(dx_bytes // 2, np.uint16)
        rt.memcpy_d2h(out.ctypes.data_as(ctypes.c_void_p), bufs[2], dx_bytes)
    finally:
        for b in bufs:
            rt.free(b)
        synchronize_and_release(0)
    return _to_f32(out, p.dtype).reshape(ref.shape), ref


def _wk(wc=2, wp=4, tc=1, tp=2, tw=16, tn=1, ck=16, st=2, **kw):
    return dict(
        waves_c=wc,
        waves_p=wp,
        tiles_c=tc,
        tiles_p=tp,
        tile_w=tw,
        tile_n=tn,
        ck=ck,
        stages=st,
        **kw,
    )


# direct_dgrad_wmma: (problem kwargs, knobs).
_WMMA_CASES = (
    (dict(), _wk(wc=1, wp=2, tc=1, tp=1)),
    (dict(N=1, H=18, W=33, C=256, K=128), _wk(tc=2, tp=2, st=1)),
    (dict(H=8, W=8, groups=2), _wk(tw=8)),
    (dict(N=3, H=7, W=9, C=32, K=40, PAD=0), _wk(tw=8)),
    (dict(N=3, H=6, W=6, C=32, K=96), _wk(wc=1, wp=8, tw=4, tn=4)),
    (dict(N=2, H=9, W=12, C=96, K=64, groups=2), _wk()),
    (
        dict(N=3, H=7, W=10, C=64, K=64, groups=8),
        _wk(wc=1, tc=2, tw=8, tn=2, ck=32, pack_groups=4),
    ),
    (dict(N=2, H=13, W=21, C=64, K=96, stride=2), _wk()),
    (dict(N=2, H=14, W=14, C=64, K=96, KH=2, PAD=0, stride=2), _wk(wc=1, wp=7, tw=14)),
    (dict(N=2, H=13, W=11, C=32, K=64, PAD=1, dil_h=3), _wk()),
    (
        dict(N=2, H=30, W=28, C=64, K=64, dtype="fp16"),
        _wk(
            wc=1,
            wp=7,
            tc=4,
            tw=28,
            prefetch=True,
            sched="iterative-ilp",
        ),
    ),
    (dict(N=2, H=33, W=20, C=200, K=96), _wk(wc=1, wp=8, tc=4, tp=4, st=1)),
    (dict(N=2, H=17, W=20, C=128, K=96), _wk(wc=2, wp=2, tc=2, tp=4, ck=32, st=1)),
)
# gfx11 RDNA: the cases above that fit its VGPR budget, and the last two with
# half the pixel tiles.
_WMMA_CASES_GFX11 = _WMMA_CASES[:11] + (
    (dict(N=2, H=33, W=20, C=200, K=96), _wk(wc=1, wp=8, tc=4, tp=2, st=1)),
    (dict(N=2, H=17, W=20, C=128, K=96), _wk(wc=2, wp=2, tc=2, tp=2, ck=32, st=1)),
)


def _stem(K=3, S=1, PAD=1, C=3, N=2, H=37, W=45, dtype="bf16", kpg=64):
    return _p(N=N, H=H, W=W, C=C, K=kpg, KH=K, PAD=PAD, stride=S, dtype=dtype)


# dgrad_patch_wmma / dgrad_smallc_wmma: (problem, knobs).
_PATCH_CASES = (
    (
        _stem(16, 16, 0, H=64, W=80),
        dict(waves_c=1, waves_p=4, tiles_c=3, tiles_p=2, tile_w=16, r_blk=1),
    ),
    (
        _stem(16, 16, 0, H=70, W=90, kpg=96),
        dict(waves_c=4, waves_p=2, tiles_c=3, tiles_p=2, tile_w=16, r_blk=4, stages=1),
    ),
    (
        _stem(14, 14, 0, H=56, W=60, dtype="fp16"),
        dict(waves_c=2, waves_p=4, tiles_c=3, tiles_p=2, tile_w=16, r_blk=2),
    ),
    (
        _stem(4, 4, 0, H=36, W=50, kpg=40),
        dict(waves_c=1, waves_p=4, tiles_c=3, tiles_p=4, tile_w=16, r_blk=4),
    ),
)
_SMALLC_CASES = (
    (
        _stem(3, 1, 1, C=4),
        dict(waves_c=1, waves_p=4, tiles_c=3, tiles_p=3, out_h=8, out_w=16, ck=32),
    ),
    (
        _stem(3, 1, 1, C=4, kpg=40, dtype="fp16"),
        dict(
            waves_c=3,
            waves_p=4,
            tiles_c=1,
            tiles_p=3,
            out_h=8,
            out_w=16,
            ck=32,
            stages=1,
        ),
    ),
    (
        _stem(3, 2, 1),
        dict(waves_c=1, waves_p=5, tiles_c=2, tiles_p=2, out_h=16, out_w=32, ck=32),
    ),
    (
        _stem(7, 2, 3, H=57, W=61),
        dict(waves_c=2, waves_p=5, tiles_c=5, tiles_p=1, out_h=8, out_w=16, ck=32),
    ),
)

# The windowed depthwise dgrad with fdot2: (N, H, W, groups, K, PAD, dtype,
# knobs).
_DOT2_CASES = (
    (2, 14, 14, 64, 7, 3, "bf16", dict(block_w=7, block_h=14)),
    (2, 13, 15, 40, 5, 2, "fp16", dict(block_w=8, block_waves=4, block_h=7)),
    (1, 9, 11, 32, 7, 0, "bf16", dict(block_w=7, block_h=7)),
)


def _win_reason(spec, arch):
    ok, why = is_valid_depthwise_dgrad_win_spec(spec, arch)
    return None if ok else why


@unittest.skipUnless(not _gpu_skip(), _gpu_skip() or "no GPU")
class TestDgradDirectRdnaGpu(unittest.TestCase):
    def _check(self, spec, build, reason, problem=None):
        out, ref = _run(spec, build, reason, problem)
        err = float(np.abs(out - ref).max() / max(np.abs(ref).max(), 1e-6))
        self.assertLess(err, 1e-2, f"{spec}: rel err {err:.3g}")

    def test_direct_dgrad_wmma(self):
        for pkw, knobs in _WMMA_CASES_GFX11 if _gfx11() else _WMMA_CASES:
            spec = DirectDgradWmmaSpec(problem=_p(**pkw), **knobs)
            with self.subTest(spec=spec.kernel_name()):
                self._check(spec, build_direct_dgrad_wmma, dgrad_wmma_reason)

    def test_patch(self):
        for p, knobs in _PATCH_CASES:
            spec = DgradPatchWmmaSpec(problem=p, **knobs)
            with self.subTest(spec=spec.kernel_name()):
                self._check(spec, build_dgrad_patch_wmma, dgrad_patch_reason)

    def test_smallc(self):
        for p, knobs in _SMALLC_CASES:
            spec = DgradSmallcWmmaSpec(problem=p, **knobs)
            with self.subTest(spec=spec.kernel_name()):
                self._check(spec, build_dgrad_smallc_wmma, dgrad_smallc_reason)

    def test_dw_window_dot2(self):
        for N, H, W, G, K, PAD, dtype, knobs in _DOT2_CASES:
            p = DirectConvProblem(
                N=N,
                H=H,
                W=W,
                groups=G,
                cpg=1,
                kpg=1,
                KH=K,
                KW=K,
                PAD=PAD,
                stride=1,
                dtype=dtype,
            )
            spec = DirectDepthwiseDgradWindowedSpec(
                problem=p, dot2=True, wave_size=32, **knobs
            )
            with self.subTest(spec=spec.kernel_name()):
                self._check(spec, build_direct_depthwise_dgrad_windowed, _win_reason)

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
            "direct_dgrad_wmma": (build_direct_dgrad_wmma, dgrad_wmma_reason),
            "direct_dgrad_patch_wmma": (build_dgrad_patch_wmma, dgrad_patch_reason),
            "direct_dgrad_smallc_wmma": (
                build_dgrad_smallc_wmma,
                dgrad_smallc_reason,
            ),
        }
        for variant, (build, reason) in builds.items():
            _, caps_list = DIRECT_CAPABILITIES[variant]
            for caps in caps_list:
                knobs = next(iter(_knob_grid(variant, GPU_ARCH, "bf16", caps)), None)
                if knobs is None:
                    continue
                probe = probe_problem(caps, "bf16", variant)
                spec = make_direct_spec(variant, probe, knobs)
                groups = probe.groups if caps.cpg else 1
                other = dataclasses.replace(
                    probe,
                    N=3,
                    H=probe.H - probe.stride + 3,
                    W=probe.W + 2 * probe.stride + 1,
                    groups=groups,
                    kpg=probe.kpg if caps.cpg else 40,
                    cpg=(
                        probe.cpg
                        if (caps.cpg or variant != "direct_dgrad_wmma")
                        else 24
                    ),
                )
                with self.subTest(variant=variant, caps=caps):
                    self._check(spec, build, reason, other)


class TestCasesAreValid(unittest.TestCase):
    """Host side: every GPU case validates on gfx1201 (and the gfx11 lists
    on gfx1100 / gfx1151) and the reference matches a direct loop on a small
    problem."""

    def test_cases_validate_on_gfx1201(self):
        for arch, wmma_cases in (
            ("gfx1201", _WMMA_CASES),
            ("gfx1100", _WMMA_CASES_GFX11),
            ("gfx1151", _WMMA_CASES_GFX11),
        ):
            for pkw, knobs in wmma_cases:
                spec = DirectDgradWmmaSpec(problem=_p(**pkw), **knobs)
                self.assertIsNone(dgrad_wmma_reason(spec, arch), (arch, pkw))
            for p, knobs in _PATCH_CASES:
                spec = DgradPatchWmmaSpec(problem=p, **knobs)
                self.assertIsNone(dgrad_patch_reason(spec, arch), (arch, knobs))
            for p, knobs in _SMALLC_CASES:
                spec = DgradSmallcWmmaSpec(problem=p, **knobs)
                self.assertIsNone(dgrad_smallc_reason(spec, arch), (arch, knobs))
            for N, H, W, G, K, PAD, dtype, knobs in _DOT2_CASES:
                p = DirectConvProblem(
                    N=N,
                    H=H,
                    W=W,
                    groups=G,
                    cpg=1,
                    kpg=1,
                    KH=K,
                    KW=K,
                    PAD=PAD,
                    stride=1,
                    dtype=dtype,
                )
                spec = DirectDepthwiseDgradWindowedSpec(
                    problem=p, dot2=True, wave_size=32, **knobs
                )
                self.assertIsNone(_win_reason(spec, arch), (arch, knobs))

    def test_reference_matches_a_direct_loop(self):
        for p in (
            _p(N=1, H=5, W=6, C=4, K=6, groups=2, stride=2),
            _p(N=1, H=6, W=5, C=2, K=3, PAD=2, dil_h=2, dil_w=2),
        ):
            rng = np.random.default_rng(1)
            dy = rng.uniform(-1, 1, (p.N, p.Ho, p.Wo, p.total_k)).astype(np.float32)
            w = rng.uniform(-1, 1, (p.total_k, p.KH, p.KW, p.cpg)).astype(np.float32)
            want = np.zeros((p.N, p.H, p.W, p.total_c), np.float32)
            for n, ho, wo, kk in np.ndindex(p.N, p.Ho, p.Wo, p.total_k):
                g = kk // p.kpg
                for r, s, c in np.ndindex(p.KH, p.KW, p.cpg):
                    hi = ho * p.stride - p.PAD + r * p.dil_h
                    wi = wo * p.stride - p.PAD + s * p.dil_w
                    if 0 <= hi < p.H and 0 <= wi < p.W:
                        want[n, hi, wi, g * p.cpg + c] += (
                            dy[n, ho, wo, kk] * w[kk, r, s, c]
                        )
            np.testing.assert_allclose(_reference(dy, w, p), want, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
