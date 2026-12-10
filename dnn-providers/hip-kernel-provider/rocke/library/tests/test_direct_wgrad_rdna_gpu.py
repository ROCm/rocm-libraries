# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""GPU numerics of the RDNA (gfx12 and gfx11) direct wgrad kernels, against a
numpy reference.

* ``DwWgradLdsSpec(wave_size=32)`` (``conv_direct_dw_wgrad``): the
  register-staged depthwise rings at stride 1 and 2, a partial channel tile,
  prefetch 1 and 2, and the filter-window split (5x5 in one- and two-row
  windows, ragged at stride 2; 7x7 "same" and "valid" in one-row windows; the
  conformer 1x31 with a column padding of 15 in ragged 8-column windows);
* ``WgradSmallKSpec`` (``conv_direct_wgrad_smallk``): K = 1 .. 8 baked, cpl 2 /
  4 / 8, one wave (no block reduction) and 2 / 4 waves, unroll 4 / 8 / 16, a
  partial channel block, rows not a multiple of the unroll, 5x5 and 3x1.

Each case launches the pass kernel built by the Python engine, then the
partial-slot fold (``DwWgradFoldSpec``) into a poisoned dW, and compares
every element with the reference. Inputs are small integers, so every partial
sum is exact in fp32 and a correct kernel matches exactly. The AOT cases build
the binary on its cache probe problem (``direct_aot_jobs.probe_problem``) and
launch it on another shape, as the cache does (the GPU's own table: gfx12 or
gfx11 RDNA). Off RDNA the module skips.

Run:
    PYTHONPATH=rocke/platform/python:rocke/library python -m pytest \\
        rocke/library/tests/test_direct_wgrad_rdna_gpu.py -v
"""

from __future__ import annotations

import ctypes
import unittest

import numpy as np
from rocke.core.arch import ArchTarget
from rocke.numeric.bf16 import bf16_to_f32, f32_to_bf16
from rocke.runtime.hip_module import get_device_arch

from kernels.common.conv_direct_dw_wgrad import DwWgradLdsSpec
from kernels.common.conv_direct_grouped import DirectConvProblem
from kernels.common.conv_direct_wgrad_smallk import WgradSmallKSpec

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


def _dw(C, N=2, H=13, W=21, KH=3, KW=None, PAD=1, pad_w=-1, stride=1, dtype="bf16"):
    return DirectConvProblem(
        N=N,
        H=H,
        W=W,
        groups=C,
        cpg=1,
        kpg=1,
        KH=KH,
        KW=KH if KW is None else KW,
        PAD=PAD,
        pad_w=pad_w,
        stride=stride,
        dtype=dtype,
    )


def _dense(C, K, N=2, H=13, W=21, KH=3, KW=None, PAD=1, dtype="bf16"):
    return DirectConvProblem(
        N=N,
        H=H,
        W=W,
        groups=1,
        cpg=C,
        kpg=K,
        KH=KH,
        KW=KH if KW is None else KW,
        PAD=PAD,
        stride=1,
        dtype=dtype,
    )


def _to_bits(x: np.ndarray, dtype: str) -> np.ndarray:
    if dtype == "bf16":
        return f32_to_bf16(x)
    return x.astype(np.float16).view(np.uint16)


def _reference(x: np.ndarray, dy: np.ndarray, p) -> np.ndarray:
    """dW[g * kpg + k, r, s, c] = sum over (n, ho, wo) of
    dY[n, ho, wo, g * kpg + k] * X[n, ho * stride - PAD + r,
    wo * stride - PAD_W + s, g * cpg + c] (NHWC / KRSC, zero padding)."""
    dw = np.zeros((p.total_k, p.KH, p.KW, p.cpg), np.float64)
    ho, wo = np.arange(p.Ho), np.arange(p.Wo)
    for r in range(p.KH):
        hi = ho * p.stride - p.PAD + r
        mh = (hi >= 0) & (hi < p.H)
        for s in range(p.KW):
            wi = wo * p.stride - p.PAD_W + s
            mw = (wi >= 0) & (wi < p.W)
            if not (mh.any() and mw.any()):
                continue
            xs = x[:, hi[mh]][:, :, wi[mw]]  # (N, h, w, total_c)
            ys = dy[:, mh][:, :, mw]  # (N, h, w, total_k)
            for g in range(p.groups):
                xg = xs[..., g * p.cpg : (g + 1) * p.cpg].reshape(-1, p.cpg)
                yg = ys[..., g * p.kpg : (g + 1) * p.kpg].reshape(-1, p.kpg)
                dw[g * p.kpg : (g + 1) * p.kpg, r, s, :] += yg.T @ xg
    return dw


def _run(spec, build_spec, build):
    """Build ``build_spec`` on the device, launch it with ``spec``'s geometry
    on ``spec.problem`` and fold the partial slots; return (dW, reference)."""
    from rocke import compile_kernel
    from rocke.runtime import synchronize_and_release
    from rocke.runtime.hip_module import Runtime
    from rocke.runtime.launcher import KernelLauncher, LaunchConfig

    from kernels.common.conv_abi import conv_direct_args_signature
    from kernels.common.conv_args import ConvArgs
    from kernels.common.conv_direct_dw_wgrad import (
        DW_WGRAD_FOLD_ARGS,
        DwWgradFoldSpec,
        build_dw_wgrad_fold,
        dw_wgrad_fold_signature,
    )

    p = spec.problem
    assert build_spec.kernel_name() == spec.kernel_name()
    art = compile_kernel(build(build_spec, GPU_ARCH), arch=GPU_ARCH)
    if isinstance(spec, WgradSmallKSpec):
        fold_spec, channels = DwWgradFoldSpec(taps=1), spec.fold_channels()
    else:
        fold_spec, channels = DwWgradFoldSpec(taps=p.KH * p.KW), p.groups
    fold_art = compile_kernel(build_dw_wgrad_fold(fold_spec, GPU_ARCH), arch=GPU_ARCH)

    rng = np.random.default_rng(0)
    x = rng.integers(-2, 3, (p.N, p.H, p.W, p.total_c)).astype(np.float32)
    dy = rng.integers(-2, 3, (p.N, p.Ho, p.Wo, p.total_k)).astype(np.float32)
    ref = _reference(x, dy, p)
    x_b, dy_b = _to_bits(x, p.dtype), _to_bits(dy, p.dtype)
    ws_bytes = spec.workspace_bytes()
    dw_bytes = ref.size * 4
    rt = Runtime()
    bufs = [rt.alloc(n) for n in (x_b.nbytes, dy_b.nbytes, ws_bytes, dw_bytes)]
    try:
        rt.memcpy_h2d(bufs[0], x_b.ctypes.data_as(ctypes.c_void_p), x_b.nbytes)
        rt.memcpy_h2d(bufs[1], dy_b.ctypes.data_as(ctypes.c_void_p), dy_b.nbytes)
        # Poison: the pass writes every slot, the fold every dW element.
        rt.memset(bufs[2], 0xFF, ws_bytes)
        rt.memset(bufs[3], 0xFF, dw_bytes)
        vals = ConvArgs.from_problem(p, direction="wgrad").to_launch_values(
            int(bufs[1]), int(bufs[0]), int(bufs[2]), dy_b.nbytes, x_b.nbytes, ws_bytes
        )
        grid, block = spec.launch_geometry()
        KernelLauncher(
            hsaco=art.hsaco,
            kernel_name=art.kernel_name,
            signature=conv_direct_args_signature(p.dtype, direction="wgrad"),
        )(vals, config=LaunchConfig(grid=grid, block=block, fence=True))
        fgrid, fblock = fold_spec.launch_geometry(channels)
        fvals = {
            "A": int(bufs[2]),
            "D": int(bufs[3]),
            "A_bytes": ws_bytes,
            "D_bytes": dw_bytes,
            **dict(zip(DW_WGRAD_FOLD_ARGS, (spec.n_partitions(), channels))),
        }
        KernelLauncher(
            hsaco=fold_art.hsaco,
            kernel_name=fold_art.kernel_name,
            signature=dw_wgrad_fold_signature(fold_spec),
        )(fvals, config=LaunchConfig(grid=fgrid, block=fblock, fence=True))
        out = np.empty(ref.size, np.float32)
        rt.memcpy_d2h(out.ctypes.data_as(ctypes.c_void_p), bufs[3], dw_bytes)
    finally:
        for b in bufs:
            rt.free(b)
        synchronize_and_release(0)
    return out.reshape(ref.shape), ref


def _lds(problem, **knobs):
    return DwWgradLdsSpec(problem=problem, wave_size=32, **knobs)


# (label, spec) of the register-staged depthwise kernel.
_DW_CASES = (
    ("3x3_s1_bf16", _lds(_dw(64), lanes_w=16)),
    ("3x3_s1_fp16_pf2", _lds(_dw(128, H=20, W=33, dtype="fp16"), lanes_w=8)),
    (
        "3x3_s2_fp16",
        _lds(
            _dw(64, H=30, W=40, stride=2, dtype="fp16"),
            lanes_w=16,
            prefetch=1,
            rows_per_seg=16,
        ),
    ),
    ("3x3_partial_channel_tile", _lds(_dw(40, H=9, W=50), lanes_w=8, prefetch=1)),
    (
        "5x5_rows1",
        _lds(_dw(64, KH=5, PAD=2, dtype="fp16"), lanes_w=8, tap_rows=1, tap_cols=5),
    ),
    (
        "5x5_rows2_ragged",
        _lds(
            _dw(64, KH=5, PAD=2, dtype="fp16"),
            lanes_w=16,
            prefetch=1,
            tap_rows=2,
            tap_cols=5,
        ),
    ),
    (
        "5x5_s2_rows2",
        _lds(
            _dw(32, H=27, W=30, KH=5, PAD=2, stride=2, dtype="fp16"),
            lanes_w=8,
            prefetch=1,
            rows_per_seg=16,
            tap_rows=2,
            tap_cols=5,
        ),
    ),
    (
        "7x7_same_pf2",
        _lds(
            _dw(96, H=14, W=14, KH=7, PAD=3),
            lanes_w=16,
            prefetch=2,
            rows_per_seg=16,
            tap_rows=1,
            tap_cols=7,
        ),
    ),
    (
        "7x7_valid",
        _lds(
            _dw(64, H=20, W=20, KH=7, PAD=0),
            lanes_w=8,
            prefetch=1,
            tap_rows=1,
            tap_cols=7,
        ),
    ),
    (
        "1x31_conformer",
        _lds(
            _dw(80, N=4, H=1, W=200, KH=1, KW=31, PAD=0, pad_w=15),
            lanes_w=8,
            prefetch=1,
            rows_per_seg=16,
            tap_rows=1,
            tap_cols=8,
        ),
    ),
)

# (label, spec) of the small-K VALU kernel.
_SK_CASES = (
    ("k4_cpl2_w4_bf16", WgradSmallKSpec(problem=_dense(320, 4, H=24, W=24))),
    (
        "k3_cpl4_u4_fp16",
        WgradSmallKSpec(
            problem=_dense(256, 3, H=17, W=19, dtype="fp16"),
            cpl=4,
            unroll=4,
            target_blocks=256,
        ),
    ),
    (
        "k3_cpl2_w2_partial_c_fp16",
        WgradSmallKSpec(problem=_dense(200, 3, dtype="fp16"), waves=2),
    ),
    ("k8_one_wave", WgradSmallKSpec(problem=_dense(96, 8, H=9, W=10), waves=1)),
    (
        "k1_1x1_cpl8",
        WgradSmallKSpec(
            problem=_dense(512, 1, KH=1, PAD=0), cpl=8, waves=2, target_blocks=1024
        ),
    ),
    (
        "k2_5x5_u16_fp16",
        WgradSmallKSpec(
            problem=_dense(128, 2, H=11, W=40, KH=5, PAD=2, dtype="fp16"),
            waves=2,
            unroll=16,
        ),
    ),
    ("k5_3x1", WgradSmallKSpec(problem=_dense(64, 5, KW=1, PAD=0), waves=2)),
)


class TestCasesAreValid(unittest.TestCase):
    """Host side: every case is valid and builds on each RDNA target."""

    def test_cases(self):
        from kernels.common.conv_direct_dw_wgrad import (
            build_dw_wgrad_lds,
            is_valid_dw_wgrad_lds_spec,
        )
        from kernels.common.conv_direct_wgrad_smallk import (
            build_wgrad_smallk,
            is_valid_wgrad_smallk_spec,
        )

        for arch in (
            "gfx1200",
            "gfx1201",
            "gfx12-generic",
            "gfx1100",
            "gfx1151",
            "gfx11-generic",
        ):
            for label, spec in _DW_CASES:
                with self.subTest(case=label, arch=arch):
                    self.assertEqual(
                        is_valid_dw_wgrad_lds_spec(spec, arch), (True, "ok")
                    )
                    build_dw_wgrad_lds(spec, arch)
            for label, spec in _SK_CASES:
                with self.subTest(case=label, arch=arch):
                    self.assertEqual(
                        is_valid_wgrad_smallk_spec(spec, arch), (True, "ok")
                    )
                    build_wgrad_smallk(spec, arch)


@unittest.skipIf(_gpu_skip(), _gpu_skip() or "RDNA GPU present")
class TestDirectWgradRdnaGpu(unittest.TestCase):
    def _check(self, spec, build_spec, build):
        got, ref = _run(spec, build_spec, build)
        bad = np.argwhere(got != ref)
        self.assertEqual(
            len(bad), 0, f"{len(bad)} wrong dW elements, first {bad[:3].tolist()}"
        )

    def test_dw_staged(self):
        from kernels.common.conv_direct_dw_wgrad import (
            build_dw_wgrad_lds,
            is_valid_dw_wgrad_lds_spec,
        )

        for label, spec in _DW_CASES:
            with self.subTest(case=label):
                ok, why = is_valid_dw_wgrad_lds_spec(spec, GPU_ARCH)
                self.assertTrue(ok, why)
                self._check(spec, spec, build_dw_wgrad_lds)

    def test_smallk(self):
        from kernels.common.conv_direct_wgrad_smallk import (
            build_wgrad_smallk,
            is_valid_wgrad_smallk_spec,
        )

        for label, spec in _SK_CASES:
            with self.subTest(case=label):
                self.assertEqual(
                    is_valid_wgrad_smallk_spec(spec, GPU_ARCH), (True, "ok")
                )
                self._check(spec, spec, build_wgrad_smallk)

    def test_aot_rows_serve_other_shapes(self):
        """One knob row of every AOT capability row, built on its cache probe
        and launched on a different problem with the same baked fields."""
        from kernels.conv import direct_aot_jobs as D
        from kernels.conv.direct_variants import (
            make_direct_spec,
            select_direct_kernel_builder,
        )

        shapes = {"direct_wgrad_dw": dict(N=3, H=23, W=37, groups=72)}
        for variant in ("direct_wgrad_dw", "direct_wgrad_smallk"):
            _, caps_list = D.DIRECT_CAPABILITIES[variant]
            for caps in caps_list:
                knobs = list(D._knob_grid(variant, GPU_ARCH, "bf16", caps))
                if not knobs:
                    continue
                k = knobs[len(knobs) // 2]
                probe = D.probe_problem(caps, "bf16", variant, k)
                if variant == "direct_wgrad_smallk":
                    problem = _dense(136, caps.kpg, N=3, H=15, W=27)
                else:
                    problem = _dw(
                        shapes[variant]["groups"],
                        N=3,
                        H=1 if caps.KH == 1 else 23,
                        W=37 if caps.KW < 31 else 120,
                        KH=caps.KH,
                        KW=caps.KW,
                        PAD=caps.PAD,
                        pad_w=caps.pad_w,
                        stride=caps.stride,
                    )
                build_spec = make_direct_spec(variant, probe, k, wave_size=32)
                spec = make_direct_spec(variant, problem, k, wave_size=32)
                with self.subTest(variant=variant, caps=caps, knobs=k):
                    self._check(
                        spec,
                        build_spec,
                        lambda s, a, v=variant: select_direct_kernel_builder(v, s, a),
                    )


if __name__ == "__main__":
    unittest.main()
