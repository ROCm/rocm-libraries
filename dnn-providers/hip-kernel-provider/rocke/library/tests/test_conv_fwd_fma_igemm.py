# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Tests for the scalar-FMA implicit-GEMM forward (``conv_fwd_fma_igemm``).

CPU: the spec validator, the kernel names, the launch grid, the launch
signature against the kernel's parameters, the C++ engine's agreement with
Python on the emitted LLVM IR and on the specs it rejects, and the cases and
the plan of the benchmark driver. GPU (gfx103x, gfx11 and
gfx12): 1-D, 2-D and 3-D layers with stride, dilation, padding, groups and
depthwise, partial tiles on every axis, both layouts, the three element
types and output-channel tiles, and the fused bias / activation / residual
tail -- checked numerically against a float64 numpy reference of the stored
operands; ELU and exact GELU also value by value over their input range; the
benchmark driver with ``--verify``.

Run:
    PYTHONPATH=rocke/platform/python:rocke/library python -m pytest \\
        rocke/library/tests/test_conv_fwd_fma_igemm.py -v
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import math
import re
import unittest

import numpy as np
import pytest
from rocke.tests.lanes import BUILD_VARIANT, arch_skip_reason, skip_until

from kernels.common.conv_fwd_fma_igemm import (
    ACT_ELU,
    ACT_GELU,
    ACT_GELU_APPROX_TANH,
    ACT_IDENTITY,
    ACT_RELU,
    ACT_SIGMOID,
    ACT_SOFTPLUS,
    ACT_SWISH,
    ACT_TANH,
    BLOCK_SIZE,
    ConvFwdFmaIgemmSpec,
    build_conv_fwd_fma_igemm,
    conv_fwd_fma_igemm_grid,
    conv_fwd_fma_igemm_signature,
    supports_conv_fwd_fma_igemm,
)

from ._direct_conv_numeric import poisoned, stored_uniform

_DTYPES = ("fp32", "fp16", "bf16")
_TILES = (128, 64, 32)
_TAILS = (
    dict(),
    dict(has_bias=True),
    dict(has_bias=True, has_act=True),
    dict(has_bias=True, has_act=True, has_residual=True),
)
_REJECTED = (
    (dict(dtype="fp64"), "dtype must be fp32, fp16 or bf16 (got fp64)"),
    (dict(dtype=None), "dtype must be fp32, fp16 or bf16 (got None)"),
    (dict(tile_n=48), "tile_n must be 32, 64 or 128 (got 48)"),
    (dict(has_act=True), "has_act requires has_bias"),
    (dict(has_bias=True, has_residual=True), "has_residual requires has_act"),
)


def _engine_or_skip(case):
    try:
        import rocke_library_engine  # type: ignore
    except ModuleNotFoundError:
        skip_until(
            BUILD_VARIANT,
            reason="rocke_library_engine (the conv C++ extension) is not built",
        )
    return rocke_library_engine


class TestConvFwdFmaIgemmSpec(unittest.TestCase):
    def test_kernel_names(self):
        self.assertEqual(
            ConvFwdFmaIgemmSpec().kernel_name(), "conv_fwd_fma_igemm_n128_nhwc_fp32"
        )
        self.assertEqual(
            ConvFwdFmaIgemmSpec(
                dtype="bf16",
                channels_last=False,
                tile_n=32,
                has_bias=True,
                has_act=True,
                has_residual=True,
            ).kernel_name(),
            "conv_fwd_fma_igemm_n32_nchw_bias_act_res_bf16",
        )
        names = {
            ConvFwdFmaIgemmSpec(
                dtype=dtype, channels_last=channels_last, tile_n=tile_n, **tail
            ).kernel_name()
            for dtype, channels_last, tile_n, tail in itertools.product(
                _DTYPES, (True, False), _TILES, _TAILS
            )
        }
        self.assertEqual(len(names), 72)

    def test_rejects(self):
        for knobs, why in _REJECTED:
            with self.subTest(knobs=knobs):
                with self.assertRaisesRegex(ValueError, re.escape(why)):
                    build_conv_fwd_fma_igemm(
                        ConvFwdFmaIgemmSpec(**knobs), arch="gfx1151"
                    )

    def test_supports_agrees_with_the_builder(self):
        self.assertEqual(
            supports_conv_fwd_fma_igemm(ConvFwdFmaIgemmSpec(), arch="gfx11-generic"),
            (True, "ok"),
        )
        for knobs, why in _REJECTED:
            with self.subTest(knobs=knobs):
                self.assertEqual(
                    supports_conv_fwd_fma_igemm(
                        ConvFwdFmaIgemmSpec(**knobs), arch="gfx1151"
                    ),
                    (False, why),
                )

    def test_grid(self):
        spec = ConvFwdFmaIgemmSpec(tile_n=32)
        self.assertEqual(conv_fwd_fma_igemm_grid(spec, 1, 1, 1), (1, 1, 1))
        self.assertEqual(conv_fwd_fma_igemm_grid(spec, 128, 32, 1), (1, 1, 1))
        # 129 positions: two tiles; 33 channels in each of 3 groups: 2 * 3.
        self.assertEqual(conv_fwd_fma_igemm_grid(spec, 129, 33, 3), (2, 6, 1))
        wide = ConvFwdFmaIgemmSpec(tile_n=128)
        self.assertEqual(conv_fwd_fma_igemm_grid(wide, 129, 33, 3), (2, 3, 1))

    def test_signature_names_the_kernel_parameters(self):
        for tail in _TAILS:
            spec = ConvFwdFmaIgemmSpec(**tail)
            with self.subTest(tail=tail):
                kernel = build_conv_fwd_fma_igemm(spec, arch="gfx1151")
                self.assertEqual(kernel.name, spec.kernel_name())
                self.assertEqual(
                    [item["name"] for item in conv_fwd_fma_igemm_signature(spec)],
                    [param.name for param in kernel.params],
                )


class TestConvFwdFmaIgemmEngine(unittest.TestCase):
    """The C++ builder against the Python one."""

    def test_engines_emit_the_same_ir(self):
        engine = _engine_or_skip(self)
        from rocke.core.lower_llvm import lower_kernel_to_llvm

        for arch, knobs in (
            ("gfx10-3-generic", dict(dtype="fp16", tile_n=32)),
            ("gfx1031", dict(dtype="bf16", channels_last=False, **_TAILS[3])),
            ("gfx1151", dict()),
            ("gfx1151", dict(dtype="fp16", tile_n=64, has_bias=True)),
            (
                "gfx1100",
                dict(dtype="bf16", channels_last=False, tile_n=32, **_TAILS[2]),
            ),
            ("gfx1201", dict(dtype="bf16", channels_last=False, **_TAILS[3])),
        ):
            spec = ConvFwdFmaIgemmSpec(**knobs)
            with self.subTest(arch=arch, knobs=knobs):
                self.assertEqual(
                    lower_kernel_to_llvm(
                        build_conv_fwd_fma_igemm(spec, arch=arch), arch=arch
                    ),
                    engine.conv_fwd_fma_igemm_lower_llvm(
                        dataclasses.asdict(spec), arch=arch
                    ),
                )

    def test_engines_reject_the_same_specs(self):
        engine = _engine_or_skip(self)
        for knobs, why in _REJECTED:
            with self.subTest(knobs=knobs):
                with self.assertRaisesRegex(Exception, re.escape(why)):
                    engine.conv_fwd_fma_igemm_lower_llvm(knobs, arch="gfx1151")
        # An absent key keeps the engine default (the dataclass default, fp32).
        ll = engine.conv_fwd_fma_igemm_lower_llvm(dict(tile_n=32), arch="gfx1151")
        self.assertIn(ConvFwdFmaIgemmSpec(tile_n=32).kernel_name(), ll)

    def test_overlong_name_is_an_error_not_a_stale_builder(self):
        engine = _engine_or_skip(self)
        spec = dict(name="x" * 300)
        with self.assertRaisesRegex(Exception, "kernel name does not fit"):
            engine.conv_fwd_fma_igemm_lower_llvm(spec, arch="gfx1151")
        with self.assertRaisesRegex(Exception, "kernel name does not fit"):
            engine.conv_fwd_fma_igemm_serialize_ir(spec, arch="gfx1151")
        # A name that fits still builds.
        ll = engine.conv_fwd_fma_igemm_lower_llvm(dict(), arch="gfx1151")
        self.assertIn("conv_fwd_fma_igemm", ll)


class TestConvFwdFmaIgemmBenchmark(unittest.TestCase):
    def test_case_gives_every_axis_field_three_axes(self):
        from benchmarks.common import benchmark_conv_fwd_fma_igemm as benchmark

        self.assertEqual(
            benchmark.parse_case("N=2 C=6 K=20 size=7x9 f=3x1 stride=2x1 groups=2"),
            dict(
                N=2,
                C=6,
                K=20,
                groups=2,
                size=(1, 7, 9),
                f=(1, 3, 1),
                stride=(1, 2, 1),
                pad=(0, 0, 0),
                dil=(1, 1, 1),
            ),
        )

    def test_malformed_case_is_rejected(self):
        from benchmarks.common import benchmark_conv_fwd_fma_igemm as benchmark

        for text, why in (
            ("N=1 C=4", "missing"),
            ("N=1 C=4 K=4 size=3x3 f=3", "f has 1 axes, size has 2"),
            ("N=1 C=4 K=4 size=3x3 f=3x3 rate=2", "unknown field"),
            ("N=1 C=4 K=4 size=1x2x3x4 f=1x1x1x1", "expected 1 to 3"),
        ):
            with self.subTest(case=text):
                with self.assertRaisesRegex(ValueError, why):
                    benchmark.parse_case(text)

    def test_plan_is_what_the_dispatcher_selects(self):
        from benchmarks.common import benchmark_conv_fwd_fma_igemm as benchmark

        args = argparse.Namespace(dtype="fp16", layout="NCHW", tail="bias")
        case = benchmark.parse_case("N=1 C=64 K=96 size=56x56 f=3x3 pad=1x1")
        req = benchmark.request_for(case, args, "gfx1151", 0)
        self.assertEqual(
            [r.spec.kernel_name() for r in benchmark.plan(req, "default")],
            ["conv_fwd_fma_igemm_n128_nchw_bias_fp16"],
        )
        self.assertEqual(
            sorted(r.spec.tile_n for r in benchmark.plan(req, "sweep")), [32, 64, 128]
        )

    def test_refused_case_fails_verify(self):
        # No numeric check ran, so --verify fails; without it the case is a skip.
        from benchmarks.common import benchmark_conv_fwd_fma_igemm as benchmark

        refused = "N=1 C=64 K=8 size=8x8 f=3x3 groups=4"
        argv = ["--arch", "gfx1151", "--case", refused]
        self.assertEqual(benchmark.main(argv + ["--verify"]), 1)
        self.assertEqual(benchmark.main(argv), 0)


# ---------------------------------------------------------------------------
# GPU numerics
# ---------------------------------------------------------------------------


def _device_arch() -> str:
    try:
        from rocke.runtime.hip_module import get_device_arch

        return get_device_arch().split(":", 1)[0]
    except Exception:  # pragma: no cover - no device
        return ""


_DEVICE_ARCH = _device_arch()


def _gpu_skip(
    archs=(
        "gfx1030",
        "gfx1031",
        "gfx1032",
        "gfx1033",
        "gfx1034",
        "gfx1035",
        "gfx1036",
        "gfx1100",
        "gfx1150",
        "gfx1151",
        "gfx1200",
        "gfx1201",
    ),
) -> str:
    if not _DEVICE_ARCH:
        return "no GPU"
    if _DEVICE_ARCH not in archs:
        return arch_skip_reason(
            archs,
            f"FMA implicit-GEMM fwd numerics run on {', '.join(archs)}; "
            f"device is {_DEVICE_ARCH}",
        )
    return ""


_GPU_SKIP = _gpu_skip()

# The reference layout of a case: x [N, *in, C], w [K, *f, C / groups].
_CASES = (
    # 2-D, partial channel step, partial output tiles on both axes
    dict(N=2, C=24, K=40, size=(13, 17), f=(3, 3), pad=(1, 1)),
    # whole channel steps only, stride and dilation
    dict(
        N=1,
        C=32,
        K=128,
        size=(19, 23),
        f=(3, 3),
        pad=(2, 2),
        stride=(2, 1),
        dil=(2, 2),
    ),
    # 1x1, more than one tile of output channels
    dict(N=3, C=7, K=200, size=(9, 11), f=(1, 1)),
    # groups, rectangular filter, no padding
    dict(N=2, C=24, K=36, groups=3, size=(11, 14), f=(2, 5), stride=(1, 2)),
    # depthwise
    dict(N=1, C=20, K=20, groups=20, size=(12, 12), f=(3, 3), pad=(1, 1)),
    # 1-D
    dict(N=2, C=17, K=33, size=(50,), f=(5,), pad=(2,), stride=(2,)),
    # 3-D
    dict(N=1, C=10, K=18, size=(5, 9, 8), f=(3, 2, 3), pad=(1, 0, 1), stride=(1, 2, 1)),
)

# (p_act, p_act_p0, p_act_p1, p_act_p2)
_ACTS = (
    (ACT_RELU, 0.0, 6.0, 0.1),  # leaky below 0, clipped at 6
    (ACT_RELU, 0.0, float(np.finfo(np.float32).max), 0.0),  # plain ReLU
    (ACT_SIGMOID, 0.0, 0.0, 0.0),
    (ACT_TANH, 0.0, 0.0, 0.0),
    (ACT_ELU, 0.7, 0.0, 0.0),
    (ACT_GELU, 0.0, 0.0, 0.0),
    (ACT_GELU_APPROX_TANH, 0.0, 0.0, 0.0),
    (ACT_SWISH, 1.5, 0.0, 0.0),
    (ACT_SOFTPLUS, 2.0, 0.0, 0.0),
    (ACT_IDENTITY, 0.0, 0.0, 0.0),
)

# One variant per element type for the fused tails: (dtype, channels_last, tile_n).
_TAIL_VARIANTS = (("fp32", True, 64), ("fp16", False, 32), ("bf16", True, 128))

_TOLERANCE = {"fp32": 2e-5, "fp16": 2e-3, "bf16": 2e-2}


def _activation_reference(v, mode, p0, p1, p2):
    if mode == ACT_RELU:
        return np.where(v <= p0, p2 * (v - p0) + p0, np.minimum(v, p1))
    if mode == ACT_SIGMOID:
        return 1.0 / (1.0 + np.exp(-v))
    if mode == ACT_TANH:
        return np.tanh(v)
    if mode == ACT_ELU:
        return np.where(v > 0.0, v, p0 * np.expm1(np.minimum(v, 0.0)))
    if mode == ACT_GELU:
        return 0.5 * v * (1.0 + np.vectorize(math.erf)(v / math.sqrt(2.0)))
    if mode == ACT_GELU_APPROX_TANH:
        return (
            0.5 * v * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (v + 0.044715 * v**3)))
        )
    if mode == ACT_SWISH:
        return v / (1.0 + np.exp(-p0 * v))
    if mode == ACT_SOFTPLUS:
        return np.log1p(np.exp(p0 * v)) / p0
    return v


def _as_launched(act):
    """An ``_ACTS`` row with its parameters as the kernel takes them: fp32."""
    mode, *params = act
    return (mode, *(float(np.float32(p)) for p in params))


def _compile(spec):
    from rocke import compile_kernel

    arch = _DEVICE_ARCH
    return compile_kernel(build_conv_fwd_fma_igemm(spec, arch=arch), arch=arch)


def _launch(spec, artifact, case, out_size, operands, act=None, after_act=False):
    """One launch of ``artifact`` on ``case``: the decoded output, [N, *out, K].

    ``operands`` holds the stored host arrays in the reference layout: ``A``,
    ``B``, ``bias`` (without one a ``has_bias`` spec is launched with
    ``p_has_bias`` 0 and a null bias pointer) and ``residual``. ``act`` is the
    ``_ACTS`` row of a ``has_act`` spec; ``after_act`` adds the residual after
    the activation instead of before it."""
    from rocke.numeric import storage
    from rocke.runtime.device_array import DeviceArray
    from rocke.runtime.launcher import KernelLauncher, LaunchConfig

    dtype = spec.dtype
    n, c, k, groups = case["N"], case["C"], case["K"], case.get("groups", 1)
    size, filt = case["size"], case["f"]
    rank = len(size)
    stride = case.get("stride", (1,) * rank)
    pad = case.get("pad", (0,) * rank)
    dil = case.get("dil", (1,) * rank)
    bias = operands.get("bias")

    def to_layout(a):
        # [N, *spatial, C] -> [N, C, *spatial] for a channels-first kernel.
        if spec.channels_last:
            return a
        return np.ascontiguousarray(np.moveaxis(a, -1, 1))

    values = {}
    buffers = []

    def on_device(name, host):
        buffers.append(DeviceArray(to_layout(host), dtype))
        values[name] = buffers[-1].data_ptr()
        return buffers[-1]

    on_device("A", operands["A"])
    on_device("B", operands["B"])
    y = on_device("D", poisoned((n, *out_size, k), dtype, byte=0xFF))
    if spec.has_bias:
        if bias is None:
            values["bias"] = 0
        else:
            buffers.append(DeviceArray(bias, dtype))
            values["bias"] = buffers[-1].data_ptr()
    if spec.has_residual:
        on_device("residual", operands["residual"])
        values["p_residual_after_act"] = int(after_act)
    if spec.has_act:
        mode, p0, p1, p2 = act
        values.update(p_act=mode, p_act_p0=p0, p_act_p1=p1, p_act_p2=p2)
        values["p_has_bias"] = int(bias is not None)

    def three(extents, fill):
        # The depth-first extents of a 1-D or 2-D problem are ``fill``.
        return (fill,) * (3 - rank) + tuple(extents)

    for names, extents in (
        (("p_Di", "p_Hi", "p_Wi"), three(size, 1)),
        (("p_Z", "p_Y", "p_X"), three(filt, 1)),
        (("p_Do", "p_Ho", "p_Wo"), three(out_size, 1)),
        (("p_sD", "p_sH", "p_sW"), three(stride, 1)),
        (("p_pD", "p_pH", "p_pW"), three(pad, 0)),
        (("p_dD", "p_dH", "p_dW"), three(dil, 1)),
    ):
        values.update(zip(names, extents))
    values.update(p_N=n, p_C=c, p_K=k, p_groups=groups)

    launcher = KernelLauncher(
        hsaco=artifact.hsaco,
        kernel_name=artifact.kernel_name,
        signature=conv_fwd_fma_igemm_signature(spec),
    )
    grid = conv_fwd_fma_igemm_grid(spec, n * math.prod(out_size), k // groups, groups)
    launcher(
        values, config=LaunchConfig(grid=grid, block=(BLOCK_SIZE, 1, 1), fence=True)
    )
    out = y.read()
    if not spec.channels_last:
        out = np.moveaxis(out, 1, -1)
    return storage.decode(out, dtype)


def _peak_error(spec, artifact, case, rng, act=None, with_bias=True, after_act=False):
    """Peak relative error of one launch of ``artifact`` on ``case``.

    ``act`` is the ``_ACTS`` row of a ``has_act`` spec; ``with_bias`` False
    launches it without a bias; ``after_act`` adds the residual after the
    activation instead of before it."""
    from rocke.numeric import storage
    from rocke.numeric.compare import peak_relative_error
    from rocke.numeric.conv import conv_fwd

    dtype = spec.dtype
    n, c, k, groups = case["N"], case["C"], case["K"], case.get("groups", 1)
    size, filt = case["size"], case["f"]
    rank = len(size)

    operands = dict(
        A=stored_uniform(rng, (n, *size, c), dtype),
        B=stored_uniform(rng, (k, *filt, c // groups), dtype),
    )
    ref = conv_fwd(
        storage.decode(operands["A"], dtype),
        storage.decode(operands["B"], dtype),
        stride=case.get("stride", (1,) * rank),
        padding=case.get("pad", (0,) * rank),
        dilation=case.get("dil", (1,) * rank),
        groups=groups,
    )
    out_size = ref.shape[1:-1]
    if spec.has_bias and with_bias:
        operands["bias"] = stored_uniform(rng, (k,), dtype)
        ref = ref + storage.decode(operands["bias"], dtype)
    if spec.has_residual:
        operands["residual"] = stored_uniform(rng, ref.shape, dtype)
        residual = storage.decode(operands["residual"], dtype)
        if not after_act:
            ref = ref + residual
    if spec.has_act:
        act = _as_launched(act)
        ref = _activation_reference(ref, *act)
    if spec.has_residual and after_act:
        ref = ref + residual

    out = _launch(
        spec, artifact, case, out_size, operands, act=act, after_act=after_act
    )
    return peak_relative_error(out, ref)


@pytest.mark.gpu
@unittest.skipIf(_GPU_SKIP, _GPU_SKIP)
class TestConvFwdFmaIgemmGpu(unittest.TestCase):
    def _check(self, spec, artifact, case, rng, **launch):
        err = _peak_error(spec, artifact, case, rng, **launch)
        self.assertLess(
            err, _TOLERANCE[spec.dtype], f"{spec.kernel_name()} {case} {launch}: {err}"
        )

    def test_layouts_dtypes_and_tiles(self):
        rng = np.random.default_rng(0)
        for dtype, channels_last, tile_n in itertools.product(
            _DTYPES, (True, False), _TILES
        ):
            spec = ConvFwdFmaIgemmSpec(
                dtype=dtype, channels_last=channels_last, tile_n=tile_n
            )
            artifact = _compile(spec)
            for case in _CASES:
                with self.subTest(kernel=spec.kernel_name(), case=case):
                    self._check(spec, artifact, case, rng)

    def test_bias(self):
        rng = np.random.default_rng(1)
        for dtype, channels_last, tile_n in _TAIL_VARIANTS:
            spec = ConvFwdFmaIgemmSpec(
                dtype=dtype, channels_last=channels_last, tile_n=tile_n, has_bias=True
            )
            artifact = _compile(spec)
            for case in (_CASES[0], _CASES[3], _CASES[6]):
                with self.subTest(kernel=spec.kernel_name(), case=case):
                    self._check(spec, artifact, case, rng)

    def test_activations(self):
        rng = np.random.default_rng(2)
        for dtype, channels_last, tile_n in _TAIL_VARIANTS:
            spec = ConvFwdFmaIgemmSpec(
                dtype=dtype, channels_last=channels_last, tile_n=tile_n, **_TAILS[2]
            )
            artifact = _compile(spec)
            for act, with_bias in itertools.product(_ACTS, (True, False)):
                with self.subTest(
                    kernel=spec.kernel_name(), act=act, with_bias=with_bias
                ):
                    self._check(
                        spec, artifact, _CASES[0], rng, act=act, with_bias=with_bias
                    )

    def test_elu_and_gelu_over_their_range(self):
        # A 1x1 convolution of one channel by a unit weight, without a bias,
        # hands each input to the activation unchanged.
        spec = ConvFwdFmaIgemmSpec(dtype="fp32", tile_n=32, **_TAILS[2])
        artifact = _compile(spec)
        decades = np.logspace(-30.0, 0.0, 121)
        v = np.concatenate(
            [
                np.linspace(-40.0, 40.0, 16001),
                np.linspace(-1.0, 1.0, 4001),
                decades,
                -decades,
                [0.0, -0.0, -18.0, -1e30, 1e30],
            ]
        ).astype(np.float32)
        case = dict(N=1, C=1, K=1, size=v.shape, f=(1,))
        operands = dict(A=v.reshape(1, -1, 1), B=np.ones((1, 1, 1), np.float32))
        eps = float(np.finfo(np.float32).eps)
        for act in (_ACTS[4], _ACTS[5]):
            act = _as_launched(act)
            ref = _activation_reference(v.astype(np.float64), *act)
            if act[0] == ACT_ELU:
                allowed = 4.0 * np.spacing(np.abs(ref).astype(np.float32))
            else:
                # 1 + erf cancels below 0, where the bound is absolute.
                allowed = 4.0 * eps * np.maximum(np.abs(ref), 1.0)
            out = _launch(spec, artifact, case, v.shape, operands, act=act)
            excess = np.abs(out.reshape(-1) - ref) - allowed
            worst = int(np.argmax(excess))
            with self.subTest(act=act):
                self.assertLessEqual(
                    excess[worst],
                    0.0,
                    f"v={v[worst]!r}: {out.reshape(-1)[worst]!r}, not {ref[worst]!r}",
                )

    def test_residual(self):
        rng = np.random.default_rng(3)
        for dtype, channels_last, tile_n in _TAIL_VARIANTS:
            spec = ConvFwdFmaIgemmSpec(
                dtype=dtype, channels_last=channels_last, tile_n=tile_n, **_TAILS[3]
            )
            artifact = _compile(spec)
            for act, after_act, case in itertools.product(
                (_ACTS[0], _ACTS[6], _ACTS[9]), (False, True), (_CASES[0], _CASES[3])
            ):
                with self.subTest(
                    kernel=spec.kernel_name(), act=act, after_act=after_act, case=case
                ):
                    self._check(spec, artifact, case, rng, act=act, after_act=after_act)

    def test_benchmark_verifies_what_it_times(self):
        from benchmarks.common import benchmark_conv_fwd_fma_igemm as benchmark

        argv = [
            "--verify",
            "--repeats",
            "1",
            "--iters",
            "1",
            "--warmup",
            "1",
            "--cooldown",
            "0",
            "--case",
            "N=2 C=24 K=40 size=13x17 f=3x3 pad=1x1",
            "--case",
            "N=1 C=32 K=96 size=5x9x8 f=3x2x3 pad=1x0x1 stride=1x2x1 groups=2",
            "--case",
            "N=2 C=17 K=33 size=50 f=5 pad=2 stride=2",
        ]
        for dtype, layout, tail, variants in (
            ("fp32", "NHWC", "none", "sweep"),
            ("fp16", "NCHW", "bias", "default"),
            ("bf16", "NHWC", "bias_act", "default"),
            ("fp16", "NCHW", "residual", "sweep"),
        ):
            with self.subTest(dtype=dtype, layout=layout, tail=tail, variants=variants):
                selected = [
                    "--dtype",
                    dtype,
                    "--layout",
                    layout,
                    "--tail",
                    tail,
                    "--variants",
                    variants,
                ]
                self.assertEqual(benchmark.main(argv + selected), 0)


if __name__ == "__main__":
    unittest.main()
