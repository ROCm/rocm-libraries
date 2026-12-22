# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Tests for the gfx950 wave64 MFMA small-C NHWC dgrad
(``conv_dgrad_smallc_mfma``: the GEMM over the flattened filter, col2im in LDS).

CPU: the spec validator, the AOT grid and the C++ engine's agreement with
Python (validator, kernel name, grid, LDS size). GPU (gfx950): 3x3 / 5x5 / 2x2
filters, C 4 / 8 / 16, image edges on every side and partial tiles, checked
against a float64 numpy dgrad of the stored operands.

Run:
    PYTHONPATH=rocke/platform/python:rocke/library python -m pytest \\
        rocke/library/tests/test_dgrad_smallc_mfma.py -v
"""

from __future__ import annotations

import unittest

import numpy as np
import pytest
from rocke.numeric import storage
from rocke.numeric.compare import peak_relative_error
from rocke.runtime.hip_module import get_device_arch
from rocke.tests.lanes import BUILD_VARIANT, arch_skip_reason, import_or_skip_until

from kernels.common.conv_dgrad_smallc_mfma import (
    DgradSmallcMfmaSpec,
    build_dgrad_smallc_mfma,
    dgrad_smallc_mfma_reason,
)
from kernels.common.conv_direct_grouped import DirectConvProblem

from ._direct_conv_numeric import direct_dgrad_reference, poisoned

GPU_ARCH = get_device_arch(0)


def _problem(N=2, H=32, W=40, C=4, K=128, KH=3, PAD=1, S=1, groups=1, dtype="fp16"):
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
        stride=S,
        dtype=dtype,
    )


class TestDgradSmallcMfmaSpecs(unittest.TestCase):
    def test_rejects(self):
        ok = DgradSmallcMfmaSpec(problem=_problem())
        self.assertIsNone(dgrad_smallc_mfma_reason(ok))
        self.assertIn("gfx942", dgrad_smallc_mfma_reason(ok, "gfx942"))
        for problem, knobs, needle in (
            (_problem(N=0), {}, "N must be >= 1 (got 0)"),
            (_problem(H=0), {}, "H must be >= 1 (got 0)"),
            (_problem(W=-3), {}, "W must be >= 1 (got -3)"),
            (_problem(S=2), {}, "stride 1"),
            (_problem(C=8, K=128, groups=2), {}, "ungrouped"),
            (_problem(), dict(waves=3), "waves 2 / 4 / 8"),
            (_problem(), dict(waves_per_eu=3), "waves_per_eu"),
        ):
            with self.subTest(needle=needle):
                why = dgrad_smallc_mfma_reason(
                    DgradSmallcMfmaSpec(problem=problem, **knobs)
                )
                self.assertIsNotNone(why)
                self.assertIn(needle, why)
        for problem, knobs in (
            (_problem(C=3), {}),
            (_problem(K=96), {}),
            (_problem(C=16), dict(out_w=32)),
        ):
            with self.subTest(problem=problem, knobs=knobs):
                self.assertIsNotNone(
                    dgrad_smallc_mfma_reason(
                        DgradSmallcMfmaSpec(problem=problem, **knobs)
                    )
                )

    def test_builder_raises_on_invalid_spec(self):
        spec = DgradSmallcMfmaSpec(problem=_problem(S=2))
        with self.assertRaises(ValueError):
            build_dgrad_smallc_mfma(spec, "gfx950")

    def test_aot_grid(self):
        from kernels.conv.direct_aot_jobs import (
            DIRECT_CAPABILITIES,
            _knob_grid,
            probe_problem,
        )
        from kernels.conv.direct_variants import make_direct_spec, validate_direct_spec

        variant = "direct_dgrad_smallc_mfma"
        _, caps_list = DIRECT_CAPABILITIES[variant]
        for caps in caps_list:
            for dtype in ("bf16", "fp16"):
                probe = probe_problem(caps, dtype, variant)
                n_ok = 0
                for knobs in _knob_grid(variant, "gfx950", dtype, caps):
                    spec = make_direct_spec(variant, probe, knobs)
                    n_ok += validate_direct_spec(variant, spec, "gfx950")[0]
                self.assertGreater(n_ok, 0, (caps, dtype))

    def test_engines_agree_on_specs(self):
        """The C++ engine's validator, kernel name, grid and LDS size match
        Python's (the byte-identity gate covers the IR of specs both build)."""
        eng = import_or_skip_until("rocke_library_engine", BUILD_VARIANT)
        from kernels.conv.engine_bridge import conv_dgrad_smallc_mfma_spec_to_dict

        specs = [
            DgradSmallcMfmaSpec(problem=_problem(**pkw), **knobs)
            for pkw, knobs in _CASES
            + (
                (dict(N=0), {}),
                (dict(H=0), {}),
                (dict(W=-3), {}),
                (dict(S=2), {}),
                (dict(C=3), {}),
                (dict(K=96), {}),
                (dict(C=8, groups=2), {}),
                (dict(C=16), dict(out_w=32)),
                (dict(C=16), dict(waves=8, out_h=8, out_w=32)),
                (dict(), dict(waves=3)),
                (dict(), dict(waves_per_eu=3)),
            )
        ]
        for arch in ("gfx950", "gfx942", "gfx1250"):
            for spec in specs:
                ok, why_cpp, name, grid, lds = eng.conv_dgrad_smallc_mfma_describe(
                    conv_dgrad_smallc_mfma_spec_to_dict(spec), arch
                )
                why = dgrad_smallc_mfma_reason(spec, arch)
                self.assertEqual(ok, why is None, (arch, spec, why, why_cpp))
                if why is not None:
                    self.assertEqual(why_cpp, why, (arch, spec))
                self.assertEqual(name, spec.kernel_name())
                self.assertEqual(lds, spec.lds_bytes())
                if why is None:
                    self.assertEqual(tuple(grid), spec.grid())


def _gpu_skip() -> str:
    if GPU_ARCH != "gfx950":
        return arch_skip_reason(("gfx950",), f"needs gfx950 (got {GPU_ARCH!r})")
    return ""


# (problem, knobs): image edges on every side, partial dX tiles, each filter
# the AOT grid builds, both dtypes, every wave count.
_CASES = (
    (dict(H=37, W=29), {}),
    (dict(H=33, W=45, C=16, dtype="bf16"), dict(out_h=8)),
    (dict(H=30, W=19, dtype="bf16"), dict(out_h=8, out_w=8)),
    (dict(H=21, W=50, dtype="bf16"), dict(waves=2)),
    (dict(H=27, W=31, C=16), dict(out_h=8, out_w=8, ck=128)),
    (dict(H=26, W=35, C=8, KH=5, PAD=2, dtype="bf16"), dict(ck=32, waves_per_eu=1)),
    (dict(N=3, H=40, W=70), dict(out_w=32)),
    (dict(H=24, W=66, dtype="bf16"), dict(waves=8, out_h=8, out_w=32)),
    (
        dict(H=17, W=130, K=64, KH=2, PAD=0, dtype="bf16"),
        dict(ck=32, waves=2, out_h=1, out_w=64),
    ),
)


@pytest.mark.gpu
@unittest.skipUnless(not _gpu_skip(), _gpu_skip() or "no GPU")
class TestDgradSmallcMfmaGpu(unittest.TestCase):
    def _check(self, spec):
        from kernels.common.conv_abi import conv_direct_args_signature
        from kernels.common.conv_args import ConvArgs
        from rocke import compile_kernel
        from rocke.runtime.device_array import DeviceArray
        from rocke.runtime.launcher import KernelLauncher, LaunchConfig

        p = spec.problem
        art = compile_kernel(build_dgrad_smallc_mfma(spec, GPU_ARCH), arch=GPU_ARCH)
        rng = np.random.default_rng(0)
        dy = storage.encode(rng.uniform(-1, 1, (p.N, p.Ho, p.Wo, p.total_k)), p.dtype)
        w = storage.encode(rng.uniform(-1, 1, (p.total_k, p.KH, p.KW, p.cpg)), p.dtype)
        # A poisoned dX: an element the kernel does not write fails.
        host = {"dy": dy, "w": w, "dx": poisoned((p.N, p.H, p.W, p.total_c), p.dtype)}
        dev = {name: DeviceArray(array, p.dtype) for name, array in host.items()}
        vals = ConvArgs.from_problem(p, direction="dgrad").to_launch_values(
            dev["dy"].data_ptr(),
            dev["w"].data_ptr(),
            dev["dx"].data_ptr(),
            host["dy"].nbytes,
            host["w"].nbytes,
            host["dx"].nbytes,
        )
        grid, block = spec.launch_geometry()
        KernelLauncher(
            hsaco=art.hsaco,
            kernel_name=art.kernel_name,
            signature=conv_direct_args_signature(p.dtype, direction="dgrad"),
        )(vals, config=LaunchConfig(grid=grid, block=block, fence=True))
        dx = storage.decode(dev["dx"].read(), p.dtype)
        ref = direct_dgrad_reference(
            p, storage.decode(dy, p.dtype), storage.decode(w, p.dtype)
        )
        err = peak_relative_error(dx, ref)
        self.assertLess(err, 1e-2, f"{spec}: rel err {err:.3g}")

    def test_dgrad_matches_the_reference(self):
        for pkw, knobs in _CASES:
            with self.subTest(problem=pkw, knobs=knobs):
                spec = DgradSmallcMfmaSpec(problem=_problem(**pkw), **knobs)
                self.assertIsNone(dgrad_smallc_mfma_reason(spec, GPU_ARCH))
                self._check(spec)
