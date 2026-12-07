# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The wave64 MFMA small-C stem wgrad (``conv_wgrad_smallc_mfma``, gfx950,
fp32 / TF32 storage): validator, AOT grid, C++/Python agreement on the spec
metadata, and (on a gfx950 GPU with torch) the dW it computes against
``torch.nn.grad.conv2d_weight``.

The kernel's IR is byte-compared with its C++ twin by the parity pair
``library/tests/parity/conv_wgrad_smallc_mfma_emit.{py,c}`` and anchored by
the ``conv_wgrad_smallc_mfma`` representative-IR shard.
"""

from __future__ import annotations

import ctypes
import importlib.util
import unittest

from rocke.runtime.hip_module import get_device_arch

_HAS_TORCH = importlib.util.find_spec("torch") is not None
if _HAS_TORCH:
    import torch

    torch.cuda.is_available()

from kernels.common.conv_direct_grouped import DirectConvProblem
from kernels.common.conv_wgrad_smallc_mfma import (
    WgradSmallcMfmaSpec,
    build_wgrad_smallc_mfma,
    wgrad_smallc_mfma_reason,
)

GPU_ARCH = get_device_arch(0)
_VARIANT = "direct_wgrad_smallc_mfma"


def _problem(
    N=2, H=40, W=48, C=3, K=64, KH=7, S=2, PAD=3, groups=1, dtype="fp32", **kw
):
    return DirectConvProblem(
        N=N,
        H=H,
        W=W,
        groups=groups,
        cpg=C // groups,
        kpg=K // groups,
        KH=KH,
        KW=kw.pop("KW", KH),
        PAD=PAD,
        stride=S,
        dtype=dtype,
        **kw,
    )


_STEM = {"waves": 4, "tiles_m": 1, "tile_h": 4, "tiles_per_block": 8}

# (problem kwargs, spec knobs, expected substring of the refusal)
_REJECTS = (
    ({"dtype": "bf16"}, _STEM, "unsupported dtype"),
    ({"C": 5}, _STEM, "C 5 > 4"),
    ({"groups": 3, "C": 3, "K": 48}, _STEM, "ungrouped"),
    ({"dil_h": 2}, _STEM, "ungrouped, undilated"),
    ({"KW": 5}, _STEM, "square filters"),
    ({"PAD": 7}, _STEM, "PAD 7 outside"),
    ({"S": 0}, _STEM, "stride 0"),
    ({"N": 0}, _STEM, "N must be >= 1"),
    ({"H": 3, "W": 3, "PAD": 0}, _STEM, "is empty"),
    ({}, dict(_STEM, tile_h=0), "must be >= 1"),
    ({}, dict(_STEM, tiles_per_block=0), "must be >= 1"),
    ({}, dict(_STEM, waves=17), "threads"),
    ({}, dict(_STEM, tile_h=256), "LDS"),
    ({}, dict(_STEM, tiles_m=8), "VGPRs"),
    ({"N": 64, "H": 1024, "W": 1024}, _STEM, "i32 byte offsets"),
)


class TestWgradSmallcMfmaSpecs(unittest.TestCase):
    def test_rejects(self):
        for pkw, knobs, needle in _REJECTS:
            with self.subTest(problem=pkw, knobs=knobs):
                spec = WgradSmallcMfmaSpec(problem=_problem(**pkw), **knobs)
                why = wgrad_smallc_mfma_reason(spec, "gfx950")
                self.assertIsNotNone(why)
                self.assertIn(needle, why)
        spec = WgradSmallcMfmaSpec(problem=_problem(), **_STEM)
        self.assertIsNone(wgrad_smallc_mfma_reason(spec, "gfx950"))
        self.assertIn("wave64", wgrad_smallc_mfma_reason(spec, "gfx1250"))

    def test_builder_raises_on_invalid_spec(self):
        spec = WgradSmallcMfmaSpec(problem=_problem(C=5), **_STEM)
        why = wgrad_smallc_mfma_reason(spec)
        with self.assertRaises(ValueError) as ctx:
            build_wgrad_smallc_mfma(spec)
        self.assertIn(why, str(ctx.exception))

    def test_aot_grid(self):
        from kernels.conv.direct_aot_jobs import (
            DIRECT_CAPABILITIES,
            _knob_grid,
            probe_problem,
        )
        from kernels.conv.direct_variants import make_direct_spec, validate_direct_spec

        _, caps_list = DIRECT_CAPABILITIES[_VARIANT]
        self.assertEqual(
            list(_knob_grid(_VARIANT, "gfx1250", "fp32", caps_list[0])), []
        )
        for dtype in ("fp32", "tf32"):
            for caps in caps_list:
                probe = probe_problem(caps, dtype, _VARIANT)
                n_ok = 0
                for knobs in _knob_grid(_VARIANT, "gfx950", dtype, caps):
                    spec = make_direct_spec(_VARIANT, probe, knobs)
                    n_ok += validate_direct_spec(_VARIANT, spec, "gfx950")[0]
                self.assertGreater(n_ok, 0, (dtype, caps))

    def test_engines_agree_on_specs(self):
        """The C++ validator, kernel name, grid and LDS size match Python's
        over the AOT grid and the rejected specs."""
        import pytest

        eng = pytest.importorskip("rocke_library_engine")
        from kernels.conv.direct_aot_jobs import (
            DIRECT_CAPABILITIES,
            _knob_grid,
            probe_problem,
        )
        from kernels.conv.direct_variants import make_direct_spec
        from kernels.conv.engine_bridge import conv_wgrad_smallc_mfma_spec_to_dict

        specs = []
        _, caps_list = DIRECT_CAPABILITIES[_VARIANT]
        for dtype in ("fp32", "tf32"):
            for caps in caps_list:
                probe = probe_problem(caps, dtype, _VARIANT)
                for knobs in _knob_grid(_VARIANT, "gfx950", dtype, caps):
                    specs.append(make_direct_spec(_VARIANT, probe, knobs))
        for pkw, knobs, _ in _REJECTS:
            specs.append(WgradSmallcMfmaSpec(problem=_problem(**pkw), **knobs))
        for arch in ("gfx950", "gfx1250", "gfx942"):
            for spec in specs:
                ok, why_cpp, name, grid, lds = eng.conv_wgrad_smallc_mfma_describe(
                    conv_wgrad_smallc_mfma_spec_to_dict(spec), arch
                )
                why = wgrad_smallc_mfma_reason(spec, arch)
                self.assertEqual(ok, why is None, (arch, spec, why, why_cpp))
                if why is not None:
                    self.assertEqual(why_cpp, why, (arch, spec))
                self.assertEqual(name, spec.kernel_name())
                self.assertEqual(lds, spec.lds_bytes())
                if why is None:
                    self.assertEqual(tuple(grid), spec.grid())


def _gpu_skip() -> str:
    if GPU_ARCH != "gfx950":
        return f"needs gfx950 (got {GPU_ARCH!r})"
    if not _HAS_TORCH:
        return "torch not importable"
    return ""


# (problem kwargs, spec knobs): every stem, extents that are not multiples
# of the tile, several channel tiles and tiles per block.
_GPU_CASES = (
    ({"N": 2, "H": 70, "W": 90}, _STEM),
    ({"N": 1, "H": 64, "W": 40}, dict(_STEM, tiles_per_block=32)),
    (
        {"N": 1, "H": 40, "W": 33},
        {"waves": 2, "tiles_m": 2, "tile_h": 2, "tiles_per_block": 3},
    ),
    ({"N": 2, "H": 37, "W": 50, "KH": 3, "S": 1, "PAD": 1}, dict(_STEM, tile_h=8)),
    (
        {"N": 1, "H": 30, "W": 45, "KH": 3, "S": 1, "PAD": 1, "C": 4, "K": 32},
        {"waves": 2, "tiles_m": 1, "tile_h": 2, "tiles_per_block": 4},
    ),
    ({"N": 2, "H": 33, "W": 31, "KH": 3, "S": 2, "PAD": 1, "K": 48}, _STEM),
)


@unittest.skipUnless(not _gpu_skip(), _gpu_skip() or "no GPU")
class TestWgradSmallcMfmaGpu(unittest.TestCase):
    def _check(self, spec):
        from kernels.common.conv_abi import conv_direct_args_signature
        from kernels.common.conv_args import ConvArgs
        from rocke import compile_kernel
        from rocke.runtime.hip_module import Runtime
        from rocke.runtime.launcher import KernelLauncher, LaunchConfig

        p = spec.problem
        art = compile_kernel(build_wgrad_smallc_mfma(spec, GPU_ARCH), arch=GPU_ARCH)
        torch.manual_seed(0)
        dy = torch.empty(p.N, p.Ho, p.Wo, p.total_k).uniform_(-1, 1)
        x = torch.empty(p.N, p.H, p.W, p.total_c).uniform_(-1, 1)
        dw = torch.zeros(p.total_k, p.KH, p.KW, p.cpg)
        rt = Runtime()

        def u8(t):
            return (ctypes.c_uint8 * t.nbytes).from_address(t.data_ptr())

        bufs = [rt.alloc(t.nbytes) for t in (dy, x, dw)]
        try:
            rt.memcpy_h2d(bufs[0], u8(dy), dy.nbytes)
            rt.memcpy_h2d(bufs[1], u8(x), x.nbytes)
            rt.memset(bufs[2], 0, dw.nbytes)  # the kernel adds into dW
            vals = ConvArgs.from_problem(p, direction="wgrad").to_launch_values(
                *(int(v) for v in bufs), dy.nbytes, x.nbytes, dw.nbytes
            )
            grid, block = spec.launch_geometry()
            KernelLauncher(
                hsaco=art.hsaco,
                kernel_name=art.kernel_name,
                signature=conv_direct_args_signature(p.dtype, direction="wgrad"),
            )(vals, config=LaunchConfig(grid=grid, block=block, fence=True))
            rt.memcpy_d2h(u8(dw), bufs[2], dw.nbytes)
        finally:
            for v in bufs:
                rt.free(v)
        ref = torch.nn.grad.conv2d_weight(
            x.double().permute(0, 3, 1, 2),
            (p.total_k, p.cpg, p.KH, p.KW),
            dy.double().permute(0, 3, 1, 2),
            stride=p.stride,
            padding=p.PAD,
        ).permute(0, 2, 3, 1)
        err = float((dw.double() - ref).abs().max() / ref.abs().max())
        self.assertLess(err, 1e-5 if p.dtype == "fp32" else 1e-4, f"{spec}: {err:.3g}")

    def test_dw(self):
        for dtype in ("fp32", "tf32"):
            for pkw, knobs in _GPU_CASES:
                with self.subTest(dtype=dtype, problem=pkw, knobs=knobs):
                    spec = WgradSmallcMfmaSpec(
                        problem=_problem(dtype=dtype, **pkw), **knobs
                    )
                    self.assertIsNone(wgrad_smallc_mfma_reason(spec, GPU_ARCH))
                    self._check(spec)


if __name__ == "__main__":
    unittest.main()
