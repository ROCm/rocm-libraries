# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The wave64 MFMA small-C stem dgrad (``conv_dgrad_smallc_mfma``, gfx950,
fp32 / TF32 storage): validator, AOT grid, C++/Python agreement on the spec
metadata, and (on a gfx950 GPU with torch) the dX it computes against
``torch.nn.grad.conv2d_input``.

The kernel's IR is byte-compared with its C++ twin by the parity pair
``library/tests/parity/conv_dgrad_smallc_mfma_emit.{py,c}`` and anchored by
the ``conv_dgrad_smallc_mfma`` representative-IR shard.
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

from kernels.common.conv_dgrad_smallc_mfma import (
    DgradSmallcMfmaSpec,
    build_dgrad_smallc_mfma,
    dgrad_smallc_mfma_reason,
)
from kernels.common.conv_direct_grouped import DirectConvProblem

GPU_ARCH = get_device_arch(0)
_VARIANT = "direct_dgrad_smallc_mfma"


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


_STEM = dict(waves_c=1, waves_p=8, tiles_c=5, tiles_p=3)

# (problem kwargs, spec knobs, expected substring of the refusal)
_REJECTS = (
    (dict(dtype="bf16"), _STEM, "unsupported dtype"),
    (dict(C=5), _STEM, "C 5 > 4"),
    (dict(K=60), _STEM, "multiple of 8"),
    (dict(groups=3, C=3, K=48), _STEM, "ungrouped"),
    (dict(dil_h=2), _STEM, "ungrouped, undilated"),
    (dict(KW=5), _STEM, "square filters"),
    (dict(PAD=7), _STEM, "PAD 7 outside"),
    (dict(KH=1, PAD=0), dict(_STEM, tiles_c=1), "filter 1 < stride 2"),
    (dict(S=0), _STEM, "stride 0"),
    (dict(N=0), _STEM, "N must be >= 1"),
    (dict(), dict(_STEM, out_h=31), "multiples of S"),
    (dict(), dict(_STEM, tiles_c=11), "column tiles"),
    (dict(), dict(_STEM, waves_c=3, tiles_c=3), "last pass empty"),
    (dict(), dict(_STEM, tiles_p=2), "dY window"),
    (dict(), dict(_STEM, tiles_p=5), "whole row of pixel tiles"),
    (dict(), dict(_STEM, waves_c=0), "waves and tiles"),
    (dict(), dict(_STEM, waves_p=24, tiles_p=4, out_h=64, out_w=64), "threads"),
    (dict(N=64, H=1024, W=1024), _STEM, "i32 byte offsets"),
)


class TestDgradSmallcMfmaSpecs(unittest.TestCase):
    def test_rejects(self):
        for pkw, knobs, needle in _REJECTS:
            with self.subTest(problem=pkw, knobs=knobs):
                spec = DgradSmallcMfmaSpec(problem=_problem(**pkw), **knobs)
                why = dgrad_smallc_mfma_reason(spec, "gfx950")
                self.assertIsNotNone(why)
                self.assertIn(needle, why)
        spec = DgradSmallcMfmaSpec(problem=_problem(), **_STEM)
        self.assertIsNone(dgrad_smallc_mfma_reason(spec, "gfx950"))
        self.assertIn("wave64", dgrad_smallc_mfma_reason(spec, "gfx1250"))

    def test_builder_raises_on_invalid_spec(self):
        spec = DgradSmallcMfmaSpec(problem=_problem(C=5), **_STEM)
        why = dgrad_smallc_mfma_reason(spec)
        with self.assertRaises(ValueError) as ctx:
            build_dgrad_smallc_mfma(spec)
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
        from kernels.conv.engine_bridge import conv_dgrad_smallc_mfma_spec_to_dict

        specs = []
        _, caps_list = DIRECT_CAPABILITIES[_VARIANT]
        for dtype in ("fp32", "tf32"):
            for caps in caps_list:
                probe = probe_problem(caps, dtype, _VARIANT)
                for knobs in _knob_grid(_VARIANT, "gfx950", dtype, caps):
                    specs.append(make_direct_spec(_VARIANT, probe, knobs))
        for pkw, knobs, _ in _REJECTS:
            specs.append(DgradSmallcMfmaSpec(problem=_problem(**pkw), **knobs))
        for arch in ("gfx950", "gfx1250", "gfx942"):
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
        return f"needs gfx950 (got {GPU_ARCH!r})"
    if not _HAS_TORCH:
        return "torch not importable"
    return ""


# (problem kwargs, spec knobs): every stem, extents that are not multiples
# of the tile, several column passes and both wave splits.
_GPU_CASES = (
    (dict(N=2, H=70, W=90), dict(waves_c=1, waves_p=8, tiles_c=5, tiles_p=3)),
    (dict(N=1, H=64, W=40), dict(waves_c=1, waves_p=4, tiles_c=5, tiles_p=6)),
    (dict(N=1, H=40, W=33), dict(waves_c=2, waves_p=4, tiles_c=1, tiles_p=6)),
    (
        dict(N=2, H=37, W=50, KH=3, S=1, PAD=1),
        dict(waves_c=1, waves_p=3, tiles_c=2, tiles_p=7, out_h=16, out_w=16),
    ),
    (
        dict(N=1, H=30, W=45, KH=3, S=1, PAD=1, C=4, K=32),
        dict(waves_c=1, waves_p=8, tiles_c=3, tiles_p=5, out_h=16, out_w=32),
    ),
    (
        dict(N=2, H=33, W=31, KH=3, S=2, PAD=1, K=48),
        dict(waves_c=1, waves_p=2, tiles_c=2, tiles_p=3, out_h=16, out_w=16),
    ),
)


@unittest.skipUnless(not _gpu_skip(), _gpu_skip() or "no GPU")
class TestDgradSmallcMfmaGpu(unittest.TestCase):
    def _check(self, spec):
        from kernels.common.conv_abi import conv_direct_args_signature
        from kernels.common.conv_args import ConvArgs
        from rocke import compile_kernel
        from rocke.runtime.hip_module import Runtime
        from rocke.runtime.launcher import KernelLauncher, LaunchConfig

        p = spec.problem
        art = compile_kernel(build_dgrad_smallc_mfma(spec, GPU_ARCH), arch=GPU_ARCH)
        torch.manual_seed(0)
        dy = torch.empty(p.N, p.Ho, p.Wo, p.total_k).uniform_(-1, 1)
        w = torch.empty(p.total_k, p.KH, p.KW, p.cpg).uniform_(-1, 1)
        dx = torch.zeros(p.N, p.H, p.W, p.total_c)
        rt = Runtime()

        def u8(t):
            return (ctypes.c_uint8 * t.nbytes).from_address(t.data_ptr())

        bufs = [rt.alloc(t.nbytes) for t in (dy, w, dx)]
        try:
            rt.memcpy_h2d(bufs[0], u8(dy), dy.nbytes)
            rt.memcpy_h2d(bufs[1], u8(w), w.nbytes)
            rt.memset(bufs[2], 0x7F, dx.nbytes)  # poison: every element is written
            vals = ConvArgs.from_problem(p, direction="dgrad").to_launch_values(
                *(int(v) for v in bufs), dy.nbytes, w.nbytes, dx.nbytes
            )
            grid, block = spec.launch_geometry()
            KernelLauncher(
                hsaco=art.hsaco,
                kernel_name=art.kernel_name,
                signature=conv_direct_args_signature(p.dtype, direction="dgrad"),
            )(vals, config=LaunchConfig(grid=grid, block=block, fence=True))
            rt.memcpy_d2h(u8(dx), bufs[2], dx.nbytes)
        finally:
            for v in bufs:
                rt.free(v)
        ref = torch.nn.grad.conv2d_input(
            (p.N, p.total_c, p.H, p.W),
            w.double().permute(0, 3, 1, 2),
            dy.double().permute(0, 3, 1, 2),
            stride=p.stride,
            padding=p.PAD,
        ).permute(0, 2, 3, 1)
        err = float((dx.double() - ref).abs().max() / ref.abs().max())
        self.assertLess(err, 1e-5 if p.dtype == "fp32" else 1e-4, f"{spec}: {err:.3g}")

    def test_dx(self):
        for dtype in ("fp32", "tf32"):
            for pkw, knobs in _GPU_CASES:
                with self.subTest(dtype=dtype, problem=pkw, knobs=knobs):
                    spec = DgradSmallcMfmaSpec(
                        problem=_problem(dtype=dtype, **pkw), **knobs
                    )
                    self.assertIsNone(dgrad_smallc_mfma_reason(spec, GPU_ARCH))
                    self._check(spec)


if __name__ == "__main__":
    unittest.main()
