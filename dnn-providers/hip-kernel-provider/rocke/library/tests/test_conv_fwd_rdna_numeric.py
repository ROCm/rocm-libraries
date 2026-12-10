# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Numeric gate for the RDNA forward implicit-GEMM knobs on a real device.

Each case builds one forward kernel for the device's own RDNA target (gfx11 or
gfx12) with ``uniform_k_decode``, ``regt_prefetch``, ``lds_swizzle``,
``group_fast_raster`` or the tile_k 128 axis, alone or combined, in fp16 and
bf16, and verifies its output with ``rocke.run_manifest --verify`` against the
numpy fp32 reference. No torch.

Skipped without a gfx11 / gfx12 RDNA device. Run it as a script, not under
pytest, in a process that has touched HIP:
    python3 rocke/library/tests/test_conv_fwd_rdna_numeric.py
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import tempfile
import unittest

import pytest

from kernels.common.conv_abi import conv_manifest_args_signature
from kernels.common.conv_implicit_gemm import (
    ConvDataSpec,
    ConvProblem,
    ImplicitGemmConvSpec,
    build_implicit_gemm_conv,
    implicit_gemm_conv_grid,
    is_valid_spec,
)
from rocke.core.arch import ArchTarget
from rocke.helpers import compile_kernel, make_conv_manifest, write_artifact
from rocke.runtime.hip_module import get_device_arch
from rocke.tests.subprocess_launcher import (
    rocke_python_command,
    rocke_subprocess_env,
)

pytestmark = pytest.mark.gpu

_LIBDIR = pathlib.Path(__file__).resolve().parents[1]  # the library root
_RDNA_FAMILIES = ("gfx11_rdna", "gfx12_rdna")


def _device_is_rdna(arch) -> bool:
    if not arch:
        return False
    try:
        return ArchTarget.from_gfx(arch).target_family in _RDNA_FAMILIES
    except Exception:  # an arch the catalogue does not know
        return False


ARCH = get_device_arch(0)

_DENSE = dict(N=2, Hi=14, Wi=14, C=64, K=128, Y=3, X=3, pH=1, pW=1)
_GROUPED = dict(N=1, Hi=10, Wi=10, C=128, K=128, Y=3, X=3, pH=1, pW=1, groups=2)

# (case id, problem, spec overrides). The base tile is 64x64x32 over 2x2 waves,
# mem pipeline, cshuffle epilogue, 8-wide vectors.
_CASES = (
    ("plain", _DENSE, {}),
    ("ukd", _DENSE, dict(uniform_k_decode=True)),
    ("rtp1", _DENSE, dict(regt_prefetch=1)),
    ("ukd_rtp1", _DENSE, dict(uniform_k_decode=True, regt_prefetch=1)),
    ("lxs", _DENSE, dict(lds_swizzle=True)),
    (
        "lxs_rtp1_ukd_tile128m",
        _DENSE,
        dict(tile_m=128, lds_swizzle=True, regt_prefetch=1, uniform_k_decode=True),
    ),
    ("tile_k128", _DENSE, dict(tile_k=128)),
    (
        "tile_k128_lxs_rtp1_ukd",
        _DENSE,
        dict(tile_k=128, lds_swizzle=True, regt_prefetch=1, uniform_k_decode=True),
    ),
    ("gfr", _GROUPED, dict(group_fast_raster=True)),
    (
        "gfr_ukd_lxs_rtp1",
        _GROUPED,
        dict(
            group_fast_raster=True,
            uniform_k_decode=True,
            lds_swizzle=True,
            regt_prefetch=1,
        ),
    ),
    ("grouped_rtp1", _GROUPED, dict(regt_prefetch=1)),
)


def make_spec(problem: dict, dtype: str, overrides: dict) -> ImplicitGemmConvSpec:
    base = dict(
        problem=ConvProblem(**problem),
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
        vector_size_a=8,
        vector_size_b=8,
        vector_size_c=8,
    )
    base.update(overrides)
    return ImplicitGemmConvSpec(**base)


def build_case(arch: str, dtype: str, problem: dict, overrides: dict, out_dir):
    """Compile one case for ``arch`` and write its hsaco + conv manifest into
    ``out_dir``; returns the manifest path."""
    spec = make_spec(problem, dtype, overrides)
    ok, why = is_valid_spec(spec, arch)
    if not ok:
        raise ValueError(f"spec invalid for {arch}: {why}")
    artifact = compile_kernel(build_implicit_gemm_conv(spec, arch=arch), arch=arch)
    p = spec.problem
    manifest = make_conv_manifest(
        artifact=artifact,
        block_m=spec.tile_m,
        block_n=spec.tile_n,
        block_k=spec.tile_k,
        threads_per_block=spec.block_size,
        conv=[
            p.N,
            p.Hi,
            p.Wi,
            p.C,
            p.K,
            p.Y,
            p.X,
            p.sH,
            p.sW,
            p.pH,
            p.pW,
            p.dH,
            p.dW,
        ],
        groups=p.groups,
        cpg=p.C // p.groups,
        kpg=p.K // p.groups,
        conv_layout="implicit_gemm",
        args_signature=conv_manifest_args_signature(dtype, conv_layout="implicit_gemm"),
        dtype=dtype,
        # The launch grid is the spec's own: group_fast_raster swaps y and z.
        grid_explicit=list(implicit_gemm_conv_grid(spec)),
        warmup_iters=1,
        timed_iters=1,
        extra={"dtype": dtype},
        notes="RDNA forward knob numeric gate",
    )
    paths = write_artifact(artifact, pathlib.Path(out_dir), manifest)
    return pathlib.Path(paths["hsaco"]), pathlib.Path(paths["manifest"])


@unittest.skipUnless(
    _device_is_rdna(ARCH), f"needs a gfx11 / gfx12 RDNA device (found {ARCH})"
)
class TestFwdRdnaKnobsNumeric(unittest.TestCase):
    def _verify(self, hsaco, manifest):
        env = rocke_subprocess_env(python_paths=[_LIBDIR])
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        r = subprocess.run(
            rocke_python_command(
                "-m", "rocke.run_manifest", str(hsaco), str(manifest), "--verify"
            ),
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
        return r.returncode, r.stdout + r.stderr

    def test_cases_match_the_numpy_reference(self):
        checked = 0
        for dtype in ("fp16", "bf16"):
            for case, problem, overrides in _CASES:
                with self.subTest(arch=ARCH, dtype=dtype, case=case):
                    with tempfile.TemporaryDirectory(prefix="rocke_fwd_rdna_") as d:
                        try:
                            hsaco, manifest = build_case(
                                ARCH, dtype, problem, overrides, d
                            )
                        except ValueError as why:
                            self.skipTest(str(why))
                        rc, out = self._verify(hsaco, manifest)
                        self.assertEqual(rc, 0, f"{case} {dtype}:\n{out[-2000:]}")
                        self.assertIn("bad=0", out)
                        checked += 1
        self.assertGreater(checked, 0, "no case was verified")


if __name__ == "__main__":
    unittest.main(verbosity=2)
