# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""GPU check of the group-fast launch raster (``group_fast_raster``, "gfr").

The kernel reads the conv group from ``blockIdx.y`` and the M tile from
``blockIdx.z``, so every launcher has to launch (N tiles, groups, M tiles). The
problems here have a different number of M tiles than groups: on the default
(N tiles, M tiles, groups) grid the kernel would skip M tiles or groups, leaving
the NaN that D is filled with. The grid is taken from each function a launch path
uses (the spec's and the dispatcher's / cached sweep's), and the result must equal
the knob-off kernel's bit for bit and match the float64 reference.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from builders.common.conv_reference import conv_fwd_reference
from kernels.common._conv_implicit_gemm_common import ConvDataSpec, ConvProblem
from kernels.common.conv_abi import conv_args_signature
from kernels.common.conv_args import ConvArgs
from kernels.common.conv_implicit_gemm import (
    ImplicitGemmConvSpec,
    build_implicit_gemm_conv,
    implicit_gemm_conv_grid,
    is_valid_spec_for_problem,
)
from rocke.numeric import storage
from rocke.tests.gpu import current_device_arch_in

pytestmark = pytest.mark.gpu

# M = N * Ho * Wo; tile_m 64. More M tiles than groups, and fewer.
_PROBLEMS = [
    ConvProblem(N=2, Hi=14, Wi=14, C=128, K=128, Y=3, X=3, pH=1, pW=1, groups=2),
    ConvProblem(N=1, Hi=11, Wi=11, C=512, K=512, Y=3, X=3, pH=1, pW=1, groups=8),
]
_KNOBS = {
    "gfr": {},
    "gfr_ukd_lxs_rtp1": dict(uniform_k_decode=True, lds_swizzle=True, regt_prefetch=1),
}


def _launch(spec, arch, a, b, grid):
    from rocke import compile_kernel
    from rocke.runtime.hip_module import Runtime
    from rocke.runtime.host_buffers import as_u8_buffer
    from rocke.runtime.launcher import DeviceMem, KernelLauncher, LaunchConfig

    p = spec.problem
    artifact = compile_kernel(build_implicit_gemm_conv(spec, arch=arch), arch=arch)
    rt = Runtime()
    d = np.empty((p.N, p.Ho, p.Wo, p.K), dtype=a.dtype)
    a_dev, b_dev, d_dev = (DeviceMem(x.nbytes) for x in (a, b, d))
    rt.memcpy_h2d(a_dev.ptr(), as_u8_buffer(a), a.nbytes)
    rt.memcpy_h2d(b_dev.ptr(), as_u8_buffer(b), b.nbytes)
    rt.memset(d_dev.ptr(), 0xFF, d.nbytes)  # NaN: an unwritten tile shows
    launcher = KernelLauncher(
        hsaco=artifact.hsaco,
        kernel_name=artifact.kernel_name,
        signature=conv_args_signature(spec.data.dtype_a),
    )
    args = ConvArgs.from_problem(p, tile_m=spec.tile_m, tile_n=spec.tile_n)
    launcher(
        args.to_launch_values(
            a_dev.ptr(), b_dev.ptr(), d_dev.ptr(), a.nbytes, b.nbytes, d.nbytes
        ),
        config=LaunchConfig(
            grid=grid, block=(spec.launch_block_size, 1, 1), fence=True
        ),
    )
    rt.memcpy_d2h(as_u8_buffer(d), d_dev.ptr(), d.nbytes)
    return d


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
@pytest.mark.parametrize("p", _PROBLEMS, ids=["m_gt_groups", "m_lt_groups"])
@pytest.mark.parametrize("knobs", list(_KNOBS))
def test_every_group_and_m_tile_is_written(knobs, p, dtype):
    arch = current_device_arch_in(("gfx1200", "gfx1201"), subject="the RDNA4 raster")
    off = ImplicitGemmConvSpec(
        problem=p,
        name=f"gfr_{knobs}_{dtype}_{p.groups}",
        data=ConvDataSpec(dtype_a=dtype, dtype_b=dtype, dtype_d=dtype),
        tile_m=64,
        tile_n=64,
        tile_k=64,
        warp_m=2,
        warp_n=2,
        warp_tile_m=16,
        warp_tile_n=16,
        warp_tile_k=16,
        wave_size=32,
        vector_size_a=8,
        vector_size_b=8,
        vector_size_c=8,
        pipeline="mem",
        epilogue="cshuffle",
    )
    on = dataclasses.replace(off, group_fast_raster=True, **_KNOBS[knobs])
    for spec in (off, on):
        ok, why = is_valid_spec_for_problem(spec, p, arch)
        assert ok, why
    rng = np.random.default_rng(3)
    a = storage.encode(rng.uniform(-1, 1, (p.N, p.Hi, p.Wi, p.C)), dtype)
    b = storage.encode(rng.uniform(-1, 1, (p.K, p.Y, p.X, p.cpg)), dtype)
    plain = implicit_gemm_conv_grid(off)
    grids = {
        implicit_gemm_conv_grid(on),
        ConvArgs.from_problem(p, tile_m=on.tile_m, tile_n=on.tile_n).grid(
            group_fast_raster=True
        ),
    }
    assert grids == {(plain[0], plain[2], plain[1])}
    assert plain[1] != plain[2]  # the swap is visible
    want = _launch(off, arch, a, b, plain)
    got = _launch(on, arch, a, b, grids.pop())
    assert np.array_equal(got.view(np.uint16), want.view(np.uint16))
    ref = conv_fwd_reference(storage.decode(a, dtype), storage.decode(b, dtype), p)
    out = storage.decode(got, dtype).astype(np.float64)
    assert not np.isnan(out).any()
    err = np.max(np.abs(out - ref)) / np.max(np.abs(ref))
    assert err < (2e-2 if dtype == "bf16" else 5e-3), err
