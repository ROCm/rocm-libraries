# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""GPU check of the group-fast launch raster (``group_fast_raster``, "gfr") and
of the RDNA4 forward K-loop knobs it ships beside (``uniform_k_decode``,
``regt_prefetch``, ``lds_swizzle``).

The kernel reads the conv group from ``blockIdx.y`` and the M tile from
``blockIdx.z``, so every launcher has to launch (N tiles, groups, M tiles). The
problems here have a different number of M tiles than groups: on the default
(N tiles, M tiles, groups) grid the kernel would skip M tiles or groups, leaving
the NaN that D is filled with. The grid is taken from each function a launch path
uses (the spec's and the dispatcher's / cached sweep's), and the result must equal
the knob-off kernel's bit for bit and match the float64 reference.

The K-loop knobs run over tile_k 32 / 64 / 128 and over problems whose per-group
channel count divides the tile (the fast K loop) and does not (the
``uniform_k_decode`` fallback loop), each alone (``rtp1``, ``ukd``) and together.
The split-K cases run the same knobs over a split-K stage-1 binary: the fp32
slabs it stores must equal the knob-off kernel's, and their sum the reference.
"""

from __future__ import annotations

import dataclasses
import functools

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

# M = N * Ho * Wo; tile_m 64. Per-group channels (cpg) against tile_k:
# cpg 64 divides tile_k 32 / 64, 96 divides tile_k 32 only, 128 divides all three,
# so tile_k 64 / 128 on cpg 96 (and 128 on cpg 64) take the uniform_k_decode
# fallback loop (``cpg % tile_k != 0``).
_PROBLEMS = {
    # More M tiles than groups, and fewer.
    "m_gt_groups": ConvProblem(
        N=2, Hi=14, Wi=14, C=128, K=128, Y=3, X=3, pH=1, pW=1, groups=2
    ),
    "m_lt_groups": ConvProblem(
        N=1, Hi=11, Wi=11, C=512, K=512, Y=3, X=3, pH=1, pW=1, groups=8
    ),
    "cpg96": ConvProblem(
        N=2, Hi=14, Wi=14, C=192, K=192, Y=3, X=3, pH=1, pW=1, groups=2
    ),
    "cpg128": ConvProblem(
        N=2, Hi=14, Wi=14, C=256, K=256, Y=3, X=3, pH=1, pW=1, groups=2
    ),
}
_KNOBS = {
    "gfr": dict(group_fast_raster=True),
    "rtp1": dict(regt_prefetch=1),
    "ukd": dict(uniform_k_decode=True),
    "gfr_ukd_lxs_rtp1": dict(
        group_fast_raster=True,
        uniform_k_decode=True,
        lds_swizzle=True,
        regt_prefetch=1,
    ),
}
# The split-K forward binary does not take group_fast_raster; ukd, rtp1 and lxs
# start at the slice's k_lo and end at its k_hi.
_SPLIT_PROBLEMS = {
    "cpg96": ConvProblem(N=2, Hi=14, Wi=14, C=96, K=128, Y=3, X=3, pH=1, pW=1),
    "cpg128": ConvProblem(N=2, Hi=14, Wi=14, C=128, K=128, Y=3, X=3, pH=1, pW=1),
}
_SPLIT_KNOBS = {
    "ukd": dict(uniform_k_decode=True),
    "rtp1": dict(regt_prefetch=1),
    "ukd_lxs_rtp1": dict(uniform_k_decode=True, lds_swizzle=True, regt_prefetch=1),
}
_TOL = {"fp16": 5e-3, "bf16": 2e-2}


@functools.lru_cache(maxsize=None)
def _compiled(spec, arch):
    from rocke import compile_kernel

    return compile_kernel(build_implicit_gemm_conv(spec, arch=arch), arch=arch)


def _launch(spec, arch, a, b, grid, *, split_k=1):
    """Run ``spec`` and return D; a split-K stage-1 binary (``split_k`` > 1)
    returns its fp32 ``[split_k][M][K]`` workspace instead (D is not written)."""
    from rocke.runtime.hip_module import Runtime
    from rocke.runtime.host_buffers import as_u8_buffer
    from rocke.runtime.launcher import DeviceMem, KernelLauncher, LaunchConfig

    p = spec.problem
    artifact = _compiled(spec, arch)
    rt = Runtime()
    d = np.empty((p.N, p.Ho, p.Wo, p.K), dtype=a.dtype)
    ws = np.empty((split_k, p.M, p.K), dtype=np.float32)
    a_dev, b_dev, d_dev, ws_dev = (DeviceMem(x.nbytes) for x in (a, b, d, ws))
    rt.memcpy_h2d(a_dev.ptr(), as_u8_buffer(a), a.nbytes)
    rt.memcpy_h2d(b_dev.ptr(), as_u8_buffer(b), b.nbytes)
    rt.memset(d_dev.ptr(), 0xFF, d.nbytes)  # NaN: an unwritten tile shows
    rt.memset(ws_dev.ptr(), 0xFF, ws.nbytes)
    launcher = KernelLauncher(
        hsaco=artifact.hsaco,
        kernel_name=artifact.kernel_name,
        signature=conv_args_signature(spec.data.dtype_a, two_stage=split_k > 1),
    )
    args = ConvArgs.from_problem(
        p, tile_m=spec.tile_m, tile_n=spec.tile_n, tile_k=spec.tile_k
    )
    extra = dict(split_k=split_k, ws_ptr=ws_dev.ptr(), ws_bytes=ws.nbytes)
    launcher(
        args.to_launch_values(
            a_dev.ptr(),
            b_dev.ptr(),
            d_dev.ptr(),
            a.nbytes,
            b.nbytes,
            d.nbytes,
            **(extra if split_k > 1 else {}),
        ),
        config=LaunchConfig(
            grid=grid, block=(spec.launch_block_size, 1, 1), fence=True
        ),
    )
    if split_k > 1:
        rt.memcpy_d2h(as_u8_buffer(ws), ws_dev.ptr(), ws.nbytes)
        return ws
    rt.memcpy_d2h(as_u8_buffer(d), d_dev.ptr(), d.nbytes)
    return d


def _base_spec(p, dtype, tile_k, name):
    return ImplicitGemmConvSpec(
        problem=p,
        name=name,
        data=ConvDataSpec(dtype_a=dtype, dtype_b=dtype, dtype_d=dtype),
        tile_m=64,
        tile_n=64,
        tile_k=tile_k,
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


def _operands(p, dtype):
    rng = np.random.default_rng(3)
    a = storage.encode(rng.uniform(-1, 1, (p.N, p.Hi, p.Wi, p.C)), dtype)
    b = storage.encode(rng.uniform(-1, 1, (p.K, p.Y, p.X, p.cpg)), dtype)
    return a, b


def _same_bits(got, want):
    if got.dtype == np.float32:
        return np.array_equal(got.view(np.uint32), want.view(np.uint32))
    return np.array_equal(got.view(np.uint16), want.view(np.uint16))


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
@pytest.mark.parametrize("tile_k", [32, 64, 128])
@pytest.mark.parametrize("pname", list(_PROBLEMS))
@pytest.mark.parametrize("knobs", list(_KNOBS))
def test_every_group_and_m_tile_is_written(knobs, pname, tile_k, dtype):
    arch = current_device_arch_in(("gfx1200", "gfx1201"), subject="the RDNA4 raster")
    p = _PROBLEMS[pname]
    off = _base_spec(p, dtype, tile_k, f"gfr_{knobs}_{dtype}_{pname}_{tile_k}")
    on = dataclasses.replace(off, **_KNOBS[knobs])
    for spec in (off, on):
        ok, why = is_valid_spec_for_problem(spec, p, arch)
        assert ok, why
    a, b = _operands(p, dtype)
    plain = implicit_gemm_conv_grid(off)
    if on.group_fast_raster:
        grids = {
            implicit_gemm_conv_grid(on),
            ConvArgs.from_problem(p, tile_m=on.tile_m, tile_n=on.tile_n).grid(
                group_fast_raster=True
            ),
        }
        assert grids == {(plain[0], plain[2], plain[1])}
        assert plain[1] != plain[2]  # the swap is visible
        grid = grids.pop()
    else:
        assert implicit_gemm_conv_grid(on) == plain
        grid = plain
    want = _launch(off, arch, a, b, plain)
    got = _launch(on, arch, a, b, grid)
    assert _same_bits(got, want)
    ref = conv_fwd_reference(storage.decode(a, dtype), storage.decode(b, dtype), p)
    out = storage.decode(got, dtype).astype(np.float64)
    assert not np.isnan(out).any()
    err = np.max(np.abs(out - ref)) / np.max(np.abs(ref))
    assert err < _TOL[dtype], err


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
@pytest.mark.parametrize("split_k", [2, 3])
@pytest.mark.parametrize("tile_k", [32, 64, 128])
@pytest.mark.parametrize("pname", list(_SPLIT_PROBLEMS))
@pytest.mark.parametrize("knobs", list(_SPLIT_KNOBS))
def test_split_k_slabs_match_with_the_k_loop_knobs(
    knobs, pname, tile_k, split_k, dtype
):
    arch = current_device_arch_in(("gfx1200", "gfx1201"), subject="the RDNA4 split-K")
    p = _SPLIT_PROBLEMS[pname]
    off = dataclasses.replace(
        _base_spec(p, dtype, tile_k, f"sk_{knobs}_{dtype}_{pname}_{tile_k}_{split_k}"),
        split_k=split_k,
        vector_size_c=1,
    )
    on = dataclasses.replace(off, **_SPLIT_KNOBS[knobs])
    for spec in (off, on):
        ok, why = is_valid_spec_for_problem(spec, p, arch)
        assert ok, why
    a, b = _operands(p, dtype)
    grid = ConvArgs.from_problem(
        p, tile_m=on.tile_m, tile_n=on.tile_n, tile_k=on.tile_k
    ).grid(split_k)
    want = _launch(off, arch, a, b, grid, split_k=split_k)
    got = _launch(on, arch, a, b, grid, split_k=split_k)
    assert not np.isnan(got).any()  # every slab element is written
    assert _same_bits(got, want)
    ref = conv_fwd_reference(storage.decode(a, dtype), storage.decode(b, dtype), p)
    out = got.astype(np.float64).sum(axis=0).reshape(ref.shape)
    err = np.max(np.abs(out - ref)) / np.max(np.abs(ref))
    assert err < _TOL[dtype], err
