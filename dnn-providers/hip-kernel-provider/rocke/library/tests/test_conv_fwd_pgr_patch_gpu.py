# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""GPU checks of two opt-in forward implicit-GEMM paths (MFMA: gfx942 / gfx950).

``prefetch_global_regs``: each iteration of the register-prefetch K loop reads
the next tile into VGPRs, so the last one reads a tile past the reduction. That
read must never reach D. With a ragged K (K_gemm % tile_k != 0) and A / B
allocated with a NaN-filled guard region past the live data, the flag-on
kernel's D must equal the flag-off kernel's bit for bit -- both when the buffer
range ends at the live data (the tail read is clamped to zero by the hardware)
and when it covers the guard (the tail read loads NaN into registers that are
never stored).

``patch``: the forward patch-embedding path reads B's rows through the runtime
filter-row stride. With B stored with padded rows (NaN in the padding) the patch
kernel's D must equal the knob-off kernel's bit for bit and match the float64
reference of the packed filter.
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
    is_valid_spec_for_problem,
)
from rocke.numeric import storage
from rocke.tests.gpu import current_device_arch_in

pytestmark = pytest.mark.gpu

_GUARD_BYTES = 64 * 1024


def _arch() -> str:
    return current_device_arch_in(("gfx942", "gfx950"), subject="the MFMA forward")


def _run(spec, arch, a_host, b_store, d_shape, *, a_bytes, b_bytes, overrides=None):
    """Launch ``spec`` on ``a_host`` / ``b_store`` (each followed on the device by
    a NaN guard region), binding A / B with ``a_bytes`` / ``b_bytes``. Returns
    D's stored bits."""
    from rocke import compile_kernel
    from rocke.runtime.hip_module import Runtime
    from rocke.runtime.host_buffers import as_u8_buffer
    from rocke.runtime.launcher import DeviceMem, KernelLauncher, LaunchConfig

    p = spec.problem
    artifact = compile_kernel(build_implicit_gemm_conv(spec, arch=arch), arch=arch)
    rt = Runtime()
    d_host = np.empty(d_shape, dtype=a_host.dtype)
    a_dev = DeviceMem(a_host.nbytes + _GUARD_BYTES)
    b_dev = DeviceMem(b_store.nbytes + _GUARD_BYTES)
    d_dev = DeviceMem(d_host.nbytes)
    # 0xFF bytes: NaN in fp16 and bf16, in the guards and in D before the launch
    rt.memset(a_dev.ptr(), 0xFF, a_host.nbytes + _GUARD_BYTES)
    rt.memset(b_dev.ptr(), 0xFF, b_store.nbytes + _GUARD_BYTES)
    rt.memset(d_dev.ptr(), 0xFF, d_host.nbytes)
    rt.memcpy_h2d(a_dev.ptr(), as_u8_buffer(a_host), a_host.nbytes)
    rt.memcpy_h2d(b_dev.ptr(), as_u8_buffer(b_store), b_store.nbytes)
    values = ConvArgs.from_problem(
        p, tile_m=spec.tile_m, tile_n=spec.tile_n
    ).to_launch_values(
        a_dev.ptr(), b_dev.ptr(), d_dev.ptr(), a_bytes, b_bytes, d_host.nbytes
    )
    values.update(overrides or {})
    launcher = KernelLauncher(
        hsaco=artifact.hsaco,
        kernel_name=artifact.kernel_name,
        signature=conv_args_signature(spec.data.dtype_a),
    )
    grid = (
        -(-spec.grid_N_gemm // spec.tile_n),
        -(-spec.grid_M // spec.tile_m),
        spec.grid_groups,
    )
    launcher(
        values,
        config=LaunchConfig(
            grid=grid, block=(spec.launch_block_size, 1, 1), fence=True
        ),
    )
    rt.memcpy_d2h(as_u8_buffer(d_host), d_dev.ptr(), d_host.nbytes)
    return d_host


def _check_close(out_bits, ref, dtype):
    out = storage.decode(out_bits, dtype).astype(np.float64)
    assert not np.isnan(out).any()
    err = np.max(np.abs(out - ref)) / max(1e-6, np.max(np.abs(ref)))
    assert err < (2e-2 if dtype == "bf16" else 5e-3), err


# ---------------------------------------------------------------- prefetch


# K_gemm = 3 * 3 * 40 = 360, not a multiple of tile_k 64 or 128: a ragged K.
_PGR_PROBLEM = ConvProblem(N=2, Hi=13, Wi=11, C=40, K=48, Y=3, X=3, pH=1, pW=1)


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
@pytest.mark.parametrize("tile_k", [64, 128])
@pytest.mark.parametrize("range_covers_guard", [False, True], ids=["live", "guard"])
def test_prefetch_tail_read_never_reaches_d(dtype, tile_k, range_covers_guard):
    _check_prefetch_tail(dtype, tile_k, range_covers_guard)


# The other synchronous pipelines the loop serves, and the LDS row pad the
# AOT grid pairs it with.
_PGR_LOOPS = [
    ("compv3", None),
    ("compv4", None),
    ("compv3", 16),
    ("compv4", 16),
    ("mem", 16),
]


@pytest.mark.parametrize("pipeline, lds_k_pad", _PGR_LOOPS, ids=str)
@pytest.mark.parametrize("range_covers_guard", [False, True], ids=["live", "guard"])
def test_prefetch_tail_read_on_each_loop(pipeline, lds_k_pad, range_covers_guard):
    _check_prefetch_tail(
        "bf16", 64, range_covers_guard, pipeline=pipeline, lds_k_pad=lds_k_pad
    )


def _check_prefetch_tail(
    dtype, tile_k, range_covers_guard, *, pipeline="mem", lds_k_pad=None
):
    arch = _arch()
    p = _PGR_PROBLEM
    off = ImplicitGemmConvSpec(
        problem=p,
        name=f"pgr_guard_{dtype}_{tile_k}_{pipeline}_{lds_k_pad}",
        data=ConvDataSpec(dtype_a=dtype, dtype_b=dtype, dtype_d=dtype),
        tile_m=32,
        tile_n=32,
        tile_k=tile_k,
        warp_m=2,
        warp_n=2,
        warp_tile_m=16,
        warp_tile_n=16,
        warp_tile_k=16,
        wave_size=64,
        vector_size_a=8,
        vector_size_b=8,
        pipeline=pipeline,
        epilogue="cshuffle",
        lds_k_pad=lds_k_pad,
    )
    on = dataclasses.replace(off, prefetch_global_regs=True)
    for spec in (off, on):
        ok, why = is_valid_spec_for_problem(spec, p, arch)
        assert ok, why
    assert (p.Y * p.X * p.C) % tile_k != 0
    rng = np.random.default_rng(1)
    a = storage.encode(rng.uniform(-1, 1, (p.N, p.Hi, p.Wi, p.C)), dtype)
    b = storage.encode(rng.uniform(-1, 1, (p.K, p.Y, p.X, p.C)), dtype)
    d_shape = (p.N, p.Ho, p.Wo, p.K)
    extra = _GUARD_BYTES if range_covers_guard else 0
    kw = dict(a_bytes=a.nbytes + extra, b_bytes=b.nbytes + extra)
    want = _run(off, arch, a, b, d_shape, **kw)
    got = _run(on, arch, a, b, d_shape, **kw)
    assert np.array_equal(got.view(np.uint16), want.view(np.uint16))
    ref = conv_fwd_reference(storage.decode(a, dtype), storage.decode(b, dtype), p)
    _check_close(got, ref, dtype)


# ------------------------------------------------------------------- patch


# A 4x4 stride-4 patch embedding folded to X == 1 (parity config 98's shape),
# and a 2-row patch with stride 2 over a wider image.
_PATCH_PROBLEMS = [
    ConvProblem(N=2, Hi=32, Wi=8, C=64, K=64, Y=4, X=1, sH=4, sW=1),
    ConvProblem(N=3, Hi=18, Wi=10, C=128, K=64, Y=2, X=1, sH=2, sW=2),
]
_ROW_PAD = 8  # extra elements after each filter row (NaN)


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
@pytest.mark.parametrize("p", _PATCH_PROBLEMS, ids=["patch4", "patch2"])
def test_patch_reads_a_padded_filter_row_stride(dtype, p):
    arch = _arch()
    on = ImplicitGemmConvSpec(
        problem=p,
        name=f"patch_stride_{dtype}_{p.Y}",
        data=ConvDataSpec(dtype_a=dtype, dtype_b=dtype, dtype_d=dtype),
        tile_m=32,
        tile_n=32,
        tile_k=64,
        warp_m=2,
        warp_n=2,
        warp_tile_m=16,
        warp_tile_n=16,
        warp_tile_k=16,
        wave_size=64,
        vector_size_a=8,
        vector_size_b=8,
        vector_size_c=8,
        pipeline="mem",
        epilogue="cshuffle",
        patch=True,
    )
    off = dataclasses.replace(on, patch=False)
    for spec in (off, on):
        ok, why = is_valid_spec_for_problem(spec, p, arch)
        assert ok, why
    rng = np.random.default_rng(2)
    a = storage.encode(rng.uniform(-1, 1, (p.N, p.Hi, p.Wi, p.C)), dtype)
    w = rng.uniform(-1, 1, (p.K, p.Y, p.X, p.C))
    # KYXC with ROW_PAD NaN elements after each (y, x) row of C channels
    padded = np.full((p.K, p.Y, p.X, p.C + _ROW_PAD), np.nan)
    padded[..., : p.C] = w
    b_store = storage.encode(padded, dtype)
    s_y = p.X * (p.C + _ROW_PAD)
    overrides = {
        "p_B_stride_k": p.Y * s_y,
        "p_B_stride_y": s_y,
        "p_B_stride_x": p.C + _ROW_PAD,
    }
    d_shape = (p.N, p.Ho, p.Wo, p.K)
    kw = dict(a_bytes=a.nbytes, b_bytes=b_store.nbytes, overrides=overrides)
    got = _run(on, arch, a, b_store, d_shape, **kw)
    want = _run(off, arch, a, b_store, d_shape, **kw)
    assert np.array_equal(got.view(np.uint16), want.view(np.uint16))
    packed = storage.decode(storage.encode(w, dtype), dtype)
    ref = conv_fwd_reference(storage.decode(a, dtype), packed, p)
    _check_close(got, ref, dtype)
