# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Shared helpers of the native-NCHW forward and dgrad benchmarks
(:mod:`benchmarks.common.benchmark_fwd_nchw_native_vs_transpose`,
:mod:`benchmarks.common.benchmark_dgrad_nchw_native_vs_transpose`): the shape
record, the NCHW <-> NHWC ``batched_transpose2d`` stage of the transpose
pipeline, LDS fitting of a direct spec, and the ``--timing`` protocol
(:func:`benchmarks.common.batched_timing.add_timing_arg`).

One image of an NCHW <-> NHWC swap is exactly one 2D transpose: ``[C, H*W]``
-> ``[H*W, C]``, batched over ``N``.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, replace
from statistics import median
from typing import Callable, Tuple

_TRANSPOSE_TILE = 64


_TRANSPOSE_VEC = 8


def _u8(t):
    return (ctypes.c_uint8 * t.nbytes).from_address(t.data_ptr())


def _fit_to_arch(spec, arch: str, is_valid: Callable) -> Tuple[object, bool]:
    """Shrink ``spec.ck`` then ``spec.tile_h`` until ``is_valid`` accepts it.

    Works for any frozen-dataclass spec with ``ck``/``tile_h``/``waves_n``/
    ``atom_k`` fields (e.g. ``DirectNongroupedConvSpec``) and an
    ``is_valid_*_spec`` oracle returning ``(ok, why)``.
    """
    min_ck = spec.atom_k
    for _ in range(8):
        ok, _why = is_valid(spec, arch)
        if ok:
            return spec, True
        if spec.ck // 2 >= min_ck:
            spec = replace(spec, ck=spec.ck // 2)
            continue
        if spec.tile_h > spec.waves_n and (spec.tile_h // 2) % spec.waves_n == 0:
            spec = replace(spec, tile_h=spec.tile_h // 2)
            continue
        break
    return spec, is_valid(spec, arch)[0]


@dataclass(frozen=True)
class Shape:
    N: int
    H: int
    W: int
    C: int
    K: int
    stride: int
    KH: int = 3
    KW: int = 3
    PAD: int = 1

    def label(self) -> str:
        return (
            f"N{self.N}H{self.H}W{self.W}C{self.C}K{self.K}"
            f"_{self.KH}x{self.KW}s{self.stride}p{self.PAD}"
        )


def _time_us(run: Callable[[], None], *, timing: str, warmup: int, iters: int) -> float:
    """Microseconds for one bound launch, per ``--timing``'s protocol."""
    if timing == "staged":
        from rocke.runtime.stall_gate import time_launches_staged

        samples = time_launches_staged(run, warmup=warmup, iters=iters)
        if not samples:
            return float("nan")
        return median(samples) * 1e3
    from rocke.runtime.launcher import time_launches

    ms = time_launches(run, warmup=warmup, iters=iters)
    return ms * 1e3


def _build_transpose(h_param: int, w_param: int, batch: int, arch: str):
    """Compile a batched 2D transpose over an ``[batch, h_param, w_param]``
    matrix, returning ``(artifact, spec, grid, block, signature)``."""
    from rocke import compile_kernel
    from rocke.instances.common.batched_transpose import (
        BatchedTranspose2DSpec,
        batched_transpose2d_grid,
        batched_transpose2d_signature,
        build_batched_transpose2d,
        is_valid_spec,
    )

    spec = BatchedTranspose2DSpec(
        tile_m=_TRANSPOSE_TILE, tile_n=_TRANSPOSE_TILE, vec=_TRANSPOSE_VEC, dtype="f16"
    )
    ok, why = is_valid_spec(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid batched-transpose spec: {why}")
    if h_param % spec.tile_m != 0 or w_param % spec.tile_n != 0:
        raise ValueError(
            f"transpose matrix [{h_param}, {w_param}] not divisible by tile "
            f"{spec.tile_m} (no edge masking in this kernel)"
        )
    artifact = compile_kernel(build_batched_transpose2d(spec, arch=arch), arch=arch)
    grid = batched_transpose2d_grid(h_param, w_param, batch, spec)
    block = (spec.block_size, 1, 1)
    sig = batched_transpose2d_signature(spec)
    return artifact, spec, grid, block, sig


def _bind_transpose(artifact, sig, grid, block, x_ptr, y_ptr, h_param, w_param, batch):
    from rocke.runtime.launcher import KernelLauncher, LaunchConfig

    launcher = KernelLauncher(
        hsaco=artifact.hsaco, kernel_name=artifact.kernel_name, signature=sig
    )
    stride_x = h_param * w_param
    stride_y = h_param * w_param
    values = {
        "X": int(x_ptr),
        "Y": int(y_ptr),
        "H": h_param,
        "W": w_param,
        "batch_stride_x": stride_x,
        "batch_stride_y": stride_y,
    }
    cfg = LaunchConfig(grid=grid, block=block)
    return launcher.bind(values, config=cfg), launcher, values, cfg
