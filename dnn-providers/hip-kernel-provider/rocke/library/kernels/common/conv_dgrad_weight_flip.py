# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Weight transform for a stride-1 dgrad run through the forward kernels.

A stride-1 dgrad is a forward convolution of dY with the filter flipped in
both spatial axes and its two channel axes swapped:

    dX[n, h, w, c] = sum_{k, y, x} dY[n, h + p'_h - y*d_h, ...] * W'[c, y, x, k]
    W'[g][c][y][x][k] = W[g][k][Y-1-y][X-1-x][c],   p' = d * (Y - 1) - p

so the forward kernel family (its tiles, LDS swizzle, register prefetch) can
serve dgrad once this kernel has written ``W'``. ``W`` is ``[G][kpg][T][cpg]``
(``T = Y * X`` taps, the KYXC layout every implicit-GEMM direction uses) and
``W'`` is ``[G][cpg][T][kpg]``.

The element type does not matter (a pure permutation of 16-bit values), so one
binary serves fp16 and bf16. Each thread moves an 8 x 8 block: eight 16-byte
loads (rows k..k+7, channels c..c+7 of one tap), a register transpose, eight
16-byte stores (rows c..c+7, outputs k..k+7 of the flipped tap). Neighbouring
threads own neighbouring k blocks, so every store instruction writes contiguous
memory. Requires ``kpg % 8 == 0`` and ``cpg % 8 == 0``.

Kernel signature::

    w_ptr   : i16 global ptr, readonly -- W  [G * kpg * T * cpg]
    wt_ptr  : i16 global ptr           -- W' [G * cpg * T * kpg]
    kpg     : i32 -- output channels per group (multiple of 8)
    cpg     : i32 -- input channels per group (multiple of 8)
    taps    : i32 -- Y * X
    w_bytes : i32 -- ABI boundary
    wt_bytes: i32 -- ABI boundary

Grid: ``(ceil(kpg / (8 * block_size)), cpg / 8, G * taps)``; block
``(block_size, 1, 1)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from rocke.core.ir import I16, I32, IRBuilder, KernelDef, PtrType
from rocke.helpers.spec import SignatureBuilder, ceil_div, kernel_name_join

_BLK = 8  # 8 x 8 16-bit elements per thread (16-byte rows)


@dataclass(frozen=True)
class DgradWeightFlipSpec:
    """One weight-flip binary: threads per block (each moves an 8 x 8 block)."""

    block_size: int = 64
    name: str = "conv_dgrad_wflip"

    def kernel_name(self) -> str:
        return kernel_name_join(self.name, f"b{self.block_size}", "b16")

    def validate(self) -> None:
        if self.block_size not in (32, 64, 128, 256):
            raise ValueError(
                f"block_size must be 32, 64, 128 or 256 (got {self.block_size})"
            )


def build_conv_dgrad_weight_flip(
    spec: DgradWeightFlipSpec, *, arch: str = "gfx950"  # noqa: ARG001
) -> KernelDef:
    spec.validate()
    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = spec.block_size

    w_ptr = b.param(
        "w_ptr", PtrType(I16, "global"), noalias=True, readonly=True, align=16
    )
    wt_ptr = b.param(
        "wt_ptr", PtrType(I16, "global"), noalias=True, writeonly=True, align=16
    )
    kpg = b.param("kpg", I32)
    cpg = b.param("cpg", I32)
    taps = b.param("taps", I32)
    _w_bytes = b.param("w_bytes", I32)  # noqa: F841 -- ABI boundary
    _wt_bytes = b.param("wt_bytes", I32)  # noqa: F841 -- ABI boundary

    k0 = b.mul(
        b.add(b.mul(b.block_id_x(), b.const_i32(spec.block_size)), b.thread_id_x()),
        b.const_i32(_BLK),
    )
    c0 = b.mul(b.block_id_y(), b.const_i32(_BLK))
    gz = b.block_id_z()
    g = b.div(gz, taps)
    t = b.sub(gz, b.mul(g, taps))
    t_flip = b.sub(b.sub(taps, b.const_i32(1)), t)
    # Group bases (elements): both tensors hold kpg * taps * cpg per group.
    gbase = b.mul(g, b.mul(b.mul(kpg, taps), cpg))
    row_w = b.mul(taps, cpg)  # W  stride between k rows
    row_wt = b.mul(taps, kpg)  # W' stride between c rows

    with b.scf_if(b.cmp_lt(k0, kpg)):
        src0 = b.add(gbase, b.add(b.mul(k0, row_w), b.add(b.mul(t, cpg), c0)))
        rows = []
        for j in range(_BLK):
            v = b.global_load_vN(
                w_ptr, b.add(src0, b.mul(b.const_i32(j), row_w)), I16, _BLK
            )
            rows.append([b.vec_extract(v, i) for i in range(_BLK)])
        dst0 = b.add(gbase, b.add(b.mul(c0, row_wt), b.add(b.mul(t_flip, kpg), k0)))
        for i in range(_BLK):
            col = b.vec_pack([rows[j][i] for j in range(_BLK)], I16)
            b.global_store_vN(
                wt_ptr, b.add(dst0, b.mul(b.const_i32(i), row_wt)), col, _BLK
            )
    return b.kernel


def dgrad_weight_flip_grid(
    spec: DgradWeightFlipSpec, groups: int, kpg: int, cpg: int, taps: int
) -> Tuple[int, int, int]:
    return (max(1, ceil_div(kpg, _BLK * spec.block_size)), cpg // _BLK, groups * taps)


def dgrad_weight_flip_signature(spec: DgradWeightFlipSpec) -> list:  # noqa: ARG001
    return (
        SignatureBuilder()
        .ptr("w_ptr", "i16")
        .ptr("wt_ptr", "i16")
        .scalar("kpg", "i32")
        .scalar("cpg", "i32")
        .scalar("taps", "i32")
        .scalar("w_bytes", "i32")
        .scalar("wt_bytes", "i32")
        .build()
    )


def dgrad_weight_flip_supported(kpg: int, cpg: int) -> bool:
    return kpg % _BLK == 0 and cpg % _BLK == 0
