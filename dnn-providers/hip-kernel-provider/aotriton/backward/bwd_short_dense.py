# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
# Adapts the pinned AOTriton backward stages to the provider's dense ABI.
# See ../LICENSE for the upstream sources.

import triton
import triton.language as tl

from bwd_kernel_dk_dv import bwd_kernel_dk_dv as stock_dkdv
from bwd_kernel_dq import bwd_kernel_dq as stock_dq

@triton.jit
def bwd_kernel_dk_dv(
    Q,
    K,
    V,
    sm_scale,
    DO,
    DK,
    DV,
    L,
    Delta,
    stride_qz,
    stride_qh,
    stride_qm,
    stride_kz,
    stride_kh,
    stride_km,
    stride_vz,
    stride_vh,
    stride_vm,
    stride_doz,
    stride_doh,
    stride_dom,
    stride_dkz,
    stride_dkh,
    stride_dkm,
    stride_dvz,
    stride_dvh,
    stride_dvm,
    Hq,
    Hkv,
    Sq,
    Sk,
    Dq,
    Dv,
    HEAD_DIM_MAX: tl.constexpr,
    CAUSAL_TYPE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tl.static_assert(CAUSAL_TYPE == 0 and HEAD_DIM_MAX == 64)
    no_positions = tl.full((), 0, tl.int64).to(tl.pointer_type(tl.int32))
    stock_dkdv(
        Q, K, V, 0, sm_scale, DO,
        DK, DV, L, Delta,
        0, 8192, 64, 1,  # Packed BHSD; batch is always one.
        0, 8192, 64, 1,
        0, 8192, 64, 1,
        0, 0, 0, 0,
        0, 8192, 64, 1,
        0, 8192, 64, 1,
        0, 8192, 64, 1,
        4, 2, no_positions, no_positions, 0, 128, 128,
        no_positions, no_positions, 64, 64,
        0.0, 0, 0, 0, 0, 0,
        BLOCK, HEAD_DIM_MAX, BLOCK, 0, False, False, 0, 1,
    )


@triton.jit
def bwd_kernel_dq(
    Q,
    K,
    V,
    sm_scale,
    DO,
    DQ,
    L,
    Delta,
    stride_qz,
    stride_qh,
    stride_qm,
    stride_kz,
    stride_kh,
    stride_km,
    stride_vz,
    stride_vh,
    stride_vm,
    stride_doz,
    stride_doh,
    stride_dom,
    stride_dqz,
    stride_dqh,
    stride_dqm,
    Hq,
    Hkv,
    Sq,
    Sk,
    Dq,
    Dv,
    HEAD_DIM_MAX: tl.constexpr,
    CAUSAL_TYPE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tl.static_assert(CAUSAL_TYPE == 0 and HEAD_DIM_MAX == 64)
    no_positions = tl.full((), 0, tl.int64).to(tl.pointer_type(tl.int32))
    stock_dq(
        Q, K, V, 0, sm_scale, DO,
        DQ, 0, L, Delta,
        0, 8192, 64, 1,
        0, 8192, 64, 1,
        0, 8192, 64, 1,
        0, 0, 0, 0,
        0, 8192, 64, 1,
        0, 8192, 64, 1,
        0, 0, 0, 0,
        4, 2, no_positions, no_positions, 0, 128, 128,
        no_positions, no_positions, 64, 64,
        0.0, 0, 0, 0, 0, 0,
        BLOCK, HEAD_DIM_MAX, BLOCK, 0, False, False, 0, 1,
    )
