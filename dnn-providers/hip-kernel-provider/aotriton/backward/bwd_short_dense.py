# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
# Adapts the pinned AOTriton backward stages to the provider's dense ABI.
# See ../LICENSE for the upstream sources.

import triton
import triton.language as tl

from bwd_kernel_dk_dv import bwd_kernel_dk_dv as stock_dkdv
from bwd_kernel_dq import bwd_kernel_dq as stock_dq

from bwd_kernel import _load, _stats_offset


@triton.jit
def bwd_preprocess_long_dense(
    O,
    DO,
    Stats,
    L,
    Delta,
    stride_oz,
    stride_oh,
    stride_om,
    stride_doz,
    stride_doh,
    stride_dom,
    stride_statsz,
    stride_statsh,
    stride_statsm,
    Sq,
    Dv,
    HEAD_DIM_MAX: tl.constexpr,
    NATURAL_STATS: tl.constexpr,
):
    tl.static_assert((HEAD_DIM_MAX == 128 or HEAD_DIM_MAX == 256) and NATURAL_STATS)
    m = tl.program_id(0) * 128 + tl.arange(0, 128)
    h = tl.program_id(1)
    b = tl.program_id(2)
    d = tl.arange(0, HEAD_DIM_MAX)
    o = _load(O, b, h, m, d, stride_oz, stride_oh, stride_om, Sq, Dv)
    do = _load(DO, b, h, m, d, stride_doz, stride_doh, stride_dom, Sq, Dv)
    delta = tl.sum(o.to(tl.float32) * do.to(tl.float32), axis=1)
    stats = tl.load(
        Stats
        + b.to(tl.int64) * stride_statsz
        + h.to(tl.int64) * stride_statsh
        + m * stride_statsm,
        m < Sq,
        other=-float("inf"),
    )
    # The pinned inner gradients convert natural Stats to log2 themselves.
    l = tl.where(stats == -float("inf"), float("inf"), stats)
    offset = _stats_offset(b, h, tl.num_programs(1), Sq, m)
    tl.store(L + offset, l, m < Sq)
    tl.store(Delta + offset, delta, m < Sq)


@triton.jit
def _long_batch_pitch(pitch, RUNTIME_HEADS: tl.constexpr, WIDE_BATCH: tl.constexpr):
    if RUNTIME_HEADS:
        return pitch if WIDE_BATCH else pitch.to(tl.int32)
    else:
        return 0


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
    LONG_GQA: tl.constexpr,
    WIDE_BATCH: tl.constexpr,
    RECT_Q: tl.constexpr,
):
    tl.static_assert(HEAD_DIM_MAX == 64 or HEAD_DIM_MAX == 128 or HEAD_DIM_MAX == 256)
    no_positions = tl.full((), 0, tl.int64).to(tl.pointer_type(tl.int32))
    if HEAD_DIM_MAX != 64:
        # Runtime grouped/batched addressing is separately gated by the matcher.
        window: tl.constexpr = -2147483647 if CAUSAL_TYPE == 1 else (-2147483646 if CAUSAL_TYPE == 2 else 0)
        stock_dkdv(
            Q, K, V, 0, sm_scale, DO,
            DK, DV, L, Delta,
            _long_batch_pitch(stride_qz, LONG_GQA, WIDE_BATCH), HEAD_DIM_MAX, (1152 if RECT_Q else stride_qm.to(tl.int32)), 1,
            _long_batch_pitch(stride_kz, LONG_GQA, WIDE_BATCH), HEAD_DIM_MAX, (1152 if RECT_Q else stride_km.to(tl.int32)), 1,
            _long_batch_pitch(stride_vz, LONG_GQA, WIDE_BATCH), HEAD_DIM_MAX, (1152 if RECT_Q else stride_vm.to(tl.int32)), 1,
            0, 0, 0, 0,
            _long_batch_pitch(stride_doz, LONG_GQA, WIDE_BATCH), HEAD_DIM_MAX, (1152 if RECT_Q else stride_dom.to(tl.int32)), 1,
            _long_batch_pitch(stride_dkz, LONG_GQA, WIDE_BATCH), HEAD_DIM_MAX, (1152 if RECT_Q else stride_dkm.to(tl.int32)), 1,
            _long_batch_pitch(stride_dvz, LONG_GQA, WIDE_BATCH), HEAD_DIM_MAX, (1152 if RECT_Q else stride_dvm.to(tl.int32)), 1,
            Hq if LONG_GQA else 1, Hkv if LONG_GQA else 1, no_positions, no_positions, 0, (RECT_Q if RECT_Q else Sq), (62208 if RECT_Q else Sk),
            no_positions, no_positions, HEAD_DIM_MAX, HEAD_DIM_MAX,
            0.0, 0, 0, 0, window, window,
            BLOCK, HEAD_DIM_MAX, BLOCK, 3 if CAUSAL_TYPE else 0, False, False, 0, 1,
        )
    else:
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
    LONG_GQA: tl.constexpr,
    WIDE_BATCH: tl.constexpr,
    RECT_Q: tl.constexpr,
):
    tl.static_assert(HEAD_DIM_MAX == 64 or HEAD_DIM_MAX == 128 or HEAD_DIM_MAX == 256)
    no_positions = tl.full((), 0, tl.int64).to(tl.pointer_type(tl.int32))
    if HEAD_DIM_MAX != 64:
        window: tl.constexpr = -2147483647 if CAUSAL_TYPE == 1 else (-2147483646 if CAUSAL_TYPE == 2 else 0)
        stock_dq(
            Q, K, V, 0, sm_scale, DO,
            DQ, 0, L, Delta,
            _long_batch_pitch(stride_qz, LONG_GQA, WIDE_BATCH), HEAD_DIM_MAX, (1152 if RECT_Q else stride_qm.to(tl.int32)), 1,
            _long_batch_pitch(stride_kz, LONG_GQA, WIDE_BATCH), HEAD_DIM_MAX, (1152 if RECT_Q else stride_km.to(tl.int32)), 1,
            _long_batch_pitch(stride_vz, LONG_GQA, WIDE_BATCH), HEAD_DIM_MAX, (1152 if RECT_Q else stride_vm.to(tl.int32)), 1,
            0, 0, 0, 0,
            _long_batch_pitch(stride_doz, LONG_GQA, WIDE_BATCH), HEAD_DIM_MAX, (1152 if RECT_Q else stride_dom.to(tl.int32)), 1,
            _long_batch_pitch(stride_dqz, LONG_GQA, WIDE_BATCH), HEAD_DIM_MAX, (1152 if RECT_Q else stride_dqm.to(tl.int32)), 1,
            0, 0, 0, 0,
            Hq if LONG_GQA else 1, Hkv if LONG_GQA else 1, no_positions, no_positions, 0, (RECT_Q if RECT_Q else Sq), (62208 if RECT_Q else Sk),
            no_positions, no_positions, HEAD_DIM_MAX, HEAD_DIM_MAX,
            0.0, 0, 0, 0, window, window,
            BLOCK, HEAD_DIM_MAX, BLOCK, 3 if CAUSAL_TYPE else 0, False, False, 0, 1,
        )
    else:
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
