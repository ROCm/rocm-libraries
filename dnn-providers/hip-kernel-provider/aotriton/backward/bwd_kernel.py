# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Dense split FlashAttention backward, adapted from AOTriton modules/flash/kernel."""

import triton
import triton.language as tl


@triton.jit
def _load(X, b, h, rows, cols, sz, sh, sm, length, width):
    ptr = X + b.to(tl.int64) * sz + h.to(tl.int64) * sh
    return tl.load(
        ptr + rows[:, None] * sm + cols[None, :],
        (rows[:, None] < length) & (cols[None, :] < width),
        other=0,
    )


@triton.jit
def _store(X, x, b, h, rows, cols, sz, sh, sm, length, width):
    ptr = X + b.to(tl.int64) * sz + h.to(tl.int64) * sh
    tl.store(
        ptr + rows[:, None] * sm + cols[None, :],
        x,
        (rows[:, None] < length) & (cols[None, :] < width),
    )


@triton.jit
def _stats_offset(b, h, Hq, Sq, rows):
    return (b.to(tl.int64) * Hq + h) * Sq + rows


@triton.jit
def _diagonal_shift(Sq, Sk, CAUSAL_TYPE: tl.constexpr):
    return Sk - Sq if CAUSAL_TYPE == 2 else 0


@triton.jit
def _probability_and_ds(
    q, k, v, do, L, Delta, b, h, m, n, m0, n0, Hq, Sq, Sk, qk_scale, CAUSAL_TYPE: tl.constexpr
):
    offset = _stats_offset(b, h, Hq, Sq, m)
    l = tl.load(L + offset, m < Sq, other=float("inf"))
    delta = tl.load(Delta + offset, m < Sq, other=0)
    valid = (m[:, None] < Sq) & (n[None, :] < Sk)
    if CAUSAL_TYPE != 0:
        shift = _diagonal_shift(Sq, Sk, CAUSAL_TYPE)
        # Only a tile crossing the diagonal needs a pairwise causal mask.
        if tl.minimum(n0 + n.shape[0], Sk) - 1 > m0 + shift:
            valid = valid & (n[None, :] <= m[:, None] + shift)
    logits = tl.dot(q, tl.trans(k), input_precision="ieee") * qk_scale
    active = valid & (l[:, None] != float("inf"))
    p = tl.where(active, tl.exp2(logits - l[:, None]), 0)
    dp = tl.dot(do, tl.trans(v), input_precision="ieee")
    ds = tl.where(active, p * (dp - delta[:, None]), 0)
    return p, ds, active


@triton.jit
def _masked_gradient_dot(weights, x, active, acc):
    # No low-precision conversion, and no multiplication by an invisible
    # operand. Gather one reduction slice at a time to avoid a 3-D tile.
    for i in range(x.shape[0]):
        col = tl.full((weights.shape[0], 1), i, tl.int32)
        row = tl.full((1, x.shape[1]), i, tl.int32)
        w = tl.gather(weights, col, axis=1)
        visible = tl.gather(active, col, axis=1)
        rhs = tl.gather(x, row, axis=0).to(tl.float32)
        acc = tl.fma(w, tl.where(visible, rhs, 0.0), acc)
    return acc


@triton.jit
def _gradient_dot(weights, x, active, acc):
    # Masked weights are zero, but zero times a nonfinite operand is not.
    # Do not use the weight's value as a mask: an active weight can be zero.
    safe = tl.min(tl.abs(x.to(tl.float32)) < float("inf"), axis=1)
    rounded = weights.to(x.dtype)
    if x.dtype == tl.float16 or x.dtype == tl.bfloat16:
        # Narrowing may overflow even when the final gradient is finite.
        rounded_f32 = rounded.to(tl.float32)
        in_range = tl.abs(rounded_f32) < float("inf")
        if x.dtype == tl.float16:
            # A nonzero dS that rounds to zero can still yield a large dS @ x.
            in_range = in_range & ((rounded_f32 != 0.0) | (weights == 0.0))
        safe = safe & tl.min(in_range, axis=0)
    if tl.min(safe, axis=0):
        acc = tl.dot(rounded, x, acc, input_precision="ieee")
        if x.dtype == tl.bfloat16:
            # Recover FP32 weight precision before the gradient reduction.
            residual = (weights - rounded.to(tl.float32)).to(tl.bfloat16)
            acc = tl.dot(residual, x, acc, input_precision="ieee")
    else:
        acc = _masked_gradient_dot(weights, x, active, acc)
    return acc


@triton.jit
def bwd_preprocess(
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
    m = tl.program_id(0) * 32 + tl.arange(0, 32)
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
    l = tl.where(stats == -float("inf"), float("inf"), stats)
    if not NATURAL_STATS:
        l *= 1.4426950408889634
    offset = _stats_offset(b, h, tl.num_programs(1), Sq, m)
    tl.store(L + offset, l, m < Sq)
    tl.store(Delta + offset, delta, m < Sq)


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
    n0 = tl.program_id(0) * BLOCK
    n = n0 + tl.arange(0, BLOCK)
    hk = tl.program_id(1)
    b = tl.program_id(2)
    d = tl.arange(0, HEAD_DIM_MAX)
    dk = tl.full((BLOCK, HEAD_DIM_MAX), 0, tl.float32)
    dv = tl.full((BLOCK, HEAD_DIM_MAX), 0, tl.float32)
    group = Hq // Hkv
    qk_scale = sm_scale * 1.4426950408889634
    first_q = 0
    if CAUSAL_TYPE != 0:
        first_q = tl.maximum(0, n0 - _diagonal_shift(Sq, Sk, CAUSAL_TYPE))
    # Keep the stores outside the guard so invisible KV tiles overwrite dK/dV.
    if first_q < Sq:
        k = _load(K, b, hk, n, d, stride_kz, stride_kh, stride_km, Sk, Dq)
        v = _load(V, b, hk, n, d, stride_vz, stride_vh, stride_vm, Sk, Dv)
        for h in range(hk * group, (hk + 1) * group):
            for start in range(first_q // BLOCK * BLOCK, Sq, BLOCK):
                m = start + tl.arange(0, BLOCK)
                q = _load(Q, b, h, m, d, stride_qz, stride_qh, stride_qm, Sq, Dq)
                do = _load(DO, b, h, m, d, stride_doz, stride_doh, stride_dom, Sq, Dv)
                p, ds, active = _probability_and_ds(
                    q, k, v, do, L, Delta, b, h, m, n, start, n0, Hq, Sq, Sk,
                    qk_scale, CAUSAL_TYPE
                )
                active_t = tl.trans(active)
                dv = _gradient_dot(tl.trans(p), do, active_t, dv)
                dk = _gradient_dot(tl.trans(ds), q, active_t, dk)
    _store(DK, dk * sm_scale, b, hk, n, d, stride_dkz, stride_dkh, stride_dkm, Sk, Dq)
    _store(DV, dv, b, hk, n, d, stride_dvz, stride_dvh, stride_dvm, Sk, Dv)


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
    m0 = tl.program_id(0) * BLOCK
    m = m0 + tl.arange(0, BLOCK)
    h = tl.program_id(1)
    b = tl.program_id(2)
    hk = h // (Hq // Hkv)
    d = tl.arange(0, HEAD_DIM_MAX)
    dq = tl.full((BLOCK, HEAD_DIM_MAX), 0, tl.float32)
    qk_scale = sm_scale * 1.4426950408889634
    kv_end = Sk
    if CAUSAL_TYPE != 0:
        kv_end = tl.minimum(Sk, tl.minimum(m0 + BLOCK, Sq) + _diagonal_shift(Sq, Sk, CAUSAL_TYPE))
    if kv_end > 0:
        q = _load(Q, b, h, m, d, stride_qz, stride_qh, stride_qm, Sq, Dq)
        do = _load(DO, b, h, m, d, stride_doz, stride_doh, stride_dom, Sq, Dv)
        for start in range(0, kv_end, BLOCK):
            n = start + tl.arange(0, BLOCK)
            k = _load(K, b, hk, n, d, stride_kz, stride_kh, stride_km, Sk, Dq)
            v = _load(V, b, hk, n, d, stride_vz, stride_vh, stride_vm, Sk, Dv)
            _, ds, active = _probability_and_ds(
                q, k, v, do, L, Delta, b, h, m, n, m0, start, Hq, Sq, Sk,
                qk_scale, CAUSAL_TYPE
            )
            dq = _gradient_dot(ds, k, active, dq)
    _store(DQ, dq * sm_scale, b, h, m, d, stride_dqz, stride_dqh, stride_dqm, Sq, Dq)
