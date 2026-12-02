# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Dense and padded split FlashAttention backward, adapted from AOTriton."""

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
def _sequence_length(Lengths, b, capacity):
    if Lengths is None:
        return capacity
    else:
        return tl.minimum(tl.maximum(tl.load(Lengths + b), 0), capacity)


@triton.jit
def _diagonal_shift(Sq, Sk, CAUSAL_TYPE: tl.constexpr):
    return Sk - Sq if CAUSAL_TYPE == 2 else 0


@triton.jit
def _probability_and_ds(
    q, k, v, do, L, Delta, b, h, m, n, m0, n0, Hq, Sq, q_len, kv_len,
    qk_scale, CAUSAL_TYPE: tl.constexpr,
):
    offset = _stats_offset(b, h, Hq, Sq, m)
    l = tl.load(L + offset, m < q_len, other=float("inf"))
    delta = tl.load(Delta + offset, m < q_len, other=0)
    valid = (m[:, None] < q_len) & (n[None, :] < kv_len)
    if CAUSAL_TYPE != 0:
        shift = _diagonal_shift(q_len, kv_len, CAUSAL_TYPE)
        # Only a tile crossing the diagonal needs a pairwise causal mask.
        if tl.minimum(n0 + n.shape[0], kv_len) - 1 > m0 + shift:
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
    QLengths=None,
):
    m = tl.program_id(0) * 32 + tl.arange(0, 32)
    h = tl.program_id(1)
    b = tl.program_id(2)
    d = tl.arange(0, HEAD_DIM_MAX)
    q_len = _sequence_length(QLengths, b, Sq)
    o = _load(O, b, h, m, d, stride_oz, stride_oh, stride_om, q_len, Dv)
    do = _load(DO, b, h, m, d, stride_doz, stride_doh, stride_dom, q_len, Dv)
    delta = tl.sum(o.to(tl.float32) * do.to(tl.float32), axis=1)
    stats = tl.load(
        Stats
        + b.to(tl.int64) * stride_statsz
        + h.to(tl.int64) * stride_statsh
        + m * stride_statsm,
        m < q_len,
        other=-float("inf"),
    )
    l = tl.where(stats == -float("inf"), float("inf"), stats)
    if not NATURAL_STATS:
        l *= 1.4426950408889634
    offset = _stats_offset(b, h, tl.num_programs(1), Sq, m)
    tl.store(L + offset, l, m < q_len)
    tl.store(Delta + offset, delta, m < q_len)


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
    QLengths=None,
    KvLengths=None,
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
    q_len = _sequence_length(QLengths, b, Sq)
    kv_len = _sequence_length(KvLengths, b, Sk)
    first_q = 0
    if CAUSAL_TYPE != 0:
        first_q = tl.maximum(0, n0 - _diagonal_shift(q_len, kv_len, CAUSAL_TYPE))
    live_tile = True if KvLengths is None else n0 < kv_len
    if live_tile and first_q < q_len:
        k = _load(K, b, hk, n, d, stride_kz, stride_kh, stride_km, kv_len, Dq)
        v = _load(V, b, hk, n, d, stride_vz, stride_vh, stride_vm, kv_len, Dv)
        for h in range(hk * group, (hk + 1) * group):
            for start in range(first_q // BLOCK * BLOCK, q_len, BLOCK):
                m = start + tl.arange(0, BLOCK)
                q = _load(Q, b, h, m, d, stride_qz, stride_qh, stride_qm, q_len, Dq)
                do = _load(DO, b, h, m, d, stride_doz, stride_doh, stride_dom, q_len, Dv)
                p, ds, active = _probability_and_ds(
                    q, k, v, do, L, Delta, b, h, m, n, start, n0, Hq, Sq, q_len, kv_len,
                    qk_scale, CAUSAL_TYPE,
                )
                active_t = tl.trans(active)
                dv = _gradient_dot(tl.trans(p), do, active_t, dv)
                dk = _gradient_dot(tl.trans(ds), q, active_t, dk)
    # Keep stores outside the guard and use the physical capacity. This also
    # overwrites padded gradient rows with zeros, without a separate launch.
    dk *= sm_scale
    if KvLengths is not None:
        dk = tl.where(n[:, None] < kv_len, dk, 0)
        dv = tl.where(n[:, None] < kv_len, dv, 0)
    _store(DK, dk, b, hk, n, d, stride_dkz, stride_dkh, stride_dkm, Sk, Dq)
    _store(DV, dv, b, hk, n, d, stride_dvz, stride_dvh, stride_dvm, Sk, Dv)


@triton.jit
def bwd_kernel_dk_dv_padded_direct_d111(
    Q, K, V, sm_scale, DO, DK, DV, L, Delta,
    stride_qz, stride_qh, stride_qm,
    stride_kz, stride_kh, stride_km,
    stride_vz, stride_vh, stride_vm,
    stride_doz, stride_doh, stride_dom,
    stride_dkz, stride_dkh, stride_dkm,
    stride_dvz, stride_dvh, stride_dvm,
    Hq, Hkv, Sq, Sk, Dq, Dv,
    HEAD_DIM_MAX: tl.constexpr, CAUSAL_TYPE: tl.constexpr, BLOCK: tl.constexpr,
    QLengths, KvLengths,
):
    tl.static_assert(HEAD_DIM_MAX == 128 and CAUSAL_TYPE == 0 and BLOCK == 32)
    b = tl.program_id(2)
    h = tl.program_id(1)
    n0 = tl.program_id(0) * 32
    n = n0 + tl.arange(0, 32)
    d = tl.arange(0, 128)
    q_len = _sequence_length(QLengths, b, 2048)
    kv_len = _sequence_length(KvLengths, b, 2048)
    base = (b * 2048 * 8 + h) * 111
    koff = base + n[:, None] * 888 + d[None, :]
    kmask = (n[:, None] < kv_len) & (d[None, :] < 111)
    dk = tl.full((32, 128), 0, tl.float32)
    dv = tl.full((32, 128), 0, tl.float32)
    if n0 < kv_len and q_len > 0:
        k = tl.load(K + koff, kmask, 0)
        v = tl.load(V + koff, kmask, 0)
        qk_scale = sm_scale * 1.4426950408889634
        for start in range(0, q_len, 32):
            m = start + tl.arange(0, 32)
            qoff = base + m[:, None] * 888 + d[None, :]
            active_q = m < q_len
            qmask = active_q[:, None] & (d[None, :] < 111)
            q = tl.load(Q + qoff, qmask, 0)
            do = tl.load(DO + qoff, qmask, 0)
            statoff = (b * 8 + h) * 2048 + m
            l = tl.load(L + statoff, active_q, float("inf"))
            delta = tl.load(Delta + statoff, active_q, 0)
            logits = tl.dot(k, tl.trans(q), input_precision="ieee") * qk_scale
            live = (n[:, None] < kv_len) & active_q[None, :] & (l[None, :] < float("inf"))
            p = tl.where(live, tl.exp2(logits - l[None, :]), 0.0)
            dp = tl.dot(v, tl.trans(do), input_precision="ieee")
            ds = tl.where(live, p * (dp - delta[None, :]), 0.0)
            dk = _gradient_dot(ds, q, live, dk)
            dv = _gradient_dot(p, do, live, dv)
    tl.store(DK + koff, tl.where(n[:, None] < kv_len, dk * sm_scale, 0.0), d[None, :] < 111)
    tl.store(DV + koff, tl.where(n[:, None] < kv_len, dv, 0.0), d[None, :] < 111)


@triton.jit
def _compact_fp32_p_ds(q, k, v, do, l, delta, qk_scale):
    logits = tl.dot(q, tl.trans(k), input_precision="ieee") * qk_scale
    active = tl.broadcast_to(l[:, None] != float("inf"), logits.shape)
    p = tl.where(active, tl.exp2(logits - l[:, None]), 0.0)
    dp = tl.dot(do, tl.trans(v), input_precision="ieee")
    return p, tl.where(active, p * (dp - delta[:, None]), 0.0), active


@triton.jit
def bwd_kernel_dk_dv_compact_fp32(
    Q, K, V, sm_scale, DO, DK, DV, L, Delta,
    stride_qz, stride_qh, stride_qm,
    stride_kz, stride_kh, stride_km,
    stride_vz, stride_vh, stride_vm,
    stride_doz, stride_doh, stride_dom,
    stride_dkz, stride_dkh, stride_dkm,
    stride_dvz, stride_dvh, stride_dvm,
    Hq, Hkv, Sq, Sk, Dq, Dv,
    HEAD_DIM_MAX: tl.constexpr, CAUSAL_TYPE: tl.constexpr, BLOCK: tl.constexpr,
):
    tl.static_assert(HEAD_DIM_MAX == 128 and CAUSAL_TYPE == 0 and BLOCK == 16)
    b = tl.program_id(2)
    h = tl.program_id(1)
    base = (b * 64 * 8 + h) * 128
    n = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    cols = tl.arange(0, HEAD_DIM_MAX)
    kv_offsets = base + n[:, None] * (8 * 128) + cols[None, :]
    k = tl.load(K + kv_offsets)
    v = tl.load(V + kv_offsets)
    dk = tl.full((BLOCK, HEAD_DIM_MAX), 0, tl.float32)
    dv = tl.full((BLOCK, HEAD_DIM_MAX), 0, tl.float32)
    qk_scale = sm_scale * 1.4426950408889634
    for start in range(0, 64, BLOCK):
        m = start + tl.arange(0, BLOCK)
        q_offsets = base + m[:, None] * (8 * 128) + cols[None, :]
        q = tl.load(Q + q_offsets)
        do = tl.load(DO + q_offsets)
        stat_offsets = (b * 8 + h) * 64 + m
        l = tl.load(L + stat_offsets)
        delta = tl.load(Delta + stat_offsets)
        p, ds, active = _compact_fp32_p_ds(q, k, v, do, l, delta, qk_scale)
        dk = _gradient_dot(tl.trans(ds), q, tl.trans(active), dk)
        dv = _gradient_dot(tl.trans(p), do, tl.trans(active), dv)
    tl.store(DK + kv_offsets, dk * sm_scale)
    tl.store(DV + kv_offsets, dv)


@triton.jit
def _compact_fp32_dq(Q, K, V, DO, DQ, L, Delta, sm_scale):
    # Dense BSHD, eight equal heads, S64 and D128. The matcher proves the
    # strides and full tiles, so offsets fit signed i32 and loads need no masks.
    b = tl.program_id(2)
    h = tl.program_id(1)
    base = (b * 64 * 8 + h) * 128
    m = tl.program_id(0) * 32 + tl.arange(0, 32)
    cols = tl.arange(0, 128)
    q_offsets = base + m[:, None] * (8 * 128) + cols[None, :]
    q = tl.load(Q + q_offsets)
    do = tl.load(DO + q_offsets)
    stat_offsets = (b * 8 + h) * 64 + m
    l = tl.load(L + stat_offsets)
    delta = tl.load(Delta + stat_offsets)
    dq = tl.full((32, 128), 0, tl.float32)
    qk_scale = sm_scale * 1.4426950408889634
    for start in range(0, 64, 32):
        n = start + tl.arange(0, 32)
        kv_offsets = base + n[:, None] * (8 * 128) + cols[None, :]
        k = tl.load(K + kv_offsets)
        v = tl.load(V + kv_offsets)
        _, ds, active = _compact_fp32_p_ds(q, k, v, do, l, delta, qk_scale)
        dq = _gradient_dot(ds, k, active, dq)
    tl.store(DQ + q_offsets, dq * sm_scale)


@triton.jit
def bwd_kernel_dq_compact_fp32(
    Q, K, V, sm_scale, DO, DQ, L, Delta,
    stride_qz, stride_qh, stride_qm,
    stride_kz, stride_kh, stride_km,
    stride_vz, stride_vh, stride_vm,
    stride_doz, stride_doh, stride_dom,
    stride_dqz, stride_dqh, stride_dqm,
    Hq, Hkv, Sq, Sk, Dq, Dv,
    HEAD_DIM_MAX: tl.constexpr, CAUSAL_TYPE: tl.constexpr, BLOCK: tl.constexpr,
):
    tl.static_assert(HEAD_DIM_MAX == 128 and CAUSAL_TYPE == 0 and BLOCK == 32)
    _compact_fp32_dq(Q, K, V, DO, DQ, L, Delta, sm_scale)


@triton.jit
def bwd_kernel_dq_padded_direct_d111(
    Q, K, V, sm_scale, DO, DQ, L, Delta,
    stride_qz, stride_qh, stride_qm,
    stride_kz, stride_kh, stride_km,
    stride_vz, stride_vh, stride_vm,
    stride_doz, stride_doh, stride_dom,
    stride_dqz, stride_dqh, stride_dqm,
    Hq, Hkv, Sq, Sk, Dq, Dv,
    HEAD_DIM_MAX: tl.constexpr, CAUSAL_TYPE: tl.constexpr, BLOCK: tl.constexpr,
    QLengths, KvLengths,
):
    # Exact packed B4/H8/S2048/D111 padded BF16 cohort. This is the
    # validated C1 direct reduction: M64/N32, no partial-gradient workspace.
    # The padded prep supplies packed base-2 L and Delta.
    tl.static_assert(HEAD_DIM_MAX == 128 and CAUSAL_TYPE == 0 and BLOCK == 64)
    b = tl.program_id(2)
    h = tl.program_id(1)
    m0 = tl.program_id(0) * 64
    q_len = _sequence_length(QLengths, b, 2048)
    kv_len = _sequence_length(KvLengths, b, 2048)
    m = m0 + tl.arange(0, 64)
    d = tl.arange(0, 128)
    base = (b * 2048 * 8 + h) * 111
    qoff = base + m[:, None] * (8 * 111) + d[None, :]
    qmask = (m[:, None] < q_len) & (d[None, :] < 111)
    q = tl.load(Q + qoff, qmask, 0)
    do = tl.load(DO + qoff, qmask, 0)
    statoff = (b * 8 + h) * 2048 + m
    l = tl.load(L + statoff, m < q_len, float("inf"))
    delta = tl.load(Delta + statoff, m < q_len, 0)
    dq = tl.full((64, 128), 0, tl.float32)
    kv_end = tl.where(m0 < q_len, kv_len, 0)
    for start in range(0, kv_end, 32):
        n = start + tl.arange(0, 32)
        koff = base + n[:, None] * (8 * 111) + d[None, :]
        kmask = (n[:, None] < kv_len) & (d[None, :] < 111)
        k = tl.load(K + koff, kmask, 0)
        v = tl.load(V + koff, kmask, 0)
        logits = tl.dot(q, tl.trans(k), input_precision="ieee") * (
            sm_scale * 1.4426950408889634
        )
        live = (l[:, None] < float("inf")) & (m[:, None] < q_len) & (
            n[None, :] < kv_len
        )
        p = tl.where(live, tl.exp2(logits - l[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v), input_precision="ieee")
        ds = tl.where(live, p * (dp - delta[:, None]), 0.0)
        dq = _gradient_dot(ds, k, live, dq)
    # C1 overwrites every physical query row, including zeroed padding.
    tl.store(DQ + qoff, tl.where(m[:, None] < q_len, dq * sm_scale, 0), d[None, :] < 111)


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
    QLengths=None,
    KvLengths=None,
):
    m0 = tl.program_id(0) * BLOCK
    m = m0 + tl.arange(0, BLOCK)
    h = tl.program_id(1)
    b = tl.program_id(2)
    hk = h // (Hq // Hkv)
    d = tl.arange(0, HEAD_DIM_MAX)
    dq = tl.full((BLOCK, HEAD_DIM_MAX), 0, tl.float32)
    qk_scale = sm_scale * 1.4426950408889634
    q_len = _sequence_length(QLengths, b, Sq)
    kv_len = _sequence_length(KvLengths, b, Sk)
    kv_end = kv_len
    if CAUSAL_TYPE != 0:
        shift = _diagonal_shift(q_len, kv_len, CAUSAL_TYPE)
        kv_end = tl.minimum(kv_len, tl.minimum(m0 + BLOCK, q_len) + shift)
    live_tile = True if QLengths is None else m0 < q_len
    if live_tile and kv_end > 0:
        q = _load(Q, b, h, m, d, stride_qz, stride_qh, stride_qm, q_len, Dq)
        do = _load(DO, b, h, m, d, stride_doz, stride_doh, stride_dom, q_len, Dv)
        for start in range(0, kv_end, BLOCK):
            n = start + tl.arange(0, BLOCK)
            k = _load(K, b, hk, n, d, stride_kz, stride_kh, stride_km, kv_len, Dq)
            v = _load(V, b, hk, n, d, stride_vz, stride_vh, stride_vm, kv_len, Dv)
            _, ds, active = _probability_and_ds(
                q, k, v, do, L, Delta, b, h, m, n, m0, start, Hq, Sq, q_len, kv_len,
                qk_scale, CAUSAL_TYPE,
            )
            dq = _gradient_dot(ds, k, active, dq)
    dq *= sm_scale
    if QLengths is not None:
        dq = tl.where(m[:, None] < q_len, dq, 0)
    _store(DQ, dq, b, h, m, d, stride_dqz, stride_dqh, stride_dqm, Sq, Dq)


@triton.jit
def _compact_fp32_s512_bases(HEADS: tl.constexpr, WIDTH: tl.constexpr):
    # The host proves full S512 tiles, packed BSHD tensors and B64, so all
    # element offsets fit signed i32. Statistics are packed BHS.
    b = tl.program_id(2)
    h = tl.program_id(1)
    return b * (512 * HEADS * WIDTH) + h * WIDTH, (b * HEADS + h) * 512


@triton.jit
def _compact_fp32_bshd_tile(rows, HEADS: tl.constexpr, WIDTH: tl.constexpr):
    return rows[:, None] * (HEADS * WIDTH) + tl.arange(0, WIDTH)[None, :]


@triton.jit
def bwd_kernel_dk_dv_compact_fp32_s512(
    Q, K, V, sm_scale, DO, DK, DV, L, Delta,
    stride_qz, stride_qh, stride_qm,
    stride_kz, stride_kh, stride_km,
    stride_vz, stride_vh, stride_vm,
    stride_doz, stride_doh, stride_dom,
    stride_dkz, stride_dkh, stride_dkm,
    stride_dvz, stride_dvh, stride_dvm,
    Hq, Hkv, Sq, Sk, Dq, Dv,
    HEAD_DIM_MAX: tl.constexpr, CAUSAL_TYPE: tl.constexpr, BLOCK: tl.constexpr,
):
    tl.static_assert(CAUSAL_TYPE == 0)
    tl.static_assert(
        (HEAD_DIM_MAX == 128 and BLOCK == 16) or (HEAD_DIM_MAX == 32 and BLOCK == 32)
    )
    HEADS: tl.constexpr = 8 if HEAD_DIM_MAX == 128 else 16
    QUERY_TILE: tl.constexpr = 32 if HEAD_DIM_MAX == 128 else 64
    base, stats_base = _compact_fp32_s512_bases(HEADS, HEAD_DIM_MAX)
    n = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    kv_offsets = _compact_fp32_bshd_tile(n, HEADS, HEAD_DIM_MAX)
    k = tl.load((K + base) + kv_offsets)
    v = tl.load((V + base) + kv_offsets)
    dk = tl.full((BLOCK, HEAD_DIM_MAX), 0, tl.float32)
    dv = tl.full((BLOCK, HEAD_DIM_MAX), 0, tl.float32)
    qk_scale = sm_scale * 1.4426950408889634
    for start in range(0, 512, QUERY_TILE):
        m = start + tl.arange(0, QUERY_TILE)
        q_offsets = _compact_fp32_bshd_tile(m, HEADS, HEAD_DIM_MAX)
        q = tl.load((Q + base) + q_offsets)
        do = tl.load((DO + base) + q_offsets)
        stat_offsets = stats_base + m
        l = tl.load(L + stat_offsets)
        delta = tl.load(Delta + stat_offsets)
        p, ds, active = _compact_fp32_p_ds(q, k, v, do, l, delta, qk_scale)
        active_t = tl.trans(active)
        dk = _gradient_dot(tl.trans(ds), q, active_t, dk)
        dv = _gradient_dot(tl.trans(p), do, active_t, dv)
    tl.store((DK + base) + kv_offsets, dk * sm_scale)
    tl.store((DV + base) + kv_offsets, dv)


@triton.jit
def bwd_kernel_dq_compact_fp32_s512(
    Q, K, V, sm_scale, DO, DQ, L, Delta,
    stride_qz, stride_qh, stride_qm,
    stride_kz, stride_kh, stride_km,
    stride_vz, stride_vh, stride_vm,
    stride_doz, stride_doh, stride_dom,
    stride_dqz, stride_dqh, stride_dqm,
    Hq, Hkv, Sq, Sk, Dq, Dv,
    HEAD_DIM_MAX: tl.constexpr, CAUSAL_TYPE: tl.constexpr, BLOCK: tl.constexpr,
):
    tl.static_assert(CAUSAL_TYPE == 0)
    tl.static_assert(
        (HEAD_DIM_MAX == 128 and BLOCK == 16) or (HEAD_DIM_MAX == 32 and BLOCK == 32)
    )
    HEADS: tl.constexpr = 8 if HEAD_DIM_MAX == 128 else 16
    KEY_TILE: tl.constexpr = 64
    base, stats_base = _compact_fp32_s512_bases(HEADS, HEAD_DIM_MAX)
    m = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    q_offsets = _compact_fp32_bshd_tile(m, HEADS, HEAD_DIM_MAX)
    q = tl.load((Q + base) + q_offsets)
    do = tl.load((DO + base) + q_offsets)
    stat_offsets = stats_base + m
    l = tl.load(L + stat_offsets)
    delta = tl.load(Delta + stat_offsets)
    dq = tl.full((BLOCK, HEAD_DIM_MAX), 0, tl.float32)
    qk_scale = sm_scale * 1.4426950408889634
    for start in range(0, 512, KEY_TILE):
        n = start + tl.arange(0, KEY_TILE)
        kv_offsets = _compact_fp32_bshd_tile(n, HEADS, HEAD_DIM_MAX)
        k = tl.load((K + base) + kv_offsets)
        v = tl.load((V + base) + kv_offsets)
        _, ds, active = _compact_fp32_p_ds(q, k, v, do, l, delta, qk_scale)
        dq = _gradient_dot(ds, k, active, dq)
    tl.store((DQ + base) + q_offsets, dq * sm_scale)
