# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Offline kernels for packed FP16 GQA 8:1, Q capacity 1023, KV capacity 1024."""

import triton
import triton.language as tl
from bwd_kernel import _gradient_dot


@triton.jit
def d59_prep(O, DO, Delta, QLengths):
    h = tl.program_id(1)
    m = tl.program_id(0) * 32 + tl.arange(0, 32)
    d = tl.arange(0, 64)
    q_len = tl.load(QLengths)
    idx = m[:, None] * 472 + h * 59 + d[None, :]
    mask = (m[:, None] < q_len) & (m[:, None] < 1023) & (d[None, :] < 59)
    o = tl.load(O + idx, mask, 0).to(tl.float32)
    do = tl.load(DO + idx, mask, 0).to(tl.float32)
    delta = tl.sum(o * do, axis=1)
    tl.store(Delta + h * 1023 + m, delta, (m < q_len) & (m < 1023))


@triton.jit
def d59_dkdv(Q, K, V, DO, Stats, Delta, QLengths, KvLengths, DK, DV, sm_scale,
             M: tl.constexpr, N: tl.constexpr, PARTS: tl.constexpr):
    # Each partition has exclusive ownership of a KV tile and contiguous heads.
    tl.static_assert(PARTS == 1 or PARTS == 4 or PARTS == 8)
    part = tl.program_id(1)
    n0 = tl.program_id(0) * N
    n = n0 + tl.arange(0, N)
    d = tl.arange(0, 64)
    q_len = tl.load(QLengths)
    kv_len = tl.load(KvLengths)
    kv_offset = n[:, None] * 59 + d[None, :]
    active_k = (n < kv_len) & (n < 1024)
    dk = tl.full((N, 64), 0, tl.float32)
    dv = tl.full((N, 64), 0, tl.float32)
    if (n0 < kv_len) & (q_len > 0):
        mask_k = active_k[:, None] & (d[None, :] < 59)
        k = tl.load(K + kv_offset, mask_k, 0)
        v = tl.load(V + kv_offset, mask_k, 0)
        for h in range(part * (8 // PARTS), (part + 1) * (8 // PARTS)):
            for m0 in range(0, tl.minimum(q_len, 1023), M):
                m = m0 + tl.arange(0, M)
                active_q = (m < q_len) & (m < 1023)
                q_offset = m[:, None] * 472 + h * 59 + d[None, :]
                mask_q = active_q[:, None] & (d[None, :] < 59)
                q = tl.load(Q + q_offset, mask_q, 0)
                do = tl.load(DO + q_offset, mask_q, 0)
                stats_offset = h * 1023 + m
                lse = tl.load(Stats + stats_offset, active_q, -float('inf'))
                delta = tl.load(Delta + stats_offset, active_q, 0)
                live = active_k[:, None] & active_q[None, :] & (lse[None, :] != -float('inf'))
                qk = tl.dot(k, tl.trans(q), input_precision='ieee')
                p = tl.where(live, tl.exp2((qk * sm_scale - lse[None, :]) * 1.4426950408889634), 0.0)
                dp = tl.dot(v, tl.trans(do), input_precision='ieee')
                ds = tl.where(live, p * (dp - delta[None, :]), 0.0)
                dk = _gradient_dot(ds, q, live, dk)
                dv = _gradient_dot(p, do, live, dv)
    if PARTS == 1:
        # Owner writes the physical tail as zero, including fully inactive tiles.
        output = (n[:, None] < 1024) & (d[None, :] < 59)
        tl.store(DK + kv_offset, tl.where(active_k[:, None], dk * sm_scale, 0.0), output)
        tl.store(DV + kv_offset, tl.where(active_k[:, None], dv, 0.0), output)
    else:
        # DK and DV bind FP32 partial planes, with a 64-element row pitch.
        partial_offset = (part * 1024 + n[:, None]) * 64 + d[None, :]
        tl.store(DK + partial_offset, dk, active_k[:, None])
        tl.store(DV + partial_offset, dv, active_k[:, None])


@triton.jit
def d59_kv_reduce(PartK, PartV, DK, DV, KvLengths, sm_scale, PARTS: tl.constexpr):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    n = i // 64
    d = i % 64
    valid = (n < tl.load(KvLengths)) & (n < 1024)
    dk = tl.full((256,), 0, tl.float32)
    dv = tl.full((256,), 0, tl.float32)
    # Fixed accumulation order, no atomics and no workspace reads past kv_len.
    for part in tl.static_range(PARTS):
        idx = part * 1024 * 64 + i
        dk += tl.load(PartK + idx, valid, 0.0)
        dv += tl.load(PartV + idx, valid, 0.0)
    ptr = n * 59 + d
    output = (n < 1024) & (d < 59)
    tl.store(DK + ptr, tl.where(valid, dk * sm_scale, 0.0), output)
    tl.store(DV + ptr, dv, output)


@triton.jit
def d59_dq(Q, K, V, DO, Stats, Delta, QLengths, KvLengths, DQ, sm_scale,
           M: tl.constexpr, N: tl.constexpr):
    h = tl.program_id(1)
    m0 = tl.program_id(0) * M
    m = m0 + tl.arange(0, M)
    d = tl.arange(0, 64)
    q_len = tl.load(QLengths)
    kv_len = tl.load(KvLengths)
    q_offset = m[:, None] * 472 + h * 59 + d[None, :]
    active_q = (m < q_len) & (m < 1023)
    dq = tl.full((M, 64), 0, tl.float32)
    if (m0 < q_len) & (kv_len > 0):
        mask_q = active_q[:, None] & (d[None, :] < 59)
        q = tl.load(Q + q_offset, mask_q, 0)
        do = tl.load(DO + q_offset, mask_q, 0)
        stats_offset = h * 1023 + m
        lse = tl.load(Stats + stats_offset, active_q, -float('inf'))
        delta = tl.load(Delta + stats_offset, active_q, 0)
        for n0 in range(0, tl.minimum(kv_len, 1024), N):
            n = n0 + tl.arange(0, N)
            active_k = (n < kv_len) & (n < 1024)
            kv_offset = n[:, None] * 59 + d[None, :]
            mask_k = active_k[:, None] & (d[None, :] < 59)
            k = tl.load(K + kv_offset, mask_k, 0)
            v = tl.load(V + kv_offset, mask_k, 0)
            live = active_q[:, None] & active_k[None, :] & (lse[:, None] != -float('inf'))
            qk = tl.dot(q, tl.trans(k), input_precision='ieee')
            p = tl.where(live, tl.exp2((qk * sm_scale - lse[:, None]) * 1.4426950408889634), 0.0)
            dp = tl.dot(do, tl.trans(v), input_precision='ieee')
            ds = tl.where(live, p * (dp - delta[:, None]), 0.0)
            dq = _gradient_dot(ds, k, live, dq)
    output = (m[:, None] < 1023) & (d[None, :] < 59)
    tl.store(DQ + q_offset, tl.where(active_q[:, None], dq * sm_scale, 0.0), output)
