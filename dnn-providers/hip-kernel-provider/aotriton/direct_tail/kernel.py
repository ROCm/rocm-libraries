# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Gfx1250 direct-tail forward kernel adapted from the measured lowp Triton prototype."""

import triton
import triton.language as tl


@triton.jit
def _score_tile(q, k_base, v_base, m, n, d, dv, end, k_pitch: tl.constexpr, scale,
                D: tl.constexpr, CAUSAL: tl.constexpr):
    # The CTA only loads the prefix visible to its last live query.
    live = n < end
    k = tl.load(k_base + n[:, None] * k_pitch + d[None, :],
                live[:, None] & (d[None, :] < D), other=0)
    v = tl.load(v_base + n[:, None] * k_pitch + dv[None, :],
                live[:, None] & (dv[None, :] < D), other=0)
    score = tl.dot(q, tl.trans(k)) * scale
    keep = tl.broadcast_to(live[None, :], score.shape)
    if CAUSAL:
        keep = keep & (n[None, :] <= m[:, None])
    return tl.where(keep, score, float('-inf')), v, keep


@triton.jit
def _scalar_pv(weights, v, keep, acc):
    # A masked weight is zero, but zero times NaN/Inf is not. Select the RHS
    # per query only on exceptional tiles; a visible zero weight is NOT masked.
    for i in range(v.shape[0]):
        col = tl.full((weights.shape[0], 1), i, tl.int32)
        row = tl.full((1, v.shape[1]), i, tl.int32)
        w = tl.gather(weights, col, axis=1).to(tl.float32)
        visible = tl.gather(keep, col, axis=1)
        rhs = tl.gather(v, row, axis=0).to(tl.float32)
        acc = tl.fma(w, tl.where(visible, rhs, 0.0), acc)
    return acc


@triton.jit
def _pv(p, v, keep, start, first, acc, CAUSAL: tl.constexpr, BN: tl.constexpr):
    weights = p.to(v.dtype)
    result = tl.dot(weights, v, acc)
    if CAUSAL:
        # A masked nonfinite V produces a nonfinite accumulator, never a
        # finite one. Check the smaller result tile only on mixed-visibility
        # tiles; replay those exceptional tiles with per-query V masking.
        if start + BN - 1 > first:
            bits = result.to(tl.uint32, bitcast=True)
            invalid = (bits & 0x7F800000) == 0x7F800000
            if tl.max(tl.max(invalid.to(tl.int32), axis=1), axis=0) != 0:
                result = _scalar_pv(weights, v, keep, acc)
    return result


@triton.jit
def attn_fwd_direct_tail(Q, K, V, O, HQ, HK, SQ, SK, scale,
                         D: tl.constexpr, GROUP: tl.constexpr, MASK: tl.constexpr,
                         Q_HEADS: tl.constexpr, Q_ROWS: tl.constexpr, KV_ROWS: tl.constexpr,
                         BSHD: tl.constexpr, SINGLE_TILE: tl.constexpr,
                         BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr, BV: tl.constexpr):
    HQ = Q_HEADS
    HK = Q_HEADS // GROUP
    if Q_ROWS:
        SQ = Q_ROWS
    if KV_ROWS:
        SK = KV_ROWS
    bh = tl.program_id(0)
    b, h = bh // Q_HEADS, bh % Q_HEADS
    qt = tl.program_id(1)
    if MASK:
        # Schedule the tiles with the most visible keys first.
        qt = tl.cdiv(SQ, BM) - 1 - qt
    m0 = qt * BM
    m = m0 + tl.arange(0, BM)
    n = tl.arange(0, BN)
    d, dv = tl.arange(0, BD), tl.arange(0, BV)
    hkv = h // GROUP
    if BSHD:
        q_base = b * SQ * HQ * D + h * D
        k_base = b * SK * HK * D + hkv * D
        q_pitch: tl.constexpr = Q_HEADS * D
        k_pitch: tl.constexpr = (Q_HEADS // GROUP) * D
    else:
        q_base = (b * HQ + h) * SQ * D
        k_base = (b * HK + hkv) * SK * D
        q_pitch: tl.constexpr = D
        k_pitch: tl.constexpr = D
    q = tl.load(Q + q_base + m[:, None] * q_pitch + d[None, :],
                (m[:, None] < SQ) & (d[None, :] < D), other=0)
    diagonal = SK - SQ if MASK == 2 else 0
    first = m0 + diagonal
    if MASK:
        end = tl.minimum(tl.minimum(m0 + BM, SQ) + diagonal, SK)
    else:
        end = SK

    # Seed online softmax from the first tile; all live queries see key 0.
    score, v, keep = _score_tile(q, K + k_base, V + k_base, m + diagonal, n, d, dv,
                                 end, k_pitch, scale, D, MASK != 0)
    hi = tl.max(score, axis=1)
    p = tl.exp(score - hi[:, None])
    den = tl.sum(p, axis=1)
    if MASK:
        acc = _pv(p, v, keep, 0, first, tl.full((BM, BV), 0., tl.float32), True, BN)
    else:
        acc = tl.dot(p.to(v.dtype), v)
    if not SINGLE_TILE:
        for start in range(BN, end, BN):
            nk = start + n
            score, v, keep = _score_tile(q, K + k_base, V + k_base, m + diagonal, nk, d, dv,
                                         end, k_pitch, scale, D, MASK != 0)
            new_hi = tl.maximum(hi, tl.max(score, axis=1))
            alpha = tl.exp(hi - new_hi)
            p = tl.exp(score - new_hi[:, None])
            den = den * alpha + tl.sum(p, axis=1)
            acc = _pv(p, v, keep, start, first, acc * alpha[:, None], MASK != 0, BN)
            hi = new_hi

    tl.store(O + q_base + m[:, None] * q_pitch + dv[None, :], acc / den[:, None],
             (m[:, None] < SQ) & (dv[None, :] < D))
