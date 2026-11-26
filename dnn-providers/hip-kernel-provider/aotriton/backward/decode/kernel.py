# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Two-stage BF16 SDPA backward for compact batch-one, single-query GQA."""

import triton
import triton.language as tl

from bwd_kernel import _gradient_dot


@triton.jit
def bwd_decode_grouped(
    Q,
    K,
    V,
    O,
    DO,
    Stats,
    DK,
    DV,
    Partial,
    scale,
    H: tl.constexpr,
    G: tl.constexpr,
    S: tl.constexpr,
    N: tl.constexpr,
    WIDTH: tl.constexpr,
):
    # A CTA owns one KV tile for one KV head and all its associated query heads.
    group = tl.program_id(1)
    tile = tl.program_id(0)
    lanes = tl.arange(0, 16)
    h = lanes + group * G
    d = tl.arange(0, WIDTH)
    n = tile * N + tl.arange(0, N)
    x = h[:, None] * WIDTH + d[None, :]
    y = (n[:, None] * (H // G) + group) * WIDTH + d[None, :]

    # Q, O and dO have one contiguous row per query head. K, V, dK and dV
    # are compact sequence-major. Stats is the natural-log LSE for each head.
    norm = tl.load(Stats + h, lanes < G, other=float("inf"))
    live = norm != float("inf")
    q = tl.load(Q + x, live[:, None], other=0)
    dout = tl.load(DO + x, live[:, None], other=0)
    o = tl.load(O + x, live[:, None], other=0)
    k = tl.load(K + y)
    v = tl.load(V + y)
    qk = tl.dot(q, tl.trans(k))
    dp = tl.dot(dout, tl.trans(v))
    delta = tl.sum(dout.to(tl.float32) * o.to(tl.float32), 1)
    p = tl.where(live[:, None], tl.exp(qk * scale - norm[:, None]), 0.0)
    ds = tl.where(live[:, None], p * (dp - delta[:, None]), 0.0)
    active = tl.broadcast_to(live[:, None], ds.shape)
    dk = _gradient_dot(
        tl.trans(ds), q, tl.trans(active), tl.full((N, WIDTH), 0.0, tl.float32)
    ) * scale
    dv = _gradient_dot(
        tl.trans(p), dout, tl.trans(active), tl.full((N, WIDTH), 0.0, tl.float32)
    )
    dq = _gradient_dot(ds, k, active, tl.full((16, WIDTH), 0.0, tl.float32)) * scale
    tl.store(DK + y, dk)
    tl.store(DV + y, dv)
    # Each CTA writes a disjoint FP32 slice, including zero for inactive heads.
    tl.store(
        Partial + (h[:, None] * (S // N) + tile) * WIDTH + d[None, :],
        tl.where(live[:, None], dq, 0.0),
        (lanes < G)[:, None],
    )


@triton.jit
def bwd_decode_reduce(Partial, DQ, S: tl.constexpr, N: tl.constexpr, WIDTH: tl.constexpr):
    h = tl.program_id(0)
    d = tl.program_id(1) * 16 + tl.arange(0, 16)
    t = tl.arange(0, S // N)
    vals = tl.load(Partial + (h * (S // N) + t[:, None]) * WIDTH + d[None, :])
    tl.store(DQ + h * WIDTH + d, tl.sum(vals, 0))


@triton.jit
def bwd_decode_padded_mha(
    Q, K, V, O, DO, Stats, DQ, DK, DV, Partial, QL, KL, scale,
    H: tl.constexpr, S: tl.constexpr, D: tl.constexpr, WIDTH: tl.constexpr,
    N: tl.constexpr, TOP_LEFT: tl.constexpr,
):
    # Packed BSHD, Sq=1, one CTA per (key tile, head, batch). Keep DQ in
    # the explicit ABI of the measured segment kernel; only reduce writes it.
    tile, h, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    n = tile * N + tl.arange(0, N)
    d = tl.arange(0, WIDTH)
    bh = b * H + h
    liveq = tl.load(QL + b) > 0
    livek = (n < S) & (n < tl.load(KL + b))
    if TOP_LEFT:
        livek = livek & (n == 0)
    norm = tl.load(Stats + bh)
    active = liveq & (norm < float("inf")) & (norm > -float("inf"))
    qo = bh * D + d
    kv = (b * S * H + h) * D + n[:, None] * (H * D) + d[None, :]
    q = tl.load(Q + qo, (d < D) & active, 0).to(tl.float32)
    o = tl.load(O + qo, (d < D) & active, 0).to(tl.float32)
    dout = tl.load(DO + qo, (d < D) & active, 0).to(tl.float32)
    k = tl.load(K + kv, (d[None, :] < D) & livek[:, None] & active, 0).to(tl.float32)
    v = tl.load(V + kv, (d[None, :] < D) & livek[:, None] & active, 0).to(tl.float32)
    delta = tl.sum(o * dout, 0)
    score = tl.sum(k * q[None, :], 1) * scale
    dp = tl.sum(v * dout[None, :], 1)
    p = tl.where(livek & active, tl.exp(score - norm), 0.0)
    ds = tl.where(livek & active, p * (dp - delta) * scale, 0.0)
    dk = tl.where((livek & active)[:, None], ds[:, None] * q[None, :], 0.0)
    dv = tl.where((livek & active)[:, None], p[:, None] * dout[None, :], 0.0)
    # Write every allocated key row, not just the live interval: padding and
    # top-left causal tails are zero even when outputs were poisoned beforehand.
    writek = (n[:, None] < S) & (d[None, :] < D)
    tl.store(DK + kv, dk, writek)
    tl.store(DV + kv, dv, writek)
    dq = tl.sum(ds[:, None] * k, 0)
    # All tiles and width lanes are overwritten, so workspace initialization and
    # an earlier eager execution are unnecessary for captured replay.
    tl.store(Partial + (bh * tl.cdiv(S, N) + tile) * WIDTH + d, dq)


@triton.jit
def bwd_decode_padded_mha_reduce(
    Partial, DQ, QL,
    D: tl.constexpr, WIDTH: tl.constexpr, P: tl.constexpr, NP: tl.constexpr,
):
    # QL remains in the measured ABI. The segment stage has already written
    # zero partials for empty queries; reduce always overwrites the complete dQ.
    bh = tl.program_id(0)
    d = tl.program_id(1) * 16 + tl.arange(0, 16)
    t = tl.arange(0, NP)
    vals = tl.load(
        Partial + (bh * P + t[:, None]) * WIDTH + d[None, :],
        t[:, None] < P, 0.0,
    )
    tl.store(DQ + bh * D + d, tl.sum(vals, 0), d < D)
