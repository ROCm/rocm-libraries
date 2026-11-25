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
