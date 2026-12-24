# SPDX-License-Identifier: Apache-2.0

"""Window decoding for concrete gfx1250 backward attention."""

import flydsl.expr as fx

from kernels.attention_bwd_cdna import fmha_common_gfx1201 as fmha
from kernels.attention_bwd_rdna.flyc_polyfill import smax, smin, ssel


RT_FLAG_BOTTOM_RIGHT_WINDOW = 8


def resolve_window(window_left, window_right, seqlen_q, seqlen_k, rt_flags):
    """Return signed i32 bounds for ``q - left <= k <= q + right``.

    With bit 3 set, the raw left distance is L - 1 and the raw right distance
    is R, both inclusive and measured from ``q + Sk - Sq`` for this sequence.
    A ``WINDOW_TOPLEFT`` value means that side is unbounded in this mode.
    """
    left = fx.Int32(window_left)
    right = fx.Int32(window_right)
    neg_q = fx.Int32(0) - seqlen_q
    neg_k = fx.Int32(0) - seqlen_k
    delta = seqlen_k - seqlen_q
    unbounded = fx.Int32(fmha.WINDOW_TOPLEFT)

    # Clamp the raw distances before translating: this yields bounds in
    # [-Sk, Sq] and [-Sq, Sk] without overflowing the signed i32 shift.
    br_left = ssel(
        left == unbounded, seqlen_q, smin(smax(left, neg_q), seqlen_k) - delta
    )
    br_right = ssel(
        right == unbounded, seqlen_k, smin(smax(right, neg_k), seqlen_q) + delta
    )

    legacy_left, legacy_right = fmha.resolve_window(left, right, seqlen_q, seqlen_k)
    legacy_left = smin(smax(legacy_left, neg_k), seqlen_q)
    legacy_right = smin(smax(legacy_right, neg_q), seqlen_k)
    flag = fx.Int32(RT_FLAG_BOTTOM_RIGHT_WINDOW)
    bottom_right = (fx.Int32(rt_flags) & flag) == flag
    return (
        ssel(bottom_right, br_left, legacy_left),
        ssel(bottom_right, br_right, legacy_right),
    )
