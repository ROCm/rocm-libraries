# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The attention mask kind and band: ordinals, the band -> kind mapping, the one
range check of the band's bounds, and the band's spec checks and kernel-name parts,
shared by the gfx942 / gfx950 attention specs. The band's IR (every forward keep
rule) lives in :mod:`rocke.helpers.attention_band`.

The dispatcher reads a request's mask kind (``dispatch.attention.common`` re-exports
``AttentionMaskType`` from here, never redeclares it) and lowers it to a band
(``normalize_band``). The tiled unified kernel specs carry that band as
``(sliding_window, right_bound, causal_top_left)`` and name it back as a mask kind through
``mask_type()``; both the 2D and the 3D spec delegate to :func:`band_mask_type`, so the
ordinals and the band -> kind mapping are each one edit. The unified problem and the
gfx950 tiled 2D and 3D specs, whose bands have both bounds, check them through
:func:`is_unified_band_below_i32_far`.

Key ``k`` is visible to the query at diagonal position ``d`` iff
``k <= d + right_bound`` (and ``d - k < sliding_window`` when a window is set).
``right_bound`` 0 is the causal mask, ``R > 0`` adds ``R`` keys of lookahead and
``-1`` (tiled specs only) leaves the right side unbounded. ``causal_top_left``
anchors the diagonal at the first key (``context_len = 0``) instead of the last.

Consumers of the band helpers:

* the tiled 2D / 3D specs: ``check_right_bound`` (``__post_init__``) and
  ``tiled_band_name_parts`` (kernel name); the unified problem and scalar kernel
  name use ``check_right_bound`` / ``right_bound_tag``;
* the gfx942 / gfx950 dense specs: ``check_dense_right_bound`` and
  ``dense_band_name_parts``.

The C++ engine mirrors every helper but the dense ones (which have no C++ builder)
in ``cpp/instances/common/attention_mask_type.cpp``
(``rocke/helper_rocke.instances.common.attention_mask_type.h``); a change here is
mirrored there.
"""

from __future__ import annotations

from enum import IntEnum
from typing import Optional

from rocke.helpers.attention_band import (
    is_band_bound_below_i32_far,
    is_sliding_window_below_i32_far,
)


class AttentionMaskType(IntEnum):
    """Attention-mask ordinals matching ``plan_utils::MaskType``.

    These are mask kinds, not hipDNN ``DiagonalAlignment`` ordinals.
    """

    NO_MASK = 0
    TOP_LEFT_CAUSAL = 1
    BOTTOM_RIGHT_CAUSAL = 2
    SLIDING_WINDOW = 3


def band_mask_type(
    *, sliding_window: int, right_bound: int, causal_top_left: bool
) -> int:
    """The band as one ``AttentionMaskType`` ordinal: ``NO_MASK`` for an unbounded
    right side with no window, the causal kind of the alignment for right bound 0 with
    no window, and ``SLIDING_WINDOW`` for any other band (a window, or a right bound
    above zero).

    ``right_bound`` is the kernel's: -1 unbounded, 0 causal, R > 0 a lookahead. Returns a
    plain ``int``, not the enum member: ``hkp_pack`` observes ``mask_type()`` as int
    metadata and accepts only an exact ``int``.
    """
    if sliding_window > 0 or right_bound > 0:
        kind = AttentionMaskType.SLIDING_WINDOW
    elif right_bound < 0:
        kind = AttentionMaskType.NO_MASK
    elif causal_top_left:
        kind = AttentionMaskType.TOP_LEFT_CAUSAL
    else:
        kind = AttentionMaskType.BOTTOM_RIGHT_CAUSAL
    return int(kind)


def is_unified_band_below_i32_far(
    *, sliding_window: int, right_bound: int
) -> tuple[bool, str]:
    """``(ok, reason)``: are both bounds of a unified spec's band below ``I32_FAR``
    (2**30)?

    Either bound at or past it is past every key, and the kernels' i32 band terms
    (``d + right_bound``, ``d - sliding_window``, the window literal) would overflow.
    The reason names the bound and how to spell "unbounded" for it. C twin:
    ``rocke_is_unified_band_below_i32_far``.
    """
    ok, why = is_band_bound_below_i32_far(
        "right_bound", right_bound, unbounded_hint="-1 for unbounded"
    )
    if not ok:
        return ok, why
    return is_sliding_window_below_i32_far(sliding_window)


def check_right_bound(
    right_bound: int,
    *,
    use_alibi: bool = False,
    use_qq_bias: bool = False,
    sliding_window: Optional[int] = None,
) -> None:
    """Raise ``ValueError`` for a tiled ``right_bound`` out of range, or one combined
    with ALiBi / qq_bias (whose offsets are defined on the causal diagonal).

    With ``sliding_window`` given, both band bounds must also stay below
    ``I32_FAR`` (:func:`is_unified_band_below_i32_far`), checked between the two:
    every i32 band term (``causal_lim + right_bound``, the window literal) then
    fits. C twin: ``rocke_attn_check_band`` (``rocke_attn_check_right_bound``
    without the window)."""
    if right_bound < -1:
        raise ValueError(
            f"right_bound must be >= -1 (-1 = unbounded), got {right_bound}"
        )
    if sliding_window is not None:
        ok, why = is_unified_band_below_i32_far(
            sliding_window=sliding_window, right_bound=right_bound
        )
        if not ok:
            raise ValueError(why)
    if right_bound != 0 and (use_alibi or use_qq_bias):
        raise ValueError(
            "right_bound != 0 is incompatible with use_alibi / use_qq_bias "
            "(their offsets are defined on the causal diagonal)"
        )


def right_bound_tag(right_bound: int) -> str:
    """Kernel-name token: ``""`` (causal), ``rbu`` (unbounded) or ``rb<R>``."""
    if right_bound == 0:
        return ""
    return "rbu" if right_bound < 0 else f"rb{right_bound}"


def tiled_band_name_parts(causal_top_left: bool, right_bound: int) -> tuple[str, str]:
    """The tiled kernel-name parts ``(tl, rb)``; empty strings when unset."""
    return ("tl" if causal_top_left else "", right_bound_tag(right_bound))


def dense_band_name_parts(right_bound: int) -> tuple[str, ...]:
    """The dense kernel-name part: ``rb<R>`` for a lookahead, none otherwise."""
    return (right_bound_tag(right_bound),) if right_bound > 0 else ()


def check_dense_right_bound(spec) -> None:
    """Raise ``ValueError`` for a dense spec's ``right_bound`` the dense bodies do
    not compute. Dense ``right_bound`` is never negative: ``causal=False`` is the
    unbounded right side."""
    if spec.right_bound < 0:
        raise ValueError(
            f"right_bound must be >= 0 (causal=False is the unbounded side), "
            f"got {spec.right_bound}"
        )
    # 2**30 is a safe cap: head_size in {64, 128} and preflight keeps
    # B*Sq*Hq*D < 2**31, so the max padded query row is < 2**25 + block_m
    # and q + right_bound < 2**31; seqlen_kv < 2**25, so no legal shape
    # loses a key to the cap.
    ok, why = is_band_bound_below_i32_far(
        "right_bound",
        spec.right_bound,
        unbounded_hint="causal=False for an unbounded right side",
    )
    if not ok:
        raise ValueError(why)
    if spec.right_bound > 0:
        if not spec.causal:
            raise ValueError("right_bound > 0 requires causal=True")
        if spec.causal_bottom_right:
            raise ValueError(
                "right_bound > 0 is not supported with causal_bottom_right"
            )
        if spec.paged or spec.varlen:
            raise ValueError("right_bound > 0 is not supported with paged / varlen")
