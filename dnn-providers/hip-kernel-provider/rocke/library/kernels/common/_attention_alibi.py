# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""ALiBi score bias for the attention forward kernels.

The term follows hipDNN (``SdpaSemanticsRegister`` SEM-021): the scaled
score of query ``i`` and key ``j`` gets ``slope(h) * (j - i)``, added before the
mask. Slopes come from a caller tensor (one fp32 value per query head, the vLLM
convention) when the kernel's ``alibi_slopes_ptr`` argument is not null, or are
built in, derived from the query head count as hipDNN does (Press et al.)::

    n = 2 ** floor(log2(H))
    slope(h) = 2 ** (-8 * (h + 1) / n)          for h < n
    slope(h) = 2 ** (-8 * (h - n + 0.5) / n)    for h >= n

Kernels evaluate ``slope * (j - a_i)`` against a per-row anchor ``a_i`` instead
of ``j - i``: the query's diagonal under a causal mask, the last key otherwise.
No visible key lies past the anchor, so the term is never positive and the
scores the row max sees keep their fp32 precision however far apart ``i`` and
``j`` are. The causal anchor is not clamped to the last key: for rows past it
(``Sq > Skv``, top-left) the nearest visible key's term grows with the row, so
precision drops slowly there. The difference ``slope * (a_i - i)`` is constant per
row, so softmax and O are unchanged; only the log-sum-exp moves, and
:func:`alibi_lse_shift` gives the correction to add to the log2-domain row max
before the LSE store. A sink logit gets no ALiBi term and no shift, so sinks
need the anchor to be the query's own diagonal (top-left causal, right bound 0):
the kernels admit sinks with ALiBi there only.

hipDNN defines the term on the top-left diagonal only. Off it (bottom-right
alignment with ``Sq != Skv``) the kernels anchor at the shifted diagonal, which
fixes O but leaves the LSE undefined, so they refuse LSE output there.

One kernel serves both slope sources: the pointer is a kernel argument, so the
choice is uniform and costs a few prologue instructions, and hipDNN (which has
no slopes tensor) binds a null pointer to the same binary.

The unified tiled kernels and the gfx950 dense kernel have hand-written C++
twins, so the helpers they call are mirrored in
``cpp/instances/common/_attention_alibi.cpp``; the gfx942 dense kernel has none
(the C++ engine lowers its IR generically).
"""

from __future__ import annotations

from typing import Callable, Collection, NamedTuple, Optional

from rocke.core.ir import F32, I32, IRBuilder, Value
from rocke.helpers.atoms import MfmaAtom, make_c_warp_dstr_encoding
from rocke.helpers.distribution import make_static_tile_distribution
from rocke.helpers.attention_fwd_ext import LOG2E

__all__ = [
    "ALIBI_MODES",
    "AlibiDensePrologue",
    "AlibiTiledState",
    "alibi_tile_key_offset",
    "alibi_dense_anchor",
    "alibi_dense_prologue",
    "alibi_invariant_lane_terms",
    "alibi_invariant_tile_offsets",
    "alibi_lse_shift",
    "alibi_mask_reason",
    "alibi_slope",
    "alibi_slope_log2",
    "alibi_tile_base",
    "alibi_tile_bias",
    "alibi_tile_term",
    "alibi_tiled_state",
    "check_alibi_mode",
    "validate_alibi_slopes",
]

# How the ALiBi term enters the scores, and the kernel-name tokens. A spec's
# ``alibi_mode`` is one of these or "auto", the measured pick of its body
# (the spec's ``resolved_alibi_mode``). The kernel name and the launcher cache
# key take the resolved mode, so "auto" and the mode it picks share one kernel.
# ``pre_qk``: the QK MFMA accumulator starts at the term in raw units (free in the
# MFMA), rebuilt per KV tile. ``post_qk``: the term joins the post-MFMA scale op.
# ``pre_qk_invariant``: a loop-invariant accumulator seed holds the term relative
# to the wave's first anchor; the rest is one wave-uniform offset per tile and
# 32-key sub-block, folded into the row max and the exp2 offset, so the loop
# does no per-lane ALiBi work. ``post_score``: a separate add per score after
# the scale and softcap, as other attention libraries do; the only mode that
# composes with softcap and score biases, and the tiled 2D paths without a
# faster mode take it. The dense bodies have no such add.
ALIBI_MODES = {
    "pre_qk": "pre",
    "post_qk": "post",
    "pre_qk_invariant": "prei",
    "post_score": "posts",
}


# The per-lane C column of a 32x32 MFMA tile, as each arch's tiled 2D module
# computes it (`_mfma_32x32_c_col(b, lane, 0)` there): this shared helper cannot
# import an arch module (they import it), so it builds the same distribution.
_C32_DIST = make_static_tile_distribution(
    make_c_warp_dstr_encoding(MfmaAtom.f16_32x32x16())
)


def _mfma_32x32_c_col0(b: IRBuilder, lane: Value) -> Value:
    m_blk = b.div(lane, b.const_i32(32))
    n = b.mod(lane, b.const_i32(32))
    _row, col = _C32_DIST.calculate_x(
        b, ys=[b.const_i32(0), b.const_i32(0)], ps=[[m_blk, n]]
    )
    return col


def check_alibi_mode(
    mode,
    *,
    use_alibi: bool,
    has_softcap: bool,
    has_score_bias: bool,
    score_bias_kinds: str,
    non_transposed_32x32: bool,
    transposed_mask_limit: bool,
    modes: Collection[str] = ALIBI_MODES,
) -> None:
    """Spec check of an ``alibi_mode``: ``modes`` are the ones the kernel
    implements, the flags name the tiled 2D paths a fused mode cannot run on.
    ``score_bias_kinds`` names the path's score biases in the message ("QQ",
    "QQ or additive"). Mirrored by ``rocke_attn_alibi_check_mode`` (tiled 2D)
    and ``rocke_attn_alibi_check_dense_mode`` (dense)."""
    if mode == "auto":
        return
    if mode not in modes:
        raise ValueError(
            f"alibi_mode must be 'auto' or one of {sorted(modes)} (got {mode!r})"
        )
    if not use_alibi:
        raise ValueError("alibi_mode requires use_alibi")
    if mode == "post_score":
        # The mask-limit softmax folds the mask into per-register thresholds and
        # has no per-score key position to measure the term from.
        if transposed_mask_limit:
            raise ValueError(
                "alibi_mode=post_score is not supported on the transposed "
                "mask-limit softmax: only the fused modes run on it"
            )
        return
    # The other modes fold the term into the scale op or the QK accumulator, so
    # nothing may sit between the scale and the term.
    if has_softcap:
        raise ValueError(
            f"alibi_mode={mode} is not supported on softcap (use post_score): "
            "softcap applies between the scale and the ALiBi term"
        )
    if has_score_bias:
        raise ValueError(
            f"alibi_mode={mode} is not supported with {score_bias_kinds} "
            "bias (use post_score): only the per-score add combines ALiBi with "
            "a score bias"
        )
    if non_transposed_32x32:
        raise ValueError(
            f"alibi_mode={mode} is not supported on the non-transposed 32x32 "
            "path (use post_score): no fast variant runs on it"
        )


def alibi_mask_reason(
    *, use_alibi: bool, use_sinks: bool, emit_lse: bool, causal_top_left: bool
) -> Optional[str]:
    """Why ALiBi does not combine with the sinks or the LSE output asked for, or
    ``None``: both need the top-left diagonal (module docstring). Mirrored by
    ``rocke_attn_alibi_mask_reason``."""
    if not use_alibi or causal_top_left:
        return None
    if use_sinks:
        return "ALiBi with sinks is only defined on the top-left diagonal"
    if emit_lse:
        return "ALiBi with LSE output is only defined on the top-left diagonal"
    return None


def validate_alibi_slopes(spec, q, alibi_slopes) -> None:
    """Raise unless ``alibi_slopes`` fits ``spec`` (a dense spec or a unified
    problem).

    ``None`` is always valid: with ALiBi on, the kernel then derives hipDNN's
    slopes from the query head count. Caller slopes are a contiguous fp32
    ``[num_query_heads]`` array on q's GPU, which the kernel reads them on.
    ``q`` and ``alibi_slopes`` are anything
    :func:`rocke.runtime.device_array.array_info` describes.
    """
    if alibi_slopes is None:
        return
    if not spec.use_alibi:
        raise ValueError("alibi_slopes provided but use_alibi is off")
    from rocke.runtime.device_array import array_info

    info = array_info(alibi_slopes)
    if info.shape != (spec.num_query_heads,):
        raise ValueError(
            f"alibi_slopes must have shape ({spec.num_query_heads},), got {info.shape}"
        )
    if info.dtype != "fp32":
        raise ValueError(f"alibi_slopes must be float32, got {info.dtype}")
    if not info.is_contiguous():
        raise ValueError("alibi_slopes must be contiguous")
    if info.device is None:
        raise ValueError("alibi_slopes must be a GPU array")
    q_device = array_info(q).device
    if info.device != q_device:
        raise ValueError(
            f"alibi_slopes must be on the same device as q, got {info.device} "
            f"vs {q_device}"
        )


def _alibi_builtin_slope_exponent(b: IRBuilder, head: Value, num_heads) -> Value:
    """``log2(slope(head))`` as f32, from a baked or runtime head count."""
    if isinstance(num_heads, int):
        n = 1 << (num_heads.bit_length() - 1)
        step = -8.0 / n  # a power of two, exact in f32
        n_v = b.const_i32(n)
        step_v = b.const_f32(step)
        tail_off = b.const_f32(step * (0.5 - n))
    else:
        # floor(log2(H)) is the exponent field of float(H) (exact below 2**24);
        # -8 / n = -(2 ** (3 - e)) is rebuilt from the same field.
        e = b.sub(
            b.lshr(b.bitcast(b.sitofp_f32(num_heads), I32), b.const_i32(23)),
            b.const_i32(127),
        )
        n_v = b.shl(b.const_i32(1), e)
        inv8 = b.bitcast(b.shl(b.sub(b.const_i32(127 + 3), e), b.const_i32(23)), F32)
        step_v = b.fneg(inv8)
        # step * (0.5 - n) = step / 2 + 8: n * step = -8 exactly.
        tail_off = b.fma(step_v, b.const_f32(0.5), b.const_f32(8.0))
    # h < n: step * (h + 1); otherwise step * (h - n + 0.5).
    off = b.select(b.cmp_lt(head, n_v), step_v, tail_off)
    return b.fma(b.sitofp_f32(head), step_v, off)


def alibi_slope(b: IRBuilder, head: Value, *, num_heads, slopes: Value) -> Value:
    """``slope(head)`` as f32 for ``head`` among ``num_heads`` query heads (a
    Python int when baked, an i32 value when a kernel param).

    ``slopes`` is the ``alibi_slopes_ptr`` kernel argument: not null, the slope
    is ``slopes[head]``; null, the built-in slope. The pointer is a kernel
    argument, so the branch is uniform. The read is a buffer load bounded by
    ``num_heads``: a padded query row whose head index is out of range reads 0
    instead of faulting, and its built-in slope is finite, so padded rows stay
    deterministic either way."""
    has_slopes = b.cmp_ne(b.global_ptr_to_i64(slopes), b.const_i64(0))
    branch = b.scf_if_else(has_slopes, result_types=[F32])
    with branch as (then_ctx, else_ctx):
        with then_ctx:
            if isinstance(num_heads, int):
                num_bytes = b.const_i32(4 * num_heads)
            else:
                num_bytes = b.mul(num_heads, b.const_i32(4))
            rsrc = b.buffer_rsrc(slopes, num_bytes)
            offset = b.mul(head, b.const_i32(4))
            b.scf_yield(b.buffer_load(rsrc, offset, b.const_i32(0), F32))
        with else_ctx:
            b.scf_yield(b.exp2(_alibi_builtin_slope_exponent(b, head, num_heads)))
    (slope,) = branch.results
    return slope


def alibi_slope_log2(b: IRBuilder, head: Value, *, num_heads, slopes: Value) -> Value:
    """``slope(head) * log2(e)`` as f32, the slope in log2-domain score units
    (see :func:`alibi_slope`)."""
    slope = alibi_slope(b, head, num_heads=num_heads, slopes=slopes)
    return b.fmul(slope, b.const_f32(LOG2E))


def alibi_tile_key_offset(i: int) -> int:
    """Key offset of accumulator element ``i`` (0..15) within its 32-key block
    in the transposed 32x32 MFMA C layout, the lane's ``(lane // 32) * 4`` not
    included. A compile-time table, so each element's term is one FMA against a
    constant instead of a per-element runtime row."""
    return (i // 4) * 8 + i % 4


def alibi_tile_base(
    b: IRBuilder, slope: Value, tile_key0: Value, lane_key_off: Value, anchor: Value
) -> Value:
    """``slope * (tile_key0 + lane_key_off - anchor)``: the term of the lane's
    first key in a KV tile, ``lane_key_off`` the lane's key offset within the
    tile in its MFMA C layout, in the units of ``slope``."""
    return b.fmul(slope, b.sitofp_f32(b.sub(b.add(tile_key0, lane_key_off), anchor)))


def alibi_tile_term(b: IRBuilder, slope: Value, base: Value, c: int) -> Value:
    """The term ``c`` keys past ``base``'s key: one FMA against a compile-time
    offset. Bodies that emit each term at its use (short live ranges) call this
    per element; :func:`alibi_tile_bias` builds a whole tile."""
    return b.fma(slope, b.const_f32(float(c)), base) if c else base


def alibi_tile_bias(
    b: IRBuilder,
    slope: Value,
    tile_key0: Value,
    lane_key_off: Value,
    anchor: Value,
    n_sub: int,
) -> list:
    """Bias ``slope * (key - anchor)`` for one KV tile in the transposed 32x32
    MFMA C layout (key on the accumulator element, query on ``lane % 32``).

    The key of element ``i`` of 32-key block ``nsub`` is ``tile_key0 +
    lane_key_off + nsub * 32 + alibi_tile_key_offset(i)``. The per-lane part is folded
    once per tile (:func:`alibi_tile_base`). Returns ``[n_sub][16]`` f32 values
    in the units of ``slope``."""
    base = alibi_tile_base(b, slope, tile_key0, lane_key_off, anchor)
    return [
        [
            alibi_tile_term(b, slope, base, nsub * 32 + alibi_tile_key_offset(i))
            for i in range(16)
        ]
        for nsub in range(n_sub)
    ]


def alibi_invariant_lane_terms(b: IRBuilder, slope: Value, lane_key: Value) -> list:
    """``pre_qk_invariant``: the loop-invariant accumulator seed ``slope *
    (lane_key + alibi_tile_key_offset(i))`` for one 32-key sub-block, in the units of
    ``slope``. ``lane_key`` is the lane's key offset minus its query's distance
    to the wave's first anchor; the per-tile rest is
    :func:`alibi_invariant_tile_offsets`."""
    base = b.fmul(slope, b.sitofp_f32(lane_key))
    return [
        alibi_tile_term(b, slope, base, alibi_tile_key_offset(i)) for i in range(16)
    ]


def alibi_invariant_tile_offsets(
    b: IRBuilder, slope: Value, tile_key0: Value, anchor0: Value, n_sub: int
) -> list:
    """``pre_qk_invariant``: the offset ``slope * (tile_key0 + 32 n - anchor0)``
    of sub-block ``n``, ``anchor0`` the wave's first anchor (the seed of
    :func:`alibi_invariant_lane_terms` carries each query's distance to it).
    Wave-uniform, so no per-lane work in the loop. A body adds it either to the
    row max and the exp2 offset after masking (softmax invariant; a sub-block
    past every row's anchor holds only masked keys, whose -inf or sentinel scores
    absorb a positive offset) or to the scores in the scale FMA before masking
    (the mask then overwrites the keys past the anchor). Either way it needs no
    clamp."""
    base = b.fmul(slope, b.sitofp_f32(b.sub(tile_key0, anchor0)))
    return [alibi_tile_term(b, slope, base, 32 * n) for n in range(n_sub)]


class AlibiDensePrologue(NamedTuple):
    """Per-work-item ALiBi state of a dense body (see :func:`alibi_dense_prologue`)."""

    slope: Value  # log2 units
    slope_raw: Value  # raw (unscaled) score units
    query: Value
    anchor: Value
    lane_key: Value  # (lane // 32) * 4, the tile base's lane part
    anchor0: Value | None  # pre_qk_invariant only
    seed: Value | None  # pre_qk_invariant only: the QK accumulator init


def alibi_dense_anchor(
    b: IRBuilder, query: Value, *, causal: bool, anchor_off, seqlen_kv
) -> Value:
    """A dense query's anchor (see the module docstring): the causal diagonal,
    shifted by ``anchor_off`` off the top-left one, else the last key.
    ``anchor_off`` and ``seqlen_kv`` may be baked ints or i32 values."""
    if not causal:
        kv = b.const_i32(seqlen_kv) if isinstance(seqlen_kv, int) else seqlen_kv
        return b.sub(kv, b.const_i32(1))
    if anchor_off is None or (isinstance(anchor_off, int) and not anchor_off):
        return query
    off = b.const_i32(anchor_off) if isinstance(anchor_off, int) else anchor_off
    return b.add(query, off)


def alibi_dense_prologue(
    b: IRBuilder,
    head: Value,
    *,
    num_heads,
    slopes: Value,
    qk_scale: Value,
    q_tok0: Value,
    lane_h: Value,
    lane_col: Callable[[], Value],
    causal: bool,
    anchor_off,
    seqlen_kv,
    invariant: bool,
) -> AlibiDensePrologue:
    """ALiBi state of a dense body's wave (transposed 32x32 layout: query on
    ``lane % 32``, ``q_tok0`` the wave's first query, ``lane_h = lane // 32``).

    ``lane_col`` emits the lane's query column; the invariant seed calls it a
    second time. The anchors follow :func:`alibi_dense_anchor`."""
    slope = alibi_slope_log2(b, head, num_heads=num_heads, slopes=slopes)
    # The pre_qk modes seed the QK accumulator, so in raw (unscaled) units.
    slope_raw = b.fdiv(slope, qk_scale)
    query = b.add(q_tok0, lane_col())
    anchor_kw = dict(causal=causal, anchor_off=anchor_off, seqlen_kv=seqlen_kv)
    anchor = alibi_dense_anchor(b, query, **anchor_kw)
    lane_key = b.mul(lane_h, b.const_i32(4))
    anchor0 = seed = None
    if invariant:
        # The seed takes the lane's query column, the offsets the wave's first
        # anchor.
        if not causal:
            anchor0, seed_key = anchor, lane_key
        else:
            anchor0 = alibi_dense_anchor(b, q_tok0, **anchor_kw)
            seed_key = b.sub(lane_key, lane_col())
        seed = b.vec_pack(alibi_invariant_lane_terms(b, slope_raw, seed_key), F32)
    return AlibiDensePrologue(slope, slope_raw, query, anchor, lane_key, anchor0, seed)


class AlibiTiledState(NamedTuple):
    """Loop-invariant ALiBi state of a tiled 2D body's fused modes (see
    :func:`alibi_tiled_state`): scalars on the transposed 32x32 path (one query
    per lane), per-reg lists on 16x16 (one query per accumulator row slot)."""

    slope_log2: Value | list  # log2 units
    slope: Value | list  # the term's units: raw for the pre_qk modes, else log2
    anchor: Value | list
    key_off: Value  # the lane's key offset within a tile
    anchor0: Value | None  # pre_qk_invariant only: the wave's first anchor
    seed: Value | list | None  # pre_qk_invariant only; 16x16: [atom][n]


def alibi_tiled_state(
    b: IRBuilder,
    *,
    transposed: bool,
    pre_qk: bool,
    invariant: bool,
    num_heads: Value,
    slopes: Value,
    qk_scale: Value,
    context_len: Value,
    qb_start_pos: Value,
    wave_row_base: Value,
    nqk: int,
    kv_head_idx: Value,
    lane: Value,
    lane_half32: Value,
    lane_col: Value,
    lane_query: Optional[tuple],
    row_slopes: Optional[list],
    row_anchors: Optional[list],
    rcp_ln2: Value,
    n_tiles: int,
    m_atoms: int,
) -> AlibiTiledState:
    """ALiBi state of a tiled 2D body's fused modes (``pre_qk``: the pre_qk
    modes, ``invariant``: pre_qk_invariant), built once before the KV loop.
    Rows pack ``nqk`` query heads per query position; anchors are causal
    diagonals.

    Transposed 32x32: ``lane_query`` is ``(head, anchor)`` of the lane's query
    when the body already holds them, else ``None``. 16x16: ``row_slopes`` are
    the per-reg raw slopes and ``row_anchors`` the per-reg anchors. Mirrored by
    ``rocke_attn_alibi_tiled_state``."""
    anchor0 = seed = None
    if invariant:
        # The offsets take the wave's first anchor, the seed each query's
        # distance to it (packed GQA rows share a query position, so the
        # distance stays below the wave's row count).
        anchor0 = b.add(
            context_len, b.add(qb_start_pos, b.div(wave_row_base, b.const_i32(nqk)))
        )
    if transposed:
        if lane_query is not None:
            head, anchor = lane_query
        else:
            row = b.add(wave_row_base, _mfma_32x32_c_col0(b, lane))
            query = b.add(qb_start_pos, b.div(row, b.const_i32(nqk)))
            head = b.add(
                b.mul(kv_head_idx, b.const_i32(nqk)), b.mod(row, b.const_i32(nqk))
            )
            anchor = b.add(context_len, query)
        slope_log2 = alibi_slope_log2(b, head, num_heads=num_heads, slopes=slopes)
        slope = b.fdiv(slope_log2, qk_scale) if pre_qk else slope_log2
        key_off = b.mul(lane_half32, b.const_i32(4))
        if invariant:
            lane_key = b.sub(key_off, b.sub(anchor, anchor0))
            # One accumulator init shared by every 32-key block.
            seed = b.vec_pack(alibi_invariant_lane_terms(b, slope, lane_key), F32)
        return AlibiTiledState(slope_log2, slope, anchor, key_off, anchor0, seed)
    slope_log2 = [b.fmul(s, rcp_ln2) for s in row_slopes]
    slope = [b.fdiv(s, qk_scale) for s in slope_log2] if pre_qk else slope_log2
    anchor = list(row_anchors)
    if invariant:
        lane_key = [b.sub(lane_col, b.sub(a, anchor0)) for a in anchor]
        terms = [
            [
                b.fmul(s, b.sitofp_f32(b.add(k, b.const_i32(n * 16))))
                for n in range(n_tiles)
            ]
            for s, k in zip(slope, lane_key)
        ]
        seed = [
            [
                b.vec_pack([terms[atom * 4 + i][n] for i in range(4)], F32)
                for n in range(n_tiles)
            ]
            for atom in range(m_atoms)
        ]
    return AlibiTiledState(slope_log2, slope, anchor, lane_col, anchor0, seed)


def alibi_lse_shift(b: IRBuilder, slope_log2: Value, anchor: Value, query: Value):
    """``slope * (anchor - query)`` in log2 units: add it to the row max before
    the LSE store to undo the anchor (see the module docstring)."""
    return b.fmul(slope_log2, b.sitofp_f32(b.sub(anchor, query)))
