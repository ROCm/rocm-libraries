# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Runtime two-sided diagonal band for attention shells.

A shell-side utility: the attention inner bodies never call it.  A shell builds
one ``BandEmitter`` and uses it inside its score hook (per-cell keep) and
epilogue hook (per-row validity), and to derive a per-tile K-loop range.

* ``AttnRuntimeBounds`` -- per-sequence valid lengths and a two-sided
  diagonal band whose limits may be compile-time ints or runtime i32 values.
* ``BandEmitter`` -- emits the per-row band, per-cell keep predicate,
  per-row validity and k-tile range from those bounds.
* ``is_band_bound_below_i32_far`` / ``is_sliding_window_below_i32_far`` -- the
  host-side ``(ok, reason)`` check that a band bound is below ``I32_FAR``,
  shared by the attention spec validators and dispatch (C twins
  ``rocke_is_band_bound_below_i32_far`` / ``rocke_is_sliding_window_below_i32_far``).
  They emit no IR.

Band semantics (the keep rule)::

    keep(q, k) = k < seqlen_k
             and (right < 0 or k <= q + diag_offset + right)
             and (left  < 0 or k >= q + diag_offset - left)

``-1`` means unbounded. ``diag_offset`` is ``0`` for a top-left diagonal and
``seqlen_k - seqlen_q`` for a bottom-right one. A row is *valid* when it is
inside ``seqlen_q`` and its band, clipped to ``[0, seqlen_k)``, is non-empty;
this is decided from the bounds, never from the softmax denominator (the masked
fill value of the body mask is finite, so a fully masked row can still
accumulate a positive sum).  Runtime bounds must stay below 2**30; callers
normalise "unbounded" to -1.  The constructor emits constants, so construct the
emitter once, inside the shell only.

Forward shells (the tiled 2D / 3D bodies) use :class:`TiledBand` instead of a
``BandEmitter``: their band is the same keep rule with ``diag_offset`` the
kernel's ``context_len``, ``right`` a build-time ``right_bound`` and ``left``
the window translated by :func:`window_to_left_bound`.  It emits nothing up
front, so a kernel that routes its mask through it keeps its IR.  The dense
bodies, whose band is fixed at build time, use :class:`DenseBand`.

Window convention: a forward ``sliding_window`` ``W`` keeps ``W`` keys, the
diagonal included (cuDNN / hipDNN ``left_bound``, semantics register entry
SEM-001), so ``left = W - 1``.  :func:`window_to_left_bound` is the one place
that converts.

C++ twin: ``helper_rocke.helpers.attention_band.h``; the parity pairs
``library/tests/parity/attention_bwd_band_emit`` and
``library/tests/parity/attention_fwd_band_emit`` hold the two byte-identical.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, Union

from ..core.ir import IRBuilder, Value

__all__ = [
    "I32_FAR",
    "AttnRuntimeBounds",
    "BandEmitter",
    "DenseBand",
    "RowBand",
    "TiledBand",
    "diagonal_offset",
    "is_band_bound_below_i32_far",
    "is_sliding_window_below_i32_far",
    "window_to_left_bound",
]

# A limit past every row, key, length and band bound (all stay below 2**30):
# the stand-in for "no limit" when a bound is only known at run time, with
# i32 headroom for one more addition of such a value.
I32_FAR = 1 << 30

IntOrValue = Union[int, Value]


def is_band_bound_below_i32_far(
    name: str, value: int, *, unbounded_hint: str
) -> tuple[bool, str]:
    """``(ok, reason)``: is the band bound ``name = value`` below :data:`I32_FAR`?

    A bound at or past ``I32_FAR`` is past every key, and a kernel adding it to a
    row or key position overflows i32. Only the upper side is checked: the
    caller owns its lower limit and its spelling of "no bound", which
    ``unbounded_hint`` names (e.g. ``"-1 for unbounded"``) so the reason says
    what to pass instead. The C++ engine's validators share this reason text
    (``rocke_is_band_bound_below_i32_far``).
    """
    if value < I32_FAR:
        return True, ""
    return False, (
        f"{name} must be < {I32_FAR} (2**30): a larger bound is past every key and "
        f"would overflow the i32 band arithmetic; use {unbounded_hint}, got {value}"
    )


def is_sliding_window_below_i32_far(sliding_window: int) -> tuple[bool, str]:
    """:func:`is_band_bound_below_i32_far` for an attention spec's
    ``sliding_window`` (0 = no window), the one spelling of its name and hint.
    C twin: ``rocke_is_sliding_window_below_i32_far``."""
    return is_band_bound_below_i32_far(
        "sliding_window", sliding_window, unbounded_hint="0 for no window"
    )


def _is_static_unbounded(x: IntOrValue) -> bool:
    return isinstance(x, int) and x < 0


@dataclass(frozen=True)
class AttnRuntimeBounds:
    """Valid lengths and diagonal band of one sequence (see module docstring).

    Each field is either a Python int (known when the kernel is built; a static
    ``-1`` bound emits no IR at all) or an i32 SSA value (known at launch).
    ``seqlen_q`` / ``seqlen_k`` are the per-sequence valid counts, not the
    allocated extents.
    """

    seqlen_q: IntOrValue
    seqlen_k: IntOrValue
    diag_offset: IntOrValue = 0
    left_bound: IntOrValue = -1
    right_bound: IntOrValue = -1
    # Derive the k-tile loop range from the band so tiles that no row of the
    # q-tile can attend are never loaded. Ignored when the caller passes an
    # explicit ``k_tile_start`` / ``k_tile_stop``.
    skip_tiles: bool = True

    def __post_init__(self) -> None:
        for name in ("left_bound", "right_bound"):
            v = getattr(self, name)
            if isinstance(v, int) and v < -1:
                raise ValueError(f"{name} must be >= -1 (got {v})")


@dataclass(frozen=True)
class RowBand:
    """Loop-invariant band facts of one query row (computed once per slot)."""

    q_pos: Value
    row_in: Value
    valid: Value
    lo: Optional[Value]  # smallest attendable key position (None: no left limit)
    hi: Optional[Value]  # largest attendable key position (None: no right limit)


class BandEmitter:
    """Emit band arithmetic for one :class:`AttnRuntimeBounds`.

    The constructor emits the shared limits (``seqlen - 1``), so build it once.
    """

    def __init__(self, b: IRBuilder, bounds: AttnRuntimeBounds) -> None:
        self.b = b
        self.bounds = bounds
        self.sq = self._i32(bounds.seqlen_q)
        self.sk = self._i32(bounds.seqlen_k)
        one = b.const_i32(1)
        self._zero = b.const_i32(0)
        self.sk_minus1 = b.sub(self.sk, one)  # -1 when the key sequence is empty
        self.off = (
            None
            if isinstance(bounds.diag_offset, int) and bounds.diag_offset == 0
            else self._i32(bounds.diag_offset)
        )
        self.left = (
            None if _is_static_unbounded(bounds.left_bound) else bounds.left_bound
        )
        self.right = (
            None if _is_static_unbounded(bounds.right_bound) else bounds.right_bound
        )
        self._far = None

    def _i32(self, x: IntOrValue) -> Value:
        return self.b.const_i32(x) if isinstance(x, int) else x

    def _far_const(self) -> Value:
        if self._far is None:
            self._far = self.b.const_i32(I32_FAR)
        return self._far

    # -- per-row / per-cell predicates -----------------------------------------

    def row_band(self, q_pos: Value) -> RowBand:
        b = self.b
        row_in = b.cmp_lt(q_pos, self.sq)
        centre = q_pos if self.off is None else b.add(q_pos, self.off)
        lo = hi = None
        if self.right is not None:
            r = self._i32(self.right)
            hi = b.add(centre, r)
            if not isinstance(self.right, int):
                hi = b.select(b.cmp_lt(r, self._zero), self._far_const(), hi)
        if self.left is not None:
            lft = self._i32(self.left)
            lo = b.sub(centre, lft)
            if not isinstance(self.left, int):
                lo = b.select(
                    b.cmp_lt(lft, self._zero), b.sub(self._zero, self._far_const()), lo
                )
        lo_eff = self._zero if lo is None else b.smax(lo, self._zero)
        hi_eff = self.sk_minus1 if hi is None else b.smin(hi, self.sk_minus1)
        valid = b.land(row_in, b.cmp_le(lo_eff, hi_eff))
        return RowBand(q_pos=q_pos, row_in=row_in, valid=valid, lo=lo, hi=hi)

    def col_in(self, k_pos: Value) -> Value:
        return self.b.cmp_lt(k_pos, self.sk)

    def cell_keep(self, rb: RowBand, k_pos: Value, col_in: Value) -> Value:
        b = self.b
        keep = col_in
        if rb.hi is not None:
            keep = b.land(keep, b.cmp_le(k_pos, rb.hi))
        if rb.lo is not None:
            keep = b.land(keep, b.cmp_ge(k_pos, rb.lo))
        return keep

    # -- k-tile range ---------------------------------------------------------

    def k_tile_range(
        self, q_pos_first: Value, block_m: int, block_k: int
    ) -> Tuple[Value, Value]:
        """``[start, stop)`` k-tile indices any row of the q-tile can attend.

        ``q_pos_first`` is the in-sequence row of the tile's first row. The range
        is a superset of every row's band (each row still applies its own cell
        keep), and is empty (``stop <= start``) for a tile with nothing to read.
        """
        b = self.b
        ck = b.const_i32(block_k)
        centre0 = q_pos_first if self.off is None else b.add(q_pos_first, self.off)
        if self.left is None:
            start = self._zero
        else:
            lft = self._i32(self.left)
            lo0 = b.sub(centre0, lft)
            if not isinstance(self.left, int):
                lo0 = b.select(b.cmp_lt(lft, self._zero), self._zero, lo0)
            start = b.div(b.smax(lo0, self._zero), ck)
        if self.right is None:
            hi_last = self.sk_minus1
        else:
            r = self._i32(self.right)
            hi_raw = b.add(b.add(centre0, b.const_i32(block_m - 1)), r)
            if not isinstance(self.right, int):
                hi_raw = b.select(b.cmp_lt(r, self._zero), self._far_const(), hi_raw)
            hi_last = b.smin(hi_raw, self.sk_minus1)
        # (hi + block_k) // block_k == hi // block_k + 1 for hi >= 0 and 0 for
        # an empty range (hi == -1); clamp so very negative values stay empty.
        stop = b.div(b.add(b.smax(hi_last, b.const_i32(-1)), ck), ck)
        return start, stop

    def k_tile_count_ceil(self, block_k: int) -> Value:
        b = self.b
        ck = b.const_i32(block_k)
        return b.div(b.add(self.sk, b.const_i32(block_k - 1)), ck)


# -- forward shells -----------------------------------------------------------


def window_to_left_bound(window: int) -> int:
    """The ``left_bound`` of a forward ``sliding_window``: ``W`` keys, diagonal
    included, is ``left = W - 1``; ``W <= 0`` (no window) is ``-1`` (unbounded).

    A runtime window needs no conversion op: the tiled bodies compare
    ``diag - k < W`` directly, which is ``k >= diag - (W - 1)``.
    """
    return window - 1 if window > 0 else -1


def diagonal_offset(
    b: IRBuilder, causal_top_left: bool, kv_len: Value, q_len: Value
) -> Value:
    """``diag_offset`` of the forward band (the kernels' ``context_len``): query
    ``q`` sits on diagonal position ``diag_offset + q``.  Bottom-right
    ``kv_len - q_len``; top-left 0."""
    if causal_top_left:
        return b.const_i32(0)
    return b.sub(kv_len, q_len)


@dataclass(frozen=True)
class TiledBand:
    """The keep rule of a forward tiled body, emitted at each call site.

    ``right_bound`` is a build-time int (0 causal, ``R > 0`` lookahead, ``-1``
    unbounded).  ``window`` is the runtime ``sliding_window`` i32 (``W`` keys,
    ``left = W - 1``), or ``None`` when the kernel is built without a window.
    A query row's *causal limit* is ``diag_offset + q``; the row keeps key ``k``
    iff ``k < seqlen_k``, ``k <= causal_lim + right_bound`` (right bound set)
    and ``causal_lim - k < W`` (window set).

    Nothing is emitted at construction, and every method creates its ops in the
    order the bodies inlined them, so ``right_bound == 0`` without a window
    builds the causal IR the bodies built before the band existed.
    """

    b: IRBuilder
    right_bound: int
    window: Optional[Value] = None

    def __post_init__(self) -> None:
        if self.right_bound < -1:
            raise ValueError(f"right_bound must be >= -1 (got {self.right_bound})")

    # -- per-row limits -------------------------------------------------------

    def causal_limit(self, context_len: Value, qpos: Value) -> Value:
        """``context_len + qpos``: the row's diagonal key, from which the right
        bound and the window are measured."""
        return self.b.add(context_len, qpos)

    def upper_lim(self, causal_lim: Value) -> Value:
        """``causal_lim + right_bound``: the last key the row keeps (before the
        ``seqlen_k`` clip).  No op unless there is a lookahead."""
        if self.right_bound <= 0:
            return causal_lim
        return self.b.add(causal_lim, self.b.const_i32(self.right_bound))

    def last_key(self, context_len: Value, qpos: Value, seq_len: Value) -> Value:
        """The last key visible to query position ``qpos``: ``seq_len - 1`` when
        the right side is unbounded."""
        if self.right_bound < 0:
            return self.b.sub(seq_len, self.b.const_i32(1))
        return self.upper_lim(self.causal_limit(context_len, qpos))

    def valid_tail(self, causal_lim: Value, prefix_tail: Value) -> Value:
        """``min(causal_lim + right_bound, prefix_tail)``: the last key a row may
        keep, or ``prefix_tail`` when the right side is unbounded."""
        if self.right_bound < 0:
            return prefix_tail
        lim = self.upper_lim(causal_lim)
        return self.b.select(self.b.cmp_lt(lim, prefix_tail), lim, prefix_tail)

    # -- per-cell keep --------------------------------------------------------

    def upper_ok(self, col_abs: Value, causal_lim: Value) -> Optional[Value]:
        """``col_abs <= causal_lim + right_bound``, or ``None`` when unbounded."""
        if self.right_bound < 0:
            return None
        return self.b.cmp_le(col_abs, self.upper_lim(causal_lim))

    def row_mask(
        self, row_ok: Value, upper_ok: Optional[Value], in_prefix: Value
    ) -> Value:
        """``row_ok & upper_ok & in_prefix`` (``upper_ok`` may be ``None``)."""
        if upper_ok is None:
            return self.b.land(row_ok, in_prefix)
        return self.b.land(self.b.land(row_ok, upper_ok), in_prefix)

    def window_ok(self, causal_lim: Value, col_abs: Value) -> Optional[Value]:
        """``causal_lim - col_abs < W`` (the left side), or ``None`` without a
        window."""
        if self.window is None:
            return None
        return self.b.cmp_lt(self.b.sub(causal_lim, col_abs), self.window)

    def cell_mask(
        self, row_ok: Value, col_abs: Value, causal_lim: Value, prefix_len: Value
    ) -> Value:
        """The full keep predicate of one score: ``row_ok``, the right bound,
        ``col_abs < prefix_len`` and the window.  ``prefix_len`` is the block's
        :meth:`max_prefix_len` (``seqlen_k`` clipped by the block's last row)."""
        b = self.b
        upper = self.upper_ok(col_abs, causal_lim)
        in_prefix = b.cmp_lt(col_abs, prefix_len)
        m_ok = self.row_mask(row_ok, upper, in_prefix)
        win = self.window_ok(causal_lim, col_abs)
        return m_ok if win is None else b.land(m_ok, win)

    # -- k-tile range ---------------------------------------------------------

    def max_prefix_len(
        self, context_len: Value, qb_start_pos: Value, last_row: int, seq_len: Value
    ) -> Value:
        """Keys a query block reaches: ``min(context_len + qb_start_pos +
        last_row + 1 + right_bound, seq_len)``, or ``seq_len`` when the right
        side is unbounded.  ``last_row`` is the block's last query-position
        offset."""
        if self.right_bound < 0:
            return seq_len
        b = self.b
        msp_raw = b.add(
            b.add(context_len, qb_start_pos),
            b.const_i32(last_row + 1 + self.right_bound),
        )
        return b.select(b.cmp_lt(msp_raw, seq_len), msp_raw, seq_len)

    def prefix_tiles(self, prefix_len: Value, block_k: int) -> Value:
        """``ceil(prefix_len / block_k)``: the k tiles :meth:`max_prefix_len`
        spans (``<= 0`` for a block no row of which keeps a key)."""
        b = self.b
        return b.div(b.add(prefix_len, b.const_i32(block_k - 1)), b.const_i32(block_k))

    def k_tile_range(
        self,
        context_len: Value,
        qb_start_pos: Value,
        last_row: int,
        q_len: Value,
        seq_len: Value,
        block_k: int,
    ) -> Tuple[Value, Value, Value, Value]:
        """``(prefix_len, num_tiles, tile_start, tile_end)`` of a query block.

        ``num_tiles`` covers :meth:`max_prefix_len`; with a window the range
        drops the tiles left of the block's first row's window and right of the
        last valid row's band (``qb_start_pos + last_row`` clipped to
        ``q_len - 1``).  ``tile_start`` / ``tile_end`` without a window are
        ``0`` / ``num_tiles``.
        """
        b = self.b
        msp = self.max_prefix_len(context_len, qb_start_pos, last_row, seq_len)
        num_tiles = self.prefix_tiles(msp, block_k)
        if self.window is None:
            return msp, num_tiles, b.const_i32(0), num_tiles
        qpos_hi_raw = b.add(qb_start_pos, b.const_i32(last_row))
        cur_q_minus1 = b.sub(q_len, b.const_i32(1))
        qpos_hi = b.select(
            b.cmp_lt(qpos_hi_raw, cur_q_minus1), qpos_hi_raw, cur_q_minus1
        )
        first_allowed_key = b.add(
            b.sub(b.add(context_len, qb_start_pos), self.window), b.const_i32(1)
        )
        last_allowed_key = self.last_key(context_len, qpos_hi, seq_len)
        tile_start_raw = b.div(first_allowed_key, b.const_i32(block_k))
        tile_start = b.select(
            b.cmp_lt(tile_start_raw, b.const_i32(0)), b.const_i32(0), tile_start_raw
        )
        tile_end_raw = b.add(
            b.div(last_allowed_key, b.const_i32(block_k)), b.const_i32(1)
        )
        tile_end = b.select(b.cmp_lt(tile_end_raw, num_tiles), tile_end_raw, num_tiles)
        return msp, num_tiles, tile_start, tile_end

    def unmasked_tile_split(
        self,
        context_len: Value,
        qb_start_pos: Value,
        prefix_len: Value,
        block_k: int,
        tile_start: Value,
        tile_end: Value,
    ) -> Value:
        """First tile of ``[tile_start, tile_end)`` that needs the cell mask.

        Tile ``j`` (keys ``[j*T, (j+1)*T)``) is mask-free when every key is
        below ``prefix_len`` and within the right bound of the block's first
        row (the row with the smallest limit).  Only valid without a window:
        the left side would mask the leading tiles.
        """
        if self.window is not None:
            raise ValueError("unmasked_tile_split needs a band without a window")
        b = self.b
        if self.right_bound < 0:
            split_raw = b.div(prefix_len, b.const_i32(block_k))
        else:
            min_causal_lim = self.upper_lim(
                self.causal_limit(context_len, qb_start_pos)
            )
            full_by_causal = b.div(
                b.add(min_causal_lim, b.const_i32(1)), b.const_i32(block_k)
            )
            full_by_prefix = b.div(prefix_len, b.const_i32(block_k))
            split_raw = b.select(
                b.cmp_lt(full_by_causal, full_by_prefix),
                full_by_causal,
                full_by_prefix,
            )
        split_lo = b.select(b.cmp_lt(split_raw, tile_start), tile_start, split_raw)
        return b.select(b.cmp_lt(split_lo, tile_end), split_lo, tile_end)

    def diagonal_tile_split(
        self,
        context_len: Value,
        qb_start_pos: Value,
        prefix_len: Value,
        block_k: int,
        tile_start: Value,
        tile_end: Value,
        *,
        top_left: bool,
    ) -> Value:
        """A conservative :meth:`unmasked_tile_split`: tiles before
        ``(context_len + qb_start_pos + right_bound) // block_k`` (the tile
        holding the first row's last kept key is masked even when whole).

        Off the default band (top-left, or a right bound other than 0) the limit
        can pass the last key, so it is also clipped by ``prefix_len``; the
        bottom-right causal band always ends inside the prefix.  Only valid
        without a window.
        """
        if self.window is not None:
            raise ValueError("diagonal_tile_split needs a band without a window")
        b = self.b
        if top_left or self.right_bound != 0:
            full_by_prefix = b.div(prefix_len, b.const_i32(block_k))
            if self.right_bound < 0:
                split_raw = full_by_prefix
            else:
                full_by_band = b.div(
                    self.upper_lim(self.causal_limit(context_len, qb_start_pos)),
                    b.const_i32(block_k),
                )
                split_raw = b.select(
                    b.cmp_lt(full_by_band, full_by_prefix), full_by_band, full_by_prefix
                )
        else:
            split_raw = b.div(
                self.causal_limit(context_len, qb_start_pos), b.const_i32(block_k)
            )
        split = b.select(b.cmp_lt(split_raw, tile_start), tile_start, split_raw)
        return b.select(b.cmp_lt(tile_end, split), tile_end, split)

    # -- whole-block bodies (the gfx942 4-warp GQA kernels) -------------------
    #
    # These bodies loop over k tiles of ``block_k`` keys for a block of ``rows``
    # consecutive query positions starting at ``qbase`` and mask with the
    # negated keep (``cell_dropped``).

    def cell_dropped(self, key: Value, diag: Value, seq_len: Value) -> Value:
        """The negated keep of one score: ``key > diag + right_bound``, or
        ``key >= seq_len``, or (window) ``diag - key >= W``.  ``diag`` is the
        row's :meth:`causal_limit`."""
        b = self.b
        if self.right_bound < 0:
            dropped = b.cmp_ge(key, seq_len)
        else:
            past_diag = b.cmp_gt(key, self.upper_lim(diag))
            dropped = b.lor(past_diag, b.cmp_ge(key, seq_len))
        if self.window is not None:
            dropped = b.lor(dropped, b.cmp_ge(b.sub(diag, key), self.window))
        return dropped

    def keyless_row(
        self, context_len: Value, qpos: Value, seq_len: Value, *, top_left: bool
    ) -> Value:
        """True when row ``qpos`` keeps no key (its O is 0, its LSE -inf).

        For ``right_bound >= 0`` and ``seq_len >= 1`` this is exactly "the
        clipped band is empty": bottom-right puts every diagonal at or before the
        last key, so only a right limit left of key 0 empties a row; top-left
        puts the diagonal at or after key 0, so only a window starting past the
        last key does.
        """
        if self.right_bound < 0:
            raise ValueError("keyless_row needs a right bound (right_bound >= 0)")
        b = self.b
        if top_left and self.window is not None:
            first = b.sub(self.causal_limit(context_len, qpos), self.window)
            return b.cmp_ge(first, b.sub(seq_len, b.const_i32(1)))
        last = self.upper_lim(self.causal_limit(context_len, qpos))
        return b.cmp_lt(last, b.const_i32(0))

    def diagonal_tile_end(
        self, context_len: Value, qbase: Value, rows: int, seq_len: Value, block_k: int
    ) -> Value:
        """End of the block's k-tile loop: ``min(ceil((context_len + qbase +
        rows + right_bound) / block_k), ceil(seq_len / block_k))``, the tiles up
        to the last row's last kept key; ``ceil(seq_len / block_k)`` when the
        right side is unbounded."""
        b = self.b
        if self.right_bound >= 0:
            diag_t = b.div(
                b.add(
                    b.add(context_len, qbase),
                    b.const_i32(rows + self.right_bound + block_k - 1),
                ),
                b.const_i32(block_k),
            )
        seq_t = b.div(b.add(seq_len, b.const_i32(block_k - 1)), b.const_i32(block_k))
        if self.right_bound < 0:
            return seq_t
        return b.select(b.cmp_lt(diag_t, seq_t), diag_t, seq_t)

    def window_tile_start(
        self, context_len: Value, qbase: Value, block_k: int
    ) -> Value:
        """First k tile the block's window reaches: ``max(context_len + qbase -
        W, 0) // block_k`` (a key early: a superset); ``0`` without a window."""
        b = self.b
        if self.window is None:
            return b.const_i32(0)
        ks = b.sub(b.add(context_len, qbase), self.window)
        ks = b.select(b.cmp_gt(ks, b.const_i32(0)), ks, b.const_i32(0))
        return b.div(ks, b.const_i32(block_k))

    def interior_tile_range(
        self,
        context_len: Value,
        qbase: Value,
        rows: int,
        seq_len: Value,
        block_k: int,
        tile_start: Value,
        tile_end: Value,
    ) -> Tuple[Value, Value]:
        """``(a, c)`` splitting ``[tile_start, tile_end)`` into masked
        ``[tile_start, a)``, mask-free ``[a, c)`` and masked ``[c, tile_end)``.

        A tile is mask-free when every row of the block keeps every key in it:
        its last key is at most the first row's diagonal (plus the right bound)
        and below ``seq_len``, and (window) its first key is inside the last
        row's window.
        """
        if self.right_bound < 0:
            raise ValueError(
                "interior_tile_range needs a right bound (right_bound >= 0)"
            )
        b = self.b
        q_blk_lo = self.causal_limit(context_len, qbase)
        q_blk_hi = b.add(self.causal_limit(context_len, qbase), b.const_i32(rows - 1))
        cn = b.sub(self.upper_lim(q_blk_lo), b.const_i32(block_k - 1))
        end_by_diag = b.select(
            b.cmp_lt(cn, b.const_i32(0)),
            b.const_i32(0),
            b.add(b.div(cn, b.const_i32(block_k)), b.const_i32(1)),
        )
        end_by_seq = b.div(seq_len, b.const_i32(block_k))
        int_end = b.select(b.cmp_lt(end_by_diag, end_by_seq), end_by_diag, end_by_seq)
        if self.window is not None:
            sn = b.sub(b.add(q_blk_hi, b.const_i32(1)), self.window)
            cs = b.div(b.add(sn, b.const_i32(block_k - 1)), b.const_i32(block_k))
            int_start = b.select(b.cmp_lt(sn, b.const_i32(0)), tile_start, cs)
        else:
            int_start = tile_start

        def clamp(x, lo, hi):
            x = b.select(b.cmp_lt(x, lo), lo, x)
            return b.select(b.cmp_lt(hi, x), hi, x)

        a = clamp(int_start, tile_start, tile_end)
        return a, clamp(int_end, a, tile_end)


def _clamp(b: IRBuilder, x: Value, lo: Value, hi: Value) -> Value:
    """``min(max(x, lo), hi)`` in the dense bodies' select form."""
    x = b.select(b.cmp_lt(x, lo), lo, x)
    return b.select(b.cmp_lt(x, hi), x, hi)


@dataclass(frozen=True)
class DenseBand:
    """The keep rule of a forward dense body, every bound fixed at build time.

    ``causal`` sets the right side (``k <= q + right_bound``; unbounded when
    off), ``window`` ``W > 0`` the left side (``q - k < W``, ``left = W - 1``).
    Query ``q`` is the row's diagonal position: its token plus the diagonal
    offset (0 top-left; the bottom-right shift, plain causal only).  ``block_m``
    and ``block_n`` are the body's query block and KV tile, ``block_n`` dividing
    ``block_m`` and ``W``.

    Nothing is emitted at construction, and every method creates its ops in the
    order the dense bodies inlined them, so routing a body through it keeps its IR.
    """

    b: IRBuilder
    causal: bool
    right_bound: int = 0
    window: int = 0

    def __post_init__(self) -> None:
        if self.right_bound < 0:
            raise ValueError(f"right_bound must be >= 0 (got {self.right_bound})")
        if self.right_bound > 0 and not self.causal:
            raise ValueError("right_bound > 0 requires causal=True")
        if self.window < 0:
            raise ValueError(f"window must be >= 0 (got {self.window})")

    # -- build-time facts -------------------------------------------------------

    def keyless_rows(self, seqlen_q: int, seqlen_kv: int) -> bool:
        """Whether a top-left ``seqlen_q x seqlen_kv`` problem has a query row that
        keeps no key: only a window can empty a row (``Sq > Skv + W - 1``)."""
        return self.window > 0 and seqlen_q > seqlen_kv + self.window - 1

    def drops_padded_keys(self, seqlen_q: int, seqlen_kv: int) -> bool:
        """Whether the band alone drops every key ``k >= seqlen_kv`` for every
        top-left query row ``q < seqlen_q``: causal and ``Sq - 1 + R < Skv``."""
        return self.causal and seqlen_q + self.right_bound <= seqlen_kv

    def _lookahead_tiles(self, block_n: int, diagonal: int = 0) -> int:
        """KV tiles whose keys the first row of a block keeps past its tile:
        ``(diagonal + right_bound) // block_n``."""
        return (diagonal + self.right_bound) // block_n

    # -- per-score mask ---------------------------------------------------------

    def query_pos(
        self, query_tok: Value, diagonal: Union[int, Value, None] = 0
    ) -> Value:
        """The row's diagonal position: ``query_tok + diagonal`` (no op at 0)."""
        if diagonal is None or (isinstance(diagonal, int) and diagonal == 0):
            return query_tok
        if isinstance(diagonal, int):
            return self.b.add(query_tok, self.b.const_i32(diagonal))
        return self.b.add(query_tok, diagonal)

    def score_limits(
        self, qpos: Value, *, lower: bool
    ) -> Tuple[Optional[Value], Value]:
        """``(floor, upper)``: the row keeps ``k > floor`` (``qpos - W``, only when
        ``lower``) and ``k <= upper`` (``qpos + right_bound``, read under causal)."""
        b = self.b
        floor = b.sub(qpos, b.const_i32(self.window)) if lower else None
        upper = qpos
        if self.right_bound > 0:
            upper = b.add(qpos, b.const_i32(self.right_bound))
        return floor, upper

    def lane_score_limits(
        self, qpos: Value, row_offset: Value, *, lower: bool, upper: bool
    ) -> Tuple[Optional[Value], Optional[Value]]:
        """:meth:`score_limits` less ``row_offset``, for keys addressed as a
        constant offset from the lane's first key.  The floor is ``None`` unless
        ``lower``, the upper limit ``None`` unless ``upper`` and causal."""
        b = self.b
        floor = (
            b.sub(b.sub(qpos, b.const_i32(self.window)), row_offset) if lower else None
        )
        up = None
        if upper and self.causal:
            up = b.sub(
                (
                    b.add(qpos, b.const_i32(self.right_bound))
                    if self.right_bound
                    else qpos
                ),
                row_offset,
            )
        return floor, up

    def mask_score(
        self,
        score: Value,
        key: Value,
        upper: Value,
        floor: Optional[Value],
        fill: Value,
        *,
        apply_upper: bool = True,
    ) -> Value:
        """``score`` where key ``key`` is kept, else ``fill``: the upper bound
        (causal and ``apply_upper``), then the window floor (when given)."""
        b = self.b
        if apply_upper and self.causal:
            score = b.select(b.cmp_le(key, upper), score, fill)
        if floor is not None:
            score = b.select(b.cmp_gt(key, floor), score, fill)
        return score

    # -- KV-loop limits ---------------------------------------------------------

    def tile_end(
        self,
        qb: Value,
        block_m: int,
        block_n: int,
        n_ktiles,
        *,
        diagonal: Union[int, Value] = 0,
        keep_one: bool = False,
    ) -> Value:
        """Exclusive end of query block ``qb``'s KV tiles: the ceil of its last
        kept key ``qb * block_m + block_m - 1 + diagonal + right_bound``, clipped
        to ``n_ktiles``; ``n_ktiles`` itself without a causal bound.

        ``n_ktiles`` is a value or a zero-argument callable (called at each use).
        A runtime ``diagonal`` (bottom-right) admits no right bound.
        ``keep_one`` (runtime diagonal only) raises an end at or below zero to 1:
        a block whose rows all precede the diagonal runs one fully masked tile
        instead of a zero- or negative-trip loop.
        """
        b = self.b

        def nk():
            return n_ktiles() if callable(n_ktiles) else n_ktiles

        if not self.causal:
            return nk()
        if isinstance(diagonal, int):
            end = b.add(
                b.mul(qb, b.const_i32(block_m // block_n)),
                b.const_i32((block_m - 1 + diagonal + self.right_bound) // block_n + 1),
            )
        else:
            if self.right_bound:
                raise ValueError("a runtime diagonal admits no right bound")
            end = b.add(
                b.div(
                    b.add(
                        b.mul(qb, b.const_i32(block_m)),
                        b.add(diagonal, b.const_i32(block_m - 1)),
                    ),
                    b.const_i32(block_n),
                ),
                b.const_i32(1),
            )
            if keep_one:
                end = b.select(b.cmp_lt(end, nk()), end, nk())
                return b.select(b.cmp_gt(end, b.const_i32(0)), end, b.const_i32(1))
        return b.select(b.cmp_lt(end, nk()), end, nk())

    def window_start_tile(self, qb: Value, block_m: int, block_n: int) -> Value:
        """First KV tile query block ``qb``'s window reaches (top-left):
        ``max(qb * block_m / block_n - W / block_n, 0)``."""
        if self.window <= 0:
            raise ValueError("window_start_tile needs a window")
        b = self.b
        diag = b.mul(qb, b.const_i32(block_m // block_n))
        lo = b.sub(diag, b.const_i32(self.window // block_n))
        return b.select(b.cmp_gt(lo, b.const_i32(0)), lo, b.const_i32(0))

    # -- tile classes -----------------------------------------------------------

    def diagonal_split_tile(
        self,
        qb: Value,
        block_m: int,
        block_n: int,
        *,
        diagonal: Union[int, Value] = 0,
        lookahead: bool = True,
        keyless_rows: bool = False,
    ) -> Value:
        """First KV tile of block ``qb`` that may need the causal mask: every key
        of an earlier tile is kept by every row of the block (window-free).

        ``lookahead=False`` leaves the right bound's extra tiles masked (a
        conservative split; the mask on a kept key is a no-op).
        ``keyless_rows`` (runtime diagonal only): rows may precede the diagonal,
        so a negative split is raised to tile 0.
        """
        b = self.b
        if not isinstance(diagonal, int):
            start = b.div(
                b.add(b.mul(qb, b.const_i32(block_m)), diagonal), b.const_i32(block_n)
            )
            if keyless_rows:
                start = b.select(b.cmp_gt(start, b.const_i32(0)), start, b.const_i32(0))
            return start
        start = b.mul(qb, b.const_i32(block_m // block_n))
        extra = self._lookahead_tiles(block_n, diagonal) if lookahead else 0
        if extra:
            start = b.add(start, b.const_i32(extra))
        return start

    def window_phase_split(
        self,
        qb: Value,
        block_m: int,
        block_n: int,
        first: Value,
        end: Value,
        *,
        peel_first: bool,
        lookahead: bool = True,
    ) -> Tuple[Value, Value, Optional[Value]]:
        """``(lo, mid_lo, mid_hi)`` splitting a windowed block's tiles into the
        window edge ``[lo, mid_lo)`` (window floor needed), the mask-free
        ``[mid_lo, mid_hi)`` and the diagonal edge ``[mid_hi, end)`` (top-left).

        ``lo`` is ``first``, or ``first + 1`` when the body peeled the first tile.
        Without a causal bound every tile from ``mid_lo`` on is mask-free and
        ``mid_hi`` is ``None``.  ``lookahead`` as in :meth:`diagonal_split_tile`.
        """
        if self.window <= 0:
            raise ValueError("window_phase_split needs a window")
        b = self.b
        n_per = block_m // block_n
        diag_start = b.mul(qb, b.const_i32(n_per))
        lo = b.add(first, b.const_i32(1)) if peel_first else first
        left_end = b.add(diag_start, b.const_i32(n_per - self.window // block_n))
        if not self.causal:
            return lo, _clamp(b, left_end, lo, end), None
        extra = self._lookahead_tiles(block_n) if lookahead else 0
        if extra:
            diag_start = b.add(diag_start, b.const_i32(extra))
        mid_lo = _clamp(b, left_end, lo, end)
        return lo, mid_lo, _clamp(b, diag_start, mid_lo, end)

    def tile_keyless(self, key0: Value, q0: Value, rows: int, block_n: int) -> Value:
        """Whether rows ``q0 .. q0 + rows - 1`` keep no key of the tile starting at
        ``key0`` (causal, windowed): it is past the last row's upper bound or
        behind the first row's window."""
        b = self.b
        past_diag = b.cmp_gt(key0, b.add(q0, b.const_i32(rows - 1 + self.right_bound)))
        behind_window = b.cmp_le(
            b.add(key0, b.const_i32(block_n - 1)), b.sub(q0, b.const_i32(self.window))
        )
        return b.lor(past_diag, behind_window)

    # -- keyless rows -----------------------------------------------------------

    def row_has_key(
        self, query_row: Value, kv_length: Value, *, diagonal: Union[int, Value] = 0
    ) -> Value:
        """Whether row ``query_row`` keeps any key of ``[0, kv_length)``: its kept
        range ``[max(0, q - (W - 1)), min(kv_length - 1, q + right_bound)]`` is
        non-empty.  Decided from the bounds, never from the softmax sum.
        ``diagonal`` is a build-time int (0 emits nothing) or a runtime i32."""
        b = self.b
        last_key = b.sub(kv_length, b.const_i32(1))
        shifted_q = self.query_pos(query_row, diagonal)
        upper_q = (
            b.add(shifted_q, b.const_i32(self.right_bound))
            if self.right_bound
            else shifted_q
        )
        upper = b.smin(last_key, upper_q) if self.causal else last_key
        lower = (
            b.smax(b.const_i32(0), b.sub(shifted_q, b.const_i32(self.window - 1)))
            if self.window
            else b.const_i32(0)
        )
        return b.cmp_le(lower, upper)
