# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Uniform interior-tile test of the tiled 2D softmax (``use_boundary_tile_mask``).

A KV tile is *interior* for a workgroup when every key of the tile is visible to
every valid query row of the workgroup's q-block: then the per-element score mask
is ``select(true, s, -inf) == s`` and can be skipped. The test is made once per
tile from workgroup-uniform bounds, so it is a scalar branch around the mask and
never a per-lane condition.

An interior tile also skips the row-validity term of the mask, so a padding row of the
q-block carries finite, unmasked softmax state through the loop; as with the mask
phase split, only the epilogue's row-guarded stores keep it out of the output.

* :func:`boundary_tile_bounds` -- the half-open range ``[lo, hi)`` of interior
  tile indices (``lo`` only with a sliding window).
* :func:`boundary_tile_is_interior` -- the per-tile test against that range.
* :func:`boundary_tile_select` -- the branch: interior tiles keep their scores,
  boundary tiles select every score against its element mask.

The gfx942 and gfx950 tiled 2D builders share it.
"""

from __future__ import annotations

__all__ = [
    "boundary_tile_bounds",
    "boundary_tile_is_interior",
    "boundary_tile_select",
]


def boundary_tile_bounds(
    b,
    *,
    tile_size,
    max_seq_prefix_len,
    first_row_last_key,
    last_row_diag=None,
    window=None,
):
    """Return ``(lo, hi)``: tiles ``j`` with ``lo <= j < hi`` are interior.

    ``lo`` is ``None`` without a sliding window (every tile below ``hi`` is
    interior from its start). Both are wave-uniform (``readfirstlane``).

    * ``max_seq_prefix_len``: keys at or past it are masked, so a tile ends at or
      before it (``(j + 1) * T <= prefix``).
    * ``first_row_last_key``: the last key the q-block's *first* row sees, the
      tightest upper limit over its rows (``context_len + qb_start_pos`` plus the
      band's right bound), or ``None`` when the band has no upper bound.
    * ``last_row_diag`` and ``window``: both set exactly when the body masks a
      sliding window. ``last_row_diag`` is the diagonal position of the block's
      last valid row, the tightest lower limit; ``window`` is the runtime window
      kernarg (never the baked ``> 0`` flag). Key ``k`` is visible to a row at
      diagonal ``d`` iff ``d - k < window``.

    A negative operand of the divisions needs no clamp: the divisions truncate
    toward zero, which only moves a bound that is already at or below tile 0.

    The window is clamped to the prefix bound before ``last_row_diag - window``:
    a window below ``last_row_diag + 1 - max_seq_prefix_len`` already hides every
    key below the prefix, and the clamp keeps ``last_row_diag - window + 1`` at or
    below ``max_seq_prefix_len``, so a very negative kernarg cannot wrap the i32
    subtraction into ``lo == 0`` (every tile interior). The clamp can move ``lo``
    for a window that does not wrap, but only where ``[lo, hi)`` is empty either
    way, so it changes no interior range.
    """
    t = b.const_i32(tile_size)
    hi = b.div(max_seq_prefix_len, t)
    if first_row_last_key is not None:
        # (j + 1) * T - 1 <= last key  <=>  j < (last key + 1) // T
        by_upper = b.div(b.add(first_row_last_key, b.const_i32(1)), t)
        hi = b.select(b.cmp_lt(by_upper, hi), by_upper, hi)
    if window is None:
        return None, b.readfirstlane(hi)
    # Key k is visible to the last row iff k >= diag - window + 1; the tile starts
    # at or after that key: j * T >= first  <=>  j >= ceil(first / T).
    window_floor = b.sub(b.add(last_row_diag, b.const_i32(1)), max_seq_prefix_len)
    window = b.select(b.cmp_lt(window, window_floor), window_floor, window)
    first_visible = b.add(b.sub(last_row_diag, window), b.const_i32(1))
    lo = b.div(b.add(first_visible, b.const_i32(tile_size - 1)), t)
    return b.readfirstlane(lo), b.readfirstlane(hi)


def boundary_tile_is_interior(b, kv_tile, lo, hi):
    """Whether tile ``kv_tile`` lies in the interior range ``[lo, hi)``.

    ``lo`` is ``None`` for the range ``(-inf, hi)`` of a body without a window.
    """
    below_hi = b.cmp_lt(kv_tile, hi)
    if lo is None:
        return below_hi
    return b.land(b.cmp_ge(kv_tile, lo), below_hi)


def boundary_tile_select(b, interior, scores, boundary_mask, neg_inf):
    """The scores of one KV tile after the interior-tile branch.

    ``scores`` are the scaled (and softcapped) scores; on an interior tile they
    are returned as they are. On a boundary tile ``boundary_mask()`` is called
    inside the else region and must return one ``i1`` per score, in the order of
    ``scores``; each score is selected against it with ``neg_inf``.
    """
    branch = b.scf_if_else(interior, result_types=[s.type for s in scores])
    with branch as (then_ctx, else_ctx):
        with then_ctx:
            b.scf_yield(*scores)
        with else_ctx:
            keep = boundary_mask()
            b.scf_yield(
                *(b.select(k, s, neg_inf) for k, s in zip(keep, scores, strict=True))
            )
    return branch.results
