# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Emit helpers for the DSA top-k selection body.

The selection is a counting-only radix select over an order-preserving integer
key, followed by an order-preserving compaction. Split out of ``dsa_topk.py``
so the three phases read as three named steps rather than one long emitter.

Why counting-only: the DSL offers ``atomic_add`` and nothing else (no
``atomic_max``, no ``atomic_cas``), so a candidate heap or a lock-free threshold
refinement has no primitive to stand on. Counting also keeps the on-chip state
to a histogram and one scan buffer.

The three phases, all within one workgroup owning one query row:

1. :func:`emit_sortable_key` maps each f32 score to a uint32 whose unsigned
   order matches the float order, so the radix can bucket on raw bit fields.
2. :func:`emit_radix_select` runs a fixed number of histogram passes, each
   narrowing the threshold by ``bits_per_pass`` bits. It returns the exact
   threshold key and the tie budget, the number of keys equal to the threshold
   that are still owed.
3. :func:`emit_compaction` walks the row in ascending position order and writes
   the selected positions out. Ascending order is what makes the output sorted
   without a sort, and what makes the tie-break deterministic.
"""

from __future__ import annotations

from typing import Tuple

from rocke.core.ir import I32, IRBuilder, Value
from rocke.helpers.scan import block_exclusive_scan_i32, lds_zero_i32

# 0x80000000 and 0xFFFFFFFF as i32 bit patterns.
_SIGN_BIT = -(1 << 31)
_ALL_ONES = -1
# The compaction packs two per-chunk counters into one i32 so a single scan
# carries both. Each counter is bounded by block_size (<= 1024), so 16 bits is
# ample. The running totals across chunks are kept as separate i32 loop-carried
# values, which is what keeps this packing safe: only the within-chunk counts
# ever share a word.
_PACK_SHIFT = 16
_PACK_MASK = (1 << _PACK_SHIFT) - 1


def emit_sortable_key(b: IRBuilder, score: Value) -> Value:
    """Map an f32 score to an order-preserving key, returned as i32 bits.

    IEEE-754 f32 is sign-magnitude, so one conditional flip fixes both halves:
    a negative has every bit inverted, which reverses its magnitude order and
    sinks it below every positive, and a non-negative has only its sign bit set,
    lifting it above every negative. The result compares with ``cmp_ult``, and
    its bit fields extract with ``lshr`` for the radix digits.

    Negative zero is normalised to positive zero first. The two compare equal as
    floats but have different bit patterns, so without this ``+0.0`` would
    outrank ``-0.0`` and the kernel would break a tie differently from the host
    oracle, which compares numerically. The normalisation is done on the integer
    bits rather than by adding ``0.0``, because a float add is the kind of thing
    a fast-math flag is entitled to fold away.
    """
    raw = b.bitcast(score, I32)
    is_neg_zero = b.cmp_eq(raw, b.const_i32(_SIGN_BIT))
    bits = b.select(is_neg_zero, b.const_i32(0), raw)
    # Sign bit set reads as a negative i32, so a signed compare against zero is
    # the sign test.
    is_neg = b.cmp_lt(bits, b.const_i32(0))
    flip = b.select(is_neg, b.const_i32(_ALL_ONES), b.const_i32(_SIGN_BIT))
    return b.xor(bits, flip)


def _emit_row_key(
    b: IRBuilder,
    scores: Value,
    row_base: Value,
    pos: Value,
    n_valid: Value,
) -> Value:
    """Load one score from this query's row and return its sortable key.

    ``pos`` is clamped into the valid range so a tail lane never reads past the
    row. Callers predicate on the real in-range test separately, so the clamped
    lane's key is computed and then discarded.

    Both ends are clamped. The upper clamp alone computes ``n_valid - 1``, which
    is -1 for a row with no candidates, and the load is unconditional *within*
    the loop body. Today both callers' loops run zero times at ``n_valid == 0``,
    so no such load is actually issued and the lower clamp costs an ``smax`` to
    close a hole nothing currently falls into. It stays because the guarantee
    this helper's contract makes is about the address it forms, not about how
    its callers happen to be bounded, and a row with no candidates is reachable
    from a causal base before the start of the sequence.
    """
    c_zero = b.const_i32(0)
    safe = b.smax(c_zero, b.smin(pos, b.sub(n_valid, b.const_i32(1))))
    score = b.global_load_f32(scores, b.add(row_base, safe))
    return emit_sortable_key(b, score)


def emit_radix_select(
    b: IRBuilder,
    *,
    scores: Value,
    row_base: Value,
    n_valid: Value,
    k_eff: Value,
    tid: Value,
    lds_hist: Value,
    lds_misc: Value,
    block_size: int,
    num_bins: int,
    bits_per_pass: int,
    key_bits: int,
) -> Tuple[Value, Value]:
    """Find the exact k-th largest key by repeated histogramming.

    Returns ``(threshold, tie_budget)``: every key strictly greater than
    ``threshold`` is selected, and ``tie_budget`` of the keys exactly equal to it
    are selected too, which together come to exactly ``k_eff``.

    Each pass buckets the candidates that match the bits settled so far by the
    next ``bits_per_pass`` bits, then finds the one digit where the running count
    of larger digits crosses the number still owed. That digit joins the prefix
    and the owed count drops by everything above it. After ``key_bits /
    bits_per_pass`` passes every bit is settled, so the prefix is the threshold
    itself.

    The pass count is a compile-time constant, so the loop is unrolled here in
    Python. That matters: the DSL has no ``scf_while``, so a data-dependent
    convergence loop would have to be a fixed-trip loop with predicated bodies
    anyway, and unrolling keeps the per-pass shift and mask as literals.
    """
    c_zero = b.const_i32(0)
    c_one = b.const_i32(1)
    c_block = b.const_i32(block_size)
    c_last_bin = b.const_i32(num_bins - 1)
    n_passes = key_bits // bits_per_pass

    prefix = c_zero
    need = k_eff

    for p in range(n_passes):
        settled = bits_per_pass * p
        shift = key_bits - bits_per_pass * (p + 1)
        # Mask of the bits settled by earlier passes. Zero on the first pass, so
        # the prefix test disappears entirely there rather than comparing
        # against a constant zero.
        prefix_mask = ((1 << settled) - 1) << (key_bits - settled) if settled else 0

        lds_zero_i32(b, lds_hist, tid=tid, block_size=block_size, length=num_bins)

        # Stride the row: lane `tid` visits positions tid, tid+bs, tid+2bs, ...
        # Lanes differ by at most one iteration when n_valid is not a multiple
        # of the block, so the loop is NOT uniform. That is fine because the
        # barrier below is outside it: every lane reaches the same barrier once,
        # which is what a block barrier requires. Never put one inside this loop.
        loop = b.scf_for(tid, n_valid, c_block, iv_name="s")
        with loop as s:
            key = _emit_row_key(b, scores, row_base, s, n_valid)
            digit = b.land(b.lshr(key, b.const_i32(shift)), c_last_bin)
            # Bin by the digit's rank from the top, so a plain exclusive prefix
            # scan yields "how many candidates have a larger digit".
            rev = b.sub(c_last_bin, digit)
            if prefix_mask:
                matches = b.cmp_eq(b.land(key, b.const_i32(prefix_mask)), prefix)
                with b.scf_if(matches):
                    b.lds_atomic_add(lds_hist, [rev], c_one)
            else:
                b.lds_atomic_add(lds_hist, [rev], c_one)
        b.sync()

        # Keep this lane's own bin count before the scan consumes it in place.
        in_bins = b.cmp_lt(tid, b.const_i32(num_bins))
        own_idx = b.select(in_bins, tid, c_zero)
        own_count = b.vec_extract(b.smem_load_vN(lds_hist, own_idx, dtype=I32, n=1), 0)

        block_exclusive_scan_i32(
            b, lds_hist, tid=tid, block_size=block_size, length=num_bins
        )

        # After the scan this slot holds the number of candidates whose digit is
        # strictly larger than this slot's digit.
        above = b.vec_extract(b.smem_load_vN(lds_hist, own_idx, dtype=I32, n=1), 0)
        # Exactly one bin straddles the boundary: fewer than `need` candidates
        # rank above it, and it has enough of its own to cover the remainder.
        is_split = b.land(
            in_bins,
            b.land(b.cmp_lt(above, need), b.cmp_le(need, b.add(above, own_count))),
        )
        with b.scf_if(is_split):
            b.smem_store_vN(lds_misc, [c_zero], b.sub(c_last_bin, tid), 1)
            b.smem_store_vN(lds_misc, [c_one], b.sub(need, above), 1)
        b.sync()

        split_digit = b.vec_extract(b.smem_load_vN(lds_misc, c_zero, dtype=I32, n=1), 0)
        need = b.vec_extract(b.smem_load_vN(lds_misc, c_one, dtype=I32, n=1), 0)
        prefix = b.lor(prefix, b.shl(split_digit, b.const_i32(shift)))
        # Strictly redundant today, and kept on purpose. The next pass's first
        # LDS write is lds_zero_i32 over lds_hist, a different buffer from the
        # lds_misc read above, and its trailing sync already separates the next
        # lds_misc write. So this could go -- but removing it (and its twin in
        # the compaction) measured no change at all, which is the evidence that
        # this kernel is not barrier-bound. At zero cost it is worth keeping as
        # the guard for the next person who adds an LDS write to this loop.
        b.sync()

    return prefix, need


def emit_compaction(
    b: IRBuilder,
    *,
    scores: Value,
    topk_idx: Value,
    row_base: Value,
    out_base: Value,
    n_valid: Value,
    threshold: Value,
    tie_budget: Value,
    tid: Value,
    lds_scan: Value,
    lds_misc: Value,
    block_size: int,
) -> None:
    """Write the selected positions out in ascending position order.

    The row is walked front to back in chunks of ``block_size``. Within a chunk a
    single exclusive scan carries two counters at once, how many strictly-greater
    keys and how many equal keys precede each lane, and the running totals ride
    across chunks as loop-carried values.

    The output slot falls straight out of those two ranks::

        slot = greater_rank + min(equal_rank, tie_budget)

    because the selected keys before a given position are every greater key plus
    however many of the equal keys the budget admitted, and the equal keys are
    admitted in position order. So a lane computes its own destination with no
    second scan and no atomic counter, the output lands sorted ascending, and the
    tie at the threshold resolves toward the lower position.
    """
    c_zero = b.const_i32(0)
    c_one = b.const_i32(1)
    c_block = b.const_i32(block_size)
    c_pack_shift = b.const_i32(_PACK_SHIFT)
    c_pack_mask = b.const_i32(_PACK_MASK)
    c_last_lane = b.const_i32(block_size - 1)

    chunk_loop = b.scf_for_iter(
        c_zero,
        n_valid,
        c_block,
        [("base_gt", c_zero), ("base_eq", c_zero)],
        iv_name="chunk",
    )
    with chunk_loop as (chunk, carried):
        base_gt, base_eq = carried
        pos = b.add(chunk, tid)
        in_range = b.cmp_lt(pos, n_valid)
        key = _emit_row_key(b, scores, row_base, pos, n_valid)

        greater = b.land(in_range, b.cmp_ult(threshold, key))
        equal = b.land(in_range, b.cmp_eq(key, threshold))
        packed = b.lor(
            b.select(greater, c_one, c_zero),
            b.shl(b.select(equal, c_one, c_zero), c_pack_shift),
        )
        # Every slot is written, including the tail lanes past n_valid, whose
        # packed value is zero. That keeps the scan a full-width block scan and
        # keeps the last lane's total valid.
        b.smem_store_vN(lds_scan, [tid], packed, 1)
        b.sync()
        block_exclusive_scan_i32(
            b, lds_scan, tid=tid, block_size=block_size, length=block_size
        )
        scanned = b.vec_extract(b.smem_load_vN(lds_scan, tid, dtype=I32, n=1), 0)

        gt_rank = b.add(base_gt, b.land(scanned, c_pack_mask))
        eq_rank = b.add(base_eq, b.lshr(scanned, c_pack_shift))

        selected = b.lor(greater, b.land(equal, b.cmp_lt(eq_rank, tie_budget)))
        slot = b.add(gt_rank, b.smin(eq_rank, tie_budget))
        with b.scf_if(selected):
            b.global_store(topk_idx, b.add(out_base, slot), pos)

        # The chunk totals are the last lane's exclusive rank plus its own
        # contribution. Hand them to the whole block through LDS so the next
        # iteration starts from the right base.
        is_last = b.cmp_eq(tid, c_last_lane)
        with b.scf_if(is_last):
            b.smem_store_vN(lds_misc, [c_zero], b.add(scanned, packed), 1)
        b.sync()
        totals = b.vec_extract(b.smem_load_vN(lds_misc, c_zero, dtype=I32, n=1), 0)
        # The twin of the radix loop's closing barrier: redundant (the next
        # chunk writes lds_scan first, behind its own sync) and kept for the
        # same reason, having measured as free.
        b.sync()
        b.scf_yield(
            b.add(base_gt, b.land(totals, c_pack_mask)),
            b.add(base_eq, b.lshr(totals, c_pack_shift)),
        )


def emit_tail_fill(
    b: IRBuilder,
    *,
    topk_idx: Value,
    out_base: Value,
    k: Value,
    k_eff: Value,
    tid: Value,
    block_size: int,
    sentinel: int,
) -> None:
    """Fill the output slots past ``k_eff`` with the sentinel.

    A row under the causal bound can have fewer than k candidates, so the tensor
    stays a fixed [., k] shape and the unused tail is marked. Only slots at or
    past ``k_eff`` are touched, so this never races the compaction's writes even
    though both target the same row.
    """
    c_block = b.const_i32(block_size)
    c_sentinel = b.const_i32(sentinel)
    loop = b.scf_for(tid, k, c_block, iv_name="slot")
    with loop as slot:
        with b.scf_if(b.cmp_ge(slot, k_eff)):
            b.global_store(topk_idx, b.add(out_base, slot), c_sentinel)


__all__ = [
    "emit_compaction",
    "emit_radix_select",
    "emit_sortable_key",
    "emit_tail_fill",
]
