# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Standalone tests for the pure ANALYSIS layer (no matplotlib) -- the shared coalescing/vectorization backend.

Grounds the model on its own: the b128 cap, the fused-vs-scattered cache-line count, direction, and that it is
GENERIC (any distribution + any strides, never a fixed descriptor)."""

import pytest

from rocke.helpers.tiling.analysis import (
    MAX_ACCESS_BITS,
    addr_fn_from_strides,
    analyze_coalescing,
    assert_asm_backed,
    vector_transactions,
    widest_vector_units,
    widest_word_group,
)
from rocke.helpers.tiling.transforms import interleave_idx


def _native_c():
    # interleaved f32 C accumulator (CRC recipe): 64 f32/lane, rectangular 16-M x 4-N per lane
    return {
        (L, mi * 16 + nj * 4 + r): (mi + 4 * (4 * (L // 16) + r), nj + 4 * (L % 16))
        for L in range(64)
        for mi in range(4)
        for nj in range(4)
        for r in range(4)
    }


def _shuffle(fwd, perm):
    return {(L, i): fwd[(L, perm[i])] for L in range(64) for i in range(len(perm))}


def test_addr_fn_from_strides_is_generic():
    a = addr_fn_from_strides((1, 64))  # M stride-1 (M-contiguous)
    assert a(0, 0) == 0 and a(3, 0) == 3 and a(0, 1) == 64
    b = addr_fn_from_strides((64, 1))  # N stride-1 (N-contiguous)
    assert b(0, 0) == 0 and b(0, 3) == 3 and b(1, 0) == 64


def test_b128_cap_from_vector_transactions():
    # a lane holding 8 contiguous f32 (stride-1) must split into TWO b128 transactions (4 f32 each), not one
    mp = {(0, r): (r, 0) for r in range(8)}
    ts, maxt = vector_transactions(
        mp, addr_fn_from_strides((1, 64)), dtype_bits=32, space="lds"
    )
    assert maxt == 2  # 8 f32 / (b128 = 4 f32) = 2 transactions


def test_only_lds_splits_a_run_that_starts_mid_vector():
    # One lane holds 8 contiguous f16 starting one element past a 16-byte boundary. An LDS access must
    # be aligned to its width, so the run splits into narrower aligned pieces; a global access needs no
    # alignment, so it is one 16-byte access.
    lane_cells = {(0, r): (0, r + 1) for r in range(8)}
    addr_fn = addr_fn_from_strides((64, 1))
    _ts, lds_accesses = vector_transactions(
        lane_cells, addr_fn, dtype_bits=16, space="lds"
    )
    _ts, global_accesses = vector_transactions(
        lane_cells, addr_fn, dtype_bits=16, space="global"
    )
    # LDS: b16, b32, b64, b16 -- the widest access each start's alignment allows.
    assert lds_accesses == 4
    assert global_accesses == 1


def test_an_unknown_space_is_refused():
    lane_cells = {(0, 0): (0, 0)}
    with pytest.raises(
        ValueError, match="vector_transactions failed - space='shared', expected one of"
    ):
        vector_transactions(
            lane_cells, addr_fn_from_strides((64, 1)), dtype_bits=16, space="shared"
        )
    with pytest.raises(
        ValueError, match="analyze_coalescing failed - space='shared', expected one of"
    ):
        analyze_coalescing(
            lane_cells, ("M", "N"), (64, 1), 16, space="shared", line_bytes=128
        )


@pytest.mark.parametrize(
    "run_units,unit_bits,max_bits,other_strides,widest",
    [
        # The cap: at most 128 bits of bytes, halves, words and doublewords.
        (64, 8, 128, (), 16),
        (64, 16, 128, (), 8),
        (64, 32, 128, (), 4),
        (64, 64, 128, (), 2),
        # A narrower cap.
        (64, 16, 64, (), 4),
        # The widest power of two dividing the run: 12 halves take 4 at a time, 6 take 2.
        (12, 16, 128, (), 4),
        (6, 16, 128, (), 2),
        # Another stride narrows it.
        (8, 16, 128, (258,), 2),
        # Nothing wider than one unit divides the run.
        (7, 16, 128, (), 1),
        (8, 128, 128, (), 1),
    ],
)
def test_widest_vector_units(run_units, unit_bits, max_bits, other_strides, widest):
    assert (
        widest_vector_units(
            run_units, unit_bits, max_bits=max_bits, other_strides=other_strides
        )
        == widest
    )


@pytest.mark.parametrize("unit_bits,max_bits", [(0, 128), (-8, 128), (256, 128)])
def test_widest_vector_units_refuses_a_unit_outside_the_cap(unit_bits, max_bits):
    with pytest.raises(
        ValueError, match="widest_vector_units failed - .* expected 0 < unit_bits"
    ):
        widest_vector_units(8, unit_bits, max_bits=max_bits)


def test_the_default_cap_is_the_widest_access():
    # Without max_bits, one access moves at most MAX_ACCESS_BITS: 16 bytes, or 4 words of a
    # packed group.
    assert MAX_ACCESS_BITS == 128
    assert widest_vector_units(64, 8) == MAX_ACCESS_BITS // 8
    assert widest_word_group(64, 1) == MAX_ACCESS_BITS // 32


@pytest.mark.parametrize(
    "run_words,group_words,other_stride_words,widest",
    [
        # One-word groups (4-bit data): the widest power of two up to 4 words dividing everything.
        (8, 1, (), 4),
        (2, 1, (), 2),
        (4, 1, (6,), 2),
        (5, 1, (), 1),
        # Three-word groups (6-bit data): one group per access, never 4 words.
        (6, 3, (), 3),
        (3, 3, (12,), 3),
    ],
)
def test_widest_word_group(run_words, group_words, other_stride_words, widest):
    assert widest_word_group(run_words, group_words, other_stride_words) == widest


@pytest.mark.parametrize(
    "run_words,group_words,other_stride_words",
    [(4, 3, ()), (6, 3, (4,)), (10, 5, ())],
    ids=["run_not_whole_groups", "stride_not_whole_groups", "group_wider_than_the_cap"],
)
def test_widest_word_group_refuses_a_run_or_stride_of_partial_groups(
    run_words, group_words, other_stride_words
):
    with pytest.raises(ValueError) as refused:
        widest_word_group(run_words, group_words, other_stride_words)
    assert str(refused.value) == (
        f"widest_word_group failed - run_words={run_words}, group_words={group_words}, "
        f"other_stride_words={other_stride_words}, expected a run and strides of whole "
        f"{group_words}-word groups, a group at most 4 words"
    )


def test_crc_m_contig_scatters_n_contig_coalesces():
    native = _native_c()
    m = analyze_coalescing(
        _shuffle(native, interleave_idx(1, 16, 64)),
        ("M", "N"),
        (1, 64),
        32,
        direction="store",
        space="global",
        line_bytes=128,
    )
    n = analyze_coalescing(
        _shuffle(native, interleave_idx(1, 4, 64)),
        ("M", "N"),
        (64, 1),
        32,
        direction="store",
        space="global",
        line_bytes=128,
    )
    assert (
        not m.fully_coalesced and n.fully_coalesced
    )  # M-contig against grain, N-contig with grain
    assert (
        m.worst_lines == 4 * n.worst_lines
    )  # the 4x against-grain factor (lanes_N/lanes_M)
    assert m.per_instruction[0].vw_elems == 4  # b128 = 4 f32 per lane


def test_labels_and_stride1_axis_by_name():
    # dims are carried so the report names the contiguous axis -- no M/N mix-up regardless of coord order
    native = _native_c()
    m = analyze_coalescing(
        _shuffle(native, interleave_idx(1, 16, 64)),
        ("M", "N"),
        (1, 64),
        32,
        space="global",
        line_bytes=128,
    )
    n = analyze_coalescing(
        _shuffle(native, interleave_idx(1, 4, 64)),
        ("M", "N"),
        (64, 1),
        32,
        space="global",
        line_bytes=128,
    )
    assert m.stride1_axis == "M" and n.stride1_axis == "N"
    assert m.dims == ("M", "N") and m.strides == (1, 64)


def test_operand_agnostic_A_and_B():
    # NOT just C tiles: an A operand (M,K) and a B operand (N,K) analyze the same way -- generic over labels
    # a simple lane owns 4 contiguous elements on its stride-1 axis -> one b128, fully coalesced
    a_dist = {
        (lane, r): (lane, r) for lane in range(64) for r in range(4)
    }  # coord (M,K), K stride-1
    a = analyze_coalescing(
        a_dist, ("M", "K"), (4, 1), 16, direction="load", space="global", line_bytes=128
    )  # f16 A load
    assert (
        a.stride1_axis == "K" and a.per_instruction[0].vw_elems == 4
    )  # 4 f16 contiguous
    b_dist = {
        (lane, r): (lane, r) for lane in range(64) for r in range(4)
    }  # coord (N,K), K stride-1
    b = analyze_coalescing(
        b_dist, ("N", "K"), (4, 1), 16, direction="load", space="global", line_bytes=128
    )
    assert b.stride1_axis == "K"


def test_direction_is_honored():
    # a load and a store of the same layout differ in transaction time order (order_by reg vs addr)
    native = _native_c()
    dist = _shuffle(native, interleave_idx(1, 16, 64))
    store = analyze_coalescing(
        dist, ("M", "N"), (1, 64), 32, direction="store", space="global", line_bytes=128
    )
    load = analyze_coalescing(
        dist, ("M", "N"), (1, 64), 32, direction="load", space="global", line_bytes=128
    )
    assert store.direction == "store" and load.direction == "load"
    assert len(store.per_instruction) == len(
        load.per_instruction
    )  # same #instructions, possibly re-ordered


def test_reconcile_flags_ideal_vs_achieved_gap():
    # the b128-ideal width the layout SUPPORTS vs what the compiler ACTUALLY emitted -- a gap is a SUSPECTED
    # BUG (this is exactly the signal that surfaced the C-store b64/b128 defect), never silently reconciled.
    native = _native_c()
    r = analyze_coalescing(
        _shuffle(native, interleave_idx(1, 4, 64)),
        ("M", "N"),
        (64, 1),
        32,
        direction="store",
        space="global",
        line_bytes=128,
    )
    assert r.ideal_vw_elems == 4
    ok, _ = r.reconcile(4)
    assert ok  # achieved == ideal -> consistent
    bad, note = r.reconcile(2)  # b64 emitted where b128 supported
    assert not bad and "SUSPECTED BUG" in note  # under-shoot flagged, not dismissed
    over, _ = r.reconcile(8)
    assert not over  # over-shoot is suspicious too


def test_asm_gate_raises_when_asm_disagrees():
    # the compiled ASM MUST back the model; a mismatch is FATAL (a bug in the viz OR the codegen), not a warn.
    native = _native_c()
    r = analyze_coalescing(
        _shuffle(native, interleave_idx(1, 4, 64)),
        ("M", "N"),
        (64, 1),
        32,
        direction="store",
        space="global",
        line_bytes=128,
    )
    assert_asm_backed(r, 4)  # matches -> passes
    with pytest.raises(AssertionError, match="ASM does not back"):
        assert_asm_backed(r, 2)  # b64 where b128 supported -> test FAILS


def test_multiple_small_thread_tiles_fill_gaps_across_phases():
    # a lane owning SEVERAL small stride-1 patches (not one big run) -> several wave-wide instructions; each
    # phase is its own instruction and the gaps fill in across phases. The model must not merge them.
    # 4 lanes, each owns two separate 2-element stride-1 runs at disjoint N offsets (a "small tiles" fragment).
    dist = {}
    for lane in range(4):
        for r in range(2):
            dist[(lane, r)] = (lane, r)  # patch A: N in {0,1}
            dist[(lane, 2 + r)] = (
                lane,
                8 + r,
            )  # patch B: N in {8,9} -- a GAP between the two patches
    rep = analyze_coalescing(
        dist, ("M", "N"), (0, 1), 16, direction="store", space="global", line_bytes=128
    )
    assert (
        len(rep.per_instruction) == 2
    )  # two phases, one per small patch (not one merged run)
    assert all(
        i.vw_elems == 2 for i in rep.per_instruction
    )  # each patch a b32 pair, gaps preserved
