# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""`rocke.tiling.swizzle`: XOR swizzles as a value, a graph, and a conflict-free search. CPU only."""

from __future__ import annotations

import pytest

from rocke.analysis.lds.predict import (
    LdsPredictionError,
)  # noqa: F401  (the predictor is importable)
from rocke.core.ir import F16
from rocke.tiling.lds_conflict import NumBuilder
from rocke.tiling.tensor_transforms import graph_bijective
from rocke.tiling.swizzle import (
    XorSwizzle,
    conflict_free_swizzles,
    conflict_groups,
    derive_swizzle,
)

# (target, row bytes) -> (shift, left) that the GEMM kernels use, and what it is in the kernel.
KERNEL_SWIZZLES = {
    ("gfx942", 64): (1, 0),  # tiling_gemm_gfx942 K32: chunk ^ ((row >> 1) & 3)
    ("gfx942", 128): (0, 0),  # tiling_gemm_gfx942 K64: chunk ^ (row & 7)
    ("gfx950", 64): (
        2,
        1,
    ),  # tiling_gemm_general, 64-byte rows: block ^ (((row >> 2) & 1) * 2)
    ("gfx950", 128): (0, 0),  # tiling_gemm_general, 128-byte rows: chunk ^ (row % 8)
}


@pytest.mark.parametrize("key", sorted(KERNEL_SWIZZLES))
def test_the_kernel_swizzle_is_conflict_free_and_in_the_derived_set(key):
    target, row_bytes = key
    shift, left = KERNEL_SWIZZLES[key]
    kernel = XorSwizzle(row_bytes, shift, left)

    assert conflict_groups(target, kernel) == (0, 0)
    assert (shift, left) in [
        (s.shift, s.left) for s in conflict_free_swizzles(target, row_bytes)
    ]


@pytest.mark.parametrize(
    "key, formula",
    [
        (("gfx942", 64), "((r >> 1) & 3)"),
        (("gfx942", 128), "(r & 7)"),
        (("gfx950", 64), "(((r >> 2) << 1) & 3)"),
        (("gfx950", 128), "(r & 7)"),
    ],
)
def test_the_formula_text_matches_the_kernel_comment(key, formula):
    assert XorSwizzle(key[1], *KERNEL_SWIZZLES[key]).formula() == formula


def test_a_swizzle_the_lessons_file_calls_bad_is_refused_by_the_model():
    """gfx950 64-byte rows: `block ^ ((row >> 2) & 3)` gives 2-way conflicts (lessons, AICK-3463)."""
    bad = XorSwizzle(64, shift=2, left=0)

    reads, writes = conflict_groups("gfx950", bad)

    assert reads > 0 and writes == 0
    assert (2, 0) not in [
        (s.shift, s.left) for s in conflict_free_swizzles("gfx950", 64)
    ]


def test_no_swizzle_conflicts_on_both_targets():
    for target, row_bytes in KERNEL_SWIZZLES:
        identity = XorSwizzle(
            row_bytes, shift=0, left=XorSwizzle(row_bytes, 0).chunks.bit_length() - 1
        )
        assert identity.values == 1
        assert conflict_groups(target, identity)[0] > 0, (target, row_bytes)


def test_the_conflict_free_set_has_several_members_so_the_choice_is_a_tuning_decision():
    for key in KERNEL_SWIZZLES:
        options = conflict_free_swizzles(*key)
        assert len(options) >= 2, key


@pytest.mark.parametrize(
    "key, expected",
    [
        (("gfx942", 64), (0, 0)),
        (("gfx942", 128), (0, 0)),
        (("gfx950", 64), (1, 0)),
        (("gfx950", 128), (0, 0)),
    ],
)
def test_derive_takes_the_most_spread_member_then_the_smaller_shift(key, expected):
    chosen = derive_swizzle(*key)

    assert (chosen.shift, chosen.left) == expected
    assert chosen.values == max(s.values for s in conflict_free_swizzles(*key))


def test_derive_raises_when_the_target_has_no_profile():
    with pytest.raises(ValueError, match="unsupported LDS target"):
        derive_swizzle("gfx90000", 128)


@pytest.mark.parametrize("key", sorted(KERNEL_SWIZZLES))
def test_the_graph_equals_the_formula_and_is_a_bijection(key):
    sw = XorSwizzle(key[1], *KERNEL_SWIZZLES[key])
    rows = 256
    graph = sw.graph(rows)

    for row in range(rows):
        for chunk in range(sw.chunks):
            assert graph.evaluate((row, chunk)) == (row, sw.physical_chunk(row, chunk))
    images = {graph.evaluate((r, c)) for r in range(rows) for c in range(sw.chunks)}
    assert len(images) == rows * sw.chunks
    # The build-time analysis proves the same (F12: forward propagation and the xor rule).
    assert graph_bijective(graph, ((0, rows), (0, sw.chunks)))


def test_the_graph_of_the_identity_swizzle_has_no_steps():
    sw = XorSwizzle(128, shift=0, left=3)

    assert sw.graph(64).nodes == ()
    assert sw.graph(64).evaluate((5, 6)) == (5, 6)


def test_the_graph_refuses_rows_that_do_not_fill_a_period():
    with pytest.raises(ValueError, match="not a multiple of the period"):
        XorSwizzle(128, 0).graph(12)


@pytest.mark.parametrize("key", sorted(KERNEL_SWIZZLES))
@pytest.mark.parametrize("elem_bytes", [2, 1])
def test_the_verb_callable_moves_whole_chunks_exactly_as_the_formula(key, elem_bytes):
    sw = XorSwizzle(key[1], *KERNEL_SWIZZLES[key])
    fn = sw.lds_swizzle(elem_bytes)
    chunk_elems = 16 // elem_bytes
    row_elems = sw.row_bytes // elem_bytes
    b = NumBuilder(0)

    for row in range(64):
        seen = set()
        for k in range(row_elems):
            out = fn(b, [row, k])
            assert out[0] == row
            chunk, inside = divmod(k, chunk_elems)
            assert out[1] == sw.physical_chunk(row, chunk) * chunk_elems + inside
            seen.add(out[1])
        assert seen == set(range(row_elems))  # a bijection within the row
    assert fn.vw_elems == chunk_elems


def test_the_verb_callable_leaves_leading_positions_alone():
    fn = XorSwizzle(128, 0).lds_swizzle(2)

    assert fn(NumBuilder(0), [3, 9, 17]) == [3, 9, 17 ^ ((9 & 7) << 3)]


def test_construction_errors():
    with pytest.raises(ValueError, match="power-of-two number"):
        XorSwizzle(48, 0)
    with pytest.raises(ValueError, match="left must be in"):
        XorSwizzle(64, 0, left=3)
    with pytest.raises(ValueError, match="does not divide"):
        XorSwizzle(128, 0).lds_swizzle(3)
