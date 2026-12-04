# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""`rocke.tiling.lds_tile`: an LDS tile that carries its swizzle. CPU only."""

from __future__ import annotations

import pytest

from rocke.core.ir import F16, FP8E4M3
from rocke.tiling.lds_conflict import NumBuilder
from rocke.tiling.lds_tile import LdsTile, make_lds_tile
from rocke.tiling.swizzle import XorSwizzle

SWIZZLES = [
    XorSwizzle(128, 0, 0),  # gfx942 K64: r & 7
    XorSwizzle(256, 0, 0, limit=8),  # gfx942 K128: r & 7 on 16 chunks
    XorSwizzle(64, 1, 0),  # gfx942 K32: (r >> 1) & 3
    XorSwizzle(64, 2, 1),  # gfx950 64-byte rows
    XorSwizzle(128, 0, 3),  # identity
]


@pytest.mark.parametrize("sw", SWIZZLES, ids=lambda s: s.formula() + f"/{s.row_bytes}")
def test_index_matches_the_host_value(sw):
    tile = make_lds_tile(64, sw.row_bytes // 2, F16, sw)
    b = NumBuilder(0)
    for row in range(64):
        for chunk in range(sw.chunks):
            assert tile.index(b, row, chunk) == tile.element(row, chunk)
            assert tile.index(b, row, chunk, "element") == tile.element(row, chunk)


@pytest.mark.parametrize("dtype", [F16, FP8E4M3], ids=["f16", "fp8"])
@pytest.mark.parametrize("sw", SWIZZLES, ids=lambda s: s.formula() + f"/{s.row_bytes}")
def test_both_index_forms_match_the_host_value(sw, dtype):
    from rocke.core.ir import type_bytes

    tile = make_lds_tile(64, sw.row_bytes // type_bytes(dtype), dtype, sw)
    b = NumBuilder(0)
    for row in range(64):
        for chunk in range(sw.chunks):
            for form in ("chunk", "element"):
                assert tile.index(b, row, chunk, form) == tile.element(row, chunk)


def test_index_form_is_checked():
    tile = make_lds_tile(64, 64, F16, XorSwizzle(128, 0, 0))
    with pytest.raises(ValueError, match="xor_on"):
        tile.index(NumBuilder(0), 0, 0, "row")


@pytest.mark.parametrize("sw", SWIZZLES, ids=lambda s: s.formula() + f"/{s.row_bytes}")
def test_the_tile_is_a_bijection(sw):
    tile = make_lds_tile(64, sw.row_bytes // 2, F16, sw)
    seen = {
        tile.element(r, c) + e
        for r in range(64)
        for c in range(sw.chunks)
        for e in range(tile.chunk_elems)
    }
    assert len(seen) == 64 * tile.cols


def test_limit_changes_the_value_range():
    full, capped = XorSwizzle(256, 0, 0), XorSwizzle(256, 0, 0, limit=8)
    assert [full.xor_value(r) for r in (8, 9)] == [8, 9]
    assert [capped.xor_value(r) for r in (8, 9)] == [0, 1]
    assert capped.values == 8 and capped.formula() == "(r & 7)"


def test_limit_is_checked():
    for bad in (3, 1, 32):
        with pytest.raises(ValueError, match="limit"):
            XorSwizzle(256, 0, 0, limit=bad)


def test_limit_graph_and_callable_agree_with_the_value():
    sw = XorSwizzle(256, 0, 0, limit=8)
    fn = sw.lds_swizzle(2)
    b = NumBuilder(0)
    for row in range(16):
        for k in range(0, 128, 8):
            assert fn(b, [row, k])[-1] == sw.physical_chunk(row, k // 8) * 8


@pytest.mark.parametrize(
    "sw",
    [
        XorSwizzle(256, 0, 0, limit=8),
        XorSwizzle(256, 1, 1, limit=8),
        XorSwizzle(256, 0, 3, limit=8),
    ],
    ids=lambda s: f"s{s.shift}_l{s.left}_limit{s.limit}",
)
def test_limit_graph_agrees_with_the_value(sw):
    rows = 64
    graph = sw.graph(rows)
    for row in range(rows):
        for chunk in range(sw.chunks):
            assert graph.evaluate((row, chunk)) == (row, sw.physical_chunk(row, chunk))


def test_limit_is_in_the_callable_name():
    assert sw_name(XorSwizzle(256, 0, 0)) != sw_name(XorSwizzle(256, 0, 0, limit=8))


def sw_name(sw):
    return sw.lds_swizzle(2).__name__


def test_row_offset_is_constant_only_for_whole_periods():
    tile = make_lds_tile(64, 64, F16, XorSwizzle(128, 0, 0))
    assert tile.period_rows == 8
    assert tile.row_offset(16) == 16 * 64
    with pytest.raises(ValueError, match="period"):
        tile.row_offset(4)
    shifted = make_lds_tile(64, 32, F16, XorSwizzle(64, 1, 0))
    assert shifted.period_rows == 8
    assert (
        make_lds_tile(8, 64, F16).period_rows == 1
    )  # identity: every offset is constant


def test_row_offset_keeps_the_swizzle_for_every_row():
    sw = XorSwizzle(64, 2, 1)
    tile = make_lds_tile(64, 32, F16, sw)
    delta = tile.period_rows * 2
    for row in range(16):
        assert tile.element(row + delta, 1) == tile.element(row, 1) + tile.row_offset(
            delta
        )


def test_the_swizzle_must_match_the_row_size():
    with pytest.raises(ValueError, match="row"):
        make_lds_tile(8, 64, F16, XorSwizzle(256, 0, 0))


def test_a_byte_type_gets_16_element_chunks():
    tile = make_lds_tile(16, 128, FP8E4M3, XorSwizzle(128, 0, 0))
    assert tile.chunk_elems == 16
    assert tile.element(3, 1) == 3 * 128 + (1 ^ 3) * 16
