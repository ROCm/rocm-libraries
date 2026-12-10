# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Coordinate graphs of the address atoms (AICK-3607, F12 steps 3 and 4).

Step 3: `LdsTile.graph`, `MmaOperandReader.graph`, `BlockMap.graph`, `HeadTileMap.graph`. The graph is
the specification: on every coordinate, the index the atom emits (evaluated with `NumBuilder`) equals
`graph.evaluate`. The build-time analyses then prove the property the old enumeration tests checked
(a tile layout is injective, a tile order is a permutation).

Step 4: a writer and a reader of one `LdsTile` agree: each logical chunk `(row, chunk)` sits at the
same LDS element for both.
"""

from __future__ import annotations

import itertools

import pytest

from rocke.core.ir import F16
from rocke.tiling.copy import (
    OUT_OF_BOUNDS_OFFSET,
    AsyncLdsTileCopy,
    MmaOperandReader,
    RegStagedTileCopy,
)
from rocke.tiling.device import DeviceProfile
from rocke.tiling.grid import BlockMap, HeadTileMap
from rocke.tiling.lds_conflict import NumBuilder
from rocke.tiling.lds_tile import RowXor, make_lds_tile
from rocke.tiling.swizzle import XorSwizzle
from rocke.tiling.tensor_transforms import graph_bijective, graph_injective


class Num(NumBuilder):
    """`NumBuilder` with block ids and the mover ops."""

    def __init__(self, thread=0, block=(0, 0, 0)):
        super().__init__(thread)
        self._block = block

    def block_id_x(self):
        return self._block[0]

    def block_id_y(self):
        return self._block[1]

    def block_id_z(self):
        return self._block[2]

    def cmp_lt(self, a, b):
        return int(a) < int(b)

    def select(self, cond, a, b):
        return a if cond else b

    def readfirstlane(self, v):
        return v


def _box(graph):
    return itertools.product(*(range(n) for n in graph.inputs.values()))


def _ranges(graph):
    return tuple((0, n) for n in graph.inputs.values())


# -- step 3: LdsTile --------------------------------------------------------------------------------

CHUNK_TILES = [
    make_lds_tile(64, 32, F16, XorSwizzle(64, 1, 0)),  # gfx942 K32
    make_lds_tile(64, 64, F16, XorSwizzle(128, 0, 0)),  # gfx942 K64
    make_lds_tile(64, 32, F16, XorSwizzle(64, 2, 1)),  # gfx950 64-byte rows
    make_lds_tile(64, 128, F16, XorSwizzle(256, 0, 0, limit=8)),  # gfx942 K128
    make_lds_tile(32, 128, F16, pad=8),  # attention K tile (row pad)
]


@pytest.mark.parametrize("tile", CHUNK_TILES, ids=lambda t: str(t.swizzle))
def test_the_chunk_tile_graph_is_the_emitted_index(tile):
    graph = tile.graph()
    for row, chunk in _box(graph):
        (elem,) = graph.evaluate((row, chunk))
        assert elem == tile.element(row, chunk)
        if (
            tile.pitch == tile.cols
        ):  # `index` runs on the unpadded tiles of the GEMM kernels
            for form in ("chunk", "element"):
                assert tile.index(Num(), row, chunk, form) == elem
    assert graph_injective(graph, _ranges(graph))


def test_the_row_xor_tile_graph_is_the_emitted_column():
    tile = make_lds_tile(128, 64, F16, row_xor=RowXor(15, 2))  # gfx942 attention V tile
    graph = tile.graph()
    for row, col in _box(graph):
        (elem,) = graph.evaluate((row, col))
        assert elem == row * tile.pitch + tile.column(Num(), row, col)
    assert graph_injective(graph, _ranges(graph))
    assert graph_bijective(graph, _ranges(graph), codomain=(128 * 64,))


def test_a_row_xor_graph_needs_a_power_of_two_column_count():
    tile = make_lds_tile(
        32, 32, F16, pad=32, row_xor=RowXor(15, 2)
    )  # 15 << 2 >= 32 columns
    with pytest.raises(ValueError, match="power-of-two column count"):
        tile.graph()


# -- step 3: MmaOperandReader -----------------------------------------------------------------------


@pytest.mark.parametrize("tile", CHUNK_TILES[:4], ids=lambda t: str(t.swizzle))
def test_the_reader_graph_is_the_lane_offsets(tile):
    reader = MmaOperandReader(tile)
    graph = reader.graph()
    for lane in range(reader.wave):
        offsets = reader.lane_offsets(Num(), lane)
        for part in range(reader.parts):
            assert graph.evaluate((lane, part)) == (offsets[part],)
    assert graph_injective(graph, _ranges(graph))


def test_the_reader_graph_refuses_a_row_permutation():
    reader = MmaOperandReader(CHUNK_TILES[1], row_perm=lambda b, r: r)
    with pytest.raises(ValueError, match="row_perm"):
        reader.graph()


# -- step 3: BlockMap, HeadTileMap ------------------------------------------------------------------

BLOCK_MAPS = [
    BlockMap(8, 6, 4, DeviceProfile(304, 8)),  # 48 tiles, XCD remap
    BlockMap(8, 5, 2, DeviceProfile(304, 8)),  # 40 tiles, XCD remap
    BlockMap(6, 7, 3, DeviceProfile(304, 8)),  # 42 tiles: no remap
    BlockMap(4, 4, 0, DeviceProfile(304, 8)),  # launch order
]


@pytest.mark.parametrize("bm", BLOCK_MAPS, ids=str)
def test_the_block_map_graph_is_the_emitted_order(bm):
    graph = bm.graph()
    for by, bx in _box(graph):
        out = graph.evaluate((by, bx))
        assert out == bm.tile_of(bx, by)
        assert out == bm.emit(Num(block=(bx, by, 0)))
    assert graph_bijective(graph, _ranges(graph))


def test_the_block_map_graph_needs_whole_groups():
    with pytest.raises(ValueError, match="not whole groups"):
        BlockMap(7, 4, 2, DeviceProfile(304, 8)).graph()


HEAD_MAPS = [
    HeadTileMap("qb_minor", 4, 8, 2, 3),
    HeadTileMap("bt_hkv_minor", 4, 8, 2, 3),
    HeadTileMap("bt_hkv_minor", 2, 16, 4, 2),
]


@pytest.mark.parametrize("hm", HEAD_MAPS, ids=str)
def test_the_head_map_graph_is_the_emitted_decode(hm):
    graph = hm.graph()
    for x, y, z in _box(graph):
        out = graph.evaluate((x, y, z))
        assert out == hm.item_of(x, y, z)
        assert out == hm.emit(Num(block=(x, y, z)))
    assert graph_bijective(graph, _ranges(graph))


def test_the_head_map_graph_refuses_reverse():
    with pytest.raises(ValueError, match="negative coefficient"):
        HeadTileMap("bt_hkv_minor", 4, 8, 2, 3, reverse=True).graph()


# -- step 4: writer and reader of one tile ----------------------------------------------------------
#
# Each side gives a map: logical `(row, chunk)` of the tile -> element index in LDS. The pair check
# asserts the two maps are equal: the same chunks, and each logical chunk at the same place. A set
# comparison alone would pass a reader with another swizzle (both sets cover the tile).


def _reader_map(reader):
    out = {}
    for block in range(reader.tile.rows // reader.atom_rows):
        shift = reader.tile.row_offset(block * reader.atom_rows)
        for lane in range(reader.wave):
            offsets = reader.lane_offsets(Num(), lane)
            row = block * reader.atom_rows + lane % reader.atom_rows
            for part, off in enumerate(offsets):
                chunk = lane // reader.atom_rows + reader.groups * part
                assert (row, chunk) not in out
                out[(row, chunk)] = off + shift
    return out


def _reg_staged_map(mover, threads, K):
    out = {}
    for tid in range(threads):
        b = Num(tid)
        bound = mover.bind(b, mover.lane_coords(b, tid), "rsrc", 0, "lds")
        for p in bound.passes:
            if p.voffset == OUT_OF_BOUNDS_OFFSET:
                continue
            row, byte = divmod(p.voffset, K * 2)
            assert (row, byte // 16) not in out
            out[(row, byte // 16)] = p.index
    return out


def _async_map(mover, K_bytes):
    out = {}
    for wave in range(mover.dma_waves):
        for lane in range(64):
            b = Num()
            bound = mover.bind(b, mover.lane_coords(b, lane), "rsrc", 0, wave, 0)
            for voff, lds_const in bound.plan:
                row, byte = divmod(voff, K_bytes)
                assert (row, byte // 16) not in out
                out[(row, byte // 16)] = (lds_const + 16 * lane) // 2  # f16 elements
    return out


@pytest.mark.parametrize("tile", CHUNK_TILES[:4], ids=lambda t: str(t.swizzle))
def test_the_register_mover_and_the_reader_agree(tile):
    K = 4096
    written = _reg_staged_map(RegStagedTileCopy(tile, K, 256, "gfx942"), 256, K)
    assert written == _reader_map(MmaOperandReader(tile))
    assert len(written) == tile.rows * tile.swizzle.chunks


@pytest.mark.parametrize("rows,dma_waves", [(64, 2), (128, 2), (256, 4)])
def test_the_dma_mover_and_the_reader_agree(rows, dma_waves):
    tile = make_lds_tile(rows, 64, F16, XorSwizzle(128, 0, 0))
    written = _async_map(
        AsyncLdsTileCopy(tile, 4096, dma_waves, "gfx950", stages=2), 4096
    )
    assert written == _reader_map(MmaOperandReader(tile))


def test_the_pair_check_finds_a_reader_with_another_swizzle():
    """Negative control: the writer swizzles, the reader does not. The chunk sets are equal; the
    maps are not."""
    K = 4096
    tile = make_lds_tile(64, 64, F16, XorSwizzle(128, 0, 0))
    written = _reg_staged_map(RegStagedTileCopy(tile, K, 256, "gfx942"), 256, K)
    read = _reader_map(MmaOperandReader(make_lds_tile(64, 64, F16)))
    assert set(written.values()) == set(read.values())
    assert written != read
