# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""`rocke.tiling.copy` and `rocke.tiling.mma_atom`: arch gates, mover addresses, operand reads, KPack.
CPU only: the IR values are evaluated with `NumBuilder`."""

from __future__ import annotations

import pytest

from rocke.core.ir import F16, F32, FP8E4M3
from rocke.tiling.copy import (
    G2L,
    G2R,
    L2R,
    OUT_OF_BOUNDS_OFFSET,
    MmaOperandReader,
    RegStagedTileCopy,
    select_g2l_mover,
)
from rocke.tiling.kpack import KPermutation
from rocke.tiling.lds_conflict import NumBuilder
from rocke.tiling.lds_tile import make_lds_tile
from rocke.tiling.mma_atom import KPack, MmaAtom
from rocke.tiling.swizzle import XorSwizzle


class Num(NumBuilder):
    """NumBuilder with the ops the movers emit beyond index math."""

    def sub(self, a, b):
        return int(a) - int(b)

    def cmp_lt(self, a, b):
        return int(a) < int(b)

    def select(self, cond, a, b):
        return a if cond else b


def test_the_mover_follows_the_arch_facts():
    assert select_g2l_mover("gfx942") == "reg_staged"
    assert select_g2l_mover("gfx950") == "async_lds"
    assert not G2L(16).supported("gfx942")
    assert "4 bytes" in G2L(16).supported("gfx942").reason
    assert G2L(4).supported("gfx942")
    assert G2R(16).supported("gfx942")


def test_copy_widths_are_checked():
    with pytest.raises(ValueError, match="width"):
        L2R(12)


@pytest.mark.parametrize(
    "rows,cols,threads",
    [(256, 64, 512), (224, 64, 512), (112, 128, 256), (64, 64, 256)],
)
def test_reg_staged_copy_covers_the_tile_once(rows, cols, threads):
    tile = make_lds_tile(rows, cols, F16, XorSwizzle(cols * 2, 0, 0, limit=8))
    K = 4096
    mover = RegStagedTileCopy(tile, K, threads, "gfx942")
    written, idle = {}, 0
    for tid in range(threads):
        b = Num(tid)
        bound = mover.bind(b, mover.lane_coords(b, tid), "rsrc", 0, "lds")
        for p in bound.passes:
            if p.voffset == OUT_OF_BOUNDS_OFFSET:
                idle += 1
                # scratch rows after the tile, inside the scratch space
                assert rows * cols <= p.index < mover.lds_elems
                continue
            row, chunk = divmod(p.voffset, K * 2)
            chunk //= 16
            assert p.index == tile.element(row, chunk)
            written[(row, chunk)] = p.index
    assert len(written) == rows * tile.swizzle.chunks
    assert len(set(written.values())) == len(written)
    assert idle * 8 == mover.scratch_elems


def test_reg_staged_copy_refuses_a_pass_that_moves_the_swizzle():
    tile = make_lds_tile(64, 64, F16, XorSwizzle(128, 0, 0))
    with pytest.raises(ValueError, match="swizzle"):
        RegStagedTileCopy(tile, 4096, 32, "gfx942")  # 4 rows per pass, period 8


def test_operand_reader_reads_the_atom_layout():
    tile = make_lds_tile(64, 64, F16, XorSwizzle(128, 0, 0))
    reader = MmaOperandReader(tile)
    assert (reader.groups, reader.parts) == (4, 2)
    for lane in range(64):
        offs = reader.lane_offsets(Num(0), lane)
        for part, off in enumerate(offs):
            assert off == tile.element(lane % 16, lane // 16 + 4 * part)


def test_kpack_order_is_the_split_read_permutation():
    kp = KPack(16, 8)
    assert kp.ratio == 2
    assert kp.permutation(4) == KPermutation.split_read(4, 4, 2)
    with pytest.raises(ValueError):
        KPack(16, 4)


def test_mma_atom_operands():
    f16 = MmaAtom("gfx942", F16, F16, F32, (16, 16, 16), (64, 64))
    f8 = MmaAtom("gfx942", FP8E4M3, FP8E4M3, F32, (16, 16, 32), (64, 64))
    assert f16.operand_bytes == 8 and f8.operand_bytes == 8
    assert f16.acc_elems() == 4


class StoreNum(Num):
    """Num that records the LDS index of each `R2L` write."""

    def __init__(self, tid):
        super().__init__(tid)
        self.stores = []

    def smem_store_vN(self, lds, indices, value, n):
        self.stores.append(indices[0])


@pytest.mark.parametrize("rows,threads", [(256, 512), (224, 256), (64, 256)])
def test_reg_staged_copy_with_two_slots_writes_each_slot_once(rows, threads):
    """The K32 form: rows of 32 f16, swizzle `ch ^ ((r >> 1) & 3)`, two slots back to back, scratch
    rows after the second slot. The index of a write is the slot index from `store_ops`.
    """
    cols, K = 32, 4096
    tile = make_lds_tile(rows, cols, F16, XorSwizzle(64, 1))
    mover = RegStagedTileCopy(tile, K, threads, "gfx942", slots=2)
    assert mover.lds_elems == 2 * rows * cols + mover.scratch_elems
    written = {0: {}, 1: {}}
    scratch = set()
    for tid in range(threads):
        b = StoreNum(tid)
        bound = mover.bind(b, mover.lane_coords(b, tid), "rsrc", 0, "lds")
        assert bound.lane_index is None  # deferred to emit_lane_index / store_ops
        for slot in (0, 1):
            b.stores.clear()
            for run in bound.store_ops(b, ["v"] * mover.passes, slot):
                run()
            for p, idx in zip(bound.passes, b.stores):
                if p.voffset == OUT_OF_BOUNDS_OFFSET:
                    assert 2 * rows * cols <= idx < mover.lds_elems
                    scratch.add((tid, idx))
                    continue
                row, chunk = divmod(p.voffset, K * 2)
                assert idx == slot * rows * cols + tile.element(row, chunk // 16)
                written[slot][(row, chunk)] = idx
    for slot in (0, 1):
        assert len(written[slot]) == rows * tile.swizzle.chunks
        assert len(set(written[slot].values())) == len(written[slot])
    assert len({i for _, i in scratch}) * 8 == mover.scratch_elems


def test_reg_staged_copy_slot_argument_is_checked():
    tile = make_lds_tile(64, 32, F16, XorSwizzle(64, 1))
    one = RegStagedTileCopy(tile, 4096, 256, "gfx942")
    two = RegStagedTileCopy(tile, 4096, 256, "gfx942", slots=2)
    b = StoreNum(0)
    with pytest.raises(ValueError, match="slot"):
        one.bind(b, one.lane_coords(b, 0), "r", 0, "lds").store_ops(b, ["v"], 1)
    with pytest.raises(ValueError, match="slot"):
        two.bind(b, two.lane_coords(b, 0), "r", 0, "lds").store_ops(b, ["v"])
    with pytest.raises(ValueError, match="slots"):
        RegStagedTileCopy(tile, 4096, 256, "gfx942", slots=0)


def test_emit_lane_index_is_shared():
    tile = make_lds_tile(64, 32, F16, XorSwizzle(64, 1))
    mover = RegStagedTileCopy(tile, 4096, 256, "gfx942", slots=2)
    b = StoreNum(37)
    lanes = mover.lane_coords(b, 37)
    ba = mover.bind(b, lanes, "ra", 0, "lds_a")
    bb = mover.bind(b, lanes, "rb", 0, "lds_b")
    idx = ba.emit_lane_index(b, bb)
    assert ba.lane_index == bb.lane_index == idx == tile.element(37 // 4, 37 % 4)


def test_operand_reader_at_slot():
    tile = make_lds_tile(64, 32, F16, XorSwizzle(64, 1))
    reader = MmaOperandReader(tile)
    assert (reader.groups, reader.parts) == (4, 1)
    assert reader.at_slot(Num(0), 5, 1) == 5 + 64 * 32
