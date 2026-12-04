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
