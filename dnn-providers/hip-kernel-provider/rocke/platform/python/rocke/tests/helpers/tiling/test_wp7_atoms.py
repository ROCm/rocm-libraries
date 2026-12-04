# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""WP7 atoms: the LDS-DMA ring mover, the ring pipeline, KPack.join, the permlane epilogue and the
reader's row permutation and offset gate. CPU only."""

from __future__ import annotations

import contextlib

import pytest

from rocke.core.ir import F16
from rocke.tiling.copy import AsyncLdsTileCopy, MmaOperandReader
from rocke.tiling.epilogue import AccLayout, PermlaneWideStore
from rocke.tiling.lds_conflict import NumBuilder
from rocke.tiling.lds_tile import make_lds_tile
from rocke.tiling.mma_atom import KPack
from rocke.tiling.pipeline import RingPipeline, RingPlacement
from rocke.tiling.swizzle import XorSwizzle


class Num(NumBuilder):
    def readfirstlane(self, v):
        return v


def f8_slot(rows):
    return make_lds_tile(rows, 64, F16, XorSwizzle(128, 0, 0))


@pytest.mark.parametrize("rows,dma_waves", [(256, 4), (128, 2), (64, 2), (256, 8)])
def test_async_copy_fills_the_slot_in_the_swizzled_layout(rows, dma_waves):
    """Every lane of every DMA wave: the LDS byte it writes holds the global chunk that the tile's
    swizzle stores there. The slot is covered once."""
    tile = f8_slot(rows)
    K_bytes = 4096
    mover = AsyncLdsTileCopy(tile, K_bytes, dma_waves, "gfx950", stages=2)
    written = {}
    for wave in range(dma_waves):
        for lane in range(64):
            b = Num(0)
            lrow, lchunk = mover.lane_coords(b, lane)
            bound = mover.bind(b, (lrow, lchunk), "rsrc", 0, wave, 0)
            for voff, lds_const in bound.plan:
                # the DMA writes lane `lane` at lds_const + 16 * lane
                lds_byte = lds_const + 16 * lane
                g_row, g_byte = divmod(voff, K_bytes)
                row, phys = divmod(lds_byte, tile.cols * 2)
                assert row == g_row
                assert phys // 16 == tile.physical_chunk(row, g_byte // 16)
                written[lds_byte] = (g_row, g_byte)
    assert len(written) == rows * tile.swizzle.chunks
    assert max(written) + 16 == mover.slot_bytes


def test_async_copy_needs_the_lds_dma_instruction():
    with pytest.raises(ValueError, match="gfx942"):
        AsyncLdsTileCopy(f8_slot(64), 4096, 2, "gfx942", stages=2)


class Rec:
    """Records the ring pipeline's sync ops and the role guards."""

    def __init__(self):
        self.log = []

    def const_i32(self, v):
        return v

    def div(self, a, b):
        return ("div", a, b)

    def mod(self, a, b):
        return ("mod", a, b)

    def add(self, a, b):
        return ("add", a, b)

    def smin(self, a, b):
        return ("smin", a, b)

    def s_waitcnt(self, *, vmcnt=-1, lgkmcnt=-1, expcnt=-1):
        self.log.append(("wait", vmcnt, lgkmcnt))

    def sync_lds_only(self):
        self.log.append("barrier")

    @contextlib.contextmanager
    def scf_if(self, cond):
        self.log.append(("if", cond))
        yield
        self.log.append("endif")


@pytest.mark.parametrize("stages,ops", [(2, 4), (3, 8), (4, 6)])
def test_ring_waits_and_order(stages, ops):
    b = Rec()
    ring = RingPipeline(b, "gfx950", stages, ops)
    ring.prologue(lambda slot: [lambda slot=slot: b.log.append(("dma", slot))])
    cur, nxt = ring.begin_trip("kiv", "step")
    left = ring.place_dma([lambda: b.log.append(("dma", "next"))])
    assert left == []  # pre: issued now
    ring.run_trip([], lambda accs: [lambda: b.log.append("mfma")], ["acc"])
    ring.drain()
    prologue = [("dma", s) for s in range(stages - 1)]
    assert b.log == prologue + [
        ("wait", (stages - 2) * ops, -1),
        "barrier",
        ("dma", "next"),
        "mfma",
        ("wait", 0, -1),
    ]


def test_ring_role_guards_the_dma_of_the_issuing_waves():
    b = Rec()
    ring = RingPipeline(b, "gfx950", 2, 4, role_test=lambda: "is_dma_wave")
    ring.prologue(lambda slot: [lambda: b.log.append("dma")])
    assert b.log == [("if", "is_dma_wave"), "dma", "endif"]


def test_ring_placement_is_checked():
    with pytest.raises(ValueError):
        RingPlacement(dma_pos="middle")
    with pytest.raises(ValueError):
        RingPlacement(dma_spread=2.0)


def test_kpack_joins_two_reads():
    class B:
        def vec_concat(self, x, y):
            return (x, y)

    kp = KPack(16, 32)
    assert kp.reads_per_operand == 2
    assert kp.join(B(), ["lo", "hi"]) == ("lo", "hi")
    with pytest.raises(ValueError):
        kp.join(B(), ["lo"])


def test_permlane_row_permutation_swaps_bits_2_and_3():
    b = NumBuilder(0)
    perm = [PermlaneWideStore.row_permutation(b, r) for r in range(16)]
    assert sorted(perm) == list(range(16))
    for r in range(16):
        expect = (r & 3) | ((r >> 3) & 1) << 2 | ((r >> 2) & 1) << 3
        assert perm[r] == expect


def test_permlane_support_comes_from_the_arch_domain_table():
    assert PermlaneWideStore.supported("gfx950")
    assert not PermlaneWideStore.supported("gfx942")
    with pytest.raises(ValueError, match="odd"):
        PermlaneWideStore(AccLayout(3, 4), 4096, F16)


def test_reader_row_permutation_and_offset_gate():
    tile = f8_slot(128)
    plain = MmaOperandReader(tile)
    perm = MmaOperandReader(tile, row_perm=PermlaneWideStore.row_permutation)
    for lane in range(64):
        p = PermlaneWideStore.row_permutation(NumBuilder(0), lane % 16)
        assert perm.lane_offsets(NumBuilder(0), lane)[0] == tile.element(p, lane // 16)
        assert plain.lane_offsets(NumBuilder(0), lane)[0] == tile.element(
            lane % 16, lane // 16
        )
    with pytest.raises(ValueError, match="ds_read"):
        plain.read(
            NumBuilder(0), "lds", 0, 0, lds_base=32768
        )  # 64 KiB: past the 16-bit field
