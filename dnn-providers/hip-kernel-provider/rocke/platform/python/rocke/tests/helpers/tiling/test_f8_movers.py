# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""F8 (attention-forward) atoms, step 4: `RowXor`, `AsyncLdsRowCopy`, `RegTransposeTileCopy`,
`KLoop.tiles`, `CausalMask.last_tile`, `HeadTileMap`. CPU only.

`Lane` is a scalar numeric builder for one thread. The mover tests run every thread of the CTA and
check that each tile element lands once, at the place the gfx942 attention kernel reads it.
"""

from __future__ import annotations

import pytest

from rocke.core.ir import F16, F32
from rocke.tiling.copy import AsyncLdsRowCopy, RegTransposeTileCopy
from rocke.tiling.epilogue import AccLayout
from rocke.tiling.grid import HeadTileMap
from rocke.tiling.lds_tile import RowXor, make_lds_tile
from rocke.tiling.mma_atom import MmaAtom
from rocke.tiling.pipeline import KLoop
from rocke.tiling.predicate import CausalMask
from rocke.tiling.swizzle import XorSwizzle


class Lane:
    """One thread: IR values are Python ints. Memory ops are recorded."""

    def __init__(self, gmem=None):
        self.gmem = gmem  # {element offset: 16-bit value}
        self.dma = []  # (lds byte address, global byte offset, dwords)
        self.stores = []  # (indices, values)

    def const_i32(self, v):
        return int(v)

    def add(self, a, b):
        return a + b

    def sub(self, a, b):
        return a - b

    def mul(self, a, b):
        return a * b

    def div(self, a, b):
        return a // b

    def mod(self, a, b):
        return a % b

    def land(self, a, b):
        return a & b

    def shl(self, a, b):
        return a << b

    def xor(self, a, b):
        return a ^ b

    def zext(self, v, _t):
        return v

    def smem_ptr_add(self, base, off):
        return base + off

    def cmp_lt(self, a, b):
        return a < b

    def select(self, c, a, b):
        return a if c else b

    def block_id_x(self):
        return self.ids[0]

    def block_id_y(self):
        return self.ids[1]

    def block_id_z(self):
        return self.ids[2]

    def async_buffer_load_lds_addr(self, rsrc, lds, voff, soff, dwords):
        self.dma.append((lds, voff + soff, dwords))

    def buffer_load_vN(self, rsrc, voff, soff, dtype, n):
        e = (voff + soff) // 2
        return [self.gmem[e + i] for i in range(n)]

    def bitcast(self, v, _t):
        return v

    def perm_b32(self, a, b, sel):
        """`v_perm_b32`: selector bytes 0..3 pick bytes of `b`, 4..7 bytes of `a`. A value here is a
        pair of 16-bit halves, and the selectors move whole halves."""
        halves = {0x0100: b[0], 0x0302: b[1], 0x0504: a[0], 0x0706: a[1]}
        return [halves[sel & 0xFFFF], halves[sel >> 16]]

    def smem_store_vN(self, buf, idx, value, n):
        self.stores.append((tuple(idx), list(value)))


# -- RowXor -----------------------------------------------------------------------------------------
def test_row_xor_emit_equals_apply():
    rx = RowXor(15, 2)
    b = Lane()
    for row in range(128):
        for col in range(64):
            assert rx.emit(b, row, col) == rx.apply(row, col) == col ^ ((row & 15) << 2)


def test_row_xor_tile_checks():
    with pytest.raises(ValueError, match="2\\^n - 1"):
        RowXor(5, 2)
    with pytest.raises(ValueError, match="power-of-two"):
        make_lds_tile(128, 64, F16, row_xor=RowXor(31, 2))
    with pytest.raises(ValueError, match="power-of-two"):
        make_lds_tile(128, 64, F16, pad=8, row_xor=RowXor(15, 2))
    with pytest.raises(ValueError, match="identity swizzle"):
        make_lds_tile(128, 64, F16, XorSwizzle(128, 0, 0), row_xor=RowXor(15, 2))
    t = make_lds_tile(128, 64, F16, row_xor=RowXor(15, 2))
    assert t.column(Lane(), 5, 8) == 8 ^ (5 << 2)
    # block_n 32: the control pads the row to 64 and keeps mask 15 (the bound is the pitch).
    make_lds_tile(128, 32, F16, pad=32, row_xor=RowXor(15, 2))
    with pytest.raises(ValueError, match="row_xor"):
        t.row_offset(1)
    with pytest.raises(ValueError, match="row_xor"):
        t.element(0, 0)


# -- AsyncLdsRowCopy --------------------------------------------------------------------------------
def test_async_lds_row_copy_covers_the_padded_k_tile():
    """gfx942 K tile: 64 keys x 128 dims, pitch 136, 8 waves. Global row stride 2048 elements (16
    heads x 128). Each (key, dim) lands once at LDS `key * 136 + dim`."""
    tile = make_lds_tile(64, 128, F16, pad=8)
    mover = AsyncLdsRowCopy(tile, waves=8, target="gfx942")
    assert (mover.rows_per_wave, mover.slot_bytes) == (8, 64 * 136 * 2)
    stride, base, key0 = 2048, 3 * 128, 5 * 64
    seen = {}
    for wave in range(8):
        for lane in range(64):
            b = Lane()
            mover.emit(b, None, 1000, wave, lane, key0, base, lambda: stride, 0)
            for lds, goff, dwords in b.dma:
                assert dwords == 1
                # The op writes lane l's 4 bytes at lds + 4 l.
                dst = lds + 4 * lane - 1000
                g = goff // 2 - base
                key, dim = divmod(g, stride)
                assert dst not in seen
                seen[dst] = (key - key0, dim)
    assert len(seen) == 64 * 64
    for dst, (key, dim) in seen.items():
        assert dst == (key * 136 + dim) * 2


def test_async_lds_row_copy_slot_offset():
    tile = make_lds_tile(64, 128, F16, pad=8)
    mover = AsyncLdsRowCopy(tile, waves=8, target="gfx942")
    b = Lane()
    mover.emit(b, None, 0, 1, 0, 0, 0, 2048, 0, mover.slot_bytes)
    assert [lds for lds, _g, _d in b.dma] == [
        mover.slot_bytes + (8 + r) * 136 * 2 for r in range(8)
    ]


def test_async_lds_row_copy_refuses_a_wrong_row():
    with pytest.raises(ValueError, match="64 lanes x 4 bytes"):
        AsyncLdsRowCopy(make_lds_tile(64, 64, F16), waves=8, target="gfx942")


# -- RegTransposeTileCopy ---------------------------------------------------------------------------
def test_reg_transpose_copy_writes_v_transposed():
    """gfx942 V tile: 64 tokens x 128 dims to `[dim, token]` with `col ^ ((dim & 15) << 2)`. The PV
    read of the kernel (`ds_read_b64` at dim `d`, tokens `k .. k + 3`) finds `V[k + j, d]`.
    """
    tile = make_lds_tile(128, 64, F16, row_xor=RowXor(15, 2))
    mover = RegTransposeTileCopy(tile, threads=512, target="gfx942")
    assert mover.items == 4
    stride, base, key0 = 2048, 128, 64
    gmem = {}
    for t in range(64):
        for d in range(128):
            gmem[base + (key0 + t) * stride + d] = (t, d)
    lds = {}
    for tid in range(512):
        b = Lane(gmem)
        mover.store(b, "V", mover.load(b, None, tid, key0, base, stride, 0))
        for (slot, row, col), vals in b.stores:
            assert slot == 0
            for i, v in enumerate(vals):
                assert (row, col + i) not in lds
                lds[(row, col + i)] = v
    assert len(lds) == 64 * 128
    for d in range(128):
        for k in range(0, 64, 4):
            col = k ^ ((d & 15) << 2)  # the kernel's read column
            assert [lds[(d, col + j)] for j in range(4)] == [
                (k + j, d) for j in range(4)
            ]


def test_reg_transpose_copy_refuses_a_partial_item():
    tile = make_lds_tile(128, 64, F16, row_xor=RowXor(15, 2))
    with pytest.raises(ValueError, match="multiple of"):
        RegTransposeTileCopy(tile, threads=384, target="gfx942")


# -- KLoop.tiles, CausalMask.last_tile --------------------------------------------------------------
def test_kloop_tiles_keeps_the_last_barrier():
    calls = []

    class Rec(Lane):
        def scf_for_iter(self, lo, hi, step, args, iv_name, elide_trailing_barrier):
            calls.append((lo, hi, step, iv_name, elide_trailing_barrier))

    KLoop.tiles(Rec(), 0, 7, [("m", 0)])
    KLoop.tiles(Rec(), 2, 9, [], iv_name="kb", keep_last_barrier=False)
    assert calls == [(0, 7, 1, "kt", False), (2, 9, 1, "kb", True)]


def test_causal_last_tile():
    acc = AccLayout.for_atom(MmaAtom("gfx942", F16, F16, F32, (32, 32, 8), (32, 32)))
    mask = CausalMask(acc, 64)
    b = Lane()
    # BM 256, BN 64: query block q ends at KV tile 4 q + 4, clamped to the tile count.
    assert [mask.last_tile(b, q, 256, 14) for q in range(5)] == [4, 8, 12, 14, 14]
    with pytest.raises(ValueError, match="whole KV tiles"):
        mask.last_tile(b, 0, 96, 14)


# -- HeadTileMap ------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "order,reverse",
    [("qb_minor", False), ("bt_hkv_minor", False), ("bt_hkv_minor", True)],
)
def test_head_tile_map_is_a_bijection(order, reverse):
    m = HeadTileMap(order, blocks=4, heads_q=8, heads_kv=2, batch=3, reverse=reverse)
    gx, gy, gz = m.grid()
    items = set()
    for x in range(gx):
        for y in range(gy):
            for z in range(gz):
                b = Lane()
                b.ids = (x, y, z)
                got = m.emit(b)
                assert got == m.item_of(x, y, z)
                items.add(got)
    assert items == {(q, h, n) for q in range(4) for h in range(8) for n in range(3)}


def test_head_tile_map_bt_hkv_minor_is_the_control_decode():
    """Control (`NonpersistBtHkvMinor`): head `(y % Hkv) * gqa + y // Hkv`, block `nqb - 1 - z`,
    batch `x`."""
    m = HeadTileMap(
        "bt_hkv_minor", blocks=16, heads_q=16, heads_kv=16, batch=1, reverse=True
    )
    assert m.item_of(0, 5, 3) == (12, 5, 0)
    g = HeadTileMap("bt_hkv_minor", blocks=4, heads_q=8, heads_kv=2, batch=1)
    assert [g.item_of(0, y, 0)[1] for y in range(8)] == [0, 4, 1, 5, 2, 6, 3, 7]
