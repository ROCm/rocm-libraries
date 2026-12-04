# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""WP8 atoms: the MN-major operand path (`L2RT`, `AsyncLdsKRowCopy`, `MmaOperandTrReader`,
`k_swap23`) and `BiasActivation`. CPU only: a numeric builder and a model of `ds_read_b64_tr_b16`
(measured on gfx950, see `L2RT`)."""

from __future__ import annotations

import math

import pytest

from rocke.core.ir import F16
from rocke.tiling.copy import (
    L2RT,
    AsyncLdsKRowCopy,
    MmaOperandTrReader,
    _k_swap23_int,
    k_swap23,
)
from rocke.tiling.epilogue import AccLayout, BiasActivation, PermlaneWideStore
from rocke.tiling.lds_conflict import NumBuilder
from rocke.tiling.lds_tile import make_lds_tile
from rocke.tiling.swizzle import XorSwizzle


class Num(NumBuilder):
    def readfirstlane(self, v):
        return v

    def sub(self, a, b):
        return int(a) - int(b)

    def smem_ptr_add(self, base, off):
        return base + off

    def sext(self, v, t):
        return v


def test_l2rt_needs_the_transpose_read():
    assert L2RT().supported("gfx950")
    assert not L2RT().supported("gfx942")
    with pytest.raises(ValueError):
        L2RT(16)


@pytest.mark.parametrize("row", range(64))
def test_k_swap23_is_an_involution(row):
    b = Num(0)
    assert k_swap23(b, row) == _k_swap23_int(row)
    assert _k_swap23_int(_k_swap23_int(row)) == row
    assert _k_swap23_int(row) & ~12 == row & ~12


def _slot(mn, swap):
    sw = XorSwizzle(2 * mn, 0, 1, limit=16 if swap else 8)
    return make_lds_tile(64, mn, F16, sw)


CASES = [(256, True, 8), (256, True, 4), (128, True, 4), (64, False, 4)]


def _lds_image(mn, swap, waves, MG=1024):
    """Run the mover's lane plan: LDS element -> (global K row, global column)."""
    tile = _slot(mn, swap)
    mover = AsyncLdsKRowCopy(tile, MG * 2, waves, "gfx950", 2, k_swap=swap)
    image = {}
    for wave in range(waves):
        for lane in range(64):
            b = Num(0)
            bound = mover.bind(b, mover.lane_coords(b, lane), "r", 0, wave, 0)
            for voff, lds_const in bound.plan:
                byte = lds_const + 16 * lane
                g_row, g_byte = divmod(voff, MG * 2)
                for e in range(8):
                    image[byte // 2 + e] = (g_row, g_byte // 2 + e)
    return tile, mover, image


@pytest.mark.parametrize("mn,swap,waves", CASES)
def test_krow_copy_fills_the_slot_in_the_swizzled_order(mn, swap, waves):
    tile, mover, image = _lds_image(mn, swap, waves)
    assert len(image) == tile.rows * tile.cols  # every element once
    for elem, (g_row, g_col) in image.items():
        L, col = divmod(elem, tile.cols)
        assert g_row == (_k_swap23_int(L) if swap else L)
        logical = g_col // tile.chunk_elems
        assert tile.physical_chunk(L, logical) * tile.chunk_elems + g_col % 8 == col


def _tr_read(image, addrs):
    """The measured semantics: in each 16-lane group, destination lane 4q + r gets element r of
    the 4 elements at the address of source lane 4j + q, for j = 0..3."""
    out = []
    for lane in range(64):
        g, i = divmod(lane, 16)
        q, r = divmod(i, 4)
        out.append([image[addrs[16 * g + 4 * j + q] + r] for j in range(4)])
    return out


@pytest.mark.parametrize("mn,swap,waves", CASES)
@pytest.mark.parametrize("perm", [False, True])
def test_tr_reader_gives_the_k_major_operand(mn, swap, waves, perm):
    """Lane `16 g + i` of block `blk` gets M `16 blk + i` (or the permuted row) and K `8 g .. +7`
    of K group `kk`, the order of the K-major reader."""
    tile, mover, image = _lds_image(mn, swap, waves)
    row_perm = PermlaneWideStore.row_permutation if perm else None
    reader = MmaOperandTrReader(tile, row_perm=row_perm, k_swap=swap)
    blocks = mn // 16
    lane_offs = [reader.lane_offsets(Num(0), lane, 0, blocks) for lane in range(64)]
    for blk in range(blocks):
        for kk in range(2):
            vals = []
            for h in range(2):
                addrs = [
                    lane_offs[l][blk] + tile.row_offset(32 * kk + reader.h_rows * h)
                    for l in range(64)
                ]
                vals.append(_tr_read(image, addrs))
            for lane in range(64):
                g, i = divmod(lane, 16)
                row = PermlaneWideStore.row_permutation(Num(0), i) if perm else i
                got = vals[0][lane] + vals[1][lane]
                want = [(32 * kk + 8 * g + p, 16 * blk + row) for p in range(8)]
                assert got == want, (blk, kk, lane)


def test_tr_reader_checks_the_target():
    MmaOperandTrReader(_slot(256, True), k_swap=True, target="gfx950")
    with pytest.raises(ValueError, match="transpose"):
        MmaOperandTrReader(_slot(256, True), k_swap=True, target="gfx942")


def test_tr_reader_checks_the_swizzle_period():
    with pytest.raises(ValueError, match="period"):
        MmaOperandTrReader(_slot(256, True), k_swap=False)  # period 8 > 4 rows


class F(NumBuilder):
    def const_f32(self, v):
        return float(v)

    def fmax(self, a, b):
        return max(a, b)

    def fmul(self, a, b):
        return a * b

    def fma(self, a, b, c):
        return a * b + c

    def tanh(self, a):
        return math.tanh(a)


@pytest.mark.parametrize("x", [-3.0, -0.5, 0.0, 0.7, 2.5])
def test_bias_activation_functions(x):
    acc = AccLayout(1, 1)
    relu = BiasActivation(acc, 64, F16, "relu")
    gelu = BiasActivation(acc, 64, F16, "gelu")
    assert relu._activate(F(0), x) == max(x, 0.0)
    ref = 0.5 * x * (1 + math.tanh(0.7978845608028654 * (x + 0.044715 * x**3)))
    assert abs(gelu._activate(F(0), x) - ref) < 1e-12
    with pytest.raises(ValueError):
        BiasActivation(acc, 64, F16, "swish")
