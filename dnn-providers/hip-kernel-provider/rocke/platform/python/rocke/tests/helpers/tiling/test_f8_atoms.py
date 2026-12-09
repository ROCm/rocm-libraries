# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""F8 (attention-forward) atoms, step 2: `AccLayout.for_atom` and the padded `LdsTile`. CPU only.

The reference for the 32 x 32 accumulator layout is the control formula of the dense attention
kernels (`_mfma_32x32_c_row/col`): row `(i // 4) * 8 + (lane // 32) * 4 + i % 4`, column `lane % 32`.
"""

from __future__ import annotations

import pytest

from rocke.core.ir import F16, F32
from rocke.tiling.epilogue import AccLayout
from rocke.tiling.lds_conflict import NumBuilder
from rocke.tiling.lds_tile import make_lds_tile
from rocke.tiling.mma_atom import MmaAtom
from rocke.tiling.swizzle import XorSwizzle


def _row32(lane: int, i: int) -> int:
    return (i // 4) * 8 + (lane // 32) * 4 + i % 4


ATOMS_32 = [("gfx942", (32, 32, 8)), ("gfx950", (32, 32, 16))]


@pytest.mark.parametrize("target,shape", ATOMS_32)
def test_acc_layout_32x32_matches_the_control_formula(target, shape):
    acc = AccLayout.for_atom(MmaAtom(target, F16, F16, F32, shape, (32, 32)), 2, 4)
    assert (acc.m_sub, acc.n_sub, acc.atom, acc.per_lane) == (2, 4, 32, 4)
    assert (acc.regs, acc.groups, acc.group_stride) == (16, 4, 8)
    for lane in range(64):
        for i in range(16):
            assert acc.coords_int(lane, i) == (_row32(lane, i), lane % 32)


@pytest.mark.parametrize("target,shape", ATOMS_32)
def test_acc_layout_coords_ir_equals_host(target, shape):
    acc = AccLayout.for_atom(MmaAtom(target, F16, F16, F32, shape, (32, 32)))
    b = NumBuilder(0)
    for lane in range(64):
        parts = acc.lane_parts(b, lane)
        for i in range(16):
            r, c = acc.coords(b, parts, i)
            assert (int(r), int(c)) == acc.coords_int(lane, i)


def test_acc_layout_for_a_wide_warp_uses_one_atom():
    wide = MmaAtom("gfx950", F16, F16, F32, (32, 32, 16), (64, 128))
    acc = AccLayout.for_atom(wide, 2, 4)
    assert acc.coords_int(37, 5) == (_row32(37, 5), 5)


def test_acc_layout_16x16_matches_lane_coords():
    acc = AccLayout.for_atom(MmaAtom("gfx950", F16, F16, F32, (16, 16, 32), (16, 16)))
    assert (acc.atom, acc.per_lane, acc.regs, acc.groups, acc.group_stride) == (
        16,
        4,
        4,
        1,
        0,
    )
    b = NumBuilder(0)
    for lane in range(64):
        n, g = AccLayout(1, 1).lane_coords(b, lane)
        for i in range(4):
            assert acc.coords_int(lane, i) == (int(g) * 4 + i, int(n))


def test_acc_layout_without_encoding_refuses_coords():
    with pytest.raises(ValueError, match="for_atom"):
        AccLayout(1, 1).coords_int(0, 0)


def test_lds_tile_pad():
    t = make_lds_tile(64, 128, F16, pad=8)
    assert (t.rows, t.cols, t.pitch) == (64, 128, 136)
    assert t.element(3, 2) == 3 * 136 + 2 * 8
    assert t.row_offset(32) == 32 * 136
    b = NumBuilder(0)
    for xor_on in ("chunk", "element"):
        assert int(t.index(b, 5, 7, xor_on=xor_on)) == 5 * 136 + 7 * 8


def test_lds_tile_unpadded_is_unchanged():
    sw = XorSwizzle(128, 1, 0)
    t = make_lds_tile(32, 64, F16, sw)
    assert t.pitch == t.cols == 64
    b = NumBuilder(0)
    for row in range(32):
        for chunk in range(8):
            assert int(t.index(b, row, chunk)) == t.element(row, chunk)


def test_lds_tile_pad_refuses_a_swizzle():
    with pytest.raises(ValueError, match="identity swizzle"):
        make_lds_tile(64, 128, F16, XorSwizzle(256, 0, 0), pad=8)
