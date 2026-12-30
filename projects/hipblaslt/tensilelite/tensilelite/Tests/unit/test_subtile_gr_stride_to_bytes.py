# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tests for the element-to-byte scaling of the subtile global-read offsets.

A byte offset is the element offset times 2^(bits/8) for 8-bit and wider elements, so one left shift
(or none for 8 bits) is exact. Shifting left by log2(bits) and right by 3 would clear the top
log2(bits)-3 bits of a product that is already a valid 32-bit byte offset.
"""

from types import SimpleNamespace

import pytest

from rocisa.code import Module
from rocisa.instruction import VLShiftLeftB32, VLShiftRightB32, VMovB32
from tensilelite.Components.Subtile import SubtileGREmit as GR
from tensilelite.Components.Subtile.Kernel import AB_GEOMETRY_MAP, TileInfo, abB4Tlu1Name
from tensilelite.Components.Subtile.SubtileGREmit import (
    _grComputeOffset,
    _grComputeOffset_legacy,
    _grStrideProductToBytes,
)

from test_subtile_tlu1_emit import _COL_SCATTER_STACK, _XOR_STACK, _kernel, _Writer

pytestmark = pytest.mark.unit

MASK32 = 0xFFFFFFFF


class _Pool:
    def checkOut(self, n, tag=None):
        return 10

    def checkIn(self, v):
        pass


def _run(module, regs):
    """Executes the shift and move instructions of a module on 32-bit registers."""
    for inst in module.flatitems():
        dst, srcs = inst.dst.regIdx, inst.srcs
        if isinstance(inst, VMovB32):
            regs[dst] = regs[srcs[0].regIdx]
            continue
        amount, value = int(srcs[0], 16), regs[srcs[1].regIdx]
        if isinstance(inst, VLShiftLeftB32):
            regs[dst] = (value << amount) & MASK32
            continue
        assert isinstance(inst, VLShiftRightB32), "unexpected instruction %s" % type(inst)
        regs[dst] = value >> amount
    return regs


def _kinds(module):
    return [type(i) for i in module.flatitems()]


def test_8_bit_elements_in_place_emit_nothing():
    module = Module()
    _grStrideProductToBytes(module, 5, 8, "A")
    assert not module.items()


def test_4_bit_elements_keep_the_shift_pair():
    module = Module()
    _grStrideProductToBytes(module, 5, 4, "A", 6)
    assert _kinds(module) == [VLShiftLeftB32, VLShiftRightB32]


@pytest.mark.parametrize("bpeBits", [8, 16, 32])
@pytest.mark.parametrize("dst", [None, 6])
def test_byte_offset_is_exact_up_to_32_bits(bpeBits, dst):
    """Products whose byte offset is >= 2^29 (and up to 2^32) used to lose their top bits."""
    bpe = bpeBits // 8
    for elems in (1, 12345, (1 << 32) // bpe - 1, (1 << 29) // bpe, (1 << 29) // bpe + 7):
        module = Module()
        _grStrideProductToBytes(module, 5, bpeBits, "A", dst)
        regs = _run(module, {5: elems})
        assert regs[5 if dst is None else dst] == elems * bpe, (bpeBits, elems)


def _tile(bpe):
    return SimpleNamespace(
        tc="A",
        bpe=bpe,
        loadWidthGR=16,
        isPreShuffled=False,
        globalMMATileGrid=(1, 1),
        mmaTileShape=(16, 128),
        subtileShape=(1, 1),
    )


@pytest.mark.parametrize("computeOffset", [_grComputeOffset, _grComputeOffset_legacy])
@pytest.mark.parametrize("bpe,expected", [(2, 0), (1, 0), (0.5, 1)])
def test_offset_emits_a_right_shift_only_below_8_bits(computeOffset, bpe, expected):
    module = Module()
    writer = SimpleNamespace(vgprPool=_Pool())
    computeOffset(module, writer, _tile(bpe), 1, 2, 3)
    assert _kinds(module).count(VLShiftRightB32) == expected


# The TLU=1 emitters are only reachable for fp4 operands; the element width is forced here so
# they stay correct for 8-bit and 16-bit data too.
def _tluEmit(stack, bpe):
    kernel = _kernel()
    writer = _Writer()
    ti = TileInfo(AB_GEOMETRY_MAP[abB4Tlu1Name(stack)], "A", writer, kernel)
    GR._allocGROffsetRegisters(ti.gr.config.tag, ti.gr, ti, writer, kernel)
    ti.bpe = bpe
    return GR._graTileAssignment_tlu(writer, kernel, ti)


@pytest.mark.parametrize("stack", [_XOR_STACK, _COL_SCATTER_STACK])
@pytest.mark.parametrize("bpe,expectedRightShifts", [(2, 0), (1, 0), (0.5, "loads")])
def test_tlu_offset_scales_to_bytes_without_the_shift_pair(stack, bpe, expectedRightShifts):
    """The right shift by 3 that pairs with a left shift by log2(bits) must stay sub-byte only."""
    module = _tluEmit(stack, bpe)
    rights = [i for i in module.flatitems() if isinstance(i, VLShiftRightB32)
              and i.srcs[0] == "0x3"]
    if expectedRightShifts == "loads":
        assert rights
        return
    assert not rights
