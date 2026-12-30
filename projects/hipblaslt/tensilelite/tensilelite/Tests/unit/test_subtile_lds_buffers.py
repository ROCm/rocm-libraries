# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The subtile LDS buffer toggle emitters."""

import re

import pytest

from rocisa.code import Module
from rocisa.container import sgpr

from tensilelite.Components.Subtile.SubtileLdsBuffers import (
    advanceReadOffset, advanceReadOffsets, advanceWriteBase, initReadSwapMask, initWriteSwapMask, swapMaskName,
)

pytestmark = pytest.mark.unit


def asm(item):
    """The instruction lines, with the spacing and the carry-out operand of an architecture-less rocisa dropped."""
    return [re.sub(" +", " ", line).replace("vcc_lo, ", "") for line in str(item).splitlines() if line]


def test_the_swap_mask_is_named_after_the_operand():
    assert [swapMaskName(tc) for tc in ("A", "MXSB")] == ["SwapA", "SwapMXSB"]


def test_advancing_the_write_base_xors_it_with_the_swap_mask():
    inst = advanceWriteBase("LocalWriteBaseAddrA", "SwapA", comment="next buffer")
    assert asm(inst) == ["s_xor_b32 s[sgprLocalWriteBaseAddrA], s[sgprLocalWriteBaseAddrA], s[sgprSwapA] // next buffer"]


def test_advancing_a_read_offset_xors_it_with_its_swap_register():
    assert asm(advanceReadOffset(5, 6)) == ["v_xor_b32 v5, v5, v6"]


def test_advancing_read_offsets_pairs_each_offset_with_its_swap_register():
    assert asm(advanceReadOffsets([5, 7], [6, 8])) == ["v_xor_b32 v5, v5, v6", "v_xor_b32 v7, v7, v8"]


def test_the_write_swap_mask_is_the_difference_between_the_two_buffer_addresses():
    module = Module()
    initWriteSwapMask(module, "SwapA", "LocalWriteBaseAddrA", 4096)
    assert asm(module) == [
        "s_add_u32 s[sgprSwapA], s[sgprLocalWriteBaseAddrA], 4096",
        "s_xor_b32 s[sgprSwapA], s[sgprLocalWriteBaseAddrA], s[sgprSwapA]",
    ]


def test_the_read_swap_mask_is_the_difference_between_the_two_buffer_addresses():
    module = Module()
    initReadSwapMask(module, 6, 5, sgpr(3))
    add, xor = module.items()
    assert type(add).__name__ == "VAddU32" and str(add).split()[-2:] == ["v5,", "s3"]
    assert asm(xor) == ["v_xor_b32 v6, v5, v6"]
