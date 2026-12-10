# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The subtile LDS buffer advance emitters: the two-buffer toggle, and the refusal of any larger count."""

import pytest

from rocisa.code import Module

from tensilelite.Components.Subtile.SubtileLdsBuffers import (
    advanceReadOffset, advanceWriteBase, initReadSwapMask, initWriteSwapMask,
)
from rocisa.container import sgpr


def asm(item):
    return [line for line in str(item).splitlines() if line]


def test_advancing_the_write_base_xors_it_with_the_swap_mask():
    inst = advanceWriteBase({"NumLdsBlk": 2}, "LocalWriteBaseAddrA", "SwapA", comment="next buffer")
    assert asm(inst) == ["s_xor_b32 s[sgprLocalWriteBaseAddrA], s[sgprLocalWriteBaseAddrA], s[sgprSwapA] // next buffer"]


def test_advancing_a_read_offset_xors_it_with_its_swap_register():
    assert asm(advanceReadOffset({"NumLdsBlk": 2}, 5, 6)) == ["v_xor_b32 v5, v5, v6"]


def test_the_write_swap_mask_is_the_difference_between_the_two_buffer_addresses():
    module = Module()
    initWriteSwapMask({"NumLdsBlk": 2}, module, "SwapA", "LocalWriteBaseAddrA", 4096)
    assert asm(module) == [
        "s_add_u32 s[sgprSwapA], s[sgprLocalWriteBaseAddrA], 4096",
        "s_xor_b32 s[sgprSwapA], s[sgprLocalWriteBaseAddrA], s[sgprSwapA]",
    ]


def test_the_read_swap_mask_is_the_difference_between_the_two_buffer_addresses():
    module = Module()
    initReadSwapMask({"NumLdsBlk": 2}, module, 6, 5, sgpr(3))
    add, xor = module.items()
    assert type(add).__name__ == "VAddU32" and str(add).split()[-2:] == ["v5,", "s3"]
    assert asm(xor) == ["v_xor_b32 v6, v5, v6"]


def test_a_single_buffer_kernel_is_accepted():
    assert advanceReadOffset({"NumLdsBlk": 1}, 5, 6) is not None


@pytest.mark.parametrize("emit", [
    lambda kernel: advanceWriteBase(kernel, "LocalWriteBaseAddrA", "SwapA"),
    lambda kernel: advanceReadOffset(kernel, 5, 6),
    lambda kernel: initWriteSwapMask(kernel, Module(), "SwapA", "LocalWriteBaseAddrA", 4096),
    lambda kernel: initReadSwapMask(kernel, Module(), 6, 5, sgpr(3)),
], ids=["advance-write", "advance-read", "init-write-mask", "init-read-mask"])
def test_more_than_two_buffers_is_refused(emit):
    with pytest.raises(AssertionError, match="PGR 3 not supported yet"):
        emit({"NumLdsBlk": 3})
