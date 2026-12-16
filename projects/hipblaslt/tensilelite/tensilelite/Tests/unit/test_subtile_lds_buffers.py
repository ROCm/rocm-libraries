# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The subtile LDS buffer advance emitters: the two-buffer toggle and the three-buffer rotation."""

import re

import pytest

from rocisa.code import Module

from tensilelite.Components.Subtile.SubtileLdsBuffers import (
    advanceReadBuffer, advanceReadOffset, advanceWriteBase, advanceWriteBuffer, initReadBuffer,
    initReadSwapMask, initWriteBuffer, initWriteSwapMask, readPhaseName, rotatesLdsBuffers, rotationSgprNames,
    swapMaskName, writePhaseName,
)
from rocisa.container import sgpr

_STRIDE = 4096


def asm(item):
    """The instruction lines, with the spacing and the carry-out operand of an architecture-less rocisa dropped."""
    return [re.sub(" +", " ", line).replace("vcc_lo, ", "") for line in str(item).splitlines() if line]


def test_the_swap_mask_is_named_after_the_operand():
    assert [swapMaskName(tc) for tc in ("A", "MXSB")] == ["SwapA", "SwapMXSB"]


def test_a_kernel_without_a_buffer_count_is_refused():
    with pytest.raises(KeyError, match="NumLdsBlk"):
        rotatesLdsBuffers({})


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


def test_only_three_buffers_rotate():
    assert [rotatesLdsBuffers({"NumLdsBlk": n}) for n in (1, 2, 3)] == [False, False, True]


@pytest.mark.parametrize("emit", [
    lambda kernel: advanceWriteBase(kernel, "LocalWriteBaseAddrA", "SwapA"),
    lambda kernel: advanceReadOffset(kernel, 5, 6),
    lambda kernel: initWriteSwapMask(kernel, Module(), "SwapA", "LocalWriteBaseAddrA", 4096),
    lambda kernel: initReadSwapMask(kernel, Module(), 6, 5, sgpr(3)),
], ids=["advance-write", "advance-read", "init-write-mask", "init-read-mask"])
def test_three_buffers_cannot_be_toggled(emit):
    with pytest.raises(AssertionError, match="use the buffer rotation"):
        emit({"NumLdsBlk": 3})


@pytest.mark.parametrize("emit", [
    lambda kernel: advanceWriteBuffer(kernel, "A", _STRIDE),
    lambda kernel: advanceReadBuffer(kernel, "A", [5], [6], _STRIDE),
    lambda kernel: initWriteBuffer(kernel, Module(), "A", "LocalWriteBaseAddrA", _STRIDE),
    lambda kernel: initReadBuffer(kernel, Module(), "A", [5], [6], _STRIDE),
], ids=["advance-write", "advance-read", "init-write", "init-read"])
def test_more_than_three_buffers_is_refused(emit):
    with pytest.raises(AssertionError, match="only up to 3 are supported"):
        emit({"NumLdsBlk": 4})


@pytest.mark.parametrize("emit,expected", [
    (lambda kernel: advanceWriteBuffer(kernel, "A", _STRIDE),
     "s_xor_b32 s[sgprLocalWriteBaseAddrA], s[sgprLocalWriteBaseAddrA], s[sgprSwapA]"),
    (lambda kernel: advanceReadBuffer(kernel, "A", [5], [6], _STRIDE), "v_xor_b32 v5, v5, v6"),
], ids=["write", "read"])
def test_two_buffers_advance_by_the_toggle(emit, expected):
    assert asm(emit({"NumLdsBlk": 2})) == [expected]


def test_the_two_buffer_init_builds_the_swap_masks_and_the_three_buffer_init_clears_the_phases():
    toggled, rotated = Module(), Module()
    initWriteBuffer({"NumLdsBlk": 2}, toggled, "A", "LocalWriteBaseAddrA", _STRIDE)
    initReadBuffer({"NumLdsBlk": 2}, toggled, "A", [5], [6], sgpr(3))
    initWriteBuffer({"NumLdsBlk": 3}, rotated, "A", "LocalWriteBaseAddrA", _STRIDE)
    initReadBuffer({"NumLdsBlk": 3}, rotated, "A", [5], [6], sgpr(3))
    assert len(asm(toggled)) == 4 and "xor" in asm(toggled)[1]
    assert asm(rotated) == ["s_mov_b32 s[sgprLdsWritePhaseA], 0 // A: write buffer 0",
                            "v_mov_b32 v6, v5 // A: read offset in buffer 0",
                            "s_mov_b32 s[sgprLdsReadPhaseA], 0 // A: read buffer 0"]


def test_a_read_init_can_seed_each_swap_register_with_the_buffer_stride():
    module = Module()
    initReadBuffer({"NumLdsBlk": 2}, module, "A", [5], [6], _STRIDE, seedComment="stride")
    mov, add, xor = asm(module)
    assert mov.startswith("v_mov_b32 v6, 0x1000") and add.startswith("v_add_u32 v6, v5, v6")


def test_the_write_base_rotates_by_leaving_its_buffer_and_entering_the_next():
    assert asm(advanceWriteBuffer({"NumLdsBlk": 3}, "MXSA", _STRIDE)) == [
        "s_sub_u32 s[sgprLocalWriteBaseAddrMXSA], s[sgprLocalWriteBaseAddrMXSA], s[sgprLdsWritePhaseMXSA] // leave the current buffer",
        "s_add_u32 s[sgprLdsWritePhaseMXSA], s[sgprLdsWritePhaseMXSA], 4096 // next buffer offset",
        "s_cmp_eq_u32 s[sgprLdsWritePhaseMXSA], 12288 // past the last buffer?",
        "s_cselect_b32 s[sgprLdsWritePhaseMXSA], 0, s[sgprLdsWritePhaseMXSA] // wrap to the first buffer",
        "s_add_u32 s[sgprLocalWriteBaseAddrMXSA], s[sgprLocalWriteBaseAddrMXSA], s[sgprLdsWritePhaseMXSA] // enter the next buffer",
    ]


def test_the_read_offsets_are_the_first_buffer_plus_the_read_phase():
    assert asm(advanceReadBuffer({"NumLdsBlk": 3}, "B", [7, 9], [8, 10], _STRIDE)) == [
        "s_add_u32 s[sgprLdsReadPhaseB], s[sgprLdsReadPhaseB], 4096 // next buffer offset",
        "s_cmp_eq_u32 s[sgprLdsReadPhaseB], 12288 // past the last buffer?",
        "s_cselect_b32 s[sgprLdsReadPhaseB], 0, s[sgprLdsReadPhaseB] // wrap to the first buffer",
        "v_add_u32 v7, s[sgprLdsReadPhaseB], v8 // first buffer plus the read phase",
        "v_add_u32 v9, s[sgprLdsReadPhaseB], v10 // first buffer plus the read phase",
    ]


def _simulate(emitted, state):
    """Run the scalar instructions of a rotation, and its VGPR adds, on a register dict (v7 for VGPR 7); returns the dict."""
    scc = 0
    mask = 0xFFFFFFFF

    def value(op):
        text = str(op).strip()
        if text.startswith("s[sgpr"):
            return state[text[len("s[sgpr"):-1]]
        if text.startswith("v"):
            return state[text]
        return int(text, 0) & mask

    for line in asm(emitted):
        opcode, _, rest = line.split(" //")[0].partition(" ")
        args = [a.strip() for a in rest.split(",")]
        if opcode == "s_cmp_eq_u32":
            scc = int(value(args[0]) == value(args[1]))
            continue
        dst = args[0] if args[0].startswith("v") else args[0][len("s[sgpr"):-1]
        if opcode == "v_add_u32":
            state[dst] = (value(args[1]) + value(args[2])) & mask
        elif opcode == "s_cselect_b32":
            state[dst] = value(args[1]) if scc else value(args[2])
        elif opcode in ("s_add_u32", "s_sub_u32"):
            a, b = value(args[1]), value(args[2])
            state[dst] = (a + b if opcode == "s_add_u32" else a - b) & mask
            scc = 0
    return state


def test_the_write_base_visits_the_three_buffers_in_turn_and_comes_back():
    kernel = {"NumLdsBlk": 3}
    state = {"LocalWriteBaseAddrA": 640, "LdsWritePhaseA": 0}
    bases = []
    for _ in range(6):
        _simulate(advanceWriteBuffer(kernel, "A", _STRIDE), state)
        bases.append(state["LocalWriteBaseAddrA"])
    assert bases == [640 + _STRIDE, 640 + 2 * _STRIDE, 640, 640 + _STRIDE, 640 + 2 * _STRIDE, 640]


def test_the_read_offset_visits_the_three_buffers_in_turn_and_comes_back():
    kernel = {"NumLdsBlk": 3}
    state = {"LdsReadPhaseA": 0, "v8": 640, "v7": 640}
    seen = []
    for _ in range(6):
        _simulate(advanceReadBuffer(kernel, "A", [7], [8], _STRIDE), state)
        seen.append(state["v7"])
    assert seen == [640 + _STRIDE, 640 + 2 * _STRIDE, 640] * 2


def test_the_rotation_registers_are_named_per_operand():
    assert writePhaseName("MXSA") == "LdsWritePhaseMXSA"
    assert readPhaseName("MXSA") == "LdsReadPhaseMXSA"
    assert rotationSgprNames(["A", "B"]) == [
        "LdsWritePhaseA", "LdsReadPhaseA", "LdsWritePhaseB", "LdsReadPhaseB"]
