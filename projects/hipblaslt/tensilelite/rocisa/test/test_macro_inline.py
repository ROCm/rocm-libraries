################################################################################
#
# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell cop-
# ies of the Software, and to permit persons to whom the Software is furnished
# to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IM-
# PLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
# FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
# COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
# IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNE-
# CTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
################################################################################

from itertools import product

import pytest

from rocisa.asmpass import rocIsaPass, rocIsaPassOption
from rocisa.code import KernelBody, Macro, Module, TextBlock, ValueElseIf, ValueEndif, ValueIf
from rocisa.container import sgpr
from rocisa.instruction import MacroInstruction, SAddU64, SMovB32, SWaitCnt
from rocisa.macro import MacroVMagicDiv, PseudoRandomGenerator


def _run_pass(body):
    kb = KernelBody("test")
    kb.addBody(body)
    opt = rocIsaPassOption()
    opt.insertDelayAlu = False
    opt.removeDupFunc = False
    opt.removeDupAssign = False
    opt.getCycles = False
    rocIsaPass(kb, opt)
    return str(kb)


def _run_dup_assign(body):
    kb = KernelBody("test")
    kb.addBody(body)
    kb.totalSgprs = 16
    kb.totalVgprs = 8
    opt = rocIsaPassOption()
    opt.insertDelayAlu = False
    opt.removeDupFunc = False
    opt.removeDupAssign = True
    opt.getCycles = False
    rocIsaPass(kb, opt)


def test_vmagic_div_algo1():
    body = Module("body")
    body.add(MacroVMagicDiv(1))
    body.add(MacroInstruction(name="V_MAGIC_DIV", args=[1, "v2", "s3", "s4", "s5"]))
    result = _run_pass(body)
    assert ".macro" not in result
    assert "V_MAGIC_DIV" not in result
    assert "v_mul_hi_u32 v2, v2, s3" in result
    assert "v_mul_lo_u32 v1, v2, s3" in result
    assert "v_lshrrev_b64 v[1:2], s4, v[1:2]" in result


def test_vmagic_div_algo2():
    body = Module("body")
    body.add(MacroVMagicDiv(2))
    body.add(MacroInstruction(name="V_MAGIC_DIV", args=[3, "v10", "s20", "s21", "s22"]))
    result = _run_pass(body)
    assert ".macro" not in result
    assert "v_mul_hi_u32 v4, v10, s20" in result
    assert "v_mul_lo_u32 v3, v10, s22" in result
    assert "v_add_u32 v3" in result
    assert "v_lshrrev_b32 v3, s21, v3" in result


def test_prnd_generator():
    body = Module("body")
    body.add(PseudoRandomGenerator())
    body.add(MacroInstruction(name="PRND_GENERATOR", args=["v5", "v6", "v7", "v8"]))
    result = _run_pass(body)
    assert ".macro" not in result
    assert "PRND_GENERATOR" not in result
    assert "v_and_b32 v7, 0xFFFF, v6" in result
    assert "v_xor_b32 v5" in result


def test_no_macros_is_noop():
    body = Module("body")
    result = _run_pass(body)
    assert "Begin Kernel" in result


def test_macro_in_submodule():
    body = Module("body")
    sub = body.add(Module("sub"))
    sub.add(MacroVMagicDiv(1))
    sub.add(MacroInstruction(name="V_MAGIC_DIV", args=[0, "v1", "s2", "s3", "s4"]))
    result = _run_pass(body)
    assert ".macro" not in result
    assert "v_mul_hi_u32 v1, v1, s2" in result


@pytest.mark.parametrize("a,b", list(product((0, 1), repeat=2)))
@pytest.mark.parametrize("operator", ["==", "!="])
def test_macro_conjunction(a, b, operator):
    macro = Macro("CONJUNCTION", ["a", "b"])
    macro.add(ValueIf(f"\\a {operator} 1 && \\b {operator} 1"))
    macro.add(SMovB32(dst=sgpr(0), src=42))
    macro.add(ValueEndif())
    body = Module("body")
    body.add(macro)
    body.add(MacroInstruction(name="CONJUNCTION", args=[a, b]))

    result = _run_pass(body)
    expected = (a == 1 and b == 1) if operator == "==" else (a != 1 and b != 1)
    assert ("s_mov_b32 s0, 42" in result) == expected
    assert "CONJUNCTION" not in result


@pytest.mark.parametrize("a,b,c", list(product((0, 1), repeat=3)))
def test_macro_three_term_conjunction(a, b, c):
    macro = Macro("CONJUNCTION", ["a", "b", "c"])
    macro.add(ValueIf("\\a == 1 && \\b == 1 && \\c == 1"))
    macro.add(SMovB32(dst=sgpr(0), src=42))
    macro.add(ValueEndif())
    body = Module("body")
    body.add(macro)
    body.add(MacroInstruction(name="CONJUNCTION", args=[a, b, c]))

    result = _run_pass(body)
    assert ("s_mov_b32 s0, 42" in result) == bool(a and b and c)
    assert "CONJUNCTION" not in result


@pytest.mark.parametrize(
    "use_gr,use_plr,expected",
    [(1, 1, 11), (0, 1, 22), (0, 0, 33), (1, 0, None)],
)
def test_custom_schedule_loop_branch(use_gr, use_plr, expected):
    # CustomSchedule uses these conditions to select different waits for the
    # main loop, no-global-load loop, and final no-load loop. Ignoring usePLR
    # selects the no-global-load wait for the final loop and can leave LDS reads
    # outstanding when their matrix operands are consumed.
    macro = Macro("LOOP_WAIT", ["useGR=1", "usePLR=1"])
    macro.add(ValueIf("\\useGR == 1 && \\usePLR == 1"))
    macro.add(SMovB32(dst=sgpr(0), src=11))
    macro.add(ValueElseIf("\\useGR == 0 && \\usePLR == 1"))
    macro.add(SMovB32(dst=sgpr(0), src=22))
    macro.add(ValueElseIf("\\useGR == 0 && \\usePLR == 0"))
    macro.add(SMovB32(dst=sgpr(0), src=33))
    macro.add(ValueEndif())
    body = Module("body")
    body.add(macro)
    body.add(MacroInstruction(name="LOOP_WAIT", args=[use_gr, use_plr]))

    result = _run_pass(body)
    moves = [line for line in result.splitlines() if line.startswith("s_mov_b32")]
    assert moves == ([] if expected is None else [f"s_mov_b32 s0, {expected}"])
    assert "LOOP_WAIT" not in result


def test_expanded_macro_dup_remove_after_deleting_macro():
    macro = Macro("SET_S4", [])
    macro.add(SMovB32(dst=sgpr(4), src=7))
    body = Module("body")
    first = body.add(SMovB32(dst=sgpr(4), src=7))
    body.add(macro)
    body.add(MacroInstruction(name="SET_S4", args=[]))
    del macro

    _run_dup_assign(body)
    assert body.items() == [first]
    assert first.parent is body


def test_expanded_macro_dup_replace_after_deleting_macro():
    macro = Macro("SET_S4", [])
    macro.add(SMovB32(dst=sgpr(4), src=7, comment="dup move"))
    body = Module("body")
    first = body.add(SMovB32(dst=sgpr(4), src=7))
    body.add(macro)
    body.add(MacroInstruction(name="SET_S4", args=[]))
    del macro

    _run_dup_assign(body)
    items = body.items()
    assert len(items) == 2
    assert items[0] is first
    assert isinstance(items[1], TextBlock)
    assert str(items[1]).strip() == "// dup move (dup assign opt.)"
    assert all(item.parent is body for item in items)


def test_expanded_macro_dup_remove_with_live_macro():
    macro = Macro("SET_S4", [])
    macro.add(SMovB32(dst=sgpr(4), src=7))
    body = Module("body")
    first = body.add(SMovB32(dst=sgpr(4), src=7))
    body.add(macro)
    body.add(MacroInstruction(name="SET_S4", args=[]))

    _run_dup_assign(body)
    assert macro.name == "SET_S4"
    assert body.items() == [first]
    assert first.parent is body


def test_expanded_macro_dup_replace_with_live_macro():
    macro = Macro("SET_S4", [])
    macro.add(SMovB32(dst=sgpr(4), src=7, comment="dup move"))
    body = Module("body")
    first = body.add(SMovB32(dst=sgpr(4), src=7))
    body.add(macro)
    body.add(MacroInstruction(name="SET_S4", args=[]))

    _run_dup_assign(body)
    assert macro.name == "SET_S4"
    items = body.items()
    assert len(items) == 2
    assert items[0] is first
    assert isinstance(items[1], TextBlock)
    assert all(item.parent is body for item in items)


def test_expanded_nested_macro_module_dup_assign_after_deleting_macro():
    macro = Macro("SET_S4", [])
    inner = macro.add(Module("inner"))
    inner.add(SMovB32(dst=sgpr(4), src=7))
    inner.add(SMovB32(dst=sgpr(5), src=9))
    body = Module("body")
    first = body.add(SMovB32(dst=sgpr(4), src=7))
    sub = body.add(Module("sub"))
    body.add(macro)
    sub.add(MacroInstruction(name="SET_S4", args=[]))
    del inner, macro

    _run_dup_assign(body)
    assert body.items() == [first, sub]
    assert len(sub.items()) == 1
    assert str(sub.items()[0]).strip() == "s_mov_b32 s5, 9"
    assert sub.items()[0].parent is sub


def test_expanded_nested_macro_module_dup_assign_with_live_macro():
    macro = Macro("SET_S4", [])
    inner = macro.add(Module("inner"))
    inner.add(SMovB32(dst=sgpr(4), src=7))
    inner.add(SMovB32(dst=sgpr(5), src=9))
    body = Module("body")
    first = body.add(SMovB32(dst=sgpr(4), src=7))
    body.add(macro)
    body.add(MacroInstruction(name="SET_S4", args=[]))

    _run_dup_assign(body)
    assert inner.parent is macro
    assert len(inner.items()) == 2
    assert len(body.items()) == 2
    assert body.items()[0] is first
    assert str(body.items()[1]).strip() == "s_mov_b32 s5, 9"
    assert all(item.parent is body for item in body.items())


def test_lowered_composite_instructions_set_enclosing_module_parent(use_isa):
    body = Module("body")
    body.add(SAddU64(dst=sgpr(0, 2), src0=sgpr(2, 2), src1=sgpr(4, 2)))
    sub = body.add(Module("sub"))
    sub.add(SWaitCnt(vlcnt=0))

    _run_pass(body)
    body_insts = [item for item in body.items() if item is not sub]
    assert len(body_insts) == 2
    assert all(item.parent is body for item in body_insts)
    assert len(sub.items()) == 1
    assert sub.items()[0].parent is sub


def test_macro_expanding_composite_instruction_sets_enclosing_module_parent(use_isa):
    macro = Macro("ADD64", [])
    macro.add(SAddU64(dst=sgpr(8, 2), src0=sgpr(10, 2), src1=1))
    body = Module("body")
    body.add(macro)
    body.add(MacroInstruction(name="ADD64", args=[]))
    del macro

    _run_pass(body)
    assert len(body.items()) == 2
    assert all(item.parent is body for item in body.items())
