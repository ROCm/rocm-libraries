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
from rocisa.enum import InstType
from rocisa.instruction import (
    Instruction,
    MacroInstruction,
    SAddCU32,
    SAddU32,
    SAddU64,
    SMovB32,
    SWaitCnt,
    _SWaitCnt,
    _SWaitCntVscnt,
)
from rocisa.macro import MacroVMagicDiv, PseudoRandomGenerator


def _run_pass(body, *, render=True):
    kb = KernelBody("test")
    kb.addBody(body)
    kb.totalVgprs = 0
    opt = rocIsaPassOption()
    opt.insertDelayAlu = False
    opt.removeDupFunc = False
    opt.removeDupAssign = False
    opt.getCycles = False
    rocIsaPass(kb, opt)
    if render:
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


def test_no_macro_definitions_leaves_calls_unchanged(use_isa):
    body = Module("body")
    call = body.add(MacroInstruction(name="EXTERNAL_MACRO", args=[]))

    result = _run_pass(body)

    assert body.items() == [call]
    assert call.parent is body
    assert "EXTERNAL_MACRO" in result.splitlines()


def test_macro_in_submodule():
    body = Module("body")
    sub = body.add(Module("sub"))
    sub.add(MacroVMagicDiv(1))
    sub.add(MacroInstruction(name="V_MAGIC_DIV", args=[0, "v1", "s2", "s3", "s4"]))
    result = _run_pass(body)
    assert ".macro" not in result
    assert "v_mul_hi_u32 v1, v1, s2" in result


def test_macro_pass_preserves_clean_sibling_and_nested_items(use_isa):
    body = Module("body")
    clean = body.add(Module("clean"))
    clean.add(SMovB32(dst=sgpr(0), src=1))
    nested = clean.add(Module("nested"))
    nested.add(TextBlock("// nested comment\n"))
    nested.add(SMovB32(dst=sgpr(1), src=2))
    dirty = body.add(Module("dirty"))
    macro = dirty.add(Macro("SET_S2", []))
    macro.add(SMovB32(dst=sgpr(2), src=3))
    dirty.add(MacroInstruction(name="SET_S2", args=[]))
    original_clean = clean.items()
    original_nested = nested.items()

    result = _run_pass(body)

    assert body.items()[0] is clean
    assert "s_mov_b32 s2, 3" in result
    for container, original in [(clean, original_clean), (nested, original_nested)]:
        items = container.items()
        assert len(items) == len(original)
        for item, previous in zip(items, original):
            assert item is previous
            assert item.parent is container


@pytest.mark.parametrize("across_branches", [False, True])
def test_macro_pass_preserves_shared_modules(use_isa, across_branches):
    body = Module("body")
    left = body.add(Module("left"))
    right = body.add(Module("right")) if across_branches else left
    macro = left.add(Macro("SET_S4", []))
    macro.add(SMovB32(dst=sgpr(4), src=7))
    shared_dirty = left.add(Module("shared dirty"))
    shared_dirty.add(MacroInstruction(name="SET_S4", args=[]))
    shared_clean = left.add(Module("shared clean"))
    clean_move = shared_clean.add(SMovB32(dst=sgpr(5), src=9))
    right.add(shared_dirty)
    right.add(shared_clean)

    result = _run_pass(body)

    shared_items = [shared_dirty, shared_clean]
    if across_branches:
        assert body.items() == [left, right]
        assert left.items() == right.items() == shared_items
    else:
        assert body.items() == [left]
        assert left.items() == shared_items * 2
    assert shared_dirty.parent is right
    assert shared_clean.parent is right
    (expanded,) = shared_dirty.items()
    assert isinstance(expanded, SMovB32)
    assert expanded.parent is shared_dirty
    (retained,) = shared_clean.items()
    assert retained is clean_move
    assert retained.parent is shared_clean
    assert [line for line in result.splitlines() if line.startswith("s_mov_b32")] == [
        "s_mov_b32 s4, 7",
        "s_mov_b32 s5, 9",
    ] * 2
    assert "SET_S4" not in result


def test_shared_module_macro_expands_once_per_pass(use_isa):
    body = Module("body")
    outer = body.add(Macro("OUTER", []))
    inner_call = outer.add(MacroInstruction(name="INNER", args=[]))
    inner = body.add(Macro("INNER", []))
    inner.add(SMovB32(dst=sgpr(4), src=7))
    shared = body.add(Module("shared"))
    shared.add(MacroInstruction(name="OUTER", args=[]))
    body.add(shared)

    result = _run_pass(body)

    # Expansion handles the original call in each module. If the pass visits
    # shared again, it will also expand the INNER call emitted on the first visit.
    assert body.items() == [shared, shared]
    (expanded,) = shared.items()
    assert isinstance(expanded, MacroInstruction)
    assert expanded is not inner_call
    assert expanded.parent is shared
    assert result.splitlines().count("INNER") == 2


@pytest.mark.parametrize("shared_first", [False, True])
def test_macro_collection_keeps_first_definition_in_depth_first_order(use_isa, shared_first):
    body = Module("body")
    shared = Module("shared")
    shared.add(Macro("SET_S4", [])).add(SMovB32(dst=sgpr(4), src=7))
    outside = Macro("SET_S4", [])
    outside.add(SMovB32(dst=sgpr(4), src=9))
    early, late = (shared, outside) if shared_first else (outside, shared)
    body.add(early)
    body.add(MacroInstruction(name="SET_S4", args=[]))
    body.add(late)
    body.add(shared)

    result = _run_pass(body)

    assert shared.items() == []
    items = body.items()
    assert len(items) == 3
    expanded = items[1 if shared_first else 0]
    assert [item for item in items if item is not expanded] == [shared, shared]
    assert expanded.parent is body
    expected = 7 if shared_first else 9
    assert [line for line in result.splitlines() if line.startswith("s_mov_b32")] == [
        f"s_mov_b32 s4, {expected}"
    ]


def test_shared_module_in_macro_body_expands_at_each_occurrence(use_isa):
    body = Module("body")
    macro = body.add(Macro("SET_S4_TWICE", []))
    shared = macro.add(Module("shared"))
    original = shared.add(SMovB32(dst=sgpr(4), src=7))
    macro.add(shared)
    body.add(MacroInstruction(name="SET_S4_TWICE", args=[]))

    result = _run_pass(body)

    first, second = body.items()
    assert len({id(first), id(second), id(original)}) == 3
    assert first.parent is second.parent is body
    assert shared.items() == [original]
    assert original.parent is shared
    assert result.splitlines().count("s_mov_b32 s4, 7") == 2


@pytest.mark.parametrize("expansion_count", [0, 1, 2])
@pytest.mark.parametrize("local_definition", [False, True])
def test_conditional_macro_expansion_preserves_order_and_parent(
    use_isa, expansion_count, local_definition
):
    body = Module("body")
    container = body.add(Module("container"))
    first = container.add(SMovB32(dst=sgpr(3), src=7))
    macro = Macro("CONDITIONAL_MOVES", ["count"])
    macro.add(ValueIf("\\count != 0"))
    macro.add(SMovB32(dst=sgpr(4), src=11))
    macro.add(ValueEndif())
    macro.add(ValueIf("\\count == 2"))
    macro.add(SMovB32(dst=sgpr(5), src=13))
    macro.add(ValueEndif())
    (container if local_definition else body).add(macro)
    container.add(MacroInstruction(name="CONDITIONAL_MOVES", args=[expansion_count]))
    # The duplicate assignment pass should remove this move.
    container.add(SMovB32(dst=sgpr(3), src=7))
    last = container.add(SMovB32(dst=sgpr(6), src=17))

    _run_dup_assign(body)

    assert body.items() == [container]
    items = container.items()
    assert items[0] is first
    assert items[-1] is last
    assert [str(item).strip() for item in items[1:-1]] == [
        "s_mov_b32 s4, 11",
        "s_mov_b32 s5, 13",
    ][:expansion_count]
    assert all(item.parent is container for item in items)


def test_unused_deeply_nested_macro_is_stripped(use_isa):
    body = Module("body")
    outer = body.add(Module("outer"))
    middle = outer.add(Module("middle"))
    deep = middle.add(Module("deep"))
    macro = deep.add(Macro("UNUSED", []))
    macro.add(SMovB32(dst=sgpr(4), src=7))
    retained = deep.add(SMovB32(dst=sgpr(5), src=9))

    result = _run_pass(body)

    assert deep.items() == [retained]
    assert retained.parent is deep
    assert "UNUSED" not in result
    assert "s_mov_b32 s4, 7" not in result
    assert "s_mov_b32 s5, 9" in result


@pytest.mark.parametrize("rebuild_started", [False, True])
def test_failed_macro_expansion_preserves_items(rebuild_started):
    body = Module("body")
    container = body.add(Module("container"))
    container.add(SMovB32(dst=sgpr(3), src=7))
    (container if rebuild_started else body).add(Macro("NO_ARGS", []))
    container.add(SMovB32(dst=sgpr(4), src=9))
    container.add(MacroInstruction(name="NO_ARGS", args=[1]))
    original = container.items()

    with pytest.raises(IndexError):
        _run_pass(body)

    assert container.items() == original
    assert all(item.parent is container for item in original)


def test_failed_macro_body_clone_preserves_nested_rebuild_items():
    body = Module("body")
    macro = body.add(Macro("FAIL_TO_CLONE", []))
    macro.add(SMovB32(dst=sgpr(4), src=9))
    macro.add(Instruction(InstType.INST_U32, ""))
    outer = body.add(Module("outer"))
    outer.add(SMovB32(dst=sgpr(1), src=1))
    outer.add(Macro("UNUSED_OUTER", []))
    inner = outer.add(Module("inner"))
    inner.add(SMovB32(dst=sgpr(2), src=2))
    inner.add(Macro("UNUSED_INNER", []))
    inner.add(MacroInstruction(name="FAIL_TO_CLONE", args=[]))
    originals = [(container, container.items()) for container in (body, outer, inner)]

    with pytest.raises(RuntimeError, match="^You should override clone function in derived class$"):
        _run_pass(body)

    for container, original in originals:
        assert container.items() == original
        assert all(item.parent is container for item in original)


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


def test_composite_lowering_preserves_item_order_and_parent(use_isa):
    body = Module("body")
    first = body.add(SMovB32(dst=sgpr(6), src=7))
    body.add(SWaitCnt(vlcnt=0))
    body.add(SWaitCnt(-1, -1, -1, -1))
    body.add(SAddU64(dst=sgpr(0, 2), src0=sgpr(2, 2), src1=sgpr(4, 2)))
    sub = body.add(Module("sub"))
    sub.add(SWaitCnt(vlcnt=0))
    sub.add(SWaitCnt(dscnt=1))
    body.add(SWaitCnt(dscnt=0))
    body.add(sub)
    last = body.add(SMovB32(dst=sgpr(7), src=9))

    _run_pass(body)

    items = body.items()
    assert [type(item) for item in items] == [
        SMovB32,
        _SWaitCnt,
        SAddU32,
        SAddCU32,
        Module,
        _SWaitCnt,
        Module,
        SMovB32,
    ]
    assert items[0] is first
    assert items[4] is items[6] is sub
    assert items[-1] is last
    assert all(item.parent is body for item in items)
    sub_waits = sub.items()
    assert [type(item) for item in sub_waits] == [_SWaitCnt, _SWaitCnt]
    assert all(item.parent is sub for item in sub_waits)
    assert str(body).splitlines() == [
        "s_mov_b32 s6, 7",
        "s_waitcnt vmcnt(0)",
        "s_add_u32 s0, s2, s4",
        "s_addc_u32 s1, s3, s5",
        "s_waitcnt vmcnt(0)",
        "s_waitcnt lgkmcnt(1)",
        "s_waitcnt lgkmcnt(0)",
        "s_waitcnt vmcnt(0)",
        "s_waitcnt lgkmcnt(1)",
        "s_mov_b32 s7, 9",
    ]


def test_composite_direct_rendering_preserves_formatting(use_isa):
    assert str(SWaitCnt(-1, -1, -1, -1)) == ""
    assert str(SWaitCnt(vlcnt=0)) == "s_waitcnt vmcnt(0)\n"
    add = SAddU64(dst=sgpr(0, 2), src0=sgpr(2, 2), src1=sgpr(4, 2))
    assert str(add) == "s_add_u32 s0, s2, s4\n\ns_addc_u32 s1, s3, s5\n"


def test_composite_lowering_with_separate_store_wait(use_isa):
    use_isa((11, 0, 0), wave=32)
    body = Module("body")
    first = body.add(SMovB32(dst=sgpr(6), src=7))
    body.add(SWaitCnt(vlcnt=1, vscnt=2, dscnt=3))
    last = body.add(SMovB32(dst=sgpr(7), src=9))

    _run_pass(body)

    head, wait, store_wait, tail = body.items()
    assert head is first
    assert tail is last
    assert isinstance(wait, _SWaitCnt)
    assert isinstance(store_wait, _SWaitCntVscnt)
    assert all(item.parent is body for item in (head, wait, store_wait, tail))
    assert str(body).splitlines() == [
        "s_mov_b32 s6, 7",
        "s_waitcnt lgkmcnt(3), vmcnt(1)",
        "s_waitcnt_vscnt null 2",
        "s_mov_b32 s7, 9",
    ]


@pytest.mark.parametrize("rebuild_started", [False, True])
def test_failed_composite_lowering_preserves_items(use_isa, rebuild_started):
    body = Module("body")
    body.add(SMovB32(dst=sgpr(6), src=7))
    body.add(SWaitCnt(vlcnt=0))
    body.add(SWaitCnt(dscnt=0))
    if rebuild_started:
        body.add(SWaitCnt(-1, -1, -1, -1))
        body.add(SAddU64(dst=sgpr(0, 2), src0=sgpr(2, 2), src1=sgpr(4, 2)))
        body.add(SMovB32(dst=sgpr(7), src=9))
    body.add(SAddU64(dst=sgpr(0, 2), src0=sgpr(2, 2), src1="SomeSymbol"))
    body.add(SMovB32(dst=sgpr(8), src=11))
    original = body.items()

    with pytest.raises(
        ValueError, match="^64-bit add: cannot split immediate 'SomeSymbol' into 32-bit halves$"
    ):
        _run_pass(body, render=False)

    items = body.items()
    assert len(items) == len(original)
    assert items[0] is original[0]
    assert [type(item) for item in items[1:3]] == [_SWaitCnt, _SWaitCnt]
    assert [str(item) for item in items[1:3]] == [
        "s_waitcnt vmcnt(0)\n",
        "s_waitcnt lgkmcnt(0)\n",
    ]
    assert all(item is previous for item, previous in zip(items[3:], original[3:]))
    assert all(item.parent is body for item in items)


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
