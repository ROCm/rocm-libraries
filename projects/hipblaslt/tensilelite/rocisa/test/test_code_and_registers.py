# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""rocisa.code and rocisa.container building blocks: register references and holders,
.set directives, module and macro copies, SRD upper words and MFMA issue latencies."""

import copy

import pytest

from rocisa import instruction as I
from rocisa.code import Macro, Module, RegSet, SrdUpperValue, StructuredModule, TextBlock, ValueSet
from rocisa.container import (GLOBALModifiers, Holder, RegName, accvgpr, mgpr, replaceHolder,
                              sgpr, vgpr)
from rocisa.enum import HighBitSel, InstType
from rocisa.functions import ArgumentLoader

pytestmark = pytest.mark.usefixtures("use_isa")


@pytest.mark.parametrize("isa,value", [((9, 4, 2), 0x20000), ((10, 3, 0), 0x31004000),
                                       ((11, 0, 0), 0x31004000), ((12, 0, 0), 0x30020000),
                                       ((12, 5, 0), 0x0)])
def test_srd_upper_value(isa, value):
    srd = SrdUpperValue(isa)
    assert srd.getValue() == value
    assert str(srd).strip() == hex(value)


def test_set_directives_apply_their_offsets():
    # A numeric value has the offset folded in; a symbolic one keeps it as "+N".
    for item, text in [(ValueSet("n", 3, 1, 0), ".set n, 4"),
                       (ValueSet("n", "ref", 2, 0), ".set n, ref+2"),
                       (RegSet("v", "vgprX", 3, 0), ".set vgprX, 3"),
                       (RegSet("s", "sgprY", "vgprX", 1), ".set sgprY, vgprX+1")]:
        assert str(item).strip() == text


def test_macro_and_module_copy():
    macro = Macro("MAC", ["a", "b=1"])
    macro.add(I.SMovB32(dst=sgpr(1), src=1))
    assert str(copy.deepcopy(macro)) == ".macro MAC a, b=1\n    s_mov_b32 s1, 1\n.endm\n"

    smod = StructuredModule("sm")
    assert type(copy.deepcopy(smod)) is StructuredModule

    mod = Module("m")
    mod.addItems([I.SNop(waitState=0), I.SNop(waitState=1)])
    assert mod.itemsSize() == 2
    mod.setItems([I.SNop(waitState=2)])
    assert str(mod) == "s_nop 2\n"


@pytest.mark.parametrize("dst,src", [(0, 8), ("Out", 8), (0, "Args"), ("Out", "Args")])
def test_kernel_argument_loads_keep_their_type_and_offset(dst, src):
    loader = ArgumentLoader()
    loader.setOffset(16)
    for width, inst in [(1, I.SLoadB32), (2, I.SLoadB64), (4, I.SLoadB128),
                        (8, I.SLoadB256), (16, I.SLoadB512)]:
        offset = loader.getOffset()
        assert type(loader.loadKernArg(dst, src, sgprOffset=0, dword=width)) is inst
        assert loader.getOffset() == offset
        assert type(loader.loadKernArg(dst, src, dword=width)) is inst
        assert loader.getOffset() == offset + 4 * width

    offset = loader.getOffset()
    with pytest.raises(ValueError, match="Invalid dword size"):
        loader.loadKernArg(dst, src, dword=3)
    assert loader.getOffset() == offset
    skipped = loader.loadKernArg(dst, src, writeSgpr=False)
    assert type(skipped) is TextBlock
    assert str(skipped) == "Move offset by 4\n"
    assert loader.getOffset() == offset + 4


def test_gpr_constructors():
    holder = Holder(idx=2)
    named = Holder(name="Tmp")
    assert str(vgpr(holder, 2)) == "v[2:3]"
    assert str(sgpr(holder, 1)) == "s2"
    assert str(accvgpr(holder)) == "acc2"
    assert str(mgpr(holder)) == "m2"
    assert str(sgpr(named)) == "s[sgprTmp]"
    assert str(accvgpr("Acc", 2)) == "acc[accgprAcc:accgprAcc+1]"
    assert str(mgpr(3)) == "m3"
    assert str(mgpr("M", 2)) == "m[mgprM:mgprM+1]"
    assert copy.deepcopy(holder).idx == 2


def test_replace_holder():
    # Holders are registers whose final index is decided later; replaceHolder adds the
    # base to every holder, including those inside nested modules.
    inner = Module("inner")
    inner.add(I.VAddU32(dst=vgpr(Holder(idx=2)), src0=vgpr(Holder(idx=1)), src1=3))
    outer = Module("outer")
    outer.add(inner)
    assert replaceHolder(outer, 10) is not None
    assert str(outer) == "v_add_u32 v12, v11, 3\n"

    # A named holder keeps its name and gains the base as an offset.
    inst = I.VMovB32(dst=vgpr(Holder(name="Tmp")), src=1)
    assert str(replaceHolder(inst, 20)) == "v_mov_b32 v[vgprTmp+20], 1\n"


def test_replace_holder_retains_shared_operands_across_repeated_replacements():
    holder = vgpr(Holder(idx=2))
    holder.setHalfSelect(HighBitSel.HIGH)
    add = I.VAddU32(dst=holder, src0=holder, src1=1)
    load = I.DSLoadB32(dst=vgpr(Holder(idx=3)), src=vgpr(7))
    mod = Module("shared")
    mod.addItems([add, load])

    for base in (10, 20):
        assert replaceHolder(mod, base) is mod
        dst, src, _ = add.getParams()
        assert dst is src is holder
        assert str(holder) == f"v{base + 2}.h"
        # Memory instructions supply their operands through the virtual getParams.
        assert str(load.getParams()[0]) == f"v{base + 3}"


def test_move_with_replaced_holders_preserves_order_identity_and_parents():
    source, dest = Module("reads"), Module("epilogue")
    first = I.VAccvgprReadB32(vgpr(Holder(idx=2)), accvgpr(1))
    nested = Module("nested")
    second = nested.add(I.VMovB32(vgpr(Holder(name="Tmp")), 3))
    tail = I.SNop(waitState=0)
    source.addItems([first, nested, tail])
    prefix = dest.add(TextBlock("prefix\n"))

    dest.addWithReplacedHolders(source, [10, 20])
    assert dest.getItem(0) is prefix
    assert dest.getItem(1) is first
    assert dest.getItem(2) is nested
    assert first.parent is nested.parent is dest
    assert second.parent is nested
    assert str(first.getParams()[0]) == "v12"
    assert str(second.getParams()[0]) == "v[vgprTmp+20]"
    assert source.itemsSize() == 1
    assert source.getItem(0) is tail
    assert tail.parent is source

    dest.addWithReplacedHolders(source, [0])
    assert source.itemsSize() == 0
    assert dest.getItem(3) is tail
    assert tail.parent is dest


def test_move_with_replaced_holders_checks_size_before_mutating():
    source, dest = Module("reads"), Module("epilogue")
    item = source.add(I.VMovB32(vgpr(Holder(idx=2)), 1))
    dest.addWithReplacedHolders(source, [])
    with pytest.raises(ValueError):
        dest.addWithReplacedHolders(source, [10, 20])
    assert dest.itemsSize() == 0
    assert source.getItem(0) is item
    assert item.parent is source
    assert str(item) == "v_mov_b32 v2, 1\n"


def test_move_with_replaced_holders_within_one_module_rotates_the_prefix():
    mod = Module("queue")
    first = mod.add(I.VMovB32(vgpr(Holder(idx=2)), 1))
    second = mod.add(I.SNop(waitState=0))
    mod.addWithReplacedHolders(mod, [10])
    assert mod.getItem(0) is second
    assert mod.getItem(1) is first
    assert str(first) == "v_mov_b32 v12, 1\n"


def test_glc_modifier_is_spelled_sc0_on_gfx942():
    gmod = GLOBALModifiers(offset=8, glc=True)
    assert str(gmod) == " offset:8 sc0"
    assert str(copy.deepcopy(gmod)) == str(gmod)


def test_regname_rejects_an_offset_index_out_of_range():
    name = RegName("x", [1])
    with pytest.raises(IndexError, match="Index out of range"):
        name.setOffset(3, 1)


@pytest.mark.parametrize("inst_type,lat16,lat32", [
    ("INST_F16", 4, 8), ("INST_F32", 8, 16), ("INST_F64", 8, 16), ("INST_BF16", 4, 8),
    ("INST_I8", 4, 8), ("INST_U8", 4, 8), ("INST_I32", 8, 16), ("INST_XF32", 4, 8),
    ("INST_F8", 8, 16), ("INST_BF8", 8, 16), ("INST_F8_BF8", 8, 16), ("INST_BF8_F8", 8, 16),
    ("INST_F6", 4, 8), ("INST_BF6", 4, 8), ("INST_F6_B6", 4, 8), ("INST_B6_F6", 4, 8),
    ("INST_F4", 4, 8), ("INST_F8_F4", 8, 16), ("INST_B8_F4", 8, 16),
])
def test_mfma_issue_latency_by_type(inst_type, lat16, lat32, use_isa):
    use_isa((9, 5, 0))

    def latency(variant):
        return I.MFMAInstruction(instType=getattr(InstType, inst_type),
                                 accType=InstType.INST_F32, variant=variant, mfma1k=False,
                                 acc=vgpr(0, 4), a=vgpr(4, 2), b=vgpr(6, 2)).getIssueLatency()

    assert latency([16, 16, 32, 1]) == lat16
    assert latency([32, 32, 16, 1]) == lat32


def test_mfma_issue_latency_unknown_type(use_isa):
    use_isa((9, 5, 0))
    inst = I.MFMAInstruction(instType=InstType.INST_U32, accType=InstType.INST_F32,
                             variant=[16, 16, 32, 1], mfma1k=False, acc=vgpr(0, 4),
                             a=vgpr(4, 2), b=vgpr(6, 2))
    with pytest.raises(RuntimeError, match="Unknown instruction type"):
        inst.getIssueLatency()


@pytest.mark.parametrize("cls", [I.MFMAInstruction, I.SMFMAInstruction])
def test_mfma_three_element_variant_means_one_block(cls, use_isa):
    # [M, N, K] without a block count is a single block, the same as [M, N, K, 1].
    use_isa((9, 5, 0))
    extra = {"mfma1k": False}
    if cls is I.SMFMAInstruction:
        extra["metadata"] = vgpr(8)

    def make(variant):
        return cls(instType=InstType.INST_F16, accType=InstType.INST_F32, variant=variant,
                   acc=vgpr(0, 4), a=vgpr(4, 2), b=vgpr(6, 2), **extra)

    assert make([16, 16, 32]).getIssueLatency() == make([16, 16, 32, 1]).getIssueLatency()
    assert make([32, 32, 16]).getIssueLatency() == make([32, 32, 16, 1]).getIssueLatency()
    if cls is I.MFMAInstruction:
        assert make([16, 16, 32]).preStr() == make([16, 16, 32, 1]).preStr()
    else:
        # Sparse MFMA names need the explicit 4-element variant.
        with pytest.raises(RuntimeError, match="variant 4"):
            str(make([16, 16, 32]))


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_shift_left_add_instructions_deepcopy(n):
    cls = getattr(I, f"SLShiftLeft{n}AddU32")
    inst = cls(dst=sgpr(1), src0=sgpr(2), src1=sgpr(3))
    dup = copy.deepcopy(inst)
    assert dup is not inst and type(dup) is cls
    assert str(dup) == str(inst)
    assert str(inst).startswith(f"s_lshl{n}_add_u32 s1, s2, s3")
