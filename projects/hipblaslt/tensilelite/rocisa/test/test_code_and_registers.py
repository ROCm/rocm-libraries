# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""rocisa.code and rocisa.container building blocks: register references and holders,
.set directives, module and macro copies, SRD upper words and MFMA issue latencies."""

import copy

import pytest

from rocisa import instruction as I, rocIsa
from rocisa.base import Item, OutputOptions
from rocisa.code import (
    KernelBody,
    Label,
    Macro,
    Module,
    RegSet,
    SignatureBase,
    SrdUpperValue,
    StructuredModule,
    TextBlock,
    ValueSet,
)
from rocisa.container import (GLOBALModifiers, Holder, RegName, accvgpr, mgpr, replaceHolder,
                              sgpr, vgpr)
from rocisa.enum import HighBitSel, InstType
from rocisa.functions import ArgumentLoader

pytestmark = pytest.mark.usefixtures("use_isa")

BEGIN_KERNEL = (
    "\n/******************************************/\n"
    "/* Begin Kernel                           */\n"
    "/******************************************/\n"
)


@pytest.fixture(params=[False, True], ids=["comments", "no-comments"])
def output_no_comment(request):
    ti = rocIsa.getInstance()
    previous = ti.getOutputOptions()
    options = OutputOptions()
    options.outputNoComment = request.param
    ti.setOutputOptions(options)
    yield request.param
    ti.setOutputOptions(previous)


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


def test_render_deep_modules_with_a_shared_submodule(output_no_comment):
    shared = Module("shared")
    shared.addItems([TextBlock("// shared\n"), I.SNop(waitState=1)])

    body = Module("body")
    nested = body
    for depth in range(32):
        nested = nested.add(Module(f"level {depth}"))
    nested.add(shared)
    sibling = Module("sibling")
    sibling.add(shared)
    body.addItems([I.SNop(waitState=2), sibling])

    shared_text = ("" if output_no_comment else "// shared\n") + "s_nop 1\n"
    expected_body = shared_text + "s_nop 2\n" + shared_text
    assert str(body) == expected_body

    signature = SignatureBase(
        kernelName="render",
        kernArgsVersion=1,
        codeObjectVersion="5",
        groupSegmentSize=0,
        sgprWorkGroup=(1, 0, 0),
        vgprWorkItem=0,
        flatWorkGroupSize=64,
    )
    signature.addDescription("signature description")
    signature_text = str(signature)
    assert ("// signature description\n" in signature_text) == (not output_no_comment)

    kernel = KernelBody("render")
    kernel.addSignature(signature)
    kernel.addBody(body)
    header = "" if output_no_comment else BEGIN_KERNEL
    expected_kernel = header + signature_text + expected_body
    assert str(kernel) == expected_kernel

    outer = Module("outer")
    outer.addItems([I.SNop(waitState=3), kernel, I.SNop(waitState=4)])
    assert str(outer) == "s_nop 3\n" + expected_kernel + "s_nop 4\n"
    assert nested.getItem(0) is sibling.getItem(0) is shared
    assert shared.parent is sibling


def test_render_nested_label_resets_vgpr_msb(use_isa, output_no_comment):
    isa = (12, 5, 0)
    ti = use_isa(isa, wave=32)
    label = Label("reset", "boundary", alignment=4)
    assert label.asmCaps["HasVgprMSB"]
    inner = Module("inner")
    inner.add(label)
    nested = Module("nested")
    nested.add(inner)
    body = Module("body")
    body.addItems([
        I.VMovB32(dst=vgpr(0), src=1),
        nested,
        I.VMovB32(dst=vgpr(257), src=2),
        I.VMovB32(dst=vgpr(258), src=3),
    ])
    label_comment = "" if output_no_comment else "  /// boundary"
    expected = (
        "v_mov_b32 v0, 1\n"
        f".align 4\nlabel_reset:{label_comment}\n"
        "s_nop 0\n"
        f"{'s_set_vgpr_msb 64':50} // src0: 0, src1: 0, src2: 0, dst: 1\n"
        "v_mov_b32 v[257-256], 2\n"
        "v_mov_b32 v[258-256], 3\n"
    )
    assert str(body) == expected
    assert ti.getVgprMsb() == 64

    ti.setKernel(isa, 32)
    kernel = KernelBody("render")
    kernel.addBody(body)
    assert str(kernel) == ("" if output_no_comment else BEGIN_KERNEL) + expected
    assert ti.getVgprMsb() == 64


def test_render_python_item_subclass(output_no_comment):
    class CustomItem(Item):
        def toString(self):
            return "Python rendering\n"

    item = CustomItem("native Item name\n")
    body = Module("body")
    body.add(item)
    kernel = KernelBody("render")
    kernel.addBody(body)

    # Item has no Nanobind trampoline, so its inherited __str__ uses the native name.
    item_text = str(item)
    assert item_text == "native Item name\n"
    assert str(body) == item_text
    assert str(kernel) == ("" if output_no_comment else BEGIN_KERNEL) + item_text
    assert item.parent is body


def test_render_kernel_with_empty_module(output_no_comment):
    kernel = KernelBody("empty")
    kernel.addBody(Module("body"))

    assert str(kernel) == ("" if output_no_comment else BEGIN_KERNEL)


def test_render_kernel_without_body():
    kernel = KernelBody("missing")
    with pytest.raises(RuntimeError, match="^Kernel body is empty$"):
        str(kernel)

    outer = Module("outer")
    outer.add(kernel)
    with pytest.raises(RuntimeError, match="^Kernel body is empty$"):
        str(outer)


def test_render_invalid_signature_before_missing_body():
    kernel = KernelBody("missing")
    kernel.addSignature(
        SignatureBase(
            kernelName="missing",
            kernArgsVersion=1,
            codeObjectVersion="invalid",
            groupSegmentSize=0,
            sgprWorkGroup=(1, 0, 0),
            vgprWorkItem=0,
            flatWorkGroupSize=64,
        )
    )
    outer = Module("outer")
    outer.add(kernel)

    for item in (kernel, outer):
        with pytest.raises(RuntimeError, match="^Unknown code object version: invalid$"):
            str(item)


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
