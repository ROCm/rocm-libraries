# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Instruction counting helpers and the duplicated-activation-function removal pass."""

import pytest

from rocisa import (countDSStoreB128, countDSStoreB192, countDSStoreB256, countGlobalRead,
                    countInstruction, countLocalRead, countLocalWrite, countMFMA, countSMemLoad,
                    countType, countVMovB32, countWeightedLocalRead, countWeightedLocalWrite,
                    findInstCount, getMFMAs)
from rocisa import instruction as I
from rocisa.asmpass import (getActFuncBranchModuleName, getActFuncModuleName, rocIsaPass,
                            rocIsaPassOption)
from rocisa.code import KernelBody, Label, Module, TextBlock
from rocisa.container import sgpr, vgpr
from rocisa.enum import InstType

pytestmark = pytest.mark.usefixtures("use_isa")


def _mfma():
    return I.MFMAInstruction(instType=InstType.INST_F16, accType=InstType.INST_F32,
                             variant=[16, 16, 32, 1], mfma1k=False, acc=vgpr(0, 4),
                             a=vgpr(4, 2), b=vgpr(6, 2))


def test_count_helpers(use_isa):
    use_isa((9, 5, 0))
    smfma = I.SMFMAInstruction(instType=InstType.INST_F16, accType=InstType.INST_F32,
                               variant=[16, 16, 32, 4], mfma1k=False, acc=vgpr(0, 4),
                               a=vgpr(4, 2), b=vgpr(6, 4), metadata=vgpr(10))
    mxmfma = I.MXMFMAInstruction(instType=InstType.INST_F8, accType=InstType.INST_F32,
                                 variant=[16, 16, 128, 1], acc=vgpr(0, 4), a=vgpr(4, 8),
                                 b=vgpr(12, 8))
    target = _mfma()
    top = Module("top")
    inner = Module("inner")
    inner.add(I.BufferLoadB32(dst=vgpr(1), vaddr=vgpr(2), saddr=sgpr(4, 4), soffset=0))
    inner.add(I.GlobalLoadB64(dst=vgpr(2, 2), vaddr=vgpr(4, 2), saddr=sgpr(4, 2)))
    inner.add(I.SLoadB64(dst=sgpr(8, 2), base=sgpr(4, 2), soffset=0))
    inner.add(I.DSLoadB128(dst=vgpr(10, 4), src=vgpr(1)))
    inner.add(I.DSLoadB192(dst=vgpr("ValuA+0", 6), src=vgpr("LRA")))
    inner.add(I.DSStoreB128(dstAddr=vgpr(1), src=vgpr(10, 4)))
    inner.add(I.DSStoreB192(dstAddr=vgpr(1), src=vgpr("G2L+0", 6)))
    inner.add(I.DSStoreB256(dstAddr=vgpr(1), src=vgpr("G2L+0", 8)))
    inner.add(I.VMovB32(dst=vgpr(1), src=0))
    inner.add(TextBlock("// not an instruction\n"))
    inner.add(target)
    inner.add(smfma)
    inner.add(mxmfma)
    top.add(I.SNop(waitState=0))
    top.add(inner)

    assert countInstruction(top) == 13
    assert countGlobalRead(top) == 3
    assert countSMemLoad(top) == 1
    assert countLocalRead(top) == 2
    # DSLoadB192 is emitted as two instructions.
    assert countWeightedLocalRead(top) == 3
    assert countLocalWrite(top) == 3
    # DSStoreB192/B256 are emitted as two instructions each.
    assert countWeightedLocalWrite(top) == 5
    assert (countDSStoreB128(top), countDSStoreB192(top), countDSStoreB256(top)) == (1, 1, 1)
    assert countVMovB32(top) == 1
    assert countMFMA(top) == 3
    mfmas = getMFMAs(top)
    assert [type(m).__name__ for m in mfmas] == ["MFMAInstruction", "SMFMAInstruction",
                                                  "MXMFMAInstruction"]
    # countType does an exact Python-type match.
    assert countType(top, I.MFMAInstruction) == 1
    # Index of target among non-TextBlock items, across nested modules.
    assert tuple(findInstCount(top, target, 0)) == (10, True)
    assert tuple(findInstCount(top, _mfma(), 0)) == (13, False)
    # Leaf items and non-matching types.
    assert countMFMA(target) == 1
    assert countLocalRead(target) == 0
    assert countInstruction(Module("empty")) == 0


def _act_body(extra_name=None, numeric_target=False):
    body = Module("body")
    for blk in range(2):
        gw = Module("GW_%d" % blk)
        br = Module(getActFuncBranchModuleName())
        br.add(I.SAddI32(dst=sgpr(10), src0="label_Activation_Relu_VW1_%d" % blk,
                         src1=sgpr(11), comment="target branch offset"))
        br.add(I.SAddI32(dst=sgpr(12), src0="label_Activation_Gelu_VW1_%d_X" % blk,
                         src1=sgpr(11), comment="target branch offset"))
        if extra_name:
            br.add(I.SAddI32(dst=sgpr(12), src0=extra_name, src1=sgpr(11),
                             comment="target branch offset"))
        br.add(I.SAddI32(dst=sgpr(13), src0=1, src1=sgpr(11), comment="other"))
        if numeric_target:
            # A numeric operand under the same comment is not a label and must be ignored.
            br.add(I.SAddI32(dst=sgpr(14), src0=7, src1=sgpr(11),
                             comment="target branch offset"))
        gw.add(br)
        act = Module(getActFuncModuleName(1, 0, 0, 0))
        label_mod = Module("labelModule")
        label_mod.add(Label("Activation_Relu_VW1_%d" % blk, ""))
        label_mod.add(I.SNop(waitState=blk))
        act.add(label_mod)
        gw.add(act)
        body.add(gw)
    return body


def _remove_dup(body):
    kb = KernelBody("k")
    kb.addBody(body)
    opt = rocIsaPassOption()
    opt.removeDupFunc = True
    opt.getCycles = False
    opt.removeDupAssign = False
    rocIsaPass(kb, opt)


def test_remove_duplicated_activation_functions_rejects_bad_label(use_isa):
    use_isa((9, 4, 2))
    with pytest.raises(RuntimeError, match="Incorrect Activation Label"):
        _remove_dup(_act_body(extra_name="a_b"))


def test_remove_duplicated_activation_functions_ignores_numeric_branch_offsets(use_isa):
    use_isa((9, 4, 2))
    body = _act_body(numeric_target=True)
    _remove_dup(body)
    lines = [line.split("//")[0].rstrip() for line in str(body).splitlines() if line.strip()]
    assert lines == [
        "s_add_i32 s10, label_Activation_Relu_VW1_0, s11",
        "s_add_i32 s12, label_Activation_Gelu_VW1_0_X, s11",
        "s_add_i32 s13, 1, s11",
        "s_add_i32 s14, 7, s11",
        "s_add_i32 s10, label_Activation_Relu_VW1_0, s11",
        "s_add_i32 s12, label_Activation_Gelu_VW1_1, s11",
        "s_add_i32 s13, 1, s11",
        "s_add_i32 s14, 7, s11",
        "label_Activation_Relu_VW1_0:",
        "s_nop 0",
        "s_endpgm",
    ]
