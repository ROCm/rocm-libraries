# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Place exact MT64 by 48 tiles in four weight by two token XCD rectangles."""
from rocisa.code import Label
from rocisa.container import sgpr
from rocisa.instruction import (SAndB32, SLShiftRightB32, SMovB32, SCmpEQU32,
    SCSelectB32, SBfeU32, SCmpGeU32, SCBranchSCC0, SEndpgm, SMulHIU32,
    SMulI32, SSubU32, SAddU32)
from tensilelite.Components.Subtile import mxopt


def xcd_grouping_n512_gate(kernel):
    return (mxopt.variant(kernel, 'xcd-grouping') == 'n512'
        and mxopt.lds_ring.lds_ring_n512_gate(kernel)
        and mxopt.enabled(kernel, 'early-weight-loads')
        and mxopt.enabled(kernel, 'specialized-prologue'))


def xcd_grouping_n512_workgroups(writer, module, raw, row, token):
    """Grid240 interleaves XCDs; unused positions terminate before input loads."""
    if 'MxoptN512XcdTiles' in writer.sgprs:
        module.add(SMovB32(dst=sgpr(row),src=sgpr('MxoptN512XcdTiles')))
        module.add(SMovB32(dst=sgpr(token),src=sgpr('MxoptN512XcdTiles+1')))
        return
    module.add(writer.defineSgpr('MxoptN512XcdTiles',2))
    with writer.allocTmpSgpr(8,tag='n512 XCD rectangle') as lease:
        xcd,j,row_start,width,count,quotient,remainder,token_start = range(lease.idx,lease.idx+8)
        module.add(SAndB32(dst=sgpr(xcd),src0=sgpr(raw),src1=7))
        module.add(SLShiftRightB32(dst=sgpr(j),src=sgpr(raw),shiftHex=3))
        module.add(SAndB32(dst=sgpr(remainder),src0=sgpr(xcd),src1=3))
        module.add(SMulI32(dst=sgpr(row_start),src0=sgpr(remainder),src1=5))
        module.add(SCmpEQU32(src0=sgpr(remainder),src1=3))
        module.add(SCSelectB32(dst=sgpr(row_start),src0=14,src1=sgpr(row_start)))
        module.add(SBfeU32(dst=sgpr(width),src0=sgpr(xcd),src1='0x10001'))
        module.add(SSubU32(dst=sgpr(width),src0=5,src1=sgpr(width)))
        module.add(SLShiftRightB32(dst=sgpr(token_start),src=sgpr(xcd),shiftHex=2))
        module.add(SSubU32(dst=sgpr(count),src0=6,src1=sgpr(token_start)))
        module.add(SMulI32(dst=sgpr(count),src0=sgpr(count),src1=sgpr(width)))
        module.add(SMulI32(dst=sgpr(token_start),src0=sgpr(token_start),src1=6))
        valid = Label(writer.labels.getNameInc('MxoptN512XcdValid'),'')
        module.add(SCmpGeU32(src0=sgpr(j),src1=sgpr(count)))
        module.add(SCBranchSCC0(labelName=valid.getLabelName()))
        module.add(SEndpgm())
        module.add(valid)
        module.add(SCmpEQU32(src0=sgpr(width),src1=5))
        module.add(SCSelectB32(dst=sgpr(count),src0='0xcccccccd',src1=0))
        module.add(SMulHIU32(dst=sgpr(quotient),src0=sgpr(j),src1=sgpr(count)))
        module.add(SLShiftRightB32(dst=sgpr(quotient),src=sgpr(quotient),shiftHex=2))
        module.add(SLShiftRightB32(dst=sgpr(remainder),src=sgpr(j),shiftHex=2))
        module.add(SCmpEQU32(src0=sgpr(width),src1=5))
        module.add(SCSelectB32(dst=sgpr(quotient),src0=sgpr(quotient),src1=sgpr(remainder)))
        module.add(SMulI32(dst=sgpr(remainder),src0=sgpr(quotient),src1=sgpr(width)))
        module.add(SSubU32(dst=sgpr(remainder),src0=sgpr(j),src1=sgpr(remainder)))
        module.add(SAddU32(dst=sgpr(row),src0=sgpr(row_start),src1=sgpr(remainder)))
        module.add(SAddU32(dst=sgpr(token),src0=sgpr(token_start),src1=sgpr(quotient)))
    module.add(SMovB32(dst=sgpr('MxoptN512XcdTiles'),src=sgpr(row)))
    module.add(SMovB32(dst=sgpr('MxoptN512XcdTiles+1'),src=sgpr(token)))
