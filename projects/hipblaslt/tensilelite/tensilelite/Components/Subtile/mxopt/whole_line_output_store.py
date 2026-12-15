# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Transpose native BF16 pair packs through a padded LDS output tile."""
from tensilelite.Components.Subtile import mxopt
from rocisa.code import Module, Label
from rocisa.container import vgpr,sgpr,accvgpr,DSModifiers,MUBUFModifiers
from rocisa.instruction import (VAndB32,VBfeU32,VLShiftRightB32,VLShiftLeftB32,
    VLShiftLeftAddU32,VMulU32U24,VMulLOU32,VAddU32,VCvtPkF32toBF16,
    DSStoreB64,DSLoadB128,SWaitCnt,SBarrier,BufferStoreB128,SNop,
    SLShiftLeftB32,SMulI32,SAddU32,SAddCU32,SMovB32,VAccvgprReadB32,SEndpgm,SCmpEQU32,SCBranchSCC0)


def whole_line_output_store_mt128_gate(batch):
    kernel = batch.kernel
    return (mxopt.common.common_has_m25600_n32_output(kernel)
        and mxopt.common.common_has_mt128_n32_tile(kernel)
        and kernel['ProblemType']['DestDataType'].isBFloat16()
        and (batch._fusedFullTileNoGuards() or (not batch.edge and not batch.beta)))


def whole_line_output_store_mt128_pack(batch, sum0, sum1, prefix, block_n, pack_override):
    writer = batch.parentWriter
    module = Module('16bitSubtilePairedStorePhase1')
    packed = batch.cvtVgprStruct.vgprBf16Temp if pack_override is None else pack_override
    batch._mxoptWholeLineN = block_n
    address = writer.vgprPool.checkOut(3,tag='mxopt output tile write address')
    for group, source in enumerate((sum0,sum1)):
        for half in (0,1):
            module.add(VCvtPkF32toBF16(dst=batch._vPackReg(packed,group*2+half),
                src0=vgpr('ValuC+'+str(source+half*2-prefix)),
                src1=vgpr('ValuC+'+str(source+half*2+1-prefix))))
    module.add(VAndB32(dst=vgpr(address),src0=15,src1=vgpr('Serial')))
    module.add(VMulU32U24(dst=vgpr(address),src0=272,src1=vgpr(address)))
    module.add(VLShiftRightB32(dst=vgpr(address+1),shiftHex=6,src=vgpr('Serial')))
    module.add(VLShiftLeftAddU32(dst=vgpr(address),src0=vgpr(address+1),shiftHex=6,src1=vgpr(address)))
    module.add(VBfeU32(dst=vgpr(address+2),src0=vgpr('Serial'),src1=4,src2=2))
    module.add(VLShiftLeftAddU32(dst=vgpr(address),src0=vgpr(address+2),shiftHex=3,src1=vgpr(address)))
    module.add(VAddU32(dst=vgpr(address),src0=73728,src1=vgpr(address)))
    module.add(SNop(0))
    for group in (0,1):
        module.add(DSStoreB64(dstAddr=vgpr(address),src=batch._vPackReg(packed,group*2,2),
            ds=DSModifiers(offset=block_n*4352+group*32)))
    module.add(SWaitCnt(dscnt=0,comment='whole-line-output-store: pack scratch retired'))
    writer.vgprPool.checkIn(address)
    return module


def whole_line_output_store_mt128_commit(batch):
    module = Module('16bitSubtilePairedStorePhase2')
    if batch._mxoptWholeLineN == 0:
        return module
    writer=batch.parentWriter
    temporary=writer.vgprPool.checkOutAligned(12,4,tag='mxopt output tile read address',preventOverflow=False)
    values,row,chunk,address=temporary,temporary+8,temporary+9,temporary+10
    module.add(SWaitCnt(dscnt=0))
    module.add(SBarrier(comment='whole-line-output-store: complete output tile'))
    module.add(VLShiftRightB32(dst=vgpr(row),shiftHex=4,src=vgpr('Serial')))
    module.add(VAndB32(dst=vgpr(chunk),src0=15,src1=vgpr('Serial')))
    module.add(VMulU32U24(dst=vgpr(address),src0=272,src1=vgpr(row)))
    module.add(VLShiftLeftAddU32(dst=vgpr(address),src0=vgpr(chunk),shiftHex=4,src1=vgpr(address)))
    module.add(VAddU32(dst=vgpr(address),src0=73728,src1=vgpr(address)))
    for half in (0,1):
        module.add(DSLoadB128(dst=vgpr(values+half*4,4),src=vgpr(address),ds=DSModifiers(offset=half*4352)))
    module.add(VMulLOU32(dst=vgpr(address),src0=vgpr(row),src1=sgpr('StrideD1J')))
    module.add(VLShiftLeftB32(dst=vgpr(address),shiftHex=1,src=vgpr(address)))
    module.add(VLShiftLeftAddU32(dst=vgpr(address),src0=vgpr(chunk),shiftHex=4,src1=vgpr(address)))
    with writer.allocTmpSgpr(6,alignment=4,tag='mxopt whole-line output SRD') as lease:
        srd,offset,second=lease.idx,lease.idx+4,lease.idx+5
        module.add(SMulI32(dst=sgpr(offset),src0=sgpr('WorkGroup0'),src1=256))
        module.add(SAddU32(dst=sgpr(srd),src0=sgpr('AddressD'),src1=sgpr(offset)))
        module.add(SAddCU32(dst=sgpr(srd+1),src0=sgpr('AddressD+1'),src1=0))
        module.add(SMovB32(dst=sgpr(srd+2),src=32*25600*2))
        module.add(SMovB32(dst=sgpr(srd+3),src='Srd127_96'))
        module.add(SMovB32(dst=sgpr(second),src=16*25600*2))
        module.add(SWaitCnt(dscnt=0))
        for half in (0,1):
            module.add(BufferStoreB128(src=vgpr(values+half*4,4),vaddr=vgpr(address),saddr=sgpr(srd,4),
                soffset=0 if half==0 else sgpr(second),mubuf=MUBUFModifiers(offen=True,nt=bool(batch.kernel['NonTemporalD'] & 4))))
        module.add(SNop(0))
    writer.vgprPool.checkIn(temporary)
    return module


def whole_line_output_store_mt128_direct(writer, kernel, module, scheduler, state):
    """Use the proven exact entry to pack the complete native accumulator tile once."""
    if mxopt.variant(kernel, "specialized-prologue") != "mt128":
        return
    generic = Label(writer.labels.getNameInc('MxoptMt128GenericFinal'), '')
    module.add(SCmpEQU32(src0=sgpr('MxoptSpecializedEntry'),src1=1))
    module.add(SCBranchSCC0(labelName=generic.getLabelName()))
    for half in mxopt.preshuffle_to_registers.preshuffle_to_registers_mt128_mfmas(scheduler, state):
        for instruction in half:module.add(instruction)
    temporary=writer.vgprPool.checkOutAligned(32,4,tag='mxopt direct output tile',preventOverflow=False)
    values,packed,address,row,chunk=temporary,temporary+16,temporary+24,temporary+25,temporary+26
    module.add(VAndB32(dst=vgpr(address),src0=15,src1=vgpr('Serial')))
    module.add(VMulU32U24(dst=vgpr(address),src0=272,src1=vgpr(address)))
    module.add(VLShiftRightB32(dst=vgpr(row),shiftHex=6,src=vgpr('Serial')))
    module.add(VLShiftLeftAddU32(dst=vgpr(address),src0=vgpr(row),shiftHex=6,src1=vgpr(address)))
    module.add(VBfeU32(dst=vgpr(chunk),src0=vgpr('Serial'),src1=4,src2=2))
    module.add(VLShiftLeftAddU32(dst=vgpr(address),src0=vgpr(chunk),shiftHex=3,src1=vgpr(address)))
    module.add(VAddU32(dst=vgpr(address),src0=73728,src1=vgpr(address)))
    module.add(SNop(1,comment='whole-line-output-store: retire terminal MFMA accumulator writes'))
    for index in range(16):
        module.add(VAccvgprReadB32(dst=vgpr(values+index),src=accvgpr(index)))
    for index in range(8):
        module.add(VCvtPkF32toBF16(dst=vgpr(packed+index),src0=vgpr(values+index*2),src1=vgpr(values+index*2+1)))
    for block in range(2):
        for group in range(2):
            module.add(DSStoreB64(dstAddr=vgpr(address),src=vgpr(packed+block*4+group*2,2),ds=DSModifiers(offset=block*4352+group*32)))
    module.add(SWaitCnt(dscnt=0))
    module.add(SBarrier())
    module.add(VLShiftRightB32(dst=vgpr(row),shiftHex=4,src=vgpr('Serial')))
    module.add(VAndB32(dst=vgpr(chunk),src0=15,src1=vgpr('Serial')))
    module.add(VMulU32U24(dst=vgpr(address),src0=272,src1=vgpr(row)))
    module.add(VLShiftLeftAddU32(dst=vgpr(address),src0=vgpr(chunk),shiftHex=4,src1=vgpr(address)))
    module.add(VAddU32(dst=vgpr(address),src0=73728,src1=vgpr(address)))
    for half in (0,1):
        module.add(DSLoadB128(dst=vgpr(values+half*4,4),src=vgpr(address),ds=DSModifiers(offset=half*4352)))
    module.add(VMulLOU32(dst=vgpr(address),src0=vgpr(row),src1=sgpr('StrideD1J')))
    module.add(VLShiftLeftB32(dst=vgpr(address),shiftHex=1,src=vgpr(address)))
    module.add(VLShiftLeftAddU32(dst=vgpr(address),src0=vgpr(chunk),shiftHex=4,src1=vgpr(address)))
    with writer.allocTmpSgpr(6,alignment=4,tag='mxopt direct output SRD') as lease:
        srd,offset,second=lease.idx,lease.idx+4,lease.idx+5
        module.add(SMulI32(dst=sgpr(offset),src0=sgpr('WorkGroup0'),src1=256))
        module.add(SAddU32(dst=sgpr(srd),src0=sgpr('AddressD'),src1=sgpr(offset)))
        module.add(SAddCU32(dst=sgpr(srd+1),src0=sgpr('AddressD+1'),src1=0))
        module.add(SMovB32(dst=sgpr(srd+2),src=32*25600*2))
        module.add(SMovB32(dst=sgpr(srd+3),src='Srd127_96'))
        module.add(SMovB32(dst=sgpr(second),src=16*25600*2))
        module.add(SWaitCnt(dscnt=0))
        for half in (0,1):
            module.add(BufferStoreB128(src=vgpr(values+half*4,4),vaddr=vgpr(address),saddr=sgpr(srd,4),soffset=0 if half==0 else sgpr(second),mubuf=MUBUFModifiers(offen=True,nt=bool(kernel['NonTemporalD'] & 4))))
    module.add(SEndpgm())
    module.add(generic)
    writer.vgprPool.checkIn(temporary)


def whole_line_output_store_n512_emit(writer, kernel, module, packed, srd):
    """Transpose the three native four-value packets to contiguous cache lines."""
    from rocisa.instruction import VCmpGtU32, SAndSaveExecB64, SMovB64
    from rocisa.container import EXEC, VCC
    temporary = writer.vgprPool.checkOutAligned(16,4,tag='n512 whole-line output',preventOverflow=False)
    values, address, token, part, row = temporary,temporary+8,temporary+9,temporary+10,temporary+11
    with writer.allocTmpSgpr(4,alignment=2,tag='n512 whole-line offset and exec') as lease:
        offset, second, saved_exec = lease.idx,lease.idx+1,lease.idx+2
        module.add(SWaitCnt(dscnt=0))
        if not whole_line_output_store_n512_stage_zero_retired(kernel):
            module.add(SBarrier(comment='whole-line-output-store: every wave finished input LDS'))
        module.add(VAndB32(dst=vgpr(token),src0=15,src1=vgpr('Serial')))
        module.add(VMulU32U24(dst=vgpr(address),src0=144,src1=vgpr(token)))
        module.add(VLShiftRightB32(dst=vgpr(row),shiftHex=6,src=vgpr('Serial')))
        module.add(VLShiftLeftAddU32(dst=vgpr(address),src0=vgpr(row),shiftHex=5,src1=vgpr(address)))
        module.add(VBfeU32(dst=vgpr(row),src0=vgpr('Serial'),src1=4,src2=2))
        module.add(VLShiftLeftAddU32(dst=vgpr(address),src0=vgpr(row),shiftHex=3,src1=vgpr(address)))
        for group in range(3):
            module.add(DSStoreB64(dstAddr=vgpr(address),src=vgpr(packed+group*2,2),ds=DSModifiers(offset=group*2304)))
        module.add(VLShiftRightB32(dst=vgpr(token),shiftHex=3,src=vgpr('Serial')))
        module.add(VAndB32(dst=vgpr(part),src0=7,src1=vgpr('Serial')))
        module.add(VMulU32U24(dst=vgpr(address),src0=144,src1=vgpr(token)))
        module.add(VLShiftLeftAddU32(dst=vgpr(address),src0=vgpr(part),shiftHex=4,src1=vgpr(address)))
        module.add(SMulI32(dst=sgpr(offset),src0=sgpr('WorkGroup1'),src1=48))
        module.add(VAddU32(dst=vgpr(row),src0=sgpr(offset),src1=vgpr(token)))
        module.add(VMulLOU32(dst=vgpr(row),src0=vgpr(row),src1=sgpr('StrideD1J')))
        module.add(SMulI32(dst=sgpr(offset),src0=sgpr('WorkGroup0'),src1=64))
        module.add(VAddU32(dst=vgpr(row),src0=sgpr(offset),src1=vgpr(row)))
        module.add(VLShiftLeftB32(dst=vgpr(row),shiftHex=1,src=vgpr(row)))
        module.add(VLShiftLeftAddU32(dst=vgpr(row),src0=vgpr(part),shiftHex=4,src1=vgpr(row)))
        module.add(SWaitCnt(dscnt=0))
        module.add(SBarrier(comment='whole-line-output-store: complete padded token48 output tile'))
        for half in range(2):
            module.add(DSLoadB128(dst=vgpr(values+half*4,4),src=vgpr(address),ds=DSModifiers(offset=half*4608)))
        module.add(SWaitCnt(dscnt=1))
        module.add(BufferStoreB128(src=vgpr(values,4),vaddr=vgpr(row),saddr=sgpr(srd,4),soffset=0,mubuf=MUBUFModifiers(offen=True,nt=bool(kernel['NonTemporalD'] & 4))))
        module.add(SWaitCnt(dscnt=0))
        module.add(SMulI32(dst=sgpr(second),src0=sgpr('StrideD1J'),src1=64))
        module.add(VCmpGtU32(dst=VCC(),src0=128,src1=vgpr('Serial')))
        module.add(SAndSaveExecB64(dst=sgpr(saved_exec,2),src=VCC()))
        module.add(BufferStoreB128(src=vgpr(values+4,4),vaddr=vgpr(row),saddr=sgpr(srd,4),soffset=sgpr(second),mubuf=MUBUFModifiers(offen=True,nt=bool(kernel['NonTemporalD'] & 4))))
        module.add(SMovB64(dst=EXEC(),src=sgpr(saved_exec,2)))
    writer.vgprPool.checkIn(temporary)


def whole_line_output_store_n512_stage_zero_retired(kernel):
    # Output staging occupies bytes0..6911. The eleven-stage ring's tile19 is
    # in stage8, and the tile19 publication proves every wave finished stage0.
    return (mxopt.variant(kernel,'whole-line-output-store') == 'n512'
        and mxopt.lds_ring.lds_ring_n512_gate(kernel)
        and mxopt.variant(kernel,'activation-lookahead') == 'n512'
        and mxopt.variant(kernel,'scale-preload') == 'n512')


def whole_line_output_store_n2048_gate(batch):
    return (mxopt.variant(batch.kernel, 'whole-line-output-store') == 'n2048'
            and mxopt.common.common_has_n2048_tile(batch.kernel) and batch._fusedFullTileNoGuards())


def whole_line_output_store_n2048_pack(batch, sum0, sum1, prefix, block_n):
    module = Module('16bitSubtilePairedStorePhase1')
    writer = batch.parentWriter
    temporary = writer.vgprPool.checkOutAligned(8,4,tag='n2048 output LDS pack',preventOverflow=False)
    address, wave, lane_group = temporary+4,temporary+5,temporary+6
    batch._mxoptWholeLineN = block_n
    for group, source in enumerate((sum0,sum1)):
        for half in range(2):
            module.add(VCvtPkF32toBF16(dst=vgpr(temporary+group*2+half),
                src0=vgpr('ValuC+'+str(source+half*2-prefix)),
                src1=vgpr('ValuC+'+str(source+half*2+1-prefix))))
    module.add(VAndB32(dst=vgpr(address),src0=15,src1=vgpr('Serial')))
    module.add(VMulU32U24(dst=vgpr(address),src0=272,src1=vgpr(address)))
    module.add(VLShiftRightB32(dst=vgpr(wave),shiftHex=6,src=vgpr('Serial')))
    module.add(VLShiftLeftAddU32(dst=vgpr(address),src0=vgpr(wave),shiftHex=6,src1=vgpr(address)))
    module.add(VBfeU32(dst=vgpr(lane_group),src0=vgpr('Serial'),src1=4,src2=2))
    module.add(VLShiftLeftAddU32(dst=vgpr(address),src0=vgpr(lane_group),shiftHex=3,src1=vgpr(address)))
    for group in range(2):
        module.add(DSStoreB64(dstAddr=vgpr(address),src=vgpr(temporary+group*2,2),
            ds=DSModifiers(offset=block_n*4352+group*32)))
    module.add(SWaitCnt(dscnt=0))
    writer.vgprPool.checkIn(temporary)
    return module


def whole_line_output_store_n2048_commit(batch):
    module = Module('16bitSubtilePairedStorePhase2')
    if batch._mxoptWholeLineN != 5:
        return module
    writer = batch.parentWriter
    temporary = writer.vgprPool.checkOutAligned(28,4,tag='n2048 whole line output',preventOverflow=False)
    address,row,chunk = temporary+24,temporary+25,temporary+26
    module.add(SWaitCnt(dscnt=0));module.add(SBarrier())
    module.add(VLShiftRightB32(dst=vgpr(row),shiftHex=4,src=vgpr('Serial')))
    module.add(VAndB32(dst=vgpr(chunk),src0=15,src1=vgpr('Serial')))
    module.add(VMulU32U24(dst=vgpr(address),src0=272,src1=vgpr(row)))
    module.add(VLShiftLeftAddU32(dst=vgpr(address),src0=vgpr(chunk),shiftHex=4,src1=vgpr(address)))
    for block in range(6):
        module.add(DSLoadB128(dst=vgpr(temporary+block*4,4),src=vgpr(address),ds=DSModifiers(offset=block*4352)))
    module.add(VMulLOU32(dst=vgpr(address),src0=vgpr(row),src1=sgpr('StrideD1J')))
    module.add(VLShiftLeftB32(dst=vgpr(address),shiftHex=1,src=vgpr(address)))
    module.add(VLShiftLeftAddU32(dst=vgpr(address),src0=vgpr(chunk),shiftHex=4,src1=vgpr(address)))
    with writer.allocTmpSgpr(6,alignment=4,tag='n2048 whole line output SRD') as lease:
        resource,offset,second = lease.idx,lease.idx+4,lease.idx+5
        module.add(SMulI32(dst=sgpr(offset),src0=sgpr('WorkGroup0'),src1=256))
        module.add(SAddU32(dst=sgpr(resource),src0=sgpr('AddressD'),src1=sgpr(offset)))
        module.add(SAddCU32(dst=sgpr(resource+1),src0=sgpr('AddressD+1'),src1=0))
        module.add(SMovB32(dst=sgpr(resource+2),src=2048*1152*2))
        module.add(SMovB32(dst=sgpr(resource+3),src='Srd127_96'))
        module.add(SMulI32(dst=sgpr(second),src0=sgpr('WorkGroup1'),src1=96))
        module.add(SMulI32(dst=sgpr(second),src0=sgpr(second),src1=sgpr('StrideD1J')))
        module.add(SLShiftLeftB32(dst=sgpr(second),src=sgpr(second),shiftHex=1))
        module.add(SWaitCnt(dscnt=0))
        for block in range(6):
            module.add(SAddU32(dst=sgpr(offset),src0=sgpr(second),src1=block*16*1152*2))
            module.add(BufferStoreB128(src=vgpr(temporary+block*4,4),vaddr=vgpr(address),saddr=sgpr(resource,4),
                soffset=sgpr(offset),mubuf=MUBUFModifiers(offen=True,nt=bool(batch.kernel['NonTemporalD'] & 4))))
    writer.vgprPool.checkIn(temporary)
    return module
