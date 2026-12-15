"""Shape-specific early weight loads implementations."""
from rocisa.code import Label, Module
from tensilelite.Components.Subtile import mxopt
from rocisa.container import MUBUFModifiers, sgpr, vgpr, mgpr
from rocisa.instruction import BufferLoadB128, SAddCU32, SAddU32, SAndB32, SBranch, SCBranchSCC0, SCBranchSCC1, SCmpEQU32, SCmpGeU32, SLShiftRightB32, SMovB32, SMulHIU32, SMulI32, SSubU32, SWaitCnt, VAddU32, VAndB32, VLShiftLeftB32, VLShiftRightB32, VMulU32U24, SCmpLtU32, VReadfirstlaneB32, SLShiftLeftB32, SNop
from tensilelite.Components.Subtile.Kernel import RegisterTileInfo

# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
'Issue the first split-K weight tile ahead of closed geometry setup.'


def early_weight_loads_splitk128_weight(writer, kernel, raw, tile=0, tiles=1):
    """Issue A0 from preloaded A after the common header proves its footprint."""
    module = Module("early-weight-loads split-K first weight tile")
    splits = (5 if mxopt.enabled(kernel, "five-way-split-k") else 4)
    iterations = 20//splits
    xcc = 8 if kernel["WorkGroupMappingXCC"] == 8 else 2
    idle = Label(writer.labels.getNameInc("MxoptEarlySplitPadding"), "")
    with writer.allocTmpSgpr(8, alignment=4, tag="mxopt early split-K weight") as lease:
        srd, slot, row, split, wave = lease.idx,lease.idx+4,lease.idx+5,lease.idx+6,lease.idx+7
        value = writer.vgprPool.checkOut(1,tag="mxopt early split weight address",preventOverflow=False)
        if splits == 5:
            module.add(mxopt.five_way_split_k.five_way_split_k_slot(raw, str(sgpr(slot)), (row,split,wave,srd)))
        elif mxopt.enabled(kernel, "weight-sharing-xcd-map"):
            module.add(mxopt.weight_sharing_xcd_map.weight_sharing_xcd_map_slot(raw, str(sgpr(slot)), (row,split,wave,srd)))
        else:
            module.add(SAndB32(dst=sgpr(slot),src0=sgpr(raw),src1=xcc-1))
            module.add(SMulI32(dst=sgpr(slot),src0=sgpr(slot),src1=160//xcc if xcc == 8 else 144//xcc))
            module.add(SLShiftRightB32(dst=sgpr(row),src=sgpr(raw),shiftHex=xcc.bit_length()-1))
            module.add(SAddU32(dst=sgpr(slot),src0=sgpr(slot),src1=sgpr(row)))
        if mxopt.enabled(kernel,"prologue-trim") and mxopt.prologue_trim.prologue_trim_splitk128_has_early_slot(kernel):
            mxopt.prologue_trim.prologue_trim_splitk128_retain_slot(module, slot)
        module.add(SCmpLtU32(src0=sgpr(slot),src1=36*splits))
        module.add(SCBranchSCC0(labelName=idle.getLabelName()))
        retained_geometry = (mxopt.enabled(kernel,"prologue-trim")
            and mxopt.prologue_trim.prologue_trim_splitk128_retains_geometry(kernel))
        if retained_geometry:
            mxopt.prologue_trim.prologue_trim_splitk128_retain_geometry(module, split, wave)
            module.add(SLShiftRightB32(dst=sgpr(row),src=sgpr(split),shiftHex=1))
            module.add(SMovB32(dst=sgpr(split),src=sgpr(wave)))
        elif splits == 5:
            module.add(SMulI32(dst=sgpr(row),src0=sgpr(slot),src1="0xcccd"))
            module.add(SLShiftRightB32(dst=sgpr(row),src=sgpr(row),shiftHex=18))
            module.add(SMulI32(dst=sgpr(split),src0=sgpr(row),src1=5))
            module.add(SSubU32(dst=sgpr(split),src0=sgpr(slot),src1=sgpr(split)))
            module.add(SLShiftRightB32(dst=sgpr(row),src=sgpr(row),shiftHex=1))
        else:
            module.add(SAndB32(dst=sgpr(split),src0=sgpr(slot),src1=3))
            module.add(SLShiftRightB32(dst=sgpr(row),src=sgpr(slot),shiftHex=3))
        module.add(SMulI32(dst=sgpr(row),src0=sgpr(row),src1=64*5120))
        module.add(SMulI32(dst=sgpr(split),src0=sgpr(split),src1=iterations*4096))
        module.add(SAddU32(dst=sgpr(row),src0=sgpr(row),src1=sgpr(split)))
        if tile:
            module.add(SAddU32(dst=sgpr(row),src0=sgpr(row),src1=tile*4096))
        retained_srd = False
        if mxopt.enabled(kernel, "prologue-trim"):
            original_srd = srd
            srd = mxopt.prologue_trim.prologue_trim_splitk128_weight_srd(writer,kernel,srd)
            retained_srd = srd != original_srd
        module.add(SAddU32(dst=sgpr(srd),src0=sgpr('AddressA'),src1=sgpr(row)))
        module.add(SAddCU32(dst=sgpr(srd+1),src0=sgpr('AddressA+1'),src1=0))
        module.add(SMovB32(dst=sgpr(srd+2),src="0xfffff000"))
        module.add(SMovB32(dst=sgpr(srd+3),src="Srd127_96"))
        module.add(VReadfirstlaneB32(dst=sgpr(wave),src=vgpr(0)))
        module.add(SLShiftRightB32(dst=sgpr(wave),src=sgpr(wave),shiftHex=6))
        module.add(SMulI32(dst=sgpr(row),src0=sgpr(wave),src1=16*5120))
        module.add(SLShiftLeftB32(dst=sgpr(wave),src=sgpr(wave),shiftHex=11))
        module.add(VAndB32(dst=vgpr(value),src0=63,src1=vgpr(0)))
        module.add(VLShiftLeftB32(dst=vgpr(value),src=vgpr(value),shiftHex=4))
        for next_tile in range(tile,tile+tiles):
            if next_tile != tile:
                module.add(SAddU32(dst=sgpr(srd),src0=sgpr(srd),src1=4096))
                module.add(SAddCU32(dst=sgpr(srd+1),src0=sgpr(srd+1),src1=0))
            for chunk in range(4):
                module.add(SAddU32(dst=mgpr(0),src0=sgpr(wave),src1=next_tile*33792+(0 if chunk<2 else 6144)))
                module.add(SNop(0))
                module.add(BufferLoadB128(dst=None,vaddr=vgpr(value),saddr=sgpr(srd,4),soffset=sgpr(row),
                    mubuf=MUBUFModifiers(offen=True,nt=True,lds=True,offset12=chunk*1024)))
        if retained_srd:
            mxopt.prologue_trim.prologue_trim_splitk128_reset_weight_srd(module,srd,tiles)
        writer.vgprPool.checkIn(value)
    module.add(idle)
    return module



def early_weight_loads_n512_gate(kernel):
    return (mxopt.variant(kernel, 'early-weight-loads') == 'n512'
        and mxopt.lds_ring.lds_ring_n512_gate(kernel))



def early_weight_loads_n512_allocate(writer, module):
    writer._mxoptN512EarlyWeights = writer.vgprPool.checkOutAligned(64,4,tag='n512 entry weight banks',preventOverflow=False)
    module.add(writer.defineSgpr('MxoptN512Early',1))



def early_weight_loads_n512_issue(writer, kernel, module):
    """Two COL16_4R16 tiles ahead of generic coordinate and LDS setup."""
    reject = Label(writer.labels.getNameInc('MxoptN512EarlyReject'),'')
    module.add(SMovB32(dst=sgpr('MxoptN512Early'),src=0))
    module.add(SWaitCnt(kmcnt=0))
    mapping_word = 6 | kernel['WorkGroupMappingXCC'] << 16
    if kernel['WorkGroupMappingXCC'] != 8: mapping_word |= 0x40000000
    for name,value in (('SizeI',1152),('SizeJ',512),('SizeL',5120),('StrideA0I',5120),('WGM',mapping_word)):
        module.add(SCmpEQU32(src0=sgpr(name),src1=value))
        module.add(SCBranchSCC0(labelName=reject.getLabelName()))
    with writer.allocTmpSgpr(6,alignment=4,tag='n512 entry weight SRD') as lease:
        srd, offset, group = lease.idx,lease.idx+4,lease.idx+5
        early_weight_loads_n512_workgroups(writer,module,'WorkGroup0',group,srd+2,srd)
        module.add(SMulI32(dst=sgpr(offset),src0=sgpr(group),src1=64*5120))
        module.add(SAddU32(dst=sgpr(srd),src0=sgpr('AddressA'),src1=sgpr(offset)))
        module.add(SAddCU32(dst=sgpr(srd+1),src0=sgpr('AddressA+1'),src1=0))
        module.add(SMovB32(dst=sgpr(srd+2),src=64*5120))
        module.add(SMovB32(dst=sgpr(srd+3),src='Srd127_96'))
        address = writer.vgprPool.checkOut(2,tag='n512 entry lane address')
        module.add(VAndB32(dst=vgpr(address),src0=15,src1=vgpr('Serial')))
        module.add(VLShiftLeftB32(dst=vgpr(address),shiftHex=4,src=vgpr(address)))
        module.add(VAndB32(dst=vgpr(address+1),src0=63,src1=vgpr('Serial')))
        module.add(VLShiftRightB32(dst=vgpr(address+1),shiftHex=4,src=vgpr(address+1)))
        module.add(VLShiftLeftB32(dst=vgpr(address+1),shiftHex=8,src=vgpr(address+1)))
        module.add(VAddU32(dst=vgpr(address),src0=vgpr(address),src1=vgpr(address+1)))
        module.add(VLShiftRightB32(dst=vgpr(address+1),shiftHex=6,src=vgpr('Serial')))
        module.add(VMulU32U24(dst=vgpr(address+1),src0=16*5120,src1=vgpr(address+1)))
        module.add(VAddU32(dst=vgpr(address),src0=vgpr(address),src1=vgpr(address+1)))
        for tile in range(2):
            for chunk in range(4):
                module.add(BufferLoadB128(dst=vgpr(writer._mxoptN512EarlyWeights+tile*16+chunk*4,4),vaddr=vgpr(address),saddr=sgpr(srd,4),soffset=0,mubuf=MUBUFModifiers(offen=True,offset12=chunk*1024)))
            module.add(SAddU32(dst=sgpr(srd),src0=sgpr(srd),src1=4096))
            module.add(SAddCU32(dst=sgpr(srd+1),src0=sgpr(srd+1),src1=0))
        writer.vgprPool.checkIn(address)
    module.add(SMovB32(dst=sgpr('MxoptN512Early'),src=1))
    module.add(reject)



def early_weight_loads_n512_workgroups(writer, module, raw, row, token, scratch):
    """Runtime WGM6 maps the 18-by-11 grid in six-token then five-token strips."""
    if mxopt.enabled(writer.states.kernel, 'xcd-grouping') and mxopt.xcd_grouping.xcd_grouping_n512_gate(writer.states.kernel):
        mxopt.xcd_grouping.xcd_grouping_n512_workgroups(writer,module,raw,row,token)
        return
    tail = Label(writer.labels.getNameInc('MxoptN512MapTail'),'')
    done = Label(writer.labels.getNameInc('MxoptN512MapDone'),'')
    module.add(SMovB32(dst=sgpr(scratch),src=sgpr(raw)))
    if writer.states.kernel['WorkGroupMappingXCC'] == 8:
        remapped = Label(writer.labels.getNameInc('MxoptN512XccTail'),'')
        module.add(SCmpGeU32(src0=sgpr(scratch),src1=192))
        module.add(SCBranchSCC1(labelName=remapped.getLabelName()))
        module.add(SLShiftRightB32(dst=sgpr(token),src=sgpr(scratch),shiftHex=3))
        module.add(SAndB32(dst=sgpr(scratch+1),src0=sgpr(scratch),src1=7))
        module.add(SMulI32(dst=sgpr(scratch+1),src0=sgpr(scratch+1),src1=24))
        module.add(SAddU32(dst=sgpr(scratch),src0=sgpr(token),src1=sgpr(scratch+1)))
        module.add(remapped)
    module.add(SCmpGeU32(src0=sgpr(scratch),src1=108))
    module.add(SCBranchSCC1(labelName=tail.getLabelName()))
    module.add(SMulHIU32(dst=sgpr(row),src0=sgpr(scratch),src1="0xaaaaaaab"))
    module.add(SLShiftRightB32(dst=sgpr(row),src=sgpr(row),shiftHex=2))
    module.add(SMulI32(dst=sgpr(token),src0=sgpr(row),src1=6))
    module.add(SSubU32(dst=sgpr(token),src0=sgpr(scratch),src1=sgpr(token)))
    module.add(SBranch(labelName=done.getLabelName()))
    module.add(tail)
    module.add(SSubU32(dst=sgpr(scratch),src0=sgpr(scratch),src1=108))
    module.add(SMulHIU32(dst=sgpr(row),src0=sgpr(scratch),src1="0xcccccccd"))
    module.add(SLShiftRightB32(dst=sgpr(row),src=sgpr(row),shiftHex=2))
    module.add(SMulI32(dst=sgpr(token),src0=sgpr(row),src1=5))
    module.add(SSubU32(dst=sgpr(token),src0=sgpr(scratch),src1=sgpr(token)))
    module.add(SAddU32(dst=sgpr(token),src0=sgpr(token),src1=6))
    module.add(done)





def early_weight_loads_n2048_gate(kernel):
    return (mxopt.variant(kernel,'early-weight-loads') == 'n2048'
        and mxopt.common.common_has_n2048_tile(kernel)
        and mxopt.variant(kernel,'prefetch-lookahead') == 'n2048'
        and mxopt.variant(kernel,'decoupled-weight-waits') == 'n2048')


def early_weight_loads_n2048_capture(writer,module):
    # Reserve before native geometry obtains temporary VGPRs: early load destinations must remain untouched.
    base = writer.vgprPool.checkOutAligned(32,4,tag='N2048 entry weight tiles',preventOverflow=False)
    banks = []
    for bank in range(1):
        tiles = []
        for tile in range(4):
            registers = RegisterTileInfo(writer.vgprPool)
            for offset in range(8): registers.append(base+bank*32+tile*8+offset)
            tiles.append(registers)
        banks.append(tiles)
    writer._mxoptN2048EarlyBanks,writer._mxoptN2048EarlyLease = banks,base
    writer._mxoptN2048EarlyModule = Module('N2048 early weight requests')
    module.add(writer._mxoptN2048EarlyModule)


def early_weight_loads_n2048_allocate(writer,state):
    base = writer.vgprPool.checkOutAligned(32,4,tag='N2048 third weight bank',preventOverflow=False)
    extra = []
    for tile in range(4):
        registers = RegisterTileInfo(writer.vgprPool)
        for offset in range(8): registers.append(base+tile*8+offset)
        extra.append(registers)
    state.update(weight_buffers=writer._mxoptN2048EarlyBanks+[extra,state['emitter'].vgprTilesA],
        weight_lease=(writer._mxoptN2048EarlyLease,base))


def early_weight_loads_n2048_seed(writer,state):
    module = writer._mxoptN2048EarlyModule
    fallback = Label(writer.labels.getNameInc('N2048EarlyWeightGeneric'),'')
    setup_ready=(mxopt.prologue_trim.prologue_trim_n2048_cached_guard(writer,writer.states.kernel,module)
        if mxopt.enabled(writer.states.kernel,'prologue-trim') else None)
    for name,value in [('SizeI',1152),('SizeJ',2048),('SizeL',5120),
            ('StrideA0I',5120),('StrideB1J',5120),('StreamKLocalStart',0),('StreamKLocalEnd',20)]:
        module.add(SCmpEQU32(src0=sgpr(name),src1=value))
        module.add(SCBranchSCC0(labelName=fallback.getLabelName()))
    if setup_ready is not None:module.add(setup_ready)
    module.add(mxopt.preshuffle_to_registers.preshuffle_to_registers_n2048_entry(writer))
    for tile in (0,1):
        state['issue_tile'] = tile
        for group in mxopt.preshuffle_to_registers.preshuffle_to_registers_mt128_gr(state):
            for instruction in group: module.add(instruction)
        module.add(SAddU32(dst=sgpr('SrdA'),src0=sgpr('SrdA'),src1=4096))
        module.add(SAddCU32(dst=sgpr('SrdA+1'),src0=sgpr('SrdA+1'),src1=0))
    module.add(fallback)
