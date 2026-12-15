"""Shape-specific wide row activation copies implementations."""
from tensilelite.Components.Subtile import mxopt
from rocisa.code import Module
from rocisa.container import DSModifiers, MUBUFModifiers, mgpr, sgpr, vgpr
from rocisa.instruction import BufferLoadB128, DSLoadB128, SAddU32, SLShiftLeftB32, SMovB32, SNop, VAddU32, VAndB32, VLShiftLeftAddU32, VLShiftLeftB32, VLShiftRightB32, VMulLOU32, VMulU32U24, VReadfirstlaneB32, VXorB32

# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT


def wide_row_activation_copies_n512_fixed_reads(kernel):
    return (mxopt.variant(kernel,'wide-row-activation-copies') == 'n512'
        and mxopt.variant(kernel,'AIHPBLAS-5999-compact-scales') == 'n512'
        and mxopt.variant(kernel,'activation-lookahead') == 'n512'
        and mxopt.lds_ring.lds_ring_n512_gate(kernel))


def wide_row_activation_copies_n512_allocate(writer, module, state):
    base = writer.vgprPool.checkOut(9,tag='n512 full-row copy addresses',preventOverflow=False)
    state['wide_lease'] = base
    state['wide_gr'] = [base,base+7,base+8]
    state['wide_wave'] = writer.sgprPool.checkOut(1,tag='n512 copy wave LDS offset',preventOverflow=False)
    module.add(VReadfirstlaneB32(dst=sgpr(state['wide_wave']),src=vgpr('Serial')))
    module.add(SLShiftLeftB32(dst=sgpr(state['wide_wave']),shiftHex=4,src=sgpr(state['wide_wave'])))
    state['wide_lr'] = [[base+1,base+2],[base+3,base+4]]
    p,q = base+5,base+6
    module.add(VAndB32(dst=vgpr(p),src0=15,src1=vgpr('Serial')))
    module.add(VAndB32(dst=vgpr(q),src0=63,src1=vgpr('Serial')))
    module.add(VLShiftRightB32(dst=vgpr(q),shiftHex=4,src=vgpr(q)))
    for half in range(2):
        for chunk in range(2):
            address=state['wide_lr'][half][chunk]
            module.add(VAddU32(dst=vgpr(address),src0=half*8+chunk*4,src1=vgpr(q)))
            module.add(VXorB32(dst=vgpr(address),src0=vgpr(address),src1=vgpr(p)))
            module.add(VLShiftLeftB32(dst=vgpr(address),shiftHex=4,src=vgpr(address)))
            module.add(VLShiftLeftAddU32(dst=vgpr(address),src0=vgpr(p),shiftHex=8,src1=vgpr(address)))
    module.add(VLShiftRightB32(dst=vgpr(base),shiftHex=6,src=vgpr('Serial')))
    module.add(VLShiftLeftAddU32(dst=vgpr(q),src0=vgpr(base),shiftHex=2,src1=vgpr(q)))
    module.add(VXorB32(dst=vgpr(base),src0=vgpr(p),src1=vgpr(q)))
    module.add(VLShiftLeftB32(dst=vgpr(base),shiftHex=4,src=vgpr(base)))
    module.add(VMulLOU32(dst=vgpr(q),src0=sgpr('StrideB1J'),src1=vgpr(q)))
    module.add(VAddU32(dst=vgpr(base),src0=vgpr(q),src1=vgpr(base)))
    module.add(VMulLOU32(dst=vgpr(q),src0=16,src1=sgpr('StrideB1J')))
    for group in (1,2):module.add(VAddU32(dst=vgpr(state['wide_gr'][group]),src0=vgpr(q),src1=vgpr(state['wide_gr'][group-1])))
    if wide_row_activation_copies_n512_fixed_reads(writer.states.kernel):
        # Reuse native LR address slots that the wide/compact owner bypasses.
        registers=state['read_bases']['B']+state['read_bases']['SA']+[state['weight_address'][1]]
        state['wide_fixed_lr']=[registers[:2],registers[2:]]
        native=list(writer.states.a.tileInfo.sharedVgprLROffset)+list(writer.states.b.tileInfo.sharedVgprLROffset)
        assert len(native)==4
        state['wide_last_lr']=[native[:2],native[2:]]
        for frames,origin in ((state['wide_fixed_lr'],61440),(state['wide_last_lr'],122880)):
            for half in range(2):
                for source,destination in zip(state['wide_lr'][half],frames[half]):
                    module.add(VAddU32(dst=vgpr(destination),src0=origin,src1=vgpr(source)))


def wide_row_activation_copies_n512_issue(writer, state, tile):
    groups=[]
    for group in range(3):
        groups.append([SAddU32(dst=mgpr(0),src0=sgpr(state['wide_wave']),src1=tile%state['stage_count']*12288+group*4096),
            SNop(0),BufferLoadB128(dst=None,vaddr=vgpr(state['wide_gr'][group]),saddr=sgpr('SrdB',4),soffset=0,mubuf=MUBUFModifiers(offen=True,lds=True))])
    return groups


def wide_row_activation_copies_n512_reads(scheduler, writer, state, tile, half):
    module=Module('n512 full-row native operand reads')
    reads=[]
    placement=scheduler._partitions[0][half].mfma
    address=state['wide_lease']+5
    stage=tile%state['stage_count']
    for chunk,source in enumerate(state['wide_lr'][half]):
        origin=0
        if 'wide_fixed_lr' in state:
            address=source
            if stage>=5:
                address=state['wide_fixed_lr'][half][chunk]
                origin=61440
            if stage==10:
                address=state['wide_last_lr'][half][chunk]
                origin=122880
        else:
            address=state['wide_lease']+5
            origin=stage*12288
            module.add(VAddU32(dst=vgpr(address),src0=origin,src1=vgpr(source)))
        for group in range(3):
            offset=stage*12288+group*4096-origin
            assert 0<=offset<65536
            index=placement.vgpr_tile_maps['B'][0][group]
            bank=list(scheduler._emitter.vgprTilesB[index])
            read=DSLoadB128(dst=vgpr(bank[chunk*4],4),src=vgpr(address),ds=DSModifiers(offset=offset))
            if 'wide_last_lr' in state:reads.append(read)
            else:module.add(read)
    if reads:
        for group in range(3):
            for chunk in range(2):module.add(reads[chunk*3+group])
    return module




def wide_row_activation_copies_n2048_gate(kernel):
    return (mxopt.variant(kernel,'wide-row-activation-copies') == 'n2048'
        and mxopt.common.common_has_n2048_tile(kernel)
        and mxopt.variant(kernel,'lds-ring') == 'n2048'
        and mxopt.variant(kernel,'scale-preload') == 'n2048')


def wide_row_activation_copies_n2048_gr(scheduler,writer,module,tile,bases):
    address=writer.states.b.tileInfo.sharedVgprGROffset[0]
    if tile == 0:
        module.add(VLShiftRightB32(dst=vgpr(address+1),shiftHex=6,src=vgpr('Serial')))
        module.add(SNop(1));module.add(VReadfirstlaneB32(dst=sgpr(bases+2),src=vgpr(address+1)))
        module.add(SLShiftLeftB32(dst=sgpr(bases+2),shiftHex=10,src=sgpr(bases+2)))
        module.add(VLShiftLeftB32(dst=vgpr(address+1),shiftHex=2,src=vgpr(address+1)))
        module.add(VAndB32(dst=vgpr(address+2),src0=63,src1=vgpr('Serial')))
        module.add(VLShiftRightB32(dst=vgpr(address+2),shiftHex=4,src=vgpr(address+2)))
        module.add(VAddU32(dst=vgpr(address+1),src0=vgpr(address+1),src1=vgpr(address+2)))
        module.add(VAndB32(dst=vgpr(address+2),src0=15,src1=vgpr('Serial')))
        module.add(VXorB32(dst=vgpr(address+2),src0=vgpr(address+2),src1=vgpr(address+1)))
        module.add(VLShiftLeftB32(dst=vgpr(address+2),shiftHex=4,src=vgpr(address+2)))
        module.add(VMulU32U24(dst=vgpr(address),src0=5120,src1=vgpr(address+1)))
        module.add(VAddU32(dst=vgpr(address),src0=vgpr(address),src1=vgpr(address+2)))
        module.add(VAddU32(dst=vgpr(address+1),src0=16*5120,src1=vgpr(address)))
        module.add(SMovB32(dst=sgpr(bases),src=32*5120))
        module.add(SMovB32(dst=sgpr(bases+1),src=64*5120))
    groups=[]
    for block in range(6):
        group=Module('whole-K four-row activation DMA')
        group.add(SAddU32(dst=mgpr(0),src0=sgpr(bases+2),src1=tile%4*24576+block*4096))
        group.add(SNop(0))
        group.add(BufferLoadB128(dst=None,vaddr=vgpr(address+block%2),saddr=sgpr('SrdB',4),soffset=sgpr(bases+block//2-1) if block>=2 else 0,mubuf=MUBUFModifiers(offen=True,lds=True)))
        groups.append(group)
    return groups


def wide_row_activation_copies_n2048_lr(emitter,module,tile,addresses):
    if mxopt.enabled(emitter.kernel,'lds-ring') and mxopt.lds_ring.lds_ring_n2048_fixed_addresses_gate(emitter.kernel):
        return mxopt.lds_ring.lds_ring_n2048_fixed_activation(emitter,module,tile)
    p=emitter.writer._mxoptN2048WeightAddress+1;q=p+1
    module.add(VAndB32(dst=vgpr(p),src0=15,src1=vgpr('Serial')))
    module.add(VAndB32(dst=vgpr(q),src0=63,src1=vgpr('Serial')))
    module.add(VLShiftRightB32(dst=vgpr(q),shiftHex=4,src=vgpr(q)))
    for index in range(4):
        module.add(VAddU32(dst=vgpr(addresses+index),src0=(index//2)*8+(index%2)*4,src1=vgpr(q)))
        module.add(VXorB32(dst=vgpr(addresses+index),src0=vgpr(addresses+index),src1=vgpr(p)))
        module.add(VLShiftLeftB32(dst=vgpr(addresses+index),shiftHex=4,src=vgpr(addresses+index)))
    module.add(VLShiftLeftB32(dst=vgpr(p),shiftHex=8,src=vgpr(p)))
    for index in range(4):
        module.add(VAddU32(dst=vgpr(addresses+index),src0=vgpr(addresses+index),src1=vgpr(p)))
        module.add(VAddU32(dst=vgpr(addresses+index),src0=tile%4*24576,src1=vgpr(addresses+index)))
    for half in range(2):
        for group in range(6):
            target=list(emitter.vgprTilesB[half*6+group])
            for chunk in range(2):
                module.add(DSLoadB128(dst=vgpr(target[chunk*4],4),src=vgpr(addresses+half*2+chunk),ds=DSModifiers(offset=group*4096)))
