# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Native AIHPBLAS-5998-preshuffle emission hooks."""
from rocisa.container import vgpr, mgpr, MUBUFModifiers, sgpr
from rocisa.instruction import VLShiftLeftB32, VLShiftRightB32, VMulLOU32, VAddU32, SMovB32, SNop, BufferLoadB128, SAndB32, SLShiftLeftB32, SLShiftRightB32, SAddU32, SMulI32, VAndB32, VMulU32U24, SAddCU32

from tensilelite.Components.Subtile import mxopt




from rocisa.code import Module

def aihpblas_5998_preshuffle_reject_incompatible_weight_layout(printRejectionReason, state):
    # Import cycle: Solution -> mxopt.common -> Solution.
    from tensilelite.SolutionStructs.Solution import reject
    reject(state,printRejectionReason,"AIHPBLAS-5998-preshuffle requires native one-wave activation-lookahead and COL16_4R16 host weights")
    return True

def aihpblas_5998_preshuffle_weight_panel_records(mt0, kernel):
    records=mt0*mxopt.common.common_exact_shape_k(kernel)
    return records

def aihpblas_5998_preshuffle_map_n128_weight_rows(module, raw, row, token):
    module.add(SAndB32(dst=sgpr(row),src0=sgpr(raw),src1=7))
    module.add(SLShiftLeftB32(dst=sgpr(row),src=sgpr(row),shiftHex=5))
    module.add(SLShiftRightB32(dst=sgpr(token),src=sgpr(raw),shiftHex=3))
    module.add(SAddU32(dst=sgpr(row),src0=sgpr(row),src1=sgpr(token)))
    module.add(SAndB32(dst=sgpr(token),src0=sgpr(row),src1=1))
    module.add(SLShiftRightB32(dst=sgpr(row),src=sgpr(row),shiftHex=1))

def aihpblas_5998_preshuffle_weight_half_offset(offsetK):
    offsetK *= 16
    return offsetK

def aihpblas_5998_preshuffle_n512_gate(kernel):
    pt = kernel['ProblemType']
    return (kernel.get('MxDescriptorM') == 1152 and kernel.get('MxDescriptorN') == 512
        and kernel['ISA'] == (9, 5, 0) and kernel['DepthU'] == 256
        and kernel['MIWaveTile'] == [1, 3] and kernel['MIWaveGroup'] == [4, 1]
        and pt['TransposeA'] and not pt['TransposeB'] and pt['DataType'].isFloat8())


def aihpblas_5998_preshuffle_n512_offset(colBytes, colId, module, rowId, temporary, writer):
    """Map the original per-wave row/K fragments into COL16_4R16."""
    extra = writer.vgprPool.checkOut(1, tag='mxopt n512 shuffled row panel')
    module.add(VAndB32(dst=vgpr(temporary), src0=15, src1=vgpr(rowId)))
    module.add(VLShiftLeftB32(dst=vgpr(temporary), shiftHex=4, src=vgpr(temporary)))
    module.add(VLShiftRightB32(dst=vgpr(extra), shiftHex=4, src=vgpr(rowId)))
    module.add(VMulLOU32(dst=vgpr(extra), src0=sgpr('StrideA0I'), src1=vgpr(extra)))
    module.add(VLShiftLeftB32(dst=vgpr(extra), shiftHex=4, src=vgpr(extra)))
    module.add(VAddU32(dst=vgpr(temporary), src0=vgpr(temporary), src1=vgpr(extra)))
    module.add(VLShiftLeftB32(dst=vgpr(colBytes), shiftHex=8, src=vgpr(colId)))
    writer.vgprPool.checkIn(extra)


def aihpblas_5998_preshuffle_build_weight_byte_offset(colBytes, colId, module, rowId, tmpVgpr, writer):
    if aihpblas_5998_preshuffle_n512_gate(writer.states.kernel):
        return aihpblas_5998_preshuffle_n512_offset(colBytes, colId, module, rowId, tmpVgpr, writer)
    if mxopt.common.common_uses_two_wave_layout(writer.states.kernel) or mxopt.common.common_has_n2048_tile(writer.states.kernel):
      extra=writer.vgprPool.checkOut(1,tag='mxfp8ShuffledWave')
      module.add(VAndB32(dst=vgpr(tmpVgpr),src0=15,src1=vgpr(rowId)))
      module.add(VLShiftLeftB32(dst=vgpr(tmpVgpr),shiftHex=4,src=vgpr(tmpVgpr)))
      module.add(VLShiftRightB32(dst=vgpr(extra),shiftHex=4,src=vgpr(rowId)))
      module.add(VMulU32U24(dst=vgpr(extra),src0=16*mxopt.common.common_exact_shape_k(writer.states.kernel),src1=vgpr(extra)))
      module.add(VAddU32(dst=vgpr(tmpVgpr),src0=vgpr(tmpVgpr),src1=vgpr(extra)))
      writer.vgprPool.checkIn(extra)
    else:
      module.add(VLShiftLeftB32(dst=vgpr(tmpVgpr),shiftHex=4,src=vgpr(rowId),comment="COL16_4R16 row"))
    module.add(VLShiftLeftB32(dst=vgpr(colBytes),shiftHex=8,src=vgpr(colId),comment="COL16_4R16 K fragment"))



def aihpblas_5998_preshuffle_can_reject_incompatible_weight_layout(printRejectionReason, state):
    if (aihpblas_5998_preshuffle_n512_gate(state)
            and mxopt.variant(state, "AIHPBLAS-5998-preshuffle") == "n512"):
        return False
    if mxopt.variant(state, "AIHPBLAS-5998-preshuffle") in ("mt128", "mt16", "splitk128", "n32", "n2048"):
        return False
    """Select the reject incompatible weight layout path."""
    return (mxopt.enabled(
        state,
        'AIHPBLAS-5998-preshuffle',
        exclude_variants=('mt16',),
    ) and (not (not state['ProblemType'].get('SwizzleTensorA', False) and (mxopt.enabled(
            state,
            'activation-lookahead',
        ) and state['MIWaveGroup'] == [1, 1] or ((mxopt.common.common_uses_two_wave_layout(state)) and state['MIWaveGroup'] == [2, 1] and mxopt.enabled(
            state,
            'scale-preload',
        )))))) and mxopt.aihpblas_5998_preshuffle.aihpblas_5998_preshuffle_reject_incompatible_weight_layout(
            printRejectionReason,
            state,
        )


def aihpblas_5998_preshuffle_can_build_weight_byte_offset(tc):
    """Select the build weight byte offset path."""
    return tc == 'A'


def aihpblas_5998_preshuffle_can_weight_half_offset(tileInfo):
    """Select the weight half offset path."""
    return tileInfo.tc == 'A'


def aihpblas_5998_preshuffle_mt128_addresses(module, state):
    address, wave, tmp = state['shuffle']
    module.add(VAndB32(dst=vgpr(address), src0=63, src1=vgpr('Serial')))
    module.add(VLShiftLeftB32(dst=vgpr(address), shiftHex=4, src=vgpr(address)))
    module.add(VLShiftRightB32(dst=vgpr(wave), shiftHex=6, src=vgpr('Serial')))
    module.add(VLShiftLeftB32(dst=vgpr(tmp), shiftHex=12, src=vgpr(wave)))
    ti = state['emitter'].tileInfoMap['A']
    module.add(VAddU32(dst=vgpr(ti.sharedVgprLROffset[0]), src0=vgpr(address), src1=vgpr(tmp)))
    module.add(VAddU32(dst=vgpr(ti.sharedVgprLROffset[1]), src0=1024, src1=vgpr(ti.sharedVgprLROffset[0])))
    module.add(VMulLOU32(dst=vgpr(tmp), src0=sgpr('StrideA0I'), src1=vgpr(wave)))
    module.add(VLShiftLeftB32(dst=vgpr(tmp), shiftHex=5, src=vgpr(tmp)))
    module.add(VAddU32(dst=vgpr(address), src0=vgpr(address), src1=vgpr(tmp)))
    module.add(SMovB32(dst=sgpr(state['second_group']), src=16*6144))


def aihpblas_5998_preshuffle_mt128_gr(base, state):
    groups = []
    for group in range(2):
        for half in range(2):
            for chunk in range(2):
                # DMA adds the 12-bit immediate to M0, so subtract the
                # source half offset when placing the second K half in LDS.
                lds_offset = group*2048 + half*16384 - half*2048
                groups.append([
                    SAddU32(dst=mgpr(0), src0=sgpr(base), src1=lds_offset),
                    SNop(0),
                    BufferLoadB128(dst=None, vaddr=vgpr(state['shuffle'][0]), saddr=sgpr('SrdA', 4),
                        soffset=0 if group == 0 else sgpr(state['second_group']),
                        mubuf=MUBUFModifiers(offen=True, nt=True, lds=True,
                            offset12=half*2048+chunk*1024)),
                ])
    return groups




def aihpblas_5998_preshuffle_mt16_gate(kernel):
    return mxopt.variant(kernel,'AIHPBLAS-5998-preshuffle') == 'mt16' and mxopt.common.common_mt16_config(kernel)


def aihpblas_5998_preshuffle_mt16_weights(writer, kernel, tile):
    groups=[]
    for index in range(16):
        group=Module('MT16 preshuffled LDS weight request')
        group.add(SMovB32(dst=mgpr(0),src=(tile%2)*34816+(index//4)*4096))
        group.add(SNop(0))
        group.add(BufferLoadB128(dst=None,vaddr=vgpr(1),saddr=sgpr(60,4),soffset=0,
            mubuf=MUBUFModifiers(offen=True,nt=True,lds=True,offset12=(index%4)*1024)))
        if index%4==3:
            group.add(SAddU32(dst=sgpr(60),src0=sgpr(60),src1=4096))
            group.add(SAddCU32(dst=sgpr(61),src0=sgpr(61),src1=0))
        groups.append(group)
    return groups


def aihpblas_5998_preshuffle_mt16_loop(writer,kernel):
    if mxopt.variant(kernel,'preshuffle-to-registers') == 'mt16':
        return mxopt.preshuffle_to_registers.preshuffle_to_registers_mt16_loop(writer,kernel)
    return mxopt.common.common_mt16_loop(writer,kernel,aihpblas_5998_preshuffle_mt16_weights,False)
def aihpblas_5998_preshuffle_n32_gate(kernel):
    return (mxopt.variant(kernel,"AIHPBLAS-5998-preshuffle") == "n32"
        and mxopt.last_arrival_splitk.last_arrival_splitk_n32_gate(kernel))


def aihpblas_5998_preshuffle_splitk128_gate(kernel):
    if aihpblas_5998_preshuffle_n32_gate(kernel):
        return True
    return (mxopt.variant(kernel,"AIHPBLAS-5998-preshuffle") == "splitk128"
        and mxopt.last_arrival_splitk.last_arrival_splitk_gate(kernel))


def aihpblas_5998_preshuffle_splitk128_global(module, scheduler, state):
    ti = scheduler._emitter.tileInfoMap["A"]
    address = ti.sharedVgprGROffset[0]
    module.add(VAndB32(dst=vgpr(address),src0=63,src1=vgpr("Serial")))
    module.add(VLShiftLeftB32(dst=vgpr(address),src=vgpr(address),shiftHex=4))
    module.add(SLShiftLeftB32(dst=sgpr("LocalWriteBaseAddrA"),src=sgpr(state["wave"]),shiftHex=11))
    module.add(SMulI32(dst=sgpr(state["shuffle_stride"]),src0=sgpr("StrideA0I"),src1=1 if state.get("n32") else sgpr(state["wave"])))
    module.add(SLShiftLeftB32(dst=sgpr(state["shuffle_stride"]),src=sgpr(state["shuffle_stride"]),shiftHex=4))


def aihpblas_5998_preshuffle_splitk128_local(module, scheduler, state):
    offsets = scheduler._emitter.tileInfoMap["A"].sharedVgprLROffset
    scratch = state["lr"]["A"][0]
    module.add(VAndB32(dst=vgpr(scratch),src0=1,src1=sgpr(state["wave"])))
    module.add(VLShiftLeftB32(dst=vgpr(scratch),src=vgpr(scratch),shiftHex=12))
    module.add(VAndB32(dst=vgpr(offsets[0]),src0=63,src1=vgpr("Serial")))
    module.add(VLShiftLeftB32(dst=vgpr(offsets[0]),src=vgpr(offsets[0]),shiftHex=4))
    module.add(VAddU32(dst=vgpr(offsets[0]),src0=vgpr(offsets[0]),src1=vgpr(scratch)))
    module.add(VAddU32(dst=vgpr(offsets[1]),src0=1024,src1=vgpr(offsets[0])))


def aihpblas_5998_preshuffle_splitk128_gr(scheduler, state):
    ti = scheduler._emitter.tileInfoMap["A"]
    if state.get("n32"):
        return [[SAddU32(dst=mgpr(0),src0=sgpr(state["base"]["A"]),src1=(chunk//4+chunk%4//2)*2048),
            SNop(0),BufferLoadB128(dst=None,vaddr=vgpr(ti.sharedVgprGROffset[0]),saddr=sgpr("SrdA",4),
                soffset=0 if chunk<4 else sgpr(state["shuffle_stride"]),
                mubuf=MUBUFModifiers(offen=True,nt=True,lds=True,offset12=chunk%4*1024))]
            for chunk in range(8)]
    return [[SAddU32(dst=mgpr(0),src0=sgpr(state["base"]["A"]),src1=0 if chunk<2 else 6144),
        SNop(0),BufferLoadB128(dst=None,vaddr=vgpr(ti.sharedVgprGROffset[0]),saddr=sgpr("SrdA",4),
            soffset=sgpr(state["shuffle_stride"]),mubuf=MUBUFModifiers(offen=True,nt=True,lds=True,offset12=chunk*1024))]
        for chunk in range(4)]
