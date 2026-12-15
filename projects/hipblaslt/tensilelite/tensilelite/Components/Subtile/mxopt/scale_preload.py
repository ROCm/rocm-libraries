# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Native scale-preload emission hooks."""
from rocisa.code import TextBlock, Module
from rocisa.instruction import VAndB32, VLShiftRightB32, VReadfirstlaneB32, SMulI32, SMovB32, BufferLoadB32
from rocisa.container import DSModifiers
from rocisa.instruction import DSLoadB32
from rocisa.instruction import SAddCU32, SAddU32, SCmpEQU32, SCSelectB32
from rocisa.instruction import SLShiftLeftB32, SLShiftRightB32, SAndB32
from rocisa.instruction import SCmpLtU32, SMinU32, SSubU32

from rocisa.container import MUBUFModifiers, mgpr, sgpr, vgpr
from rocisa.instruction import BufferLoadB128, SNop, VAddU32, VLShiftLeftB32, VMulU32U24
from tensilelite.Components.Subtile import mxopt


from tensilelite.Components.Subtile.mxopt.common import common_lds_offset

def scale_preload_reject_missing_compact_scales(printRejectionReason, state):
    # Import cycle: Solution -> mxopt.common -> Solution.
    from tensilelite.SolutionStructs.Solution import reject
    reject(state,printRejectionReason,"scale-preload requires native compact scales")
    return True

def scale_preload_add_scale_wave_offset(module, wave, writer):
    sb=writer.states.mxsb.tileInfo.sharedVgprLROffset[0]
    module.add(VAddU32(dst=vgpr(sb),src0=vgpr(sb),src1=vgpr(wave)))

def scale_preload_load_n128_activation_scales(m, st, v, writer):
    m.add(VLShiftLeftB32(dst=vgpr(v),shiftHex=2,src=vgpr(v)))
    m.add(VMulU32U24(dst=vgpr(v+1),src0=1280,src1=vgpr(v+1)))
    m.add(VAddU32(dst=vgpr(v),src0=vgpr(v),src1=vgpr(v+1)))
    m.add(SLShiftLeftB32(dst=sgpr(st.idx+1),src=sgpr(st.idx),shiftHex=11))
    m.add(SAddU32(dst=mgpr(0),src0=sgpr(st.idx+1),src1=common_lds_offset(writer,"MXSB")))
    m.add(SNop(0))
    for off in (0,1024):
        m.add(BufferLoadB128(dst=None,vaddr=vgpr(v),saddr=sgpr(writer.sgprs["SrdMXSB"],4),soffset=0,mubuf=MUBUFModifiers(offen=True,lds=True,offset12=off)))
        writer._mxfp8PreloadedRequests.append(("SB",0,0))

def scale_preload_scale_panel_stride(size):
    size=max(size,2048)
    return size

def scale_preload_place_m8192_stage_layout(kernel, layout, writer):
    stages=mxopt.common.common_k_stages(kernel)
    writer._mxfp8ExactLdsOffsets={"A":(stages+1)*8192,"B":8192,"MXSA":4096,"MXSB":0}
    writer._mxfp8ExactABStageStride=8192
    kernel["LdsNumBytes"]=max(int(layout.totalSize*kernel["NumLdsBlk"]),(2*stages+1)*8192)

def scale_preload_place_n128_stage_layout(kernel, writer):
    writer._mxfp8ExactLdsOffsets={"A":98304,"B":16384,"MXSA":4096,"MXSB":0}
    writer._mxfp8ExactABStageStride=8192
    writer._mxfp8ExactBStageStride=16384
    kernel["LdsNumBytes"]=max(kernel["LdsNumBytes"],139264)

def scale_preload_scale_panel_read_offset(kGroupIdx, scaleGroupIdx):
    dsOffset=scaleGroupIdx*2048+kGroupIdx*256
    return dsOffset



def scale_preload_validate_dependencies(printRejectionReason, state):
    if mxopt.variant(state,"scale-preload") in {"splitk128", "n32"}:
        return False
    """Select the reject missing compact scales path."""
    if mxopt.variant(state, "scale-preload") == "n512":
        return False
    return (mxopt.enabled(
        state,
        'scale-preload',
    ) and (not mxopt.enabled(
        state,
        'AIHPBLAS-5999-compact-scales',
    ))) and not scale_preload_n2048_gate(state) and mxopt.scale_preload.scale_preload_reject_missing_compact_scales(
            printRejectionReason,
            state,
        )


def scale_preload_can_scale_panel_stride(tileInfo):
    """Select the scale panel stride path."""
    return tileInfo.tc == 'MXSB'






def scale_preload_can_scale_panel_read_offset(tensor, self):
    """Select the scale panel read offset path."""
    return tensor == 'SB' and mxopt.common.common_has_n128_output(self.kernel) and getattr(self, '_mxfp8WholeK', False)


def scale_preload_add_scale_wave_offset_applies(writer):
    """Select add scale wave offset for this schedule."""
    return mxopt.common.common_has_n32_output(writer.states.kernel)


def scale_preload_mt128_panel(writer,read_address,origin=66560):
    scale_preload_module=Module('scale_preload_mt128_panel')
    scale_preload_module.add(SMovB32(dst=sgpr('SrdMXSB'),src=sgpr('AddressMXSB')))
    scale_preload_module.add(SMovB32(dst=sgpr('SrdMXSB+1'),src=sgpr('AddressMXSB+1')))
    scale_preload_v=writer.vgprPool.checkOut(2,tag='scale_preload_mt128_panel_address')
    with writer.allocTmpSgpr(2,tag='scale_preload_mt128_panel_wave') as scale_preload_s:
        if not mxopt.common.common_mt128_panel_wave(writer, scale_preload_module, scale_preload_s.idx):
            scale_preload_module.add(VLShiftRightB32(dst=vgpr(scale_preload_v+1),shiftHex=6,src=vgpr('Serial')))
            scale_preload_module.add(SNop(1))
            scale_preload_module.add(VReadfirstlaneB32(dst=sgpr(scale_preload_s.idx),src=vgpr(scale_preload_v+1)))
        scale_preload_module.add(SMulI32(dst=sgpr(scale_preload_s.idx),src0=sgpr(scale_preload_s.idx),src1=1536))
        scale_preload_module.add(VAndB32(dst=vgpr(scale_preload_v),src0=63,src1=vgpr('Serial')))
        scale_preload_module.add(VLShiftLeftB32(dst=vgpr(scale_preload_v),shiftHex=2,src=vgpr(scale_preload_v)))
        scale_preload_module.add(SMovB32(dst=sgpr('SrdMXSB+2'),src=6144))
        for scale_preload_i in range(6):
            scale_preload_module.add(SAddU32(dst=mgpr(0),src0=sgpr(scale_preload_s.idx),src1=origin+scale_preload_i*256))
            scale_preload_module.add(SAddU32(dst=sgpr(scale_preload_s.idx+1),src0=sgpr(scale_preload_s.idx),src1=scale_preload_i*256))
            scale_preload_module.add(BufferLoadB32(dst=None,vaddr=vgpr(scale_preload_v),saddr=sgpr('SrdMXSB',4),soffset=sgpr(scale_preload_s.idx+1),mubuf=MUBUFModifiers(offen=True,lds=True)))
        scale_preload_module.add(VAddU32(dst=vgpr(read_address),src0=origin,src1=vgpr(scale_preload_v)))
    writer.vgprPool.checkIn(scale_preload_v)
    return scale_preload_module



def scale_preload_mt128_read(module, state):
    destination = list(state['emitter'].vgprTilesSB[0])[0]
    module.add(DSLoadB32(dst=vgpr(destination),src=vgpr(state['sb_panel_address']),
        ds=DSModifiers(offset=state['current_tile']*256)))


def scale_preload_mt128_m0_has_scalar_gap(kernel, next_instruction):
    # The SB-panel soffset add supplies the required cycle after its M0 add.
    return (mxopt.enabled(kernel, 'scale-preload')
        and mxopt.common.common_has_m25600_n32_output(kernel)
        and isinstance(next_instruction, SAddU32)
        and next_instruction.dst.regType == 's')



def scale_preload_n512_panels(writer, module, state):
    """Copy the two complete 5120-byte swizzle groups once per workgroup."""
    temporary = writer.vgprPool.checkOut(1, tag='n512 scale panel copy')
    module.add(VLShiftLeftB32(dst=vgpr(temporary),shiftHex=4,src=vgpr('Serial')))
    with writer.allocTmpSgpr(6,alignment=4,tag='n512 scale panel SRD') as lease:
        srd,offset,limit = lease.idx,lease.idx+4,lease.idx+5
        for tensor,origin in (('MXSA',135168),('MXSB',147456)):
            module.add(SMovB32(dst=sgpr(srd),src=sgpr('Srd'+tensor)))
            module.add(SMovB32(dst=sgpr(srd+1),src=sgpr('Srd'+tensor+'+1')))
            module.add(SMovB32(dst=sgpr(limit),src=10240))
            if tensor == 'MXSB':
                module.add(SCmpEQU32(src0=sgpr('WorkGroup1'),src1=10))
                module.add(SCSelectB32(dst=sgpr(limit),src0=5120,src1=sgpr(limit)))
            compact = tensor=='MXSA' and mxopt.enabled(writer.states.kernel,'AIHPBLAS-5999-compact-scales')
            if compact:
                module.add(SMovB32(dst=sgpr(limit),src=320))
                module.add(SMulI32(dst=sgpr(offset),src0=sgpr('WorkGroup0'),src1=320))
                module.add(SAddU32(dst=sgpr(srd),src0=sgpr('AddressMXSA'),src1=sgpr(offset)))
                module.add(SAddCU32(dst=sgpr(srd+1),src0=sgpr('AddressMXSA+1'),src1=0))
            module.add(SMovB32(dst=sgpr(srd+2),src=sgpr(limit)))
            module.add(SMovB32(dst=sgpr(srd+3),src='Srd127_96'))
            module.add(VReadfirstlaneB32(dst=sgpr(limit),src=vgpr('Serial')))
            module.add(SLShiftLeftB32(dst=sgpr(limit),shiftHex=4,src=sgpr(limit)))
            for part in range(1 if compact else 3):
                module.add(SAddU32(dst=mgpr(0),src0=sgpr(limit),src1=origin+part*4096))
                module.add(SMovB32(dst=sgpr(offset),src=part*4096))
                module.add(BufferLoadB128(dst=None,vaddr=vgpr(temporary),saddr=sgpr(srd,4),soffset=sgpr(offset),mubuf=MUBUFModifiers(offen=True,lds=True)))
    # The first activation publication also retires these older panel loads.
    writer.vgprPool.checkIn(temporary)


def scale_preload_n512_address(writer, module, state, tensor, source, destination, tile):
    origin = 135168 if tensor == 'SA' else 147456
    native = 28672 if tensor == 'SA' else 32768
    fixed = mxopt.variant(writer.states.kernel,'scale-preload')=='n512'
    if not fixed or tile==0:
        module.add(VAddU32(dst=vgpr(destination),src0=origin-native+(0 if fixed else tile*256),src1=vgpr(source)))
    if fixed:state['fixed_scale_panels']=True
    if tensor == 'SA' and fixed and tile==0:
        state['sa_shift']=state['write_bases']['SA']
        module.add(VReadfirstlaneB32(dst=sgpr(state['sa_shift']),src=vgpr('Serial')))
        module.add(SAndB32(dst=sgpr(state['sa_shift']),src0=sgpr(state['sa_shift']),src1=64))
        module.add(SLShiftRightB32(dst=sgpr(state['sa_shift']),src=sgpr(state['sa_shift']),shiftHex=3))
    if tensor == 'SA' and (not fixed or tile==0):
        scratch = state['weight_address'][1]
        module.add(VLShiftRightB32(dst=vgpr(scratch),shiftHex=7,src=vgpr('Serial')))
        module.add(VMulU32U24(dst=vgpr(scratch),src0=4864,src1=vgpr(scratch)))
        module.add(VAddU32(dst=vgpr(destination),src0=vgpr(scratch),src1=vgpr(destination)))


def scale_preload_n32_panel(writer, state):
    """Use the unused weight LDS for two complete split scale planes."""
    from rocisa.instruction import SMovB32, SNop, BufferLoadB128, VLShiftLeftB32
    from rocisa.container import vgpr, sgpr, mgpr, MUBUFModifiers
    module = Module("scale-preload N32 whole split planes")
    address = state["lr"]["SA"][0]
    module.add(VLShiftLeftB32(dst=vgpr(address),src=vgpr("Serial"),shiftHex=4))
    for tensor, origin in (("MXSA",0),("MXSB",2048)):
        srd = writer.sgprs["Srd"+tensor]
        module.add(SMovB32(dst=sgpr(srd+2),src=state["iterations"]*256))
        for offset in (0,1024):
            module.add(SMovB32(dst=mgpr(0),src=origin))
            module.add(SNop(0))
            module.add(BufferLoadB128(dst=None,vaddr=vgpr(address),saddr=sgpr(srd,4),soffset=0,
                mubuf=MUBUFModifiers(offen=True,lds=True,offset12=offset)))
    return list(module.flatitems())


def scale_preload_splitk128_panel(writer, state):
    if mxopt.aihpblas_5999_compact_scales.aihpblas_5999_compact_scales_fixed_variant(writer.states.kernel):
        compact = mxopt.aihpblas_5999_compact_scales.aihpblas_5999_compact_scales_split_panel(writer, state)
        mxopt.aihpblas_5999_compact_scales.aihpblas_5999_compact_scales_activation_panel(writer, compact, state)
        return list(compact.flatitems())
    if state.get("n32"):
        return scale_preload_n32_panel(writer,state)
    wave,srd,row,origin = state['wave'],state['base']['B'],state['count'],state['base']['A']
    stages = state['iterations']
    span = stages*256
    address = state['lr']['SA'][0]
    a,b = writer.sgprs['SrdMXSA'],writer.sgprs['SrdMXSB']
    shared = (mxopt.prologue_trim.prologue_trim_splitk128_shared_scale_srd(writer)
        if mxopt.enabled(writer.states.kernel,"prologue-trim") else None)
    if shared is None:
        lines = [f's_cmp_lt_u32 s{wave}, 2']
        lines += [f's_cselect_b32 s{srd+i}, s{a+i}, s{b+i}' for i in range(4)]
    else:
        srd, lines = shared, []
    lines += [f's_and_b32 s{row}, 1, s{wave}',f's_mul_i32 s{row}, s{row}, 5120',
        f's_mul_i32 s{origin}, s{wave}, {span}',f's_add_u32 s{origin}, 101376, s{origin}',
        f'v_and_b32 v{address}, 63, v[vgprSerial]',f'v_lshlrev_b32 v{address}, 4, v{address}',
        f's_mov_b32 m0, s{origin}','s_nop 0',
        f'buffer_load_dwordx4 v{address}, s[{srd}:{srd+3}], s{row} offen offset:0 lds']
    if stages == 5:
        lines += [f'v_lshrrev_b32 v{address}, 2, v{address}', f's_mov_b32 m0, s{origin}','s_nop 0',
            f'buffer_load_dword v{address}, s[{srd}:{srd+3}], s{row} offen offset:1024 lds']
    return [TextBlock(line+'\n') for line in lines]


def scale_preload_splitk128_read(module, state, tensor, target):
    if state.get("n32"):
        from rocisa.instruction import VAndB32, VLShiftLeftB32, VAddU32
        from rocisa.container import vgpr
        module.add(VAndB32(dst=vgpr(target),src0=63,src1=vgpr("Serial")))
        module.add(VLShiftLeftB32(dst=vgpr(target),src=vgpr(target),shiftHex=2))
        module.add(VAddU32(dst=vgpr(target),src0=0 if tensor == "SA" else 2048,src1=vgpr(target)))
        return
    scratch = state['count']
    wave = state['wave']
    span = state['iterations']*256
    origin = 101376 if tensor == "SA" else 101376+2*span
    instruction = f's_and_b32 s{scratch}, 1, s{wave}' if tensor == "SA" else f's_lshr_b32 s{scratch}, s{wave}, 1'
    lines = [instruction,f's_mul_i32 s{scratch}, s{scratch}, {span}',
        f's_add_u32 s{scratch}, {origin+state.get("scale_tile",0)*256}, s{scratch}',
        f'v_and_b32 v{target}, 63, v[vgprSerial]',f'v_lshlrev_b32 v{target}, 2, v{target}',
        f'v_add_u32 v{target}, s{scratch}, v{target}']
    module.add(TextBlock('\n'.join(lines)+'\n'))


def scale_preload_splitk128_source_tensors():
    """Scale SRDs are dead after the complete panel copy."""
    return ("A","B")


def scale_preload_n512_select_weight_scale(module,state,current):
    """Only bytes zero and two are consumed; a wave-uniform shift selects them."""
    module.add(VLShiftRightB32(dst=vgpr(current),shiftHex=sgpr(state['sa_shift']),src=vgpr(current)))


def scale_preload_n2048_gate(kernel):
    return (mxopt.variant(kernel, 'scale-preload') == 'n2048'
        and mxopt.common.common_has_n2048_tile(kernel)
        and mxopt.variant(kernel, 'decoupled-weight-waits') == 'n2048')


def scale_preload_n2048_panel(writer, module, addresses, scalar, emitter):
    """Load the full expanded SA/SB panels once, preserving native scale values."""
    sa_origin,sb_origin = (mxopt.lds_ring.lds_ring_n2048_panel_origins(writer.states.kernel)
        if mxopt.enabled(writer.states.kernel,'lds-ring') else (0,65536))
    lane, wave, address = addresses, addresses+1, addresses+2
    module.add(VAndB32(dst=vgpr(lane),src0=63,src1=vgpr('Serial')))
    module.add(VLShiftLeftB32(dst=vgpr(lane),shiftHex=4,src=vgpr(lane)))
    module.add(VLShiftRightB32(dst=vgpr(wave),shiftHex=6,src=vgpr('Serial')))
    module.add(SNop(1))
    module.add(VReadfirstlaneB32(dst=sgpr(scalar),src=vgpr(wave)))
    if mxopt.enabled(writer.states.kernel,'AIHPBLAS-5999-compact-scales') and mxopt.aihpblas_5999_compact_scales.aihpblas_5999_compact_scales_n2048_gate(writer.states.kernel):
        mxopt.aihpblas_5999_compact_scales.aihpblas_5999_compact_scales_n2048_panel(writer,module,addresses,scalar)
    else:
        module.add(SMulI32(dst=sgpr(scalar+1),src0=sgpr(scalar),src1=5120))
        module.add(SMovB32(dst=sgpr('SrdMXSA+2'),src=20480))
        for chunk in range(5):
            module.add(SAddU32(dst=sgpr(scalar+2),src0=sgpr(scalar+1),src1=chunk*1024))
            module.add(VAddU32(dst=vgpr(address),src0=sgpr(scalar+2),src1=vgpr(lane)))
            module.add(SAddU32(dst=mgpr(0),src0=sgpr(scalar+2),src1=sa_origin))
            module.add(SNop(0))
            module.add(BufferLoadB128(dst=None,vaddr=vgpr(address),saddr=sgpr('SrdMXSA',4),soffset=0,
                mubuf=MUBUFModifiers(offen=True,lds=True)))
    module.add(SMulI32(dst=sgpr(scalar+1),src0=sgpr('WorkGroup1'),src1=96))
    module.add(SSubU32(dst=sgpr(scalar+1),src0=sgpr('SizeJ'),src1=sgpr(scalar+1)))
    module.add(SMinU32(dst=sgpr(scalar+1),src0=sgpr(scalar+1),src1=96))
    module.add(SAddU32(dst=sgpr(scalar+1),src0=sgpr(scalar+1),src1=31))
    module.add(SLShiftRightB32(dst=sgpr(scalar+1),src=sgpr(scalar+1),shiftHex=5))
    module.add(SMulI32(dst=sgpr('SrdMXSB+2'),src0=sgpr(scalar+1),src1=5120))
    module.add(SLShiftLeftB32(dst=sgpr(scalar),src=sgpr(scalar),shiftHex=10))
    for chunk in range(4):
        module.add(SAddU32(dst=sgpr(scalar+1),src0=sgpr(scalar),src1=chunk*4096))
        module.add(SCmpLtU32(src0=sgpr(scalar+1),src1=15360))
        module.add(SCSelectB32(dst=sgpr(scalar+2),src0=sgpr(scalar+1),src1='0x7fffff00'))
        module.add(VAddU32(dst=vgpr(address),src0=sgpr(scalar+2),src1=vgpr(lane)))
        module.add(SAddU32(dst=mgpr(0),src0=sgpr(scalar+1),src1=sb_origin))
        module.add(SNop(0))
        module.add(BufferLoadB128(dst=None,vaddr=vgpr(address),saddr=sgpr('SrdMXSB',4),soffset=0,
            mubuf=MUBUFModifiers(offen=True,lds=True)))

    if not mxopt.enabled(writer.states.kernel,'lds-ring'):
        scale_preload_n2048_cache_addresses(emitter,module,address,sa_origin,sb_origin)


def scale_preload_n2048_cache_addresses(emitter,module,temporary,sa_origin,sb_origin):
    writer=emitter.writer
    a=emitter.tileInfoMap['SA'].sharedVgprLROffset[0]
    b=emitter.tileInfoMap['SB'].sharedVgprLROffset[0]
    module.add(VAndB32(dst=vgpr(a),src0=63,src1=vgpr('Serial')))
    module.add(VLShiftLeftB32(dst=vgpr(a),shiftHex=2,src=vgpr(a)))
    module.add(VLShiftRightB32(dst=vgpr(temporary),shiftHex=6,src=vgpr('Serial')))
    module.add(VMulU32U24(dst=vgpr(temporary),src0=5120,src1=vgpr(temporary)))
    module.add(VAddU32(dst=vgpr(a),src0=vgpr(a),src1=vgpr(temporary)))
    if sa_origin:module.add(VAddU32(dst=vgpr(a),src0=sa_origin,src1=vgpr(a)))
    module.add(VAndB32(dst=vgpr(b),src0=63,src1=vgpr('Serial')))
    module.add(VLShiftLeftB32(dst=vgpr(b),shiftHex=2,src=vgpr(b)))
    module.add(VAddU32(dst=vgpr(b),src0=sb_origin,src1=vgpr(b)))
    writer._mxoptN2048PanelReadAddresses=dict(SA=a,SB=b)


def scale_preload_n2048_read(emitter, module, tensor, tile, address):
    """Select the native packed dword for this tile from the complete panel."""
    if tensor == 'SA' and mxopt.enabled(emitter.kernel,'AIHPBLAS-5999-compact-scales') and mxopt.aihpblas_5999_compact_scales.aihpblas_5999_compact_scales_n2048_gate(emitter.kernel):
        mxopt.aihpblas_5999_compact_scales.aihpblas_5999_compact_scales_n2048_read(emitter,module,tile,address)
        return
    if tensor == 'SB' and mxopt.enabled(emitter.kernel,'lds-ring') and mxopt.lds_ring.lds_ring_n2048_fixed_addresses_gate(emitter.kernel):
        return mxopt.lds_ring.lds_ring_n2048_fixed_scales(emitter,module,tile)
    sa_origin,sb_origin = (mxopt.lds_ring.lds_ring_n2048_panel_origins(emitter.kernel)
        if mxopt.enabled(emitter.kernel,'lds-ring') else (0,65536))
    cached=getattr(emitter.writer,'_mxoptN2048PanelReadAddresses',None)
    if cached:
        registers=emitter.vgprTilesSA if tensor=='SA' else emitter.vgprTilesSB
        destinations=[v for group in registers[:3 if tensor=='SB' else 1] for v in group]
        for group,destination in enumerate(destinations):
            module.add(DSLoadB32(dst=vgpr(destination),src=vgpr(cached[tensor]),ds=DSModifiers(offset=tile*256+group*5120)))
        return
    fixed=mxopt.enabled(emitter.kernel,'lds-ring') and mxopt.lds_ring.lds_ring_n2048_fixed_addresses_gate(emitter.kernel)
    if fixed:
        address=emitter.writer._mxoptInvariantAddresses[-2]
    else:
        module.add(VAndB32(dst=vgpr(address),src0=63,src1=vgpr('Serial')))
        module.add(VLShiftLeftB32(dst=vgpr(address),shiftHex=2,src=vgpr(address)))
        if tensor == 'SA':
            module.add(VLShiftRightB32(dst=vgpr(address+1),shiftHex=6,src=vgpr('Serial')))
            module.add(VMulU32U24(dst=vgpr(address+1),src0=5120,src1=vgpr(address+1)))
            module.add(VAddU32(dst=vgpr(address),src0=vgpr(address),src1=vgpr(address+1)))
            if sa_origin:
                module.add(VAddU32(dst=vgpr(address),src0=sa_origin,src1=vgpr(address)))
        else:
            module.add(VAddU32(dst=vgpr(address),src0=sb_origin,src1=vgpr(address)))
    registers = emitter.vgprTilesSA if tensor == 'SA' else emitter.vgprTilesSB
    destinations = [v for group in registers[:3 if tensor == "SB" else 1] for v in group]
    for group,destination in enumerate(destinations):
        module.add(DSLoadB32(dst=vgpr(destination),src=vgpr(address),ds=DSModifiers(offset=tile*256+group*5120)))


def scale_preload_n2048_issue_slots():
    """Reuse the removed scale-global slots for earlier activation refills."""
    return [11,13,14,16,18,19,21,23], [1,2,4,6,7,9]
