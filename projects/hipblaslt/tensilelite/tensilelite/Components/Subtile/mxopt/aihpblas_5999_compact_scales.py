# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Native AIHPBLAS-5999-compact-scales emission hooks."""
from rocisa.container import mgpr, EXEC, MUBUFModifiers
from rocisa.instruction import SMulI32, SAddU32, SAddCU32, SMovB64, VLShiftLeftB32, VReadfirstlaneB32, VMovB32, VCmpXGtU32, SNop, BufferLoadB32
from rocisa.instruction import DSLoadB32, VPermB32, VLShiftLeftOrB32, SLShiftRightB32, BufferLoadB128, SAndB32, VCmpXLeU32
from rocisa.code import Module
from rocisa.instruction import VMulU32U24

from rocisa.container import DSModifiers, sgpr, vgpr
from rocisa.instruction import SWaitCnt, DSLoadU8, SMovB32, VAddU32, VAndB32, VLShiftRightB32, VMulLOU32
from typing import Mapping
from tensilelite.Components.Subtile import mxopt
from tensilelite.Common.MxScaleLayout import mxFreeTile




def aihpblas_5999_compact_scales_set_panel_buffer_limit(module, stmp, strideF, tc):
    module.add(SAddU32(dst=sgpr("Srd%s+2"%tc),src0=sgpr(stmp+0),src1=strideF,
                       comment="compact full-panel buffer_load limit"))

def aihpblas_5999_compact_scales_reject_missing_preload_chain(printRejectionReason, state):
    # Import cycle: Solution -> mxopt.common -> Solution.
    from tensilelite.SolutionStructs.Solution import reject
    reject(state,printRejectionReason,"AIHPBLAS-5999-compact-scales requires the native kernarg-preload chain")
    return True


def aihpblas_5999_compact_scales_require_scale_stride(fields, kernel):
    fields.append(('StridesMXSA',mxopt.common.common_scale_bytes(kernel)))

def aihpblas_5999_compact_scales_convert_panel_lane_offset(m, v):
    m.add(VLShiftRightB32(dst=vgpr(v),shiftHex=4,src=vgpr(v)))

def aihpblas_5999_compact_scales_set_panel_stride_and_origin(m, reg, kernel):
    m.add(SMovB32(dst=sgpr('StridesMXSA'),src=mxopt.common.common_scale_bytes(kernel)))
    m.add(VAndB32(dst=vgpr(reg),src0=0,src1=vgpr('Serial')))

def aihpblas_5999_compact_scales_place_n128_scale_panel(kernel, layout, writer):
    panel=5*int(layout.totalSize)
    writer._mxfp8ExactLdsOffsets={"A":layout.offsets["A"],"B":layout.offsets["B"],"MXSA":panel,"MXSB":layout.offsets["MXSB"]}
    kernel["LdsNumBytes"]=max(kernel["LdsNumBytes"],panel+2048)

def aihpblas_5999_compact_scales_place_m8192_scale_panels(kernel, layout, writer):
    panelBase=(layout.offsets["MXSA"] if mxopt.common.common_has_eight_stage_schedule(kernel)
               else mxopt.common.common_k_stages(kernel)*int(layout.totalSize))
    writer._mxfp8ExactLdsOffsets={"A":layout.offsets["A"],"B":layout.offsets["B"],"MXSA":panelBase,"MXSB":panelBase+2048 if mxopt.enabled(
            kernel,
            'scale-preload',
        ) else layout.offsets["MXSB"]}
    kernel["LdsNumBytes"]=max(kernel["LdsNumBytes"],panelBase+(6144 if mxopt.enabled(
        kernel,
        'scale-preload',
    ) else 2048))
    if mxopt.enabled(kernel, 'scale-preload'):
        mxopt.scale_preload.scale_preload_place_m8192_stage_layout(kernel, layout, writer)

def aihpblas_5999_compact_scales_select_scale_bytes(module, r, self, ti):
    shift = ti.scalePermSelVgpr
    if mxopt.enabled(
        self.kernel,
        'aligned-scale-reads',
    ) and mxopt.aligned_scale_reads.aligned_scale_reads_scale_byte_shift_applies(
        self,
    ): shift = mxopt.aligned_scale_reads.aligned_scale_reads_scale_byte_shift(
            self,
        )
    else:
        module.add(VAndB32(dst=vgpr(shift),src0=3,src1=vgpr(ti.sharedVgprLROffset[0])))
        module.add(VLShiftLeftB32(dst=vgpr(shift),shiftHex=3,src=vgpr(shift)))
    for half in range(2):
        module.add(VLShiftRightB32(dst=vgpr(r+half),shiftHex=vgpr(shift),src=vgpr(r+half),
                                  comment='compact scale lane-byte selector'))

def aihpblas_5999_compact_scales_load_scale_half_pair(module, ti, vdst):
    address = ti.scalePermSelVgpr
    module.add(VAndB32(dst=vgpr(address),src0="0xfffffffc",
                      src1=vgpr(ti.sharedVgprLROffset[0])))
    for kStep in range(2):
        module.add(DSLoadB32(dst=vgpr(vdst+kStep),src=vgpr(address),
            ds=DSModifiers(offset=4*kStep),comment='aligned compact K-half scale group'))



# PROTOTYPE (compress worker): gfx950 subtile MXFP8 with compact 32x32 weight
# scales, following FlyDSL bmm_a8w8_mxscale_gfx950: the scale tensor is the plain
# row-major Sw[ceil(M/32), roundUp(ceil(K/32), 8)]; each 32-row group's K-step
# bytes are staged in LDS and every lane picks its byte by K group.
MX_COMPACT_FREE = 32


def aihpblas_5999_compact_scales_is_compact_subtile(kernel: Mapping, tc: str) -> bool:
    """True when tc is an MX scale read in the compact 32x32 subtile layout."""
    if tc not in ("MXSA", "MXSB") or not kernel.get("UseSubtileImpl"):
        return False
    return mxFreeTile(kernel, tc) == MX_COMPACT_FREE



def aihpblas_5999_compact_scales_mt128_packed_mfma(emitter):
    return (emitter is not None
        and mxopt.variant(emitter.kernel, 'AIHPBLAS-5999-compact-scales') == 'mt128'
        and getattr(emitter.writer, '_mxoptMt128NativeOwner', False))


def aihpblas_5999_compact_scales_mfma_scale_register(scaleAVgpr, scalePhase, kShapeA, emitter=None):
    kStep = scalePhase % kShapeA
    if aihpblas_5999_compact_scales_mt128_packed_mfma(emitter):
        # One dword carries duplicated K0/K1 bytes; native MFMA selects byte 0/2.
        return scaleAVgpr, 2*kStep
    scaleAVgpr = scaleAVgpr + kStep
    sAsel = 0
    return scaleAVgpr, sAsel

def aihpblas_5999_compact_scales_load_subtile_scale(self, module, ti, vdst, dsOffset, placement):
    assert dsOffset == 0, "compact scale prototype supports one scale group per wave"
    if mxopt.enabled(
        self.kernel,
        'aligned-scale-reads',
    ) and mxopt.aligned_scale_reads.aligned_scale_reads_load_aligned_scale_pair_applies(
        self,
    ): mxopt.aligned_scale_reads.aligned_scale_reads_load_aligned_scale_pair(
            module,
            placement,
            self,
            vdst,
        )
    elif mxopt.enabled(
        self.kernel,
        'AIHPBLAS-5999-compact-scales',
    ) and mxopt.variant(self.kernel, 'AIHPBLAS-5999-compact-scales') != 'mt128': mxopt.aihpblas_5999_compact_scales.aihpblas_5999_compact_scales_load_scale_half_pair(
            module,
            ti,
            vdst,
        )
    else:
        for kStep in range(2):
            module.add(DSLoadU8(dst=vgpr(vdst+kStep),src=vgpr(ti.sharedVgprLROffset[0]),
                ds=DSModifiers(offset=4*kStep),comment='compact K-half scale byte'))

def aihpblas_5999_compact_scales_build_group_offsets(module, kernel, writer, ti_, tc):
    # PROTOTYPE (compress): one 16-byte load per 32-row group; thread t loads
    # group t % numGroups at the group's current K step. Lane t of each wave
    # lands at LDS M0 + 16*t, so wave 0's first numGroups lanes stage every
    # group at COMPACT_LDS_GROUP_STRIDE.
    numGroups = kernel["MacroTile0"] // 32
    assert numGroups & (numGroups - 1) == 0
    stmp = writer.sgprPool.checkOut(1, tag="_graCompact_stmp")
    module.add(VAndB32(dst=vgpr(ti_.sharedVgprGROffset[0]), src0=hex(numGroups - 1), src1=vgpr("Serial"),
               comment="%s compact: group = serial %% %u" % (tc, numGroups)))
    module.add(SMovB32(dst=sgpr(stmp), src=sgpr("ScaleGroupSpan%s"%tc), comment="compact group row bytes"))
    module.add(VMulLOU32(dst=vgpr(ti_.sharedVgprGROffset[0]), src0=sgpr(stmp), src1=vgpr(ti_.sharedVgprGROffset[0]),
               comment="%s compact: group * row bytes" % tc))
    writer.sgprPool.checkIn(stmp)
    return module

def aihpblas_5999_compact_scales_add_lane_offset(module, writer, tiA_, laneOffset):
    compactLane = writer.vgprPool.checkOut(1, tag="_lraCompact_lane")
    module.add(VLShiftRightB32(dst=vgpr(compactLane), shiftHex=hex(4), src=vgpr(laneOffset), comment="scaleA compact: k_lo = laneId / 16"))
    module.add(VAddU32(dst=vgpr(tiA_.sharedVgprLROffset[0]), src0=vgpr(compactLane), src1=vgpr(tiA_.sharedVgprLROffset[0]), comment="scaleA compact: lrOffset += k_lo"))
    writer.vgprPool.checkIn(compactLane)



def aihpblas_5999_compact_scales_can_set_panel_buffer_limit(isMxSwizzledScaleLayout, tc):
    """Select the set panel buffer limit path."""
    return isMxSwizzledScaleLayout and tc == 'MXSA'


def aihpblas_5999_compact_scales_supports_scale_architecture(tc, mxBlock, state):
    """Select the validatemx block128 arch path."""
    return tc == 'A' and mxBlock == 32 and (state['ProblemType']['MXBlockFreeA'] == 32) and state.get('UseSubtileImpl') and (state['ISA'][:2] == (9, 5)) and (state['MacroTile0'] // state['MIWaveGroup'][0] == 32 or mxopt.enabled(
            state,
            'AIHPBLAS-5999-compact-scales',
        ))


def aihpblas_5999_compact_scales_validate_dependencies(printRejectionReason, state):
    if mxopt.variant(state, 'AIHPBLAS-5999-compact-scales') in {'n32splitk', 'n128'}:
        if not (mxopt.enabled(state, 'scale-preload') and mxopt.enabled(state, 'k-loop-unroll')):
            from tensilelite.SolutionStructs.Solution import reject
            reject(state, printRejectionReason, 'Compact split-K scales require scale-preload and k-loop-unroll')
            return True
        return False
    if mxopt.variant(state, "AIHPBLAS-5999-compact-scales") in {"mt128", "n512", "mt16"} or aihpblas_5999_compact_scales_n2048_gate(state):
        return False
    """Select the reject missing preload chain path."""
    return (mxopt.enabled(
        state,
        'AIHPBLAS-5999-compact-scales',
    ) and (not mxopt.enabled(
        state,
        'kernarg-preload-loads',
    ))) and mxopt.aihpblas_5999_compact_scales.aihpblas_5999_compact_scales_reject_missing_preload_chain(
            printRejectionReason,
            state,
        )


def aihpblas_5999_compact_scales_can_select_scale_bytes(tensor):
    """Select the select scale bytes path."""
    return tensor == 'SA'


def aihpblas_5999_compact_scales_place_m8192_scale_panels_applies(kernel):
    """Select place m8192 scale panels for this schedule."""
    return mxopt.common.common_has_extended_n32_output(kernel)


def aihpblas_5999_compact_scales_mt128_panel(writer, module, state):
    address, selector, _, _ = state['compact']
    scratch, wave = state['bases']['SB'], state['bases']['SA']
    tmp = state['shuffle'][2]
    module.add(SMulI32(dst=sgpr(scratch), src0=sgpr('WorkGroup0'), src1=768))
    module.add(SAddU32(dst=sgpr('SrdMXSA'), src0=sgpr('AddressMXSA'), src1=sgpr(scratch)))
    module.add(SAddCU32(dst=sgpr('SrdMXSA+1'), src0=sgpr('AddressMXSA+1'), src1=0))
    module.add(SMovB32(dst=sgpr('SrdMXSA+2'), src=768))
    module.add(SMovB32(dst=sgpr('SrdMXSA+3'), src='Srd127_96'))
    if not mxopt.common.common_mt128_panel_wave(writer, module, wave):
        module.add(VLShiftRightB32(dst=vgpr(tmp), shiftHex=6, src=vgpr('Serial')))
        module.add(SNop(1))
        module.add(VReadfirstlaneB32(dst=sgpr(wave), src=vgpr(tmp)))
    module.add(SMulI32(dst=sgpr(wave), src0=sgpr(wave), src1=192))
    module.add(SAddU32(dst=mgpr(0), src0=sgpr(wave), src1=65536))
    module.add(VAndB32(dst=vgpr(tmp), src0=63, src1=vgpr('Serial')))
    module.add(VLShiftLeftB32(dst=vgpr(tmp), shiftHex=2, src=vgpr(tmp)))
    module.add(VAddU32(dst=vgpr(tmp), src0=sgpr(wave), src1=vgpr(tmp)))
    module.add(VAndB32(dst=vgpr(selector), src0=63, src1=vgpr('Serial')))
    module.add(VCmpXGtU32(dst=EXEC(), src0=48, src1=vgpr(selector)))
    module.add(SNop(0))
    module.add(BufferLoadB32(dst=None, vaddr=vgpr(tmp), saddr=sgpr('SrdMXSA',4), soffset=0, mubuf=MUBUFModifiers(offen=True,lds=True)))
    state['requests'].append(('SA_panel', -1))
    module.add(SMovB64(dst=EXEC(), src=-1))
    module.add(VAndB32(dst=vgpr(selector), src0=63, src1=vgpr('Serial')))
    module.add(VLShiftRightB32(dst=vgpr(selector), shiftHex=4, src=vgpr(selector)))
    module.add(VLShiftLeftB32(dst=vgpr(selector), shiftHex=3, src=vgpr(selector)))
    module.add(SAddU32(dst=sgpr(scratch), src0=sgpr(wave), src1=65536))
    module.add(VMovB32(dst=vgpr(address), src=sgpr(scratch)))


def aihpblas_5999_compact_scales_mt128_read(module, state):
    address, _, lo, hi = state['compact']
    tile = state['current_tile']
    for half, value in enumerate((lo, hi)):
        module.add(DSLoadB32(dst=vgpr(value), src=vgpr(address), ds=DSModifiers(offset=tile*8+half*4)))


def aihpblas_5999_compact_scales_mt128_extract(module, state):
    _, selector, lo, hi = state['compact']
    for value in (lo, hi):
        module.add(VLShiftRightB32(dst=vgpr(value), shiftHex=vgpr(selector), src=vgpr(value)))
        module.add(VAndB32(dst=vgpr(value), src0=255, src1=vgpr(value)))
        module.add(VMulU32U24(dst=vgpr(value), src0=0x101, src1=vgpr(value)))
    packed = list(state['emitter'].vgprTilesSA[0])[0]
    module.add(VLShiftLeftOrB32(dst=vgpr(packed), src0=vgpr(hi), shiftHex=16, src1=vgpr(lo)))
    module.add(SNop(1))



def aihpblas_5999_compact_scales_n512_allocate(writer, module, state):
    base=writer.vgprPool.checkOut(6 if writer.states.kernel['PrefetchLocalRead'] else 4,tag='n512 compact scale pair',preventOverflow=False)
    state['compact_lease']=base
    module.add(VLShiftRightB32(dst=vgpr(base),shiftHex=7,src=vgpr('Serial')))
    module.add(VMulU32U24(dst=vgpr(base),src0=160,src1=vgpr(base)))
    module.add(VAddU32(dst=vgpr(base),src0=135168,src1=vgpr(base)))
    module.add(VAndB32(dst=vgpr(base+1),src0=63,src1=vgpr('Serial')))
    module.add(VLShiftRightB32(dst=vgpr(base+1),shiftHex=4,src=vgpr(base+1)))
    module.add(VLShiftLeftB32(dst=vgpr(base+1),shiftHex=3,src=vgpr(base+1)))


def aihpblas_5999_compact_scales_n512_read(module, state, tile):
    base=state['compact_lease']
    values=base+2+(2*(tile%2) if 'operand_banks' in state else 0)
    for half in range(2):
        module.add(DSLoadB32(dst=vgpr(values+half),src=vgpr(base),ds=DSModifiers(offset=tile*8+half*4)))


def aihpblas_5999_compact_scales_n512_extract(module, state, tile):
    base=state['compact_lease']
    values=base+2+(2*(tile%2) if 'operand_banks' in state else 0)
    for value in (values,values+1):
        module.add(VLShiftRightB32(dst=vgpr(value),shiftHex=vgpr(base+1),src=vgpr(value)))
    if 'operand_banks' not in state or tile==19:
        module.add(SNop(2))


def aihpblas_5999_compact_scales_n2048_gate(kernel):
    return (mxopt.variant(kernel,'AIHPBLAS-5999-compact-scales') == 'n2048'
        and mxopt.common.common_has_n2048_tile(kernel)
        and kernel['ProblemType']['MXBlockFreeA'] == 32
        and mxopt.variant(kernel,'scale-preload') == 'n2048')


def aihpblas_5999_compact_scales_n2048_panel(writer,module,addresses,scalar):
    origin,_ = mxopt.lds_ring.lds_ring_n2048_panel_origins(writer.states.kernel)
    lane,address = addresses,addresses+2
    module.add(SMulI32(dst=sgpr(scalar+1),src0=sgpr(scalar),src1=160))
    module.add(SMovB32(dst=sgpr('SrdMXSA+2'),src=640))
    module.add(VAndB32(dst=vgpr(lane),src0=63,src1=vgpr('Serial')))
    module.add(VLShiftLeftB32(dst=vgpr(address),shiftHex=2,src=vgpr(lane)))
    module.add(VAddU32(dst=vgpr(address),src0=sgpr(scalar+1),src1=vgpr(address)))
    module.add(SAddU32(dst=mgpr(0),src0=sgpr(scalar+1),src1=origin))
    module.add(VCmpXGtU32(dst=EXEC(),src0=40,src1=vgpr(lane)))
    module.add(SNop(0))
    module.add(BufferLoadB32(dst=None,vaddr=vgpr(address),saddr=sgpr('SrdMXSA',4),soffset=0,
        mubuf=MUBUFModifiers(offen=True,lds=True)))
    module.add(SMovB64(dst=EXEC(),src=-1))
    # The expanded SB panel still uses sixteen bytes per lane.
    module.add(VLShiftLeftB32(dst=vgpr(lane),shiftHex=4,src=vgpr(lane)))


def aihpblas_5999_compact_scales_n2048_read(emitter,module,tile,address):
    if mxopt.enabled(emitter.kernel,'byte-scale-reads') and mxopt.byte_scale_reads.byte_scale_reads_n2048_gate(emitter.kernel):
        mxopt.byte_scale_reads.byte_scale_reads_n2048_read(emitter,module,tile,address)
        return
    origin,_ = mxopt.lds_ring.lds_ring_n2048_panel_origins(emitter.kernel)
    module.add(VLShiftRightB32(dst=vgpr(address),shiftHex=6,src=vgpr('Serial')))
    module.add(VMulU32U24(dst=vgpr(address),src0=160,src1=vgpr(address)))
    module.add(VAddU32(dst=vgpr(address),src0=origin,src1=vgpr(address)))
    destinations = list(emitter.vgprTilesSA[0])
    assert len(destinations) == 2
    for half,destination in enumerate(destinations):
        module.add(DSLoadB32(dst=vgpr(destination),src=vgpr(address),ds=DSModifiers(offset=tile*8+half*4)))
    module.add(SWaitCnt(dscnt=0))
    module.add(VAndB32(dst=vgpr(address+1),src0=63,src1=vgpr('Serial')))
    module.add(VLShiftRightB32(dst=vgpr(address+1),shiftHex=4,src=vgpr(address+1)))
    module.add(VLShiftLeftB32(dst=vgpr(address+1),shiftHex=3,src=vgpr(address+1)))
    for destination in destinations:
        module.add(VLShiftRightB32(dst=vgpr(destination),shiftHex=vgpr(address+1),src=vgpr(destination)))
        module.add(VAndB32(dst=vgpr(destination),src0=255,src1=vgpr(destination)))
        module.add(VMulU32U24(dst=vgpr(destination),src0=0x101,src1=vgpr(destination)))
    module.add(SNop(1))


def aihpblas_5999_compact_scales_n2048_selector(info,kernel):
    return info.tc == 'MXSA' and not info.oddTileScale and aihpblas_5999_compact_scales_n2048_gate(kernel)



def aihpblas_5999_compact_scales_fixed_variant(kernel):
    variant = mxopt.variant(kernel, 'AIHPBLAS-5999-compact-scales')
    return (variant == 'mt16' and mxopt.common.common_mt16_config(kernel)
        or variant == 'n32splitk' and mxopt.enabled(kernel, 'scale-preload') and mxopt.enabled(kernel, 'k-loop-unroll') and mxopt.enabled(kernel, 'preshuffle-to-registers') and mxopt.last_arrival_splitk.last_arrival_splitk_n32_gate(kernel)
        or variant == 'n128' and mxopt.enabled(kernel, 'scale-preload') and mxopt.enabled(kernel, 'k-loop-unroll') and mxopt.last_arrival_splitk.last_arrival_splitk_gate(kernel))


def aihpblas_5999_compact_scales_panel(writer, module, kernel, origin, groups):
    """Copy the plain 160-byte K-scale rows, without changing activation scales."""
    srd = writer.sgprs['SrdMXSA']
    row = writer.sgprs['StridesMXSA']
    module.add(SMulI32(dst=sgpr(row), src0=sgpr('WorkGroup0'), src1=160*groups))
    if mxopt.variant(kernel, 'AIHPBLAS-5999-compact-scales') == 'mt16':
        # Adjacent 16-row macrotiles share one 32-row scale row.
        module.add(SMovB32(dst=sgpr(row), src=sgpr('WorkGroup0')))
        module.add(SLShiftRightB32(dst=sgpr(row), src=sgpr(row), shiftHex=1))
        module.add(SMulI32(dst=sgpr(row), src0=sgpr(row), src1=160))
    module.add(SAddU32(dst=sgpr(srd), src0=sgpr('AddressMXSA'), src1=sgpr(row)))
    module.add(SAddCU32(dst=sgpr(srd+1), src0=sgpr('AddressMXSA+1'), src1=0))
    module.add(SMovB32(dst=sgpr(srd+2), src=groups*160))
    module.add(SMovB32(dst=sgpr(srd+3), src='Srd127_96'))
    mt16 = mxopt.variant(kernel, 'AIHPBLAS-5999-compact-scales') == 'mt16'
    address = 60 if mt16 else writer.vgprPool.checkOut(1, tag='compact panel lane', preventOverflow=False)
    module.add(VAndB32(dst=vgpr(address), src0=63, src1=vgpr('Serial')))
    module.add(VLShiftLeftB32(dst=vgpr(address), shiftHex=2, src=vgpr(address)))
    module.add(VCmpXGtU32(dst=EXEC(), src0=40, src1=vgpr('Serial')))
    for group in range(groups):
        module.add(SMovB32(dst=mgpr(0), src=origin+group*256))
        if group:
            module.add(VAddU32(dst=vgpr(address), src0=160, src1=vgpr(address)))
        module.add(SNop(0))
        module.add(BufferLoadB32(dst=None, vaddr=vgpr(address), saddr=sgpr(srd,4), soffset=0,
            mubuf=MUBUFModifiers(offen=True, lds=True)))
    module.add(SMovB64(dst=EXEC(), src=-1))
    if not mt16:
        writer.vgprPool.checkIn(address)


def aihpblas_5999_compact_scales_split_panel(writer, state):
    kernel = writer.states.kernel
    module = Module('compact split-K weight scales')
    origin = 0 if state.get('n32') else 101376
    groups = 1 if state.get('n32') else 2
    aihpblas_5999_compact_scales_panel(writer, module, kernel, origin, groups)
    lease = writer.vgprPool.checkOut(4, tag='compact split-K scale selectors', preventOverflow=False)
    state['compact_weight_scales'] = lease
    state['kernel'] = kernel
    module.add(VAndB32(dst=vgpr(lease+1), src0=63, src1=vgpr('Serial')))
    module.add(VLShiftRightB32(dst=vgpr(lease+1), shiftHex=4, src=vgpr(lease+1)))
    module.add(VLShiftLeftOrB32(dst=vgpr(lease+1), src0=vgpr(lease+1), shiftHex=8, src1=vgpr(lease+1)))
    module.add(VLShiftLeftOrB32(dst=vgpr(lease+1), src0=vgpr(lease+1), shiftHex=16, src1=vgpr(lease+1)))
    module.add(VAddU32(dst=vgpr(lease+1), src0=0x04040000, src1=vgpr(lease+1)))
    module.add(VAddU32(dst=vgpr(lease), src0=sgpr('StreamKLocalStart'), src1=0))
    module.add(VLShiftLeftB32(dst=vgpr(lease), shiftHex=3, src=vgpr(lease)))
    if groups == 2:
        module.add(VLShiftRightB32(dst=vgpr(lease+3), shiftHex=6, src=vgpr('Serial')))
        module.add(VAndB32(dst=vgpr(lease+3), src0=1, src1=vgpr(lease+3)))
        module.add(VMulU32U24(dst=vgpr(lease+3), src0=256, src1=vgpr(lease+3)))
        module.add(VAddU32(dst=vgpr(lease), src0=vgpr(lease+3), src1=vgpr(lease)))
    module.add(VAddU32(dst=vgpr(lease), src0=origin, src1=vgpr(lease)))
    return module


def aihpblas_5999_compact_scales_read_pair(module, address, hi, destination, offset):
    for value, delta in ((destination,0),(hi,4)):
        module.add(DSLoadB32(dst=vgpr(value), src=vgpr(address), ds=DSModifiers(offset=offset+delta)))


def aihpblas_5999_compact_scales_extract_pair(module, selector, hi, destination):
    module.add(VPermB32(dst=vgpr(destination), src0=vgpr(hi), src1=vgpr(destination), src2=vgpr(selector),
        comment='duplicate each compact K-half scale byte for native MFMA selectors'))


def aihpblas_5999_compact_scales_split_read(module, state):
    lease = state['compact_weight_scales']
    aihpblas_5999_compact_scales_read_pair(module, lease, lease+2,
        state['fixed_lr']+14, state['read_tile']*8)


def aihpblas_5999_compact_scales_split_extract(module, state):
    lease = state['compact_weight_scales']
    aihpblas_5999_compact_scales_extract_pair(module, lease+1, lease+2, state['fixed_lr']+14)



def aihpblas_5999_compact_scales_mt16_panel(writer, module, kernel):
    origin = 69632
    kernel['LdsNumBytes'] = max(kernel['LdsNumBytes'], origin+160)
    aihpblas_5999_compact_scales_panel(writer, module, kernel, origin, 1)
    module.add(VMovB32(dst=vgpr(60), src=origin))
    module.add(VAndB32(dst=vgpr(62), src0=63, src1=vgpr('Serial')))
    module.add(VLShiftRightB32(dst=vgpr(62), shiftHex=4, src=vgpr(62)))
    module.add(VLShiftLeftOrB32(dst=vgpr(62), src0=vgpr(62), shiftHex=8, src1=vgpr(62)))
    module.add(VLShiftLeftOrB32(dst=vgpr(62), src0=vgpr(62), shiftHex=16, src1=vgpr(62)))
    module.add(VAddU32(dst=vgpr(62), src0=0x04040000, src1=vgpr(62)))


def aihpblas_5999_compact_scales_mt16_read(module, tile):
    for index in range(4):
        aihpblas_5999_compact_scales_read_pair(module, 60, 56+index, 24+index, tile*32+index*8)



def aihpblas_5999_compact_scales_mt16_extract(module, index):
    # v56:v59 are dead entry scratch below the fixed operand banks at v64.
    aihpblas_5999_compact_scales_extract_pair(module, 62, 56+index, 24+index)


def aihpblas_5999_compact_scales_activation_panel(writer, module, state):
    """Retain the expanded activation panel, including each token-strip row."""
    n32 = state.get('n32')
    origin = 2048 if n32 else 101376+2*state['iterations']*256
    address = state['lr']['SB'][0]
    srd = writer.sgprs['SrdMXSB']
    row = writer.sgprs['StridesMXSB']
    module.add(SMulI32(dst=sgpr(row), src0=sgpr('WorkGroup1'), src1=5120 if n32 else 10240))
    module.add(SAddU32(dst=sgpr(srd), src0=sgpr('AddressMXSB'), src1=sgpr(row)))
    module.add(SAddCU32(dst=sgpr(srd+1), src0=sgpr('AddressMXSB+1'), src1=0))
    module.add(SMulI32(dst=sgpr(row), src0=sgpr('StreamKLocalStart'), src1=256))
    module.add(SAddU32(dst=sgpr(srd), src0=sgpr(srd), src1=sgpr(row)))
    module.add(SAddCU32(dst=sgpr(srd+1), src0=sgpr(srd+1), src1=0))
    module.add(SMovB32(dst=sgpr(srd+2), src='0xfffff000'))
    module.add(SMovB32(dst=sgpr(srd+3), src='Srd127_96'))
    wave, row = state['base']['MXSA'], state['base']['MXSB']
    module.add(VAndB32(dst=vgpr(address), src0=63, src1=vgpr('Serial')))
    module.add(VLShiftLeftB32(dst=vgpr(address), shiftHex=4, src=vgpr(address)))
    module.add(SMovB32(dst=sgpr(row), src=0))
    if n32:
        module.add(SMovB32(dst=mgpr(0), src=origin))
    else:
        module.add(VLShiftRightB32(dst=vgpr(state['lr']['SA'][0]), shiftHex=6, src=vgpr('Serial')))
        module.add(SNop(1))
        module.add(VReadfirstlaneB32(dst=sgpr(wave), src=vgpr(state['lr']['SA'][0])))
        module.add(SAndB32(dst=sgpr(wave), src0=1, src1=sgpr(wave)))
        module.add(SMulI32(dst=sgpr(row), src0=sgpr(wave), src1=5120))
        module.add(SMulI32(dst=sgpr(wave), src0=sgpr(wave), src1=state['iterations']*256))
        module.add(SAddU32(dst=mgpr(0), src0=origin, src1=sgpr(wave)))
        module.add(SMovB32(dst=sgpr('StridesMXSB'), src=128))
        module.add(VCmpXLeU32(dst=EXEC(), src0=sgpr('StridesMXSB'), src1=vgpr('Serial')))
    module.add(SNop(0))
    module.add(BufferLoadB128(dst=None, vaddr=vgpr(address), saddr=sgpr(srd,4), soffset=sgpr(row),
        mubuf=MUBUFModifiers(offen=True,lds=True)))
    if state['iterations'] == 5:
        if n32:
            module.add(SMovB32(dst=mgpr(0), src=origin))
            module.add(SNop(0))
            module.add(BufferLoadB128(dst=None, vaddr=vgpr(address), saddr=sgpr(srd,4), soffset=0,
                mubuf=MUBUFModifiers(offen=True,lds=True,offset12=1024)))
        else:
            module.add(VLShiftRightB32(dst=vgpr(address), shiftHex=2, src=vgpr(address)))
            module.add(SAddU32(dst=mgpr(0), src0=origin, src1=sgpr(wave)))
            module.add(SNop(0))
            module.add(BufferLoadB32(dst=None, vaddr=vgpr(address), saddr=sgpr(srd,4), soffset=sgpr(row),
                mubuf=MUBUFModifiers(offen=True,lds=True,offset12=1024)))
    module.add(SMovB64(dst=EXEC(),src=-1))
