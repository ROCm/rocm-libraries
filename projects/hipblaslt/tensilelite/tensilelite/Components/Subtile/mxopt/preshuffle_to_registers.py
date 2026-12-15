# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Native preshuffle-to-registers emission hooks."""

from rocisa.instruction import SAndB32, SNop, SSubU32, SWaitCnt, VMovB32, SBranch, SCBranchSCC0, SCBranchSCC1, SCmpEQU32, SOrB32, VMulU32U24, SMovB32, SMulI32, SAddU32, SAddCU32, VAndB32, VLShiftLeftB32, VLShiftRightB32, VAddU32, BufferLoadB128

from rocisa.code import Label, Module
from rocisa.container import mgpr, sgpr, vgpr, MUBUFModifiers
from tensilelite.Components.Subtile import mxopt
from .common import common_early_weight_count, common_lds_offset, common_stage_stride

from tensilelite.Components.Subtile.Kernel import RegisterTileInfo

from tensilelite.Components.Subtile.LogicalScheduler import EmittedModule

def preshuffle_to_registers_allocate_entry_address(self):
    if preshuffle_to_registers_n2048_gate(self.states.kernel):
        self._mxoptN2048WeightAddress = self.vgprPool.checkOut(3, tag='n2048 direct weight address')
        self._mxoptN2048WeightResource = self.sgprPool.checkOutAligned(5, 32, tag='n2048 direct weight resource', preventOverflow=False)
        return
    if mxopt.variant(self.states.kernel, "preshuffle-to-registers") in {"mt128", "n512", "n32"}:
        return
    self._mxfp8WindowAddress=self.vgprPool.checkOut(2,tag='mxfp8EntryWindowAddress')

def preshuffle_to_registers_allocate_weight_tiles(self):
    if mxopt.variant(self.states.kernel, "preshuffle-to-registers") in {"mt128", "n512", "n32", "n2048"}:
        return
    self._mxfp8WeightRegs=self.vgprPool.checkOutAligned(80,4,tag='mxfp8WholeKWeightTiles')


def preshuffle_to_registers_reject_missing_preshuffle(printRejectionReason, state):
    # Import cycle: Solution -> mxopt.common -> Solution.
    from tensilelite.SolutionStructs.Solution import reject
    reject(state,printRejectionReason,"preshuffle-to-registers requires native COL16_4R16 one-wave chain")
    return True

def preshuffle_to_registers_require_fused_store(fields):
    fields.append(('PostLoopFusedStore',1))

def preshuffle_to_registers_combine_unused_workgroup_ids(bad, module, rawWg):
    module.add(SOrB32(dst=sgpr(bad),src0=sgpr(rawWg+1),src1=sgpr(rawWg+2)))

def preshuffle_to_registers_set_activation_strip_offsets(module, writer):
    for i,rl in enumerate(writer.states.b.tileInfo.localSubtilesRegister):
        for index in rl:module.add(SMovB32(dst=sgpr(index),src=i*16*mxopt.common.common_exact_shape_k(writer.states.kernel)))


def preshuffle_to_registers_initialize_lds_write_bases(m, writer):
    for tc in ('A', 'B', 'MXSA', 'MXSB'):
        m.add(SMovB32(dst=sgpr('LocalWriteBaseAddr'+tc), src=common_lds_offset(writer, tc)))
    return m

def preshuffle_to_registers_place_n128_weight_tiles(kernel, writer):
    writer._mxfp8ExactLdsOffsets={"A":0,"B":16384,"MXSA":4096,"MXSB":0}
    writer._mxfp8ExactBStageStride=16384
    kernel["LdsNumBytes"]=max(kernel["LdsNumBytes"],98304)

def preshuffle_to_registers_place_n32_weight_tiles(kernel, writer):
    panel=mxopt.common.common_k_stages(kernel)*8192
    writer._mxfp8ExactLdsOffsets = {"A": 0, "B": 0, "MXSA": panel, "MXSB": panel+2048}
    writer._mxfp8ExactBStageStride = 8192
    kernel["LdsNumBytes"] = max(kernel["LdsNumBytes"], panel+8192)



def preshuffle_to_registers_read_remaining_weight_tile(placement, self):
    return preshuffle_to_registers_build_register_weight_read(self.writer,self.kernel,placement,self._mxfp8FixedTile)

def preshuffle_to_registers_weight_mfma_registers(self, subIterK):
    aTile=RegisterTileInfo(self.writer.vgprPool)
    for r in range(8):
        aTile.append(self.writer._mxfp8WeightRegs+(self._mxfp8FixedTile%5 if mxopt.common.common_has_eight_stage_schedule(self.kernel) else self._mxfp8FixedTile)*16+subIterK*8+r)
    return aTile

def preshuffle_to_registers_activation_read_stage(placement, self):
    stage = None
    fixed=getattr(self,'_mxfp8FixedTile',None)
    if fixed is not None:
        stage=fixed+placement.mtIteration+((4 if mxopt.common.common_has_eight_stage_schedule(self.kernel) else 1) if mxopt.enabled(self.kernel, "activation-lookahead") else 0)
    elif getattr(self,'_mxfp8AcceptedPreloop',False):
        stage=placement.mtIteration
    seed=getattr(self,'_mxfp8BSeedStage',None)
    if seed is not None:stage=seed
    return stage

def preshuffle_to_registers_release_weight_resources(writer):
    if preshuffle_to_registers_n2048_gate(writer.states.kernel):
        writer.vgprPool.checkIn(writer._mxoptN2048WeightAddress)
        writer.sgprPool.checkIn(writer._mxoptN2048WeightResource)
        return
    if mxopt.variant(writer.states.kernel, "preshuffle-to-registers") in {"mt128", "n512", "n32"}:
        return
    writer.vgprPool.checkIn(writer._mxfp8WeightRegs)
    writer.vgprPool.checkIn(writer._mxfp8WindowAddress)

def preshuffle_to_registers_load_early_weight_tiles(kernel, rawWg, writer):
    return preshuffle_to_registers_build_early_register_loads(writer,kernel,rawWg)

def preshuffle_to_registers_insert_activation_seed(exact, kernel, self, writer):
    group=exact[0][0]
    frontier=next(i for i,em in enumerate(group) if em.opType=='wait_gr')
    group.insert(frontier, EmittedModule(
        moduleId=max(em.moduleId for em in group)+1,
        instructions=list(mxopt.activation_lookahead.activation_lookahead_build_activation_seed(
            self,
            writer,
            kernel,
            record=True,
        ).flatitems(
                          ))))

def preshuffle_to_registers_address(writer,module,v):
    twoWave=(mxopt.common.common_uses_two_wave_layout(writer.states.kernel))
    module.add(VAndB32(dst=vgpr(v),src0=63,src1=vgpr('Serial')))
    module.add(VLShiftRightB32(dst=vgpr(v+1),shiftHex=4,src=vgpr(v)))
    module.add(VAndB32(dst=vgpr(v),src0=15,src1=vgpr(v)))
    module.add(VLShiftLeftB32(dst=vgpr(v),shiftHex=4,src=vgpr(v)))
    module.add(VLShiftLeftB32(dst=vgpr(v+1),shiftHex=8,src=vgpr(v+1)))
    module.add(VAddU32(dst=vgpr(v),src0=vgpr(v),src1=vgpr(v+1)))
    if twoWave:
        module.add(VLShiftRightB32(dst=vgpr(v+1),shiftHex=6,src=vgpr('Serial')))
        module.add(VMulU32U24(dst=vgpr(v+1),src0=16*mxopt.common.common_exact_shape_k(writer.states.kernel),src1=vgpr(v+1)))
        module.add(VAddU32(dst=vgpr(v),src0=vgpr(v),src1=vgpr(v+1)))


def preshuffle_to_registers_build_early_register_loads(writer,kernel,rawWg):
    module=Module('Mxfp8 early register weight tiles')
    writer._mxfp8PreloadedRequests=[]
    with writer.allocTmpSgpr(6,alignment=4,tag='mxfp8RegisterResource') as st:
        srd,tmp=st.idx,st.idx+4
        module.add(SMulI32(dst=sgpr(tmp),src0=sgpr(rawWg),src1=kernel["MacroTile0"]*mxopt.common.common_exact_shape_k(kernel)))
        module.add(SAddU32(dst=sgpr(srd),src0=sgpr(writer.sgprs['AddressA']),src1=sgpr(tmp)))
        module.add(SAddCU32(dst=sgpr(srd+1),src0=sgpr(writer.sgprs['AddressA']+1),src1=0))
        module.add(SMovB32(dst=sgpr(srd+2),src=kernel["MacroTile0"]*mxopt.common.common_exact_shape_k(kernel)))
        module.add(SMovB32(dst=sgpr(srd+3),src='Srd127_96'))
        v=writer._mxfp8WindowAddress
        preshuffle_to_registers_address(writer,module,v)
        for t in range((3 if mxopt.common.common_has_n128_output(kernel) and mxopt.enabled(
            kernel,
            'prefetch-lookahead',
        ) else 2) if mxopt.enabled(
                kernel,
                'entry-fill',
            ) else common_early_weight_count(kernel)):
            if (mxopt.enabled(kernel, 'prefetch-lookahead')
                and mxopt.prefetch_lookahead.prefetch_lookahead_wait_for_early_weights_applies(t, kernel)
            ):
                mxopt.prefetch_lookahead.prefetch_lookahead_wait_for_early_weights(module)
            for i in range(4):
                module.add(BufferLoadB128(dst=vgpr(writer._mxfp8WeightRegs+(t%5 if mxopt.common.common_has_eight_stage_schedule(kernel) else t)*16+i*4,4),vaddr=vgpr(v),saddr=sgpr(srd,4),soffset=0,mubuf=MUBUFModifiers(offen=True,nt=True,offset12=i*1024)))
                writer._mxfp8PreloadedRequests.append(('A',t,i//2))
            module.add(SAddU32(dst=sgpr(srd),src0=sgpr(srd),src1=4096))
            module.add(SAddCU32(dst=sgpr(srd+1),src0=sgpr(srd+1),src1=0))
    module.add(SMovB32(dst=sgpr('Mxfp8EarlyA'),src=1))
    return module

def preshuffle_to_registers_build_register_weight_read(writer,kernel,placement,fixed):
    if mxopt.enabled(kernel, "prefetch-lookahead") and mxopt.common.common_has_eight_stage_schedule(kernel):
        return mxopt.prefetch_lookahead.prefetch_lookahead_load_rolling_weights(writer, kernel, placement, fixed)
    t=fixed+placement.mtIteration
    if t<common_early_weight_count(kernel) or t>=mxopt.common.common_k_stages(kernel):return []
    module=Module('Mxfp8 native spread register weight read')
    v=writer._mxfp8WindowAddress
    h=placement.tiles.subIterK_start
    # The exact owner can issue the whole register tile at its first native
    # spread placement. Its second placement then has no remaining request.
    if h:return []
    for i in range(4):
        module.add(BufferLoadB128(dst=vgpr(writer._mxfp8WeightRegs+(t%5 if mxopt.common.common_has_eight_stage_schedule(kernel) else t)*16+i*4,4),vaddr=vgpr(v),saddr=sgpr('SrdA',4),soffset=0,mubuf=MUBUFModifiers(offen=True,nt=True,offset12=i*1024)))
    return list(module.flatitems())

def preshuffle_to_registers_load_remaining_entry_weights(writer,kernel,tile,srd,initialize=False,record=True):
    """Fill a native register tile between initial activation request groups."""
    module=Module('native interleaved entry register weights')
    tmp=srd+4
    if tile==2 or initialize:
        if mxopt.common.common_has_n128_output(kernel) and tile<4 and not initialize:
            with writer.allocTmpSgpr(1,tag='mxfp8WindowTokenMap') as mapTmp:
                mxopt.specialized_prologue.specialized_prologue_map_n128(kernel,module,writer._mxfp8EntrySavedWg,tmp,mapTmp.idx)
            module.add(SMulI32(dst=sgpr(tmp),src0=sgpr(tmp),src1=kernel["MacroTile0"]*mxopt.common.common_exact_shape_k(kernel)))
        else:module.add(SMulI32(dst=sgpr(tmp),src0=sgpr(writer._mxfp8EntrySavedWg),src1=kernel["MacroTile0"]*mxopt.common.common_exact_shape_k(kernel)))
        module.add(SAddU32(dst=sgpr(srd),src0=sgpr(writer.sgprs['AddressA']),src1=sgpr(tmp)))
        module.add(SAddCU32(dst=sgpr(srd+1),src0=sgpr(writer.sgprs['AddressA']+1),src1=0))
        module.add(SAddU32(dst=sgpr(srd),src0=sgpr(srd),src1=tile*4096))
        module.add(SAddCU32(dst=sgpr(srd+1),src0=sgpr(srd+1),src1=0))
        module.add(SMovB32(dst=sgpr(srd+2),src=kernel["MacroTile0"]*mxopt.common.common_exact_shape_k(kernel)))
        module.add(SMovB32(dst=sgpr(srd+3),src='Srd127_96'))
    else:
        module.add(SAddU32(dst=sgpr(srd),src0=sgpr(srd),src1=4096))
        module.add(SAddCU32(dst=sgpr(srd+1),src0=sgpr(srd+1),src1=0))
    for i in range(4):
        inst=BufferLoadB128(dst=vgpr(writer._mxfp8WeightRegs+(tile%5 if mxopt.common.common_has_eight_stage_schedule(kernel) else tile)*16+i*4,4),vaddr=vgpr(writer._mxfp8WindowAddress),saddr=sgpr(srd,4),soffset=0,mubuf=MUBUFModifiers(offen=True,nt=True,offset12=i*1024))
        module.add(inst)
        if record:writer._mxfp8PreloadedRequests.append(('A',tile,i//2))
        else:writer._mxfp8Requests[id(inst)]=(inst,('A',tile,i//2))
    return module




def preshuffle_to_registers_skip_preloop_lr(self, em, acceptedPreloop):
    if acceptedPreloop:
        em.instructions=[]
        return True
    skip=Label(self.writer.labels.getNameInc('Mxfp8RegisterAReady'),'')
    em.instructions=[SCmpEQU32(src0=sgpr('Mxfp8EarlyA'),src1=1),SCBranchSCC1(labelName=skip.getLabelName()),*em.instructions,skip]
    return False


def preshuffle_to_registers_can_skip_fused_store_guard(self, kernel):
    """Select the emit fused store guard path."""
    return (mxopt.enabled(
        kernel,
        'specialized-prologue',
    ) and mxopt.variant(
        kernel,
        'specialized-prologue',
    ) != 'geometry') and getattr(self, '_mxfp8FixedStoreOwner', False)


def preshuffle_to_registers_validate_dependencies(printRejectionReason, state):
    if mxopt.variant(state, "preshuffle-to-registers") in ("mt128", "n2048"):
        return False
    """Select the reject missing preshuffle path."""
    return (mxopt.enabled(
        state,
        'preshuffle-to-registers',
        exclude_variants=('mt16',),
    ) and (not mxopt.enabled(
        state,
        'AIHPBLAS-5998-preshuffle',
    ))) and mxopt.preshuffle_to_registers.preshuffle_to_registers_reject_missing_preshuffle(
            printRejectionReason,
            state,
        )


def preshuffle_to_registers_can_skip_weight_lds_reads(tensor, self):
    """Select the emit lr inc path."""
    return tensor == 'A' and getattr(self, '_mxfp8FixedTile', None) is not None


def preshuffle_to_registers_can_weight_mfma_registers(self):
    """Select the weight mfma registers path."""
    return getattr(self, '_mxfp8FixedTile', None) is not None


def preshuffle_to_registers_can_activation_read_stage(tensor):
    """Select the activation read stage path."""
    return tensor == 'B'


def preshuffle_to_registers_can_skip_preloop_lr(self, em, acceptedPreloop):
    if mxopt.variant(self.kernel, "preshuffle-to-registers") in {"mt128", "n512", "n32", "n2048"}:
        return False
    """Select the skip preloop lr path."""
    return (mxopt.enabled(
        self.kernel,
        'preshuffle-to-registers',
        exclude_variants=('mt16',),
    ) and getattr(self, '_mxfp8Preloop', False) and (em.opType == 'lr') and (em.source.tensor == 'A')) and mxopt.preshuffle_to_registers.preshuffle_to_registers_skip_preloop_lr(
            self,
            em,
            acceptedPreloop,
        )


def preshuffle_to_registers_stage_write_base(kernel, writer, tensor, stage, write_base, m0_offset, k_offset):
    assert tensor == "B" and mxopt.enabled(kernel, "preshuffle-to-registers", exclude_variants=('mt16',))
    offset = stage * common_stage_stride(writer, tensor) + m0_offset - k_offset
    if mxopt.common.common_uses_two_wave_layout(kernel):
        return SAddU32(dst=mgpr(0), src0=sgpr(write_base), src1=offset)
    return SMovB32(dst=mgpr(0), src=common_lds_offset(writer, tensor) + offset)


def preshuffle_to_registers_insert_activation_seed_applies(kernel):
    """Select insert activation seed for this schedule."""
    return mxopt.common.common_has_single_n32_grid(kernel) and mxopt.common.common_has_n32_output(kernel) or mxopt.enabled(
        kernel,
        'activation-lookahead',
    )


def preshuffle_to_registers_mt128_allocate(writer, state):
    preshuffle_to_registers_mt128_scale_bank_lease(writer, state)
    if mxopt.enabled(writer.states.kernel,"early-weight-loads") and mxopt.early_weight_loads.early_weight_loads_n2048_gate(writer.states.kernel):
        mxopt.early_weight_loads.early_weight_loads_n2048_allocate(writer,state)
        return
    if mxopt.enabled(writer.states.kernel, 'prologue-trim'):
        state.update(weight_buffers=writer._mxoptEarlyWeightBanks, weight_lease=writer._mxoptEarlyWeightLease)
        return
    base = (writer.vgprPool.checkOutAligned((state.get('weight_banks', 3)-1)*32, 4,
        tag='mxopt cyclic weight tiles', preventOverflow=False) if state.get('weight_banks', 3) > 1 else None)
    buffers = [state['emitter'].vgprTilesA]
    for bank in range(state.get('weight_banks', 3)-1):
        tiles = []
        for tile in range(4):
            reg = RegisterTileInfo(writer.vgprPool)
            for offset in range(8):
                reg.append(base+bank*32+tile*8+offset)
            tiles.append(reg)
        buffers.append(tiles)
    state.update(weight_buffers=buffers, weight_lease=base)


def preshuffle_to_registers_mt128_gr(state):
    tiles = state['weight_buffers'][state['issue_tile']%len(state['weight_buffers'])]
    groups = []
    for group in range(2):
        for half in range(2):
            for chunk in range(2):
                groups.append([BufferLoadB128(dst=vgpr(list(tiles[half*2+group])[chunk*4], 4),
                    vaddr=vgpr(state['shuffle'][0]), saddr=sgpr('SrdA', 4),
                    soffset=0 if group == 0 else sgpr(state['second_group']),
                    mubuf=MUBUFModifiers(offen=True, nt=state.get("weight_nt",True), offset12=half*2048+chunk*1024))])
    if mxopt.enabled(state['emitter'].kernel,'decoupled-weight-waits') and mxopt.decoupled_weight_waits.decoupled_weight_waits_n2048_gate(state['emitter'].kernel):
        groups=mxopt.decoupled_weight_waits.decoupled_weight_waits_n2048_weight_groups(groups)
    return groups


def preshuffle_to_registers_mt128_mfmas(scheduler, state):
    emitter = state['emitter']
    saved = emitter.vgprTilesA
    saved_tile = getattr(emitter.writer, '_mxoptMt128CurrentTile', None)
    emitter.writer._mxoptMt128CurrentTile = state['current_tile']
    saved_sb = emitter.vgprTilesSB
    if mxopt.enabled(emitter.kernel, 'decoupled-weight-waits'):
        emitter.vgprTilesSB = mxopt.decoupled_weight_waits.decoupled_weight_waits_mt128_scale_tiles(emitter.writer, state)
    emitter.vgprTilesA = state['weight_buffers'][state['current_tile']%len(state['weight_buffers'])]
    try:
        groups = [list(emitter.emit_mfma(scheduler._partitions[0][half].mfma, 0)) for half in (0, 1)]
        if (mxopt.enabled(emitter.kernel, 'AIHPBLAS-5999-compact-scales')
                and state['current_tile'] < 23):
            # The packed scale is ready for MFMA0; its second consumer needs one more cycle.
            groups[0].insert(1, SNop(0))
        if mxopt.enabled(emitter.kernel,'decoupled-weight-waits') and mxopt.decoupled_weight_waits.decoupled_weight_waits_n2048_gate(emitter.kernel):
            groups=mxopt.decoupled_weight_waits.decoupled_weight_waits_n2048_mfmas(state,groups)
        if mxopt.enabled(emitter.kernel,'cross-tile-lds-prefetch') and mxopt.cross_tile_lds_prefetch.cross_tile_lds_prefetch_n2048_gate(emitter.kernel):
            groups=mxopt.cross_tile_lds_prefetch.cross_tile_lds_prefetch_n2048_operands(emitter,state,groups)
        if mxopt.enabled(emitter.kernel,'byte-scale-reads') and mxopt.byte_scale_reads.byte_scale_reads_n2048_gate(emitter.kernel):
            groups=mxopt.byte_scale_reads.byte_scale_reads_n2048_operands(groups)
        return groups
    finally:
        emitter.vgprTilesA = saved
        emitter.vgprTilesSB = saved_sb
        emitter.writer._mxoptMt128CurrentTile = saved_tile


def preshuffle_to_registers_mt128_terminal(scheduler, state, events):
    mfmas = preshuffle_to_registers_mt128_mfmas(scheduler, state)
    for partition in events:
        for half, group in enumerate(partition):
            for em in group:
                if em.opType == 'mfma':
                    em.instructions = mfmas[half]


def preshuffle_to_registers_mt128_scale_bank_lease(writer, state):
    """Match the hand scale operands while this native owner is emitted."""
    kernel = writer.states.kernel
    if not (mxopt.enabled(kernel, 'load-spread') and mxopt.enabled(kernel, 'prologue-trim') and mxopt.prologue_trim.prologue_trim_mt128_gate(kernel)):
        return
    base = writer.vgprPool.checkOutAligned(4, 4, tag='mxopt paired scale banks', preventOverflow=False)
    emitter = state['emitter']
    state['scale_bank_lease'] = base
    state['scale_bank_saved'] = emitter.vgprTilesSA, emitter.vgprTilesSB
    a = RegisterTileInfo(writer.vgprPool); a.append(base+3)
    b = RegisterTileInfo(writer.vgprPool); b.append(base)
    emitter.vgprTilesSA, emitter.vgprTilesSB = [a, a], [b, b]


def preshuffle_to_registers_mt128_release_scale_banks(writer, state):
    if 'scale_bank_lease' not in state:
        return
    state['emitter'].vgprTilesSA, state['emitter'].vgprTilesSB = state.pop('scale_bank_saved')
    writer.vgprPool.checkIn(state.pop('scale_bank_lease'))



def preshuffle_to_registers_mt16_weights(writer,kernel,tile,early=False):
    groups=[]
    bank=64+(tile%2)*64
    for index in range(16):
        group=Module('MT16 register weight request')
        group.add(BufferLoadB128(dst=vgpr(bank+index*4,4),vaddr=vgpr(1),saddr=sgpr(60,4),soffset=0,
            mubuf=MUBUFModifiers(offen=True,nt=True,offset12=(index%4)*1024)))
        if index%4==3:
            group.add(SAddU32(dst=sgpr(60),src0=sgpr(60),src1=4096))
            group.add(SAddCU32(dst=sgpr(61),src0=sgpr(61),src1=0))
        groups.append(group)
    if tile == 0 and not early and mxopt.variant(kernel,'kernarg-preload-loads') == 'mt16':
        return mxopt.kernarg_preload_loads.kernarg_preload_loads_mt16_skip_loaded(writer,kernel,groups)
    return groups


def preshuffle_to_registers_mt16_loop(writer,kernel):
    return mxopt.common.common_mt16_loop(writer,kernel,preshuffle_to_registers_mt16_weights,True)

def preshuffle_to_registers_n512_gate(kernel, tensor):
    return (tensor == 'A' and mxopt.variant(kernel, 'preshuffle-to-registers') == 'n512'
        and mxopt.aihpblas_5998_preshuffle.aihpblas_5998_preshuffle_n512_gate(kernel))


def preshuffle_to_registers_n512_issue(emitter, bank, initialize=False):
    """Issue one COL16 panel without changing the native activation schedule."""
    writer=emitter.writer
    module=Module('n512 two-bank register weight issue')
    if initialize:
        emitter._mxoptN512RegisterLease=writer.vgprPool.checkOutAligned(36,4,tag='n512 native weight pipeline',preventOverflow=False)
        address=emitter._mxoptN512RegisterLease+32
        module.add(VAndB32(dst=vgpr(address),src0=63,src1=vgpr('Serial')))
        module.add(VLShiftRightB32(dst=vgpr(address+1),shiftHex=4,src=vgpr(address)))
        module.add(VAndB32(dst=vgpr(address),src0=15,src1=vgpr(address)))
        module.add(VLShiftLeftB32(dst=vgpr(address),shiftHex=4,src=vgpr(address)))
        module.add(VLShiftLeftB32(dst=vgpr(address+1),shiftHex=8,src=vgpr(address+1)))
        module.add(VAddU32(dst=vgpr(address),src0=vgpr(address),src1=vgpr(address+1)))
        module.add(VLShiftRightB32(dst=vgpr(address+1),shiftHex=6,src=vgpr('Serial')))
        module.add(VMulU32U24(dst=vgpr(address+1),src0=16*5120,src1=vgpr(address+1)))
        module.add(VAddU32(dst=vgpr(address),src0=vgpr(address),src1=vgpr(address+1)))
    else: address=emitter._mxoptN512RegisterLease+32
    if initialize:
        emitter._mxoptN512RegisterSrd=writer.sgprPool.checkOutAligned(4,4,tag='n512 native weight SRD',preventOverflow=False)
    srd=emitter._mxoptN512RegisterSrd
    if initialize:
        with writer.allocTmpSgpr(1,tag='n512 register panel offset') as lease:
            module.add(SMulI32(dst=sgpr(lease.idx),src0=sgpr('WorkGroup0'),src1=64*5120))
            module.add(SAddU32(dst=sgpr(srd),src0=sgpr('AddressA'),src1=sgpr(lease.idx)))
            module.add(SAddCU32(dst=sgpr(srd+1),src0=sgpr('AddressA+1'),src1=0))
        module.add(SMovB32(dst=sgpr(srd+2),src=64*5120))
        module.add(SMovB32(dst=sgpr(srd+3),src='Srd127_96'))
    for chunk in range(4):
        module.add(BufferLoadB128(dst=vgpr(emitter._mxoptN512RegisterLease+bank*16+chunk*4,4),vaddr=vgpr(address),saddr=sgpr(srd,4),soffset=0,mubuf=MUBUFModifiers(offen=True,offset12=chunk*1024)))
    module.add(SAddU32(dst=sgpr(srd),src0=sgpr(srd),src1=4096))
    module.add(SAddCU32(dst=sgpr(srd+1),src0=sgpr(srd+1),src1=0))
    return list(module.flatitems())


def preshuffle_to_registers_n512_gr(emitter, placement):
    if getattr(emitter,'_mxfp8Preloop',False) and placement.mtIteration==0:
        return preshuffle_to_registers_n512_issue(emitter,0,initialize=True)
    return []


def preshuffle_to_registers_n512_prefetch(emitter, placement, unroll_iter):
    if placement.subIterK or getattr(emitter.writer,'_mxoptN512NativeOwner',False):return []
    # Import cycle: InstructionEmitter owns these hooks and the extended wait type.
    from tensilelite.Components.Subtile.InstructionEmitter import SWaitCntEx
    final=getattr(emitter,'_mxoptN512FinalRead',False)
    bank=1 if getattr(emitter,'_mxoptN512Ngll',False) else (unroll_iter+1)%2
    instructions=[SWaitCntEx(vlcnt=0 if final else 6,adjustVmcnt=False,comment='n512 current weight bank ready; native next-tile reads remain')]
    if not final:instructions.extend(preshuffle_to_registers_n512_issue(emitter,bank))
    return instructions


def preshuffle_to_registers_n512_mfma_bank(emitter, half, unroll_iter):
    if getattr(emitter.writer,'_mxoptN512NativeOwner',False):return emitter.vgprTilesA[half]
    bank=1 if getattr(emitter,'_mxoptN512FinalRead',False) else 0 if getattr(emitter,'_mxoptN512Ngll',False) else unroll_iter%2
    tile=RegisterTileInfo(emitter.writer.vgprPool)
    for index in range(8):tile.append(emitter._mxoptN512RegisterLease+bank*16+half*8+index)
    return tile


def preshuffle_to_registers_n512_wait(emitter, source):
    # Import cycle: InstructionEmitter owns these hooks and the extended wait type.
    from tensilelite.Components.Subtile.InstructionEmitter import SWaitCntEx
    counts=source.wait_gr_counts
    pending=0 if not counts or not counts.A else 4+counts.B+counts.SA+counts.SB
    return [SWaitCntEx(vlcnt=pending,adjustVmcnt=False,comment='n512 native publication with one future register weight tile')]


def preshuffle_to_registers_n512_release(emitter):
    if hasattr(emitter,'_mxoptN512RegisterLease'):
        emitter.writer.vgprPool.checkIn(emitter._mxoptN512RegisterLease)
        emitter.writer.sgprPool.checkIn(emitter._mxoptN512RegisterSrd)


def preshuffle_to_registers_n512_populate_final(emitter, events, unroll_iter):
    # NGLL leaves LoopCounterL at two; final high-half reads belong to tile+1.
    emitter._mxoptN512FinalRead = True
    try:
        emitter.populate(events, unroll_iter=unroll_iter)
    finally:
        emitter._mxoptN512FinalRead = False


def preshuffle_to_registers_n512_ring_allocate(writer, module, state):
    base = writer._mxoptN512EarlyWeights if mxopt.enabled(writer.states.kernel, 'early-weight-loads') else writer.vgprPool.checkOutAligned(16*state['weight_count'],4,tag='n512 ring weight banks',preventOverflow=False)
    state['weight_lease'] = base
    state['weight_banks'] = []
    for stage in range(state['weight_count']):
        tiles = []
        for half in range(2):
            tile = RegisterTileInfo(writer.vgprPool)
            for index in range(8):tile.append(base+stage*16+half*8+index)
            tiles.append(tile)
        state['weight_banks'].append(tiles)
    address, scratch = state['weight_address']
    module.add(VAndB32(dst=vgpr(address),src0=15,src1=vgpr('Serial')))
    module.add(VLShiftLeftB32(dst=vgpr(address),shiftHex=4,src=vgpr(address)))
    module.add(VAndB32(dst=vgpr(scratch),src0=63,src1=vgpr('Serial')))
    module.add(VLShiftRightB32(dst=vgpr(scratch),shiftHex=4,src=vgpr(scratch)))
    module.add(VLShiftLeftB32(dst=vgpr(scratch),shiftHex=8,src=vgpr(scratch)))
    module.add(VAddU32(dst=vgpr(address),src0=vgpr(address),src1=vgpr(scratch)))
    module.add(VLShiftRightB32(dst=vgpr(scratch),shiftHex=6,src=vgpr('Serial')))
    module.add(VMulU32U24(dst=vgpr(scratch),src0=16*5120,src1=vgpr(scratch)))
    module.add(VAddU32(dst=vgpr(address),src0=vgpr(address),src1=vgpr(scratch)))


def preshuffle_to_registers_n512_ring_issue(state, tile):
    groups = []
    for half in range(2):
        bank = list(state['weight_banks'][tile%state['weight_count']][half])
        for chunk in range(2):
            groups.append([BufferLoadB128(dst=vgpr(bank[chunk*4],4),vaddr=vgpr(state['weight_address'][0]),
                saddr=sgpr('SrdA',4),soffset=0,mubuf=MUBUFModifiers(offen=True,offset12=half*2048+chunk*1024))])
    return groups


def preshuffle_to_registers_n512_ring_mfmas(scheduler, state, tile):
    emitter = scheduler._emitter
    saved = emitter.vgprTilesA
    scales = emitter.vgprTilesSA
    compact = mxopt.enabled(emitter.kernel,'AIHPBLAS-5999-compact-scales')
    if compact:
        bank = RegisterTileInfo(emitter.writer.vgprPool)
        bank.append(state['compact_lease']+2+(2*(tile%2) if 'operand_banks' in state else 0))
        emitter.vgprTilesSA = [bank]*len(scales)
    emitter.writer._mxoptN512NativeOwner = True
    emitter.vgprTilesA = saved[:]
    try:
        for half in range(2):
            index = scheduler._partitions[0][half].mfma.vgpr_tile_maps['A'][0][0]
            emitter.vgprTilesA[index] = state['weight_banks'][tile%state['weight_count']][half]
        return [list(emitter.emit_mfma(scheduler._partitions[0][half].mfma,0)) for half in range(2)]
    finally:
        emitter.vgprTilesA = saved
        emitter.vgprTilesSA = scales
        emitter.writer._mxoptN512NativeOwner = False


def preshuffle_to_registers_n32_gate(kernel):
    return (mxopt.variant(kernel,"preshuffle-to-registers") == "n32"
        and mxopt.aihpblas_5998_preshuffle.aihpblas_5998_preshuffle_n32_gate(kernel))


def preshuffle_to_registers_n32_allocate(writer, state, alignment=4):
    if hasattr(writer,"_mxoptN32EntryWeightState"):
        state.update(writer._mxoptN32EntryWeightState)
        return
    base = writer.vgprPool.checkOutAligned(128,alignment,tag="n32 four register weight banks",preventOverflow=False)
    state["weight_lease"] = base
    state["weight_banks"] = []
    for bank in range(4):
        tiles = []
        for tile in range(4):
            reg = RegisterTileInfo(writer.vgprPool)
            for offset in range(8):reg.append(base+bank*32+tile*8+offset)
            tiles.append(reg)
        state["weight_banks"].append(tiles)
    state.update(read_bank=0, issue_bank=0)


def preshuffle_to_registers_n32_gr(scheduler, state):
    address = scheduler._emitter.tileInfoMap["A"].sharedVgprGROffset[0]
    tiles = state["weight_banks"][state["issue_bank"]%4]
    return [[BufferLoadB128(dst=vgpr(list(tiles[half*2+group])[chunk*4],4),
        vaddr=vgpr(address),saddr=sgpr("SrdA",4),
        soffset=0 if group == 0 else sgpr(state["shuffle_stride"]),
        mubuf=MUBUFModifiers(offen=True,nt=True,offset12=half*2048+chunk*1024))]
        for group in range(2) for half in range(2) for chunk in range(2)]


def preshuffle_to_registers_n32_mfmas(scheduler, state):
    saved = scheduler._emitter.vgprTilesA
    scheduler._emitter.vgprTilesA = state["weight_banks"][state["read_bank"]%4]
    try:
        return mxopt.lds_ring.lds_ring_mt128_native_mfmas(scheduler)
    finally:
        scheduler._emitter.vgprTilesA = saved


def preshuffle_to_registers_n32_loop(scheduler, writer, kernel, state, distance):
    """Retain a runtime bank dispatcher until the k-loop-unroll row."""
    module = Module("n32 rolled four-bank weight pipeline")
    loop = Label(writer.labels.getNameInc("MxoptN32RegisterLoop"),"")
    done = Label(writer.labels.getNameInc("MxoptN32RegisterBodyDone"),"")
    banks = [Label(writer.labels.getNameInc("MxoptN32WeightBank"),"") for _ in range(4)]
    with writer.allocTmpSgpr(1,tag="n32 runtime register bank") as lease:
        module.add(SMovB32(dst=sgpr(lease.idx),src=0))
        module.add(SMovB32(dst=sgpr(state["count"]),src=5-distance))
        module.add(loop)
        for bank in range(3):
            module.add(SCmpEQU32(src0=sgpr(lease.idx),src1=bank))
            module.add(SCBranchSCC1(labelName=banks[bank].getLabelName()))
        module.add(SBranch(labelName=banks[3].getLabelName()))
        for bank in range(4):
            module.add(banks[bank])
            state.update(read_bank=bank,issue_bank=(bank+distance)%4)
            module.add(mxopt.lds_ring.lds_ring_splitk128_body(scheduler,writer,kernel,state,True,True,distance))
            module.add(SBranch(labelName=done.getLabelName()))
        module.add(done)
        module.add(SAddU32(dst=sgpr(lease.idx),src0=sgpr(lease.idx),src1=1))
        module.add(SAndB32(dst=sgpr(lease.idx),src0=sgpr(lease.idx),src1=3))
        module.add(SSubU32(dst=sgpr(state["count"]),src0=sgpr(state["count"]),src1=1))
        module.add(SCmpEQU32(src0=sgpr(state["count"]),src1=0))
        module.add(SCBranchSCC0(labelName=loop.getLabelName()))
    for tile in range(5-distance,5):
        state["read_bank"] = tile%4
        module.add(mxopt.lds_ring.lds_ring_splitk128_body(scheduler,writer,kernel,state,False,tile<4,5-tile))
    return module


def preshuffle_to_registers_n512_populate_ngll(emitter, events, unroll_iter):
    emitter._mxoptN512Ngll=True
    try:emitter.populate(events, unroll_iter=unroll_iter)
    finally:emitter._mxoptN512Ngll=False


def preshuffle_to_registers_n512_prepare_group(emitter, group, unroll_iter):
    mfma=next((em for em in group if em.opType=='mfma'),None)
    wait=next((em for em in group if em.opType=='wait_lr'),None)
    if mfma is not None and wait is not None:
        wait.instructions.extend(preshuffle_to_registers_n512_prefetch(emitter,mfma.source,unroll_iter))


def preshuffle_to_registers_n32_seed_fourth(module, scheduler, state):
    """Fill all four weight banks while the activation ring retains three stages."""
    state['issue_bank']=3
    for group in preshuffle_to_registers_n32_gr(scheduler,state):
        module.addItems(group)
    state['fourth_weight_seeded']=True


def preshuffle_to_registers_n32_refill_seeded(state):
    return state.get('fourth_weight_seeded',False) and state['read_bank']==0


def preshuffle_to_registers_n32_seed_frontier(state):
    if state.get('fourth_weight_seeded'):state['frontier_bias']+=8

def preshuffle_to_registers_n2048_gate(kernel):
    return (mxopt.variant(kernel, 'preshuffle-to-registers') == 'n2048'
            and mxopt.common.common_has_n2048_tile(kernel))


def preshuffle_to_registers_n2048_entry(writer):
    module = Module('COL16_4R16 direct weight resources')
    address, resource = writer._mxoptN2048WeightAddress, writer._mxoptN2048WeightResource
    module.add(SMovB32(dst=sgpr(resource), src=sgpr('SrdA')))
    module.add(SMovB32(dst=sgpr(resource+1), src=sgpr('SrdA+1')))
    module.add(SMovB32(dst=sgpr(resource+2), src="0x80000000"))
    module.add(SMovB32(dst=sgpr(resource+3), src=sgpr('SrdA+3')))
    module.add(SMovB32(dst=sgpr(resource+4), src=16*5120))
    module.add(VAndB32(dst=vgpr(address), src0=63, src1=vgpr('Serial')))
    module.add(VLShiftRightB32(dst=vgpr(address+1), shiftHex=4, src=vgpr(address)))
    module.add(VLShiftLeftB32(dst=vgpr(address+1), shiftHex=8, src=vgpr(address+1)))
    module.add(VAndB32(dst=vgpr(address), src0=15, src1=vgpr(address)))
    module.add(VLShiftLeftB32(dst=vgpr(address), shiftHex=4, src=vgpr(address)))
    module.add(VAddU32(dst=vgpr(address), src0=vgpr(address), src1=vgpr(address+1)))
    module.add(VLShiftRightB32(dst=vgpr(address+1), shiftHex=6, src=vgpr('Serial')))
    module.add(VMulU32U24(dst=vgpr(address+1), src0=32*5120, src1=vgpr(address+1)))
    module.add(VAddU32(dst=vgpr(address), src0=vgpr(address), src1=vgpr(address+1)))
    return module


def preshuffle_to_registers_n2048_pipeline_gate(kernel):
    return preshuffle_to_registers_n2048_gate(kernel) and not mxopt.enabled(kernel,'decoupled-weight-waits')


def preshuffle_to_registers_n2048_issue(emitter, bank):
    module = Module('COL16 native two-bank weights')
    writer = emitter.writer
    native = min(v for tile in emitter.vgprTilesA for v in tile)
    target = native if bank == 0 else emitter._mxoptN2048RegisterBank
    resource, address = writer._mxoptN2048WeightResource, writer._mxoptN2048WeightAddress
    for half in range(2):
        for group in range(2):
            for chunk in range(2):
                module.add(BufferLoadB128(dst=vgpr(target+half*16+group*8+chunk*4,4),
                    vaddr=vgpr(address),saddr=sgpr(resource,4),soffset=0 if group == 0 else sgpr(resource+4),
                    mubuf=MUBUFModifiers(offen=True,offset12=half*2048+chunk*1024)))
    module.add(SAddU32(dst=sgpr(resource),src0=sgpr(resource),src1=4096))
    module.add(SAddCU32(dst=sgpr(resource+1),src0=sgpr(resource+1),src1=0))
    return list(module.flatitems())


def preshuffle_to_registers_n2048_global_read(emitter, placement):
    if preshuffle_to_registers_n2048_pipeline_gate(emitter.kernel) and getattr(emitter,'_mxfp8Preloop',False) and placement.mtIteration == 0:
        emitter._mxoptN2048RegisterBank=emitter.writer.vgprPool.checkOutAligned(32,4,tag='n2048 future register weights',preventOverflow=False)
        emitter.writer._mxoptN2048RegisterBank=emitter._mxoptN2048RegisterBank
        return preshuffle_to_registers_n2048_issue(emitter,0)
    return []


def preshuffle_to_registers_n2048_local_read(emitter, placement, unroll_iter):
    if preshuffle_to_registers_n2048_pipeline_gate(emitter.kernel):return []
    return preshuffle_to_registers_n2048_fallback_local_read(emitter,placement,unroll_iter)


def preshuffle_to_registers_n2048_fallback_local_read(emitter, placement, unroll_iter):
    module = Module('direct weights at native operand read placement')
    writer = emitter.writer
    resource, address = writer._mxoptN2048WeightResource, writer._mxoptN2048WeightAddress
    tile_map = placement.vgpr_tile_map[unroll_iter]
    for group in range(placement.tiles.tileId_start,placement.tiles.tileId_end):
        for half in range(placement.tiles.subIterK_start,placement.tiles.subIterK_end):
            tile = emitter.vgprTilesA[tile_map[group]]
            for chunk in range(2):
                module.add(BufferLoadB128(dst=vgpr(list(tile)[chunk*4],4),vaddr=vgpr(address),
                    saddr=sgpr(resource,4),soffset=0 if group==0 else sgpr(resource+4),
                    mubuf=MUBUFModifiers(offen=True,offset12=(half%2)*2048+chunk*1024)))
            if group == 1 and half%2 == 1:
                module.add(SAddU32(dst=sgpr(resource),src0=sgpr(resource),src1=4096))
                module.add(SAddCU32(dst=sgpr(resource+1),src0=sgpr(resource+1),src1=0))
    module.add(N2048DirectWeightWait(vlcnt=0))
    return list(module.flatitems())



def preshuffle_to_registers_n2048_mfma_bank(emitter, group, half, unroll_iter):
    if not preshuffle_to_registers_n2048_pipeline_gate(emitter.kernel):
        return None
    bank=0 if getattr(emitter,'_mxoptN2048FinalTile',False) else getattr(emitter,'_mxoptN2048TerminalBank',unroll_iter%2)
    native=min(v for tile in emitter.vgprTilesA for v in tile)
    target=native if bank == 0 else emitter._mxoptN2048RegisterBank
    tile=RegisterTileInfo(emitter.writer.vgprPool)
    for index in range(8):tile.append(target+half*16+group*8+index)
    return tile


def preshuffle_to_registers_n2048_prepare_group(emitter, group, unroll_iter):
    if getattr(emitter,'_mxfp8Preloop',False):return
    mfma=next((em for em in group if em.opType == 'mfma'),None)
    wait=next((em for em in group if em.opType == 'wait_lr'),None)
    if mfma is None or wait is None or mfma.source.subIterK:return
    bank=getattr(emitter,'_mxoptN2048TerminalBank',unroll_iter%2)
    wait.instructions.append(N2048DirectWeightWait(vlcnt=0 if getattr(emitter,'_mxoptN2048FinalTile',False) else 8,comment='current register operands ready; next activation remains'))
    if bank != 1 or not getattr(emitter,'_mxoptN2048FinalTile',False):
        wait.instructions.extend(preshuffle_to_registers_n2048_issue(emitter,1-bank))


def preshuffle_to_registers_n2048_wait(emitter,source):
    if not preshuffle_to_registers_n2048_pipeline_gate(emitter.kernel):return [N2048PublicationWait(vlcnt=0)]
    counts=source.wait_gr_counts
    pending=0 if not counts or not counts.A else 8+counts.B+counts.SA+counts.SB
    return [N2048PublicationWait(vlcnt=pending,comment='native activation publication, future wave weights remain')]


def preshuffle_to_registers_n2048_populate_terminal(emitter,events,unroll_iter,final):
    emitter._mxoptN2048TerminalBank=1 if final else 0
    emitter._mxoptN2048FinalTile=final
    try:emitter.populate(events,unroll_iter=unroll_iter)
    finally:
        del emitter._mxoptN2048TerminalBank
        del emitter._mxoptN2048FinalTile


def preshuffle_to_registers_n2048_release(emitter):
    emitter.writer.vgprPool.checkIn(emitter._mxoptN2048RegisterBank)
    emitter.writer._mxoptN2048NativeWeightOrigin=min(v for tile in emitter.vgprTilesA for v in tile)


def preshuffle_to_registers_n2048_finish_register_bank(writer):
    module=Module('final native register weight bank')
    module.add(N2048DirectWeightWait(vlcnt=0))
    for index in range(32):
        module.add(VMovB32(dst=vgpr(writer._mxoptN2048NativeWeightOrigin+index),src=vgpr(writer._mxoptN2048RegisterBank+index)))
    return module


class N2048DirectWeightWait(SWaitCnt):
    """The direct operand requests precede this wait inside the LR path."""
    adjustVmcnt = False
    isWaitGr = False

    def __deepcopy__(self, memo):
        return type(self)(vlcnt=self.vlcnt, vscnt=self.vscnt,
                          dscnt=self.dscnt, kmcnt=self.kmcnt,
                          comment=self.comment)


class N2048PublicationWait(N2048DirectWeightWait):
    """Keep the scheduler's publication path and LDS read ordering."""
    isWaitGr = True


def preshuffle_to_registers_n2048_can_finish_register_bank(writer,kernel):
    return preshuffle_to_registers_n2048_pipeline_gate(kernel) and not getattr(writer,'_mxoptN2048FinalBankCopied',False)


def preshuffle_to_registers_n2048_emit_final_bank(scheduler,writer,kernel,label,events,exit_label,unroll_iter,store_cfg,prelude,plain):
    module=Module('final bank before native store setup')
    module.add(preshuffle_to_registers_n2048_finish_register_bank(writer))
    writer._mxoptN2048FinalBankCopied=True
    try:module.add(scheduler._emitNllMaybeFused(writer,kernel,label,events,exit_label,unroll_iter,store_cfg,prelude,plain))
    finally:writer._mxoptN2048FinalBankCopied=False
    return module
