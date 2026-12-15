# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Separate cross-wave activation and wave-local operand completion."""
from rocisa.container import sgpr, vgpr, accvgpr, MUBUFModifiers
from rocisa.instruction import VAndB32, VLShiftLeftB32, BufferLoadB32, DSLoadB128, SWaitCnt

from tensilelite.Components.Subtile.Kernel import RegisterTileInfo

# The N2048 owner keeps native register maps and LDS atom emission.
import copy
from rocisa.code import Module, Label
from rocisa.code import RegSet
from rocisa.instruction import (SAddU32, SAddCU32, SBarrier,
    SCmpEQU32, SCBranchSCC0, SBranch, VAddU32, VMovB32, MXMFMAInstruction)
from tensilelite.Components.Subtile import mxopt
from tensilelite.Components.Subtile.LogicalScheduler import MFMATileRange, LRPlacement


def decoupled_weight_waits_mt128_allocate(writer, module, state):
    base = writer.vgprPool.checkOut(4, tag='mxopt direct activation scale banks', preventOverflow=False)
    state.update(sb_lease=base, sb_address=base, sb_buffers=[base+1, base+2, base+3])
    module.add(VAndB32(dst=vgpr(base), src0=63, src1=vgpr('Serial')))
    module.add(VLShiftLeftB32(dst=vgpr(base), shiftHex=2, src=vgpr(base)))


def decoupled_weight_waits_mt128_scale_read(state):
    tile = state.get('issue_activation_tile', state['issue_tile'])
    return BufferLoadB32(dst=vgpr(state['sb_buffers'][tile%3]),
        vaddr=vgpr(state['sb_address']), saddr=sgpr('SrdMXSB',4), soffset=0,
        mubuf=MUBUFModifiers(offen=True))


def decoupled_weight_waits_mt128_operand_wait(module, state):
    module.add(SWaitCnt(vlcnt=mxopt.lds_ring.lds_ring_mt128_frontier(state, ('A',) if 'sb_panel_address' in state else ('A', 'SB')),
        comment='decoupled-weight-waits: this wave weights and scales'))


def decoupled_weight_waits_mt128_scale_tiles(writer, state):
    if 'sb_panel_address' in state or decoupled_weight_waits_n2048_gate(writer.states.kernel):
        return state['emitter'].vgprTilesSB
    tile = RegisterTileInfo(writer.vgprPool)
    tile.append(state['sb_buffers'][state['current_tile']%3])
    return [tile, tile]



def decoupled_weight_waits_n2048_gate(kernel):
    return (mxopt.variant(kernel, 'decoupled-weight-waits') == 'n2048'
            and mxopt.common.common_has_n2048_tile(kernel)
            and mxopt.variant(kernel, 'preshuffle-to-registers') == 'n2048')


def decoupled_weight_waits_n2048_activation(scheduler, writer, module, tile, bases):
    """Issue native activation/scale atoms into the selected ping-pong stage."""
    if mxopt.enabled(writer.states.kernel,'wide-row-activation-copies') and mxopt.wide_row_activation_copies.wide_row_activation_copies_n2048_gate(writer.states.kernel):
        return mxopt.wide_row_activation_copies.wide_row_activation_copies_n2048_gr(scheduler,writer,module,tile,bases)
    stage = (mxopt.lds_ring.lds_ring_n2048_stage_offset(writer.states.kernel,tile)
        if mxopt.enabled(writer.states.kernel,'lds-ring') else tile%2*65536)
    setup = Module('activation stage bases')
    for index, tensor in enumerate(('B', 'SA', 'SB')):
        channel = {'B':'B', 'SA':'MXSA', 'SB':'MXSB'}[tensor]
        original = writer.sgprs['LocalWriteBaseAddr'+channel]
        setup.add(SAddU32(dst=sgpr(bases+index), src0=sgpr(original), src1=stage))
        setup.add(RegSet('s', 'sgprLocalWriteBaseAddr'+channel, bases+index))
    tiles = dict(A=MFMATileRange(0,2,0,2), B=MFMATileRange(0,2,0,6))
    groups = []
    for placement in scheduler._make_gr_all_tensors(0, tiles):
        if placement.tensor == 'A' or (mxopt.enabled(writer.states.kernel,'scale-preload') and mxopt.scale_preload.scale_preload_n2048_gate(writer.states.kernel) and placement.tensor in ('SA','SB')):
            continue
        group = Module('native activation request')
        for instruction in scheduler._emitter.emit_gr(placement):
            group.add(instruction)
        groups.append(group)
    if mxopt.enabled(writer.states.kernel,'prefetch-lookahead') and mxopt.prefetch_lookahead.prefetch_lookahead_n2048_activation_gate(writer.states.kernel):
        groups=mxopt.prefetch_lookahead.prefetch_lookahead_n2048_activation_groups(groups)
    for tensor in ('B','MXSA','MXSB'):
        groups[-1].add(RegSet('s', 'sgprLocalWriteBaseAddr'+tensor, writer.sgprs['LocalWriteBaseAddr'+tensor]))
    groups.insert(0,setup)
    return groups


def decoupled_weight_waits_n2048_advance(module, tensors):
    for tensor in tensors:
        stride = 4096 if tensor == 'A' else 256
        module.add(SAddU32(dst=sgpr('Srd'+tensor),src0=sgpr('Srd'+tensor),src1=stride))
        module.add(SAddCU32(dst=sgpr('Srd'+tensor+'+1'),src0=sgpr('Srd'+tensor+'+1'),src1=0))


def decoupled_weight_waits_n2048_read(scheduler, writer, module, tile, addresses, only_b=False, skip_b=False):
    emitter = scheduler._emitter
    cursor = addresses
    for tensor in (('B',) if only_b else ('SA','SB') if skip_b else ('SA','SB','B')):
        if tensor in ('SA','SB') and mxopt.enabled(emitter.kernel,'cross-tile-lds-prefetch') and mxopt.cross_tile_lds_prefetch.cross_tile_lds_prefetch_n2048_gate(emitter.kernel):
            continue
        if tensor == 'B' and not only_b and tile > 0:
            continue
        if tensor == 'B' and mxopt.enabled(writer.states.kernel,'wide-row-activation-copies') and mxopt.wide_row_activation_copies.wide_row_activation_copies_n2048_gate(writer.states.kernel):
            mxopt.wide_row_activation_copies.wide_row_activation_copies_n2048_lr(emitter,module,tile,addresses)
            continue
        if tensor in ('SA','SB') and mxopt.enabled(writer.states.kernel,'scale-preload') and mxopt.scale_preload.scale_preload_n2048_gate(writer.states.kernel):
            mxopt.scale_preload.scale_preload_n2048_read(emitter,module,tensor,tile,addresses)
            continue
        info = emitter.tileInfoMap[tensor]
        saved = list(info.sharedVgprLROffset)
        replacements = list(range(cursor,cursor+len(saved)))
        cursor += len(saved)
        fixed=tensor == 'B' and mxopt.enabled(emitter.kernel,'lds-ring') and mxopt.lds_ring.lds_ring_n2048_fixed_addresses_gate(emitter.kernel)
        if fixed:replacements=mxopt.lds_ring.lds_ring_n2048_fixed_native_frame(emitter,tile)
        for temporary, original in (() if fixed else zip(replacements,saved)):
            module.add(VAddU32(dst=vgpr(temporary),src0=(mxopt.lds_ring.lds_ring_n2048_stage_offset(writer.states.kernel,tile)
                if mxopt.enabled(writer.states.kernel,'lds-ring') else tile%2*65536),src1=vgpr(original)))
        info.sharedVgprLROffset[:] = replacements
        try:
            for half in ((0,) if tensor in ('SA','SB') else (0,1)):
                placement = LRPlacement(tensor=tensor,mtIteration=0,
                    tiles=MFMATileRange(half,half+1,0,6 if tensor in ('B','SB') else 1),subIterK_slot=half)
                placement.vgpr_tile_map = copy.deepcopy(scheduler._partitions[0][half].mfma.vgpr_tile_maps[tensor])
                for instruction in emitter.emit_lr(placement):
                    module.add(instruction)
        finally:
            info.sharedVgprLROffset[:] = saved


def decoupled_weight_waits_n2048_emit(scheduler, writer, kernel):
    """Separate wave-local weights from the cross-wave activation publication."""
    # Import cycle: kernel writer imports the mxopt hooks.
    from tensilelite.Components.Subtile.Kernel import initVgprTilesToZero
    module = Module('N2048 decoupled native owner')
    fallback = Label(writer.labels.getNameInc('MxoptN2048NativeFallback'),'')
    setup_ready=(mxopt.prologue_trim.prologue_trim_n2048_cached_guard(writer,kernel,module)
        if mxopt.enabled(kernel,'prologue-trim') else None)
    for name,value in [('SizeI',1152),('SizeJ',2048),('SizeL',5120),('LoopCounterL',20),('StrideA0I',5120),('StrideB1J',5120)]:
        module.add(SCmpEQU32(src0=sgpr(name),src1=value))
        module.add(SCBranchSCC0(labelName=fallback.getLabelName()))
    if mxopt.enabled(kernel,'early-weight-loads'):
        for name,value in [('StreamKLocalStart',0),('StreamKLocalEnd',20)]:
            module.add(SCmpEQU32(src0=sgpr(name),src1=value))
            module.add(SCBranchSCC0(labelName=fallback.getLabelName()))
    if setup_ready is not None:
        module.add(setup_ready)
        writer.sgprPool.checkIn(writer._mxoptN2048SetupReady)
    if mxopt.enabled(kernel,'prologue-trim') and mxopt.prologue_trim.prologue_trim_n2048_gate(kernel):
        module.add(mxopt.prologue_trim.prologue_trim_n2048_local_reads(writer))
    else:
        for atom in getattr(writer, '_deferredPreloopLraModules', []) or []:
            module.add(atom)
    custom = (mxopt.enabled(kernel,'custom-store-epilogue')
        and mxopt.custom_store_epilogue.custom_store_epilogue_n2048_gate(kernel))
    if getattr(writer.states,'postLoopStoreInNll',False) and not custom:
        module.add(writer.computePostLoopFusedStore(kernel))
    scalar = writer.sgprPool.checkOut(3,tag='N2048 activation write bases',preventOverflow=False)
    addresses = writer.vgprPool.checkOut(4,tag='N2048 current LDS addresses',preventOverflow=False)
    state = dict(emitter=scheduler._emitter,weight_banks=2,weight_distance=1,weight_nt=bool(kernel["NonTemporalA"]&4),
        shuffle=[writer._mxoptN2048WeightAddress],second_group=writer._mxoptN2048WeightResource+4)
    if mxopt.enabled(kernel, 'prefetch-lookahead'):
        mxopt.prefetch_lookahead.prefetch_lookahead_n2048_config(state)
    mxopt.preshuffle_to_registers.preshuffle_to_registers_mt128_allocate(writer,state)
    decoupled_weight_waits_n2048_allocate(writer,state)
    activation_tensors = ('B','MXSA','MXSB')
    if mxopt.enabled(kernel,'scale-preload') and mxopt.scale_preload.scale_preload_n2048_gate(kernel):
        mxopt.scale_preload.scale_preload_n2048_panel(writer,module,addresses,scalar,scheduler._emitter)
        activation_tensors = ('B',)
    if mxopt.enabled(kernel,'lds-ring') and mxopt.lds_ring.lds_ring_n2048_fixed_addresses_gate(kernel):
        mxopt.lds_ring.lds_ring_n2048_fixed_allocate(writer,module,scheduler._emitter)
    clear=initVgprTilesToZero(writer,kernel,scheduler._emitter.dtileInfo)
    if mxopt.enabled(kernel,'accumulator-zero-init'):
        clear=mxopt.accumulator_zero_init.accumulator_zero_init_n2048_clear(kernel,clear)
    module.add(clear)
    def weights(tile):
        state['issue_tile'] = tile
        return mxopt.preshuffle_to_registers.preshuffle_to_registers_mt128_gr(state)
    early = mxopt.enabled(kernel,'early-weight-loads') and mxopt.early_weight_loads.early_weight_loads_n2048_gate(kernel)
    if early:
        mxopt.early_weight_loads.early_weight_loads_n2048_seed(writer,state)
    for tile in (range(2,state['weight_distance']) if early else range(state['weight_distance'])):
        for group in weights(tile):
            for instruction in group: module.add(instruction)
        decoupled_weight_waits_n2048_advance(module,('A',))
    activation_ahead = mxopt.enabled(kernel,'activation-lookahead') and mxopt.activation_lookahead.activation_lookahead_n2048_gate(kernel)
    for tile in ((0,1,2,3) if activation_ahead else (0,1)):
        for group in decoupled_weight_waits_n2048_activation(scheduler,writer,module,tile,scalar):
            module.add(group)
        decoupled_weight_waits_n2048_advance(module,activation_tensors)
    if mxopt.enabled(kernel,'direct-epilogue-entry') and mxopt.direct_epilogue_entry.direct_epilogue_entry_n2048_gate(kernel):
        mxopt.direct_epilogue_entry.direct_epilogue_entry_n2048_prepare(writer,kernel,module)
    for tile in range(20):
        state['current_tile'] = tile
        module.addComment0('consume K tile '+str(tile))
        if state['weight_distance'] == 0:
            for group in weights(tile):
                for instruction in group: module.add(instruction)
            decoupled_weight_waits_n2048_advance(module,('A',))
        frontier = (mxopt.activation_lookahead.activation_lookahead_n2048_frontier(kernel,tile) if activation_ahead else
            mxopt.prefetch_lookahead.prefetch_lookahead_n2048_frontier(kernel,tile)
            if mxopt.enabled(kernel,'prefetch-lookahead') else 0)
        prefetched_scales = (tile > 0 and mxopt.enabled(kernel,'cross-tile-lds-prefetch')
            and mxopt.cross_tile_lds_prefetch.cross_tile_lds_prefetch_n2048_gate(kernel))
        retired_operands = (mxopt.enabled(kernel,'ring-barrier-removal')
            and mxopt.ring_barrier_removal.ring_barrier_removal_n2048_can_omit_war(kernel,tile))
        if mxopt.enabled(kernel,'ring-barrier-removal') and mxopt.ring_barrier_removal.ring_barrier_removal_n2048_gate(kernel):
            module.add(mxopt.ring_barrier_removal.ring_barrier_removal_n2048_publication_wait(kernel,tile,frontier,prefetched_scales))
        else:
            module.add(SWaitCnt(vlcnt=frontier,dscnt=0 if prefetched_scales else -1))
        module.add(SBarrier(comment='current activation and scales published'))
        if tile == 0 and mxopt.enabled(kernel,'cross-tile-lds-prefetch') and mxopt.cross_tile_lds_prefetch.cross_tile_lds_prefetch_n2048_gate(kernel):
            mxopt.cross_tile_lds_prefetch.cross_tile_lds_prefetch_n2048_seed(scheduler._emitter,module)
        decoupled_weight_waits_n2048_read(scheduler,writer,module,tile,addresses,skip_b=False)
        if not prefetched_scales:
            module.add(SWaitCnt(dscnt=0))
        if mxopt.enabled(kernel,'cross-tile-lds-prefetch') and mxopt.cross_tile_lds_prefetch.cross_tile_lds_prefetch_n2048_gate(kernel):
            mxopt.cross_tile_lds_prefetch.cross_tile_lds_prefetch_n2048_extract(scheduler._emitter,module,tile)
        groups = []
        if state['weight_distance'] and tile+state['weight_distance'] < 20:
            for group in weights(tile+state['weight_distance']):
                atom = Module('next wave-local weights')
                for instruction in group: atom.add(instruction)
                groups.append(atom)
        weight_count = len(groups)
        refill = tile+4 if activation_ahead else tile+2
        if refill < 20:
            if not retired_operands:
                groups.append(Module('activation stage WAR barrier'))
                groups[-1].add(SBarrier(comment='previous activation stage readers retired'))
            groups += decoupled_weight_waits_n2048_activation(scheduler,writer,module,refill,scalar)
        if mxopt.enabled(kernel,'copy-issue-order'):
            groups = mxopt.copy_issue_order.copy_issue_order_n2048_groups(kernel,groups,weight_count)
        mfmas = mxopt.preshuffle_to_registers.preshuffle_to_registers_mt128_mfmas(scheduler,state)
        if tile == 19:
            break
        if tile < 19:
            groups = decoupled_weight_waits_n2048_next_reads(scheduler,writer,tile+1,addresses,state)+groups
        if mxopt.enabled(kernel,'cross-tile-lds-prefetch') and mxopt.cross_tile_lds_prefetch.cross_tile_lds_prefetch_n2048_gate(kernel):
            groups = mxopt.cross_tile_lds_prefetch.cross_tile_lds_prefetch_n2048_reads(scheduler._emitter,tile+1)+groups
        flat = [instruction for half in mfmas for instruction in half]
        if mxopt.enabled(kernel,'load-spread') and mxopt.load_spread.load_spread_n2048_gate(kernel):
            mxopt.load_spread.load_spread_n2048_emit(module,groups,flat,kernel)
        else:
            decoupled_weight_waits_n2048_issue(module,groups,flat,kernel)
        if state['weight_distance'] and tile+state['weight_distance'] < 20: decoupled_weight_waits_n2048_advance(module,('A',))
        if refill < 20: decoupled_weight_waits_n2048_advance(module,activation_tensors)
    if mxopt.enabled(kernel,'epilogue-trim') and mxopt.epilogue_trim.epilogue_trim_n2048_gate(kernel):
        mxopt.epilogue_trim.epilogue_trim_n2048_store(scheduler,writer,kernel,state,module)
    for target, source in ([] if len(state['weight_buffers']) == 1 else zip(state['emitter'].vgprTilesA, state['weight_buffers'][19%len(state['weight_buffers'])])):
        for destination, operand in zip(target,source):
            module.add(VMovB32(dst=vgpr(destination),src=vgpr(operand)))
    state['weight_buffers'][19%len(state['weight_buffers'])] = state['emitter'].vgprTilesA
    if state['weight_lease'] is not None:
        for lease in (state['weight_lease'] if isinstance(state['weight_lease'],tuple) else (state['weight_lease'],)):
            writer.vgprPool.checkIn(lease)
    events = copy.deepcopy(scheduler._nll_per_unroll[0])
    for partition in events:
        for group in partition:
            for event in group:
                event.instructions = []
    mxopt.preshuffle_to_registers.preshuffle_to_registers_mt128_terminal(scheduler,state,events)
    writer.vgprPool.checkIn(addresses)
    writer.sgprPool.checkIn(scalar)
    if (mxopt.enabled(kernel,'custom-store-epilogue') and mxopt.custom_store_epilogue.custom_store_epilogue_n2048_gate(kernel)
            and not (mxopt.enabled(kernel,'epilogue-trim') and mxopt.epilogue_trim.epilogue_trim_n2048_gate(kernel))):
        terminal_mfmas = mxopt.preshuffle_to_registers.preshuffle_to_registers_mt128_mfmas(scheduler,state)
        module.add(mxopt.custom_store_epilogue.custom_store_epilogue_n2048_store(writer,kernel,
            [instruction for half in terminal_mfmas for instruction in half],operand_tiles=state['emitter'].vgprTilesB))
    if mxopt.enabled(kernel,'direct-epilogue-entry') and mxopt.direct_epilogue_entry.direct_epilogue_entry_n2048_gate(kernel):
        writer.sgprPool.checkIn(writer._mxoptN2048StoreReady)
    plsin = getattr(writer.states,'postLoopStoreInNll',False)
    if custom and plsin:
        module.add(writer.computePostLoopFusedStore(kernel))
    exit_label = Label('SkipPostLoopStore' if plsin and writer._plsinCanBypassEndSummation(kernel) else 'SkipToEnd','')
    module.add(scheduler._emitNllMaybeFused(writer,kernel,'n2048_decoupled_terminal',events,
        fusedExitLabel=exit_label if plsin else None,unroll_iter=0))
    writer.agprPool.checkIn(state['activation_bank'])
    module.add(SBranch(labelName='label_SkipToEnd'))
    module.add(fallback)
    return module


def decoupled_weight_waits_n2048_allocate(writer, state):
    state['activation_bank'] = writer.agprPool.checkOutAligned(96,4,tag='N2048 prefetched activation bank')
    state['activation_origin'] = min(v for group in state['emitter'].vgprTilesB for v in group)


def decoupled_weight_waits_n2048_next_reads(scheduler,writer,tile,addresses,state):
    reads = Module('next tile native LDS reads')
    # Only B gets a second bank; scales retain their aligned/current-tile contract.
    decoupled_weight_waits_n2048_read(scheduler,writer,reads,tile,addresses,only_b=True)
    groups=[]
    for instruction in reads.flatitems():
        if tile%2 and isinstance(instruction, DSLoadB128):
            dst=instruction.dst
            instruction.dst=accvgpr(state['activation_bank']+dst.regIdx-state['activation_origin'],dst.regNum)
        group=Module('prefetched native LDS atom');group.add(instruction);groups.append(group)
    return groups


def decoupled_weight_waits_n2048_operands(kernel,state,groups):
    if state['current_tile']%2 == 0:
        return groups
    for group in groups:
        for instruction in group:
            if hasattr(instruction,'b'):
                b=instruction.b
                instruction.b=accvgpr(state['activation_bank']+b.regIdx-state['activation_origin'],b.regNum)
    return groups


def decoupled_weight_waits_n2048_issue(module,groups,mfmas,kernel):
    """Preserve native early activation and late weight issue slots."""
    weights=[];reads=[];activation=[];setup=[];pending=[]
    for group in groups:
        instructions=list(group.flatitems())
        if group.name == 'next wave-local weights':weights.append(group)
        elif any(isinstance(i,DSLoadB128) for i in instructions):reads.append(group)
        elif group.name == 'prefetched native LDS atom':setup.append(group)
        elif group.name in ('activation stage bases','activation stage WAR barrier'):
            pending.append(group)
        else:
            atom=Module('scheduled activation request')
            for item in pending:atom.add(item)
            pending=[]
            atom.add(group);activation.append(atom)
    assert not pending
    for group in setup:module.add(group)
    if mxopt.enabled(kernel,'copy-issue-order'):
        weight_slots,activation_slots=mxopt.copy_issue_order.copy_issue_order_n2048_slots()
    elif mxopt.enabled(kernel,'scale-preload') and mxopt.scale_preload.scale_preload_n2048_gate(kernel):
        weight_slots,activation_slots=mxopt.scale_preload.scale_preload_n2048_issue_slots()
    else:
        weight_slots=[13,14,16,17,19,20,22,23]
        activation_slots=[1,2,4,5,7,8,10,11]
    slot=0
    for instruction in mfmas:
        if isinstance(instruction,MXMFMAInstruction):
            for index,group in enumerate(reads):
                if 3+index//2 == slot:module.add(group)
            for index,group in enumerate(weights):
                if weight_slots[index] == slot:module.add(group)
            for index,group in enumerate(activation):
                if activation_slots[index] == slot:module.add(group)
            slot+=1
        module.add(instruction)
    assert slot == 24,slot


def decoupled_weight_waits_n2048_mfmas(state,groups):
    ordered=[]
    for group in groups:
        atoms=[i for i in group if isinstance(i,MXMFMAInstruction)]
        extras=[i for i in group if not isinstance(i,MXMFMAInstruction)]
        result=[atoms[index] for j in range(6) for index in (j,j+6)]
        result[1:1]=extras
        ordered.append(result)
    return decoupled_weight_waits_n2048_operands(state['emitter'].kernel,state,ordered)


def decoupled_weight_waits_n2048_weight_groups(groups):
    """Issue both M blocks of the current K half before the second half."""
    assert len(groups)==8
    return [groups[index] for index in (0,1,4,5,2,3,6,7)]
