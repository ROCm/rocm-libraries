# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Native kernarg-preload-loads emission hooks."""

from rocisa.instruction import SSubU32, SLShiftLeftB32, VBfeU32, VLShiftLeftAddU32, VMovB32, VMulU32U24, VXorB32
from tensilelite.Components.Subtile import mxopt
from rocisa.code import Module, Label
from rocisa.container import sgpr, vgpr, mgpr, MUBUFModifiers
from rocisa.instruction import SMovB32, SMulI32, SAddU32, SAddCU32, SNop, VAndB32, VAddU32, VLShiftLeftB32, VLShiftRightB32, VReadfirstlaneB32, BufferLoadB128, SCmpEQU32, SCBranchSCC0, SBranch, SWaitCnt


from rocisa.instruction import SCBranchSCC1
from tensilelite.Components.Subtile.mxopt.common import common_has_a_panel
from tensilelite.Components.Subtile.mxopt.common import common_copy_requests
import copy
from tensilelite.Components.Subtile.mxopt.common import common_lds_offset, common_stage_stride
from tensilelite.Components.Subtile.mxopt.common import common_early_weight_count

from rocisa.instruction import SCmpGeU32, SCSelectB32, SAndB32, SLShiftRightB32, SEndpgm

def kernarg_preload_loads_append_preloop_entry_label(module, ready):
    module.add(ready)

def kernarg_preload_loads_allocate_early_load_flag(module, self):
    module.add(self.defineSgpr('Mxfp8EarlyA', 1))

def kernarg_preload_loads_clear_early_load_flag(moduleArgs):
    moduleArgs.add(SMovB32(dst=sgpr('Mxfp8EarlyA'),src=0))

def kernarg_preload_loads_reuse_entry_eligibility(module, self):
    accepted=Label(self.labels.getNameInc('Mxfp8EntryEligibilityReady'),'')
    guarded=Module('native entry eligibility reuse')
    guarded.add(SCmpEQU32(src0=sgpr('Mxfp8EarlyA'),src1=1))
    guarded.add(SCBranchSCC1(labelName=accepted.getLabelName()))
    guarded.add(module)
    guarded.add(accepted)
    return guarded

def kernarg_preload_loads_reject_missing_direct_entry(printRejectionReason, state):
    # Import cycle: Solution -> mxopt.common -> Solution.
    from tensilelite.SolutionStructs.Solution import reject
    reject(state, printRejectionReason, "kernarg-preload-loads requires native preload entry and whole-K ring")
    return True

def kernarg_preload_loads_drain_early_loads(module):
    module.add(SWaitCnt(vlcnt=0))
    module.add(SMovB32(dst=sgpr('Mxfp8EarlyA'),src=0))

def kernarg_preload_loads_load_weights_before_arguments(kernel, module, n128, rawWg, writer):
    module.add(VMovB32(dst=vgpr('Serial'),src=vgpr(0)))
    module.add(kernarg_preload_loads_build_early_weight_loads(writer,kernel,writer.sgprs['WorkGroup0'] if n128 else rawWg))

def kernarg_preload_loads_discard_first_stage_waits(byId, em):
    if em.opType=='wait_gr' or em.opType=='sync' and byId.get(em.before) is not None and byId[em.before].opType=='wait_gr':
        em.instructions=[]

def kernarg_preload_loads_track_preloaded_requests(acceptedPreloop, em, ki, self):
    if mxopt.variant(self.kernel, "kernarg-preload-loads") == "splitk128":
        return
    fixed = getattr(self,'_mxfp8FixedTile',None)
    preloop = getattr(self,'_mxfp8Preloop',False)
    if em.opType == 'gr' and (preloop or fixed is not None):
        role = em.source.tensor
        tile = em.source.mtIteration + (0 if preloop else fixed)
        if (mxopt.enabled(self.kernel, 'activation-lookahead')
            and mxopt.activation_lookahead.activation_lookahead_advance_activation_stage_applies(role, fixed)
        ):
            tile = mxopt.activation_lookahead.activation_lookahead_advance_activation_stage(em, tile, self.kernel)
        if role == 'A' and mxopt.enabled(self.kernel, 'prefetch-lookahead'):
            tile = mxopt.prefetch_lookahead.prefetch_lookahead_weight_stage(self.kernel, fixed, tile)
        half = 0 if role in ('SA','SB') else em.source.tiles.subIterK_start
        for inst in em.instructions:
            if isinstance(inst,BufferLoadB128):
                self.writer._mxfp8Requests[id(inst)] = (inst,(role,tile,half))
        if preloop and role == 'B' and mxopt.enabled(self.kernel, 'entry-fill'):
            mxopt.entry_fill.entry_fill_retain_entry_activation_reads(em, self, tile)
        if role == 'A' and tile < common_early_weight_count(self.kernel) or (mxopt.enabled(
                self.kernel,
                'scale-preload',
            ) and role in ('SA', 'SB')) or (role == 'SA' and common_has_a_panel(self.kernel)) or (mxopt.enabled(
                self.kernel,
                'entry-fill',
            ) and role == 'B' and preloop and (tile < 2)): mxopt.kernarg_preload_loads.kernarg_preload_loads_skip_loaded_requests(
                acceptedPreloop,
                em,
                fixed,
                self,
            )
    if em.opType == 'wait_gr' and (preloop or fixed is not None):
        # Native PLR1 reads the current tile's high half in slot 0,
        # then the next tile's low half in slot 1. Cross-half
        # prefetch also consumes the next tile's high half.
        target = ((0,1) if preloop else
                  (fixed,1) if ki==0 else
                  (fixed+1,1))
        for inst in em.instructions:
            if isinstance(inst,SWaitCnt):
                self.writer._mxfp8WaitTargets[id(inst)] = (inst,target)

def kernarg_preload_loads_save_accepted_request_frontier(writer):
    writer._mxfp8AcceptedIssued=list(writer._mxfp8Issued)

def kernarg_preload_loads_append_preloop_done_label(done, module):
    module.add(done)

def kernarg_preload_loads_copy_preloop_request_ids(preloop_emitted, self, writer):
    common_copy_requests(writer,self._preloop_emitted,preloop_emitted)

def kernarg_preload_loads_recount_loop_frontier(label, module, writer):
    if hasattr(writer, "_mxoptSplitKEntryReady"):
        return module
    if label in ('PRELOOP','MXFP8_ACCEPTED_PRELOOP'):
        writer._mxfp8Issued = list(writer._mxfp8PreloadedRequests)
    if label in ('PRELOOP','MXFP8_ACCEPTED_PRELOOP') or label.startswith('MXFP8_FIXED'):
        module = kernarg_preload_loads_recount_early_waits(writer,module,accepted=label.startswith("MXFP8_"))
    return module

def kernarg_preload_loads_capture_accepted_preloop(emitter, self, writer):
    if mxopt.variant(self._kernel, "kernarg-preload-loads") == "splitk128":
        return
    self._mxfp8AcceptedPreloop=copy.deepcopy(self._preloop_emitted)
    emitter._mxfp8AcceptedPreloop=True
    emitter._mxfp8WholeK=True
    writer._mxfp8FixedStoreOwner=True
    emitter.populate(self._mxfp8AcceptedPreloop,unroll_iter=0)
    writer._mxfp8FixedStoreOwner=False
    emitter._mxfp8AcceptedPreloop=False
    emitter._mxfp8WholeK=False

def kernarg_preload_loads_dispatch_accepted_preloop(kernel, module, self, writer):
    ordinary=Label(writer.labels.getNameInc('Mxfp8OrdinaryPreloop'),'')
    done=Label(writer.labels.getNameInc('Mxfp8PreloopReady'),'')
    accepted=Module('native accepted preloop')
    accepted.add(SCmpEQU32(src0=sgpr('Mxfp8EarlyA'),src1=1))
    accepted.add(SCBranchSCC0(labelName=ordinary.getLabelName()))
    accepted.add(SCmpEQU32(src0=sgpr('LoopCounterL'),src1=mxopt.common.common_k_stages(kernel)))
    accepted.add(SCBranchSCC0(labelName=ordinary.getLabelName()))
    exact=copy.deepcopy(self._mxfp8AcceptedPreloop)
    common_copy_requests(writer,self._mxfp8AcceptedPreloop,exact)
    accepted.add(self._emitLoop(writer,kernel,'MXFP8_ACCEPTED_PRELOOP',exact,schedule=False))
    accepted.add(SBranch(labelName=done.getLabelName()))
    accepted.add(ordinary)
    accepted.add(module)
    module=accepted
    return done, module

def kernarg_preload_loads_copy_accepted_preloop(self, writer):
    exact=copy.deepcopy(self._mxfp8AcceptedPreloop)
    common_copy_requests(writer,self._mxfp8AcceptedPreloop,exact)
    return exact

def kernarg_preload_loads_build_early_weight_loads(writer, kernel, rawWg):
    if mxopt.enabled(kernel, 'preshuffle-to-registers'):
        return mxopt.preshuffle_to_registers.preshuffle_to_registers_load_early_weight_tiles(kernel, rawWg, writer)
    module = Module('Mxfp8 native precomputed early A')
    writer._mxfp8PreloadedRequests = []
    shuffled=mxopt.enabled(kernel, "AIHPBLAS-5998-preshuffle")
    with writer.allocTmpSgpr(6,alignment=4,tag='mxfp8EarlyAResource') as st:
        srd,wave,tmp=st.idx,st.idx+4,st.idx+5
        v=writer.vgprPool.checkOut(7,tag='mxfp8EarlyAPrecomputedGeometry')
        addr0,addr1,lane,col,row,bit,rot=range(v,v+7)
        module.add(SMulI32(dst=sgpr(tmp),src0=sgpr(rawWg),src1=kernel['MacroTile0']*mxopt.common.common_exact_shape_k(kernel)))
        module.add(SAddU32(dst=sgpr(srd),src0=sgpr(writer.sgprs['AddressA']),src1=sgpr(tmp)))
        module.add(SAddCU32(dst=sgpr(srd+1),src0=sgpr(writer.sgprs['AddressA']+1),src1=0))
        module.add(SMovB32(dst=sgpr(srd+2),src=kernel['MacroTile0']*mxopt.common.common_exact_shape_k(kernel)))
        module.add(SMovB32(dst=sgpr(srd+3),src='Srd127_96'))
        module.add(VAndB32(dst=vgpr(lane),src0=63,src1=vgpr('Serial')))
        module.add(VAndB32(dst=vgpr(col),src0=7,src1=vgpr(lane)))
        module.add(VBfeU32(dst=vgpr(bit),src0=vgpr(lane),src1=4,src2=1))
        module.add(VLShiftLeftB32(dst=vgpr(bit),shiftHex=2,src=vgpr(bit)))
        module.add(VXorB32(dst=vgpr(col),src0=vgpr(col),src1=vgpr(bit)))
        module.add(VLShiftRightB32(dst=vgpr(row),shiftHex=3,src=vgpr(lane)))
        module.add(VLShiftRightB32(dst=vgpr(bit),shiftHex=6,src=vgpr('Serial')))
        module.add(SNop(waitState=1,comment='native wave to scalar spacing'))
        module.add(VReadfirstlaneB32(dst=sgpr(wave),src=vgpr(bit)))
        module.add(SLShiftLeftB32(dst=sgpr(wave),shiftHex=11,src=sgpr(wave)))
        module.add(VLShiftLeftAddU32(dst=vgpr(row),src0=vgpr(bit),shiftHex=4,src1=vgpr(row)))
        module.add(VMulU32U24(dst=vgpr(row),src0=16 if shuffled else mxopt.common.common_exact_shape_k(kernel),src1=vgpr(row)))
        if shuffled and (mxopt.common.common_uses_two_wave_layout(kernel)):
            module.add(VMulU32U24(dst=vgpr(bit),src0=16*mxopt.common.common_exact_shape_k(kernel)-256,src1=vgpr(bit)))
            module.add(VAddU32(dst=vgpr(row),src0=vgpr(row),src1=vgpr(bit)))
        module.add(VLShiftLeftAddU32(dst=vgpr(addr0),src0=vgpr(col),shiftHex=8 if shuffled else 4,src1=vgpr(row)))
        module.add(VAndB32(dst=vgpr(bit),src0=4,src1=vgpr(col)))
        module.add(VAndB32(dst=vgpr(rot),src0=3,src1=vgpr(col)))
        module.add(VAddU32(dst=vgpr(rot),src0=2,src1=vgpr(rot)))
        module.add(VAndB32(dst=vgpr(rot),src0=3,src1=vgpr(rot)))
        module.add(VAddU32(dst=vgpr(rot),src0=vgpr(rot),src1=vgpr(bit)))
        module.add(VAddU32(dst=vgpr(row),src0=128 if shuffled else 8*mxopt.common.common_exact_shape_k(kernel),src1=vgpr(row)))
        module.add(VLShiftLeftAddU32(dst=vgpr(addr1),src0=vgpr(rot),shiftHex=8 if shuffled else 4,src1=vgpr(row)))
        for tile in range(3):
            module.add(SMovB32(dst=sgpr(tmp),src=tile*(4096 if shuffled else 256)))
            for read,addr in enumerate((addr0,addr1)):
                for half in range(2):
                    module.add(SAddU32(dst=mgpr(0),src0=sgpr(wave),src1=common_lds_offset(writer,'A')+tile*common_stage_stride(writer,'A')+read*1024+half*(kernel['MacroTile0']*128-(2048 if shuffled else 128))))
                    module.add(SNop(waitState=0))
                    module.add(BufferLoadB128(dst=None,vaddr=vgpr(addr),saddr=sgpr(srd,4),soffset=sgpr(tmp),
                        mubuf=MUBUFModifiers(offen=True,lds=True,nt=True,offset12=half*(2048 if shuffled else 128))))
                    writer._mxfp8PreloadedRequests.append(('A',tile,half))
        writer.vgprPool.checkIn(v)
    module.add(SMovB32(dst=sgpr('Mxfp8EarlyA'),src=1))
    return module

def kernarg_preload_loads_recount_early_waits(writer, module, accepted=False):
    """Recount accepted-path VMEM using the emitter's exact request identities."""
    out = []
    for inst in module.flatitems():
        record = writer._mxfp8Requests.get(id(inst))
        request = record[1] if record else None
        if request and not (request[0] == 'A' and request[1] < common_early_weight_count(writer.states.kernel) and not (mxopt.enabled(
                writer.states.kernel,
                'prefetch-lookahead',
            ) and (request[1]>=4 if mxopt.common.common_has_eight_stage_schedule(writer.states.kernel) else request[1]==4)) or mxopt.enabled(
                writer.states.kernel,
                'scale-preload',
            ) and request[0] in ('SA','SB') or request[0]=='SA' and common_has_a_panel(writer.states.kernel) or mxopt.enabled(
                writer.states.kernel,
                'entry-fill',
            ) and request[0]=='B' and request[1]<2):
            writer._mxfp8Issued.append(request)
        record = writer._mxfp8WaitTargets.get(id(inst))
        target = record[1] if record else None
        if target is not None:
            last = max((i for i,q in enumerate(writer._mxfp8Issued)
                        if q[1] < target[0] or q[1] == target[0] and q[2] <= target[1]),default=-1)
            cnt = min(63,len(writer._mxfp8Issued)-last-1)
            if accepted:
                out.append(SWaitCnt(vlcnt=cnt,comment='native accepted request recount'))
                continue
            ordinary = Label(writer.labels.getNameInc('Mxfp8OrdinaryWait'), '')
            done = Label(writer.labels.getNameInc('Mxfp8EarlyWaitDone'), '')
            out.extend([SCmpEQU32(src0=sgpr('Mxfp8EarlyA'),src1=1),
                        SCBranchSCC0(labelName=ordinary.getLabelName()),
                        SWaitCnt(vlcnt=cnt,comment='native early-A request recount'),
                        SBranch(labelName=done.getLabelName()),ordinary,inst,done])
        else:
            out.append(inst)
    module.setItems(out)
    return module




def kernarg_preload_loads_skip_loaded_requests(acceptedPreloop, em, fixed, self):
    if fixed is not None or acceptedPreloop:
        # The fixed owner is admitted only after the
        # specialized entry's early-A predicate.
        em.instructions = []
    else:
        skip = Label(self.writer.labels.getNameInc('Mxfp8EarlyAConsumed'), '')
        em.instructions = [SCmpEQU32(src0=sgpr('Mxfp8EarlyA'),src1=1),
            SCBranchSCC1(labelName=skip.getLabelName()),*em.instructions,skip]


def kernarg_preload_loads_can_append_preloop_entry_label(kernel):
    """Select the append preloop entry label path."""
    return not mxopt.enabled(kernel, 'lds-ring')


def kernarg_preload_loads_can_reuse_entry_eligibility(kernel):
    """Select the reuse entry eligibility path."""
    return mxopt.enabled(
        kernel,
        'specialized-prologue',
    ) and mxopt.variant(
        kernel,
        'specialized-prologue',
    ) != 'geometry'


def kernarg_preload_loads_validate_dependencies(printRejectionReason, state):
    if mxopt.variant(state, 'kernarg-preload-loads') == 'mt16':
        return False
    """Select the reject missing direct entry path."""
    return (mxopt.enabled(
        state,
        'kernarg-preload-loads',
        exclude_variants=('mt16',),
    ) and (not ((mxopt.enabled(
        state,
        'specialized-prologue',
    ) and mxopt.variant(
            state,
            'specialized-prologue',
        ) != 'geometry') and mxopt.enabled(
            state,
            'lds-ring',
        )))) and mxopt.kernarg_preload_loads.kernarg_preload_loads_reject_missing_direct_entry(
            printRejectionReason,
            state,
        )


def kernarg_preload_loads_can_discard_first_stage_waits(ki, self):
    """Select the discard first stage waits path."""
    return getattr(self, '_mxfp8FixedTile', None) is not None and ki == 0



MT16_EARLY_WEIGHTS_LOADED_VGPR = 60


def kernarg_preload_loads_mt16_reset_loaded():
    module = Module('kernarg-preload-loads MT16 early weight flag reset')
    module.add(VMovB32(dst=vgpr(MT16_EARLY_WEIGHTS_LOADED_VGPR),src=0))
    return module


def kernarg_preload_loads_mt16_gate(kernel):
    return mxopt.variant(kernel,'kernarg-preload-loads') == 'mt16' and mxopt.common.common_mt16_config(kernel)


def kernarg_preload_loads_mt16_entry(writer,kernel):
    module=Module('kernarg-preload-loads MT16 entry')
    generic=Label(writer.labels.getNameInc('MxoptMt16EarlyGeneric'),'')
    module.add(VMovB32(dst=vgpr(MT16_EARLY_WEIGHTS_LOADED_VGPR),src=0))
    for register,value in [(2,1),(3,1),(4,0x40010001),(5,kernel['MxDescriptorM']//8),
            (6,kernel['MxDescriptorM']),(7,32),(8,1),(9,5120)]:
        module.add(SCmpEQU32(src0=sgpr(register),src1=value))
        module.add(SCBranchSCC0(labelName=generic.getLabelName()))
    module.add(SCmpGeU32(src0=sgpr(13),src1=kernel['MxDescriptorM']//16))
    module.add(SCSelectB32(dst=sgpr(78),src0=kernel['MxDescriptorM']//16,src1=0))
    module.add(SSubU32(dst=sgpr(77),src0=sgpr(13),src1=sgpr(78)))
    module.add(SMulI32(dst=sgpr(77),src0=sgpr(77),src1=81920))
    module.add(SAddU32(dst=sgpr(60),src0=sgpr(10),src1=sgpr(77)))
    module.add(SAddCU32(dst=sgpr(61),src0=sgpr(11),src1=0))
    module.add(SMovB32(dst=sgpr(62),src=16384))
    module.add(SMovB32(dst=sgpr(63),src=0x20000))
    module.add(VLShiftLeftB32(dst=vgpr(1),src=vgpr(0),shiftHex=4))
    for request in mxopt.preshuffle_to_registers.preshuffle_to_registers_mt16_weights(writer,kernel,0,early=True):
        module.add(request)
    module.add(VMovB32(dst=vgpr(MT16_EARLY_WEIGHTS_LOADED_VGPR),src=1))
    module.add(generic)
    return module


def kernarg_preload_loads_mt16_skip_loaded(writer,kernel,groups):
    ordinary=Label(writer.labels.getNameInc('MxoptMt16LoadW0'),'')
    ready=Label(writer.labels.getNameInc('MxoptMt16W0Ready'),'')
    module=Module('kernarg-preload-loads MT16 first weight reuse')
    module.add(VReadfirstlaneB32(dst=sgpr(78),src=vgpr(MT16_EARLY_WEIGHTS_LOADED_VGPR)))
    module.add(SCmpEQU32(src0=sgpr(78),src1=1))
    module.add(SCBranchSCC0(labelName=ordinary.getLabelName()))
    module.add(SAddU32(dst=sgpr(60),src0=sgpr(60),src1=16384))
    module.add(SAddCU32(dst=sgpr(61),src0=sgpr(61),src1=0))
    module.add(SBranch(labelName=ready.getLabelName()))
    module.add(ordinary)
    groups[0].setItems([*module.items(),*groups[0].items()])
    groups[-1].add(ready)
    return groups


def kernarg_preload_loads_n32_allocate(writer, kernel):
    if mxopt.variant(kernel,"kernarg-preload-loads") == "n32":
        state = {}
        mxopt.preshuffle_to_registers.preshuffle_to_registers_n32_allocate(writer,state,alignment=96)
        writer._mxoptN32EntryWeightState = state


def kernarg_preload_loads_n32_weights(writer, kernel, raw):
    module = Module("kernarg-preload-loads N32 first two register weight tiles")
    boundary = max(writer.vgprPool.size(),224)
    writer._mxoptN32EarlySlot = writer.vgprPool.checkOutAligned(1,boundary,tag="N32 retained early slot",preventOverflow=False)
    assert writer._mxoptN32EarlySlot >= boundary
    splits = mxopt.common.common_n32_splitk_parts(kernel)
    iterations = 20//splits
    grid = mxopt.common.common_n32_splitk_grid(kernel)
    idle = Label(writer.labels.getNameInc("MxoptN32EarlyPadding"),"")
    address = writer.vgprPool.checkOut(1,tag="n32 early weight lane offset",preventOverflow=False)
    # Store-argument SMEM can still write the first temporary SGPR group in PLSIN0.
    with writer.allocTmpSgpr(4,alignment=4,tag="n32 pending optional arguments"), writer.allocTmpSgpr(8,alignment=4,tag="n32 early weight SRD") as lease:
        srd,slot,row,split,stride = lease.idx,lease.idx+4,lease.idx+5,lease.idx+6,lease.idx+7
        if splits == 5:
            module.add(mxopt.five_way_split_k.five_way_split_k_n32_slot(raw,str(sgpr(slot)),(row,split,stride,srd)))
        elif mxopt.splitk_xcd_colocation.splitk_xcd_colocation_n32_gate(kernel):
            module.add(mxopt.splitk_xcd_colocation.splitk_xcd_colocation_n32_slot(raw,str(sgpr(slot)),(row,split)))
        else:
            xcc = kernel["WorkGroupMappingXCC"]
            module.add(SAndB32(dst=sgpr(slot),src0=sgpr(raw),src1=xcc-1))
            module.add(SMulI32(dst=sgpr(slot),src0=sgpr(slot),src1=grid//xcc))
            module.add(SLShiftRightB32(dst=sgpr(row),src=sgpr(raw),shiftHex=xcc.bit_length()-1))
            module.add(SAddU32(dst=sgpr(slot),src0=sgpr(slot),src1=sgpr(row)))
        if mxopt.splitk_xcd_colocation.splitk_xcd_colocation_n32_gate(kernel):
            module.add(SCmpGeU32(src0=sgpr(slot),src1=kernel["MxDescriptorM"]//32*splits))
            module.add(SCBranchSCC1(labelName=idle.getLabelName()))
        # Keep the early-load mapping above all native address-atom VGPRs.
        module.add(VMovB32(dst=vgpr(writer._mxoptN32EarlySlot),src=sgpr(slot)))

        if splits == 5:
            module.add(SMulI32(dst=sgpr(row),src0=sgpr(slot),src1="0xcccd"))
            module.add(SLShiftRightB32(dst=sgpr(row),src=sgpr(row),shiftHex=18))
            module.add(SMulI32(dst=sgpr(split),src0=sgpr(row),src1=5))
            module.add(SSubU32(dst=sgpr(split),src0=sgpr(slot),src1=sgpr(split)))
        else:
            module.add(SLShiftRightB32(dst=sgpr(row),src=sgpr(slot),shiftHex=2))
            module.add(SAndB32(dst=sgpr(split),src0=sgpr(slot),src1=3))
        module.add(SMulI32(dst=sgpr(row),src0=sgpr(row),src1=32*5120))
        module.add(SMulI32(dst=sgpr(split),src0=sgpr(split),src1=iterations*4096))
        module.add(SAddU32(dst=sgpr(row),src0=sgpr(row),src1=sgpr(split)))
        module.add(SAddU32(dst=sgpr(srd),src0=sgpr("AddressA"),src1=sgpr(row)))
        module.add(SAddCU32(dst=sgpr(srd+1),src0=sgpr("AddressA+1"),src1=0))
        module.add(SMovB32(dst=sgpr(srd+2),src="0xfffff000"))
        module.add(SMovB32(dst=sgpr(srd+3),src="Srd127_96"))
        module.add(SMovB32(dst=sgpr(stride),src=16*5120))
        module.add(VLShiftLeftB32(dst=vgpr(address),src=vgpr(0),shiftHex=4))
        for tile in range(2):
            banks = writer._mxoptN32EntryWeightState["weight_banks"][tile]
            for group in range(2):
                for half in range(2):
                    for chunk in range(2):
                        reg = list(banks[half*2+group])[chunk*4]
                        module.add(BufferLoadB128(dst=vgpr(reg,4),vaddr=vgpr(address),saddr=sgpr(srd,4),
                            soffset=0 if group == 0 else sgpr(stride),
                            mubuf=MUBUFModifiers(offen=True,nt=True,offset12=half*2048+chunk*1024)))
            module.add(SAddU32(dst=sgpr(srd),src0=sgpr(srd),src1=4096))
            module.add(SAddCU32(dst=sgpr(srd+1),src0=sgpr(srd+1),src1=0))
    writer.vgprPool.checkIn(address)
    if mxopt.splitk_xcd_colocation.splitk_xcd_colocation_n32_gate(kernel):
        ready=Label(writer.labels.getNameInc("MxoptN32EarlyActive"),"")
        module.add(SBranch(labelName=ready.getLabelName()))
        module.add(idle)
        module.add(SEndpgm(comment="exact-header padded workgroup has no output tile"))
        module.add(ready)
    else:
        module.add(idle)
    return module


def kernarg_preload_loads_n32_restore_slot(writer,slot):
    module = Module("kernarg-preload-loads retained N32 slot")
    module.add(VReadfirstlaneB32(dst=sgpr(slot),src=vgpr(writer._mxoptN32EarlySlot)))
    writer.vgprPool.checkIn(writer._mxoptN32EarlySlot)
    return module
