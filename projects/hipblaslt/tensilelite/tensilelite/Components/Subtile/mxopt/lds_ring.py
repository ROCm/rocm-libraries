# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Native lds-ring emission hooks."""
import copy
from rocisa.code import RegSet, Label, Module
from rocisa.instruction import SCSelectB64, SMovB64, SLShiftRightB32, SAddCU32, SSubU32, SCmpEQU32, SCBranchSCC0, SCSelectB32, SBarrier, DSLoadB128, DSLoadB32, SBranch, SEndpgm, VCmpEQU32, VCndMaskB32, SAddU32, SLShiftLeftB32, SNop, VMulLOU32, VReadfirstlaneB32, DSLoadU8, VBfeU32, VLShiftLeftAddU32, VLShiftLeftOrB32, VXorB32, VMulU32U24, VMovB32, SMovB32, VAndB32, VAddU32, VLShiftLeftB32, VLShiftRightB32, BufferLoadB128, SWaitCnt


from tensilelite.Components.Subtile import mxopt
from rocisa.container import DSModifiers, EXEC, MUBUFModifiers, VCC, sgpr, vgpr

from .common import common_lds_offset


from tensilelite.Components.Subtile.mxopt.common import common_copy_requests
from tensilelite.Components.Subtile.LogicalScheduler import MFMATileRange, LRPlacement
from tensilelite.Components.Subtile.SubtileScaleEmit import SCALE_PERM_SEL_DELTA, SCALE_PERM_SEL_IDENTITY

def lds_ring_create_preloop_labels(self):
    self._mxfp8ExactPreloopLabel = Label(self.labels.getNameInc('Mxfp8ExactPreloop'),'')
    self._mxfp8FixedFallbackLabel = Label(self.labels.getNameInc('Mxfp8FixedFiveFallback'),'')
    ready = self._mxfp8ExactPreloopLabel
    return ready

def lds_ring_build_entry_addresses(kernel, mxfp8GeneratedAtoms, self):
    assert len(mxfp8GeneratedAtoms)==4
    atoms = [lds_ring_local_write_addresses(self,kernel),lds_ring_global_addresses(self,kernel),lds_ring_scale_global_addresses(self,kernel),lds_ring_local_addresses(self,kernel),lds_ring_scale_local_addresses(self,kernel)]
    return atoms

def lds_ring_initialize_request_tracking(self):
    self._mxfp8Requests, self._mxfp8WaitTargets = {}, {}

def lds_ring_reserve_five_lds_stages(ldsNumBytes, state):
    if lds_ring_n512_gate(state):
        return max(ldsNumBytes, 3 * state["LdsOffsetA_Blk"])
    if lds_ring_n32_gate(state):
        return max(ldsNumBytes, 55296)
    if mxopt.variant(state, "lds-ring") == "splitk128":
        return max(ldsNumBytes, 106496 if mxopt.variant(state,"scale-preload") == "splitk128" else 101376)


    if mxopt.variant(state,"lds-ring") == "n2048":
        return max(ldsNumBytes,163840)
    if mxopt.variant(state, "lds-ring") == "mt128":
        return max(ldsNumBytes, 163840)
    ldsNumBytes = max(ldsNumBytes, mxopt.common.common_k_stages(state) * state["LdsOffsetA_Blk"])
    return ldsNumBytes

def lds_ring_reject_missing_unroll(printRejectionReason, state):
    # Import cycle: Solution -> mxopt.common -> Solution.
    from tensilelite.SolutionStructs.Solution import reject
    reject(state, printRejectionReason, "lds-ring requires native k-loop-unroll")
    return True

def lds_ring_require_unit_alpha(fields):
    fields.append(('Alpha',0x3f800000))

def lds_ring_set_fixed_k_counters(module, kernel):
    module.add(SMovB32(dst=sgpr('LoopCounterL'),src=mxopt.common.common_k_stages(kernel)))
    module.add(SMovB32(dst=sgpr('OrigLoopCounter'),src=mxopt.common.common_k_stages(kernel)))

def lds_ring_reserve_stage_layout(kernel, layout, writer):
    if lds_ring_n512_gate(kernel):
        kernel["LdsNumBytes"] = max(kernel["LdsNumBytes"], 159744 if mxopt.enabled(kernel, "scale-preload") else 3 * int(layout.totalSize))
    if lds_ring_n32_gate(kernel):
        kernel["LdsNumBytes"] = max(kernel["LdsNumBytes"], 55296)
        return
    if lds_ring_splitk128_gate(kernel):
        kernel["LdsNumBytes"] = max(kernel["LdsNumBytes"], 106496 if mxopt.variant(kernel,"scale-preload") == "splitk128" else 101376)
        return
    if lds_ring_n2048_gate(kernel):
        kernel["LdsNumBytes"] = max(kernel["LdsNumBytes"],163840)
        return
    if lds_ring_mt128_gate(kernel):
        kernel["LdsNumBytes"] = max(kernel["LdsNumBytes"], 163840)
        return
    if mxopt.common.common_has_n128_output(kernel):
      if mxopt.enabled(
          kernel,
          'preshuffle-to-registers',
      ): mxopt.preshuffle_to_registers.preshuffle_to_registers_place_n128_weight_tiles(
              kernel,
              writer,
          )
      elif mxopt.enabled(kernel, 'scale-preload'): mxopt.scale_preload.scale_preload_place_n128_stage_layout(
              kernel,
              writer,
          )
      else:
        kernel["LdsNumBytes"]=max(kernel["LdsNumBytes"],5*int(layout.totalSize))
        if mxopt.enabled(kernel, 'AIHPBLAS-5999-compact-scales'):
            mxopt.aihpblas_5999_compact_scales.aihpblas_5999_compact_scales_place_n128_scale_panel(
                kernel,
                layout,
                writer,
            )
    elif mxopt.enabled(
        kernel,
        'preshuffle-to-registers',
    ): mxopt.preshuffle_to_registers.preshuffle_to_registers_place_n32_weight_tiles(
            kernel,
            writer,
        )
    else:
      kernel["LdsNumBytes"] = max(kernel["LdsNumBytes"], mxopt.common.common_k_stages(kernel) * int(layout.totalSize))
      if (mxopt.enabled(kernel, 'AIHPBLAS-5999-compact-scales')
          and mxopt.aihpblas_5999_compact_scales.aihpblas_5999_compact_scales_place_m8192_scale_panels_applies(kernel)
      ):
          mxopt.aihpblas_5999_compact_scales.aihpblas_5999_compact_scales_place_m8192_scale_panels(
              kernel,
              layout,
              writer,
          )

def lds_ring_discard_overwrite_barriers(byId, em):
    prior=byId.get(em.before)
    if prior is None or prior.opType!='wait_gr':
        # Each whole-K stage is disjoint: a read-before-overwrite
        # rendezvous cannot protect a future write to this stage.
        em.instructions=[]

def lds_ring_track_stage_requests(byId, em, ki, self):
    fixed=getattr(self,'_mxfp8FixedTile',None)
    preloop=getattr(self,'_mxfp8Preloop',False)
    if em.opType=='gr' and (preloop or fixed is not None):
        role=em.source.tensor
        tile=em.source.mtIteration+(0 if preloop else fixed)
        half=0 if role in ('SA','SB') else em.source.tiles.subIterK_start
        for inst in em.instructions:
            if isinstance(inst,BufferLoadB128):
                self.writer._mxfp8Requests[id(inst)]=(inst,(role,tile,half))
    if fixed is not None and (em.opType=='wait_gr' and ki==0
            or em.opType=='sync' and byId.get(em.before) is not None
            and byId[em.before].opType=='wait_gr' and ki==0):
        # The preceding full-tile frontier already admitted
        # both halves of this disjoint LDS stage.
        em.instructions=[]
    if em.opType=='wait_gr' and (preloop or fixed is not None):
        target=(0,1) if preloop else (fixed+1,1)
        for inst in em.instructions:
            if isinstance(inst,SWaitCnt):
                self.writer._mxfp8WaitTargets[id(inst)]=(inst,target)

def lds_ring_copy_ngll_request_ids(emitted_3d, initEmitted, writer):
    common_copy_requests(writer,emitted_3d,initEmitted)

def lds_ring_copy_nll_request_ids(emitted_3d, fusedEmitted, writer):
    common_copy_requests(writer,emitted_3d,fusedEmitted)

def lds_ring_defer_stage_frontier(em_list, scheduled):
    scheduled=lds_ring_defer_whole_k_frontier(scheduled,em_list)
    return scheduled

def lds_ring_recount_loop_waits(label, module, writer):
    if label=='MXFP8_ACCEPTED_PRELOOP':writer._mxfp8Issued=[]
    module=lds_ring_recount_whole_k_waits(writer,module)
    return module

def lds_ring_restore_accepted_frontier(writer):
    writer._mxfp8Issued=list(writer._mxfp8AcceptedIssued)

def lds_ring_branch_to_generic_loop(done, module, writer):
    if done is None:
        return
    module.add(SBranch(labelName=writer._mxfp8FixedFallbackLabel.getLabelName()))
    module.add(done)

def lds_ring_populate_fixed_k_stages(emitter, self):
    stages=mxopt.common.common_k_stages(emitter.kernel)
    self._mxfp8EarlyMain = []
    for t in range(stages-2):
        emitter._mxfp8FixedTile = t
        em_copy = copy.deepcopy(self._emitted)
        emitter.populate(em_copy,unroll_iter=t % self.unroll_factor)
        self._mxfp8EarlyMain.append(em_copy)
    emitter._mxfp8FixedTile = stages-2
    em_copy = copy.deepcopy(self._ngll_emitted)
    emitter.populate(em_copy,unroll_iter=(stages-2) % self.unroll_factor)
    self._mxfp8RingNgll[(stages-2) % self.unroll_factor] = em_copy
    emitter._mxfp8FixedTile = stages-1
    em_copy = copy.deepcopy(self._nll_emitted)
    emitter.populate(em_copy,unroll_iter=(stages-1) % self.unroll_factor)
    self._mxfp8RingNll[(stages-1) % self.unroll_factor] = em_copy
    emitter._mxfp8FixedTile = None

def lds_ring_populate_ring_schedules(emitter, kernel, self):
    if lds_ring_mt128_gate(kernel) or lds_ring_n512_gate(kernel) or lds_ring_splitk128_gate(kernel) or lds_ring_n2048_gate(kernel):
        self._emitter = emitter
        return
    self._mxfp8RingMain, self._mxfp8RingNgll, self._mxfp8RingNll = [], [], []
    emitter._mxfp8WholeK = True
    for ui in range(self.unroll_factor):
        for source, target in ((self._emitted, self._mxfp8RingMain),
                               (self._ngll_emitted, self._mxfp8RingNgll),
                               (self._nll_emitted, self._mxfp8RingNll)):
            em_copy = copy.deepcopy(source)
            emitter.populate(em_copy, unroll_iter=ui)
            target.append(em_copy)
    if mxopt.enabled(kernel, 'lds-ring'):
        mxopt.lds_ring.lds_ring_populate_fixed_k_stages(emitter, self)
    emitter._mxfp8WholeK = False

def lds_ring_dispatch_ring_preloop(kernel, module, self, writer):
    if lds_ring_mt128_gate(kernel) or lds_ring_n512_gate(kernel) or lds_ring_splitk128_gate(kernel) or lds_ring_n2048_gate(kernel):
        return None, module
    ordinary=Label(writer.labels.getNameInc('Mxfp8OrdinaryPreloop'),'')
    done=Label(writer.labels.getNameInc('Mxfp8PreloopReady'),'')
    accepted=Module('native entry-dispatched five-tile preloop')
    accepted.add(SBranch(labelName=ordinary.getLabelName()))
    accepted.add(writer._mxfp8ExactPreloopLabel)
    if mxopt.enabled(
        kernel,
        'kernarg-preload-loads',
    ): exact = mxopt.kernarg_preload_loads.kernarg_preload_loads_copy_accepted_preloop(
            self,
            writer,
        )
    else:
        exact=copy.deepcopy(self._preloop_emitted)
        group=exact[0][0]
        drain=next(i for i,em in enumerate(group) if em.opType=='wait_gr')
        prefix=group[:drain]
        other=[em for em in prefix if em.opType not in ('gr','gr_inc')]
        weights=[em for em in prefix if em.opType in ('gr','gr_inc') and em.source.tensor=='A']
        activation=[em for em in prefix if em.opType in ('gr','gr_inc') and em.source.tensor!='A']
        group[:drain]=activation+weights+other
        self._emitter._mxfp8WholeK=True
        self._emitter._mxfp8Preloop=True
        self._emitter.populate(exact,unroll_iter=0)
        self._emitter._mxfp8Preloop=False
        self._emitter._mxfp8WholeK=False
        for partition in exact:
            for group in partition:
                for em in group:
                    if em.opType=='skip':em.instructions=[]
                    if em.moduleId==getattr(self,'_mxfp8FoldModuleId',None):
                        em.instructions=([] if (mxopt.enabled(kernel, "specialized-prologue") and mxopt.variant(
                                kernel,
                                'specialized-prologue',
                            ) != "geometry") else [writer.computePostLoopFusedStore(kernel)])
    if (mxopt.enabled(kernel, 'preshuffle-to-registers')
        and mxopt.preshuffle_to_registers.preshuffle_to_registers_insert_activation_seed_applies(kernel)
    ):
        mxopt.preshuffle_to_registers.preshuffle_to_registers_insert_activation_seed(exact, kernel, self, writer)
    accepted.add(self._emitLoop(writer,kernel,'MXFP8_ACCEPTED_PRELOOP',exact,schedule=False))
    if mxopt.enabled(kernel, 'kernarg-preload-loads'):
        mxopt.kernarg_preload_loads.kernarg_preload_loads_save_accepted_request_frontier(writer)
    accepted.add(SBranch(labelName=done.getLabelName()))
    accepted.add(ordinary)
    accepted.add(module)
    module=accepted
    return done, module

def lds_ring_recount_whole_k_waits(writer,module):
    """Resolve full-stage LDS availability against the emitted request frontier."""
    out=[]
    for inst in module.flatitems():
        record=writer._mxfp8Requests.get(id(inst))
        if record:writer._mxfp8Issued.append(record[1])
        record=writer._mxfp8WaitTargets.get(id(inst))
        if record:
            target=record[1]
            last=max((i for i,q in enumerate(writer._mxfp8Issued) if q[1]<=target[0]),default=-1)
            cnt=min(63,len(writer._mxfp8Issued)-last-1)
            out.append(SWaitCnt(vlcnt=cnt,comment='native whole-K full-stage request frontier'))
        else:out.append(inst)
    module.setItems(out)
    return module

def lds_ring_defer_whole_k_frontier(module,emitted):
    """Keep native spreading while placing next-stage reads after the request tail."""
    selected={id(inst) for em in emitted if em.opType in ('wait_gr','sync','lr_inc','lr') for inst in em.instructions}
    items=list(module.flatitems())
    ready=[inst for inst in items if id(inst) in selected]
    rest=[inst for inst in items if id(inst) not in selected]
    loads=[i for i,inst in enumerate(rest) if isinstance(inst,BufferLoadB128)]
    if loads and ready:
        end=loads[-1]+1
        module.setItems(rest[:end]+ready+rest[end:])
    return module

def lds_ring_global_addresses(writer, kernel, bOnly=False):
    m=Module('native exact five-tile GR geometry')
    bOnly = bOnly or mxopt.enabled(kernel, "preshuffle-to-registers")
    v=writer.vgprPool.checkOut(7,tag='mxfp8ExactGRGeometry')
    lane,col,bit,row,wave,rot,base=range(v,v+7)
    m.add(VAndB32(dst=vgpr(lane),src0=63,src1=vgpr('Serial')))
    m.add(VAndB32(dst=vgpr(col),src0=7,src1=vgpr(lane)))
    m.add(VBfeU32(dst=vgpr(bit),src0=vgpr(lane),src1=4,src2=1))
    m.add(VLShiftLeftB32(dst=vgpr(bit),shiftHex=2,src=vgpr(bit)))
    m.add(VXorB32(dst=vgpr(col),src0=vgpr(col),src1=vgpr(bit)))
    m.add(VLShiftRightB32(dst=vgpr(row),shiftHex=3,src=vgpr(lane)))
    m.add(VLShiftRightB32(dst=vgpr(wave),shiftHex=6,src=vgpr('Serial')))
    if not bOnly:
        ti=writer.states.a.tileInfo
        shuffled=mxopt.enabled(kernel, "AIHPBLAS-5998-preshuffle")
        m.add(VLShiftLeftAddU32(dst=vgpr(base),src0=vgpr(wave),shiftHex=4,src1=vgpr(row)))
        m.add(VMulU32U24(dst=vgpr(base),src0=16 if shuffled else mxopt.common.common_exact_shape_k(kernel),src1=vgpr(base)))
        if shuffled and (mxopt.common.common_uses_two_wave_layout(kernel)):
            m.add(VMulU32U24(dst=vgpr(bit),src0=16*mxopt.common.common_exact_shape_k(kernel)-256,src1=vgpr(wave)))
            m.add(VAddU32(dst=vgpr(base),src0=vgpr(base),src1=vgpr(bit)))
        m.add(VLShiftLeftAddU32(dst=vgpr(ti.sharedVgprGROffset[0]),src0=vgpr(col),shiftHex=8 if shuffled else 4,src1=vgpr(base)))
        if len(ti.sharedVgprGROffset)>1:
            m.add(VAndB32(dst=vgpr(bit),src0=4,src1=vgpr(col)))
            m.add(VAndB32(dst=vgpr(rot),src0=3,src1=vgpr(col)))
            m.add(VAddU32(dst=vgpr(rot),src0=2,src1=vgpr(rot)))
            m.add(VAndB32(dst=vgpr(rot),src0=3,src1=vgpr(rot)))
            m.add(VAddU32(dst=vgpr(rot),src0=vgpr(rot),src1=vgpr(bit)))
            m.add(VAddU32(dst=vgpr(base),src0=128 if shuffled else 8*mxopt.common.common_exact_shape_k(kernel),src1=vgpr(base)))
            m.add(VLShiftLeftAddU32(dst=vgpr(ti.sharedVgprGROffset[1]),src0=vgpr(rot),shiftHex=8 if shuffled else 4,src1=vgpr(base)))
    ti=writer.states.b.tileInfo
    m.add(VAndB32(dst=vgpr(bit),src0=4,src1=vgpr(col)))
    m.add(VAndB32(dst=vgpr(rot),src0=1,src1=vgpr(wave)))
    m.add(VLShiftLeftB32(dst=vgpr(rot),shiftHex=1,src=vgpr(rot)))
    m.add(VAndB32(dst=vgpr(col),src0=3,src1=vgpr(col)))
    m.add(VAddU32(dst=vgpr(col),src0=vgpr(col),src1=vgpr(rot)))
    m.add(VAndB32(dst=vgpr(col),src0=3,src1=vgpr(col)))
    m.add(VAddU32(dst=vgpr(col),src0=vgpr(col),src1=vgpr(bit)))
    m.add(VLShiftLeftAddU32(dst=vgpr(base),src0=vgpr(wave),shiftHex=3,src1=vgpr(row)))
    m.add(VMulU32U24(dst=vgpr(base),src0=mxopt.common.common_exact_shape_k(kernel),src1=vgpr(base)))
    m.add(VLShiftLeftAddU32(dst=vgpr(ti.sharedVgprGROffset[0]),src0=vgpr(col),shiftHex=4,src1=vgpr(base)))
    if len(ti.sharedVgprGROffset)>1:
        m.add(VAndB32(dst=vgpr(bit),src0=4,src1=vgpr(col)))
        m.add(VAndB32(dst=vgpr(rot),src0=3,src1=vgpr(col)))
        m.add(VAddU32(dst=vgpr(rot),src0=2,src1=vgpr(rot)))
        m.add(VAndB32(dst=vgpr(rot),src0=3,src1=vgpr(rot)))
        m.add(VAddU32(dst=vgpr(rot),src0=vgpr(rot),src1=vgpr(bit)))
        m.add(VAddU32(dst=vgpr(base),src0=8*mxopt.common.common_exact_shape_k(kernel),src1=vgpr(base)))
        m.add(VLShiftLeftAddU32(dst=vgpr(ti.sharedVgprGROffset[1]),src0=vgpr(rot),shiftHex=4,src1=vgpr(base)))
    for i,rl in enumerate(ti.localSubtilesRegister):
        assert rl.is_sgpr
        for reg in rl:m.add(SMovB32(dst=sgpr(reg),src=i*16*mxopt.common.common_exact_shape_k(kernel)))
    writer.vgprPool.checkIn(v)
    return m

def lds_ring_local_addresses(writer, kernel):
    m=Module('native exact five-tile LR geometry')
    v=writer.vgprPool.checkOut(6,tag='mxfp8ExactLRGeometry')
    lane,group,bit,base,c0,c1=range(v,v+6)
    m.add(VAndB32(dst=vgpr(lane),src0=15,src1=vgpr('Serial')))
    m.add(VBfeU32(dst=vgpr(group),src0=vgpr('Serial'),src1=4,src2=2))
    m.add(VLShiftRightB32(dst=vgpr(bit),shiftHex=3,src=vgpr(lane)))
    m.add(VLShiftLeftAddU32(dst=vgpr(group),src0=vgpr(bit),shiftHex=1,src1=vgpr(group)))
    m.add(VAndB32(dst=vgpr(group),src0=3,src1=vgpr(group)))
    m.add(VBfeU32(dst=vgpr(bit),src0=vgpr(lane),src1=1,src2=1))
    m.add(VLShiftLeftOrB32(dst=vgpr(c0),src0=vgpr(bit),shiftHex=2,src1=vgpr(group)))
    m.add(VXorB32(dst=vgpr(c1),src0=4,src1=vgpr(c0)))
    m.add(VLShiftLeftB32(dst=vgpr(base),shiftHex=7,src=vgpr(lane)))
    if not mxopt.enabled(kernel, "preshuffle-to-registers"):
        m.add(VLShiftRightB32(dst=vgpr(bit),shiftHex=6,src=vgpr('Serial')))
        m.add(VLShiftLeftAddU32(dst=vgpr(bit),src0=vgpr(bit),shiftHex=11,src1=vgpr(base)))
        if common_lds_offset(writer,'A'):
            m.add(VAddU32(dst=vgpr(bit),src0=common_lds_offset(writer,'A'),src1=vgpr(bit)))
        for i,reg in enumerate(writer.states.a.tileInfo.sharedVgprLROffset):
            m.add(VLShiftLeftAddU32(dst=vgpr(reg),src0=vgpr(c0 if i==0 else c1),shiftHex=4,src1=vgpr(bit)))
    if common_lds_offset(writer, 'B'):
        m.add(VAddU32(dst=vgpr(base),src0=common_lds_offset(writer, 'B'),src1=vgpr(base)))
    for i,reg in enumerate(writer.states.b.tileInfo.sharedVgprLROffset):
        m.add(VLShiftLeftAddU32(dst=vgpr(reg),src0=vgpr(c0 if i==0 else c1),shiftHex=4,src1=vgpr(base)))
    writer.vgprPool.checkIn(v)
    return m

def lds_ring_scale_global_addresses(writer, kernel):
    m=Module('native exact five-tile scale GR geometry')
    if mxopt.enabled(kernel, 'preshuffle-to-registers'):
        return m
    v=writer.vgprPool.checkOut(2,tag='mxfp8ExactScaleGR')
    for ti in (writer.states.mxsa.tileInfo,writer.states.mxsb.tileInfo):
        reg=ti.sharedVgprGROffset[0]
        if ti.tc == 'MXSA' and mxopt.enabled(
            kernel,
            'AIHPBLAS-5999-compact-scales',
        ): mxopt.aihpblas_5999_compact_scales.aihpblas_5999_compact_scales_set_panel_stride_and_origin(
                m,
                reg,
                kernel,
            )
        else:
            m.add(VLShiftRightB32(dst=vgpr(v),shiftHex=4,src=vgpr('Serial')))
            m.add(VMulU32U24(dst=vgpr(v),src0=mxopt.common.common_exact_shape_k(kernel),src1=vgpr(v)))
            m.add(VAndB32(dst=vgpr(v+1),src0=15,src1=vgpr('Serial')))
            m.add(VLShiftLeftAddU32(dst=vgpr(reg),src0=vgpr(v+1),shiftHex=4,src1=vgpr(v)))
    writer.vgprPool.checkIn(v)
    return m

def lds_ring_local_write_addresses(writer, kernel):
    m=Module('native exact five-tile LDS write bases')
    if mxopt.enabled(kernel, 'preshuffle-to-registers') and kernel['NumThreads'] == 64:
        return mxopt.preshuffle_to_registers.preshuffle_to_registers_initialize_lds_write_bases(m, writer)
    v=writer.vgprPool.checkOut(1,tag='mxfp8ExactLW')
    if mxopt.common.common_has_n128_output(kernel):
        # Keep the wave in its named write-base destination: released argument
        # temporaries may still have pending SMEM writes during entry overlap.
        m.add(VLShiftRightB32(dst=vgpr(v),shiftHex=6,src=vgpr('Serial')))
        m.add(SNop(1,comment='native VALU to readfirstlane spacing'))
        m.add(VReadfirstlaneB32(dst=sgpr('LocalWriteBaseAddrB'),src=vgpr(v)))
        m.add(SLShiftLeftB32(dst=sgpr('LocalWriteBaseAddrA'),src=sgpr('LocalWriteBaseAddrB'),shiftHex=11))
        if common_lds_offset(writer,'A'):
            m.add(SAddU32(dst=sgpr('LocalWriteBaseAddrA'),src0=common_lds_offset(writer,'A'),src1=sgpr('LocalWriteBaseAddrA')))
        m.add(SLShiftLeftB32(dst=sgpr('LocalWriteBaseAddrB'),src=sgpr('LocalWriteBaseAddrB'),shiftHex=10))
        for tc in ('MXSA','MXSB','B'):
            m.add(SAddU32(dst=sgpr('LocalWriteBaseAddr'+tc),src0=common_lds_offset(writer,tc),src1=sgpr('LocalWriteBaseAddrB')))
        writer.vgprPool.checkIn(v)
        return m
    with writer.allocTmpSgpr(1,tag='mxfp8ExactLWWave') as st:
        m.add(VLShiftRightB32(dst=vgpr(v),shiftHex=6,src=vgpr('Serial')))
        m.add(SNop(1,comment='native VALU to readfirstlane spacing'))
        m.add(VReadfirstlaneB32(dst=sgpr(st.idx),src=vgpr(v)))
        m.add(SLShiftLeftB32(dst=sgpr('LocalWriteBaseAddrA'),src=sgpr(st.idx),shiftHex=11))
        if common_lds_offset(writer,'A'):
            m.add(SAddU32(dst=sgpr('LocalWriteBaseAddrA'),src0=common_lds_offset(writer,'A'),src1=sgpr('LocalWriteBaseAddrA')))
        m.add(SLShiftLeftB32(dst=sgpr(st.idx),src=sgpr(st.idx),shiftHex=10))
        for tc,start in [('B',common_lds_offset(writer, 'B')),('MXSA',common_lds_offset(writer, 'MXSA')),('MXSB',common_lds_offset(writer, 'MXSB'))]:
            m.add(SAddU32(dst=sgpr('LocalWriteBaseAddr'+tc),src0=start,src1=sgpr(st.idx)))
    writer.vgprPool.checkIn(v)
    return m

def lds_ring_scale_local_addresses(writer, kernel):
    m=Module('native exact five-tile scale LR geometry')
    v=writer.vgprPool.checkOut(2,tag='mxfp8ExactScaleLR')
    m.add(VAndB32(dst=vgpr(v),src0=63,src1=vgpr('Serial')))
    m.add(VLShiftLeftB32(dst=vgpr(v+1),shiftHex=2,src=vgpr(v)))
    ti=writer.states.mxsb.tileInfo
    m.add(VAddU32(dst=vgpr(ti.sharedVgprLROffset[0]),src0=common_lds_offset(writer, 'MXSB'),src1=vgpr(v+1)))
    ti=writer.states.mxsa.tileInfo
    if mxopt.enabled(
        kernel,
        'AIHPBLAS-5999-compact-scales',
    ): mxopt.aihpblas_5999_compact_scales.aihpblas_5999_compact_scales_convert_panel_lane_offset(
            m,
            v,
        )
    else:
        m.add(VMovB32(dst=vgpr(v),src=vgpr(v+1)))
    m.add(VAddU32(dst=vgpr(ti.sharedVgprLROffset[0]),src0=common_lds_offset(writer, 'MXSA'),src1=vgpr(v)))
    if ti.scalePermSelVgpr is not None and not mxopt.enabled(kernel, "preshuffle-to-registers"):
        if kernel['MacroTile0']==16 and kernel['NumThreads']==64:
            m.add(VAndB32(dst=vgpr(ti.scalePermSelVgpr),src0=1,src1=sgpr('PersistentIterationEnd')))
        else:
            m.add(VLShiftRightB32(dst=vgpr(ti.scalePermSelVgpr),shiftHex=6,src=vgpr('Serial')))
        m.add(VMovB32(dst=vgpr(v+1),src=hex(SCALE_PERM_SEL_DELTA)))
        m.add(VMulLOU32(dst=vgpr(ti.scalePermSelVgpr),src0=vgpr(v+1),src1=vgpr(ti.scalePermSelVgpr)))
        m.add(VAddU32(dst=vgpr(ti.scalePermSelVgpr),src0=hex(SCALE_PERM_SEL_IDENTITY),src1=vgpr(ti.scalePermSelVgpr)))
    writer.vgprPool.checkIn(v)
    return m




def lds_ring_validate_dependencies(printRejectionReason, state):
    if lds_ring_n512_gate(state) or mxopt.variant(state, "lds-ring") in ("mt128", "splitk128", "n32", "n2048"):
        return False
    """Select the reject missing unroll path."""
    return (mxopt.enabled(
        state,
        'lds-ring',
    ) and (not mxopt.enabled(
        state,
        'k-loop-unroll',
    ))) and mxopt.lds_ring.lds_ring_reject_missing_unroll(
            printRejectionReason,
            state,
        )


def lds_ring_can_discard_overwrite_barriers(self, em):
    """Select the discard overwrite barriers path."""
    return getattr(self, '_mxfp8WholeK', False) and (not getattr(self, '_mxfp8Preloop', False)) and (em.opType == 'sync')


def lds_ring_can_track_stage_requests(self):
    """Select the track stage requests path."""
    return not mxopt.enabled(self.kernel, 'kernarg-preload-loads')


def lds_ring_can_recount_fixed_loop_waits(kernel, label):
    """Select the recount loop waits path."""
    return not mxopt.enabled(
        kernel,
        'kernarg-preload-loads',
    ) and lds_ring_can_recount_loop_waits(label)


def lds_ring_can_restore_accepted_frontier(kernel):
    if mxopt.variant(kernel, "kernarg-preload-loads") in {"splitk128", "n32"}:
        return False
    """Select the restore accepted frontier path."""
    return mxopt.enabled(kernel, 'kernarg-preload-loads')


def lds_ring_can_build_preloop(self):
    """Select the build preloop path."""
    return bool(self._kernel)


def lds_ring_can_defer_stage_frontier(k, label):
    """Select the defer stage frontier path."""
    return label.startswith('MXFP8_FIXED_MAIN') and k == 1


def lds_ring_can_recount_loop_waits(label):
    """Identify the native fixed schedules before kernarg preload hooks."""
    return label == 'MXFP8_ACCEPTED_PRELOOP' or label.startswith('MXFP8_FIXED')




def lds_ring_mt128_gate(kernel):
    return (tuple(kernel['ISA']) == (9,5,0)
        and mxopt.common.common_has_mt128_n32_tile(kernel)
        and kernel['DepthU'] == 256
        and kernel['PrefetchGlobalRead'] == 2
        and kernel['PrefetchLocalRead'] == 1 and kernel['LocalSplitU'] == 1
        and kernel['UseSubtileImpl'] and kernel['SourceSwap'] is False
        and mxopt.common.common_has_m25600_n32_output(kernel)
        and mxopt.variant(kernel, 'lds-ring') == 'mt128')


def lds_ring_mt128_advance(module, register, stride, limit, origin):
    module.add(SAddU32(dst=sgpr(register),src0=sgpr(register),src1=stride))
    module.add(SCmpEQU32(src0=sgpr(register),src1=limit))
    module.add(SCSelectB32(dst=sgpr(register),src0=origin,src1=sgpr(register)))


def lds_ring_mt128_native_gr(scheduler, writer, kernel, state):
    """Emit the generator's GR atoms with this stage's named LDS write bases."""
    lds_ring_tiles = dict(A=MFMATileRange(0,2,0,2), B=MFMATileRange(0,2,0,2))
    lds_ring_tc = {'A':'A','B':'B','SA':'MXSA','SB':'MXSB'}
    lds_ring_groups=[]; lds_ring_group=[]; lds_ring_seen=set()
    for lds_ring_op in scheduler._make_gr_all_tensors(0,lds_ring_tiles):
        lds_ring_tensor=lds_ring_op.tensor
        if 'tensor_filter' in state and lds_ring_tensor not in state['tensor_filter']:
            continue
        if lds_ring_tensor == 'B' and state.get('issue_activation_tile', state['issue_tile']) >= 24:
            continue
        if lds_ring_tensor == 'A' and mxopt.enabled(kernel, 'prologue-trim') and state['issue_tile'] < 3:
            continue
        if lds_ring_tensor == 'SA' and mxopt.enabled(kernel, 'AIHPBLAS-5999-compact-scales'):
            continue
        if lds_ring_tensor == 'A' and mxopt.enabled(kernel, 'prefetch-lookahead') and state['issue_tile'] >= 24:
            continue
        if lds_ring_tensor == 'A' and mxopt.enabled(kernel, 'AIHPBLAS-5998-preshuffle') and 'A' in lds_ring_seen:
            continue
        if lds_ring_tensor == 'SB' and mxopt.enabled(kernel, 'scale-preload'):
            continue
        if lds_ring_tensor == 'SB' and mxopt.enabled(kernel, 'decoupled-weight-waits'):
            lds_ring_groups.append([mxopt.decoupled_weight_waits.decoupled_weight_waits_mt128_scale_read(state)])
            state['requests'].append(('SB', state.get('issue_activation_tile', state['issue_tile'])))
            continue
        lds_ring_channel=lds_ring_tc[lds_ring_tensor]
        lds_ring_base=state['bases'][lds_ring_tensor]
        lds_ring_original=writer.sgprs['LocalWriteBaseAddr'+lds_ring_channel]
        lds_ring_offset=state['writeA'] if lds_ring_tensor=='A' else state['writeB']
        if lds_ring_tensor not in lds_ring_seen:
            lds_ring_seen.add(lds_ring_tensor)
            if lds_ring_tensor == 'A' and mxopt.enabled(kernel, 'preshuffle-to-registers'):
                pass  # Direct register weights do not consume an LDS write base.
            elif lds_ring_tensor == 'B' and state.get('fold_activation_lr', False):
                stage = state['activation_origin'] + state.get('issue_activation_tile',state['issue_tile'])%state['activation_stages']*state['activation_stride']
                lds_ring_group.append(SAddU32(dst=sgpr(lds_ring_base),src0=sgpr(lds_ring_original),src1=stage-writer.ldsStartOffsetB))
            else:
                lds_ring_group.append(SAddU32(dst=sgpr(lds_ring_base),src0=sgpr(lds_ring_original),src1=sgpr(lds_ring_offset)))
                if lds_ring_tensor!='A':
                    lds_ring_group.append(SSubU32(dst=sgpr(lds_ring_base),src0=sgpr(lds_ring_base),src1=writer.ldsStartOffsetB))
            lds_ring_group.append(RegSet('s','sgprLocalWriteBaseAddr'+lds_ring_channel,lds_ring_base))
        if lds_ring_tensor == 'A' and mxopt.enabled(kernel, 'AIHPBLAS-5998-preshuffle'):
            if mxopt.enabled(kernel, 'preshuffle-to-registers'):
                groups = mxopt.preshuffle_to_registers.preshuffle_to_registers_mt128_gr(state)
            else:
                groups = mxopt.aihpblas_5998_preshuffle.aihpblas_5998_preshuffle_mt128_gr(lds_ring_base, state)
            groups[0] = lds_ring_group + groups[0]
            state['requests'].extend([('A', state['issue_tile'])]*8)
            lds_ring_groups.extend(groups)
            lds_ring_group = []
            continue
        for lds_ring_inst in scheduler._emitter.emit_gr(lds_ring_op):
            lds_ring_group.append(lds_ring_inst)
            if isinstance(lds_ring_inst,BufferLoadB128):
                state['requests'].append((lds_ring_tensor, state.get('issue_activation_tile', state['issue_tile'])))
                lds_ring_groups.append(lds_ring_group);lds_ring_group=[]
    for lds_ring_tensor,lds_ring_channel in lds_ring_tc.items():
        lds_ring_group.append(RegSet('s','sgprLocalWriteBaseAddr'+lds_ring_channel,writer.sgprs['LocalWriteBaseAddr'+lds_ring_channel]))
    if lds_ring_group and lds_ring_groups:lds_ring_groups[-1].extend(lds_ring_group)
    return lds_ring_groups


def lds_ring_mt128_native_lr(scheduler, writer, kernel, state):
    """Reuse native LR maps and leases; add the independent ring origins."""
    lds_ring_module=Module('lds_ring_mt128_native_lr')
    lds_ring_emit=scheduler._emitter
    if mxopt.enabled(kernel, 'AIHPBLAS-5999-compact-scales'):
        mxopt.aihpblas_5999_compact_scales.aihpblas_5999_compact_scales_mt128_read(lds_ring_module, state)
    if mxopt.enabled(kernel, 'scale-preload'):
        mxopt.scale_preload.scale_preload_mt128_read(lds_ring_module, state)
    for lds_ring_tensor in ('SA','SB','A','B'):
        if lds_ring_tensor == 'SB' and mxopt.enabled(kernel, 'decoupled-weight-waits'):
            continue
        if lds_ring_tensor == 'SA' and mxopt.enabled(kernel, 'AIHPBLAS-5999-compact-scales'):
            continue
        if lds_ring_tensor == 'A' and mxopt.enabled(kernel, 'preshuffle-to-registers'):
            continue
        lds_ring_ti=lds_ring_emit.tileInfoMap[lds_ring_tensor]
        lds_ring_saved=list(lds_ring_ti.sharedVgprLROffset)
        lds_ring_delta=state['readA'] if lds_ring_tensor=='A' else state['readB']
        fold_activation = lds_ring_tensor == 'B' and state.get('fold_activation_lr', False)
        for lds_ring_i,lds_ring_reg in enumerate(lds_ring_saved):
            lds_ring_tmp=state['lr'][lds_ring_tensor][lds_ring_i]
            if fold_activation:
                # The base is invariant; fixed tile stages are DS immediates.
                if state['current_tile'] == 0:
                    lds_ring_module.add(VAddU32(dst=vgpr(lds_ring_tmp),src0=-writer.ldsStartOffsetB,src1=vgpr(lds_ring_reg)))
                continue
            lds_ring_module.add(VAddU32(dst=vgpr(lds_ring_tmp),src0=sgpr(lds_ring_delta),src1=vgpr(lds_ring_reg)))
            if lds_ring_tensor!='A':
                lds_ring_module.add(VAddU32(dst=vgpr(lds_ring_tmp),src0=-writer.ldsStartOffsetB,src1=vgpr(lds_ring_tmp)))
        lds_ring_ti.sharedVgprLROffset[:]=state['lr'][lds_ring_tensor]
        try:
            for lds_ring_k in ((0,) if lds_ring_tensor in ('SA','SB') else (0,1)):
                lds_ring_p=LRPlacement(tensor=lds_ring_tensor,mtIteration=0,tiles=MFMATileRange(lds_ring_k,lds_ring_k+1,0,2),subIterK_slot=lds_ring_k,partition=0)
                lds_ring_mfma=scheduler._partitions[0][lds_ring_k].mfma
                lds_ring_p.vgpr_tile_map=copy.deepcopy(lds_ring_mfma.vgpr_tile_maps[lds_ring_tensor])
                if fold_activation:
                    lds_ring_ti._mxoptFixedLdsReadOffset = state['current_tile']%state['activation_stages']*state['activation_stride']
                try:
                    for lds_ring_inst in lds_ring_emit.emit_lr(lds_ring_p,0):
                        lds_ring_module.add(lds_ring_inst)
                finally:
                    lds_ring_ti._mxoptFixedLdsReadOffset = 0
        finally:lds_ring_ti.sharedVgprLROffset[:]=lds_ring_saved
    lds_ring_items=list(lds_ring_module.items())
    lds_ring_address=[i for i in lds_ring_items if not type(i).__name__.startswith('DSLoad')]
    lds_ring_reads=[i for i in lds_ring_items if type(i).__name__.startswith('DSLoad')]
    if mxopt.enabled(kernel, 'preshuffle-to-registers'):
        return lds_ring_module
    assert len(lds_ring_reads)==18,len(lds_ring_reads)
    lds_ring_ordered=Module('lds_ring_mt128_native_lr')
    for lds_ring_inst in lds_ring_address+lds_ring_reads[:2]+lds_ring_reads[2:6]+lds_ring_reads[10:14]+lds_ring_reads[6:10]+lds_ring_reads[14:18]:lds_ring_ordered.add(lds_ring_inst)
    return lds_ring_ordered


def lds_ring_mt128_native_mfmas(scheduler):
    return [list(scheduler._emitter.emit_mfma(scheduler._partitions[0][lds_ring_k].mfma,0)) for lds_ring_k in (0,1)]


def lds_ring_mt128_refill_advance(writer, module, state):
    for lds_ring_tensor in ('A','B','MXSA','MXSB'):
        if lds_ring_tensor == 'MXSA' and mxopt.enabled(writer.states.kernel, 'AIHPBLAS-5999-compact-scales'):
            continue
        if lds_ring_tensor == 'MXSB' and mxopt.enabled(writer.states.kernel, 'scale-preload'):
            continue
        lds_ring_srd='Srd'+lds_ring_tensor
        module.add(SAddU32(dst=sgpr(lds_ring_srd),src0=sgpr(lds_ring_srd),src1=4096 if lds_ring_tensor == 'A' and mxopt.enabled(writer.states.kernel, 'AIHPBLAS-5998-preshuffle') else 256))
        module.add(SAddCU32(dst=sgpr(lds_ring_srd+'+1'),src0=sgpr(lds_ring_srd+'+1'),src1=0))
    if not state.get('unrolled',False):
        lds_ring_mt128_advance(module,state['writeA'],32768,98304,0)
        lds_ring_mt128_advance(module,state['writeB'],state.get('activation_stride',16384),state.get('activation_origin',98304)+state.get('activation_stages',4)*state.get('activation_stride',16384),state.get('activation_origin',98304))


def lds_ring_mt128_body(scheduler,writer,kernel,state,refill,pending):
    if mxopt.enabled(kernel, 'copy-issue-order'):
        return mxopt.copy_issue_order.copy_issue_order_mt128_body(scheduler,writer,kernel,state,refill)
    lds_ring_module=Module('lds_ring_mt128_rolled_body')
    if mxopt.enabled(kernel, 'prefetch-lookahead'):
        pending = lds_ring_mt128_frontier(state, ('B',) if mxopt.enabled(kernel, 'decoupled-weight-waits') else ('A', 'B', 'SA', 'SB'))
    lds_ring_module.add(SWaitCnt(vlcnt=pending))
    lds_ring_module.add(SBarrier(comment='lds-ring activation and weights ready across waves'))
    lds_ring_module.add(lds_ring_mt128_native_lr(scheduler,writer,kernel,state))
    if mxopt.enabled(kernel, 'decoupled-weight-waits'):
        mxopt.decoupled_weight_waits.decoupled_weight_waits_mt128_operand_wait(lds_ring_module, state)
    lds_ring_groups=lds_ring_mt128_native_gr(scheduler,writer,kernel,state) if refill else []
    lds_ring_mfmas=(
            mxopt.preshuffle_to_registers.preshuffle_to_registers_mt128_mfmas(scheduler, state)
            if mxopt.enabled(kernel, 'preshuffle-to-registers')
            else lds_ring_mt128_native_mfmas(scheduler))
    # Native MFMA slot order, original request order, split over eight slots.
    # GR groups retain their semantic issue-history entries for exact waits.
    for lds_ring_half in (0,1):
        lds_ring_module.add(SWaitCnt(dscnt=(4 if mxopt.enabled(kernel, 'preshuffle-to-registers') else 8) if lds_ring_half==0 else 0))
        if lds_ring_half == 0 and mxopt.enabled(kernel, 'AIHPBLAS-5999-compact-scales'):
            mxopt.aihpblas_5999_compact_scales.aihpblas_5999_compact_scales_mt128_extract(lds_ring_module, state)
        for lds_ring_i,lds_ring_mfma in enumerate(lds_ring_mfmas[lds_ring_half]):
            lds_ring_n=(2,1,2,1,2,1,2,1)[lds_ring_half*4+lds_ring_i] if refill else 0
            for _ in range(min(lds_ring_n, len(lds_ring_groups))):
                for lds_ring_inst in lds_ring_groups.pop(0):lds_ring_module.add(lds_ring_inst)
            lds_ring_module.add(lds_ring_mfma)
    if refill:
        assert not lds_ring_groups
        lds_ring_mt128_refill_advance(writer,lds_ring_module,state)
    if not state.get('unrolled',False):
        lds_ring_mt128_advance(lds_ring_module,state['readA'],32768,98304,0)
        lds_ring_mt128_advance(lds_ring_module,state['readB'],state.get('activation_stride',16384),state.get('activation_origin',98304)+state.get('activation_stages',4)*state.get('activation_stride',16384),state.get('activation_origin',98304))
        lds_ring_module.add(SNop(7));lds_ring_module.add(SNop(7))
    return lds_ring_module


def lds_ring_mt128_emit(scheduler,writer,kernel):
    """Provide stage/request state required by preshuffle-to-registers.mt128.

    The register-delivery variant consumes this owner's LDS stage origins,
    request frontier and native MFMA schedules; it is a later chain row,
    not an implicit optimization enabled by the ring row.
    """
    previous_owner = getattr(writer, '_mxoptMt128NativeOwner', False)
    writer._mxoptMt128NativeOwner = True
    lds_ring_module=Module('lds_ring_mt128_owner')
    if mxopt.variant(kernel, 'specialized-prologue') == 'mt128':
        lds_ring_module.add(writer._mxoptMt128EntryLabel)
    lds_ring_fallback=Label(writer.labels.getNameInc('lds_ring_mt128_native'), '')
    specialized_ready = None
    if mxopt.variant(kernel, 'specialized-prologue') == 'mt128':
        specialized_ready = mxopt.specialized_prologue.specialized_prologue_mt128_owner_guard(writer, lds_ring_module)
    for lds_ring_name,lds_ring_value in [('SizeI',25600),('SizeJ',32),('SizeL',6144),('LoopCounterL',24)]:
        lds_ring_module.add(SCmpEQU32(src0=sgpr(lds_ring_name),src1=lds_ring_value))
        lds_ring_module.add(SCBranchSCC0(labelName=lds_ring_fallback.getLabelName()))
    if mxopt.enabled(kernel, 'prologue-trim'):
        lds_ring_module.add(SCmpEQU32(src0=sgpr('MxoptEarlyWeights'),src1=1))
        lds_ring_module.add(SCBranchSCC0(labelName=lds_ring_fallback.getLabelName()))
    for atom in getattr(writer, '_deferredPreloopLraModules', []) or []:
        lds_ring_module.add(atom)
    if hasattr(writer, '_plsinFusedFlagEligible') and writer._plsinFusedFlagEligible(kernel):
        lds_ring_module.add(writer.computePostLoopFusedStore(kernel))
    if specialized_ready is not None:
        lds_ring_module.add(specialized_ready)
    lds_ring_s=writer.sgprPool.checkOut(10 if mxopt.enabled(kernel, 'AIHPBLAS-5998-preshuffle') else 9,tag='lds_ring_mt128_stages',preventOverflow=False)
    lds_ring_v=writer.vgprPool.checkOut(13 if mxopt.enabled(kernel, 'AIHPBLAS-5999-compact-scales') else 9 if mxopt.enabled(kernel, 'AIHPBLAS-5998-preshuffle') else 6,tag='lds_ring_mt128_lr_addresses',preventOverflow=False)
    lds_ring_state=dict(writeA=lds_ring_s,writeB=lds_ring_s+1,readA=lds_ring_s+2,readB=lds_ring_s+3,bases=dict(A=lds_ring_s+4,B=lds_ring_s+5,SA=lds_ring_s+6,SB=lds_ring_s+7),lr=dict(A=[lds_ring_v,lds_ring_v+1],B=[lds_ring_v+2,lds_ring_v+3],SA=[lds_ring_v+4],SB=[lds_ring_v+5]))
    lds_ring_state.update(requests=[('A',tile) for tile in range(3) for _ in range(8)] if mxopt.enabled(kernel, 'prologue-trim') else [], weight_distance=2, shuffle=[lds_ring_v+6, lds_ring_v+7, lds_ring_v+8], second_group=lds_ring_s+9, emitter=scheduler._emitter)
    if mxopt.enabled(kernel, 'activation-lookahead'):
        mxopt.activation_lookahead.activation_lookahead_mt128_config(lds_ring_state)
    if mxopt.enabled(kernel, 'AIHPBLAS-5998-preshuffle'):
        mxopt.aihpblas_5998_preshuffle.aihpblas_5998_preshuffle_mt128_addresses(lds_ring_module, lds_ring_state)
    if mxopt.enabled(kernel, 'AIHPBLAS-5999-compact-scales'):
        lds_ring_state['compact'] = [lds_ring_v+9, lds_ring_v+10, lds_ring_v+11, lds_ring_v+12]
        mxopt.aihpblas_5999_compact_scales.aihpblas_5999_compact_scales_mt128_panel(writer, lds_ring_module, lds_ring_state)
    # Import cycle: kernel writer -> mxopt hooks -> kernel writer.
    # Kernel imports the scheduler, which imports mxopt: retain this cycle boundary.
    from tensilelite.Components.Subtile.Kernel import initVgprTilesToZero
    lds_ring_clear = initVgprTilesToZero(writer, kernel, scheduler._emitter.dtileInfo)
    if mxopt.enabled(kernel, 'accumulator-zero-init'):
        lds_ring_clear = mxopt.accumulator_zero_init.accumulator_zero_init_mt128_clear(writer, kernel, lds_ring_clear)
    lds_ring_module.add(lds_ring_clear)
    for lds_ring_name,lds_ring_value in [('writeA',0),('writeB',lds_ring_state.get('activation_origin',98304)),('readA',0),('readB',lds_ring_state.get('activation_origin',98304))]:lds_ring_module.add(SMovB32(dst=sgpr(lds_ring_state[lds_ring_name]),src=lds_ring_value))
    if mxopt.enabled(kernel, 'scale-preload'):
        lds_ring_state['sb_panel_address'] = lds_ring_state['lr']['SB'][0]
        lds_ring_module.add(mxopt.scale_preload.scale_preload_mt128_panel(writer, lds_ring_state['sb_panel_address']))
        lds_ring_state['requests'].extend([('SB_panel',-1)]*6)
    elif mxopt.enabled(kernel, 'decoupled-weight-waits'):
        mxopt.decoupled_weight_waits.decoupled_weight_waits_mt128_allocate(writer, lds_ring_module, lds_ring_state)
    if mxopt.enabled(kernel, 'prefetch-lookahead'):
        mxopt.prefetch_lookahead.prefetch_lookahead_mt128_config(lds_ring_state)
    if mxopt.enabled(kernel, 'preshuffle-to-registers'):
        mxopt.preshuffle_to_registers.preshuffle_to_registers_mt128_allocate(writer, lds_ring_state)
    if mxopt.enabled(kernel, 'k-loop-unroll'):
        mxopt.k_loop_unroll.k_loop_unroll_mt128_seed_config(kernel, lds_ring_state)
    for lds_ring_tile in range(2):
        lds_ring_state['issue_tile'] = lds_ring_tile
        for lds_ring_group in lds_ring_mt128_native_gr(scheduler,writer,kernel,lds_ring_state):
            for lds_ring_inst in lds_ring_group:lds_ring_module.add(lds_ring_inst)
        lds_ring_mt128_refill_advance(writer,lds_ring_module,lds_ring_state)
    if mxopt.enabled(kernel, 'prefetch-lookahead'):
        mxopt.prefetch_lookahead.prefetch_lookahead_mt128_seed(writer, lds_ring_module, lds_ring_state)
    if mxopt.enabled(kernel, 'activation-lookahead'):
        mxopt.activation_lookahead.activation_lookahead_mt128_seed(scheduler,writer,kernel,lds_ring_module,lds_ring_state)
    if mxopt.enabled(kernel, 'k-loop-unroll'):
        mxopt.k_loop_unroll.k_loop_unroll_mt128_main(lds_ring_module, scheduler, writer, kernel, lds_ring_state)
    else:
        lds_ring_loop=Label(writer.labels.getNameInc('lds_ring_mt128_loop'), '')
        lds_ring_module.add(SMovB32(dst=sgpr(lds_ring_s+8),src=22))
        lds_ring_module.add(lds_ring_loop)
        lds_ring_module.add(lds_ring_mt128_body(scheduler,writer,kernel,lds_ring_state,True,12))
        lds_ring_module.add(SSubU32(dst=sgpr(lds_ring_s+8),src0=sgpr(lds_ring_s+8),src1=1))
        lds_ring_module.add(SCmpEQU32(src0=sgpr(lds_ring_s+8),src1=0))
        lds_ring_module.add(SCBranchSCC0(labelName=lds_ring_loop.getLabelName()))
    lds_ring_state['current_tile'] = 22
    lds_ring_module.add(lds_ring_mt128_body(scheduler,writer,kernel,lds_ring_state,False,12))
    if mxopt.enabled(kernel, 'k-loop-unroll'):
        lds_ring_module.add(SMovB32(dst=sgpr(lds_ring_state['readA']),src=23%3*32768))
        stage = lds_ring_state.get('activation_origin',98304)+23%lds_ring_state.get('activation_stages',4)*lds_ring_state.get('activation_stride',16384)
        lds_ring_module.add(SMovB32(dst=sgpr(lds_ring_state['readB']),src=stage))
    lds_ring_state['current_tile'] = 23
    lds_ring_module.add(SWaitCnt(vlcnt=0))
    lds_ring_module.add(SBarrier())
    lds_ring_module.add(lds_ring_mt128_native_lr(scheduler,writer,kernel,lds_ring_state))
    lds_ring_module.add(SWaitCnt(dscnt=0))
    if mxopt.enabled(kernel, 'AIHPBLAS-5999-compact-scales'):
        mxopt.aihpblas_5999_compact_scales.aihpblas_5999_compact_scales_mt128_extract(lds_ring_module, lds_ring_state)
    writer.sgprPool.checkIn(lds_ring_s);writer.vgprPool.checkIn(lds_ring_v)
    lds_ring_events=copy.deepcopy(scheduler._nll_per_unroll[0])
    for lds_ring_partition in lds_ring_events:
        for lds_ring_group in lds_ring_partition:
            for lds_ring_em in lds_ring_group:
                if lds_ring_em.opType!='mfma':lds_ring_em.instructions=[]
    if mxopt.enabled(kernel, 'preshuffle-to-registers'):
        mxopt.preshuffle_to_registers.preshuffle_to_registers_mt128_terminal(scheduler, lds_ring_state, lds_ring_events)
        writer.vgprPool.checkIn(lds_ring_state['weight_lease'])
    if mxopt.enabled(kernel, 'decoupled-weight-waits') and not mxopt.enabled(kernel, 'scale-preload'):
        writer.vgprPool.checkIn(lds_ring_state['sb_lease'])
    lds_ring_plsin=getattr(writer.states,'postLoopStoreInNll',False)
    lds_ring_exit=Label('SkipPostLoopStore' if lds_ring_plsin and writer._plsinCanBypassEndSummation(kernel) else 'SkipToEnd','')
    if mxopt.enabled(kernel, "whole-line-output-store"):
        mxopt.whole_line_output_store.whole_line_output_store_mt128_direct(
            writer, kernel, lds_ring_module, scheduler, lds_ring_state)
    writer._mxoptMt128RetiredTerminal = True
    lds_ring_module.add(scheduler._emitNllMaybeFused(writer,kernel,'lds_ring_mt128_terminal',lds_ring_events,fusedExitLabel=lds_ring_exit if lds_ring_plsin else None,unroll_iter=0))
    writer._mxoptMt128RetiredTerminal = False
    lds_ring_module.add(SBranch(labelName='label_SkipToEnd'))
    lds_ring_module.add(lds_ring_fallback)
    if mxopt.enabled(kernel, 'preshuffle-to-registers'):
        mxopt.preshuffle_to_registers.preshuffle_to_registers_mt128_release_scale_banks(writer, lds_ring_state)
    writer._mxoptMt128NativeOwner = previous_owner
    return lds_ring_module


def lds_ring_mt128_frontier(state, tensors):
    needed = {(tensor, state['current_tile']) for tensor in tensors}
    latest = max(index for index, request in enumerate(state['requests']) if request in needed)
    return len(state['requests'])-latest-1


def lds_ring_n512_gate(kernel):
    return (mxopt.variant(kernel, 'lds-ring') == 'n512'
        and mxopt.aihpblas_5998_preshuffle.aihpblas_5998_preshuffle_n512_gate(kernel)
        and mxopt.variant(kernel, 'preshuffle-to-registers') == 'n512')


def lds_ring_n512_static_weight_span(kernel):
    # The entry guard proves K/stride 5120 and full 64-row weight panels.
    # Max vaddr+tile advance+16 is exactly 64*5120, including the last panel.
    return (lds_ring_n512_gate(kernel) and mxopt.enabled(kernel,'early-weight-loads'))


def lds_ring_n512_issue(scheduler, writer, module, state, tile, tensors=("A","B","SA","SB")):
    """Native cooperative loads, each into its independently owned ring stage."""
    from tensilelite.Components.Subtile.LogicalScheduler import MFMATileRange
    groups = mxopt.preshuffle_to_registers.preshuffle_to_registers_n512_ring_issue(state, tile) if 'A' in tensors else []
    if mxopt.enabled(writer.states.kernel, 'early-weight-loads') and tile<2:groups=[]
    tags = {id(i): 'A' for g in groups for i in g if isinstance(i,BufferLoadB128)}
    channels = dict(B='B',SA='MXSA',SB='MXSB')
    for op in scheduler._make_gr_all_tensors(0,dict(A=MFMATileRange(0,2,0,1),B=MFMATileRange(0,2,0,3))):
        if op.tensor == 'A' or op.tensor not in tensors:continue
        if op.tensor == 'B' and mxopt.enabled(writer.states.kernel, 'wide-row-activation-copies'):
            wide = mxopt.wide_row_activation_copies.wide_row_activation_copies_n512_issue(writer,state,tile)
            tags.update({id(i): 'B' for g in wide for i in g if isinstance(i,BufferLoadB128)})
            groups.extend(wide)
            continue
        if mxopt.enabled(writer.states.kernel, 'scale-preload') and op.tensor in ('SA','SB'):continue
        channel = channels[op.tensor]
        original = writer.sgprs['LocalWriteBaseAddr'+channel]
        base = state['write_bases'][op.tensor]
        offset = tile%3*writer.ldsTotalSize
        if mxopt.enabled(writer.states.kernel, 'scale-preload'):
            offset = tile%state['stage_count']*12288-16384
        instructions = [SAddU32(dst=sgpr(base),src0=sgpr(original),src1=offset),
            RegSet('s','sgprLocalWriteBaseAddr'+channel,base)]
        copies = 0
        for instruction in scheduler._emitter.emit_gr(op):
            if isinstance(instruction,BufferLoadB128) and op.tensor=='B' and 'activation_second_address' in state:
                parameters=list(instruction.getParams())
                if copies==2 and not state.get('activation_second_initialized'):
                    instructions.append(VAddU32(dst=vgpr(state['activation_second_address']),src0=parameters[3],src1=parameters[1]))
                    state['activation_second_initialized']=True
                if copies>=2:
                    instruction=BufferLoadB128(dst=parameters[0],
                        vaddr=vgpr(state['activation_second_address']),saddr=parameters[2],soffset=0,
                        mubuf=MUBUFModifiers(offen=True,lds=True,offset12=128 if copies%2 else 0),
                        comment=instruction.comment)
                copies+=1
            instructions.append(instruction)
            if isinstance(instruction,BufferLoadB128):
                tags[id(instruction)] = op.tensor
                instructions.insert(-1,SNop(0,comment='n512 m0 to LDS DMA hazard'))
                groups.append(instructions);instructions=[]
        if instructions and groups:groups[-1].extend(instructions)
        groups[-1].append(RegSet('s','sgprLocalWriteBaseAddr'+channel,original))
    if not groups:groups=[[]]
    for logical,tensor in (('A','A'),('B','B'),('SA','MXSA'),('SB','MXSB')):
        if logical not in tensors:continue
        stride = 4096 if tensor=='A' else 256
        groups[-1].extend([SAddU32(dst=sgpr('Srd'+tensor),src0=sgpr('Srd'+tensor),src1=stride),
            SAddCU32(dst=sgpr('Srd'+tensor+'+1'),src0=sgpr('Srd'+tensor+'+1'),src1=0)])
        if tensor == 'A' and not lds_ring_n512_static_weight_span(writer.states.kernel):
            groups[-1].append(SSubU32(dst=sgpr('Srd'+tensor+'+2'),src0=sgpr('Srd'+tensor+'+2'),src1=stride))
    state['requests'].extend((tile,tags[id(i)]) for g in groups for i in g if isinstance(i,BufferLoadB128))
    return groups


def lds_ring_n512_reads(scheduler, writer, state, tile, half=0, scales=True):
    from tensilelite.Components.Subtile.LogicalScheduler import LRPlacement, MFMATileRange
    emitter = scheduler._emitter
    module = Module('n512 native ring operand reads')
    for tensor, extent in (('SA',1),('SB',3),('B',3)):
        if tensor in ('SA','SB') and not scales:continue
        if tensor == 'SA' and mxopt.enabled(writer.states.kernel,'AIHPBLAS-5999-compact-scales'):
            mxopt.aihpblas_5999_compact_scales.aihpblas_5999_compact_scales_n512_read(module,state,tile)
            continue
        if tensor == 'B' and 'native_lr_frames' in state:
            module.add(lds_ring_n512_fixed_activation_reads(scheduler,state,tile,half))
            continue
        if tensor == 'B' and mxopt.enabled(writer.states.kernel, 'wide-row-activation-copies'):
            module.add(mxopt.wide_row_activation_copies.wide_row_activation_copies_n512_reads(scheduler,writer,state,tile,half))
            continue
        info = emitter.tileInfoMap[tensor]
        saved = list(info.sharedVgprLROffset)
        registers = state['read_bases'][tensor]
        for source,destination in zip(saved,registers):
            if mxopt.enabled(writer.states.kernel, 'scale-preload') and tensor in ('SA','SB'):
                mxopt.scale_preload.scale_preload_n512_address(writer,module,state,tensor,source,destination,tile)
            else:
                offset = tile%state['stage_count']*12288-16384 if mxopt.enabled(writer.states.kernel, 'scale-preload') else tile%3*writer.ldsTotalSize
                module.add(VAddU32(dst=vgpr(destination),src0=offset,src1=vgpr(source)))
        info.sharedVgprLROffset[:] = registers
        try:
            for half in ((half,) if tensor=='B' else (0,)):
                placement = LRPlacement(tensor=tensor,mtIteration=0,
                    tiles=MFMATileRange(half,half+1,0,extent),subIterK_slot=half,partition=0)
                placement.vgpr_tile_map = copy.deepcopy(scheduler._partitions[0][half].mfma.vgpr_tile_maps[tensor])
                if mxopt.enabled(writer.states.kernel, 'scale-preload') and tensor in ('SA','SB'):
                    tiles = emitter.vgprTilesSA if tensor == 'SA' else emitter.vgprTilesSB
                    indexes = sorted(set(placement.vgpr_tile_map[0].values()))
                    for group,index in enumerate(indexes):
                        module.add(DSLoadB32(dst=vgpr(next(iter(tiles[index]))),src=vgpr(registers[0]),ds=DSModifiers(offset=group*5120+(tile*256 if state.get('fixed_scale_panels') else 0))))
                else:
                    for instruction in emitter.emit_lr(placement,0):module.add(instruction)
        finally:info.sharedVgprLROffset[:] = saved
    return module


def lds_ring_n512_scale_fix(scheduler, module, state, tile):
    from rocisa.instruction import VPermB32
    emitter = scheduler._emitter
    for tensor, tiles in (('SA',emitter.vgprTilesSA),('SB',emitter.vgprTilesSB)):
        if tensor=='SA' and mxopt.enabled(emitter.kernel,'AIHPBLAS-5999-compact-scales'):continue
        mapping = scheduler._partitions[0][0].mfma.vgpr_tile_maps[tensor][0]
        indexes = sorted(set(mapping.values()))
        for position,index in enumerate(indexes):
            source = indexes[min(position+1,len(indexes)-1)]
            current = next(iter(tiles[index]))
            adjacent = next(iter(tiles[source]))
            if tensor=='SA' and 'sa_shift' in state:
                mxopt.scale_preload.scale_preload_n512_select_weight_scale(module,state,current)
                continue
            module.add(VPermB32(dst=vgpr(current),src0=vgpr(adjacent),src1=vgpr(current),
                src2=vgpr(emitter.tileInfoMap[tensor].scalePermSelVgpr)))
    if not (emitter.kernel['PrefetchLocalRead'] and tile<19) and not mxopt.enabled(emitter.kernel,'AIHPBLAS-5999-compact-scales'):
        module.add(SNop(2,comment='n512 native scale selection to MFMA'))


def lds_ring_n512_emit(scheduler, writer, kernel):
    """Three-stage exact owner, retaining the untouched native fallback."""
    module = Module('n512 three-stage activation and scale ring')
    fallback = Label(writer.labels.getNameInc('MxoptN512Native'), '')
    for register,value in (('SizeI',1152),('SizeJ',512),('SizeL',5120),('LoopCounterL',20)):
        module.add(SCmpEQU32(src0=sgpr(register),src1=value))
        module.add(SCBranchSCC0(labelName=fallback.getLabelName()))
    if mxopt.enabled(kernel, 'early-weight-loads'):
        module.add(SCmpEQU32(src0=sgpr('MxoptN512Early'),src1=1))
        module.add(SCBranchSCC0(labelName=fallback.getLabelName()))
    if mxopt.enabled(kernel, 'direct-epilogue-entry'):
        mxopt.direct_epilogue_entry.direct_epilogue_entry_n512_guard(writer,module,fallback)
    for atom in getattr(writer,'_deferredPreloopLraModules',[]) or []:module.add(atom)
    scalar = writer.sgprPool.checkOut(3,tag='n512 ring write bases',preventOverflow=False)
    fixed_activation = lds_ring_n512_cached_activation_copy_addresses(kernel)
    vector = writer.vgprPool.checkOut(7 if fixed_activation else 6,tag='n512 ring addresses',preventOverflow=False)
    state = dict(write_bases=dict(B=scalar,SA=scalar+1,SB=scalar+2),
        read_bases=dict(B=[vector,vector+1],SA=[vector+2],SB=[vector+3]),
        weight_address=[vector+4,vector+5],requests=[],kernel=kernel)
    if fixed_activation:state['activation_second_address']=vector+6
    config = dict(activation_stages=3,activation_distance=3 if kernel['PrefetchLocalRead'] else 2,weight_banks=3,weight_distance=2)
    if mxopt.enabled(kernel,'activation-lookahead'):
        mxopt.activation_lookahead.activation_lookahead_n512_config(kernel, config)
    if mxopt.enabled(kernel,'prefetch-lookahead'):
        mxopt.prefetch_lookahead.prefetch_lookahead_n512_config(kernel, config)
    state.update(stage_count=config['activation_stages'],weight_count=config['weight_banks'])
    mxopt.preshuffle_to_registers.preshuffle_to_registers_n512_ring_allocate(writer,module,state)
    if kernel['PrefetchLocalRead']:
        lds_ring_n512_allocate_operand_banks(scheduler,writer,state)
    if mxopt.enabled(kernel,'AIHPBLAS-5999-compact-scales'):
        mxopt.aihpblas_5999_compact_scales.aihpblas_5999_compact_scales_n512_allocate(writer,module,state)
    if mxopt.enabled(kernel, 'wide-row-activation-copies'):
        mxopt.wide_row_activation_copies.wide_row_activation_copies_n512_allocate(writer,module,state)
    from tensilelite.Components.Subtile.Kernel import initVgprTilesToZero
    module.add(initVgprTilesToZero(writer,kernel,scheduler._emitter.dtileInfo))
    module.add(SMovB32(dst=sgpr('SrdA+2'),src=64*5120))
    if mxopt.enabled(kernel, 'scale-preload'):
        mxopt.scale_preload.scale_preload_n512_panels(writer,module,state)
    if lds_ring_n512_fixed_activation_addresses(kernel):
        lds_ring_n512_allocate_activation_frames(writer,module,state)
    separate = mxopt.enabled(kernel, 'activation-lookahead')
    whole_stage = separate or mxopt.enabled(kernel,'coalesced-lds-reuse')
    for tile in range(config['weight_distance']):
        for group in lds_ring_n512_issue(scheduler,writer,module,state,tile,('A',)):
            for instruction in group:module.add(instruction)
    # Keep the initial PGR publication before later three-stage seeds.
    # Activation lookahead owns issuing future stages before this frontier.
    publish_first_stage = kernel['PrefetchLocalRead'] and not mxopt.enabled(kernel,'activation-lookahead')
    for tile in range(11 if separate and mxopt.enabled(kernel,'grouped-activation-prefetch') else config['activation_distance']):
        for group in lds_ring_n512_issue(scheduler,writer,module,state,tile,('B',) if separate else ('B','SA','SB')):
            for instruction in group:module.add(instruction)
        if publish_first_stage and tile==0:
            lds_ring_n512_operand_bank(scheduler,state,0)
            lds_ring_n512_publish_operands(module,state,0)
            module.add(lds_ring_n512_reads(scheduler,writer,state,0))
            if whole_stage:module.add(lds_ring_n512_reads(scheduler,writer,state,0,half=1,scales=False))
    if kernel['PrefetchLocalRead'] and not publish_first_stage:
        lds_ring_n512_operand_bank(scheduler,state,0)
        lds_ring_n512_publish_operands(module,state,0)
        module.add(lds_ring_n512_reads(scheduler,writer,state,0))
        if whole_stage:module.add(lds_ring_n512_reads(scheduler,writer,state,0,half=1,scales=False))
    reuse_private = (mxopt.enabled(kernel,'ring-barrier-removal')
        and mxopt.ring_barrier_removal.ring_barrier_removal_n512_reuse_is_private(kernel))
    for tile in range(20):
        front_weights = mxopt.enabled(kernel,'copy-issue-order') and mxopt.copy_issue_order.copy_issue_order_n512_front_weights(kernel,separate)
        if kernel['PrefetchLocalRead']:
            lds_ring_n512_operand_bank(scheduler,state,tile)
            if whole_stage:
                lds_ring_n512_publish_operands(module,state,min(tile+1,19),local_reads=True)
            else:module.add(SWaitCnt(dscnt=0,comment='n512 current prefetched operands ready'))
        else:
            lds_ring_n512_publish_operands(module,state,tile)
            module.add(lds_ring_n512_reads(scheduler,writer,state,tile))
            module.add(SWaitCnt(dscnt=0))
        lds_ring_n512_scale_fix(scheduler,module,state,tile)
        if mxopt.enabled(kernel,'AIHPBLAS-5999-compact-scales'):
            mxopt.aihpblas_5999_compact_scales.aihpblas_5999_compact_scales_n512_extract(module,state,tile)
        if front_weights and tile+config['weight_distance']<20:
            for group in lds_ring_n512_issue(scheduler,writer,module,state,tile+config['weight_distance'],('A',)):
                for request in group:module.add(request)
        if not whole_stage and tile<18:
            for group in lds_ring_n512_issue(scheduler,writer,module,state,tile+2,('A',)):
                for request in group:module.add(request)
        next_reads=Module('n512 next activation low-half reads after first high MFMA')
        read_module=module if whole_stage else next_reads
        if kernel['PrefetchLocalRead'] and tile<19:
            if not whole_stage:lds_ring_n512_publish_operands(read_module,state,tile+1)
            lds_ring_n512_operand_bank(scheduler,state,tile+1)
            read_module.add(lds_ring_n512_reads(scheduler,writer,state,tile+1))
            if whole_stage:read_module.add(lds_ring_n512_reads(scheduler,writer,state,tile+1,half=1,scales=False))
            lds_ring_n512_operand_bank(scheduler,state,tile)
        weights = [i for i,request in enumerate(state['requests']) if request==(tile,'A')]
        if weights:module.add(SWaitCnt(vlcnt=len(state['requests'])-weights[-1]-1))
        if separate:
            groups = lds_ring_n512_issue(scheduler,writer,module,state,tile+config['weight_distance'],('A',)) if not front_weights and tile+config['weight_distance']<20 else []
            future_tiles = mxopt.grouped_activation_prefetch.grouped_activation_prefetch_n512_refills(kernel,tile,config['activation_distance']) if mxopt.enabled(kernel,'grouped-activation-prefetch') else ([tile+config['activation_distance']] if tile+config['activation_distance']<20 else [])
            for future in future_tiles:
                groups += lds_ring_n512_issue(scheduler,writer,module,state,future,('B',))
        else:
            groups = lds_ring_n512_issue(scheduler,writer,module,state,tile+2,('A',)) if whole_stage and tile<18 else []
            if tile+config['activation_distance']<20:
                groups += lds_ring_n512_issue(scheduler,writer,module,state,tile+config['activation_distance'],('B','SA','SB'))
        cohort_slots = mxopt.grouped_activation_prefetch.grouped_activation_prefetch_n512_cohort_slots(kernel,future_tiles,groups) if separate and mxopt.enabled(kernel,'grouped-activation-prefetch') else None
        half_refill = kernel['PrefetchLocalRead'] and not whole_stage and bool(groups)
        if half_refill:groups = lds_ring_n512_half_refill_groups(kernel, groups, reuse_private)
        weight_groups = 4 if whole_stage and not front_weights and tile+config['weight_distance']<20 else 0
        mfmas = mxopt.preshuffle_to_registers.preshuffle_to_registers_n512_ring_mfmas(scheduler,state,tile)
        for index,instruction in enumerate(mfmas[0]+mfmas[1]):
            if index == 3:
                if (whole_stage or not kernel['PrefetchLocalRead']) and not reuse_private:
                    module.add(SBarrier(comment='n512 low-half read reuse frontier'))
                if not kernel['PrefetchLocalRead']:
                    module.add(lds_ring_n512_reads(scheduler,writer,state,tile,half=1,scales=False))
                if not kernel["PrefetchLocalRead"]:module.add(SWaitCnt(dscnt=0))
                if (whole_stage or not kernel['PrefetchLocalRead']) and not (mxopt.enabled(kernel,'coalesced-lds-reuse') and mxopt.coalesced_lds_reuse.coalesced_lds_reuse_n512_whole_stage(kernel)):
                    module.add(SBarrier(comment='n512 high-half publication frontier'))
            # Preserve request cohort order while distributing over six MFMA slots.
            count = (len(groups)+5-index)//(6-index) if index>=3 else 0
            if not whole_stage and index==0:
                module.add(instruction)
                if kernel['PrefetchLocalRead']:
                    module.add(SBarrier(comment='n512 high-half publication frontier'))
                    reads = lds_ring_n512_reads(scheduler,writer,state,tile,half=1,scales=False)
                    count_reads = 0
                    for read in reads.items():
                        module.add(read)
                        if isinstance(read,DSLoadB128):
                            count_reads += 1
                            if count_reads==4 and not reuse_private:
                                module.add(SBarrier(comment='n512 low-half read reuse frontier'))
            if not whole_stage and index==3:
                module.add(SWaitCnt(dscnt=0,comment='n512 current high-half operand reads ready'))
                module.add(instruction)
                module.add(next_reads)
            if cohort_slots:
                count=cohort_slots[index]
            elif half_refill:
                count = len(groups)//2 if index==1 else len(groups) if index==4 else 0
            elif whole_stage and index<3:
                count=(weight_groups+2-index)//(3-index)
                weight_groups-=count
            if whole_stage:module.add(instruction)
            for _ in range(count):
                for request in groups.pop(0):module.add(request)
            if not whole_stage and index not in (0,3):module.add(instruction)
        assert not groups
        if not half_refill and not reuse_private:
            module.add(SBarrier(comment='n512 high-half read reuse frontier'))
    module.add(SWaitCnt(vlcnt=0,dscnt=0,comment='n512 retire ring before generic store scratch'))
    if not mxopt.enabled(kernel, 'custom-store-epilogue'):
        module.add(SMovB32(dst=sgpr('LoopCounterL'),src=0))
        module.add(SMovB32(dst=sgpr('GSUSumIdx'),src=0))
        for name in ('GSULog2BpeC','GSULog2BpeD'):
            module.add(SMovB32(dst=sgpr(name),src=1))
    native_store = kernel.get('PostLoopStoreInNll') and not mxopt.enabled(kernel, 'custom-store-epilogue')
    if not native_store:
        module.add(SBranch(labelName=writer._mxoptN512DirectStore.getLabelName() if mxopt.enabled(kernel, 'direct-epilogue-entry') else 'label_SkipToEnd'))
    writer.vgprPool.checkIn(state['weight_lease'])
    if kernel['PrefetchLocalRead']:
        for tensor,banks in state['operand_banks'].items():setattr(scheduler._emitter,'vgprTiles'+tensor,banks[0])
        writer.vgprPool.checkIn(state['operand_lease'])
    if mxopt.enabled(kernel,'AIHPBLAS-5999-compact-scales'):
        writer.vgprPool.checkIn(state['compact_lease'])
    if mxopt.enabled(kernel, 'wide-row-activation-copies'):
        writer.vgprPool.checkIn(state['wide_lease'])
        writer.sgprPool.checkIn(state['wide_wave'])
    writer.vgprPool.checkIn(vector)
    writer.sgprPool.checkIn(scalar)
    if native_store:
        module.add(SCmpEQU32(src0=sgpr('PostLoopFusedStore'),src1=1))
        module.add(SCBranchSCC0(labelName='label_SkipToEnd'))
        if 'SrdD' in writer.sgprs:
            module.add(RegSet('s','sgprSrdD',writer.sgprs['SrdD']))
            module.add(writer.buildSubtileStoreInitModule(kernel,skipUndefine=True,channels=['D'],
                labelSuffix=writer.labels.getNameInc('N512FusedSrd'),noMultipleBuffer=True))
        store = writer.buildSubtileFusedStore(kernel,writer.tPA,writer.tPB)
        for kind, payload in writer.states.subtileHoistedStoreInit or []:
            for instruction in payload if isinstance(payload,list) else [payload]:
                module.add(instruction)
        writer.states.subtileHoistedStoreInit = None
        module.add(store)
        module.add(SEndpgm())
    module.add(fallback)
    return module


def lds_ring_n512_allocate_operand_banks(scheduler, writer, state):
    # Preserve native PLR across K tiles with disjoint current/future operands.
    from tensilelite.Components.Subtile.Kernel import RegisterTileInfo
    emitter=scheduler._emitter
    originals={tensor:getattr(emitter,'vgprTiles'+tensor) for tensor in ('B','SA','SB')}
    count=sum(len(list(tile)) for tiles in originals.values() for tile in tiles)
    base=writer.vgprPool.checkOutAligned(count,4,tag='n512 native PLR operand banks',preventOverflow=False)
    state['operand_lease']=base;state['operand_banks']={}
    for tensor,tiles in originals.items():
        copies=[]
        for tile in tiles:
            copy=RegisterTileInfo(writer.vgprPool)
            for _ in tile:copy.append(base);base+=1
            copies.append(copy)
        state['operand_banks'][tensor]=[tiles,copies]


def lds_ring_n512_operand_bank(scheduler, state, tile):
    for tensor,banks in state['operand_banks'].items():setattr(scheduler._emitter,'vgprTiles'+tensor,banks[tile%2])


def lds_ring_n512_publish_operands(module, state, tile, local_reads=False):
    latest=max(i for i,request in enumerate(state['requests']) if request[0]==tile and request[1]!='A')
    module.add(SWaitCnt(vlcnt=len(state['requests'])-latest-1,dscnt=0 if local_reads else -1))
    if not (mxopt.enabled(state['kernel'],'coalesced-lds-reuse')
            and mxopt.coalesced_lds_reuse.coalesced_lds_reuse_n512_publish_once(state['kernel'],state,tile)):
        module.add(SBarrier(comment='n512 current ring stage published'))


def lds_ring_n32_gate(kernel):
    return (mxopt.variant(kernel, "lds-ring") == "n32"
        and mxopt.last_arrival_splitk.last_arrival_splitk_n32_gate(kernel))


def lds_ring_splitk128_gate(kernel):
    if lds_ring_n32_gate(kernel):
        return True
    return (mxopt.variant(kernel, "lds-ring") == "splitk128"
        and mxopt.last_arrival_splitk.last_arrival_splitk_gate(kernel))


def lds_ring_splitk128_gr(scheduler, writer, kernel, state):
    """Reuse native source maps and load atoms with a packed three-stage origin."""
    from tensilelite.Components.Subtile.LogicalScheduler import MFMATileRange
    channels = {"A":"A", "B":"B", "SA":"MXSA", "SB":"MXSB"}
    tiles = {tc:MFMATileRange(0,2,0,2) for tc in ("A","B")}
    groups, group, seen = [], [], set()
    for op in scheduler._make_gr_all_tensors(0, tiles):
        tc = channels[op.tensor]
        if op.tensor in ("SA", "SB") and state.get("scale_preload"):
            continue
        if op.tensor in ("SA", "SB") and mxopt.enabled(kernel, "per-tile-scale-distribution"):
            if "distributed" not in seen:
                seen.add("distributed")
                groups.append(mxopt.per_tile_scale_distribution.per_tile_scale_distribution_gr(writer, state))
            continue
        if tc == "A" and mxopt.enabled(kernel,"AIHPBLAS-5998-preshuffle"):
            if state.get("early_weight") or (state.get("weight_banks") and mxopt.preshuffle_to_registers.preshuffle_to_registers_n32_refill_seeded(state)):
                continue
            if tc not in seen:
                seen.add(tc)
                group.append(SAddU32(dst=sgpr(state["base"]["A"]),src0=sgpr("LocalWriteBaseAddrA"),src1=sgpr(state["write"])))
                atoms = (mxopt.preshuffle_to_registers.preshuffle_to_registers_n32_gr(scheduler,state)
                    if state.get("weight_banks") else mxopt.aihpblas_5998_preshuffle.aihpblas_5998_preshuffle_splitk128_gr(scheduler, state))
                atoms[0][:0] = group
                group = []
                groups.extend(atoms)
            continue
        if tc not in seen:
            seen.add(tc)
            reg = state["base"][tc]
            group.append(SAddU32(dst=sgpr(reg), src0=sgpr("LocalWriteBaseAddr"+tc), src1=sgpr(state["write"])))
            if tc == "MXSB" and not state.get("n32"):
                group.append(SSubU32(dst=sgpr(reg),src0=sgpr(reg),src1=3584))
            group.append(RegSet("s", "sgprLocalWriteBaseAddr"+tc, reg))
        scale = op.tensor in ("SA", "SB") and not state.get("n32")
        if scale:
            group.append(SCmpEQU32(src0=sgpr(state["wave"]),src1=0))
            group.append(SCSelectB64(dst=EXEC(),src0="0xffffffff",src1=0))
        for inst in scheduler._emitter.emit_gr(op):
            group.append(inst)
            if isinstance(inst, BufferLoadB128):
                if scale:
                    group.append(SMovB64(dst=EXEC(),src=-1))
                groups.append(group)
                group = []
    for tc in channels.values():
        group.append(RegSet("s", "sgprLocalWriteBaseAddr"+tc, writer.sgprs["LocalWriteBaseAddr"+tc]))
    if group:
        groups[-1].extend(group)
    return groups


def lds_ring_splitk128_runtime_addresses(module, scheduler, state, successor=False):
    """Retain the generic ring's current and next PLR address calculations."""
    current = [v for tensor in ("A","B","SA","SB") for v in state["lr"][tensor]]
    if successor:
        module.add(VMovB32(dst=vgpr(state["wrap_constant"]),src=2*state.get("stage_bytes",33792)))
        module.add(VCmpEQU32(dst=VCC(),src0=sgpr(state["read"]),src1=vgpr(state["wrap_constant"])))
        for source, target in zip(current, state["next_lr"]):
            module.add(VAddU32(dst=vgpr(target),src0=state.get("stage_bytes",33792),src1=vgpr(source)))
            module.add(VAddU32(dst=vgpr(state["wrap"]),src0=-3*state.get("stage_bytes",33792),src1=vgpr(target)))
            module.add(VCndMaskB32(dst=vgpr(target),src0=vgpr(target),src1=vgpr(state["wrap"]),src2=VCC()))
    else:
        for tensor in ("A","B","SA","SB"):
            saved = scheduler._emitter.tileInfoMap[tensor].sharedVgprLROffset
            for source,target in zip(saved,state["lr"][tensor]):
                module.add(VAddU32(dst=vgpr(target),src0=sgpr(state["read"]),src1=vgpr(source)))
                if tensor == "SB" and not state.get("n32"):
                    module.add(VAddU32(dst=vgpr(target),src0=-3584,src1=vgpr(target)))


def lds_ring_splitk128_runtime_scales(module, scheduler, state):
    for tensor,index in (("SA",0),("SB",1)):
        tiles = scheduler._emitter.vgprTilesSA if tensor == "SA" else scheduler._emitter.vgprTilesSB
        module.add(VMovB32(dst=vgpr(list(tiles[0])[0]),src=vgpr(state["scale_plr"]+index)))
    module.add(SNop(1))


def lds_ring_splitk128_lr(scheduler, state, half, scales=False):
    module = Module("lds-ring split-K local reads")
    for tensor in (("SA","SB") if scales else ("A","B")):
        if tensor == "A" and state.get("weight_banks"):
            continue
        ti = scheduler._emitter.tileInfoMap[tensor]
        saved = list(ti.sharedVgprLROffset)
        fixed = "fixed_lr" in state and (not scales or state.get("scale_preload"))
        offsets = (mxopt.k_loop_unroll.k_loop_unroll_splitk128_addresses(state, tensor)
            if fixed else state["lr"][tensor])
        if state.get("runtime_plr"):
            index = {"A":0,"B":2,"SA":4,"SB":5}[tensor]
            offsets = state["next_lr"][index:index+len(saved)] if state.get("next_reads") else state["lr"][tensor]
            if scales:
                module.add(DSLoadB32(dst=vgpr(state["scale_plr"]+(tensor == "SB")),src=vgpr(offsets[0]),ds=DSModifiers(offset=0)))
                continue
        for source, target in ([] if fixed or state.get("runtime_plr") else zip(saved, offsets)):
            if scales and state.get("scale_preload"):
                mxopt.scale_preload.scale_preload_splitk128_read(module, state, tensor, target)
                continue
            module.add(VAddU32(dst=vgpr(target),src0=(state["read_tile"]%3*state.get("stage_bytes",33792) if "fixed_lr" in state else sgpr(state["read"])),src1=vgpr(source)))
            if tensor == "SB" and not state.get("n32"):
                module.add(VAddU32(dst=vgpr(target),src0=-3584,src1=vgpr(target)))
        if scales and "fixed_lr" in state:
            mxopt.k_loop_unroll.k_loop_unroll_splitk128_scale_read(module, state, tensor, offsets[0])
            continue
        ti.sharedVgprLROffset[:] = offsets
        try:
            placement = LRPlacement(tensor=tensor,mtIteration=0,
                tiles=MFMATileRange(0 if scales else half,1 if scales else half+1,0,2),
                subIterK_slot=0 if scales else half,partition=0)
            placement.vgpr_tile_map = copy.deepcopy(scheduler._partitions[0][0 if scales else half].mfma.vgpr_tile_maps[tensor])
            if fixed and scales:
                ti._mxoptFixedLdsReadOffset = state["read_tile"]*256
            for inst in scheduler._emitter.emit_lr(placement,0):
                module.add(inst)
        finally:
            ti._mxoptFixedLdsReadOffset = 0
            ti.sharedVgprLROffset[:] = saved
    return module


def lds_ring_splitk128_advance(module, reg, stage_bytes=33792):
    module.add(SAddU32(dst=sgpr(reg),src0=sgpr(reg),src1=stage_bytes))
    module.add(SCmpEQU32(src0=sgpr(reg),src1=3*stage_bytes))
    module.add(SCSelectB32(dst=sgpr(reg),src0=0,src1=sgpr(reg)))


def lds_ring_splitk128_advance_sources(module, kernel):
    tensors = (mxopt.scale_preload.scale_preload_splitk128_source_tensors()
        if mxopt.enabled(kernel,"scale-preload") else ("A","B","MXSA","MXSB"))
    for tc in tensors:
        step = 4096 if tc == "A" and mxopt.enabled(kernel,"AIHPBLAS-5998-preshuffle") else 256
        module.add(SAddU32(dst=sgpr("Srd"+tc),src0=sgpr("Srd"+tc),src1=step))
        module.add(SAddCU32(dst=sgpr("Srd"+tc+"+1"),src0=sgpr("Srd"+tc+"+1"),src1=0))


def lds_ring_splitk128_frontier(writer, module, state, distance):
    if state.get("n32"):
        module.add(SWaitCnt(vlcnt=(16 if state.get("scale_preload") else 18)*distance+state.get("frontier_bias",0)))
        # A single wave observes its completed LDS DMA without a workgroup barrier.
        return
    if distance == 0:
        module.add(SWaitCnt(vlcnt=0))
        module.add(SBarrier(comment="three-stage split-K cross-wave publication"))
        return
    if state.get("scale_preload"):
        module.add(SWaitCnt(vlcnt=8*distance+state.get("frontier_bias",0)))
        module.add(SBarrier())
        return
    if state.get("distributed"):
        mxopt.per_tile_scale_distribution.per_tile_scale_distribution_frontier(module, distance, state.get("frontier_bias", 0))
        return
    # Match the hand ring's whole-stage frontier. Wave-zero scale publication
    # completes at the following workgroup barrier before shared scale reads.
    module.add(SWaitCnt(vlcnt=10*distance))
    module.add(SBarrier(comment="three-stage split-K cross-wave publication"))


def lds_ring_splitk128_body(scheduler, writer, kernel, state, refill, successor, distance):
    module = Module("lds-ring split-K PLR body")
    if state.get("runtime_plr"):
        lds_ring_splitk128_frontier(writer,module,state,distance-1)
        module.add(SWaitCnt(dscnt=0))
        lds_ring_splitk128_runtime_addresses(module,scheduler,state)
    elif "fixed_lr" not in state:
        module.add(lds_ring_splitk128_lr(scheduler, state, 0, scales=True))
    module.add(SWaitCnt(dscnt=0))
    if state.get("runtime_plr"):
        lds_ring_splitk128_runtime_scales(module,scheduler,state)
    if "fixed_lr" in state:
        mxopt.k_loop_unroll.k_loop_unroll_splitk128_scale_use(module, scheduler, state)
    groups = lds_ring_splitk128_gr(scheduler,writer,kernel,state) if refill else []
    mfs = (mxopt.preshuffle_to_registers.preshuffle_to_registers_n32_mfmas(scheduler,state)
        if state.get("weight_banks") else lds_ring_mt128_native_mfmas(scheduler))
    runtime_groups = (3,2,3,2) if not state.get("n32") and state.get("runtime_plr") and len(groups) == 10 else None
    spread = (not state.get("n32") and mxopt.enabled(kernel, "k-loop-unroll")
        and mxopt.k_loop_unroll.k_loop_unroll_splitk128_spread(state, groups))
    for half in (0,1):
        if half:
            if refill and not spread and not state.get("n32"):
                lds_ring_splitk128_advance_sources(module, kernel)
                if "fixed_lr" not in state:
                    lds_ring_splitk128_advance(module,state["write"],state.get("stage_bytes",33792))
            module.add(SWaitCnt(dscnt=0))
        for i, mfma in enumerate(mfs[half]):
            module.add(mfma)
            if half == 0 and i == 0 and not spread:
                module.add(lds_ring_splitk128_lr(scheduler,state,1))
            if half == 0:
                count = (4 if i < 2 else 0) if spread else runtime_groups[i] if runtime_groups else (len(groups)+3-i)//(4-i)
                for _ in range(count):
                    module.addItems(groups.pop(0))
                if spread and i < 2:
                    mxopt.k_loop_unroll.k_loop_unroll_splitk128_advance_spread(module, "A" if i == 0 else "B")
                if spread and i == 0:
                    module.add(lds_ring_splitk128_lr(scheduler,state,1))
            if half == 1 and i == 0 and successor:
                if "fixed_lr" in state:
                    state["read_tile"] += 1
                elif not state.get("runtime_plr"):
                    lds_ring_splitk128_advance(module,state["read"],state.get("stage_bytes",33792))
                lds_ring_splitk128_frontier(writer,module,state,
                    0 if state.get("runtime_plr") else distance-1 if refill else distance-2)
                if state.get("runtime_plr"):
                    lds_ring_splitk128_runtime_addresses(module,scheduler,state,successor=True)
                    state["next_reads"] = True
                module.add(lds_ring_splitk128_lr(scheduler,state,0))
                if "fixed_lr" in state or state.get("runtime_plr"):
                    module.add(lds_ring_splitk128_lr(scheduler,state,0,scales=True))
                state["next_reads"] = False
    assert not groups
    if state.get("runtime_plr"):
        lds_ring_splitk128_advance(module,state["read"],state.get("stage_bytes",33792))
    if refill and state.get("n32"):
        lds_ring_splitk128_advance_sources(module, kernel)
        if "fixed_lr" not in state:
            lds_ring_splitk128_advance(module,state["write"],state.get("stage_bytes",33792))
    if not state.get("n32") or not successor:
        module.add(SNop(7)); module.add(SNop(7))
    return module


def lds_ring_splitk128_emit(scheduler, writer, kernel):
    # Kernel imports the scheduler, which imports mxopt: retain this cycle boundary.
    from tensilelite.Components.Subtile.Kernel import initVgprTilesToZero
    module = Module("lds-ring split-K native owner")
    if mxopt.enabled(kernel, "early-partial-store"):
        mxopt.early_partial_store.early_partial_store_initialize(writer, module)
    fallback = Label(writer.labels.getNameInc("MxoptSplitKRingGeneric"), "")
    iterations = 20//(5 if mxopt.enabled(kernel, "five-way-split-k") else 4)
    n32 = lds_ring_n32_gate(kernel)
    if n32 and hasattr(writer,"_mxoptN32EntryConstants") and writer.isPersistentConstantsToVgprEnabled(kernel):
        for name, source in writer._mxoptN32EntryConstantSources.items():
            writer._mxoptN32EntryConstants.add(VMovB32(dst=vgpr(writer.states.persistentConstVgprs[name]),src=sgpr(source)))
        writer._mxoptN32EntrySlot.add(VMovB32(dst=vgpr(writer.states.persistentConstVgprs["PersistentWorkGroupIndex"]),src=sgpr(writer._mxoptN32EntrySlotSource)))
    descriptor_m = kernel["MxDescriptorM"] if n32 else 1152
    tiles = descriptor_m//32 if n32 else 36
    for name, value in [("SizeI",descriptor_m), ("SizeJ",32 if n32 else 128), ("SizeL",5120), ("LoopCounterL",iterations), ("skGrid",mxopt.common.common_n32_splitk_grid(kernel) if n32 else 4*tiles), ("skTiles",tiles)]:
        if n32 and name in ("skGrid","skTiles") and writer.isPersistentConstantsToVgprEnabled(kernel):
            with writer.allocTmpSgpr(1,tag="n32 cached ring geometry") as lease:
                module.add(VReadfirstlaneB32(dst=sgpr(lease.idx),src=vgpr(writer.states.persistentConstVgprs[name])))
                module.add(SCmpEQU32(src0=sgpr(lease.idx),src1=value))
        elif not n32 and mxopt.enabled(kernel, "prologue-trim"):
            module.add(mxopt.prologue_trim.prologue_trim_splitk128_compare(kernel, sgpr(name), value))
        else:
            module.add(SCmpEQU32(src0=sgpr(name),src1=value))
        module.add(SCBranchSCC0(labelName=fallback.getLabelName()))
    if mxopt.enabled(kernel,"specialized-prologue") and mxopt.specialized_prologue.specialized_prologue_splitk128_gate(kernel):
        # A rejected entry takes the stock loop; the closed entry skips repeated guards.
        module.add(SBranch(labelName=fallback.getLabelName()))
        module.add(writer._mxoptSplitKEntryReady)
    if not mxopt.enabled(kernel, "prologue-trim"):
        for atom in getattr(writer,"_deferredPreloopLraModules",[]) or []:
            module.add(atom)
    distributed = mxopt.enabled(kernel, "per-tile-scale-distribution")
    s = writer.sgprPool.checkOutAligned(12 if distributed else 9 if mxopt.enabled(kernel,"AIHPBLAS-5998-preshuffle") else 8,
        4 if distributed else 1,tag="mxopt split-K stages",preventOverflow=False)
    runtime_plr = not mxopt.enabled(kernel,"k-loop-unroll")
    v = writer.vgprPool.checkOut(16 if runtime_plr else 6,tag="mxopt split-K LDS addresses",preventOverflow=False)
    state = dict(write=s, read=s+1, count=s+2, wave=s+7,
        base=dict(A=s+3,B=s+4,MXSA=s+5,MXSB=s+6),
        lr=dict(A=[v,v+1],B=[v+2,v+3],SA=[v+4],SB=[v+5]))
    state.update(n32=n32, stage_bytes=(8192 if mxopt.variant(kernel,"five-way-split-k") == "n32" else 18432) if n32 else 33792)
    state["runtime_plr"] = runtime_plr
    if runtime_plr:
        state.update(next_lr=list(range(v+6,v+12)),wrap=v+12,wrap_constant=v+13,scale_plr=v+14)
    if mxopt.preshuffle_to_registers.preshuffle_to_registers_n32_gate(kernel):
        mxopt.preshuffle_to_registers.preshuffle_to_registers_n32_allocate(writer,state)
    state["distributed"] = distributed
    if distributed:
        state["wave"] = s+10
    module.add(initVgprTilesToZero(writer,kernel,scheduler._emitter.dtileInfo))
    if not (mxopt.enabled(kernel, "prologue-trim") and mxopt.prologue_trim.prologue_trim_splitk128_reuse_wave(writer, kernel)):
        module.add(VReadfirstlaneB32(dst=sgpr(state["wave"]),src=vgpr("Serial")))
        module.add(SLShiftRightB32(dst=sgpr(state["wave"]),src=sgpr(state["wave"]),shiftHex=6))
    if mxopt.enabled(kernel,"AIHPBLAS-5998-preshuffle"):
        state["shuffle_stride"] = s+11 if distributed else s+8
        mxopt.aihpblas_5998_preshuffle.aihpblas_5998_preshuffle_splitk128_global(module, scheduler, state)
    if n32 or not (mxopt.enabled(kernel, "prologue-trim") and mxopt.prologue_trim.prologue_trim_splitk128_skip_stage_initialization(kernel)):
        module.add(SMovB32(dst=sgpr(state["write"]),src=0))
        module.add(SMovB32(dst=sgpr(state["read"]),src=0))
    distance = 3 if n32 else 1
    if mxopt.variant(kernel,"prefetch-lookahead") == "splitk128":
        distance = mxopt.prefetch_lookahead.prefetch_lookahead_splitk128_distance()
    if mxopt.variant(kernel,"epilogue-trim") == "splitk128":
        module.add(mxopt.epilogue_trim.epilogue_trim_splitk128_output_address(writer))
    state["iterations"] = iterations
    state["scale_preload"] = mxopt.variant(kernel,"scale-preload") in {"splitk128", "n32"}
    if state["scale_preload"]:
        module.addItems(mxopt.scale_preload.scale_preload_splitk128_panel(writer, state))
    if mxopt.variant(kernel,"five-way-split-k") == "n32":
        mxopt.five_way_split_k.five_way_split_k_n32_compact(module,scheduler,writer)
    if not n32 and mxopt.enabled(kernel,"prologue-trim"):
        mxopt.prologue_trim.prologue_trim_splitk128_complete_scale_srd(writer,state)
    if not n32 and mxopt.enabled(kernel,"data-flag-split-exchange") and mxopt.data_flag_split_exchange.data_flag_split_exchange_hoist_applies(kernel):
        module.add(mxopt.data_flag_split_exchange.data_flag_split_exchange_early_resources(writer,kernel,state))
    seed_distance = 3 if mxopt.enabled(kernel, "entry-fill") else distance
    for tile in range(seed_distance):
        state["issue_bank"] = tile%4
        if mxopt.enabled(kernel,"k-loop-unroll"):
            mxopt.k_loop_unroll.k_loop_unroll_splitk128_write_origin(module, state, tile)
        state["early_weight"] = (mxopt.enabled(kernel,"kernarg-preload-loads") and tile < 2
            or mxopt.enabled(kernel,"early-weight-loads") and tile == 0)
        seed_groups = lds_ring_splitk128_gr(scheduler,writer,kernel,state)
        if mxopt.enabled(kernel, "entry-fill") and tile == 2:
            seed_groups = mxopt.entry_fill.entry_fill_splitk128_activation_first(seed_groups)
        for group in seed_groups:
            module.addItems(group)
        lds_ring_splitk128_advance_sources(module, kernel)
        if not mxopt.enabled(kernel,"k-loop-unroll"):
            lds_ring_splitk128_advance(module,state["write"],state.get("stage_bytes",33792))
    state["early_weight"] = False
    if state.get("weight_banks"):
        mxopt.preshuffle_to_registers.preshuffle_to_registers_n32_seed_fourth(module,scheduler,state)
    if mxopt.enabled(kernel, "prologue-trim"):
        mxopt.prologue_trim.prologue_trim_splitk128_fill_addresses(module, writer)
    address_setup = Module("lds-ring split-K operand address setup")
    if mxopt.enabled(kernel,"AIHPBLAS-5998-preshuffle"):
        mxopt.aihpblas_5998_preshuffle.aihpblas_5998_preshuffle_splitk128_local(module if n32 else address_setup, scheduler, state)
    if n32:
        if mxopt.variant(kernel,"five-way-split-k") == "n32":
            mxopt.five_way_split_k.five_way_split_k_n32_compact(module,scheduler,writer,local_reads=True)
        if mxopt.enabled(kernel, "k-loop-unroll"):
            module.add(mxopt.k_loop_unroll.k_loop_unroll_splitk128_prepare(scheduler, writer, state))
        state["frontier_bias"] = (-8 if n32 else -4) if mxopt.enabled(kernel, "kernarg-preload-loads") else 0
        if state.get("weight_banks"):
            mxopt.preshuffle_to_registers.preshuffle_to_registers_n32_seed_frontier(state)
        lds_ring_splitk128_frontier(writer,module,state,seed_distance-1)
    else:
        if mxopt.enabled(kernel, "k-loop-unroll"):
            address_setup.add(mxopt.k_loop_unroll.k_loop_unroll_splitk128_prepare(scheduler, writer, state))
        hoisted = (mxopt.enabled(kernel, "prologue-trim")
            and mxopt.prologue_trim.prologue_trim_splitk128_hoist_addresses(writer,address_setup,state["wave"]))
        if not hoisted:
            module.add(address_setup)
        state["frontier_bias"] = -4 if mxopt.enabled(kernel, "kernarg-preload-loads") else 0
        # The runtime owner drains its entry copies; fixed unrolling uses lookahead.
        lds_ring_splitk128_frontier(writer,module,state,0 if runtime_plr else seed_distance-1)
    state["frontier_bias"] = 0
    if runtime_plr:
        lds_ring_splitk128_runtime_addresses(module,scheduler,state)
    module.add(lds_ring_splitk128_lr(scheduler,state,0))
    if "fixed_lr" in state or runtime_plr:
        module.add(lds_ring_splitk128_lr(scheduler,state,0,scales=True))
    if mxopt.enabled(kernel,"k-loop-unroll"):
        module.add(mxopt.k_loop_unroll.k_loop_unroll_splitk128_main(scheduler,writer,kernel,state,distance))
    elif state.get("weight_banks"):
        module.add(mxopt.preshuffle_to_registers.preshuffle_to_registers_n32_loop(scheduler,writer,kernel,state,distance))
    else:
        loop = Label(writer.labels.getNameInc("MxoptSplitKRingLoop"), "")
        module.add(SMovB32(dst=sgpr(state["count"]),src=5-distance))
        module.add(loop)
        module.add(lds_ring_splitk128_body(scheduler,writer,kernel,state,True,True,distance))
        module.add(SSubU32(dst=sgpr(state["count"]),src0=sgpr(state["count"]),src1=1))
        module.add(SCmpEQU32(src0=sgpr(state["count"]),src1=0))
        module.add(SCBranchSCC0(labelName=loop.getLabelName()))
        for remaining in range(distance,0,-1):
            module.add(lds_ring_splitk128_body(scheduler,writer,kernel,state,False,remaining>1,remaining))
    if "fixed_lr" in state:
        writer.vgprPool.checkIn(state["fixed_lr"])
    if state.get("weight_banks"):
        writer.vgprPool.checkIn(state["weight_lease"])
    if 'compact_weight_scales' in state:
        writer.vgprPool.checkIn(state['compact_weight_scales'])
    writer.sgprPool.checkIn(s); writer.vgprPool.checkIn(v)
    if mxopt.enabled(kernel, "early-partial-store") and not mxopt.enabled(kernel, "data-flag-split-exchange"):
        module.add(mxopt.early_partial_store.early_partial_store_emit(writer, kernel))
    if mxopt.enabled(kernel, "direct-epilogue-entry"):
        module.add(mxopt.direct_epilogue_entry.direct_epilogue_entry_emit(writer))
    module.add(SBranch(labelName="label_SkipToEnd"))
    module.add(fallback)
    if mxopt.enabled(kernel, "splitk-reducer-store") and mxopt.splitk_reducer_store.splitk_reducer_store_splitk128_capture_applies(kernel):
        mxopt.splitk_reducer_store.splitk_reducer_store_splitk128_reject_ring(writer, module)
    mxopt.common.common_issue_spacing(writer, module)
    return module



def lds_ring_n512_fixed_activation_addresses(kernel):
    return (lds_ring_n512_gate(kernel)
        and mxopt.variant(kernel,'scale-preload')=='n512'
        and mxopt.enabled(kernel,'coalesced-lds-reuse')
        and not mxopt.enabled(kernel,'wide-row-activation-copies'))


def lds_ring_n512_allocate_activation_frames(writer,module,state):
    """Reuse bypassed native weight LR slots for bounded activation DS frames."""
    sources=list(writer.states.b.tileInfo.sharedVgprLROffset)
    weights=list(writer.states.a.tileInfo.sharedVgprLROffset)
    assert len(sources)==len(weights)==2
    frames=[state['read_bases']['B'],weights,sources]
    for frame,origin in zip(frames,(0,61440,122880)):
        for source,destination in zip(sources,frame):
            module.add(VAddU32(dst=vgpr(destination),src0=origin-16384,src1=vgpr(source)))
    state['native_lr_frames']=frames


def lds_ring_n512_fixed_activation_reads(scheduler,state,tile,half):
    module=Module('n512 fixed native activation LDS frames')
    stage=tile%state['stage_count'];frame=stage//5
    registers=state['native_lr_frames'][frame]
    placement=scheduler._partitions[0][half].mfma
    for group in range(3):
        index=placement.vgpr_tile_maps['B'][0][group]
        bank=list(scheduler._emitter.vgprTilesB[index])
        offset=stage*12288-frame*61440+half*6144+group*2048
        assert 0<=offset<65536
        for chunk,source in enumerate(registers):
            module.add(DSLoadB128(dst=vgpr(bank[chunk*4],4),src=vgpr(source),ds=DSModifiers(offset=offset)))
    return module


def lds_ring_n512_cached_activation_copy_addresses(kernel):
    """Keep the native four-copy geometry while avoiding repeated scalar offsets."""
    return (lds_ring_n512_gate(kernel) and not mxopt.enabled(kernel,'wide-row-activation-copies')
        and kernel['NonTemporalB']==0)


def lds_ring_n512_half_refill_groups(kernel, groups, reuse_private):
    """Preserve half-tile refill phases until the whole-stage publication row."""
    # Until whole-stage publication, retain the archived half-tile
    # refill phases rather than moving every copy past the low MFMAs.
    tail_count = 2 if mxopt.enabled(kernel,'scale-preload') else 6
    tail = groups[-1][-tail_count:]
    groups[-1] = groups[-1][:-tail_count]
    assert len(groups) in (4,6)
    order = (0,2,1,3) if len(groups)==4 else (0,2,4,5,1,3)
    groups = [groups[i] for i in order]
    groups[-1].extend(tail)
    if not reuse_private:
        before_high = 2 if len(groups)==4 else 4
        groups[before_high].insert(0,SBarrier(comment='n512 high-half read reuse frontier'))
    return groups


def lds_ring_n2048_gate(kernel):
    return (mxopt.variant(kernel,'lds-ring') == 'n2048'
        and mxopt.common.common_has_n2048_tile(kernel)
        and mxopt.variant(kernel,'decoupled-weight-waits') == 'n2048'
        and mxopt.variant(kernel,'scale-preload') == 'n2048')


def lds_ring_n2048_stage_offset(kernel, tile):
    # Native B addresses start at 32768; the ring owns four consecutive 24-KiB stages.
    return tile%4*24576-32768 if lds_ring_n2048_gate(kernel) else tile%2*65536


def lds_ring_n2048_panel_origins(kernel):
    return (98304,118784) if lds_ring_n2048_gate(kernel) else (0,65536)


def lds_ring_n2048_fixed_addresses_gate(kernel):
    return lds_ring_n2048_gate(kernel)


def lds_ring_n2048_fixed_allocate(writer,module,emitter):
    # Direct weights and panel scales make the native A/scale address slots dead.
    # Retain B global-read offsets and every live operand; borrow no additional VGPRs.
    native=min(v for tile in emitter.vgprTilesA for v in tile)
    used=set(v for tensor in ('SA','SB') for tile in getattr(emitter,'vgprTiles'+tensor) for v in tile)
    used.update(range(min(emitter.tileInfoMap['B'].sharedVgprGROffset),min(emitter.tileInfoMap['B'].sharedVgprGROffset)+3))
    wide=mxopt.variant(emitter.kernel,'wide-row-activation-copies') == 'n2048'
    if not wide:used.update(emitter.tileInfoMap['B'].sharedVgprLROffset)
    for bank in getattr(writer,'_mxoptN2048EarlyBanks',[]):
        used.update(v for tile in bank for v in tile)
    registers=[v for v in range(32,native) if v not in used]
    count=10
    assert len(registers)>=count,(native,registers)
    registers=registers[:count]
    writer._mxoptInvariantAddresses=registers
    if wide:
        p=writer._mxoptN2048WeightAddress+1;q=p+1
        module.add(VAndB32(dst=vgpr(p),src0=15,src1=vgpr('Serial')))
        module.add(VAndB32(dst=vgpr(q),src0=63,src1=vgpr('Serial')))
        module.add(VLShiftRightB32(dst=vgpr(q),shiftHex=4,src=vgpr(q)))
        for index in range(4):
            module.add(VAddU32(dst=vgpr(registers[index]),src0=index*4,src1=vgpr(q)))
            module.add(VXorB32(dst=vgpr(registers[index]),src0=vgpr(registers[index]),src1=vgpr(p)))
            module.add(VLShiftLeftB32(dst=vgpr(registers[index]),shiftHex=4,src=vgpr(registers[index])))
        module.add(VLShiftLeftB32(dst=vgpr(p),shiftHex=8,src=vgpr(p)))
        for index in range(4):
            module.add(VAddU32(dst=vgpr(registers[index]),src0=vgpr(registers[index]),src1=vgpr(p)))
            module.add(VAddU32(dst=vgpr(registers[4+index]),src0=49152,src1=vgpr(registers[index])))
    else:
        for stage in range(4):
            for index,original in enumerate(emitter.tileInfoMap['B'].sharedVgprLROffset):
                module.add(VAddU32(dst=vgpr(registers[stage*2+index]),src0=stage*24576-32768,src1=vgpr(original)))
    sa,sb=lds_ring_n2048_panel_origins(writer.states.kernel)
    a,b=registers[-2:]
    q=writer._mxoptN2048WeightAddress+2
    compact=mxopt.variant(emitter.kernel,'AIHPBLAS-5999-compact-scales') == 'n2048'
    byte=mxopt.variant(emitter.kernel,'byte-scale-reads') == 'n2048'
    module.add(VLShiftRightB32(dst=vgpr(a),shiftHex=6,src=vgpr('Serial')))
    module.add(VMulU32U24(dst=vgpr(a),src0=160 if compact else 5120,src1=vgpr(a)))
    if not compact or byte:
        module.add(VAndB32(dst=vgpr(q),src0=63,src1=vgpr('Serial')))
        module.add((VLShiftRightB32(dst=vgpr(q),shiftHex=4,src=vgpr(q)) if byte
            else VLShiftLeftB32(dst=vgpr(q),shiftHex=2,src=vgpr(q))))
        module.add(VAddU32(dst=vgpr(a),src0=vgpr(a),src1=vgpr(q)))
    module.add(VAddU32(dst=vgpr(a),src0=sa,src1=vgpr(a)))
    module.add(VAndB32(dst=vgpr(b),src0=63,src1=vgpr('Serial')))
    module.add(VLShiftLeftB32(dst=vgpr(b),shiftHex=2,src=vgpr(b)))
    module.add(VAddU32(dst=vgpr(b),src0=sb,src1=vgpr(b)))


def lds_ring_n2048_fixed_native_frame(emitter,tile):
    registers=emitter.writer._mxoptInvariantAddresses
    return registers[tile%4*2:tile%4*2+2]


def lds_ring_n2048_fixed_activation(emitter,module,tile):
    registers=emitter.writer._mxoptInvariantAddresses
    base=(tile%4//2)*4
    for half in range(2):
        for group in range(6):
            target=list(emitter.vgprTilesB[half*6+group])
            for chunk in range(2):
                module.add(DSLoadB128(dst=vgpr(target[chunk*4],4),src=vgpr(registers[base+half*2+chunk]),ds=DSModifiers(offset=(tile%2)*24576+group*4096)))


def lds_ring_n2048_fixed_weights(emitter,module,tile):
    address=emitter.writer._mxoptInvariantAddresses[-2]
    destinations=list(emitter.vgprTilesSA[0])
    for half,destination in enumerate(destinations):
        module.add(DSLoadU8(dst=vgpr(destination),src=vgpr(address),ds=DSModifiers(offset=tile*8+half*4)))
    module.add(SWaitCnt(dscnt=0))
    for destination in destinations:
        module.add(VMulU32U24(dst=vgpr(destination),src0=0x101,src1=vgpr(destination)))
    module.add(SNop(1))


def lds_ring_n2048_fixed_scales(emitter,module,tile):
    address=emitter.writer._mxoptInvariantAddresses[-1]
    destinations=[v for group in emitter.vgprTilesSB[:3] for v in group]
    for group,destination in enumerate(destinations):
        module.add(DSLoadB32(dst=vgpr(destination),src=vgpr(address),ds=DSModifiers(offset=tile*256+group*5120)))
