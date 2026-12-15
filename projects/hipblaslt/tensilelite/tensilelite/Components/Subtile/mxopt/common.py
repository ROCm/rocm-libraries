# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Shared native hook plumbing and stable emitted-symbol compatibility."""

from rocisa.instruction import SAndB32, SAddU32, SLShiftLeftB32, SLShiftRightB32, SSubU32, VReadfirstlaneB32, Instruction, SNop, SCmpEQU32, SCBranchSCC0, SBranch, SMovB32, VAndB32, VLShiftRightB32, VLShiftLeftB32, BufferLoadB32, BufferLoadB128, DSLoadB128, DSLoadB32, VAccvgprWriteB32, VPermB32, MXMFMAInstruction, SEndpgm, SAddCU32, SWaitCnt, SBarrier, VMovB32
from . import enabled, variant
import re
from rocisa.code import Label, RegSet, Module
from rocisa.container import RegisterContainer, sgpr, vgpr, mgpr, MUBUFModifiers, accvgpr, DSModifiers, VOP3PModifiers
from tensilelite.Components.Subtile import mxopt
from tensilelite.Components.Subtile.SubtileScaleEmit import VAddU32, VXorB32, _applyScaleWavePartitionLROffset, _scaleGroupReadSetup, emitAddLsuVgprOffset, ldsGroupStride
from tensilelite.Components.Subtile.SubtileGREmit import VMulLOU32
from tensilelite.Common.MxScaleLayout import mxFreeTile


# Preserve accepted assembly symbols while removing the former Solution flags.
# These are ABI tokens, not parameters or an assembly-text rewrite.
from tensilelite.Components.Subtile.SubtileLREmit import localReadLDSBufferSwap
from tensilelite.Components.Subtile.SubtileGREmit import globalReadLDSBufferSwap

from rocisa.enum import InstType

def common_has_m25600_n32_output(kernel):
    """Descriptor shape shared by the MT128 ring and early-weight owners."""
    return kernel.get("MxDescriptorM") == 25600 and kernel.get("MxDescriptorN") == 32


def common_symbol_tokens(kernel):
    tokens = [
        ('activation-lookahead', 'MGAL1'),
        ('aligned-scale-reads', 'MGASH1'),
        ('AIHPBLAS-5999-compact-scales', 'MGCS1'),
        ('cross-tile-lds-prefetch', 'MGCTP1'),
        ('entry-fill', 'MGEF1'),
        ('epilogue-trim', 'MGET1'),
        ('k-loop-unroll', 'MGFU1'),
        ('kernarg-preload-loads', 'MGKPL1'),
        ('lds-ring', 'MGLR1'),
        ('mfma-lds-interleave', 'MGMI1'),
        ('specialized-prologue', 'MGPE1'),
        ('AIHPBLAS-5998-preshuffle', 'MGP1'),
        ('preshuffle-to-registers', 'MGRW1'),
        ('scale-preload', 'MGSP1'),
        ('specialized-epilogue', 'MGSE1'),
        ('specialized-prologue', 'MGSG1'),
        ('prefetch-lookahead', 'MGWW1'),
    ]
    return [token for opt, token in tokens if enabled(kernel, opt) and not (token == 'MGPE1' and variant(kernel, opt) == 'geometry')]


def common_issue_spacing(writer, module):
    symbols = {'sgpr'+n:i for n,i in writer.sgprs.items()}
    symbols['vgprSerial'] = writer.states.startVgprSerial
    out, producers, clock = [], [], 0

    def resolve(value):
        if isinstance(value, int):
            return value
        if not isinstance(value, str):
            return None
        if value in symbols:
            return symbols[value]
        m = re.fullmatch(r'([A-Za-z][A-Za-z0-9_]*)(?:\+(\d+))?', value)
        if m and m[1] in symbols:
            return symbols[m[1]] + int(m[2] or 0)
        try:
            return int(value, 0)
        except ValueError:
            return None

    def regs(value):
        if type(value).__name__.startswith("VCC"):
            return {("s","vcc")}
        if type(value).__name__.startswith("EXEC"):
            return {("exec",0)}
        if not isinstance(value, RegisterContainer):
            return set()
        typ, idx, name = value.regType, value.regIdx, value.regName
        if name is not None:
            name = str(name)
            if name.lower().startswith('exec'):
                return {('exec',0)}
            if name.lower().startswith('vcc'):
                return {('s','vcc')}
            idx = resolve(('sgpr' if typ == 's' else 'vgpr') + name)
            if idx is None:
                return {(typ,name)}
        return {(typ,idx+i) for i in range(value.regNum)}

    items = list(module.flatitems())
    for index, item in enumerate(items):
        if isinstance(item, RegSet):
            value = resolve(item.ref if item.ref is not None else item.value)
            if value is not None:
                symbols[item.name] = value + item.offset
            out.append(item)
            continue
        if not isinstance(item, Instruction):
            out.append(item)
            continue
        kind = type(item).__name__
        valu = kind.startswith('V') or kind.startswith('MXMFMA')
        mfma = 'MFMA' in kind
        salu = kind.startswith('S') and not kind.startswith(('SLoad','SBufferLoad'))
        vmem = kind.startswith(('Buffer','Global','Flat','Scratch'))
        defs = regs(getattr(item,'dst',None))
        uses = set()
        for src in getattr(item,'srcs',()):
            uses.update(regs(src))
        # Memory instructions expose their address operands separately.
        for attr in ('vaddr','saddr','soffset','src','a','b','acc2','mxsa','mxsb'):
            uses.update(regs(getattr(item,attr,None)))
        if kind.lower().startswith('vcmpx'):
            defs.add(('exec',0))
        mubuf = getattr(item,'mubuf',None)
        ldsdma = vmem and bool(getattr(mubuf,'lds',False))
        if ldsdma:
            uses.add(('m',0))
        readlane = kind.startswith(('VReadfirstlane','VReadlane','VWritelane'))
        if vmem and not uses:
            # Memory classes do not expose operands through the Python binding.
            # Conservatively cover a recent VALU-produced scalar address.
            for _, pvalu, _, _, pdefs in producers:
                if pvalu:
                    uses.update((t,i) for t,i in pdefs if t in ('s','m'))
        needed = 0
        for when, pvalu, pmfma, psalu, pdefs in producers:
            distance = clock-when-1
            if ldsdma and psalu and ('m',0) in pdefs:
                needed = max(needed,1-distance)
            if vmem and pvalu and pdefs & uses & {(t,i) for t,i in pdefs if t in ('s','m')}:
                needed = max(needed,5-distance)
            if valu and pvalu and not pmfma:
                if pdefs & uses & {(t,i) for t,i in pdefs if t == 's'}:
                    needed = max(needed,2-distance)
                if readlane:
                    if ('exec',0) in pdefs:
                        needed = max(needed,4-distance)
                    if pdefs & uses & {(t,i) for t,i in pdefs if t == 'v'}:
                        needed = max(needed,1-distance)
                if mfma and pdefs & uses:
                    needed = max(needed,2-distance)
                if kind.startswith('VPermlane') and pdefs & uses:
                    needed = max(needed,2-distance)
        if needed > 0:
            out.append(SNop(waitState=needed-1,comment='gfx950 pilot dependency issue spacing'))
            clock += needed
        out.append(item)
        if defs:
            producers.append((clock,valu,mfma,salu,defs))
        if (isinstance(item, SNop) and common_has_m25600_n32_output(writer.states.kernel)
                and mxopt.enabled(writer.states.kernel, 'AIHPBLAS-5999-compact-scales')):
            # The native binding stores the wait operand in getParams(), not waitState.
            clock += int(item.getParams()[0]) + 1
        else:
            clock += getattr(item,'waitState',0)+1 if isinstance(item,SNop) else 1
        if (salu and ('m',0) in defs
                and (index+1 == len(items) or not isinstance(items[index+1],SNop))
                and not (index+1 < len(items)
                    and mxopt.enabled(writer.states.kernel, "scale-preload")
                    and mxopt.scale_preload.scale_preload_mt128_m0_has_scalar_gap(
                        writer.states.kernel, items[index+1]))):
            # M0 consumers are opaque memory objects; close the producer itself.
            out.append(SNop(waitState=0,comment='gfx950 pilot M0 issue spacing'))
            clock += 1
        producers = [p for p in producers if clock-p[0] <= 6]
    module.setItems(out)


def common_lds_offset(writer, tc):
    return getattr(writer, '_mxfp8ExactLdsOffsets', {}).get(tc, getattr(writer, 'ldsStartOffset'+tc))


def common_stage_stride(writer, tc):
    if tc=='B' and mxopt.common.common_has_n128_output(writer.states.kernel) and hasattr(writer,'_mxfp8ExactBStageStride'):
        return writer._mxfp8ExactBStageStride
    if tc in ('A','B') and hasattr(writer,'_mxfp8ExactABStageStride'):
        return writer._mxfp8ExactABStageStride
    return getattr(writer, '_mxfp8ExactBStageStride', writer.ldsTotalSize) if tc == 'B' else writer.ldsTotalSize


def common_copy_requests(writer, original, copied):
    """Keep semantic request identities through native emitted-schedule copies."""
    for srcp,dstp in zip(original,copied):
        for srcg,dstg in zip(srcp,dstp):
            for srcem,dstem in zip(srcg,dstg):
                for src,dst in zip(srcem.instructions,dstem.instructions):
                    for table in (writer._mxfp8Requests,writer._mxfp8WaitTargets):
                        record=table.get(id(src))
                        if record is not None:
                            table[id(dst)]=(dst,record[1])


def common_reject_unsupported_exact_geometry(printRejectionReason, state):
    # Import cycle: Solution -> mxopt.common -> Solution.
    from tensilelite.SolutionStructs.Solution import reject
    pt = state["ProblemType"]
    if not (tuple(state["ISA"]) == (9, 5, 0) and state["UseSubtileImpl"]
            and state["KernelLanguage"] == "Assembly"
            and state["MatrixInstruction"] == [16, 16, 128, 1]
            and (state["MIWaveTile"] == [1, 2] or mxopt.common.common_has_n128_output(state) and state["MIWaveTile"]==[1,4] and mxopt.common.common_has_single_n32_grid(state))
            and (state["MIWaveGroup"] == [2,1] or state["MIWaveGroup"]==[1,1] and mxopt.enabled(
                    state,
                    'AIHPBLAS-5999-compact-scales',
                ))
            and state["DepthU"] == 256 and state["PrefetchGlobalRead"] == 2
            and state["LocalSplitU"] == 1 and state["GlobalSplitU"] == 0
            and state["WavefrontSize"] == 64 and state["PrefetchLocalRead"] == 1
            and state["DirectToLdsA"] and state["DirectToLdsB"]
            and not state["SourceSwap"] and pt["TransposeA"] and not pt["TransposeB"]
            and pt["MXBlockA"] == 32 and pt["MXBlockB"] == 32
            and pt["MXBlockFreeA"] == (32 if mxopt.enabled(
                state,
                'AIHPBLAS-5999-compact-scales',
            ) else 1) and pt["MXBlockFreeB"] == 1
            and state["TileProcessingStrategy"] == "StreamK"
            and state["WorkAssignment"] == "StaticGrid"
            and pt["DataType"].isFloat8() and pt["DestDataType"].isBFloat16()
            and pt["ComputeDataType"].isSingle()):
      reject(state, printRejectionReason,
             "k-loop-unroll requires gfx950 MXFP8 TN MT(16|32)x32x256 PGR2 StaticGrid LSU1")
      return True
    return False


def common_guarded_store(writer,normal,exact):
    if getattr(writer,"_mxfp8FixedStoreOwner",False):
        return exact
    module=Module('Mxfp8 specialized-epilogue')
    generic=Label(writer.labels.getNameInc('Mxfp8GenericStoreSetup'),'')
    done=Label(writer.labels.getNameInc('Mxfp8StoreSetupDone'),'')
    module.add(SCmpEQU32(src0=sgpr('Mxfp8EarlyA'),src1=1))
    module.add(SCBranchSCC0(labelName=generic.getLabelName()))
    module.add(exact);module.add(SBranch(labelName=done.getLabelName()))
    module.add(generic);module.add(normal);module.add(done)
    return module

def common_early_weight_count(kernel):
    return 5 if mxopt.enabled(kernel, "prefetch-lookahead") else (2 if mxopt.enabled(kernel, "entry-fill") else 3)

def common_has_a_panel(kernel):
    return mxopt.enabled(
        kernel,
        'scale-preload',
    ) or ((mxopt.common.common_uses_two_wave_layout(kernel)) and mxopt.enabled(
            kernel,
            'AIHPBLAS-5999-compact-scales',
        ))

def common_apply_issue_spacing(moduleKernelBody, self):
    common_issue_spacing(self, moduleKernelBody.body)


def common_scale_lr_advance(self, tensor, tc, module):
    ti = self.tileInfoMap[tensor]
    advance = 8 if tensor == 'SA' else 256
    if getattr(self,'_mxfp8WholeK',False):
        return [VAddU32(dst=vgpr(v),src0=advance,src1=vgpr(v),comment='native scale panel LR advance') for v in ti.sharedVgprLROffset]
    if getattr(self,'_mxfp8Preloop',False):
        ordinary=Label(self.writer.labels.getNameInc('Mxfp8ScaleOrdinaryLR'),'')
        done=Label(self.writer.labels.getNameInc('Mxfp8ScalePanelLRDone'),'')
        module.add(SCmpEQU32(src0=sgpr('Mxfp8EarlyA'),src1=1))
        module.add(SCBranchSCC0(labelName=ordinary.getLabelName()))
        for v in ti.sharedVgprLROffset:
            module.add(VAddU32(dst=vgpr(v),src0=advance,src1=vgpr(v)))
        module.add(SBranch(labelName=done.getLabelName()))
        module.add(ordinary)
        module.add(localReadLDSBufferSwap(tc,self.writer,self.kernel))
        module.add(done)
        return list(module.flatitems())
    return None

def common_build_scale_panels(writer,kernel):
    if mxopt.common.common_has_n128_output(kernel):
        return common_build_n128_scale_panels(writer,kernel)
    module=Module('Mxfp8 full scale panels')
    v=writer.vgprPool.checkOut(1,tag='mxfp8ScalePanelAddress')
    module.add(VAndB32(dst=vgpr(v),src0=63,src1=vgpr('Serial')))
    module.add(VLShiftLeftB32(dst=vgpr(v),shiftHex=2,src=vgpr(v)))
    if (mxopt.common.common_uses_two_wave_layout(kernel)):
        with writer.allocTmpSgpr(1,tag='mxfp8PanelWave') as st:
            module.add(SSubU32(dst=sgpr(st.idx),src0=sgpr('LocalWriteBaseAddrB'),src1=common_lds_offset(writer,'B')))
            module.add(SLShiftRightB32(dst=sgpr(st.idx),shiftHex=2,src=sgpr(st.idx)))
            module.add(SAddU32(dst=mgpr(0),src0=sgpr(st.idx),src1=common_lds_offset(writer,'MXSA')))
    else:
        module.add(SMovB32(dst=mgpr(0),src=common_lds_offset(writer, 'MXSA')))
    module.add(SNop(waitState=0))
    module.add(BufferLoadB32(dst=None,vaddr=vgpr(v),saddr=sgpr(writer.sgprs['SrdMXSA'],4),soffset=0,
        mubuf=MUBUFModifiers(offen=True,lds=True),comment='full 40-byte MXSA panel'))
    if not mxopt.enabled(kernel, "scale-preload"):
        writer._mxfp8PreloadedRequests.append(('SA',0,0))
        writer.vgprPool.checkIn(v)
        return module
    module.add(VLShiftLeftB32(dst=vgpr(v),shiftHex=2,src=vgpr(v)))
    module.add(SMovB32(dst=sgpr(writer.sgprs['SrdMXSB']+2),src=common_exact_shape_k(kernel)))
    if (mxopt.common.common_uses_two_wave_layout(kernel)):
        with writer.allocTmpSgpr(1,tag='mxfp8PanelWave') as st:
            module.add(SSubU32(dst=sgpr(st.idx),src0=sgpr('LocalWriteBaseAddrB'),src1=common_lds_offset(writer,'B')))
            module.add(SLShiftLeftB32(dst=sgpr(st.idx),shiftHex=1,src=sgpr(st.idx)))
            module.add(SAddU32(dst=mgpr(0),src0=sgpr(st.idx),src1=common_lds_offset(writer,'MXSB')))
    else:
        module.add(SMovB32(dst=mgpr(0),src=common_lds_offset(writer, 'MXSB')))
    module.add(SNop(waitState=0))
    for off in (0,1024):
        module.add(BufferLoadB128(dst=None,vaddr=vgpr(v),saddr=sgpr(writer.sgprs['SrdMXSB'],4),soffset=0,
            mubuf=MUBUFModifiers(offen=True,lds=True,offset12=off),comment='full MXSB panel'))
    writer._mxfp8PreloadedRequests.extend([('SA',0,0),('SB',0,0),('SB',0,0)])
    writer.vgprPool.checkIn(v)
    return module


def common_build_n128_scale_panels(writer,kernel):
    m=Module("native N128 scale panels")
    v=writer.vgprPool.checkOut(2,tag="mxfp8N128Panel")
    with writer.allocTmpSgpr(2,tag="mxfp8N128PanelWave") as st:
        m.add(VLShiftRightB32(dst=vgpr(v+1),shiftHex=6,src=vgpr("Serial")))
        m.add(SNop(1))
        m.add(VReadfirstlaneB32(dst=sgpr(st.idx),src=vgpr(v+1)))
        m.add(VAndB32(dst=vgpr(v),src0=63,src1=vgpr("Serial")))
        m.add(VLShiftLeftB32(dst=vgpr(v),shiftHex=2,src=vgpr(v)))
        m.add(SLShiftLeftB32(dst=sgpr(st.idx+1),src=sgpr(st.idx),shiftHex=8))
        m.add(SAddU32(dst=mgpr(0),src0=sgpr(st.idx+1),src1=common_lds_offset(writer,"MXSA")))
        m.add(SNop(0))
        m.add(BufferLoadB32(dst=None,vaddr=vgpr(v),saddr=sgpr(writer.sgprs["SrdMXSA"],4),soffset=0,mubuf=MUBUFModifiers(offen=True,lds=True)))
        writer._mxfp8PreloadedRequests.append(("SA",0,0))
        if mxopt.enabled(kernel, 'scale-preload'):
            mxopt.scale_preload.scale_preload_load_n128_activation_scales(m, st, v, writer)
    writer.vgprPool.checkIn(v)
    return m


def common_advance_local_read_stage(self, tensor, tc, module):
    if getattr(self, '_mxfp8WholeK', False):
        ti = self.tileInfoMap[tensor]
        for v in ti.sharedVgprLROffset:
            module.add(VAddU32(dst=vgpr(v), src0=common_stage_stride(self.writer, tc),
                              src1=vgpr(v), comment='whole-K native LR stage advance'))
    else:
        module.add(localReadLDSBufferSwap(tc, self.writer, self.kernel))

def common_advance_global_read_stage(self, tensor, tc, module):
    if getattr(self, '_mxfp8WholeK', False):
        if not (mxopt.enabled(
            self.kernel,
            'preshuffle-to-registers',
            exclude_variants=('mt16',),
        ) and (tensor=='B' or tensor=='A' and getattr(self,'_mxfp8FixedTile',None) is not None)):
            module.add(SAddU32(dst=sgpr('LocalWriteBaseAddr'+tc),
                              src0=sgpr('LocalWriteBaseAddr'+tc),
                              src1=common_stage_stride(self.writer, tc),
                              comment='whole-K native GR stage advance'))
    else:
        module.add(globalReadLDSBufferSwap(tc, self.writer, self.kernel))






def common_can_apply_issue_spacing(kernel):
    """Select the apply issue spacing path."""
    return (mxopt.enabled(kernel, 'k-loop-unroll')
            or mxopt.enabled(kernel, 'specialized-prologue', exclude_variants=('mt16',))
            or common_has_n2048_tile(kernel) and bool(kernel.get('MxOpts')))


def common_uses_preshuffled_row_stride(ti, tc, kernel):
    """Select the emit lsu groupk offset path."""
    return ti.isPreShuffled or (tc == 'A' and mxopt.enabled(kernel, 'AIHPBLAS-5998-preshuffle', exclude_variants=('mt16',)))


def common_shrinks_scale_buffer_limit(kernel, tc):
    """Select the emit scalegr ptr update path."""
    return kernel.get('_DualPeriodMXFP8') or (mxopt.enabled(kernel, 'AIHPBLAS-5999-compact-scales') and tc == 'MXSA')




def common_has_fixed_stage(emitter):
    return getattr(emitter, "_mxfp8WholeK", False)



def common_build_scale_read_addresses(writer, kernel):
  module = Module()
  compact = kernel.get("UseSubtileImpl") and mxFreeTile(kernel, "MXSA") == 32
  if not kernel["ProblemType"].get("MXBlockA", 0) and not kernel["ProblemType"].get("MXBlockB", 0):
    return module
  tiA_ = writer.states.mxsa.tileInfo
  tiB_ = writer.states.mxsb.tileInfo
  module.addComment0("LR Offset Calculation for Scale Tensors")
  wavesize = kernel["WavefrontSize"]
  if (mxopt.enabled(kernel, 'k-loop-unroll')
          and mxopt.k_loop_unroll.k_loop_unroll_can_apply_wave_partitionlr_offset(kernel)
  ):
      mxopt.k_loop_unroll.k_loop_unroll_clear_one_wave_scale_partition(module, tiA_, tiB_)
  else:
    waveIdVgpr = writer.vgprPool.checkOut(1, tag="_lraTileAssignmentScaleSwizzled_legacy_waveIdVgpr")
    module.add(VLShiftRightB32(dst=vgpr(waveIdVgpr), shiftHex=hex(wavesize.bit_length()-1), src=vgpr("Serial"), comment="scale: waveId"))
    _applyScaleWavePartitionLROffset(module, writer, kernel, tiA_, waveIdVgpr)
    _applyScaleWavePartitionLROffset(module, writer, kernel, tiB_, waveIdVgpr)
    writer.vgprPool.checkIn(waveIdVgpr)
  laneOffset = writer.vgprPool.checkOut(1, tag="_lraTileAssignmentScaleSwizzled_legacy_laneOffset")
  module.add(VAndB32(dst=vgpr(laneOffset), src0=vgpr("Serial"), src1=wavesize-1, comment="scale: laneId"))
  if compact:
      mxopt.aihpblas_5999_compact_scales.aihpblas_5999_compact_scales_add_lane_offset(module, writer, tiA_, laneOffset)
  module.add(VLShiftLeftB32(dst=vgpr(laneOffset), shiftHex=hex(2), src=vgpr(laneOffset), comment="scale: laneId * 4"))
  if not compact:
    module.add(VAddU32(dst=vgpr(tiA_.sharedVgprLROffset[0]), src0=vgpr(laneOffset), src1=vgpr(tiA_.sharedVgprLROffset[0]), comment="scaleA: lrOffset = laneId * 4"))
  module.add(VAddU32(dst=vgpr(tiB_.sharedVgprLROffset[0]), src0=vgpr(laneOffset), src1=vgpr(tiB_.sharedVgprLROffset[0]), comment="scaleB: lrOffset = laneId * 4"))
  tmpSgpr = writer.sgprPool.checkOut(1, tag="_lraTileAssignmentScaleSwizzled_legacy_tmpSgpr")
  module.add(SMovB32(dst=sgpr(tmpSgpr), src=hex(writer.ldsStartOffsetMXSA), comment="scale: LDS offset for A scale"))
  module.add(VAddU32(dst=vgpr(tiA_.sharedVgprLROffset[0]), src0=vgpr(tiA_.sharedVgprLROffset[0]), src1=sgpr(tmpSgpr), comment="scaleA: +=LDS offset"))
  module.add(SMovB32(dst=sgpr(tmpSgpr), src=hex(writer.ldsStartOffsetMXSB), comment="scale: LDS offset for B scale"))
  module.add(VAddU32(dst=vgpr(tiB_.sharedVgprLROffset[0]), src0=vgpr(tiB_.sharedVgprLROffset[0]), src1=sgpr(tmpSgpr), comment="scaleB: +=LDS offset"))
  for ti_, start in ((tiA_, writer.ldsStartOffsetMXSA), (tiB_, writer.ldsStartOffsetMXSB)):
    if ti_.scaleMode == "modtile":
      # the mod tile's address: lane dword and region start as for the pair part
      vMod = ti_.sharedVgprLROffset[1]
      module.add(VAddU32(dst=vgpr(vMod), src0=vgpr(laneOffset), src1=vgpr(vMod), comment="scale%s mod tile: lrOffset = laneId * 4" % ti_.tc))
      module.add(SMovB32(dst=sgpr(tmpSgpr), src=hex(start), comment="scale%s: LDS offset" % ti_.tc))
      module.add(VAddU32(dst=vgpr(vMod), src0=vgpr(vMod), src1=sgpr(tmpSgpr), comment="scale%s mod tile: +=LDS offset" % ti_.tc))
  writer.vgprPool.checkIn(laneOffset)
  # Each group reads the scales it wrote, which sit one group block further in
  # for each group index -- the same displacement the data LDS read base takes.
  # This runs after the mod tile's register is built, so an odd tile's second
  # address carries the displacement too, and before the swap VGPRs below,
  # which are derived from whatever these registers hold.
  for ti_ in (tiA_, tiB_):
    emitAddLsuVgprOffset(writer, kernel, module, ti_.sharedVgprLROffset,
                         ldsGroupStride(writer, ti_.tc),
                         "%s LDS read base" % ti_.tc)
  module.add(SMovB32(dst=sgpr(tmpSgpr), src=writer.ldsTotalSize, comment="scale: total LDS size for swap"))
  for ti_ in [tiA_, tiB_]:
    if ti_.oddTileScale:
      continue     # set up with its start parity below
    for i in range(len(ti_.sharedVgprLROffset)):
      vgprId     = ti_.sharedVgprLROffset[i]
      vgprSwapId = ti_.sharedVgprLROffsetSwap[i]
      module.add(VAddU32(dst=vgpr(vgprSwapId), src0=vgpr(vgprId), src1=sgpr(tmpSgpr), comment="scale%s: LR swap"%ti_.tc))
      module.add(VXorB32(dst=vgpr(vgprSwapId), src0=vgpr(vgprId), src1=vgpr(vgprSwapId), comment="scale%s: LR swap"%ti_.tc))
  writer.sgprPool.checkIn(tmpSgpr)
  for ti_ in [tiA_, tiB_]:
    if ti_.oddTileScale:
      module.add(_scaleGroupReadSetup(writer, ti_))
  return module


def common_uses_scale_address_override(kernel):
    return (mxopt.enabled(kernel, "k-loop-unroll") and kernel["NumThreads"] == kernel["WavefrontSize"]
            or mxopt.enabled(kernel, "AIHPBLAS-5999-compact-scales"))



def common_build_exact_read_offset(module, writer, tileInfo, colId, rowId, output):
  tc = tileInfo.tc
  bpeBits = int(8*tileInfo.bpe)
  tmpVgpr = writer.vgprPool.checkOut(2, tag="_grComputeOffset_legacy_tmpVgpr")
  colBytes = tmpVgpr + 1
  loadWidth = tileInfo.loadWidthGR
  module.add(VLShiftLeftB32(dst=vgpr(colBytes), shiftHex=hex(loadWidth.bit_length()-1), src=vgpr(colId), comment="scale col_id by load_width"))
  if (mxopt.enabled(writer.states.kernel, 'AIHPBLAS-5998-preshuffle', exclude_variants=('mt16',))
          and mxopt.aihpblas_5998_preshuffle.aihpblas_5998_preshuffle_can_build_weight_byte_offset(tc)
  ):
      mxopt.aihpblas_5998_preshuffle.aihpblas_5998_preshuffle_build_weight_byte_offset(
          colBytes,
          colId,
          module,
          rowId,
          tmpVgpr,
          writer,
      )
  elif tileInfo.isPreShuffled:
    # The GR enumeration covers one K-subtile at a time, so a row step is that
    # subtile's K-extent, not the whole DepthU window.  They are equal only when
    # localSubtileGrid[1] == 1.
    subIterKBytes = tileInfo.subIterKBytes
    module.add(VLShiftLeftB32(dst=vgpr(tmpVgpr), shiftHex=hex(subIterKBytes.bit_length()-1),
                              src=vgpr(rowId), comment="%s: rowId * subIterKBytes"%tc))
  elif tc=="B" and getattr(writer,"_mxfp8ExactEntry",False):
    module.add(VMulLOU32(dst=vgpr(tmpVgpr),src0=sgpr("StrideB1J"),src1=vgpr(rowId),comment="native exact B byte stride"))
  else:
    strideRef = "StrideA0I" if tc == 'A' else "StrideB1J"
    module.add(VMulLOU32(dst=vgpr(tmpVgpr), src0=sgpr(strideRef), src1=vgpr(rowId), comment="%s: rowId * stride"%tc))
    module.add(VLShiftLeftB32(dst=vgpr(tmpVgpr), shiftHex=hex(bpeBits.bit_length()-1), src=vgpr(tmpVgpr), comment="%s: rowId*stride*bpe"%tc))
    module.add(VLShiftRightB32(dst=vgpr(tmpVgpr), shiftHex=hex(3), src=vgpr(tmpVgpr), comment="to bytes"))
  module.add(VAddU32(dst=vgpr(output), src0=vgpr(colBytes), src1=vgpr(tmpVgpr), comment="%s: GR row_offset"%tc))
  writer.vgprPool.checkIn(tmpVgpr)


def common_uses_exact_read_offset(writer, tile_info):
    kernel = writer.states.kernel
    return (tile_info.tc == "A" and mxopt.enabled(kernel, "AIHPBLAS-5998-preshuffle", exclude_variants=('mt16',))
            or tile_info.tc == "B" and getattr(writer, "_mxfp8ExactEntry", False))


def common_can_advance_scale_panel(self, tensor):
    """Select the emit lr inc path."""
    return (getattr(self, "_mxfp8WholeK", False) or getattr(self, "_mxfp8Preloop", False)) and ((mxopt.enabled(
            self.kernel,
            'scale-preload',
        ) or mxopt.enabled(
            self.kernel,
            'AIHPBLAS-5999-compact-scales',
        )) and (mxopt.enabled(
            self.kernel,
            'scale-preload',
        ) and tensor in ('SA', 'SB') or (tensor == 'SA' and common_has_a_panel(self.kernel))))


def common_can_skip_scale_pointer_updates(self, tensor):
    """Select the emit gr inc path."""
    return (mxopt.enabled(
        self.kernel,
        'scale-preload',
    ) and tensor in ('SA', 'SB') or (tensor == 'SA' and common_has_a_panel(self.kernel))) and getattr(self, '_mxfp8WholeK', False)


def common_capture_entry_atom(atoms, module, writer=None):
    """Retain native address atoms for specialized entry and disjoint LDS stages."""
    atom = module.items()[-1]
    atoms.append(atom)
    if writer is not None:
        writer._mxfp8EntryGraAtom = atom


def common_exact_shape_k(kernel):
    """Exact-shape K table: Solution has runtime K, not a concrete problem size.

    DepthU/LoopIters describe one native tile, not the whole GEMM. The entry
    guards check this table's K before selecting the specialized schedule.
    """
    return {(1152, 2048): 5120}.get((kernel.get("MxDescriptorM"), kernel.get("MxDescriptorN")), {5120: 2048}.get(kernel.get("MxDescriptorM", 4096), 1280))


def common_k_stages(kernel):
    return common_exact_shape_k(kernel)//256


def common_scale_bytes(kernel):
    return common_exact_shape_k(kernel)//32


def common_has_eight_stage_schedule(kernel):
    """M5120 selects the eight-stage exact owner."""
    return kernel.get("MxDescriptorM", 4096) == 5120


def common_has_extended_n32_output(kernel):
    """M5120/M8192 use the extended N32 output geometry."""
    return kernel.get("MxDescriptorM", 4096) in (5120, 8192)


def common_has_n128_output(kernel):
    """N128 selects two cooperative token strips."""
    return kernel.get("MxDescriptorN", 32) == 128


def common_has_n32_output(kernel):
    """N32 selects the single token strip."""
    return kernel.get("MxDescriptorN", 32) == 32


def common_has_double_n32_grid(kernel):
    """M8192 selects the doubled feature grid."""
    return kernel.get("MxDescriptorM", 4096) == 8192


def common_has_single_n32_grid(kernel):
    """M4096 selects the original feature grid."""
    return kernel.get("MxDescriptorM", 4096) == 4096


def common_uses_two_wave_layout(kernel):
    """Extended N32 owners and N128 share wave-local addresses and stores."""
    return common_has_extended_n32_output(kernel) or common_has_n128_output(kernel)


def common_mt128_panel_wave(writer, module, destination):
    """Use scalar wave geometry for the exact four-wave native entry."""
    if variant(writer.states.kernel, 'specialized-prologue') != 'mt128':
        return False
    module.add(SLShiftRightB32(dst=sgpr(destination), src=sgpr('LocalWriteBaseAddrB'), shiftHex=10))
    module.add(SAndB32(dst=sgpr(destination), src0=3, src1=sgpr(destination)))
    return True


def common_has_mt128_n32_tile(kernel):
    """Shared 128-by-32 macro tile with four wavefronts."""
    return kernel['MacroTile0'] == 128 and kernel['MacroTile1'] == 32 and kernel['NumThreads'] == 256

def common_mt16_config(kernel):
    pt = kernel['ProblemType']
    return (tuple(kernel['ISA']) == (9, 5, 0) and kernel['UseSubtileImpl']
        and kernel['MatrixInstruction'] == [16, 16, 128, 1]
        and kernel['MIWaveTile'] == [1, 1] and kernel['MIWaveGroup'] == [1, 1]
        and kernel['DepthU'] == 1024 and kernel['LocalSplitU'] == 1
        and kernel['GlobalSplitU'] == 1 and kernel['TileProcessingStrategy'] == 'None'
        and kernel['GlobalSplitUAlgorithm'] == 'MultipleBuffer'
        and kernel['PrefetchGlobalRead'] == 2 and kernel['PrefetchLocalRead'] == 1
        and kernel['DirectToLdsA'] and kernel['DirectToLdsB']
        and kernel['WavefrontSize'] == 64 and kernel['NumThreads'] == 64
        and kernel['GlobalReadVectorWidthA'] == kernel['GlobalReadVectorWidthB'] == 16
        and kernel['UnrollMajorLDSA'] and kernel['UnrollMajorLDSB']
        and kernel['TransposeLDS'] == 1 and not kernel['StoreRemapVectorWidth']
        and not kernel['SourceSwap'] and not kernel['MIArchVgpr']
        and kernel.get('MxDescriptorM') in (1152, 1792)
        and kernel.get('MxDescriptorN') == 32 and not kernel['ActivationFuncCall']
        and pt['TransposeA'] and not pt['TransposeB']
        and pt['Batched'] and pt['StridedBatched'] and pt['UseBias'] == 1
        and pt['UseScaleAB'] == 'Scalar' and pt['UseScaleAlphaVec'] == 1
        and pt['SupportUserArgs'] and str(pt['ActivationType']).lower() == 'hipblaslt_all'
        and pt['DataType'].isFloat8() and pt['DestDataType'].isBFloat16()
        and pt['ComputeDataType'].isSingle() and pt['MXBlockA'] == pt['MXBlockB'] == 32
        and pt['MXBlockFreeA'] == pt['MXBlockFreeB'] == 1)





def common_mt16_load_activation(tile, kernel=None):
    groups = []
    stage = (tile % 2) * 34816
    for index in range(16):
        group = Module('MT16 activation request')
        group.add(SMovB32(dst=mgpr(0),src=stage+16384+(index//2)*1920+(index%2)*1024))
        group.add(SNop(0))
        group.add(BufferLoadB128(dst=None,vaddr=vgpr(7+index%2),saddr=sgpr(64,4),soffset=0,
            mubuf=MUBUFModifiers(offen=True,lds=True,offset12=(index//2)*128)))
        if index == 15:
            group.add(SAddU32(dst=sgpr(64),src0=sgpr(64),src1=1024))
            group.add(SAddCU32(dst=sgpr(65),src0=sgpr(65),src1=0))
        groups.append(group)
    for srd,address,origin in [(68,13,32768),(72,17,33792)]:
        if srd == 68 and kernel and mxopt.aihpblas_5999_compact_scales.aihpblas_5999_compact_scales_fixed_variant(kernel):
            continue
        group = Module('MT16 aligned scale request')
        group.add(SMovB32(dst=mgpr(0),src=stage+origin))
        group.add(SNop(0))
        group.add(BufferLoadB128(dst=None,vaddr=vgpr(address),saddr=sgpr(srd,4),soffset=0,
            mubuf=MUBUFModifiers(offen=True,lds=True)))
        group.add(SAddU32(dst=sgpr(srd),src0=sgpr(srd),src1=1024))
        group.add(SAddCU32(dst=sgpr(srd+1),src0=sgpr(srd+1),src1=0))
        groups.append(group)
    return groups


def common_mt16_scales(module, tile, kernel=None):
    stage = (tile % 2) * 34816
    compact = kernel and mxopt.aihpblas_5999_compact_scales.aihpblas_5999_compact_scales_fixed_variant(kernel)
    if compact:
        mxopt.aihpblas_5999_compact_scales.aihpblas_5999_compact_scales_mt16_read(module, tile)
    for index in range(4):
        if not compact:
            module.add(DSLoadB32(dst=vgpr(24+index),src=vgpr(15),ds=DSModifiers(offset=stage+index*256)))
        module.add(DSLoadB32(dst=vgpr(28+index),src=vgpr(19),ds=DSModifiers(offset=stage+index*256)))
    module.add(SWaitCnt(dscnt=0))
    for index in range(4):
        if compact:
            mxopt.aihpblas_5999_compact_scales.aihpblas_5999_compact_scales_mt16_extract(module, index)
        else:
            module.add(VPermB32(dst=vgpr(24+index),src0=vgpr(24+index),src1=vgpr(24+index),src2=vgpr(14)))
        module.add(VPermB32(dst=vgpr(28+index),src0=vgpr(28+index),src1=vgpr(28+index),src2=vgpr(18)))


def common_mt16_local_read(module, tile, group, register_weights):
    stage = (tile % 2) * 34816
    if not register_weights:
        for half in range(2):
            module.add(DSLoadB128(dst=vgpr(64+group*8+half*4,4),src=vgpr(61),
                ds=DSModifiers(offset=stage+(group*2+half)*1024)))
    for half in range(2):
        module.add(DSLoadB128(dst=vgpr(192+group*8+half*4,4),src=vgpr(9 if half==0 else 11),
            ds=DSModifiers(offset=stage+group*2048)))


def common_mt16_mfma(module, tile, group, register_weights):
    weight = 64 + (tile%2)*64 if register_weights else 64
    module.add(MXMFMAInstruction(instType=InstType.INST_F8,accType=InstType.INST_F32,variant=[16,16,128,1],
        acc=accvgpr(0,4),a=vgpr(weight+group*8,8),b=vgpr(192+group*8,8),acc2=accvgpr(0,4),
        mxsa=vgpr(24+group//2),mxsb=vgpr(28+group//2),
        vop3=VOP3PModifiers(op_sel=[0,0],op_sel_hi=[group%2,group%2])))


def common_mt16_loop(writer, kernel, weight_requests, register_weights):
    module = Module('MXFP8 MT16 fixed-DU owner')
    unsupported = Label(writer.labels.getNameInc('MxoptMt16Unsupported'),'')
    for register,value in [('ArgType',0),('GSU',1),('SizeJ',32),('SizeK',1),
            ('SizeL',5120),('StrideA0I',5120),('StrideB1J',5120)]:
        module.add(SCmpEQU32(src0=sgpr(register),src1=value))
        module.add(SCBranchSCC0(labelName=unsupported.getLabelName()))
    # Registers above v63 are disjoint from all native entry resources.
    assert writer.vgprPool.size() <= 64, writer.vgprPool.size()
    writer.vgprPool.add(64,192,'MT16 operand banks')
    lease = writer.vgprPool.checkOutAligned(192,64,tag='MT16 operand banks',preventOverflow=False)
    assert lease == 64, lease
    module.add(VLShiftLeftB32(dst=vgpr(1),src=vgpr('Serial'),shiftHex=4))
    if not register_weights:
        module.add(VMovB32(dst=vgpr(61),src=vgpr(1)))
    module.add(SMovB32(dst=sgpr(62),src=16384))
    for index in range(4):
        module.add(VAccvgprWriteB32(dst=accvgpr(index),src=0))
    requests=[]
    if mxopt.aihpblas_5999_compact_scales.aihpblas_5999_compact_scales_fixed_variant(kernel):
        mxopt.aihpblas_5999_compact_scales.aihpblas_5999_compact_scales_mt16_panel(writer, module, kernel)
        requests.append(('SA',0))
    def issue(groups, kind, tile, destination=module):
        for group in groups:
            destination.add(group)
            requests.append((kind,tile))
    for tile in range(2):
        groups=weight_requests(writer,kernel,tile)
        issue(groups,'W',tile)
        issue(common_mt16_load_activation(tile,kernel),'B',tile)
    for tile in range(5):
        module.addComment0('consume K tile '+str(tile))
        last=max(index for index,request in enumerate(requests) if request[1]==tile)
        module.add(SWaitCnt(vlcnt=min(62,len(requests)-1-last)))
        module.add(SBarrier())
        weights=weight_requests(writer,kernel,tile+2) if tile+2<5 else []
        activation=common_mt16_load_activation(tile+2,kernel) if tile+2<5 else []
        if mxopt.variant(kernel,'copy-issue-order') == 'mt16':
            mxopt.copy_issue_order.copy_issue_order_mt16_body(module,kernel,tile,weights,activation,requests)
            continue
        common_mt16_scales(module,tile,kernel)
        common_mt16_local_read(module,tile,0,register_weights)
        common_mt16_local_read(module,tile,1,register_weights)
        for group in range(8):
            issue([request for index,request in enumerate(activation) if index*8//len(activation)==group], 'B',tile+2)
            module.add(SWaitCnt(dscnt=(2 if register_weights else 4) if group<7 else 0))
            common_mt16_mfma(module,tile,group,register_weights)
            if group+2<8:
                common_mt16_local_read(module,tile,group+2,register_weights)
            refill=weights[group*2:(group+1)*2]
            if refill:
                module.add(SNop(7)); module.add(SNop(7))
                issue(refill,'W',tile+2)
        module.add(SNop(7)); module.add(SNop(7))
    module.add(SBranch(labelName='label_Summation_End_0'))
    module.add(unsupported)
    module.add(SEndpgm(comment='Preshuffled weights cannot enter the plain fallback'))
    writer.vgprPool.checkIn(lease)
    return module

def common_has_n2048_tile(kernel):
    """Exact four-wave 128-by-96 MXFP8 TN configuration, including its supported native features."""
    pt = kernel['ProblemType']
    return (kernel.get("MxDescriptorM") == 1152 and kernel.get("MxDescriptorN") == 2048
            and kernel.get('MIWaveTile') == [2,6] and kernel.get('MIWaveGroup') == [4,1]
            and kernel['DepthU'] == 256 and tuple(kernel['ISA']) == (9,5,0)
            and kernel['UseSubtileImpl'] and kernel['MatrixInstruction'] == [16,16,128,1]
            and kernel['PrefetchGlobalRead'] == 2 and kernel['PrefetchLocalRead'] == 0
            and kernel['LocalSplitU'] == 1 and kernel['GlobalSplitU'] == 0
            and kernel['TileProcessingStrategy'] == 'StreamK' and kernel['WorkAssignment'] == 'StaticGrid'
            and kernel['DirectToLdsA'] and kernel['DirectToLdsB']
            and not kernel['SourceSwap'] and not kernel['MIArchVgpr'] and not kernel['ActivationFuncCall']
            and pt['TransposeA'] and not pt['TransposeB']
            and pt['DataType'].isFloat8() and pt['DestDataType'].isBFloat16()
            and pt['ComputeDataType'].isSingle() and pt['MXBlockA'] == pt['MXBlockB'] == 32
            and pt['MXBlockFreeA'] in (1,32) and pt['MXBlockFreeB'] == 1)


def common_splitk128_fresh_store_guards(writer, emit, fallback):
    if hasattr(writer,"_mxoptSplitKStoreEligibility"):
        with writer.allocTmpSgpr(1,tag="mxopt saved store eligibility") as lease:
            emit(f"v_readfirstlane_b32 {sgpr(lease.idx)}, v{writer._mxoptSplitKStoreEligibility}")
            emit(f"s_cmp_eq_u32 {sgpr(lease.idx)}, 0")
            emit(f"s_cbranch_scc0 {fallback}")
        return
    # Generic StreamK setup aliases Beta with the partial index and overwrites
    # optional pointers with masks. Read the original ABI values for late gates.
    with writer.allocTmpSgpr(2, alignment=2, tag="mxopt original store eligibility") as lease:
        s = lease.idx
        emit(f"s_and_b32 s{s}, s[sgprArgType], 255")
        emit(f"s_cmp_eq_u32 s{s}, 2")
        emit(f"s_cbranch_scc1 {fallback}")
        for offset, width in ((176,2),(184,2),(116,1),(208,1)):
            suffix = "x2" if width == 2 else ""
            emit(f"s_load_dword{suffix} {sgpr(s,width)}, s[sgprKernArgAddress:sgprKernArgAddress+1], {offset}")
            emit("s_waitcnt lgkmcnt(0)")
            emit(f"s_cmp_eq_u{32*width} {sgpr(s,width)}, 0")
            emit(f"s_cbranch_scc0 {fallback}")




def common_mt256_config(kernel):
    """The four-wave descriptor M25600/N8192/K6144 direct-to-LDS owner."""
    pt = kernel['ProblemType']
    return (tuple(kernel['ISA']) == (9, 5, 0) and kernel['UseSubtileImpl']
            and kernel.get('TileProcessingStrategy') == 'StreamK'
            and kernel.get('WorkAssignment') == 'StaticGrid'
            and kernel.get('LocalSplitU') == 1 and kernel.get('NumThreads') == 256
            and kernel.get('UnrollMajorLDSA') and kernel.get('UnrollMajorLDSB')
            and not kernel.get('MIArchVgpr') and not kernel.get('ActivationFuncCall')
            and pt['DataType'].isFloat8() and pt['DestDataType'].isBFloat16()
            and pt['ComputeDataType'].isSingle()
            and pt['MXBlockA'] == pt['MXBlockB'] == 32
            and pt['MXBlockFreeA'] == pt['MXBlockFreeB'] == 1
            and pt['TransposeA'] and not pt['TransposeB']
            and kernel.get('StoreVectorWidth') == 4
            and kernel.get('WavefrontSize') == 64
            and not kernel.get('SourceSwap')
            and kernel.get('GlobalReadVectorWidthA') == kernel.get('GlobalReadVectorWidthB') == 16
            and kernel.get('MxDescriptorM') == 25600
            and kernel.get('MxDescriptorN') == 8192
            and kernel.get('MxDescriptorK') == 6144
            and (kernel.get('MatrixInstruction') == [16,16,128,1,1,8,8,2,2]
                 or (kernel.get('MatrixInstruction') == [16,16,128,1]
                     and kernel.get('MIWaveTile') == [8,8]
                     and kernel.get('MIWaveGroup') == [2,2]))
            and kernel.get('DepthU') == 128
            and kernel.get('PrefetchGlobalRead') == 2
            and kernel.get('PrefetchLocalRead') == 0
            and kernel.get('DirectToLdsA') and kernel.get('DirectToLdsB'))


def common_n32_splitk_parts(kernel):
    """Split count shared by N32 mapping, ring entry and peer reduction."""
    return 5 if mxopt.variant(kernel,"five-way-split-k") == "n32" else 4


def common_n32_splitk_grid(kernel):
    """Pad the eight-XCD owner grid only for split-K tile colocation."""
    tiles = kernel["MxDescriptorM"]//32
    if mxopt.splitk_xcd_colocation.splitk_xcd_colocation_n32_gate(kernel):
        tiles = (tiles+7)//8*8
    return tiles*common_n32_splitk_parts(kernel)


def common_splitk128_loaded_store_guards(writer, emit, fallback):
    for name in ("AddressBias", "AddressScaleAlphaVec"):
        emit(f"s_cmp_eq_u64 {sgpr(writer.sgprs[name],2)}, 0")
        emit(f"s_cbranch_scc0 {fallback}")
    for name in ("Beta", "ActivationType"):
        emit(f"s_cmp_eq_u32 {sgpr(writer.sgprs[name])}, 0")
        emit(f"s_cbranch_scc0 {fallback}")

