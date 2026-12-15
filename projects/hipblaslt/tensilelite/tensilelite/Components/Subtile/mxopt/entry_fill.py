# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Native entry-fill emission hooks."""

from rocisa.code import RegSet
from rocisa.container import sgpr
from rocisa.instruction import BufferLoadB128, SAddCU32, SAddU32, SLShiftRightB32, SMovB32, SMovB64, SMulI32, SSubBU32, SSubU32
from tensilelite.Components.Subtile import mxopt
from tensilelite.Components.Subtile.SubtileGREmit import Module, VAndB32, VLShiftRightB32, _addPreShuffleCorrectionToGROffsets, _grComputeAllOffsets_legacy, _grComputeRowPartition_legacy, _grComputeSubtileOffsets_legacy, _grComputeSubtileOffsets_tlu, _grRowTiling, _grSwizzleColIds, _graTileAssignment_rowMajorSingle, _graTileAssignment_tlu, _isGRTLU1, vgpr


from tensilelite.Components.Subtile.SubtileGeometry import sharedSwizzleBpe
from tensilelite.Components.Subtile.mxopt.common import common_lds_offset
from tensilelite.Components.Subtile.mxopt.common import common_build_scale_panels
from tensilelite.Components.Subtile.mxopt.common import common_stage_stride

def entry_fill_capture_entry_tile_assignment(kernel, self):
    # Import cycle: kernel writer -> mxopt hooks -> kernel writer.
    from tensilelite.KernelWriter import graTileAssignment
    self._mxfp8ExactEntry=True
    self._mxfp8AcceptedGraAtom=graTileAssignment(self,kernel)
    self._mxfp8ExactEntry=False

def entry_fill_reject_missing_specialized_epilogue(printRejectionReason, state):
    # Import cycle: Solution -> mxopt.common -> Solution.
    from tensilelite.SolutionStructs.Solution import reject
    reject(state,printRejectionReason,"entry-fill requires specialized-epilogue")
    return True



def entry_fill_restore_activation_strip_offset(module, writer):
    # Hardware WG input and the native B strip offset share a slot.
    # The saved WG has now been consumed; restore the native strip offset.
    _grComputeSubtileOffsets_legacy(writer,module,writer.states.b.tileInfo)

def entry_fill_load_entry_activation_tiles(bad, kernel, module, mt0, n128, off, rawWg, writer):
    writer._mxfp8EntrySavedWg=writer.sgprs['WorkGroup0']
    module.add(SMovB32(dst=sgpr(writer._mxfp8EntrySavedWg),src=sgpr(rawWg)))
    if mt0==16:
        module.add(SLShiftRightB32(dst=sgpr(bad),shiftHex=1,src=sgpr(writer._mxfp8EntrySavedWg)))
    else:
        if n128:
            mxopt.specialized_prologue.specialized_prologue_map_n128(kernel,module,writer._mxfp8EntrySavedWg,bad,off)
        else:module.add(SMovB32(dst=sgpr(bad),src=sgpr(writer._mxfp8EntrySavedWg)))
    module.add(SMulI32(dst=sgpr(bad),src0=sgpr(bad),src1=mxopt.common.common_scale_bytes(kernel)))
    module.add(SAddU32(dst=sgpr(writer.sgprs['SrdMXSA']),src0=sgpr(writer.sgprs['AddressMXSA']),src1=sgpr(bad)))
    module.add(SAddCU32(dst=sgpr(writer.sgprs['SrdMXSA']+1),src0=sgpr(writer.sgprs['AddressMXSA']+1),src1=0))
    module.add(SMovB32(dst=sgpr(writer.sgprs['SrdMXSA']+2),src=mxopt.common.common_scale_bytes(kernel)))
    module.add(SMovB32(dst=sgpr(writer.sgprs['SrdMXSA']+3),src='Srd127_96'))
    module.add(SMovB64(dst=sgpr(writer.sgprs['SrdMXSB'],2),src=sgpr(writer.sgprs['AddressMXSB'],2)))
    if n128:
        module.add(SMulI32(dst=sgpr(off),src0=sgpr('WorkGroup1'),src1=2560))
        module.add(SAddU32(dst=sgpr(writer.sgprs['SrdMXSB']),src0=sgpr(writer.sgprs['SrdMXSB']),src1=sgpr(off)))
        module.add(SAddCU32(dst=sgpr(writer.sgprs['SrdMXSB']+1),src0=sgpr(writer.sgprs['SrdMXSB']+1),src1=0))
    module.add(SMovB32(dst=sgpr(writer.sgprs['SrdMXSB']+2),src=2560 if n128 else mxopt.common.common_exact_shape_k(kernel)))
    module.add(SMovB32(dst=sgpr(writer.sgprs['SrdMXSB']+3),src='Srd127_96'))
    module.add(common_build_scale_panels(writer,kernel))
    module.add(SMovB64(dst=sgpr(writer.sgprs['SrdB'],2),src=sgpr(writer.sgprs['AddressB'],2)))
    if n128:
        module.add(SMulI32(dst=sgpr(off),src0=sgpr('WorkGroup1'),src1=81920))
        module.add(SAddU32(dst=sgpr(writer.sgprs['SrdB']),src0=sgpr(writer.sgprs['SrdB']),src1=sgpr(off)))
        module.add(SAddCU32(dst=sgpr(writer.sgprs['SrdB']+1),src0=sgpr(writer.sgprs['SrdB']+1),src1=0))
    module.add(SMovB32(dst=sgpr(writer.sgprs['SrdB']+2),src=80896 if n128 else 31*mxopt.common.common_exact_shape_k(kernel)+256))
    module.add(SMovB32(dst=sgpr(writer.sgprs['SrdB']+3),src='Srd127_96'))
    if mxopt.common.common_has_single_n32_grid(kernel) and not n128:
        module.add(SMovB32(dst=sgpr('LocalWriteBaseAddrB'),src=common_lds_offset(writer, 'B')))
    if mxopt.enabled(
        kernel,
        'preshuffle-to-registers',
    ): mxopt.preshuffle_to_registers.preshuffle_to_registers_set_activation_strip_offsets(
            module,
            writer,
        )
    else:
        module.add(writer._mxfp8AcceptedGraAtom)
    writer._mxfp8EntryBModule=Module('native early interleaved window requests')
    module.add(writer._mxfp8EntryBModule)
    module.add(SMovB32(dst=sgpr(rawWg),src=sgpr(writer._mxfp8EntrySavedWg)))

def entry_fill_retain_entry_activation_reads(em, self, tile):
    self.writer._mxfp8NativeEntryB.setdefault(tile,[]).extend(em.instructions)

def entry_fill_fill_entry_weight_window(kernel, writer):
    if mxopt.variant(kernel, "entry-fill") == "splitk128":
        return
    savedRequests=list(writer._mxfp8PreloadedRequests)
    prefix=(12 if mxopt.common.common_has_n128_output(kernel) and mxopt.enabled(kernel, "prefetch-lookahead") else 8)+3
    writer._mxfp8PreloadedRequests=savedRequests[:prefix]
    m=writer._mxfp8EntryBModule
    m.add(RegSet('s','sgprSrdB',writer.sgprs['SrdB']))
    with writer.allocTmpSgpr(5,alignment=4,tag='mxfp8RemainingEntryWeights') as st:
        assert not st.idx <= writer._mxfp8EntrySavedWg < st.idx+5
        if mxopt.enabled(kernel, 'prefetch-lookahead') and mxopt.prefetch_lookahead.prefetch_lookahead_can_front_weight_tiles(kernel):
            mxopt.prefetch_lookahead.prefetch_lookahead_fill_interleaved_weight_tiles(kernel, m, st, -1, writer)
        for tile in range(2):
            if tile:
                m.add(SAddU32(dst=sgpr('SrdB'),src0=sgpr('SrdB'),src1=256))
                m.add(SAddCU32(dst=sgpr('SrdB+1'),src0=sgpr('SrdB+1'),src1=0))
                m.add(SAddU32(dst=sgpr('LocalWriteBaseAddrB'),src0=sgpr('LocalWriteBaseAddrB'),src1=common_stage_stride(writer, 'B')))
            for inst in writer._mxfp8NativeEntryB[tile]:
                m.add(inst)
                if isinstance(inst,BufferLoadB128):
                    writer._mxfp8PreloadedRequests.append(writer._mxfp8Requests[id(inst)][1])
            if mxopt.enabled(kernel, 'prefetch-lookahead'):
                mxopt.prefetch_lookahead.prefetch_lookahead_fill_interleaved_weight_tiles(kernel, m, st, tile, writer)
    writer._mxfp8PreloadedRequests.extend(savedRequests[prefix:])
    m.add(SSubU32(dst=sgpr('SrdB'),src0=sgpr('SrdB'),src1=256))
    m.add(SSubBU32(dst=sgpr('SrdB+1'),src0=sgpr('SrdB+1'),src1=0))
    m.add(SSubU32(dst=sgpr('LocalWriteBaseAddrB'),src0=sgpr('LocalWriteBaseAddrB'),src1=common_stage_stride(writer, 'B')))


def entry_fill_validate_dependencies(printRejectionReason, state):
    if mxopt.variant(state, "entry-fill") == "splitk128":
        return False
    """Select the reject missing specialized epilogue path."""
    return (mxopt.enabled(
        state,
        'entry-fill',
    ) and (not mxopt.enabled(
        state,
        'specialized-epilogue',
    ))) and mxopt.entry_fill.entry_fill_reject_missing_specialized_epilogue(
            printRejectionReason,
            state,
        )



def entry_fill_build_tile_assignment(writer, kernel):
  module = Module()
  module.addComment0("GR Offset Calculation for Subtile Based Tiling")
  tileInfoA = writer.states.a.tileInfo
  tileInfoB = writer.states.b.tileInfo
  aTLU1 = _isGRTLU1(tileInfoA)
  bTLU1 = _isGRTLU1(tileInfoB)
  # TLU=1 (NT / free-dim contiguous): each lane's 128-bit buffer_load grabs a
  # full free-dim strip (M for A, N for B) at one K row; lanes walk K. Offset
  # addressing is a pure K-stride ramp, so it does not use the row-major
  # colId/rowId/bank-swizzle machinery below.
  if aTLU1 and bTLU1:
    module.add(_graTileAssignment_tlu(writer, kernel, tileInfoA))
    module.add(_graTileAssignment_tlu(writer, kernel, tileInfoB))
    _grComputeSubtileOffsets_tlu(writer, module, tileInfoA)
    _grComputeSubtileOffsets_tlu(writer, module, tileInfoB)
    return module
  # NN / TT: exactly one operand is free-dim contiguous. The two emitters share
  # no state, so run each tensor through the one matching its own layout. The
  # row-major path below interleaves A and B (it derives colIdB from colIdA), so
  # the odd operand out gets the single-tensor variant instead.
  if aTLU1 or bTLU1:
    for ti, isTLU1 in ((tileInfoA, aTLU1), (tileInfoB, bTLU1)):
      if isTLU1:
        module.add(_graTileAssignment_tlu(writer, kernel, ti))
        _grComputeSubtileOffsets_tlu(writer, module, ti)
      else:
        _graTileAssignment_rowMajorSingle(writer, kernel, module, ti)
        _grComputeSubtileOffsets_legacy(writer, module, ti)
    return module
  wavesize = kernel["WavefrontSize"]
  loadWidth = tileInfoA.loadWidthGR
  blockSize, numRowsPerLDSBanks = _grRowTiling(writer, tileInfoA)
  tmpVgpr = writer.vgprPool.checkOut(7, tag="_graTileAssignment_legacy_tmpVgpr")
  colIdA = tmpVgpr
  colIdB = tmpVgpr + 1
  rowId = tmpVgpr + 2
  rowOffsetA = tmpVgpr + 3
  rowOffsetB = tmpVgpr + 4
  waveId = tmpVgpr + 5
  laneId = tmpVgpr + 6
  module.add(VLShiftRightB32(dst=vgpr(waveId), shiftHex=hex(wavesize.bit_length()-1), src=vgpr("Serial"), comment="Wave Id"))
  module.add(VAndB32(dst=vgpr(laneId), src0=vgpr("Serial"), src1=wavesize-1, comment=""))
  module.add(VAndB32(dst=vgpr(colIdA), src0=vgpr("Serial"), src1=(blockSize-1), comment="get col_id in wave for %uB load"%loadWidth))
  # Without a pre-shuffled tensor the swizzle derives colIdB from colIdA, so only
  # seed it separately when one of the two skips the swizzle.
  if tileInfoA.isPreShuffled or tileInfoB.isPreShuffled:
    module.add(VAndB32(dst=vgpr(colIdB), src0=vgpr("Serial"), src1=(blockSize-1), comment="colIdB base"))
  module.add(VLShiftRightB32(dst=vgpr(rowId), shiftHex=hex(blockSize.bit_length()-1), src=vgpr(laneId), comment="row id within wave"))
  # A pre-shuffled tensor already carries the host's layout, so it must not be
  # swizzled again; pass only the tensors that still need it.
  swizzlePairs = [(t, c) for t, c in ((tileInfoA, colIdA), (tileInfoB, colIdB))
                  if not t.isPreShuffled]
  swizzleBpe = tileInfoB.bpe if tileInfoA.isPreShuffled else sharedSwizzleBpe(tileInfoA)
  if swizzlePairs:
    _grSwizzleColIds(module, kernel, writer, swizzlePairs,
                     blockSize, numRowsPerLDSBanks, laneId, waveId, swizzleBpe)
  if not getattr(writer,"_mxfp8ExactEntry",False):
    _grComputeRowPartition_legacy(module, kernel, writer, tileInfoA, waveId, rowOffsetA, forGlobal=True)
  _grComputeRowPartition_legacy(module, kernel, writer, tileInfoB, waveId, rowOffsetB, forGlobal=True)
  if not getattr(writer,"_mxfp8ExactEntry",False):
    _grComputeAllOffsets_legacy(module, writer, tileInfoA, colIdA, rowId, rowOffsetA, swizzleBpe)
  _grComputeAllOffsets_legacy(module, writer, tileInfoB, colIdB, rowId, rowOffsetB, swizzleBpe)

  for tile, rowOff in ((tileInfoA, rowOffsetA), (tileInfoB, rowOffsetB)):
    if tile.isPreShuffled:
      _addPreShuffleCorrectionToGROffsets(module, writer, kernel, tile, rowOff)

  writer.vgprPool.checkIn(tmpVgpr)
  if not getattr(writer,"_mxfp8ExactEntry",False):
    _grComputeSubtileOffsets_legacy(writer, module, tileInfoA)
  _grComputeSubtileOffsets_legacy(writer, module, tileInfoB)
  return module


def entry_fill_is_capturing_assignment(writer):
    return getattr(writer, "_mxfp8ExactEntry", False)


def entry_fill_skip_entry_address_atom_applies(atom, writer):
    """Select skip entry address atom for this schedule."""
    return atom is writer._mxfp8EntryGraAtom


def entry_fill_splitk128_activation_first(groups):
    """Fill B/scales through stage 2 before issuing the third weight tile."""
    # Four preshuffled weight requests lead the native groups.
    return groups[4:] + groups[:4]
