# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

################################################################################
# LR (local read) emit and alloc dispatch.
#
# singledispatch over LR tag sentinels (LRTag_1x2, LRTag_TLU1, etc.).
# ABLRTile calls these via self.config.tag as the dispatch key.
#
# Structure:
#   1. Dispatch bases       — @singledispatch declarations
#   2. Implementations      — logic functions decorated with @register
################################################################################

from functools import singledispatch
from math import prod

from rocisa.code import Module
from rocisa.container import DSModifiers, EXEC, vgpr, sgpr
from rocisa.enum import RegisterType
from rocisa.instruction import (
    DSLoadB64,
    DSLoadB128,
    DSLoadB64TrB4,
    SMovB32, SMovB64,
    VAddU32, VAndB32, VBfeU32, VMovB32, VOrB32, VXorB32,
    VLShiftLeftB32, VLShiftRightB32,
    VMulLOU32, VMulU32U24, VPermlane16SwapB32,
)

from .SubtileGeometry import (
    LRTag_1x1, LRTag_1x2, LRTag_TLU1, sharedSwizzleBpe,
)
from .SubtileLsu import (emitAddLsuVgprOffset, ldsGroupStride, lsuEnabled,
                         wavesPerLsuGroup)
from .SubtileFp6Cachelines import KSTEP_BYTES, LANE_BYTES, CACHELINE_BYTES, OPERAND_READS, READ_BYTES, UNIT_BYTES
from .SubtileScaleEmit import emitScaleLRLDSSwap
from .SubtileTLUSwizzle import selectTLUSwizzle, selectTLUColScatter, stripStrideBytes


################################################################################
# 1. Dispatch bases
################################################################################

@singledispatch
def _emitLocalReadOffset(tag, tile, ti, writer, kernel):
  raise NotImplementedError(f"emitLocalReadOffset not implemented for {type(tag).__name__}")

@singledispatch
def _emitLocalRead(tag, tile, ti, writer, kernel):
  raise NotImplementedError(f"emitLocalRead not implemented for {type(tag).__name__}")

@singledispatch
def _allocLROffsetRegisters(tag, tile, ti, writer, kernel):
  raise NotImplementedError(f"allocLROffsetRegisters not implemented for {type(tag).__name__}")

@singledispatch
def _deallocLROffsetRegisters(tag, tile, ti, writer, kernel):
  raise NotImplementedError(f"deallocLROffsetRegisters not implemented for {type(tag).__name__}")

@singledispatch
def _emitLRDTLInit(tag, tile, ti, writer, kernel):
  raise NotImplementedError(f"emitLRDTLInit not implemented for {type(tag).__name__}")

@singledispatch
def _emitLRLDSBufferSwap(tag, tile, ti, writer, kernel):
  raise NotImplementedError(f"emitLRLDSBufferSwap not implemented for {type(tag).__name__}")

# Stubs for tags not yet implemented.
_stub = lambda tag, tile, ti, writer, kernel: None
_emitLocalReadOffset.register(LRTag_TLU1)(_stub)
_emitLocalRead.register(LRTag_TLU1)(_stub)


################################################################################
# Helpers
################################################################################

def _setExecMask(module, writer, maskLo, maskHi):
  """Set EXEC mask to a 64-bit immediate value."""
  tmpSgpr = writer.sgprPool.checkOutAligned(2, 2, "setExecMask tmpSgpr", False)
  module.add(SMovB32(dst=sgpr(tmpSgpr), src=hex(maskLo), comment="exec mask lo"))
  module.add(SMovB32(dst=sgpr(tmpSgpr+1), src=hex(maskHi), comment="exec mask hi"))
  module.add(SMovB64(dst=EXEC(), src=sgpr(tmpSgpr, 2), comment="Set exec mask"))
  writer.sgprPool.checkIn(tmpSgpr)

setExecMask = _setExecMask


################################################################################
# 2. Implementations
################################################################################

# --- LR offset emit (TLU=0) --------------------------------------------------

@_emitLocalReadOffset.register(LRTag_1x1)
@_emitLocalReadOffset.register(LRTag_1x2)
def _emitLROffset_TLU0(tag, tile, ti, writer, kernel):
  """LR offset for row-major (TLU=0) subtile with swizzling.

  Ported from legacy lraTileAssignment + _computeLROffset + _applyWavePartitionLROffset.
  Operates on a single tensor component (A or B).

  The LDS read layout uses MFMA register mapping:
    lane16      = laneId % instM    (M row within MMA tile)
    lane16Group = laneId // instM   (K column group)

  Steps:
    1. Compute lane16 and lane16Group from Serial.
    2. Apply rotation and swizzling to colOffset (de-swizzle to match GR's LDS layout).
    3. Compute rowOffset = lane16 * subIterKBytes.
    4. For each ds_read within the subtile: offset = (colOffset + advance) % blockSize * loadWidth + rowOffset.
    5. Apply wave partition offset (shift LR offsets by wave's LDS region).
  """
  return Module(f"LR Offset 1x2 ({ti.tc})")  # STUB


# --- LR alloc/dealloc (LRTag_1x2) -------------------------------------------

@_allocLROffsetRegisters.register(LRTag_TLU1)
def _allocLROffsetRegs_tlu(tag, tile, ti, writer, kernel):
  """Allocate LR offset registers for the free-dim contiguous (TLU=1) shape.

  One base, not one per read: the transpose read reaches every subtile of the
  strip from a single per-lane address through its immediate offset.
  """
  tile.sharedVgprLROffset = [writer.vgprPool.checkOut(1, tag="_allocLROffsetRegs_tlu_sharedVgprLROffset")]
  tile.sharedVgprLROffsetSwap = [writer.vgprPool.checkOut(1, tag="_allocLROffsetRegs_tlu_sharedVgprLROffsetSwap")]


@_allocLROffsetRegisters.register(LRTag_1x1)
@_allocLROffsetRegisters.register(LRTag_1x2)
def _allocLROffsetRegs_1x2(tag, tile, ti, writer, kernel):
  """Allocate LR offset registers for row-major (TLU=0) 1x2 subtile shape.

  Two register groups are allocated:

  1. sharedVgprLROffset[]: one VGPR per ds_read within a subtile.
     numLRPerSubtile = ceil(lrSubtileSize / (loadWidthLR * waveSize)).
     Each VGPR holds the per-lane byte offset into LDS for one ds_read_b128.

  2. sharedVgprLROffsetSwap[]: same count, used for double-buffering.
     While one set is in use for the current iteration's LR, the other
     holds pre-computed offsets for the next iteration.  None for a
     single-buffered operand.
  """
  tile.sharedVgprLROffset = []
  tile.sharedVgprLROffsetSwap = []
  for i in range(ti.numLRPerSubtile):
    tile.sharedVgprLROffset.append(writer.vgprPool.checkOut(1, tag="_allocLROffsetRegs_1x2_sharedVgprLROffset"))
    if not ti.singleLdsBuffer:
      tile.sharedVgprLROffsetSwap.append(writer.vgprPool.checkOut(1, tag="_allocLROffsetRegs_1x2_sharedVgprLROffsetSwap"))


@_deallocLROffsetRegisters.register(LRTag_1x1)
@_deallocLROffsetRegisters.register(LRTag_1x2)
@_deallocLROffsetRegisters.register(LRTag_TLU1)
def _deallocLROffsetRegs_1x2(tag, tile, ti, writer, kernel):
  """Deallocate LR offset registers."""
  if isinstance(tile.sharedVgprLROffset, list):
    for voff in tile.sharedVgprLROffset:
      writer.vgprPool.checkIn(voff)
    tile.sharedVgprLROffset = []
  if isinstance(tile.sharedVgprLROffsetSwap, list):
    for voff in tile.sharedVgprLROffsetSwap:
      writer.vgprPool.checkIn(voff)
    tile.sharedVgprLROffsetSwap = []


# --- LR load emit (LRTag_1x2) -----------------------------------------------

@_emitLocalRead.register(LRTag_1x1)
@_emitLocalRead.register(LRTag_1x2)
def _emitLR_1x2(tag, tile, ti, writer, kernel):
  return Module(f"LR Load 1x2 ({ti.tc})")  # STUB


# --- LR DTL init (LRTag_1x2) ------------------------------------------------

@_emitLRDTLInit.register(LRTag_1x1)
@_emitLRDTLInit.register(LRTag_1x2)
@_emitLRDTLInit.register(LRTag_TLU1)
def _emitLRDTLInit_1x2(tag, tile, ti, writer, kernel):
  return Module(f"LR DTL Init ({ti.tc})")  # STUB


# --- LR LDS buffer swap (LRTag_1x2) -----------------------------------------

@_emitLRLDSBufferSwap.register(LRTag_1x1)
@_emitLRLDSBufferSwap.register(LRTag_1x2)
@_emitLRLDSBufferSwap.register(LRTag_TLU1)
def _emitLRLDSSwap_1x2(tag, tile, ti, writer, kernel):
  """Toggle LR read offsets between double-buffer halves.

  XOR each sharedVgprLROffset with its swap mask to flip to the other buffer.
  A single-buffered operand has no swap masks.
  """
  module = Module()
  module.addComment0("Emit code to swap %s LR vgpr offsets"%ti.tc)
  for vOff, vSwap in zip(tile.sharedVgprLROffset, tile.sharedVgprLROffsetSwap):
    module.add(VXorB32(dst=vgpr(vOff), src0=vgpr(vOff), src1=vgpr(vSwap), comment=""))
  return module


################################################################################
# Legacy LR emit functions (moved from SubtileBasedKernel.py)
################################################################################

def _computeLROffset(module, tileInfo, colOffset, rowOffset, swizzled):
  tc = tileInfo.tc
  subIterKBytes = tileInfo.subIterKBytes
  loadWidth = tileInfo.loadWidthLR
  numMFMACols = int(tileInfo.mmaTileShape[1] * tileInfo.bpe) // loadWidth  # TN case only
  # Without LDS swizzling (e.g. TDM), the full DepthU tile is contiguous in LDS,
  # so the K-row is depthUBytes wide.  With swizzling, GR writes individual
  # subtile K-groups, so the effective K-row is subIterKBytes.
  ldsKBytes = subIterKBytes if swizzled else tileInfo.depthUBytes
  blockSize = ldsKBytes // loadWidth

  # Each ds_load_b128 fills REGS_PER_DS_READ VGPRs.  Tiles with more VGPRs
  # (e.g. 8-VGPR wave32 BF16 or wave64 FP8) need multiple reads.  Consecutive
  # LR offset entries advance by colsPerRead = numMFMACols / numReadsForTile
  # so entries within the same MMA tile cover equal K sub-portions.
  REGS_PER_DS_READ = loadWidth // 4
  numReadsForTile = tileInfo.geometry.lr.mmaLayout.vgprs // REGS_PER_DS_READ
  colsPerRead = numMFMACols // numReadsForTile

  module.add(VMovB32(dst=vgpr(tileInfo.sharedVgprLROffset[0]), src=vgpr(colOffset), comment="%s: laneId"%tc))
  for vgprId in range(1, len(tileInfo.sharedVgprLROffset)):
    module.add(VAddU32(dst=vgpr(tileInfo.sharedVgprLROffset[vgprId]), src0=vgpr(tileInfo.sharedVgprLROffset[vgprId-1]), src1=hex(colsPerRead), comment="%s: colOffset for read %u"%(tc, vgprId)))
    module.add(VAndB32(dst=vgpr(tileInfo.sharedVgprLROffset[vgprId]), src0=vgpr(tileInfo.sharedVgprLROffset[vgprId]), src1=hex(blockSize-1), comment="%s: colOffset = colOffset %% block_size"%tc))

  for vgprId in range(0, len(tileInfo.sharedVgprLROffset)):
    module.add(VLShiftLeftB32(dst=vgpr(tileInfo.sharedVgprLROffset[vgprId]), shiftHex=hex(loadWidth.bit_length()-1), src=vgpr(tileInfo.sharedVgprLROffset[vgprId]), comment="%s: colOffset*loadWidth"%tc))
    module.add(VAddU32(dst=vgpr(tileInfo.sharedVgprLROffset[vgprId]), src0=vgpr(tileInfo.sharedVgprLROffset[vgprId]), src1=vgpr(rowOffset), comment="%s: row + col"%tc))


def _computeLROffsetLinear(module, kernel, writer, tileInfo):
  """Map a host-pre-shuffled MFMA tile linearly from LDS into operand VGPRs."""
  laneId = writer.vgprPool.checkOut(1, tag="_computeLROffsetLinear_laneId")
  module.add(VAndB32(dst=vgpr(laneId), src0=vgpr("Serial"),
                     src1=kernel["WavefrontSize"] - 1,
                     comment="%s: laneId within wave" % tileInfo.tc))
  module.add(VLShiftLeftB32(dst=vgpr(laneId), shiftHex=hex(4), src=vgpr(laneId),
                            comment="%s: laneId * 16 bytes" % tileInfo.tc))
  for i, lrOffset in enumerate(tileInfo.sharedVgprLROffset):
    module.add(VAddU32(dst=vgpr(lrOffset), src0=hex(i * tileInfo.mmaTileSize),
                       src1=vgpr(laneId),
                       comment="%s: linear pre-shuffled LR offset %u" % (tileInfo.tc, i)))
  writer.vgprPool.checkIn(laneId)


def _applyWavePartitionLROffset(module, writer, kernel, tileInfo):
  """Apply wave-based partition offset to LR offsets.

  loadRatioGR >= 2.0: no partition needed when this tensor's axis has one wave, contiguous
                      subtiles (1x4 for A , 4x1 for B).  With several waves on the axis (4x2 for B,
                      2x4 for A) every wave still reads its own strip and needs the offset.
  loadRatioGR == 1.0: 2x2 config, each wave loads half of the subtile
  loadRatioGR == 0.5: 4x1 for A , 1x4 for B. Split in 4 subtiles groups

  The wave index used here is the wave's position on this tensor's own axis (waveId % mWaves
  for A, waveId / mWaves for B), because the local read addresses what the wave consumes.
  It can differ from the quotient the global read uses for the same tensor (waveId / 4 for A
  in a 2x4 group), which only distributes the loading work among the cooperating waves:
  both sides resolve to the same LDS rows, LDS row r holds global row r either way.
  """
  tc = tileInfo.tc

  # TDM handles wave partitioning via descriptors
  # For single-wave, TDM puts all data at the wave's LDS base -- no partition needed.
  # For multi-wave, each wave's TDM writes to a different LDS region, so LR
  # offsets must include a per-wave partition offset.
  if kernel.get("enableTDM%s" % tc, False):
    numWaves = prod(kernel["MIWaveGroup"])
    if numWaves == 1:
      return
    # Multi-wave TDM: add per-wave LDS offset based on axis position
    wgM, wgN = kernel["MIWaveGroup"]
    numWavesThisAxis = wgM if tc == 'A' else wgN
    if numWavesThisAxis <= 1:
      return  # this tensor's axis is not split
    wavesize = kernel["WavefrontSize"]
    du = kernel["DepthU"]
    mt = kernel["MacroTile0"] if tc == 'A' else kernel["MacroTile1"]
    bpe = tileInfo.bpe
    waveId = writer.vgprPool.checkOut(1)
    module.add(VLShiftRightB32(dst=vgpr(waveId), shiftHex=hex(wavesize.bit_length()-1), src=vgpr("Serial"), comment="waveId"))
    # Decompose to axis component
    if tc == 'A' and wgN > 1:
      module.add(VAndB32(dst=vgpr(waveId), src0=hex(wgM - 1), src1=vgpr(waveId), comment="waveIdM = waveId %% %d" % wgM))
    elif tc == 'B' and wgM > 1:
      module.add(VLShiftRightB32(dst=vgpr(waveId), shiftHex=hex(wgM.bit_length()-1), src=vgpr(waveId), comment="waveIdN = waveId / %d" % wgM))
    # LDS offset per wave = waveId_axis * (mt / numWavesThisAxis * (du*bpe + pad))
    rowBytes = int(du * bpe) + int(tileInfo.ldsRowPadBytes)
    ldsPerWave = int(mt // numWavesThisAxis) * rowBytes
    tmpSgpr = writer.sgprPool.checkOut(1)
    module.add(SMovB32(dst=sgpr(tmpSgpr), src=hex(ldsPerWave), comment="LDS bytes per wave for %s" % tc))
    module.add(VMulLOU32(dst=vgpr(waveId), src1=vgpr(waveId), src0=sgpr(tmpSgpr), comment="waveOffset"))
    for vgprId in range(len(tileInfo.sharedVgprLROffset)):
      module.add(VAddU32(dst=vgpr(tileInfo.sharedVgprLROffset[vgprId]), src0=vgpr(tileInfo.sharedVgprLROffset[vgprId]), src1=vgpr(waveId), comment="%s: TDM wave partition LR offset" % tc))
    writer.vgprPool.checkIn(waveId)
    writer.sgprPool.checkIn(tmpSgpr)
    return

  # A GR load ratio >= 2.0 means several waves cooperate on one load.  When this
  # tensor's own axis has a single wave they all read the same strip and no
  # wave-partition LR offset is needed.  With more than one wave on the axis
  # (MIWaveGroup 4x2: B; 2x4: A) each wave reads a different strip, so the
  # offset is required; skipping it makes every wave read the first strip.
  # The _DualPeriodMXFP8 term is kept for byte identity only.  It can change the
  # outcome only with a single wave on the axis, where the wave's index on the
  # axis is 0 and the offset it lets through is 0 (MIWaveGroup 4x1 and 1x4 at
  # DepthU 128 emit those six instructions today).  A dual-period kernel with
  # several waves on the axis takes the offset path through wavesThisAxis.
  wavesThisAxis = kernel["MIWaveGroup"][0 if tc == 'A' else 1]
  if tileInfo.loadRatioGR >= 2.0 and wavesThisAxis == 1 and not kernel.get("_DualPeriodMXFP8"):
    return

  wavesize = kernel["WavefrontSize"]
  subIterKBytes = tileInfo.subIterKBytes
  loadWidth = tileInfo.loadWidthGR

  waveId = writer.vgprPool.checkOut(1, tag="_applyWavePartitionLROffset_waveId")
  module.add(VLShiftRightB32(dst=vgpr(waveId), shiftHex=hex(wavesize.bit_length()-1), src=vgpr("Serial"), comment="waveId"))

  partitionOffset = tileInfo.mmaTileShape[0] * tileInfo.localSubtileGrid[0]
  numRowsPerWave = wavesize // (subIterKBytes // loadWidth)

  if tileInfo.loadRatioGR >= 1.0:
    mWaves = kernel["MIWaveGroup"][0]
    if tc == 'A':
      module.add(VAndB32(dst=vgpr(waveId), src0=hex(mWaves - 1), src1=vgpr(waveId), comment="%s: waveId %% %d"%(tc, mWaves)))
    else:
      module.add(VLShiftRightB32(dst=vgpr(waveId), shiftHex=hex(mWaves.bit_length()-1), src=vgpr(waveId), comment="%s: waveId / %d"%(tc, mWaves)))
      _maskOffLsuBits(module, writer, kernel, waveId, tc)
    sInterval = partitionOffset * tileInfo.ldsRowBytes
  elif tileInfo.loadRatioGR == 0.5:
    # Here the wave id is used whole as the partition index, so under
    # LocalSplitU it has to be the wave's position within its group: the group
    # index sits in the bits above, and leaving it in adds a partition stride
    # on top of the group's own K displacement.
    _maskOffLsuGroupBits(module, writer, kernel, waveId, tc)
    sInterval = partitionOffset * tileInfo.ldsRowBytes
  else:
    raise NotImplementedError("Unsupported loadRatioGR for wave partition: %s"%str(tileInfo.loadRatioGR))

  if sInterval == 0:
    writer.vgprPool.checkIn(waveId)
    return

  tmpSgpr = writer.sgprPool.checkOut(1, tag="_applyWavePartitionLROffset_tmpSgpr")
  module.add(SMovB32(dst=sgpr(tmpSgpr), src=hex(sInterval), comment="%s: interleave stride"%tc))
  module.add(VMulLOU32(dst=vgpr(waveId), src1=vgpr(waveId), src0=sgpr(tmpSgpr), comment=""))
  for vgprId in range(len(tileInfo.sharedVgprLROffset)):
    module.add(VAddU32(dst=vgpr(tileInfo.sharedVgprLROffset[vgprId]), src0=vgpr(tileInfo.sharedVgprLROffset[vgprId]), src1=vgpr(waveId), comment="%s: wave partition LR offset"%tc))

  writer.vgprPool.checkIn(waveId)
  writer.sgprPool.checkIn(tmpSgpr)


##################################################
# Subroutine to generate LR offset calculation code
#
def lraTileAssignment(writer, kernel):
  module = _lraTileAssignment_legacy(writer, kernel)
  # The offsets above address the group's own slice as if it were the whole
  # region; this moves each group onto its slice.  It goes here rather than
  # inside the variants so every layout gets it from one place, and it has to
  # land before localReadDTLInitCommonSwapVgpr derives the swap offsets from
  # these registers.
  for tc in ("A", "B"):
    ti = writer.states.a.tileInfo if tc == 'A' else writer.states.b.tileInfo
    emitAddLsuVgprOffset(writer, kernel, module, ti.sharedVgprLROffset,
                         ldsGroupStride(writer, tc), "%s LDS read base" % tc)
  return module

def _maskOffLsuBits(module, writer, kernel, waveIdVgpr, tc):
  """Trim a shifted-down wave id to the N axis.

  ``waveId / MIWaveGroup[0]`` is the N-axis index only while the wave id has
  nothing above the M x N grid.  LocalSplitU puts the group index exactly
  there, so without this mask the N term would read ``waveIdN + nWaves*lsuId``
  and B's waves would address past their own strips.  Emits nothing at
  LocalSplitU=1, where the high bits do not exist.
  """
  if not lsuEnabled(kernel):
    return
  nWaves = int(kernel["MIWaveGroup"][1])
  if nWaves <= 1:
    module.add(VMovB32(dst=vgpr(waveIdVgpr), src=0,
               comment="%s: single N-wave (LSU bits are not an N index)" % tc))
    return
  module.add(VAndB32(dst=vgpr(waveIdVgpr), src0=hex(nWaves - 1), src1=vgpr(waveIdVgpr),
             comment="%s: drop the LSU group bits above waveIdN" % tc))


def _maskOffLsuGroupBits(module, writer, kernel, waveIdVgpr, tc):
  """Reduce a whole wave id to the wave's index within its LocalSplitU group.

  A partition that indexes waves whole is counting waves that share one tile.
  The LocalSplitU groups do not share a tile -- each owns its own K slice --
  so the group index must not reach the partition, or a late group would sit a
  partition stride past the slice it already displaced itself onto.  Emits
  nothing at LocalSplitU=1.
  """
  if not lsuEnabled(kernel):
    return
  perGroup = wavesPerLsuGroup(kernel)
  if perGroup <= 1:
    module.add(VMovB32(dst=vgpr(waveIdVgpr), src=0,
               comment="%s: one wave per LSU group, so no partition" % tc))
    return
  module.add(VAndB32(dst=vgpr(waveIdVgpr), src0=hex(perGroup - 1), src1=vgpr(waveIdVgpr),
             comment="%s: wave id within its LSU group (of %d)" % (tc, perGroup)))


def _lraWavePartitioning_legacy(module, writer, kernel):
  tileInfoA = writer.states.a.tileInfo
  tileInfoB = writer.states.b.tileInfo
  _applyWavePartitionLROffset(module, writer, kernel, tileInfoA)
  _applyWavePartitionLROffset(module, writer, kernel, tileInfoB)

def _lraTileAssignment_fp8_legacy(writer, kernel, module):
  """FP8 LR offset: block-swap + wave de-rotation for MFMA 16x16x128.

  Two ds_read_b128 per MFMA (numLRPerSubtile=2), using complementary block
  assignments to achieve zero LDS bank conflicts:
    finalColId  = (lane16Group + 2*(lane16 >> 3)) % 4  [undo GR wave rotation]
    colOffset_0 = finalColId + swap_bit * 4
    colOffset_1 = colOffset_0 ^ 4
  where:
    swap_bit = (lane16 >> 1) & 1

  The rotation 2*(lane16>>3) undoes the GR step 2 wave K_group rotation:
  waves with waveId&1==1 (M-rows 8..15) wrote with rotation=2; lane16>=8
  reads them back with de-rotation=2. Together they achieve zero bank conflicts.
  """
  tileInfoA = writer.states.a.tileInfo
  tileInfoB = writer.states.b.tileInfo
  subIterKBytes = tileInfoA.subIterKBytes
  wavesize = kernel["WavefrontSize"]
  mi_m = tileInfoA.mmaTileShape[0]
  loadWidth = tileInfoA.loadWidthLR
  tmpVgpr = writer.vgprPool.checkOut(6, tag="_lraTileAssignment_fp8_legacy_tmpVgpr")
  lane16, lane16Group, scratch, rowOffset, colOffset0, colOffset1 = range(tmpVgpr, tmpVgpr + 6)
  module.add(VAndB32(dst=vgpr(lane16), src0=vgpr("Serial"), src1=mi_m-1, comment="lane16 = laneId % 16"))
  module.add(VAndB32(dst=vgpr(lane16Group), src0=vgpr("Serial"), src1=wavesize-1, comment="laneId"))
  module.add(VLShiftRightB32(dst=vgpr(lane16Group), shiftHex=hex(mi_m.bit_length()-1), src=vgpr(lane16Group), comment="lane16Group = laneId // 16"))
  module.add(VLShiftRightB32(dst=vgpr(scratch), shiftHex=hex(3), src=vgpr(lane16), comment="lane16 >> 3 (1 if M-row >= 8)"))
  module.add(VLShiftLeftB32(dst=vgpr(scratch), shiftHex=hex(1), src=vgpr(scratch), comment="rotation = 2 * (lane16 >> 3)"))
  module.add(VAddU32(dst=vgpr(colOffset0), src0=vgpr(lane16Group), src1=vgpr(scratch), comment="lane16Group + rotation"))
  module.add(VAndB32(dst=vgpr(colOffset0), src0=vgpr(colOffset0), src1=hex(3), comment="finalColId = (lane16Group + rotation) % 4"))
  module.add(VLShiftRightB32(dst=vgpr(scratch), shiftHex=hex(1), src=vgpr(lane16), comment="lane16 >> 1"))
  module.add(VAndB32(dst=vgpr(scratch), src0=vgpr(scratch), src1=hex(1), comment="swap_bit"))
  module.add(VLShiftLeftB32(dst=vgpr(scratch), shiftHex=hex(2), src=vgpr(scratch), comment="swap_val = swap_bit * 4"))
  module.add(VAddU32(dst=vgpr(colOffset0), src0=vgpr(colOffset0), src1=vgpr(scratch), comment="colOffset_0 = finalColId + swap_val"))
  module.add(VXorB32(dst=vgpr(colOffset1), src0=vgpr(colOffset0), src1=hex(4), comment="colOffset_1 = colOffset_0 ^ 4"))
  module.add(VLShiftLeftB32(dst=vgpr(rowOffset), shiftHex=hex(subIterKBytes.bit_length()-1), src=vgpr(lane16), comment=f"rowOffset = lane16 * {subIterKBytes}"))
  for tileInfo in [tileInfoA, tileInfoB]:
    module.add(VLShiftLeftB32(dst=vgpr(tileInfo.sharedVgprLROffset[0]),
               shiftHex=hex(loadWidth.bit_length()-1), src=vgpr(colOffset0),
               comment=f"{tileInfo.tc}: col0 * {loadWidth}"))
    module.add(VAddU32(dst=vgpr(tileInfo.sharedVgprLROffset[0]),
               src0=vgpr(tileInfo.sharedVgprLROffset[0]), src1=vgpr(rowOffset),
               comment=f"{tileInfo.tc}: offset[0]"))
    if len(tileInfo.sharedVgprLROffset) > 1:
      module.add(VLShiftLeftB32(dst=vgpr(tileInfo.sharedVgprLROffset[1]),
                 shiftHex=hex(loadWidth.bit_length()-1), src=vgpr(colOffset1),
                 comment=f"{tileInfo.tc}: col1 * {loadWidth}"))
      module.add(VAddU32(dst=vgpr(tileInfo.sharedVgprLROffset[1]),
                 src0=vgpr(tileInfo.sharedVgprLROffset[1]), src1=vgpr(rowOffset),
                 comment=f"{tileInfo.tc}: offset[1]"))
  writer.vgprPool.checkIn(tmpVgpr)
  _lraWavePartitioning_legacy(module, writer, kernel)
  stmp = writer.sgprPool.checkOut(1, tag="_lraTileAssignment_legacy_stmp")
  module.add(SMovB32(dst=sgpr(stmp), src=writer.ldsStartOffsetB, comment="ldsStartOffsetB"))
  for vgprId in range(len(tileInfoB.sharedVgprLROffset)):
    module.add(VAddU32(dst=vgpr(tileInfoB.sharedVgprLROffset[vgprId]),
               src0=sgpr(stmp),
               src1=vgpr(tileInfoB.sharedVgprLROffset[vgprId]),
               comment="B matrix offset in LDS"))
  writer.sgprPool.checkIn(stmp)
  return module


def _lraTileAssignment_fp6(writer, kernel, module):
  """fp6 LR offsets for MFMA 16x16x128.

  Outside cacheline images (_lraCachelines), a tile's LDS image is 1536 B, packed
  (see _grComputeOffsetsFp6Rows and _grComputeOffsetsPreShuffledFp6Paired);
  lane l reads row r = l % 16 and K group g = l / 16 (24 B).

  Canonical operand: rows are packed at 96 B, and rows 8-15 are rotated by
  two groups, so the operand is at
      r * 96 + ((g + 2 * (r / 8)) % 4) * 24
  read as three b64 from offset[0].

  Pre-shuffled operand: the lanes' 16 B plane, then their 8 B plane, so
  offset[0] = 16 * lane and offset[1] = 1024 + 8 * lane.
  """
  tileInfoA = writer.states.a.tileInfo
  tileInfoB = writer.states.b.tileInfo
  wavesize = kernel["WavefrontSize"]
  mi_m = tileInfoA.mmaTileShape[0]
  rowsPerBlock = mi_m // 2
  blockBytes = rowsPerBlock * tileInfoA.ldsRowBytes
  groupBytes = (tileInfoA.mmaTileShape[1] * 3 // 4) // (wavesize // mi_m)
  groups = wavesize // mi_m
  tmpVgpr = writer.vgprPool.checkOut(5, tag="_lraTileAssignment_fp6_tmpVgpr")
  lane16, group, laneId, tmp, rows = range(tmpVgpr, tmpVgpr + 5)
  module.add(VAndB32(dst=vgpr(laneId), src0=vgpr("Serial"), src1=wavesize-1, comment="laneId"))
  module.add(VAndB32(dst=vgpr(lane16), src0=vgpr("Serial"), src1=mi_m-1, comment="row = laneId % 16"))
  module.add(VLShiftRightB32(dst=vgpr(group), shiftHex=hex(mi_m.bit_length()-1), src=vgpr(laneId), comment="K group = laneId // 16"))
  # Canonical base: block * 1 KB + (row % 8) * 96 + rotated group * 24
  module.add(VLShiftRightB32(dst=vgpr(tmp), shiftHex=hex(rowsPerBlock.bit_length()-1), src=vgpr(lane16), comment="block = row / 8"))
  module.add(VLShiftLeftB32(dst=vgpr(rows), shiftHex=hex(1), src=vgpr(tmp), comment="rotation = 2 * block"))
  module.add(VAddU32(dst=vgpr(rows), src0=vgpr(group), src1=vgpr(rows), comment=""))
  module.add(VAndB32(dst=vgpr(rows), src0=groups - 1, src1=vgpr(rows), comment="rotated group"))
  module.add(VMulLOU32(dst=vgpr(rows), src0=groupBytes, src1=vgpr(rows), comment=f"* {groupBytes}"))
  module.add(VMulU32U24(dst=vgpr(tmp), src0=blockBytes, src1=vgpr(tmp), comment=f"block * {blockBytes}"))
  module.add(VAddU32(dst=vgpr(rows), src0=vgpr(tmp), src1=vgpr(rows), comment=""))
  module.add(VAndB32(dst=vgpr(tmp), src0=rowsPerBlock - 1, src1=vgpr(lane16), comment="row in block"))
  module.add(VMulLOU32(dst=vgpr(tmp), src0=groupBytes, src1=vgpr(tmp), comment=""))
  module.add(VLShiftLeftB32(dst=vgpr(tmp), shiftHex=hex(2), src=vgpr(tmp), comment=f"row in block * {groups * groupBytes}"))
  module.add(VAddU32(dst=vgpr(rows), src0=vgpr(tmp), src1=vgpr(rows), comment="canonical fp6 operand"))
  for tileInfo in (tileInfoA, tileInfoB):
    if tileInfo.isCachelineImages:
      _lraCachelines(module, writer, tileInfo, lane16, group)
      continue
    for i, off in enumerate(tileInfo.sharedVgprLROffset):
      if tileInfo.isPreShuffledFp6 and i % 2 == 0:
        module.add(VLShiftLeftB32(dst=vgpr(off), shiftHex=hex(4), src=vgpr(laneId),
                   comment=f"{tileInfo.tc}: 16 B plane = 16 * lane"))
      elif tileInfo.isPreShuffledFp6:
        module.add(VLShiftLeftB32(dst=vgpr(off), shiftHex=hex(3), src=vgpr(laneId), comment=""))
        module.add(VAddU32(dst=vgpr(off), src0=16 * wavesize, src1=vgpr(off),
                   comment=f"{tileInfo.tc}: 8 B plane = {16 * wavesize} + 8 * lane"))
      else:
        module.add(VMovB32(dst=vgpr(off), src=vgpr(rows), comment=f"{tileInfo.tc}: canonical operand"))
  writer.vgprPool.checkIn(tmpVgpr)
  _lraWavePartitioning_legacy(module, writer, kernel)
  for off in tileInfoB.sharedVgprLROffset:
    module.add(VAddU32(dst=vgpr(off), src0=writer.ldsStartOffsetB, src1=vgpr(off),
               comment="B matrix offset in LDS"))
  if writer.ldsStartOffsetA:
    for off in tileInfoA.sharedVgprLROffset:
      module.add(VAddU32(dst=vgpr(off), src0=writer.ldsStartOffsetA, src1=vgpr(off),
                 comment="A matrix offset in LDS"))
  return module


def _lraCachelines(module, writer, tileInfo, lane16, kGroup):
  """Per-lane LDS addresses of a cacheline-image fp6 operand, one per (K step, b64)
  read, before the wave and tensor offsets.

  lane16 and kGroup hold the lane's MFMA row and K group.
  """
  tc = tileInfo.tc
  v = writer.vgprPool.checkOut(6, tag="_lraCachelines_v")
  swz, rowBytes, qBytes, o, x, y = range(v, v + 6)
  module.addComment0("%s: cacheline-image LR addresses" % tc)
  # rowBytes = r * 128; swz = r / 2; qBytes = 24q
  module.add(VLShiftLeftB32(dst=vgpr(rowBytes), shiftHex=hex(CACHELINE_BYTES.bit_length() - 1), src=vgpr(lane16),
                            comment="%s: row in image" % tc))
  module.add(VLShiftRightB32(dst=vgpr(swz), shiftHex=hex(1), src=vgpr(lane16), comment="%s: unit swizzle" % tc))
  module.add(VMulLOU32(dst=vgpr(qBytes), src0=LANE_BYTES, src1=vgpr(kGroup), comment="%s: K group bytes" % tc))
  for reg, (k, c) in zip(tileInfo.sharedVgprLROffset, tileInfo.cachelineLRReps):
    # o = 96k + 8c + 24q: the byte of the row's DepthU this read starts at
    module.add(VAddU32(dst=vgpr(o), src0=KSTEP_BYTES * k + READ_BYTES * c, src1=vgpr(qBytes),
                       comment="%s: K step %u read %u" % (tc, k, c)))
    # reg = line * imageBytes + rowBytes + (unit ^ swz) * 16 + o % 16
    module.add(VLShiftRightB32(dst=vgpr(x), shiftHex=hex(CACHELINE_BYTES.bit_length() - 1), src=vgpr(o), comment="cacheline"))
    module.add(VMulU32U24(dst=vgpr(reg), src0=tileInfo.cachelineImageBytes, src1=vgpr(x), comment=""))
    module.add(VAddU32(dst=vgpr(reg), src0=vgpr(reg), src1=vgpr(rowBytes), comment=""))
    module.add(VBfeU32(dst=vgpr(x), src0=vgpr(o), src1=UNIT_BYTES.bit_length() - 1,
                       src2=(CACHELINE_BYTES // UNIT_BYTES).bit_length() - 1, comment="unit"))
    module.add(VXorB32(dst=vgpr(x), src0=vgpr(x), src1=vgpr(swz), comment="swizzled unit"))
    module.add(VLShiftLeftB32(dst=vgpr(x), shiftHex=hex(UNIT_BYTES.bit_length() - 1), src=vgpr(x), comment=""))
    module.add(VAndB32(dst=vgpr(y), src0=UNIT_BYTES - 1, src1=vgpr(o), comment="byte in unit"))
    module.add(VAddU32(dst=vgpr(x), src0=vgpr(x), src1=vgpr(y), comment=""))
    module.add(VAddU32(dst=vgpr(reg), src0=vgpr(reg), src1=vgpr(x), comment="%s: LR address" % tc))
  writer.vgprPool.checkIn(v)


def _emitFp6TileDsRead(tileInfo, dstVgpr, sId0, sId1, addrIdx, offset, tag):
  """Read one fp6 MFMA operand (6 VGPRs) of subtile (sId0, sId1).

  Pre-shuffled, its 16 B plane as one b128 through sharedVgprLROffset[addrIdx]
  and its 8 B plane as one b64 through sharedVgprLROffset[addrIdx + 1], at offset.
  Canonical, its 24 B as three b64, from cacheline images through K step sId1's
  address per read, else through sharedVgprLROffset[addrIdx] at offset."""
  lro = tileInfo.sharedVgprLROffset
  if tileInfo.isPreShuffledFp6:
    module = Module()
    module.add(DSLoadB128(dst=vgpr(dstVgpr, 4), src=vgpr(lro[addrIdx]), ds=DSModifiers(offset=offset),
                          comment="%s 16 B plane" % tag))
    module.add(DSLoadB64(dst=vgpr(dstVgpr + 4, 2), src=vgpr(lro[addrIdx + 1]), ds=DSModifiers(offset=offset),
                         comment="%s 8 B plane" % tag))
    return module
  if tileInfo.isCachelineImages:
    tileOffset = sId0 * int(tileInfo.ldsSubtileSize)
    reads = [(reg, tileOffset) for reg in lro[OPERAND_READS * sId1:OPERAND_READS * (sId1 + 1)]]
  else:
    reads = [(lro[addrIdx], offset + READ_BYTES * c) for c in range(OPERAND_READS)]
  module = Module()
  for c, (reg, imm) in enumerate(reads):
    module.add(DSLoadB64(dst=vgpr(dstVgpr + 2 * c, 2), src=vgpr(reg), ds=DSModifiers(offset=imm),
                         comment="%s b64 %u" % (tag, c)))
  return module


def _lraColScatterBase(writer, module, tc, base, csc):
  """Build the column-scatter LR base LDS byte offset in ``base``.

  On entry ``base`` holds the logical K-column; on exit ``load*blkBytes +
  interleave(col_group)*16`` (m_chunk=0 -- the m_chunk and readIdx terms become
  ds_read immediates in emitSingleDsRead).  The bit-interleave inverts the GR
  de-interleave, so both sides address the identical chunk.
  """
  N = csc.N
  logN = N.bit_length() - 1
  kcol = writer.vgprPool.checkOut(1, tag="_lraColScatter_kcol")
  tbit = writer.vgprPool.checkOut(1, tag="_lraColScatter_tbit")
  tval = writer.vgprPool.checkOut(1, tag="_lraColScatter_tval")
  # load = k_col & (N-1)
  module.add(VAndB32(dst=vgpr(kcol), src0=vgpr(base), src1=hex(N - 1),
             comment="%s: load = k_col %% %u" % (tc, N)))
  # col_group = k_col >> logN (reuse base register to hold it)
  module.add(VLShiftRightB32(dst=vgpr(base), shiftHex=hex(logN), src=vgpr(base),
             comment="%s: col_group = k_col / %u" % (tc, N)))
  # t = interleave(col_group): place col_group bit i at thread bit cgThreadBits[i].
  module.add(VMovB32(dst=vgpr(tval), src=0, comment="%s: interleaved thread = 0" % tc))
  for i, tb in enumerate(csc.cgThreadBits):
    module.add(VLShiftRightB32(dst=vgpr(tbit), shiftHex=hex(i), src=vgpr(base),
               comment="%s: col_group bit %u" % (tc, i)))
    module.add(VAndB32(dst=vgpr(tbit), src0=vgpr(tbit), src1=hex(1),
               comment="%s: isolate" % tc))
    if tb == 0:
      module.add(VOrB32(dst=vgpr(tval), src0=vgpr(tval), src1=vgpr(tbit),
                 comment="%s: -> thread bit 0" % tc))
    else:
      module.add(VLShiftLeftB32(dst=vgpr(tbit), shiftHex=hex(tb), src=vgpr(tbit),
                 comment="%s: -> thread bit %u" % (tc, tb)))
      module.add(VOrB32(dst=vgpr(tval), src0=vgpr(tval), src1=vgpr(tbit),
                 comment="%s: accumulate" % tc))
  # base = load*blkBytes + t*16.  blkBytes = wavesize*16 + padBytes (e.g. 1032)
  # is not a power of two, and v_mul_lo_u32 forbids a literal operand, so build
  # load*blkBytes as (load << log2(wavesize*16)) + load*padBytes.
  blockBits = (csc.blkBytes - csc.padBytes).bit_length() - 1   # log2(wavesize*16)
  module.add(VLShiftLeftB32(dst=vgpr(base), shiftHex=hex(blockBits), src=vgpr(kcol),
             comment="%s: load << %u (wavesize*16)" % (tc, blockBits)))
  if csc.padBytes:
    padTmp = writer.vgprPool.checkOut(1, tag="_lraColScatter_pad")
    padBits = int(csc.padBytes).bit_length() - 1   # padBytes is a power of two (8 -> 3)
    module.add(VLShiftLeftB32(dst=vgpr(padTmp), shiftHex=hex(padBits), src=vgpr(kcol),
               comment="%s: load * %u (pad)" % (tc, csc.padBytes)))
    module.add(VAddU32(dst=vgpr(base), src0=vgpr(base), src1=vgpr(padTmp),
               comment="%s: + load pad -> load*%u" % (tc, csc.blkBytes)))
    writer.vgprPool.checkIn(padTmp)
  module.add(VLShiftLeftB32(dst=vgpr(tval), shiftHex=hex(4), src=vgpr(tval),
             comment="%s: interleaved thread * 16" % tc))
  module.add(VAddU32(dst=vgpr(base), src0=vgpr(base), src1=vgpr(tval),
             comment="%s: col_scatter LDS base" % tc))
  writer.vgprPool.checkIn(tval)
  writer.vgprPool.checkIn(tbit)
  writer.vgprPool.checkIn(kcol)


def _lraTileAssignment_tlu(writer, kernel, module, tileInfo):
  """LR per-lane LDS base offset for TLU=1 (NT) transpose reads.

  GR wrote this operand K-major, free-dim contiguous, so one K row is
  ``mStripBytes`` wide and the first read's base is::

      base(lane) = (kGroup * groupKStride + frow) * mStripBytes

  The second read within a tile and the M-tile selection are constant ds offsets
  applied by emitSingleDsRead.  The non-subtile s+m+k formula assumes a padded
  layout and does not match this image.
  """
  tc = tileInfo.tc
  wavesize = kernel["WavefrontSize"]
  instM = int(tileInfo.mmaTileShape[0])
  instK = int(tileInfo.mmaTileShape[1])
  bpe = tileInfo.bpe
  subtileM = int(tileInfo.subtileShape[0] * instM)
  mStripBytes = int(subtileM * bpe)          # LDS bytes per K row (free-dim strip width)
  numGroups = wavesize // instM
  groupKStride = instK // numGroups          # K rows between adjacent lane groups

  tmp = writer.vgprPool.checkOut(2, tag="_lraTileAssignment_tlu_tmp")
  kGroup = tmp
  frow   = tmp + 1
  base   = tileInfo.sharedVgprLROffset[0]

  module.addComment0("%s: TLU=1 LR transpose-read base offset" % tc)
  module.add(VAndB32(dst=vgpr(frow), src0=vgpr("Serial"), src1=hex(instM - 1),
             comment="%s: frow = lane %% %u" % (tc, instM)))
  module.add(VAndB32(dst=vgpr(kGroup), src0=vgpr("Serial"), src1=hex(wavesize - 1),
             comment="%s: laneId" % tc))
  module.add(VLShiftRightB32(dst=vgpr(kGroup), shiftHex=hex(instM.bit_length() - 1),
             src=vgpr(kGroup), comment="%s: kGroup = lane // %u" % (tc, instM)))
  module.add(VLShiftLeftB32(dst=vgpr(kGroup), shiftHex=hex(groupKStride.bit_length() - 1),
             src=vgpr(kGroup), comment="%s: kGroup * %u (groupKStride)" % (tc, groupKStride)))
  module.add(VAddU32(dst=vgpr(base), src0=vgpr(kGroup), src1=vgpr(frow),
             comment="%s: kGroup*%u + frow" % (tc, groupKStride)))
  # ``base`` holds the logical K-column.  Column-scatter (8x1 and up) builds the
  # scattered address from it instead of the contiguous *mStripBytes + XOR path.
  csc = selectTLUColScatter(tileInfo)
  if csc is not None:
    _lraColScatterBase(writer, module, tc, base, csc)
  else:
    module.add(VLShiftLeftB32(dst=vgpr(base), shiftHex=hex(mStripBytes.bit_length() - 1),
               src=vgpr(base), comment="%s: * %u (mStripBytes)" % (tc, mStripBytes)))
  # Apply the same chunk XOR + pad the GR write used; the XOR is an involution,
  # so both sides flip identically and A round-trips.  The source bit is read
  # from ``base`` rather than kGroup because it does not always live in the
  # kGroup sub-field (4x1's chunk[4] comes from frow).  See SubtileTLUSwizzle.
  swz = selectTLUSwizzle(tileInfo)
  if swz:
    CHUNK_BYTE_BITS = 4  # log2(16 bytes per b128 chunk)
    byteFromBit = swz.xorFromBit + CHUNK_BYTE_BITS
    byteToBit   = swz.xorToBit + CHUNK_BYTE_BITS
    swzTmp = writer.vgprPool.checkOut(1, tag="_lraTileAssignment_tlu_swz")
    # swzTmp = (base >> byteFromBit) & 1  -> the chunk[xorFromBit] bit
    module.add(VLShiftRightB32(dst=vgpr(swzTmp), shiftHex=hex(byteFromBit),
               src=vgpr(base), comment="%s: base bit for chunk[%u]" % (tc, swz.xorFromBit)))
    module.add(VAndB32(dst=vgpr(swzTmp), src0=vgpr(swzTmp), src1=hex(1),
               comment="%s: isolate chunk[%u]" % (tc, swz.xorFromBit)))
    module.add(VLShiftLeftB32(dst=vgpr(swzTmp), shiftHex=hex(byteToBit),
               src=vgpr(swzTmp), comment="%s: -> LDS byte bit %u" % (tc, byteToBit)))
    module.add(VXorB32(dst=vgpr(base), src0=vgpr(base), src1=vgpr(swzTmp),
               comment="%s: swizzle chunk[%u]^=chunk[%u]" % (tc, swz.xorToBit, swz.xorFromBit)))
    # Pad: add padBytes once per 64-chunk load-block, using the post-swizzle
    # physical chunk index (byte bit blockChunkBits + log2(16)).
    module.add(VLShiftRightB32(dst=vgpr(swzTmp),
               shiftHex=hex(swz.blockChunkBits + CHUNK_BYTE_BITS),
               src=vgpr(base), comment="%s: load-block index" % tc))
    module.add(VMulLOU32(dst=vgpr(swzTmp), src0=hex(swz.padBytes), src1=vgpr(swzTmp),
               comment="%s: * padBytes" % tc))
    module.add(VAddU32(dst=vgpr(base), src0=vgpr(base), src1=vgpr(swzTmp),
               comment="%s: + load-block pad" % tc))
    writer.vgprPool.checkIn(swzTmp)
  # Multi-wave: LDS holds the full macro tile; each axis-wave reads the strips
  # it owns, at axisId * localSub0 * stripStride bytes.  Mirrors the per-wave GR
  # write base in _globalReadDTLInitCommonSgpr_tlu.
  axisWaves = kernel["MIWaveGroup"][0] if tc == 'A' else kernel["MIWaveGroup"][1]
  if axisWaves > 1:
    mWaves = kernel["MIWaveGroup"][0]
    localSub0 = int(tileInfo.localSubtileGrid[0])
    wavesPerStrip = int(tileInfo.grWavesPerStrip)
    if wavesPerStrip > 1:
      # Shared strip: it holds every axis-wave's M tiles side by side, so a wave
      # steps WITHIN the strip by its own M-tile window rather than by whole
      # strips.  The window is the wave's M extent (localMMATileGrid[0]), not the
      # strip height -- those differ exactly by wavesPerStrip.
      perWaveMTiles = int(tileInfo.localMMATileGrid[0])
      perWaveBytes = int(perWaveMTiles * tileInfo.mmaTileShape[0] * tileInfo.bpe)
    else:
      perWaveBytes = int(localSub0 * stripStrideBytes(tileInfo))
    wv = writer.vgprPool.checkOut(1, tag="_lraTileAssignment_tlu_wave")
    module.add(VLShiftRightB32(dst=vgpr(wv), shiftHex=hex(wavesize.bit_length() - 1),
               src=vgpr("Serial"), comment="%s: waveId" % tc))
    if tc == 'A':
      module.add(VAndB32(dst=vgpr(wv), src0=vgpr(wv), src1=hex(mWaves - 1),
                 comment="%s: waveIdM = waveId %% %d" % (tc, mWaves)))
    else:
      module.add(VLShiftRightB32(dst=vgpr(wv), shiftHex=hex(mWaves.bit_length() - 1),
                 src=vgpr(wv), comment="%s: waveIdN = waveId / %d" % (tc, mWaves)))
      _maskOffLsuBits(module, writer, kernel, wv, tc)
    # A shared strip holds wavesPerStrip waves' M windows and no more, so the
    # axis id splits: its low bits pick the window inside the strip, its high
    # bits pick the strip.  With one strip the high part is zero and this is the
    # plain axisId*perWaveBytes.
    strips = int(tileInfo.globalSubtileGrid[0])
    stripVgpr = None
    if wavesPerStrip > 1 and strips > 1:
      stripVgpr = writer.vgprPool.checkOut(1, tag="_lraTileAssignment_tlu_strip")
      module.add(VLShiftRightB32(dst=vgpr(stripVgpr),
                 shiftHex=hex(wavesPerStrip.bit_length() - 1), src=vgpr(wv),
                 comment="%s: strip = axisId / %u" % (tc, wavesPerStrip)))
      module.add(VAndB32(dst=vgpr(wv), src0=vgpr(wv), src1=hex(wavesPerStrip - 1),
                 comment="%s: window = axisId %% %u" % (tc, wavesPerStrip)))
    tmpS = writer.sgprPool.checkOut(1, tag="_lraTileAssignment_tlu_wave_s", preventOverflow=False)
    module.add(SMovB32(dst=sgpr(tmpS), src=hex(perWaveBytes), comment="%s: LDS wave stride" % tc))
    module.add(VMulLOU32(dst=vgpr(wv), src0=sgpr(tmpS), src1=vgpr(wv),
               comment="%s: wave LDS strip base = axisId*%d" % (tc, perWaveBytes)))
    if stripVgpr is not None:
      stripBytes = int(stripStrideBytes(tileInfo))
      module.add(SMovB32(dst=sgpr(tmpS), src=hex(stripBytes),
                 comment="%s: LDS bytes per strip" % tc))
      module.add(VMulLOU32(dst=vgpr(stripVgpr), src0=sgpr(tmpS), src1=vgpr(stripVgpr),
                 comment="%s: strip * %u" % (tc, stripBytes)))
      module.add(VAddU32(dst=vgpr(wv), src0=vgpr(wv), src1=vgpr(stripVgpr),
                 comment="%s: + strip LDS offset" % tc))
      writer.vgprPool.checkIn(stripVgpr)
    writer.sgprPool.checkIn(tmpS)
    module.add(VAddU32(dst=vgpr(base), src0=vgpr(base), src1=vgpr(wv),
               comment="%s: + per-wave LDS strip offset" % tc))
    writer.vgprPool.checkIn(wv)
  ldsStartOffset = getattr(writer, "ldsStartOffset%s" % tc, 0)
  if ldsStartOffset:
    module.add(VAddU32(dst=vgpr(base), src0=hex(ldsStartOffset), src1=vgpr(base),
               comment="%s: + LDS start offset" % tc))
  writer.vgprPool.checkIn(tmp)
  return module


def _isLRTLU1(tileInfo):
  return bool(tileInfo.lr and isinstance(tileInfo.lr.config.tag, LRTag_TLU1))


def _lraTileAssignment_rowMajorSingle(writer, kernel, module, tileInfo):
  """Row-major (TLU=0) LR offsets for a single tensor.

  Same lane map as the interleaved A+B path, but every parameter comes from
  this tensor's own geometry so it can be paired with a TLU=1 operand.
  """
  tc = tileInfo.tc
  if tileInfo.bpe == 1:
    raise NotImplementedError("fp8 LR offsets are not wired for mixed TLU layouts")
  subIterKBytes = tileInfo.subIterKBytes
  wavesize = kernel["WavefrontSize"]
  mi_m = tileInfo.mmaTileShape[0]
  loadWidth = tileInfo.loadWidthLR
  ldsRowBankSize = writer.states.archCaps["LDSBankCount"] * writer.states.archCaps["LDSBankWidth"]
  ldsKBytes = subIterKBytes if writer.states.subtileLdsSwizzle else tileInfo.depthUBytes
  padBytes = int(tileInfo.ldsRowPadBytes)
  ldsRowStride = ldsKBytes + padBytes
  numRowsPerLDSBanks = ldsRowBankSize // ldsKBytes
  blockSize = ldsKBytes // loadWidth
  tmpVgpr = writer.vgprPool.checkOut(5, tag="_lraTileAssignment_rowMajorSingle_tmpVgpr")
  lane16, lane16Group, rotation, rowOffset, colOffset = range(tmpVgpr, tmpVgpr + 5)
  module.add(VAndB32(dst=vgpr(lane16Group), src0=vgpr("Serial"), src1=wavesize-1, comment="%s: laneId"%tc))
  module.add(VLShiftRightB32(dst=vgpr(lane16Group), shiftHex=hex(mi_m.bit_length()-1), src=vgpr(lane16Group), comment="%s: lane16Group"%tc))
  module.add(VAndB32(dst=vgpr(lane16), src0=vgpr("Serial"), src1=mi_m-1, comment="%s: laneId %%%% %u"%(tc, mi_m)))
  module.add(VMovB32(dst=vgpr(colOffset), src=vgpr(lane16Group), comment="%s: colOffset = lane16Group"%tc))
  if writer.states.subtileLdsSwizzle:
    module.add(VLShiftRightB32(dst=vgpr(rotation), shiftHex=hex(numRowsPerLDSBanks.bit_length()-1), src=vgpr(lane16), comment="lds_row_id"))
    module.add(VLShiftRightB32(dst=vgpr(rotation), shiftHex=hex(1), src=vgpr(rotation), comment="(lds_row_id //2 )"))
    module.add(VLShiftLeftB32(dst=vgpr(rotation), shiftHex=hex(1), src=vgpr(rotation), comment="rotation=(lds_row_id //2) * 2"))
    module.add(VAddU32(dst=vgpr(colOffset), src0=vgpr(rotation), src1=vgpr(lane16Group), comment="colOffset = rotation + lane16Group"))
    setExecMask(module, writer, 0x33333333, 0x33333333)
    module.add(VPermlane16SwapB32(dst=vgpr(colOffset), src=vgpr(colOffset), comment="apply swizzling"))
    setExecMask(module, writer, -1, -1)
  module.add(VAndB32(dst=vgpr(colOffset), src0=vgpr(colOffset), src1=hex(blockSize-1), comment="colOffset = colOffset %% blockSize"))
  if padBytes == 0:
    module.add(VLShiftLeftB32(dst=vgpr(rowOffset), shiftHex=hex(ldsRowStride.bit_length()-1), src=vgpr(lane16), comment="offsetRow = %d*lane16" % ldsRowStride))
  else:
    module.add(VMulLOU32(dst=vgpr(rowOffset), src0=hex(ldsRowStride), src1=vgpr(lane16), comment="offsetRow = %d*lane16" % ldsRowStride))
  _computeLROffset(module, tileInfo, colOffset, rowOffset, writer.states.subtileLdsSwizzle)
  writer.vgprPool.checkIn(tmpVgpr)
  _applyWavePartitionLROffset(module, writer, kernel, tileInfo)
  ldsStartOffset = getattr(writer, "ldsStartOffset%s" % tc, 0)
  if ldsStartOffset:
    for vgprId in range(len(tileInfo.sharedVgprLROffset)):
      module.add(VAddU32(dst=vgpr(tileInfo.sharedVgprLROffset[vgprId]), src0=ldsStartOffset,
                 src1=vgpr(tileInfo.sharedVgprLROffset[vgprId]), comment="%s matrix offset in LDS"%tc))


def _lraTileAssignment_legacy(writer, kernel):
  module = Module()
  module.addComment0("LR Offset Calculation for Subtile Based Tiling")
  tileInfoA = writer.states.a.tileInfo
  tileInfoB = writer.states.b.tileInfo
  aTLU1 = _isLRTLU1(tileInfoA)
  bTLU1 = _isLRTLU1(tileInfoB)
  # TLU=1 (NT): LDS holds each operand free-dim contiguous (K-major, one K row
  # every mmaTileShape[1]*bpe bytes). The MFMA K-layout is recovered on the read
  # with ds_read_b64_tr_b4, whose per-lane address is a pure (K-group, M-row)
  # ramp -- see _lraTileAssignment_tlu.
  if aTLU1 and bTLU1:
    _lraTileAssignment_tlu(writer, kernel, module, tileInfoA)
    _lraTileAssignment_tlu(writer, kernel, module, tileInfoB)
    return module
  # NN / TT: one operand per layout. The row-major path below shares colOffset
  # and rowOffset between A and B, so the TLU=0 operand takes the single-tensor
  # variant instead.
  if aTLU1 or bTLU1:
    for ti, isTLU1 in ((tileInfoA, aTLU1), (tileInfoB, bTLU1)):
      if isTLU1:
        _lraTileAssignment_tlu(writer, kernel, module, ti)
      else:
        _lraTileAssignment_rowMajorSingle(writer, kernel, module, ti)
    return module
  if tileInfoA.isFp6:  # fp6; also bpe == 1
    return _lraTileAssignment_fp6(writer, kernel, module)
  if sharedSwizzleBpe(tileInfoA) == 1:  # FP8: block-swap swizzle, no VPermlane16Swap
    return _lraTileAssignment_fp8_legacy(writer, kernel, module)
  subIterKBytes = tileInfoA.subIterKBytes
  wavesize = kernel["WavefrontSize"]
  mi_m = tileInfoA.mmaTileShape[0]
  loadWidth = tileInfoA.loadWidthLR
  ldsRowBankSize = writer.states.archCaps["LDSBankCount"] * writer.states.archCaps["LDSBankWidth"]
  # With LDS swizzling (gfx950), K-row is one subtile group; without, full DepthU.
  ldsKBytes = subIterKBytes if writer.states.subtileLdsSwizzle else tileInfoA.depthUBytes
  padBytes = int(tileInfoA.ldsRowPadBytes)
  ldsRowStride = ldsKBytes + padBytes
  numRowsPerLDSBanks = ldsRowBankSize // ldsKBytes
  blockSize = ldsKBytes // loadWidth
  tmpVgpr = writer.vgprPool.checkOut(6, tag="_lraTileAssignment_legacy_tmpVgpr")
  lane16, lane16Group, rotation, rowOffset, colOffset = range(tmpVgpr, tmpVgpr + 5)
  module.add(VAndB32(dst=vgpr(lane16Group), src0=vgpr("Serial"), src1=wavesize-1, comment="laneId"))
  module.add(VLShiftRightB32(dst=vgpr(lane16Group), shiftHex=hex(mi_m.bit_length()-1), src=vgpr(lane16Group), comment="lane16Group"))
  module.add(VAndB32(dst=vgpr(lane16), src0=vgpr("Serial"), src1=mi_m-1, comment="laneId %% 16"))
  module.add(VMovB32(dst=vgpr(colOffset), src=vgpr(lane16Group), comment="colOffset = lane16Group"))
  needsLdsSwizzle = (writer.states.subtileLdsSwizzle and
                     (not tileInfoA.isPreShuffled or not tileInfoB.isPreShuffled))
  if needsLdsSwizzle:
    module.add(VLShiftRightB32(dst=vgpr(rotation), shiftHex=hex(numRowsPerLDSBanks.bit_length()-1), src=vgpr(lane16), comment="lds_row_id"))
    module.add(VLShiftRightB32(dst=vgpr(rotation), shiftHex=hex(1), src=vgpr(rotation), comment="(lds_row_id //2 )"))
    module.add(VLShiftLeftB32(dst=vgpr(rotation), shiftHex=hex(1), src=vgpr(rotation), comment="rotation=(lds_row_id //2) * 2"))
    module.add(VAddU32(dst=vgpr(colOffset), src0=vgpr(rotation), src1=vgpr(lane16Group), comment="colOffset = rotation + lane16Group"))
    setExecMask(module, writer, 0x33333333, 0x33333333)
    module.add(VPermlane16SwapB32(dst=vgpr(colOffset), src=vgpr(colOffset), comment="apply swizzling"))
    setExecMask(module, writer, -1, -1)
  module.add(VAndB32(dst=vgpr(colOffset), src0=vgpr(colOffset), src1=hex(blockSize-1), comment="colOffset = colOffset %% blockSize"))
  # Without swizzling, the LDS M-row stride is depthUBytes (contiguous K row).
  # With swizzling, GR writes individual subtile K-groups, so subIterKBytes applies.
  # TDM pad adds 16B per row, breaking pow2; fall back to VMul when padded.
  if padBytes == 0:
    module.add(VLShiftLeftB32(dst=vgpr(rowOffset), shiftHex=hex(ldsRowStride.bit_length()-1), src=vgpr(lane16), comment="offsetRow = %d*lane16" % ldsRowStride))
  else:
    module.add(VMulLOU32(dst=vgpr(rowOffset), src0=hex(ldsRowStride), src1=vgpr(lane16), comment="offsetRow = %d*lane16" % ldsRowStride))
  for tileInfo in (tileInfoA, tileInfoB):
    if tileInfo.isPreShuffled:
      _computeLROffsetLinear(module, kernel, writer, tileInfo)
    else:
      _computeLROffset(module, tileInfo, colOffset, rowOffset,
                       writer.states.subtileLdsSwizzle)
  writer.vgprPool.checkIn(tmpVgpr)
  _lraWavePartitioning_legacy(module, writer, kernel)
  for vgprId in range(len(tileInfoB.sharedVgprLROffset)):
    module.add(VAddU32(dst=vgpr(tileInfoB.sharedVgprLROffset[vgprId]), src0=writer.ldsStartOffsetB, src1=vgpr(tileInfoB.sharedVgprLROffset[vgprId]), comment="B matrix offset in LDS"))
  return module


def localReadResetOffsetsSubtile(writer, kernel):
  module = Module()
  module.addComment0("REMOVE WHEN IMPLEMNTED: Placeholder for subtile based LR offset reset code")
  for i in range(8):
    module.addComment("")

  return module


def _mt_suffix(mt):
  if mt is None:
    return ""
  return " MT=n" if int(mt) == 0 else " MT=n+%d" % int(mt)


def _ds_read_comment(tc, sId0, sId1, subIterK, readIdx, mt, k_index, transposed):
  """Keep the historical comment unless the scheduler passed an identity."""
  if mt is None and k_index is None:
    kind = "TrSubtile" if transposed else "Subtile"
    return "%s%s[%u, %u] subIterK=%u read=%u" % (
        kind, tc, sId0, sId1, subIterK, readIdx)
  k_label = subIterK if k_index is None else k_index
  return "%s%s tile=%u K=%s read=%u" % (
      tc, _mt_suffix(mt), sId0, k_label, readIdx)


def emitSingleDsRead(tileInfo, sId0, sId1, subIterK, dstTile, swizzled=True, mt=None, k_index=None):
  """Emit DSLoadB128 instruction(s) for one MMA tile within a subtile.

  For wave32 tiles with 8 VGPRs, emits two DSLoadB128 instructions
  (each loading 4 VGPRs) since ds_load_b256 is not available.

  Args:
      tileInfo:  TileInfo (for subtileSize, loadRatioGR, sharedVgprLROffset, tc)
      sId0:      Subtile row index (used for offset computation)
      subIterK:  subIterK index within the subtile (maps to mfmaC; subtileShape[0]=1 so mfmaR=0)
      dstTile:   RegisterTileInfo \u2014 destination vgpr tile for the load
      swizzled:  If True, LDS uses swizzled subtile layout; if False, contiguous K-row layout

  Returns a Module. For tiles with numRegs > 4 (e.g. FP8 8-VGPR tiles), emits
  multiple ds_read_b128 instructions (one per 4 VGPRs), each using the next
  sharedVgprLROffset entry.
  """
  REGS_PER_DS_READ = tileInfo.loadWidthLR // 4  # load width in bytes / 4 bytes per VGPR

  # du maps to mfmaC, mfmaR is always 0 (subtileShape[0]=1)
  mfmaId = tileInfo.getSubtileShapeLinearId(subIterK, 0)

  # TLU=1 (NT): transpose read. LDS is K-major (free-dim contiguous), so recover
  # the MFMA K-layout with ds_read_b64_tr_b4. Each transpose read returns 2 VGPRs
  # (a lane holds 16 fp4 K); two reads fill the 4-VGPR fp4 operand. Offsets follow
  # the verified thread map (format.md): the second read covers the next 16 K
  # cols (stride 16 * mStripBytes), and sId0 selects the instM-row M-tile block
  # (stride instM * bpe within the strip).
  if tileInfo.lr and isinstance(tileInfo.lr.config.tag, LRTag_TLU1):
    instM = int(tileInfo.mmaTileShape[0])
    bpe = tileInfo.bpe
    subtileM = int(tileInfo.subtileShape[0] * instM)
    mStripBytes = int(subtileM * bpe)     # LDS bytes per K row (free-dim strip width)
    mTileBytes = int(instM * bpe)         # sId0 M-tile block stride within the strip
    kReadStrideBytes = int(16 * mStripBytes)  # second read steps 16 K cols
    # Column-scatter (8x1+): the scattered LDS layout collapses the readIdx step
    # to a fixed byte stride (the two transpose reads land 16 K-columns apart,
    # which the bit-interleave maps to csc.readStrideBytes).  mTileBytes still
    # steps M-tiles within the strip.  See SubtileTLUSwizzle (TLUColScatter).
    csc = selectTLUColScatter(tileInfo)
    if csc is not None:
      kReadStrideBytes = int(csc.readStrideBytes)
    # sId0 is a global MMA-row index. Split it into which subtile strip and
    # which instM-row M-tile within that strip.  Adjacent strips are stripStride
    # bytes apart in LDS (pad-aware); within a strip, M-tiles step mTileBytes.
    stackM = int(tileInfo.subtileShape[0])
    subtileRow = sId0 // stackM
    mTileInStrip = sId0 % stackM
    stripStride = stripStrideBytes(tileInfo)
    # sId1 is the K-window index (DepthU / MatrixInstK windows per strip).  GR
    # writes window w at w * globalSubtileGrid[0] * stripStride in LDS
    # (emitSingleBufferLoad m0), so the transpose read must add the same term.
    kWindowStride = int(tileInfo.globalSubtileGrid[0]) * stripStride
    addrVgpr = tileInfo.sharedVgprLROffset[0]
    dstVgpr = dstTile.regList.indices[0]
    numRegs = len(dstTile.regList.indices)
    REGS_PER_TR = 2                       # ds_read_b64_tr_b4 returns 2 dwords
    numReads = numRegs // REGS_PER_TR
    module = Module()
    for readIdx in range(numReads):
      offset = (subtileRow * stripStride + sId1 * kWindowStride
                + mTileInStrip * mTileBytes + readIdx * kReadStrideBytes)
      module.add(DSLoadB64TrB4(
          dst=vgpr(dstVgpr + readIdx * REGS_PER_TR, REGS_PER_TR),
          src=vgpr(addrVgpr),
          ds=DSModifiers(offset=offset),
          comment=_ds_read_comment(
              tileInfo.tc, sId0, sId1, subIterK, readIdx, mt, k_index, True)))
    return module

  if swizzled:
    # Swizzled: GR writes individual subtile K-groups into LDS.
    offset = tileInfo.ldsSubtileOffset(sId0, sId1)
  else:
    # Non-swizzled: full DepthU tile is contiguous in LDS with K as the fast
    # dimension.  Each M-row is depthUBytes wide.  A subtile row covers
    # subtileShape[0] * instM M-rows, so stride = that * depthUBytes.
    instM = int(tileInfo.mmaTileShape[0])
    instK = int(tileInfo.mmaTileShape[1])
    subtileShapeM = int(tileInfo.subtileShape[0])
    subtileShapeK = int(tileInfo.subtileShape[1])
    depthUBytes = int(tileInfo.depthUBytes)
    # Add padding
    rowPadBytes = tileInfo.ldsRowPadBytes
    rowStride = depthUBytes + rowPadBytes
    offsetStride = subtileShapeM * instM * rowStride
    offset = sId0 * offsetStride + sId1 * subtileShapeK * instK * int(tileInfo.bpe)

  dstVgpr = dstTile.regList.indices[0]
  numRegs = len(dstTile.regList.indices)
  if tileInfo.isFp6:
    return _emitFp6TileDsRead(tileInfo, dstVgpr, sId0, sId1, 2 * mfmaId, offset,
                              "Subtile%s[%u, %u] subIterK=%u" % (tileInfo.tc, sId0, sId1, subIterK))
  numReadsForTile = numRegs // REGS_PER_DS_READ

  module = Module()
  for readIdx in range(numReadsForTile):
    addrVgpr = tileInfo.sharedVgprLROffset[mfmaId * numReadsForTile + readIdx]
    module.add(DSLoadB128(
        dst=vgpr(dstVgpr + readIdx * REGS_PER_DS_READ, REGS_PER_DS_READ),
        src=vgpr(addrVgpr),
        ds=DSModifiers(offset=offset),
        comment=_ds_read_comment(
            tileInfo.tc, sId0, sId1, subIterK, readIdx, mt, k_index, False)))
  return module



def emitSubtileDsRead(writer, kernel, tileInfo, subtileId):

  module = Module()
  sId0 = subtileId[0]
  sId1 = subtileId[1]

  REGS_PER_DS_READ = tileInfo.loadWidthLR // 4  # load width in bytes / 4 bytes per VGPR
  offset = tileInfo.ldsSubtileOffset(sId0, sId1)

  lrOffsetIdx = 0
  for du in range(tileInfo.subtileShape[1]):
    mfmaId = tileInfo.getSubtileShapeLinearId(du, 0)
    tileIdx = tileInfo.lrTileIndexForSubtile(sId0, sId1, mfmaId)
    dstTile = tileInfo.vgprTiles[tileIdx]
    dstVgpr = dstTile.regList.indices[0]
    numRegs = len(dstTile.regList.indices)
    if tileInfo.isFp6:
      assert not tileInfo.isCachelineImages or tileInfo.subtileShape[1] == 1
      module.add(_emitFp6TileDsRead(tileInfo, dstVgpr, sId0, sId1, lrOffsetIdx, offset,
                                    "Subtile%s[%u, %u] subIterK=%u" % (tileInfo.tc, sId0, sId1, du)))
      lrOffsetIdx += 2
      continue
    # Each tile may need multiple ds_read_b128 when numRegs > 4 (e.g. FP8 8-vgpr tiles).
    # Each read uses the next sharedVgprLROffset entry.
    numReadsForTile = numRegs // REGS_PER_DS_READ
    for readIdx in range(numReadsForTile):
      addrVgpr = tileInfo.sharedVgprLROffset[lrOffsetIdx]
      module.add(DSLoadB128(
          dst=vgpr(dstVgpr + readIdx * REGS_PER_DS_READ, REGS_PER_DS_READ),
          src=vgpr(addrVgpr),
          ds=DSModifiers(offset=offset),
          comment="Subtile%s[%u, %u] subIterK=%u read=%u" % (tileInfo.tc, sId0, sId1, du, readIdx)))
      lrOffsetIdx += 1

  return module

##################################################
# Subroutine to generate LR load code
# Initial idea: maybe store asm in modules in a separate obj?
#
def localReadDoSubtile(tc, writer, kernel):
  module = Module()

  tileInfo = writer.states.a.tileInfo if tc == 'A' else writer.states.b.tileInfo

  for i in range(tileInfo.localSubtileGrid[0]):
    for j in range(tileInfo.localSubtileGrid[1]):
        module.add(emitSubtileDsRead(writer, kernel, tileInfo, [i, j]))

  return module


def localReadDTLInitCommonSwapVgpr(writer, kernel):
  module = Module()

  atile = writer.states.a.tileInfo
  btile = writer.states.b.tileInfo

  # One scratch SGPR, released at the end of this function.  The GR soffset
  # allocation ahead of it takes one register per subtile strip and can leave
  # the pool with nothing free while the architectural budget still has room,
  # so let the pool grow instead of failing to emit the kernel.
  stmp = writer.sgprPool.checkOut(1, tag="_localReadDTLInitCommonSwapVgpr_stmp",
                                  preventOverflow=False)
  module.add(SMovB32(dst=sgpr(stmp), src=writer.ldsTotalSize, comment="Store Total Lds Size for one buffer"))
  for tile in (atile, btile):
    for vgprId, vgprSwapId in zip(tile.sharedVgprLROffset, tile.sharedVgprLROffsetSwap):
      module.add(VAddU32(dst=vgpr(vgprSwapId), src0=vgpr(vgprId), src1=sgpr(stmp), comment=""))
      module.add(VXorB32(dst=vgpr(vgprSwapId), src0=vgpr(vgprId), src1=vgpr(vgprSwapId), comment=""))

  writer.sgprPool.checkIn(stmp)
  return module


##################################################
# Subroutine to generate DTL M0 LDS buffer swap
#
def localReadLDSBufferSwap(tc, writer, kernel):
  if tc in ['A', 'B']:
    ti_ = writer.states.a.tileInfo if tc == 'A' else writer.states.b.tileInfo
    return ti_.emitLRLDSBufferSwap(writer, kernel)
  else:
    ti_ = writer.states.mxsa.tileInfo if tc == 'MXSA' else writer.states.mxsb.tileInfo
    return emitScaleLRLDSSwap(ti_, writer, kernel)
