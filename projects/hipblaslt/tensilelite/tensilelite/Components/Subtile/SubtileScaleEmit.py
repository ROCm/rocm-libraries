# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

################################################################################
# Scale GR/LR emit for MX scale factor operands (MXSA/MXSB).
#
# Scale factors use a simpler access pattern than data tiles:
#   GR: DTL with linear offset (serial * loadWidth), one buffer_load per wave
#   LR: ds_read_b32 per scale group (2 M-adjacent subtiles per group)
#
# Each function operates on a single tensor component (MXSA or MXSB),
# called once per scale operand.
#
# Uses ti.sharedVgprGROffset / ti.sharedVgprLROffset (compat properties)
# since MXScaleTilePair has gr=None, lr=None.
################################################################################

import math

from rocisa.code import Module
from rocisa.container import DSModifiers, MUBUFModifiers, vgpr, sgpr, mgpr
from rocisa.instruction import (
    BufferLoadB128,
    DSLoadB32,
    SAddCU32, SAddU32, SAndB32, SSubU32, SLShiftLeftB32, SLShiftRightB32, SMovB32, SMulI32,
    SNop, SXorB32,
    VAddU32, VAndB32, VBfeU32, VMulLOU32, VReadfirstlaneB32, VXorB32,
    VLShiftLeftB32, VLShiftRightB32,
)

from .SubtileLdsSwap import emitReadOffsetsAdvance, emitWriteBaseAdvance
from ...Common.Utilities import SCALE_128X4_BLOCK_BYTES, SCALE_128X4_LANE_BYTES, SCALE_128X4_ROWS


# ---------------------------------------------------------------------------
# 128x4 scales (HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_EXT)
#
# Global: per 128-K step, every 128-row group is a 512 B block of 64 lanes x 8 B,
# lane l's bytes being its row and K block's scales for the group's 8 MFMA tiles.
# One K step of all rows is rows * 4 bytes (Strides<tc> holds one DepthU of them).
#
# LDS: the tile's blocks copied verbatim, [k step][group][512 B], so a lane reads
# the dword at 8*lane + 4*(tile/4 % 2) for 4 tiles of one K step.
# ---------------------------------------------------------------------------

def _scale128x4Groups(ti):
  """128-row groups of the macro tile held in LDS per K step (1 for MT < 128)."""
  return max(1, ti.macroTile // SCALE_128X4_ROWS)


def scale128x4ImageChunks(ti, kernel):
  """GR chunks in one buffer's LDS image of 128x4 scales: [k step][group][512 B]."""
  kSteps = int(kernel["DepthU"]) // 128
  return kSteps * _scale128x4Groups(ti) * SCALE_128X4_BLOCK_BYTES // ti.loadWidthGR


def scale128x4RegionBytes(ti, kernel):
  """LDS a 128x4 scale image takes: a whole wave's load even when smaller."""
  return max(scale128x4ImageChunks(ti, kernel), kernel["WavefrontSize"]) * ti.loadWidthGR


def scaleLdsGroupOffset(ti, groupM, groupK):
  """LDS byte offset of LR scale group (groupM, groupK) from a lane's base."""
  if ti.isScale128x4:
    tilesPerGroup = int(ti.lrSubtileShape[0])
    firstTile = groupM * tilesPerGroup
    return (groupK * _scale128x4Groups(ti) * SCALE_128X4_BLOCK_BYTES
            + (firstTile // SCALE_128X4_LANE_BYTES) * SCALE_128X4_BLOCK_BYTES
            + (firstTile % SCALE_128X4_LANE_BYTES))
  return int(ti.lrSubtileSize) * (groupM * int(ti.lrLocalSubtileGrid[1]) + groupK)


def _graTileAssignmentScale128x4(tc, writer, kernel):
  """Per-thread DTL offsets for 128x4 scales: thread c's load j copies 16 B
  chunk c + j * threads of the tile's [k step][group][512 B] image, so its LDS
  slot is that position (globalReadDoScaleSubtile steps m0 by load).  Threads
  past the image re-read it, and their wave's write base
  (globalReadScaleSwizzledDTLInitCommonSgpr) puts them over the same bytes."""
  module = Module()
  ti = writer.states.mxsa.tileInfo if tc == 'MXSA' else writer.states.mxsb.tileInfo
  isA = tc == 'MXSA'
  mt = ti.macroTile
  nG = _scale128x4Groups(ti)
  kSteps = int(kernel["DepthU"]) // 128
  chunkBytes = ti.loadWidthGR
  chunksPerBlock = SCALE_128X4_BLOCK_BYTES // chunkBytes
  numChunks = scale128x4ImageChunks(ti, kernel)
  assert numChunks & (numChunks - 1) == 0 and nG & (nG - 1) == 0

  threads = kernel["NumThreads"]
  assert len(ti.sharedVgprGROffset) == max(1, numChunks // threads)
  v = writer.vgprPool.checkOut(2, tag="_graTileAssignmentScale128x4_v")
  unit, tmp = v, v + 1
  s = writer.sgprPool.checkOut(2, tag="_graTileAssignmentScale128x4_s", preventOverflow=False)
  sGroup0, sKStep = s, s + 1

  module.addComment0("%s: 128x4 scale GR offsets" % tc)
  module.add(SMulI32(dst=sgpr(sGroup0), src0=sgpr("WorkGroup%u" % (0 if isA else 1)), src1=mt,
                     comment="%s: WG * MT" % tc))
  module.add(SLShiftRightB32(dst=sgpr(sGroup0), src=sgpr(sGroup0), shiftHex=hex(SCALE_128X4_ROWS.bit_length() - 1),
                             comment="%s: first 128-row group" % tc))
  module.add(SLShiftRightB32(dst=sgpr(sKStep), src=sgpr("Strides%s" % tc), shiftHex=hex(kSteps.bit_length() - 1),
                             comment="%s: bytes per 128-K step" % tc))
  for j, out in enumerate(ti.sharedVgprGROffset):
    if j == 0:
      module.add(VAndB32(dst=vgpr(unit), src0=hex(numChunks - 1), src1=vgpr("Serial"),
                         comment="%s: chunk (threads past %u re-read)" % (tc, numChunks)))
    else:
      module.add(VAddU32(dst=vgpr(unit), src0=j * threads, src1=vgpr("Serial"),
                         comment="%s: load %u's chunk" % (tc, j)))
    module.add(VAndB32(dst=vgpr(out), src0=hex(chunksPerBlock - 1), src1=vgpr(unit), comment="%s: chunk in block" % tc))
    module.add(VLShiftLeftB32(dst=vgpr(out), shiftHex=hex(chunkBytes.bit_length() - 1), src=vgpr(out),
                              comment="%s: byte in block" % tc))
    module.add(VLShiftRightB32(dst=vgpr(unit), shiftHex=hex(chunksPerBlock.bit_length() - 1), src=vgpr(unit),
                               comment="%s: block = kStep * %u + group" % (tc, nG)))
    # + group * 512 (group of the tile plus the tile's first group)
    module.add(VAndB32(dst=vgpr(tmp), src0=hex(nG - 1), src1=vgpr(unit), comment="%s: group in tile" % tc))
    module.add(VAddU32(dst=vgpr(tmp), src0=sgpr(sGroup0), src1=vgpr(tmp), comment="%s: group" % tc))
    module.add(VLShiftLeftB32(dst=vgpr(tmp), shiftHex=hex(SCALE_128X4_BLOCK_BYTES.bit_length() - 1), src=vgpr(tmp),
                              comment="%s: group * %u" % (tc, SCALE_128X4_BLOCK_BYTES)))
    module.add(VAddU32(dst=vgpr(out), src0=vgpr(out), src1=vgpr(tmp), comment="%s: + group" % tc))
    # + kStep * (rows * 4)
    module.add(VLShiftRightB32(dst=vgpr(tmp), shiftHex=hex(nG.bit_length() - 1), src=vgpr(unit), comment="%s: k step" % tc))
    module.add(VMulLOU32(dst=vgpr(tmp), src0=sgpr(sKStep), src1=vgpr(tmp), comment="%s: k step bytes" % tc))
    module.add(VAddU32(dst=vgpr(out), src0=vgpr(out), src1=vgpr(tmp), comment="%s: 128x4 GR offset" % tc))

  writer.sgprPool.checkIn(s)
  writer.vgprPool.checkIn(v)
  return module


def _lraScale128x4Base(module, writer, kernel, ti, waveId):
  """sharedVgprLROffset[0] = byte of this wave's first M tile in the LDS image.

  The wave's first row in the image is its M offset plus, when the tile is
  smaller than a 128-row group, the tile's row within its group."""
  tc = ti.tc
  isA = tc == 'MXSA'
  waveTiles = ti.localMMATileGrid[0]
  rowsPerTile = ti.mmaTileShape[0]
  mWaves = kernel["MIWaveGroup"][0]
  out = ti.sharedVgprLROffset[0]
  tmp = writer.vgprPool.checkOut(1, tag="_lraScale128x4Base_tmp")
  if isA:
    module.add(VAndB32(dst=vgpr(out), src0=mWaves - 1, src1=vgpr(waveId), comment="%s: wave index in M" % tc))
  else:
    module.add(VLShiftRightB32(dst=vgpr(out), shiftHex=hex(mWaves.bit_length() - 1), src=vgpr(waveId),
                               comment="%s: wave index in N" % tc))
  s = writer.sgprPool.checkOut(1, tag="_lraScale128x4Base_s", preventOverflow=False)
  module.add(SMovB32(dst=sgpr(s), src=waveTiles * rowsPerTile, comment="%s: rows per wave" % tc))
  module.add(VMulLOU32(dst=vgpr(out), src0=sgpr(s), src1=vgpr(out), comment="%s: wave's first row" % tc))
  if ti.macroTile < SCALE_128X4_ROWS:
    module.add(SMulI32(dst=sgpr(s), src0=sgpr("WorkGroup%u" % (0 if isA else 1)), src1=ti.macroTile,
                       comment="%s: WG * MT" % tc))
    module.add(SAndB32(dst=sgpr(s), src0=sgpr(s), src1=SCALE_128X4_ROWS - 1, comment="%s: tile row in its group" % tc))
    module.add(VAddU32(dst=vgpr(out), src0=sgpr(s), src1=vgpr(out), comment="%s: + tile row" % tc))
  writer.sgprPool.checkIn(s)
  # group * 512 + (tile in group / 4) * 4
  module.add(VLShiftRightB32(dst=vgpr(tmp), shiftHex=hex(SCALE_128X4_ROWS.bit_length() - 1), src=vgpr(out),
                             comment="%s: group" % tc))
  module.add(VLShiftLeftB32(dst=vgpr(tmp), shiftHex=hex(SCALE_128X4_BLOCK_BYTES.bit_length() - 1), src=vgpr(tmp),
                            comment="%s: group * %u" % (tc, SCALE_128X4_BLOCK_BYTES)))
  module.add(VBfeU32(dst=vgpr(out), src0=vgpr(out), src1=(4 * rowsPerTile).bit_length() - 1, src2=1,
                     comment="%s: which dword of the lane's 8 bytes" % tc))
  module.add(VLShiftLeftB32(dst=vgpr(out), shiftHex=hex(2), src=vgpr(out), comment="%s: * 4" % tc))
  module.add(VAddU32(dst=vgpr(out), src0=vgpr(out), src1=vgpr(tmp), comment="%s: wave base" % tc))
  writer.vgprPool.checkIn(tmp)


# ---------------------------------------------------------------------------
# Scale GR load (DTL)
# ---------------------------------------------------------------------------

def emitScaleGRLoad(ti, writer, kernel):
  """Emit buffer_load_b128 DTL for scale data (global -> LDS)."""
  module = Module(f"Scale GR Load ({ti.tc})")
  tc = ti.tc

  isGlc = bool(kernel.get(f"NonTemporal{tc}", 0) & 0x1)
  isSlc = bool(kernel.get(f"NonTemporal{tc}", 0) & 0x2)
  isNT  = bool(kernel.get(f"NonTemporal{tc}", 0) & 0x4)

  module.add(SMovB32(dst=mgpr(0), src=sgpr(f"LocalWriteBaseAddr{tc}"),
             comment=f"scale{tc}: M0 = scaleLdsBase"))

  mubuf = MUBUFModifiers(offen=True, offset12=0, glc=isGlc, slc=isSlc, nt=isNT, lds=True)
  module.add(BufferLoadB128(dst=None, vaddr=vgpr(ti.sharedVgprGROffset[0]),
             saddr=sgpr(f"Srd{tc}", 4), soffset=0, mubuf=mubuf,
             comment=f"scale{tc}: DTL b128 load"))

  return module


# ---------------------------------------------------------------------------
# Scale LR load
# ---------------------------------------------------------------------------

def emitScaleLRLoad(ti, writer, kernel):
  """Emit ds_read_b32 for all scale groups."""
  module = Module(f"Scale LR Load ({ti.tc})")
  tc = ti.tc

  if ti.mxBlock == 0:
    return module

  numScaleGroups = (int(ti.lrGlobalSubtileGrid[0]) // ti.waveGroupSize) * int(ti.lrGlobalSubtileGrid[1])
  groupStride = int(ti.lrSubtileSize)

  for gid in range(numScaleGroups):
    dsOffset = groupStride * gid
    vdst = ti.vgprTiles[4 * gid].regList.indices[0]
    module.add(DSLoadB32(dst=vgpr(vdst),
               src=vgpr(ti.sharedVgprLROffset[0]),
               ds=DSModifiers(offset=dsOffset),
               comment=f"scale{tc}[group{gid}]: 4B from LDS"))

  return module


# ---------------------------------------------------------------------------
# Scale GR ptr update
# ---------------------------------------------------------------------------

def emitScaleGRPtrUpdate(ti, writer, kernel, holdOnLastIter=False):
  """Advance scale SRD base pointer by one depthU iteration."""
  # Deferred: SubtileGREmit imports this module, so it cannot be imported here
  # at module scope.
  from .SubtileGREmit import emitSrdAdvance

  module = Module()
  tc = ti.tc

  if ti.isScale128x4:
    # One DepthU of every row; rows is a runtime size, so it lives in Strides.
    module.addComment0("Scale SRD update: %s += Strides%s" % (tc, tc))
    emitSrdAdvance(module, tc, sgpr("Strides%s" % tc), writer, kernel, holdOnLastIter)
    return module
  inc = int(ti.lrSubtileSize * ti.lrGlobalSubtileGrid[1])
  module.addComment0("Scale SRD update: %s += %u" % (tc, inc))
  emitSrdAdvance(module, tc, inc, writer, kernel, holdOnLastIter)
  # Dual-period MXFP8 only: shrink num_records in lock-step with the base advance
  # so base+num_records stays pinned to the tile's scale-buffer end.  computeLoadSrd
  # sized Srd+2 one full ScaleGroupSpan high ((numLine+1)*span) precisely to absorb
  # this shrink: across the K-loop the base slides one span forward, so the window
  # stays wide enough for every real top-group read and tightens to exactly the tile
  # end at the last real epoch -- clamping the trailing phantom prefetch (which would
  # otherwise read one group past the scale allocation and fault at deep K).  Other
  # swizzled-scale kernels (e.g. MXFP4) keep the legacy fixed num_records.
  if kernel.get("_DualPeriodMXFP8"):
    module.add(SSubU32(dst=sgpr(f"Srd{tc}+2"), src0=sgpr(f"Srd{tc}+2"), src1=inc,
                       comment="shrink num_records in lock-step with base advance"))
  return module


# ---------------------------------------------------------------------------
# Scale LDS buffer swaps
# ---------------------------------------------------------------------------

def emitScaleGRLDSSwap(ti, writer, kernel):
  """Toggle scale GR DTL write target between double-buffer halves."""
  module = Module()
  tc = ti.tc
  module.addComment0("Emit code to swap %s GR m0 offsets"%tc)
  module.add(emitWriteBaseAdvance(writer, kernel, tc, f"LocalWriteBaseAddr{tc}", f"Swap{tc}"))
  return module


def emitScaleLRLDSSwap(ti, writer, kernel):
  """Toggle scale LR read offsets between double-buffer halves."""
  module = Module()
  module.addComment0("Emit code to swap %s LR vgpr offsets"%ti.tc)
  module.add(emitReadOffsetsAdvance(writer, kernel, ti.sharedVgprLROffset,
                                    ti.sharedVgprLROffsetSwap, ti.tc))
  return module


# =========================================================================
# Legacy Scale emit functions (moved from SubtileBasedKernel.py)
# =========================================================================

##################################################
# Compute the per-thread global-read (DTL) vaddr for scale tensor tc.
#
# With DTL (buffer_load lds=True) the same vaddr serves as:
#   - global byte offset from the SRD base  (where to read from global memory)
#   - LDS byte offset from M0               (where to write in LDS)
#
# Threads within a wave are split into groups of numThreadsPerGroup.
# Each group loads one contiguous subtile-column worth of scale bytes:
#
#   groupId  = serial / numThreadsPerGroup          (which scale column)
#   threadId = serial % numThreadsPerGroup           (position within group)
#
#   grOffset = groupId  * stride_bpe                (column byte offset via tensor stride)
#            + threadId * loadWidth                  (byte offset within column)
#
# Output: sharedVgprGROffset[0] = grOffset (used as vaddr in DTL load)
#
def _graTileAssignmentScaleSwizzledCommon(tc, writer, kernel):
  module = Module()

  module.addComment("Computing GR Offset for %s"%tc)

  # TODO: revisit property mappings below (lrSubtileSize,
  # lrGlobalSubtileGrid); add helpers on TileInfo if they recur across emit functions.
  ti_ = writer.states.mxsa.tileInfo if tc == 'MXSA' else writer.states.mxsb.tileInfo
  loadWidth = ti_.loadWidthGR
  loadWidthShift = loadWidth.bit_length() - 1

  # lrSubtileSize = LR subtile bytes (2x2 MMA tiles = 256B for FP4 scale).
  # This equals the old "2 * subtileSize" (2 M-adjacent [1,2] subtiles).
  # lrGlobalSubtileGrid[1] = K-dim subtile count = old localSubtileGrid[1].
  scaleGroupSize = ti_.lrSubtileSize
  numThreadsPerGroup = (scaleGroupSize * int(ti_.lrGlobalSubtileGrid[1])) // loadWidth

  vtmp = writer.vgprPool.checkOut(1, tag="_graTileAssignmentScaleSwizzledCommon_vtmp")

  stmp = writer.sgprPool.checkOut(1, tag="_graTileAssignmentScaleSwizzledCommon_stmp")

  # numThreadsPerGroup is the scale K-subtile count times constants that are all
  # powers of two, and MX rejects a non-power-of-two DepthU, so the split is a
  # shift and a mask.
  splitComment = ("%s: groupId = serial / %u, threadId = serial %% %u"
                  % (tc, numThreadsPerGroup, numThreadsPerGroup))
  module.add(VLShiftRightB32(dst=vgpr(vtmp),
             shiftHex=hex(numThreadsPerGroup.bit_length() - 1), src=vgpr("Serial"),
             comment=splitComment))
  module.add(VAndB32(dst=vgpr(ti_.sharedVgprGROffset[0]),
             src0=hex(numThreadsPerGroup - 1), src1=vgpr("Serial"),
             comment=splitComment))
  module.add(SLShiftLeftB32(sgpr(stmp), int(math.log2(ti_.bpe)), sgpr("ScaleGroupSpan%s"%tc), comment="*= bpe (%d)"%(ti_.bpe)))

  module.add(VMulLOU32(dst=vgpr(vtmp), src1=vgpr(vtmp), src0=sgpr(stmp), comment="Apply scale%s stride to each group"%tc))
  module.add(VLShiftLeftB32(dst=vgpr(ti_.sharedVgprGROffset[0]),
                            shiftHex=hex(loadWidthShift), src=vgpr(ti_.sharedVgprGROffset[0]),
                            comment="Scale by load width for each thread in group"))
  module.add(VAddU32(dst=vgpr(ti_.sharedVgprGROffset[0]), src0=vgpr(ti_.sharedVgprGROffset[0]), src1=vgpr(vtmp), comment="Final offset calc"))
  writer.vgprPool.checkIn(vtmp)
  writer.sgprPool.checkIn(stmp)

  return module

##################################################
# Generate GR offset calculation for scaleA/B (DTL).
#
# With DTL, vaddr serves as both the global read offset (from SRD)
# and the LDS write offset (from M0). Simple linear access:
#   grOffset = serial * scaleLoadWidth
#
def graTileAssignmentScaleSwizzled(writer, kernel):
  module = Module()
  if not kernel["ProblemType"].get("MXBlockA", 0) and not kernel["ProblemType"].get("MXBlockB", 0):
    return module
  for tc in ('MXSA', 'MXSB'):
    ti_ = writer.states.mxsa.tileInfo if tc == 'MXSA' else writer.states.mxsb.tileInfo
    if ti_.isScale128x4:
      module.add(_graTileAssignmentScale128x4(tc, writer, kernel))
    else:
      module.add(_graTileAssignmentScaleSwizzledCommon(tc, writer, kernel))
  return module


##################################################
# Apply wave partition offset for scale LR.
#
# Each wave reads from its assigned LDS partition for scale A or B.
#
#   MXSA: partition index = waveId % MIWaveGroup[0]  (M-direction wave index)
#   MXSB: partition index = waveId / MIWaveGroup[0]  (N-direction wave index)
#         Using MIWaveGroup[0] (not [1]) correctly handles asymmetric configs
#         (e.g. 4x1: all 4 M-waves share the same N partition -> index = 0).
#
# Output: sharedVgprLROffset[0] = partitionIndex * totalScaleBytes
#
def _applyScaleWavePartitionLROffset(module, writer, kernel, ti_, waveId):
  tc = ti_.tc

  # totalScaleBytes = bytes per wave partition in LDS for this scale tensor.
  # lrGlobalSubtileGrid[0] = M-dim LR subtile count (globalMMATileGrid[0] / lrSubtileShape[0])
  # lrGlobalSubtileGrid[1] = K-dim LR subtile count
  # lrSubtileSize = bytes per LR subtile (2x2 MMA tiles for FP4 scale)
  index = 0 if tc == 'MXSA' else 1
  totalScaleBytes = (int(ti_.lrGlobalSubtileGrid[0]) // kernel["MIWaveGroup"][index]) * int(ti_.lrGlobalSubtileGrid[1]) * int(ti_.lrSubtileSize)

  tmpSgpr = writer.sgprPool.checkOut(1, tag="_applyScaleWavePartitionLROffset_tmpSgpr")
  tmp = writer.vgprPool.checkOut(2, tag="_applyScaleWavePartitionLROffset_tmp")

  if tc == 'MXSA':
    module.add(VAndB32(dst=vgpr(tmp), src0=kernel["MIWaveGroup"][0]-1, src1=vgpr(waveId), comment="scale%s: waveId %% 2"%tc))
  else:
    module.add(VLShiftRightB32(dst=vgpr(tmp), shiftHex=int(math.log2(kernel["MIWaveGroup"][0])), src=vgpr(waveId), comment="scale%s: waveId / numWavesM"%tc))

  module.add(SMovB32(dst=sgpr(tmpSgpr), src=totalScaleBytes, comment="scale%s: scale region"%tc))
  module.add(VMulLOU32(dst=vgpr(ti_.sharedVgprLROffset[0]), src0=sgpr(tmpSgpr), src1=vgpr(tmp), comment="scale%s: partition offset"%tc))

  writer.vgprPool.checkIn(tmp)
  writer.sgprPool.checkIn(tmpSgpr)


##################################################
# Generate LR offset calculation for scaleA/B.
#
# Computes the per-lane LDS read offset for scale tensors. Called once
# during kernel setup; the resulting VGPRs are used every loop iteration.
#
# Final LR offset per lane:
#   lrOffset[lane] = wavePartitionOffset + laneId * 4 + ldsStartOffset
#
# where:
#   wavePartitionOffset  = partitionIndex * totalScaleBytes
#     MXSA partitionIndex = waveId % MIWaveGroup[0]   (M-direction)
#     MXSB partitionIndex = waveId / MIWaveGroup[0]   (N-direction)
#   laneId               = serial & (wavesize - 1)
#   ldsStartOffset       = writer.ldsStartOffsetMXSA/B
#
# LDS layout (double-buffered, one buffer shown):
#   [ DataA | DataB | ScaleA | ScaleB ]
#   ScaleA starts at ldsStartOffsetMXSA, ScaleB at ldsStartOffsetMXSB.
#
# After the LR offset is fully computed, the double-buffer swap VGPR is
# initialised here (not in localReadDTLInitCommonSwapVgpr, which runs
# before this function and would use uninitialised values):
#   swapVgpr = lrOffset XOR (lrOffset + ldsTotalSize)
# This lets localReadLDSBufferSwap toggle between buffer 0 and buffer 1.
#
def lraTileAssignmentScaleSwizzled(writer, kernel):
  return _lraTileAssignmentScaleSwizzled_legacy(writer, kernel)

def _lraTileAssignmentScaleSwizzled_legacy(writer, kernel):
  module = Module()
  if not kernel["ProblemType"].get("MXBlockA", 0) and not kernel["ProblemType"].get("MXBlockB", 0):
    return module
  tiA_ = writer.states.mxsa.tileInfo
  tiB_ = writer.states.mxsb.tileInfo
  module.addComment0("LR Offset Calculation for Scale Tensors")
  wavesize = kernel["WavefrontSize"]
  waveIdVgpr = writer.vgprPool.checkOut(1, tag="_lraTileAssignmentScaleSwizzled_legacy_waveIdVgpr")
  module.add(VLShiftRightB32(dst=vgpr(waveIdVgpr), shiftHex=hex(wavesize.bit_length()-1), src=vgpr("Serial"), comment="scale: waveId"))
  for ti_ in (tiA_, tiB_):
    if ti_.isScale128x4:
      _lraScale128x4Base(module, writer, kernel, ti_, waveIdVgpr)
    else:
      _applyScaleWavePartitionLROffset(module, writer, kernel, ti_, waveIdVgpr)
  writer.vgprPool.checkIn(waveIdVgpr)
  laneOffset = writer.vgprPool.checkOut(1, tag="_lraTileAssignmentScaleSwizzled_legacy_laneOffset")
  module.add(VAndB32(dst=vgpr(laneOffset), src0=vgpr("Serial"), src1=wavesize-1, comment="scale: laneId"))
  laneBytesTmp = writer.vgprPool.checkOut(1, tag="_lraTileAssignmentScaleSwizzled_legacy_laneBytes")
  for ti_ in (tiA_, tiB_):
    # A lane's scales are 4 bytes apart, or 8 in the 128x4 layout.
    laneBytes = SCALE_128X4_LANE_BYTES if ti_.isScale128x4 else 4
    module.add(VLShiftLeftB32(dst=vgpr(laneBytesTmp), shiftHex=hex(laneBytes.bit_length() - 1), src=vgpr(laneOffset),
                              comment="scale%s: laneId * %u" % (ti_.tc, laneBytes)))
    module.add(VAddU32(dst=vgpr(ti_.sharedVgprLROffset[0]), src0=vgpr(laneBytesTmp), src1=vgpr(ti_.sharedVgprLROffset[0]),
                       comment="scale%s: lrOffset += laneId * %u" % (ti_.tc, laneBytes)))
  writer.vgprPool.checkIn(laneBytesTmp)
  writer.vgprPool.checkIn(laneOffset)
  tmpSgpr = writer.sgprPool.checkOut(1, tag="_lraTileAssignmentScaleSwizzled_legacy_tmpSgpr")
  module.add(SMovB32(dst=sgpr(tmpSgpr), src=hex(writer.ldsStartOffsetMXSA), comment="scale: LDS offset for A scale"))
  module.add(VAddU32(dst=vgpr(tiA_.sharedVgprLROffset[0]), src0=vgpr(tiA_.sharedVgprLROffset[0]), src1=sgpr(tmpSgpr), comment="scaleA: +=LDS offset"))
  module.add(SMovB32(dst=sgpr(tmpSgpr), src=hex(writer.ldsStartOffsetMXSB), comment="scale: LDS offset for B scale"))
  module.add(VAddU32(dst=vgpr(tiB_.sharedVgprLROffset[0]), src0=vgpr(tiB_.sharedVgprLROffset[0]), src1=sgpr(tmpSgpr), comment="scaleB: +=LDS offset"))
  module.add(SMovB32(dst=sgpr(tmpSgpr), src=writer.ldsTotalSize, comment="scale: total LDS size for swap"))
  for ti_ in [tiA_, tiB_]:
    for i in range(len(ti_.sharedVgprLROffset)):
      vgprId     = ti_.sharedVgprLROffset[i]
      vgprSwapId = ti_.sharedVgprLROffsetSwap[i]
      module.add(VAddU32(dst=vgpr(vgprSwapId), src0=vgpr(vgprId), src1=sgpr(tmpSgpr), comment="scale%s: LR swap"%ti_.tc))
      module.add(VXorB32(dst=vgpr(vgprSwapId), src0=vgpr(vgprId), src1=vgpr(vgprSwapId), comment="scale%s: LR swap"%ti_.tc))
  writer.sgprPool.checkIn(tmpSgpr)
  return module

##################################################
# Scale GR: Load scale bytes from global memory directly to LDS (DTL).
#
# Uses BufferLoadB128 with lds=True. M0 is set to scaleLdsBase, and
# sharedVgprGROffset[0] = serial * scaleLoadWidth serves as both the
# global read offset (from SRD) and the LDS write offset (from M0).
def globalReadDoScaleSubtile(tc, writer, kernel, mt=None):
  module = Module()

  if not kernel["ProblemType"].get("MXBlockA", 0) and not kernel["ProblemType"].get("MXBlockB", 0):
    return module

  tileInfo = writer.states.mxsa.tileInfo if tc == 'MXSA' else writer.states.mxsb.tileInfo

  isGlc = bool(kernel["NonTemporal%s"%tc] & 0x1)
  isSlc = bool(kernel["NonTemporal%s"%tc] & 0x2)
  isNT  = bool(kernel["NonTemporal%s"%tc] & 0x4)

  assert len(tileInfo.sharedVgprGROffset) > 0, "Scale GR requires at least 1 GR offset VGPR"

  module.addComment0("Scale GR: %s (DTL: BufferLoadB128 -> LDS)" % tc)

  # Set M0 to scale LDS base address for DTL write destination
  module.add(SMovB32(dst=mgpr(0), src=sgpr("LocalWriteBaseAddr%s"%tc),
                     comment="scale%s: M0 = scaleLdsBase" % tc))

  # DTL load: data goes directly from global memory to LDS (no intermediate VGPR)
  mubuf = MUBUFModifiers(offen=True, offset12=0, glc=isGlc, slc=isSlc, nt=isNT, lds=True)
  if mt is None:
    scaleComment = "scale%s: DTL b128 load" % tc
  else:
    mt_s = " MT=n" if int(mt) == 0 else " MT=n+%d" % int(mt)
    scaleComment = "%s%s tile=0 K=0" % ("SA" if tc == "MXSA" else "SB", mt_s)
  # 128x4 scales may take several loads; load j lands j * threads chunks on.
  for j, voff in enumerate(tileInfo.sharedVgprGROffset[:max(1, tileInfo.numGRTotal)]):
    if j:
      module.add(SAddU32(dst=mgpr(0), src0=sgpr("LocalWriteBaseAddr%s" % tc),
                         src1=j * kernel["NumThreads"] * tileInfo.loadWidthGR,
                         comment="scale%s: M0 for load %u" % (tc, j)))
    module.add(BufferLoadB128(dst=None, vaddr=vgpr(voff),
                              saddr=sgpr("Srd%s" % tc, 4), soffset=0, mubuf=mubuf,
                              comment=scaleComment))

  return module

##################################################
# Scale LR: Read scale data from LDS into scale VGPRs (DSLoadB32).
#
# Each lane reads 4 bytes from LDS using ds_read_b32. The base address
# is sharedVgprLROffset[0] (computed by lraTileAssignmentScaleSwizzled).
# MMA tile and subtile selection is done via constant ds_offset at emit time.
#
# Each 32-bit VGPR holds 4 E8M0 scale bytes; opsel/opsel_hi selects
# the correct byte per MFMA invocation.
#
def emitSubtileScaleDsRead(tc, writer, kernel, scaleGroupIdx):
  """Emit a single DSLoadB32 for a scale group (2 M-adjacent [1,2] subtiles).
  Each ds_read_b32 loads 4 bytes = 4 E8M0 scale values into one VGPR."""
  module = Module()
  tileInfo = writer.states.mxsa.tileInfo if tc == 'MXSA' else writer.states.mxsb.tileInfo

  if tileInfo.mxBlock == 0:
    return module

  # TileInfo LR subtile (2,2) already spans 2 M-adjacent tiles -> stride = lrSubtileSize.
  # Legacy TileInfo subtile (1,2) spans 1 M-tile -> stride = 2 * subtileSize.
  if hasattr(tileInfo, 'lrSubtileSize'):
    groupStride = int(tileInfo.lrSubtileSize)
  else:
    groupStride = 2 * tileInfo.subtileSize
  dsOffset = groupStride * scaleGroupIdx
  vdst = tileInfo.vgprTiles[4 * scaleGroupIdx].regList.indices[0]
  module.add(DSLoadB32(dst=vgpr(vdst),
                       src=vgpr(tileInfo.sharedVgprLROffset[0]),
                       ds=DSModifiers(offset=dsOffset),
                       comment="scale%s[group%u]: load 4B from LDS" % (tc, scaleGroupIdx)))
  return module

def localReadDoScaleSubtile(tc, writer, kernel):
  """Emit scale ds_reads for all scale groups (PGR=0 path)."""
  module = Module()

  if not kernel["ProblemType"].get("MXBlockA", 0) and not kernel["ProblemType"].get("MXBlockB", 0):
    return module

  tileInfo = writer.states.mxsa.tileInfo if tc == 'MXSA' else writer.states.mxsb.tileInfo

  # Iterate over scale groups: one ds_read per 2 M-adjacent subtiles
  numScaleGroups = math.ceil(tileInfo.localSubtileGrid[0] / 2) * tileInfo.localSubtileGrid[1]
  for gid in range(numScaleGroups):
    module.add(emitSubtileScaleDsRead(tc, writer, kernel, gid))

  return module

##################################################
# Scale SRD pointer update: advance scale SRD by scaleDepthU * scaleBpe bytes.
#
def globalReadScalePtrUpdates(tc, writer, kernel, holdOnLastIter=False):
  ti_ = writer.states.mxsa.tileInfo if tc == 'MXSA' else writer.states.mxsb.tileInfo
  return emitScaleGRPtrUpdate(ti_, writer, kernel, holdOnLastIter)

##################################################
# Subroutine to generate DTL M0 LDS buffer swap
#
# For Swizzled Scales each wave will collectively stream
# the scale values
#
def globalReadScaleSwizzledDTLInitCommonSgpr(writer, kernel):
  module = Module()

  wavesize = kernel["WavefrontSize"]
  vgprWaveId = writer.vgprPool.checkOut(1, tag="globalReadScaleSwizzledDTLInitCommonSgpr_vgprWaveId")
  module.addComment0("Compute shared offsets used by m0 in DTL loads")
  module.add(VLShiftRightB32(dst=vgpr(vgprWaveId), shiftHex=hex(wavesize.bit_length()-1), src=vgpr("Serial"), comment="Wave Id"))

  tiMXSA_ = writer.states.mxsa.tileInfo
  tiMXSB_ = writer.states.mxsb.tileInfo

  loadWidth = tiMXSA_.loadWidthGR

  bytesPerLoad = loadWidth * wavesize
  module.add(VLShiftLeftB32(dst=vgpr(vgprWaveId), shiftHex=hex((bytesPerLoad).bit_length()-1), src=vgpr(vgprWaveId), comment="Apply wave-specific common offset (%u) for A/B"%bytesPerLoad))

  module.add(SNop(waitState=0, comment="Wait for VGPR to be ready"))
  for ti_ in (tiMXSA_, tiMXSB_):
    base = sgpr("LocalWriteBaseAddr%s" % ti_.tc)
    module.add(VReadfirstlaneB32(dst=base, src=vgpr(vgprWaveId), comment="Store base LDS offset, will be modified"))
    if ti_.isScale128x4:
      # The wave's first chunk of the image, wrapping past its end.
      module.add(SAndB32(dst=base, src0=base, src1=hex(scale128x4ImageChunks(ti_, kernel) * loadWidth - 1),
                         comment="%s: wave's first chunk of the image" % ti_.tc))
  module.add(SAddU32(dst=sgpr("LocalWriteBaseAddrMXSA"), src0=sgpr("LocalWriteBaseAddrMXSA"), src1=hex(writer.ldsStartOffsetMXSA), comment=""))
  module.add(SAddU32(dst=sgpr("LocalWriteBaseAddrMXSB"), src0=sgpr("LocalWriteBaseAddrMXSB"), src1=hex(writer.ldsStartOffsetMXSB), comment=""))

  module.add(SAddU32(dst=sgpr("SwapMXSA"), src0=sgpr("LocalWriteBaseAddrMXSA"), src1=writer.ldsTotalSize, comment=""))
  module.add(SXorB32(dst=sgpr("SwapMXSA"), src0=sgpr("LocalWriteBaseAddrMXSA"), src1=sgpr("SwapMXSA"), comment=""))
  module.add(SAddU32(dst=sgpr("SwapMXSB"), src0=sgpr("LocalWriteBaseAddrMXSB"), src1=writer.ldsTotalSize, comment=""))
  module.add(SXorB32(dst=sgpr("SwapMXSB"), src0=sgpr("LocalWriteBaseAddrMXSB"), src1=sgpr("SwapMXSB"), comment=""))

  writer.vgprPool.checkIn(vgprWaveId)
  return module
