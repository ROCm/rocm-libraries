# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

################################################################################
# GR (global read) emit and alloc dispatch.
#
# singledispatch over GR tag sentinels (GRTag_1x2, GRTag_TLU1, etc.).
# ABGRTile calls these via self.config.tag as the dispatch key.
#
# Structure:
#   1. Dispatch bases       — @singledispatch declarations
#   2. Implementations      — logic functions decorated with @register
#
# To add a new GR shape: define a new tag in SubtileGeometry.py, add geometry
# instances with that tag, and register a new implementation below.
# LR emit lives in a separate file (SubtileLREmit.py).
################################################################################

import contextlib
from ...ExecutionPolicy import isPersistentDataParallel
from ...Common.Utilities import SWIZZLE_DTL_OFFSET12_MAX, swizzleTensorMaxDepthU
import math
from functools import singledispatch

from rocisa.code import Module
from rocisa.container import DPPModifiers, EXEC, MUBUFModifiers, VCC, vgpr, sgpr, mgpr
from rocisa.enum import RegisterType
from rocisa.instruction import (
    BufferLoadB128,
    SAddCU32, SAddU32, SAddU64, SAndB32, SMaxI32, SMinU32, SMovB32, SMovB64, SMulI32,
    SNop, SOrB32, SSubI32, SSubU32, SXorB32,
    SCBranchSCC1, SCmpEQU32, SCmpLeU32, SCSelectB32, SEndpgm,
    SLShiftLeftB64, SLShiftRightB32,
    VAddU32, VAndB32, VBfeU32, VCmpLtI32, VCmpXEqU32, VCndMaskB32,
    VLShiftLeftB32, VLShiftRightB32, VMovB32, VOrB32,
    TensorLoadToLds,
    VMadU32U24, VMulLOU32, VMulU32U24, VReadfirstlaneB32, VSubU32, VXorB32,
)

from .SubtileFp6Cachelines import GROUP_ROWS, CACHELINE_BYTES, UNIT_BYTES
from .SubtileGeometry import (
    RegList,
    GRTag_1x1, GRTag_1x2, GRTag_2x2, GRTag_TLU1,
    sharedSwizzleBpe,
)
from .SubtileLsu import (emitAddLsuSgprOffset, emitLsuGlobalKOffset, ldsGroupStride,
                         lsuEnabled, waveIdInLsuGroup, wavesPerLsuGroup)
from .SubtileScaleEmit import emitScaleGRLDSSwap
from .SubtileTLUSwizzle import (selectTLUSwizzle, selectTLUColScatter, stripStrideBytes,
                                tluPadBytes, grLoadBlockBytes)

from math import ceil, log, log2, prod
from rocisa.code import Label
from rocisa.functions import vectorMultiplyBpe
from ...Common import INDEX_CHARS
from ...SolutionStructs.Utilities import isSubtileIterateMode as _isSubtileIterateMode
from ...Common.Utilities import isMxf4SubtilePath, SWIZZLE_BLOCK_ROWS, SWIZZLE_FP6_BLOCK_BYTES, SWIZZLE_FP6_BLOCK_K
from ...Common.DataType import DataType


def _ldsRowBankSize(writer) -> int:
  """Bytes spanned by one full row of LDS banks."""
  archCaps = writer.states.archCaps
  return archCaps["LDSBankCount"] * archCaps["LDSBankWidth"]


def _grRowTiling(writer, tileInfo):
  """(loads per subIterK row, subIterK rows per LDS bank row) for a row-major operand.

  A subIterK row has to divide into whole loads and fit inside one bank row.
  Both hold for every geometry Solution.py admits.
  """
  subIterKBytes = tileInfo.subIterKBytes
  ldsRowBankSize = _ldsRowBankSize(writer)
  assert subIterKBytes % tileInfo.loadWidthGR == 0
  assert subIterKBytes <= ldsRowBankSize
  return subIterKBytes // tileInfo.loadWidthGR, ldsRowBankSize // subIterKBytes


################################################################################
# 1. Dispatch bases
################################################################################

@singledispatch
def _emitGlobalReadOffset(tag, tile, ti, writer, kernel):
  raise NotImplementedError(f"emitGlobalReadOffset not implemented for {type(tag).__name__}")

@singledispatch
def _emitGlobalRead(tag, tile, ti, writer, kernel):
  raise NotImplementedError(f"emitGlobalRead not implemented for {type(tag).__name__}")

@singledispatch
def _emitLocalWrite(tag, tile, ti, writer, kernel):
  raise NotImplementedError(f"emitLocalWrite not implemented for {type(tag).__name__}")

@singledispatch
def _allocGROffsetRegisters(tag, tile, ti, writer, kernel):
  raise NotImplementedError(f"allocGROffsetRegisters not implemented for {type(tag).__name__}")

@singledispatch
def _deallocGROffsetRegisters(tag, tile, ti, writer, kernel):
  raise NotImplementedError(f"deallocGROffsetRegisters not implemented for {type(tag).__name__}")

@singledispatch
def _emitDTLInit(tag, tile, ti, writer, kernel):
  raise NotImplementedError(f"emitDTLInit not implemented for {type(tag).__name__}")

@singledispatch
def _emitGRLDSBufferSwap(tag, tile, ti, writer, kernel):
  raise NotImplementedError(f"emitGRLDSBufferSwap not implemented for {type(tag).__name__}")

@singledispatch
def _emitGRPtrUpdate(tag, tile, ti, writer, kernel, holdOnLastIter=False,
                     tightenLimit=False):
  raise NotImplementedError(f"emitGRPtrUpdate not implemented for {type(tag).__name__}")

# Stubs for tags not yet implemented.
_stub = lambda *args, **kwargs: None


def emitSrdAdvance(module, tc, inc, writer, kernel=None, holdOnLastIter=False,
                   tightenLimit=False):
  """Advance Srd{tc}'s base pointer by inc bytes.

  tightenLimit shrinks Srd+2 by the same inc. Srd+2 is a byte count measured from
  the base, so an advance that leaves it alone moves the end of the window forward
  with the base. That is deliberate in the main loop, where Srd+2 is a generous
  tile-boundary limit and every K-block inside it is valid. The tail loop is the
  exception: computeTailLoopSrdLimit has just tightened Srd+2 so the window ends at
  K_rem, and a multi-unroll tail advances the base between its uids. Without the
  matching shrink the second uid's window ends inc bytes past the data, its
  out-of-range lanes read live memory instead of clamping to zero, and an FP8 NaN
  encoding there survives the scale mask (a masked scale is 0x00 = 2^-127, not
  zero). The result is a NaN whose appearance depends on what the allocator left
  behind.

  holdOnLastIter suppresses the advance when the K-block that the PGR=2 pre-loop's
  second prefetch cluster would read does not exist at all. It is set only for the
  pre-loop advance that sits between the two clusters. When the whole summation
  fits in one DepthU the pre-loop branches straight to the NLL, which reads only
  cluster 1's LDS buffer, so cluster 2 prefetches a K-block past the end of the
  tensor. Its loads still have to issue -- the pre-loop's vmcnt(N) counts on them
  -- so instead of skipping them we leave the SRD in place and let them re-read
  cluster 1's K-block. Srd+2 is a fixed tile-boundary limit rather than a distance
  to the end of the tensor, so nothing else would clip them and they run off the
  end of the allocation (hipErrorIllegalAddress on the MX scale tensors, whose
  allocations are small enough to end on a mapping boundary).

  The hold must not fire when a K-tail follows a single unrolled iteration. There
  cluster 2's K-block is the tail's own block: it exists (partially), and the tail
  loop reads it through this same SRD, so holding makes the tail re-MAC K-block 0.
  The condition is therefore "hold iff sizeL <= DepthU", expressed as
  LoopCounterL <= (0 if the tail runs else 1). The tail test mirrors
  calculateLoopNumIter's own SizesSum % DepthU.
  """
  if not holdOnLastIter or not isMxf4SubtilePath(kernel):
    module.add(SAddU32(dst=sgpr(f"Srd{tc}"), src0=sgpr(f"Srd{tc}"), src1=inc,
                       comment=f"{tc}: advance SRD by {inc} bytes"))
    module.add(SAddCU32(dst=sgpr(f"Srd{tc}+1"), src0=sgpr(f"Srd{tc}+1"), src1=0,
                        comment=f"{tc}: carry"))
    _emitSrdLimitShrink(module, tc, inc, tightenLimit)
    return

  depthU = kernel["DepthU"]
  assert (depthU & (depthU - 1)) == 0, "PGR=2 pre-loop SRD hold assumes DepthU is a power of two"
  tmp = writer.sgprPool.checkOut(1, tag=f"emitSrdAdvance_{tc}", preventOverflow=False)
  module.add(SAndB32(dst=sgpr(tmp), src0=sgpr("SizesSum+%u" % writer.states.unrollIdx),
                     src1=depthU - 1,
                     comment="tail = SizesSum %% DepthU (0 => NLL is terminal)"))
  module.add(SCmpEQU32(src0=sgpr(tmp), src1=0, comment="no tail loop?"))
  module.add(SCSelectB32(dst=sgpr(tmp), src0=1, src1=0,
                         comment="hold threshold: 1 without a tail, 0 with one"))
  module.add(SCmpLeU32(src0=sgpr("LoopCounterL"), src1=sgpr(tmp),
                       comment="sizeL <= DepthU? (cluster 2 has no K-block to read)"))
  module.add(SCSelectB32(dst=sgpr(tmp), src0=0, src1=inc,
                         comment=f"{tc}: hold SRD rather than read past the tensor"))
  module.add(SAddU32(dst=sgpr(f"Srd{tc}"), src0=sgpr(f"Srd{tc}"), src1=sgpr(tmp),
                     comment=f"{tc}: advance SRD by {inc} bytes"))
  module.add(SAddCU32(dst=sgpr(f"Srd{tc}+1"), src0=sgpr(f"Srd{tc}+1"), src1=0,
                      comment=f"{tc}: carry"))
  _emitSrdLimitShrink(module, tc, inc, tightenLimit)
  writer.sgprPool.checkIn(tmp)


def _emitSrdLimitShrink(module, tc, inc, tightenLimit):
  """Hold Srd+2's end fixed across a base advance of inc bytes."""
  if not tightenLimit:
    return
  limit = sgpr(f"Srd{tc}+2")
  module.add(SSubU32(dst=limit, src0=limit, src1=inc,
                     comment=f"{tc}: keep the tail-tight limit's end fixed across the advance"))
  module.add(SCSelectB32(dst=limit, src0=0, src1=limit,
                         comment=f"{tc}: clamp to 0 when this unroll holds no valid K"))


_emitGlobalReadOffset.register(GRTag_TLU1)(_stub)
_emitGlobalRead.register(GRTag_TLU1)(_stub)
for _tag in (GRTag_1x1, GRTag_1x2, GRTag_2x2, GRTag_TLU1):
  _emitLocalWrite.register(_tag)(_stub)


################################################################################
# 2. Implementations — TLU=0 (shared by GRTag_1x2 and GRTag_2x2)
################################################################################

@_emitGlobalReadOffset.register(GRTag_1x1)
@_emitGlobalReadOffset.register(GRTag_1x2)
@_emitGlobalReadOffset.register(GRTag_2x2)
def _emitGROffset_TLU0(tag, tile, ti, writer, kernel):
  return Module(f"GR Offset TLU0 ({ti.tc})")  # STUB — legacy path in graTileAssignment


@_allocGROffsetRegisters.register(GRTag_1x1)
@_allocGROffsetRegisters.register(GRTag_1x2)
@_allocGROffsetRegisters.register(GRTag_2x2)
@_allocGROffsetRegisters.register(GRTag_TLU1)
def _allocGROffsetRegs_TLU0(tag, tile, ti, writer, kernel):
  """Allocate GR offset registers for TLU=0 shapes.

  Two register groups are allocated:

  1. sharedVgprGROffset[]: one VGPR per GR load within a subtile.
     These hold per-lane byte offsets for buffer_load (colId * loadWidth +
     rowOffset * stride * bpe).  Shared across all subtile rows — only the
     soffset changes between rows.

  2. localSubtilesRegister[]: one RegList per perpendicular subtile row.
     Each entry holds the constant M-direction offset (soffset) that shifts
     the shared VGPR offset to the correct subtile row.

     Row 0 needs no offset (soffset=0), so its RegList is left empty.
     Row 1+ gets either:
       - 1 SGPR (preferred): used as the soffset field in buffer_load.
         The shared VGPR offset is reused as-is across rows.
       - numGRPerSubtile VGPRs (fallback when SGPRs exhausted): each VGPR
         has the shared offset + row offset baked in, replacing soffset.
  """
  # TDM handles global reads without per-lane VGPRs
  hasTDM = kernel.get("enableTDMA", False) and kernel.get("enableTDMB", False)
  if hasTDM:
    tile.sharedVgprGROffset = []
    ti.localSubtilesRegister = []
    return

  if ti.fp6Paired:
    _allocGROffsetRegsFp6Paired(tile, ti, writer)
    return

  # Per-lane byte offsets: one VGPR per GR load within a subtile
  tile.sharedVgprGROffset = []
  for i in range(ti.numGRPerSubtile):
    tile.sharedVgprGROffset.append(writer.vgprPool.checkOut(1, tag="_allocGROffsetRegs_TLU0_sharedVgprGROffset"))
  # Cacheline images take the subtile-row offset in an address VGPR (emitSingleBufferLoad).
  ti.grAddrVgpr = (writer.vgprPool.checkOut(1, tag="_allocGROffsetRegs_grAddrVgpr")
                   if ti.isCachelineImages else None)

  # Per-subtile-row soffset registers.
  # perpDimSize = how many GR subtile shapes tile the perpendicular (M) dimension
  # per wave. Each position needs its own soffset register.
  ti.localSubtilesRegister = []
  # perpDimSize: distinct soffset positions in M = how many localSubtile rows
  # need their own soffset register.  localGRGranularity[0] tells how many
  # consecutive localSubtile rows one GR load covers (>1 only for bc==1 with
  # wave-cooperative expansion, i.e. loadRatioGR > 1).
  localSubtileRowCount = int(ti.localSubtileGrid[0])
  gran = tile.localGRGranularity(ti.grLoadWaves)
  perpDimSize = math.ceil(localSubtileRowCount / gran[0])
  tmpSgprBuffer = 3
  sgprLimit = writer.states.regCaps["MaxSgpr"] - tmpSgprBuffer

  for reg_idx in range(perpDimSize):
    useSgpr = writer.sgprPool.size() < sgprLimit
    if useSgpr:
      rl = RegList(writer.sgprPool, RegisterType.Sgpr)
    else:
      rl = RegList(writer.vgprPool, RegisterType.Vgpr)
    ti.localSubtilesRegister.append(rl)
    # Row 0 is the base position — no soffset needed, RegList stays empty.
    if reg_idx == 0:
      continue
    if useSgpr:
      # SGPR path: 1 register for soffset, shared VGPR offset reused.
      rl.alloc(preventOverflow=False)
    else:
      # VGPR fallback: one VGPR per GR load, each with soffset baked in.
      for i in range(ti.numGRPerSubtile):
        rl.alloc(preventOverflow=False)


@_deallocGROffsetRegisters.register(GRTag_1x1)
@_deallocGROffsetRegisters.register(GRTag_1x2)
@_deallocGROffsetRegisters.register(GRTag_2x2)
@_deallocGROffsetRegisters.register(GRTag_TLU1)
def _deallocGROffsetRegs_TLU0(tag, tile, ti, writer, kernel):
  """Deallocate GR offset registers for TLU=0 shapes."""
  if isinstance(tile.sharedVgprGROffset, list):
    for voff in tile.sharedVgprGROffset:
      writer.vgprPool.checkIn(voff)
    tile.sharedVgprGROffset = []
  if isinstance(ti.localSubtilesRegister, list):
    for rl in ti.localSubtilesRegister:
      rl.dealloc()
    ti.localSubtilesRegister = []
  if ti.grAddrVgpr is not None:
    writer.vgprPool.checkIn(ti.grAddrVgpr)
    ti.grAddrVgpr = None


def _fp6PairedKStepInImmediate(ti, sId1):
  """Whether K step sId1's global offset fits the 12-bit load immediate."""
  return sId1 * ti.fp6KStepBytes <= SWIZZLE_DTL_OFFSET12_MAX


def _allocGROffsetRegsFp6Paired(tile, ti, writer):
  """One per-lane GR offset VGPR per load of the wave's atom (TileInfo.fp6Paired),
  and an address VGPR for K steps past the load immediate."""
  tile.sharedVgprGROffset = [writer.vgprPool.checkOut(1, tag="_allocGROffsetRegsFp6Paired")
                             for _ in range(ti.fp6PairedRounds)]
  ti.grAddrVgpr = (writer.vgprPool.checkOut(1, tag="_allocGROffsetRegs_grAddrVgpr")
                   if not _fp6PairedKStepInImmediate(ti, int(ti.localSubtileGrid[1]) - ti.fp6PairKSteps) else None)
  ti.localSubtilesRegister = []


def _globalKBytes(ti, sId1):
  """Global byte offset of K-subtile sId1 along a row."""
  return sId1 * int(ti.mmaTileShape[1] * ti.subtileShape[1] * ti.globalBpe)


# --- GR load emit (TLU=0) ---------------------------------------------------

@_emitGlobalRead.register(GRTag_1x1)
@_emitGlobalRead.register(GRTag_1x2)
@_emitGlobalRead.register(GRTag_2x2)
def _emitGR_TLU0(tag, tile, ti, writer, kernel):
  """Emit buffer_load_dwordx4 (DTL) for all subtiles in the local grid.

  For each subtile (sId0, sId1):
    - Computes LDS write address (m0) from LocalWriteBaseAddr + subtile offset.
    - Emits buffer_load_b128 with lds=True (direct-to-LDS).
    - Uses soffset (SGPR path) or baked VGPR offset for the subtile row.

  When loadRatioGR > 1, multiple subtiles share one GR load; only the first
  subtile in each group emits the load.
  """
  module = Module(f"GR Load TLU0 ({ti.tc})")
  tc = ti.tc
  perpDimSize = len(ti.localSubtilesRegister)

  # TODO: Remove legacy TileInfo dependency after full migration.
  # Currently uses legacy's grid/sizes because subtileShape expansion in for_kernel
  # changes subtileSize/localSubtileGrid/loadRatioGR, which must match the LDS
  # layout computed from legacy values.
  legacyTi = getattr(writer.states, tc.lower()).tileInfo
  localGrid0 = int(legacyTi.localSubtileGrid[0])
  localGrid1 = int(legacyTi.localSubtileGrid[1])
  legacyLoadRatio = legacyTi.loadRatioGR

  for j in range(localGrid1):
    for i in range(localGrid0):
      slowId = i
      if legacyLoadRatio == 2.0:
        slowId = int(i // legacyLoadRatio)
      reg_idx = slowId

      # Skip duplicate loads when loadRatio > 1
      if legacyLoadRatio > 1:
        linearId = j * localGrid0 + i
        grBaseId = int(linearId // legacyLoadRatio)
        firstInGroup = int(grBaseId * legacyLoadRatio)
        if linearId != firstInGroup:
          continue

      rl = ti.localSubtilesRegister[min(reg_idx, perpDimSize - 1)]
      offsetK = _globalKBytes(ti, j)
      if ti.isPreShuffled:
        offsetK = _preShuffledKStepBytes(ti, offsetK)

      module.addComment0(f"GR load {tc} subtile [{i},{j}]")

      WriteBaseAddr = f"LocalWriteBaseAddr{tc}"

      for gr_idx in range(legacyTi.numGRPerSubtile):
        m0Offset = legacyTi.ldsLoadOffset(gr_idx) + legacyTi.ldsSubtileOffset(i, j)
        module.add(SAddU32(dst=mgpr(0), src0=sgpr(WriteBaseAddr), src1=(m0Offset - offsetK)))
        mubuf = MUBUFModifiers(offen=True, offset12=offsetK, lds=True, **_ntModifiers(kernel, tc))

        use_sgpr = rl.is_sgpr if len(rl) > 0 else True
        soffset = rl.ref(0) if len(rl) > 0 and use_sgpr else 0
        voff = tile.sharedVgprGROffset[gr_idx] if use_sgpr or len(rl) == 0 else rl.indices[gr_idx]
        module.add(BufferLoadB128(dst=None, vaddr=vgpr(voff), saddr=sgpr(f"Srd{tc}", 4),
                   soffset=soffset, mubuf=mubuf, comment=f"GR{gr_idx} [{i},{j}]"))

  return module


# --- DTL init (TLU=0) -------------------------------------------------------

@_emitDTLInit.register(GRTag_1x1)
@_emitDTLInit.register(GRTag_1x2)
@_emitDTLInit.register(GRTag_2x2)
@_emitDTLInit.register(GRTag_TLU1)
def _emitDTLInit_TLU0(tag, tile, ti, writer, kernel):
  return Module(f"DTL Init ({ti.tc})")  # STUB — legacy path in globalReadDTLInitCommonSgpr


# --- GR LDS buffer swap (TLU=0) ---------------------------------------------

@_emitGRLDSBufferSwap.register(GRTag_1x1)
@_emitGRLDSBufferSwap.register(GRTag_1x2)
@_emitGRLDSBufferSwap.register(GRTag_2x2)
@_emitGRLDSBufferSwap.register(GRTag_TLU1)
def _emitGRLDSSwap_TLU0(tag, tile, ti, writer, kernel):
  """Toggle GR DTL write target between double-buffer halves.

  XOR LocalWriteBaseAddr with Swap to flip to the other LDS buffer.
  """
  module = Module()
  tc = ti.tc
  module.addComment0("Emit code to swap %s GR m0 offsets"%tc)
  if not ti.singleLdsBuffer:
    module.add(SXorB32(dst=sgpr(f"LocalWriteBaseAddr{tc}"),
               src0=sgpr(f"LocalWriteBaseAddr{tc}"), src1=sgpr(f"Swap{tc}"),
               comment=""))
  return module


# --- GR pointer update (TLU=0) ----------------------------------------------

@_emitGRPtrUpdate.register(GRTag_1x1)
@_emitGRPtrUpdate.register(GRTag_1x2)
@_emitGRPtrUpdate.register(GRTag_2x2)
def _emitGRPtrUpdate_TLU0(tag, tile, ti, writer, kernel, holdOnLastIter=False,
                          tightenLimit=False):
  """Advance SRD base pointer by one depthU iteration (depthU * bpe bytes)."""
  tc = ti.tc
  # TDM path: advance Address{tc} and sync the TDM descriptor instead of SRD.
  if kernel.get("enableTDM%s" % tc, False):
    module = Module(f"TDM GR Ptr Update ({tc})")
    inc = int(ti.loopDepthUBytes)
    module.addComment0("TDM addr update: %s += %u" % (tc, inc))
    module.add(SAddU64(dst=sgpr("Address%s" % tc, 2), src0=sgpr("Address%s" % tc, 2), src1=inc))
    group0 = "tdm%sGroup0" % tc
    module.add(SMovB64(dst=sgpr("%s+2" % group0, 2), src=sgpr("Address%s" % tc, 2), comment="sync descriptor global addr"))
    module.add(SOrB32(dst=sgpr("%s+3" % group0), src0=sgpr("%s+3" % group0), src1=hex(2 << 30), comment="restore type field"))
    return module

  module = Module(f"GR Ptr Update ({tc})")
  # Host-pre-shuffled data interleaves one K tile across all rows of an MFMA
  # tile, so advancing one DepthU consumes 16 contiguous row fragments.
  rowMultiplier = ti.mmaTileShape[0] if ti.isPreShuffled else 1
  inc = int(ti.loopDepthUGlobalBytes * rowMultiplier)
  emitSrdAdvance(module, tc, inc, writer, kernel, holdOnLastIter, tightenLimit)
  return module


@_emitGRPtrUpdate.register(GRTag_TLU1)
def _emitGRPtrUpdate_TLU1(tag, tile, ti, writer, kernel, holdOnLastIter=False,
                          tightenLimit=False):
  """Advance the SRD base pointer by one DepthU K-window.

  holdOnLastIter is accepted so this shares the dispatcher's signature, but it is
  deliberately not honoured here. The hold is a TLU=0 (TN) optimization: it relies
  on cluster 2 being able to harmlessly re-read cluster 1's K-block, which only
  holds for the pre-loop shape the TN path builds. GRTag_TLU1 covers the NN/NT/TT
  layouts, where applying it miscompares. Leaving the advance unconditional keeps
  those kernels byte-identical to the unoptimized path.

  The free dim is unit-stride here and K is strided, so a DepthU window spans
  DepthU * bpe * strideK bytes.  depthUBytes is already DepthU * bpe, so it only
  needs scaling by the runtime K stride.  When K is itself unit-stride the window
  is the plain TLU=0 advance, which that case and the TDM path both defer to.

  The window lands in the persistent GlobalReadIncs{tc} rather than a pool temp.
  PostLoopStoreInNll weaves the fused store's coordinate VALU into this block's
  MFMA gaps (LogicalScheduler._emitNGLL), and that splice happens AFTER both
  streams are generated -- so a temp whose allocTmpSgpr scope has already closed
  gets handed out again to the coord stream and the two live ranges overlap. A
  pinned register cannot be re-handed. The pin is guaranteed here: this branch
  writes Srd{tc}, so BufferLoad is on (globalReadIncsUseVgpr False), and TLU=1
  keeps useConstSgprGlobalReadIncs off, so numSgprGlobalReadIncs{tc} >= 1 and
  removeGROffsetsVariableSgprsFromPool holds it out of the pool for the whole
  loop. The value is also exactly what GlobalReadIncs{tc} is defined to hold.
  """
  tc = ti.tc
  strideK = writer.strideRef(tc, kernel["ProblemType"]["IndexUnroll"])
  if kernel.get("enableTDM%s" % tc, False) or writer.isConstUnitStride(strideK):
    return _emitGRPtrUpdate_TLU0(tag, tile, ti, writer, kernel,
                                 tightenLimit=tightenLimit)

  module = Module(f"GR Ptr Update ({tc})")
  inc = int(ti.loopDepthUBytes)
  incSgpr = writer.globalReadIncsOperand(tc, writer.states.unrollIdx)
  assert not isinstance(incSgpr, str), \
    f"GR Ptr Update ({tc}): TLU=1 must hold its K-window in a GlobalReadIncs SGPR"
  module.add(SMulI32(dst=incSgpr, src0=inc, src1=strideK,
             comment=f"{tc}: DepthU*bpe({inc}) * strideK (NT K-window bytes)"))
  module.add(SAddU32(dst=sgpr(f"Srd{tc}"), src0=sgpr(f"Srd{tc}"), src1=incSgpr,
             comment=f"{tc}: advance SRD by DepthU K-window"))
  module.add(SAddCU32(dst=sgpr(f"Srd{tc}+1"), src0=sgpr(f"Srd{tc}+1"), src1=0,
             comment=f"{tc}: carry"))
  _emitSrdLimitShrink(module, tc, incSgpr, tightenLimit)
  return module


def emitLsuGroupKOffset(writer, kernel):
  """Move each LocalSplitU group onto its own K slice of A and B.

  Group g begins at K = g*DepthU/L instead of 0.  That displacement is one
  group's K extent, which is the per-iteration advance above divided by
  LocalSplitU: the advance steps over every group's slice at once
  (loopDepthUBytes) and a group owns one of them (depthUBytes).  The two are
  deliberately written to the same shape -- rowMultiplier for pre-shuffled
  data, strideK when K is strided -- because a disagreement between them is
  not a crash but a group MACing a K range it never read.

  Only the SRD moves, base and limit together: Srd+2 counts from the base, so
  emitLsuGlobalKOffset gives back the bytes the advance would otherwise add to
  the end of the window.

  Emits nothing at LocalSplitU=1.
  """
  module = Module("LSU per-group K offset")
  if not lsuEnabled(kernel):
    return module
  for tc, ti in (("A", writer.states.a.tileInfo), ("B", writer.states.b.tileInfo)):
    assert not kernel.get("enableTDM%s" % tc, False), \
        "TDM with LocalSplitU>1 is rejected in Solution.py; the TDM descriptor " \
        "carries its own copy of the global address and is not displaced here"
    rowMultiplier = ti.mmaTileShape[0] if ti.isPreShuffled else 1
    groupBytes = int(ti.depthUBytes * rowMultiplier)
    strideK = writer.strideRef(tc, kernel["ProblemType"]["IndexUnroll"])
    emitLsuGlobalKOffset(writer, kernel, module, tc, groupBytes,
                         None if writer.isConstUnitStride(strideK) else strideK)

  # The MX scales move with the data they scale.  Their displacement has to
  # land on the SRD and nowhere else: the scale fetch is a DTL load whose vaddr
  # is simultaneously its LDS write offset, so putting the K origin there would
  # also push the writes off the group's LDS block.  The SRD moves only the
  # fetch.  One group's scale column is its K extent of one M position, which
  # is what the per-iteration scale advance steps over divided by the group
  # count -- the same relationship the data operands have above.  The swizzled
  # scale column is contiguous in K, so no stride applies.
  for tc in ("MXSA", "MXSB"):
    if not kernel["ProblemType"]["MXBlock%s" % tc[-1]]:
      continue
    ti = writer.states.mxsa.tileInfo if tc == "MXSA" else writer.states.mxsb.tileInfo
    columnBytes = int(ti.lrSubtileSize * ti.lrGlobalSubtileGrid[1])
    emitLsuGlobalKOffset(writer, kernel, module, tc, columnBytes)
  return module


################################################################################
# Legacy GR emit functions (moved from SubtileBasedKernel.py)
################################################################################

##################################################
# Subroutine to generate GR offset calculation code
#
def graInitPointer(writer, kernel):
  module = Module()
  module.addComment0("REMOVE WHEN IMPLEMNTED: Placeholder for GR base pointer init")
  for i in range(8):
    module.addComment("")

  return module


##################################################
# Compute GR offset for a single matrix (A or B)
#
def _grComputeOffset(module, writer, tileInfo, colId, rowId, output):
  tc = tileInfo.tc
  bpeBits = int(8*tileInfo.bpe)

  tmpVgpr = writer.vgprPool.checkOut(2, tag="_grComputeOffset_tmpVgpr")
  colBytes = tmpVgpr + 1
  loadWidth = tileInfo.loadWidthGR

  module.add(VLShiftLeftB32(dst=vgpr(colBytes), shiftHex=hex(loadWidth.bit_length()-1), src=vgpr(colId), comment="scale col_id by load_width"))
  MT0 = tileInfo.globalMMATileGrid[0] * tileInfo.mmaTileShape[0]
  subtileSize = tileInfo.subtileShape[0]*tileInfo.mmaTileShape[0]
  strideRef = "StrideA0I" if tc == 'A' else "StrideB1J"
  module.add(VMulLOU32(dst=vgpr(tmpVgpr), src0=sgpr(strideRef), src1=vgpr(rowId), comment="%s: rowId * stride"%tc))
  module.add(VLShiftLeftB32(dst=vgpr(tmpVgpr), shiftHex=hex(bpeBits.bit_length()-1), src=vgpr(tmpVgpr), comment="%s: rowId*stride*bpe"%tc))
  module.add(VLShiftRightB32(dst=vgpr(tmpVgpr), shiftHex=hex(3), src=vgpr(tmpVgpr), comment="to bytes"))
  module.add(VAddU32(dst=vgpr(output), src0=vgpr(colBytes), src1=vgpr(tmpVgpr), comment="%s: GR row_offset"%tc))
  writer.vgprPool.checkIn(tmpVgpr)

##################################################
# Compute subtile perpendicular offsets for a single matrix
#
# TODO: need to generalize this to support TLU=1
def _grComputeSubtileOffsets(writer, module, tileInfo):
  tc = tileInfo.tc
  strideRef = "StrideA0I" if tc == 'A' else "StrideB1J"
  subtile_size = tileInfo.subtileShape[0]*tileInfo.mmaTileShape[0]
  # rowOffset between 2 subtiles offset, ie how many consecutive subtile covered by a single subtileOffset.
  # rowOffset = numGRPerSubtile * (local load ratio * subtile size)
  rowOffset = math.ceil(tileInfo.numGRPerSubtile*tileInfo.loadRatioGR*subtile_size)
  s_stride = int(rowOffset * tileInfo.bpe)

  for regId in range(len(tileInfo.localSubtilesRegister)):
    rl = tileInfo.localSubtilesRegister[regId]
    for i, reg in enumerate(rl):
      if rl.is_sgpr:
        module.add(SMulI32(dst=sgpr(reg), src0=hex(s_stride * regId), src1=sgpr(strideRef), comment="%s: %u rows offset, stride %u, %u"%(tc, rowOffset, s_stride, regId)))
      else:
        stmp = writer.sgprPool.checkOut(1, tag="_grComputeSubtileOffsets_stmp")
        module.add(SMulI32(dst=sgpr(stmp), src0=hex(s_stride * regId), src1=sgpr(strideRef), comment="%s: %u rows offset, stride %u, %u"%(tc, rowOffset, s_stride, regId)))
        module.add(VAddU32(dst=vgpr(reg), src0=vgpr(tileInfo.sharedVgprGROffset[i]), src1=sgpr(stmp)))
        writer.sgprPool.checkIn(stmp)

# Compute wave partition offset for a single tile (A or B)
#
def _grComputeRowPartition(module, kernel, writer, tileInfo, waveId, rowOffset):
  subIterKBytes = tileInfo.subIterKBytes
  wavesize = kernel["WavefrontSize"]
  loadWidth = tileInfo.loadWidthGR
  numRowsPerWave = wavesize // (subIterKBytes // loadWidth)
  tc = tileInfo.tc
  tmpVgpr = writer.vgprPool.checkOut(2, tag="_grComputeRowPartition_tmpVgpr")
  tmpSgpr = writer.sgprPool.checkOut(1, tag="_grComputeRowPartition_tmpSgpr", preventOverflow=False)
  localRow = tmpVgpr
  partitionRow = tmpVgpr+1
  partitionOffset = tileInfo.mmaTileShape[0]*tileInfo.localSubtileGrid[0]
  module.add(SMovB32(dst=sgpr(tmpSgpr), src=partitionOffset, comment="%s: row offset"%tc))

  wavesPerPartition = int(2 * tileInfo.loadRatioGR)
  if tileInfo.loadRatioGR not in (0.5, 1.0, 2.0):
    raise NotImplementedError("Unsupported loadRatioGR for wave partition: %s"%str(tileInfo.loadRatioGR))
  # loadRatioGR determines how many waves cooperate inside one free-dimension
  # partition: 0.5 -> 1, 1.0 -> 2, 2.0 -> 4.  Express the old three special
  # cases as a single quotient/remainder mapping so eight-wave asymmetric
  # groups do not send the upper waves past the end of LDS.
  if wavesPerPartition == 1:
    module.add(VMovB32(dst=vgpr(localRow), src=0, comment="%s: one wave per partition"%tc))
    module.add(VMovB32(dst=vgpr(partitionRow), src=vgpr(waveId), comment="%s: partition = waveId"%tc))
  else:
    shift = wavesPerPartition.bit_length() - 1
    module.add(VAndB32(dst=vgpr(localRow), src0=hex(wavesPerPartition - 1), src1=vgpr(waveId),
                      comment="%s: waveId %% %u"%(tc, wavesPerPartition)))
    module.add(VLShiftRightB32(dst=vgpr(partitionRow), shiftHex=hex(shift), src=vgpr(waveId),
                              comment="%s: waveId / %u"%(tc, wavesPerPartition)))

  module.add(VLShiftLeftB32(dst=vgpr(localRow), shiftHex=hex(numRowsPerWave.bit_length()-1), src=vgpr(localRow), comment="%s: local row offset"%tc))
  module.add(VMulLOU32(dst=vgpr(partitionRow), src0=sgpr(tmpSgpr), src1=vgpr(partitionRow), comment="%s: wave row offset"%tc))
  module.add(VAddU32(dst=vgpr(rowOffset), src0=vgpr(localRow), src1=vgpr(partitionRow), comment="%s: row offset"%tc))


  writer.vgprPool.checkIn(tmpVgpr)
  writer.sgprPool.checkIn(tmpSgpr)

##################################################
# Compute GR offsets for all subtiles of a single matrix (A or B)
#
def _grComputeAllOffsets(module, writer, tileInfo, colId, rowId, rowOffset):
  module.add(VAddU32(dst=vgpr(rowOffset), src0=vgpr(rowId), src1=vgpr(rowOffset), comment="%s: row offset"%tileInfo.tc))
  _grComputeOffset(module, writer, tileInfo, colId, rowOffset, tileInfo.sharedVgprGROffset[0])
  for i in range(1, len(tileInfo.sharedVgprGROffset)):
    subtileSize = tileInfo.subtileShape[0] * tileInfo.mmaTileShape[0]
    offset = math.ceil(subtileSize * tileInfo.loadRatioGR)
    module.add(VAddU32(dst=vgpr(rowOffset), src0=offset, src1=vgpr(rowOffset), comment="%s: advance row for GR offset %u"%(tileInfo.tc, i)))

    # Apply Rotation on entire wave. Only applies to 4x case as a subtile is loaded by a single wave in 2 steps. (waveId rotation not applied)
    rotatedcolId = writer.vgprPool.checkOut(1, tag="_grComputeAllOffsets_rotatedcolId")
    loadWidth = tileInfo.loadWidthGR
    if tileInfo.loadRatioGR == 0.5:
      blockSize = tileInfo.subIterKBytes // loadWidth
      colRotation = blockSize // 2
      module.add(VAddU32(dst=vgpr(rotatedcolId), src0=colRotation, src1=vgpr(colId), comment="%s: rotate col for GR offset %u"%(tileInfo.tc, i)))
      module.add(VAndB32(dst=vgpr(rotatedcolId), src0=vgpr(rotatedcolId), src1=hex(blockSize-1), comment="(col + %d) %% block_size"%colRotation))
    else:
      module.add(VMovB32(dst=vgpr(rotatedcolId), src=vgpr(colId), comment=""))

    _grComputeOffset(module, writer, tileInfo, rotatedcolId, rowOffset, tileInfo.sharedVgprGROffset[i])
    writer.vgprPool.checkIn(rotatedcolId)

##################################################
# Apply swizzling and rotation to col IDs for GR offset calculation.
#
# Swizzling reorders column indices to avoid LDS bank conflicts.
# Two levels of rotation are applied to the column IDs:
#   1. Intra-wave rotation: rotates colId based on the LDS row id within
#      a single wave. The rotation offset is: blockSize - (ldsRowId // 2) * 2.
#      This ensures consecutive rows access different LDS banks.
#   2. Inter-wave rotation: an additional per-wave offset derived from waveId
#      shifts the column further so that different waves also avoid bank
#      conflicts with each other. Only applied when loadRatioGR != 0.5
#      (i.e. when multiple waves share the same subtile region).
#
##################################################
# Subroutine to generate GR offset calculation code
#
def graTileAssignment(writer, kernel, useSwizzling=True):
  return _graTileAssignment_legacy(writer, kernel, useSwizzling)

# --- Legacy interleaved A+B GR offset (temporary, matches reference exactly) ---

def _preShuffledKStepBytes(tileInfo, offsetK):
  """Scale a K-subtile step for pre-shuffled data, refusing steps that cannot be encoded.

  A K step consumes a K-extent on every row of the block, so the global step is
  ``mmaTileShape[0]`` times the unit-stride byte count.  That product rides in the
  DTL immediate, so it has a hard ceiling; past it the step has to move into
  soffset the way the TLU=1 K-window path already does.
  """
  rowsPerBlock = int(tileInfo.mmaTileShape[0])
  depthU = int(tileInfo.depthUBytes / tileInfo.bpe)
  maxDepthU = swizzleTensorMaxDepthU(rowsPerBlock, tileInfo.bpe)
  if depthU > maxDepthU:
    raise RuntimeError(
        "SwizzleTensor%s with DepthU %u is not supported: the pre-shuffled global "
        "read is only validated up to DepthU %u.  Emitting it would read the wrong "
        "K positions instead of failing."
        % (tileInfo.tc, depthU, maxDepthU))
  scaled = offsetK * rowsPerBlock
  if scaled > SWIZZLE_DTL_OFFSET12_MAX:
    raise RuntimeError(
        "SwizzleTensor%s: pre-shuffled K-window step is %u bytes (DepthU %u, %u "
        "rows per block), which does not fit the %u byte DTL immediate.  Fold the "
        "step into soffset instead."
        % (tileInfo.tc, scaled, depthU, rowsPerBlock, SWIZZLE_DTL_OFFSET12_MAX))
  return scaled


def _a2aRowAdjB(writer, tileInfo):
  """writer.states.a2aRowAdjB on B of a FusedA2A: A2AGemm kernel, else None."""
  if tileInfo.tc != 'B' or getattr(writer.states, "a2aRowB", None) is None:
    return None
  return writer.states.a2aRowAdjB


def _sharedGROffsetRows(tileInfo, i):
  """Rows sharedVgprGROffset[i] is below sharedVgprGROffset[0]."""
  subtileSize = tileInfo.subtileShape[0] * tileInfo.mmaTileShape[0]
  return i * math.ceil(subtileSize * tileInfo.loadRatioGR)


def _emitFp6GlobalBytes(module, dst, src, comment):
  """dst = src * 3 / 4: fp6 element count (a multiple of 4) to bytes."""
  module.add(VMulLOU32(dst=vgpr(dst), src0=3, src1=vgpr(src), comment="%s * 3" % comment))
  module.add(VLShiftRightB32(dst=vgpr(dst), shiftHex=hex(2), src=vgpr(dst), comment="%s / 4 (fp6 bytes)" % comment))


def _grComputeOffset_legacy(module, writer, tileInfo, colId, rowId, output):
  tc = tileInfo.tc
  bpeBits = int(8*tileInfo.bpe)
  tmpVgpr = writer.vgprPool.checkOut(2, tag="_grComputeOffset_legacy_tmpVgpr")
  colBytes = tmpVgpr + 1
  loadWidth = tileInfo.loadWidthGR
  module.add(VLShiftLeftB32(dst=vgpr(colBytes), shiftHex=hex(loadWidth.bit_length()-1), src=vgpr(colId), comment="scale col_id by load_width"))
  if tileInfo.isPreShuffled:
    # The GR enumeration covers one K-subtile at a time, so a row step is that
    # subtile's K-extent, not the whole DepthU window.  They are equal only when
    # localSubtileGrid[1] == 1.
    subIterKBytes = tileInfo.subIterKBytes
    module.add(VLShiftLeftB32(dst=vgpr(tmpVgpr), shiftHex=hex(subIterKBytes.bit_length()-1),
                              src=vgpr(rowId), comment="%s: rowId * subIterKBytes"%tc))
  else:
    strideRef = "StrideA0I" if tc == 'A' else "StrideB1J"
    module.add(VMulLOU32(dst=vgpr(tmpVgpr), src0=sgpr(strideRef), src1=vgpr(rowId), comment="%s: rowId * stride"%tc))
    module.add(VLShiftLeftB32(dst=vgpr(tmpVgpr), shiftHex=hex(bpeBits.bit_length()-1), src=vgpr(tmpVgpr), comment="%s: rowId*stride*bpe"%tc))
    module.add(VLShiftRightB32(dst=vgpr(tmpVgpr), shiftHex=hex(3), src=vgpr(tmpVgpr), comment="to bytes"))
  module.add(VAddU32(dst=vgpr(output), src0=vgpr(colBytes), src1=vgpr(tmpVgpr), comment="%s: GR row_offset"%tc))
  writer.vgprPool.checkIn(tmpVgpr)

def _grModTile(writer, tileInfo):
  """(waves, tiles per wave) when this data tensor's dimension uses the "modtile" ownership, else None."""
  from .SubtileScaleEmit import modTileDim
  return modTileDim(writer, 0 if tileInfo.tc == 'A' else 1)


def _grComputeSubtileOffsets_legacy(writer, module, tileInfo):
  tc = tileInfo.tc
  strideRef = "StrideA0I" if tc == 'A' else "StrideB1J"
  a2aRows = _a2aRowAdjB(writer, tileInfo)
  subtile_size = tileInfo.subtileShape[0]*tileInfo.mmaTileShape[0]
  rowOffset = math.ceil(tileInfo.numGRPerSubtile*tileInfo.loadRatioGR*subtile_size)
  s_stride = int(rowOffset * tileInfo.globalBpe)
  modTile = _grModTile(writer, tileInfo)
  for regId in range(len(tileInfo.localSubtilesRegister)):
    rl = tileInfo.localSubtilesRegister[regId]
    if modTile is not None and regId == len(tileInfo.localSubtilesRegister) - 1:
      # "modtile": the last strip of LDS partition p is that wave's mod tile,
      # tile W*(n-1)+p of the macrotile.  The per-lane offset already holds the
      # partition's first row (n-1)*p tiles (see _grComputeRowPartition_legacy),
      # so the strip offset is W*(n-1) - p*(n-2) tiles: a per-wave value in the
      # same register.  Only the sgpr form of the strip offset is remapped.
      # The strips fall back to vgprs when the sgpr pool is within three of
      # its limit (_allocGROffsetRegs_TLU0); a kernel in that state is dropped
      # here as a register overflow (it overflows the sgprs later anyway).
      numWaves, waveTiles = modTile
      mmaRows = int(tileInfo.mmaTileShape[0])
      from .SubtileScaleEmit import modTileDistance, modTileRequire, OddScaleResourceError
      if not rl.is_sgpr:
        raise OddScaleResourceError(
            "%s: \"modtile\": no sgpr left for the global read's strip offset of %s's mod tile (strip %u of %u; %u sgprs, limit %u)"
            % (writer.states.kernelName, tc, regId, waveTiles, writer.sgprPool.size(), writer.states.regCaps["MaxSgpr"]))
      distBase, distPerWave = modTileDistance(numWaves, waveTiles)
      modTileRequire(writer, rowOffset == mmaRows and regId == waveTiles - 1 and tileInfo.loadRatioGR <= 1.0,
                     "the global read of %s needs one strip offset per tile (strip %u of %u, %u rows, load ratio %s)"
                     % (tc, regId, waveTiles, rowOffset, tileInfo.loadRatioGR))
      wavesPerPartition = int(2 * tileInfo.loadRatioGR)
      stmp = writer.sgprPool.checkOut(1, tag="_grComputeSubtileOffsets_legacy_modTile")
      # p counts within one LocalSplitU group, as the per-lane base does
      # (_grComputeRowPartition_legacy, waveIdInLsuGroup): the groups repeat
      # the split over their own K slices.
      lsuModulo = wavesPerLsuGroup(writer.states.kernel) // wavesPerPartition if lsuEnabled(writer.states.kernel) else None
      writer.emitWaveIndex(writer.states.kernel, module, stmp, divide=wavesPerPartition, modulo=lsuModulo,
                           divComment="%s: LDS partition p of this wave"%tc,
                           modComment="%s: ... within its LocalSplitU group"%tc)
      module.add(SMulI32(dst=sgpr(stmp), src0=sgpr(stmp), src1=hex(int(distPerWave * mmaRows * tileInfo.bpe)),
                         comment="%s: p * (n-2) tiles"%tc))
      module.add(SSubU32(dst=sgpr(stmp), src0=hex(int((distBase + waveTiles - 1) * mmaRows * tileInfo.bpe)), src1=sgpr(stmp),
                         comment="%s: mod tile strip = W*(n-1) - p*(n-2) tiles past the partition's first row"%tc))
      for reg in rl:
        module.add(SMulI32(dst=sgpr(reg), src0=sgpr(stmp), src1=sgpr(strideRef), comment="%s: mod tile rows offset, %u"%(tc, regId)))
      writer.sgprPool.checkIn(stmp)
      # this path (with _grComputeRowPartition_legacy(forGlobal=True)) is the one that remaps the rows
      writer.states.modTileGlobalReadDims.add(0 if tc == 'A' else 1)
      continue
    for i, reg in enumerate(rl):
      if rl.is_sgpr:
        module.add(SMulI32(dst=sgpr(reg), src0=hex(s_stride * regId), src1=sgpr(strideRef), comment="%s: %u rows offset, stride %u, %u"%(tc, rowOffset, s_stride, regId)))
        if a2aRows is not None:
          a2aRows.append(("s", reg, rowOffset * regId))
      else:
        stmp = writer.sgprPool.checkOut(1, tag="_grComputeSubtileOffsets_legacy_stmp")
        module.add(SMulI32(dst=sgpr(stmp), src0=hex(s_stride * regId), src1=sgpr(strideRef), comment="%s: %u rows offset, stride %u, %u"%(tc, rowOffset, s_stride, regId)))
        module.add(VAddU32(dst=vgpr(reg), src0=vgpr(tileInfo.sharedVgprGROffset[i]), src1=sgpr(stmp)))
        writer.sgprPool.checkIn(stmp)
        if a2aRows is not None:
          a2aRows.append(("v", reg, _sharedGROffsetRows(tileInfo, i) + rowOffset * regId))

def _grComputeRowPartition_legacy(module, kernel, writer, tileInfo, waveId, rowOffset, forGlobal=False):
  """Row offset of this wave's LDS partition (and its share of a cooperative load).

  forGlobal: the offset addresses global memory rather than LDS.  The two
  differ under the "modtile" ownership, where LDS partition p keeps its n
  strips but its pair part starts at global tile p*(n-1).
  """
  subIterKBytes = tileInfo.subIterKBytes
  wavesize = kernel["WavefrontSize"]
  loadWidth = tileInfo.loadWidthGR
  numRowsPerWave = wavesize // (subIterKBytes // loadWidth)
  tc = tileInfo.tc
  tmpVgpr = writer.vgprPool.checkOut(2, tag="_grComputeRowPartition_legacy_tmpVgpr")
  tmpSgpr = writer.sgprPool.checkOut(1, tag="_grComputeRowPartition_legacy_tmpSgpr", preventOverflow=False)
  localRow = tmpVgpr
  partitionRow = tmpVgpr+1
  partitionOffset = tileInfo.mmaTileShape[0]*tileInfo.localSubtileGrid[0]
  if forGlobal and _grModTile(writer, tileInfo) is not None:
    partitionOffset = tileInfo.mmaTileShape[0]*(tileInfo.localSubtileGrid[0] - 1)
  module.add(SMovB32(dst=sgpr(tmpSgpr), src=partitionOffset, comment="%s: row offset"%tc))
  wavesPerPartition = int(2 * tileInfo.loadRatioGR)
  if tileInfo.loadRatioGR not in (0.5, 1.0, 2.0):
    raise NotImplementedError("Unsupported loadRatioGR for wave partition: %s"%str(tileInfo.loadRatioGR))
  # This splits the tile's rows between waves, so it counts waves within one
  # LocalSplitU group: the groups repeat the split over their own K slices
  # rather than extending it.
  with waveIdInLsuGroup(writer, kernel, module, waveId, "%s row partition" % tc) as wid:
    if wavesPerPartition == 1:
      module.add(VMovB32(dst=vgpr(localRow), src=0, comment="%s: one wave per partition"%tc))
      module.add(VMovB32(dst=vgpr(partitionRow), src=vgpr(wid), comment="%s: partition = waveId"%tc))
    else:
      shift = wavesPerPartition.bit_length() - 1
      module.add(VAndB32(dst=vgpr(localRow), src0=hex(wavesPerPartition - 1), src1=vgpr(wid),
                        comment="%s: waveId %% %u"%(tc, wavesPerPartition)))
      module.add(VLShiftRightB32(dst=vgpr(partitionRow), shiftHex=hex(shift), src=vgpr(wid),
                                comment="%s: waveId / %u"%(tc, wavesPerPartition)))
  module.add(VLShiftLeftB32(dst=vgpr(localRow), shiftHex=hex(numRowsPerWave.bit_length()-1), src=vgpr(localRow), comment="%s: local row offset"%tc))
  module.add(VMulLOU32(dst=vgpr(partitionRow), src0=sgpr(tmpSgpr), src1=vgpr(partitionRow), comment="%s: wave row offset"%tc))
  module.add(VAddU32(dst=vgpr(rowOffset), src0=vgpr(localRow), src1=vgpr(partitionRow), comment="%s: row offset"%tc))
  writer.vgprPool.checkIn(tmpVgpr)
  writer.sgprPool.checkIn(tmpSgpr)

def _grComputeAllOffsets_legacy(module, writer, tileInfo, colId, rowId, rowOffset, swizzleBpe):
  module.add(VAddU32(dst=vgpr(rowOffset), src0=vgpr(rowId), src1=vgpr(rowOffset), comment="%s: row offset"%tileInfo.tc))
  _grComputeOffset_legacy(module, writer, tileInfo, colId, rowOffset, tileInfo.sharedVgprGROffset[0])
  a2aRows = _a2aRowAdjB(writer, tileInfo)
  if a2aRows is not None:
    assert not tileInfo.isPreShuffled, "A2AGemm needs B in row-major order"
    module.add(VMovB32(dst=vgpr(writer.states.a2aRowB), src=vgpr(rowOffset), comment="B: GR row (FusedA2A)"))
    a2aRows.extend(("v", reg, _sharedGROffsetRows(tileInfo, i))
                   for i, reg in enumerate(tileInfo.sharedVgprGROffset))
  for i in range(1, len(tileInfo.sharedVgprGROffset)):
    offset = _sharedGROffsetRows(tileInfo, 1)
    module.add(VAddU32(dst=vgpr(rowOffset), src0=offset, src1=vgpr(rowOffset), comment="%s: advance row for GR offset %u"%(tileInfo.tc, i)))
    rotatedcolId = writer.vgprPool.checkOut(1, tag="_grComputeAllOffsets_legacy_rotatedcolId")
    loadWidth = tileInfo.loadWidthGR
    if tileInfo.loadRatioGR == 0.5 and not tileInfo.isPreShuffled:
      if swizzleBpe == 1:  # FP8: intra-block K_group +2 rotation, preserving block bit
        tmpBlock = writer.vgprPool.checkOut(1, tag="_grComputeAllOffsets_legacy_tmpBlock")
        module.add(VAndB32(dst=vgpr(tmpBlock), src0=vgpr(colId), src1=hex(4), comment="%s: block_bit = colId & 4"%tileInfo.tc))
        module.add(VAndB32(dst=vgpr(rotatedcolId), src0=vgpr(colId), src1=hex(3), comment="%s: K_group = colId & 3"%tileInfo.tc))
        module.add(VAddU32(dst=vgpr(rotatedcolId), src0=vgpr(rotatedcolId), src1=hex(2), comment="%s: K_group + 2"%tileInfo.tc))
        module.add(VAndB32(dst=vgpr(rotatedcolId), src0=vgpr(rotatedcolId), src1=hex(3), comment="%s: (K_group+2) %% 4"%tileInfo.tc))
        module.add(VAddU32(dst=vgpr(rotatedcolId), src0=vgpr(rotatedcolId), src1=vgpr(tmpBlock), comment="%s: K_group_rot + block_bit"%tileInfo.tc))
        writer.vgprPool.checkIn(tmpBlock)
      else:  # FP4/FP16: half-block rotation
        blockSize = tileInfo.subIterKBytes // loadWidth
        colRotation = blockSize // 2
        module.add(VAddU32(dst=vgpr(rotatedcolId), src0=colRotation, src1=vgpr(colId), comment="%s: rotate col for GR offset %u"%(tileInfo.tc, i)))
        module.add(VAndB32(dst=vgpr(rotatedcolId), src0=vgpr(rotatedcolId), src1=hex(blockSize-1), comment="(col + %d) %% block_size"%colRotation))
    else:
      module.add(VMovB32(dst=vgpr(rotatedcolId), src=vgpr(colId), comment=""))
    _grComputeOffset_legacy(module, writer, tileInfo, rotatedcolId, rowOffset, tileInfo.sharedVgprGROffset[i])
    writer.vgprPool.checkIn(rotatedcolId)


def _grComputeOffsetsPreShuffledFp6Paired(module, writer, kernel, tileInfo, laneId, waveId):
  """Per-lane GR offsets of a pre-shuffled fp6 operand copied into its K-step
  slots in chunks (TileInfo.fp6Paired), one VGPR per load of the wave's atom.

  Load i of wave w fills chunk c = w + fp6PairedRoundStart(i) of the K step: pair
  p = c / 3 of tiles 2p and 2p + 1, whose two 1536 B images lie in turn, so lane L copies
  byte x = 1024 * (c % 3) + 16 * L of the pair.  With t = 2p + (x >= 1536) the
  tile and a 16-row panel 12 * stride bytes:

      offset = 12 * stride * t + x % 1536

  The K step is added per load (emitSingleBufferLoad).
  """
  tc = tileInfo.tc
  numWaves = tileInfo.numWaves
  loadBytes = tileInfo.waveSize * tileInfo.loadWidthGR
  chunksPerPair = 2 * SWIZZLE_FP6_BLOCK_BYTES // loadBytes
  assert tileInfo.loadWidthGR == 16 and tileInfo.waveSize == 64
  # chunk / 3 is (chunk * 171) >> 9, exact for chunk < 512.
  assert tileInfo.fp6PairedRoundStart(tileInfo.fp6PairedRounds - 1) + numWaves <= 512
  strideRef = "StrideA0I" if tc == 'A' else "StrideB1J"
  panelBytes = writer.sgprPool.checkOut(1, tag="_grComputeOffsetsPreShuffledFp6Paired_panel", preventOverflow=False)
  module.add(SMulI32(dst=sgpr(panelBytes), src0=sgpr(strideRef), src1=SWIZZLE_FP6_BLOCK_BYTES // SWIZZLE_FP6_BLOCK_K,
                     comment="%s: bytes of a 16-row panel" % tc))
  v = writer.vgprPool.checkOut(6, tag="_grComputeOffsetsPreShuffledFp6Paired")
  lane16, chunk, pair, x, second, tile = range(v, v + 6)
  module.addComment0("%s: pre-shuffled fp6 paired GR offsets" % tc)
  module.add(VLShiftLeftB32(dst=vgpr(lane16), shiftHex=hex(tileInfo.loadWidthGR.bit_length() - 1), src=vgpr(laneId),
                            comment="%s: 16 * lane" % tc))
  for i, dst in enumerate(tileInfo.sharedVgprGROffset):
    module.add(VAddU32(dst=vgpr(chunk), src0=tileInfo.fp6PairedRoundStart(i), src1=vgpr(waveId),
                       comment="%s: load %u chunk" % (tc, i)))
    module.add(VMulU32U24(dst=vgpr(pair), src0=171, src1=vgpr(chunk), comment=""))
    module.add(VLShiftRightB32(dst=vgpr(pair), shiftHex=hex(9), src=vgpr(pair),
                               comment="%s: pair = chunk / 3" % tc))
    module.add(VMulU32U24(dst=vgpr(tile), src0=chunksPerPair, src1=vgpr(pair), comment=""))
    module.add(VSubU32(dst=vgpr(chunk), src0=vgpr(chunk), src1=vgpr(tile), comment="%s: part = chunk %% 3" % tc))
    module.add(VLShiftLeftB32(dst=vgpr(x), shiftHex=hex(loadBytes.bit_length() - 1), src=vgpr(chunk),
                              comment="%s: 1 KB * part" % tc))
    module.add(VAddU32(dst=vgpr(x), src0=vgpr(x), src1=vgpr(lane16), comment="%s: byte of the pair" % tc))
    # x >= 1536 exactly when x + 512 reaches 2 KB.
    module.add(VAddU32(dst=vgpr(second), src0=hex(SWIZZLE_FP6_BLOCK_BYTES - loadBytes), src1=vgpr(x), comment=""))
    module.add(VLShiftRightB32(dst=vgpr(second), shiftHex=hex((2 * loadBytes).bit_length() - 1), src=vgpr(second),
                               comment="%s: second tile = byte >= %u" % (tc, SWIZZLE_FP6_BLOCK_BYTES)))
    module.add(VMulU32U24(dst=vgpr(tile), src0=SWIZZLE_FP6_BLOCK_BYTES, src1=vgpr(second), comment=""))
    module.add(VSubU32(dst=vgpr(x), src0=vgpr(x), src1=vgpr(tile), comment="%s: byte of the tile" % tc))
    module.add(VLShiftLeftB32(dst=vgpr(pair), shiftHex=hex(1), src=vgpr(pair), comment=""))
    module.add(VAddU32(dst=vgpr(tile), src0=vgpr(pair), src1=vgpr(second), comment="%s: tile" % tc))
    module.add(VMulLOU32(dst=vgpr(dst), src0=sgpr(panelBytes), src1=vgpr(tile),
                         comment="%s: tile * panel bytes" % tc))
    module.add(VAddU32(dst=vgpr(dst), src0=vgpr(x), src1=vgpr(dst), comment="%s: load %u GR offset" % (tc, i)))
  writer.vgprPool.checkIn(v)
  writer.sgprPool.checkIn(panelBytes)


def _grComputeOffsetsFp6RowsPaired(module, writer, kernel, tileInfo, laneId, waveId):
  """Per-lane GR offsets of a canonical (K-contiguous) fp6 operand copied in
  chunks (TileInfo.fp6Paired), one VGPR per load of the wave's atom.

  A slot is two K steps of each tile in turn, each a packed 1536 B image of
  96 chunks of 16 B (_grComputeOffsetsFp6Rows), so lane L of load i of wave w
  fills chunk q = 64 * (w + fp6PairedRoundStart(i)) + L of the slot: image
  u = q / 96, of tile u / 2 and K step u % 2; row in tile r = (q % 96) / 6 and
  slot q % 6, which for rows 8-15 holds the row's chunk (slot + 3) % 6.  The
  SRD starts at the macro tile's first row, so with kBytes a K step's bytes

      offset = (16 * tile + r) * stride + kBytes * (u % 2) + 16 * chunk

  The slot's first K step is added per load (_emitFp6PairedLoads).
  """
  tc = tileInfo.tc
  strideRef = "StrideA0I" if tc == 'A' else "StrideB1J"
  numWaves = tileInfo.numWaves
  rowsPerTile = int(tileInfo.mmaTileShape[0])
  chunkBytes = tileInfo.loadWidthGR
  chunksPerRow = int(tileInfo.mmaTileShape[1] * tileInfo.globalBpe) // chunkBytes
  wavesize = kernel["WavefrontSize"]
  chunksPerTile = rowsPerTile * chunksPerRow
  kBytes = tileInfo.fp6KStepBytes
  assert chunkBytes == 16 and wavesize == 64 and rowsPerTile == 16 and chunksPerRow == 6
  assert tileInfo.fp6PairKSteps == 2
  # q / 96 as ((q >> 5) * 171) >> 9, exact for q >> 5 below 512
  assert ((tileInfo.fp6PairedRounds * numWaves * wavesize) >> 5) < 512
  v = writer.vgprPool.checkOut(5, tag="_grComputeOffsetsFp6RowsPaired")
  q, tile, r, tmp, kOff = range(v, v + 5)
  module.addComment0("%s: fp6 packed-row paired GR offsets" % tc)
  for i, dst in enumerate(tileInfo.sharedVgprGROffset):
    module.add(VAddU32(dst=vgpr(q), src0=tileInfo.fp6PairedRoundStart(i), src1=vgpr(waveId),
                       comment="%s: load %u chunk" % (tc, i)))
    module.add(VMadU32U24(dst=vgpr(q), src0=wavesize, src1=vgpr(q), src2=vgpr(laneId),
                          comment="%s: 16 B chunk in the slot" % tc))
    module.add(VLShiftRightB32(dst=vgpr(tile), shiftHex=hex(5), src=vgpr(q), comment=""))
    module.add(VMulU32U24(dst=vgpr(tile), src0=171, src1=vgpr(tile), comment=""))
    module.add(VLShiftRightB32(dst=vgpr(tile), shiftHex=hex(9), src=vgpr(tile), comment="%s: image = q / 96" % tc))
    module.add(VMulU32U24(dst=vgpr(tmp), src0=chunksPerTile, src1=vgpr(tile), comment=""))
    module.add(VSubU32(dst=vgpr(q), src0=vgpr(q), src1=vgpr(tmp), comment="%s: chunk in image" % tc))
    module.add(VAndB32(dst=vgpr(kOff), src0=1, src1=vgpr(tile), comment="%s: K step in the pair" % tc))
    module.add(VMulU32U24(dst=vgpr(kOff), src0=kBytes, src1=vgpr(kOff), comment="%s: its global bytes" % tc))
    module.add(VLShiftRightB32(dst=vgpr(tile), shiftHex=hex(1), src=vgpr(tile), comment="%s: tile = image / 2" % tc))
    # row in tile = chunk / 6, exact as (chunk * 43) >> 8 below 128
    module.add(VMulU32U24(dst=vgpr(r), src0=43, src1=vgpr(q), comment=""))
    module.add(VLShiftRightB32(dst=vgpr(r), shiftHex=hex(8), src=vgpr(r), comment="%s: row in tile" % tc))
    # slot = chunk - 6 * row; chunk in row = (slot + 3 * (row / 8)) % 6
    module.add(VMulU32U24(dst=vgpr(tmp), src0=chunksPerRow, src1=vgpr(r), comment=""))
    module.add(VSubU32(dst=vgpr(q), src0=vgpr(q), src1=vgpr(tmp), comment="%s: LDS slot in row" % tc))
    module.add(VLShiftRightB32(dst=vgpr(tmp), shiftHex=hex(3), src=vgpr(r), comment="%s: rows 8-15" % tc))
    module.add(VMadU32U24(dst=vgpr(q), src0=chunksPerRow // 2, src1=vgpr(tmp), src2=vgpr(q),
                          comment="%s: rotated" % tc))
    # the sum is at most 8, and >= 6 iff (sum + 2) >> 3
    module.add(VAddU32(dst=vgpr(tmp), src0=2, src1=vgpr(q), comment=""))
    module.add(VLShiftRightB32(dst=vgpr(tmp), shiftHex=hex(3), src=vgpr(tmp), comment="%s: wrapped" % tc))
    module.add(VMulU32U24(dst=vgpr(tmp), src0=chunksPerRow, src1=vgpr(tmp), comment=""))
    module.add(VSubU32(dst=vgpr(q), src0=vgpr(q), src1=vgpr(tmp), comment="%s: chunk" % tc))
    module.add(VLShiftLeftB32(dst=vgpr(q), shiftHex=hex(4), src=vgpr(q), comment="%s: chunk * 16" % tc))
    module.add(VAddU32(dst=vgpr(q), src0=vgpr(kOff), src1=vgpr(q), comment="%s: + K step" % tc))
    module.add(VMadU32U24(dst=vgpr(r), src0=rowsPerTile, src1=vgpr(tile), src2=vgpr(r), comment="%s: row" % tc))
    module.add(VMulLOU32(dst=vgpr(dst), src0=sgpr(strideRef), src1=vgpr(r), comment="%s: row * stride" % tc))
    _emitFp6GlobalBytes(module, dst, dst, "%s: row*stride" % tc)
    module.add(VAddU32(dst=vgpr(dst), src0=vgpr(dst), src1=vgpr(q), comment="%s: load %u GR offset" % (tc, i)))
  writer.vgprPool.checkIn(v)


def _grComputeOffsetsFp6Rows(module, writer, kernel, tileInfo, laneId, rowOffset):
  """Per-lane GR offsets of a canonical (K-contiguous) fp6 operand.

  An MFMA tile's 128 K of a row is 96 B, 6 chunks of 16 B, and the tile's LDS
  image packs its 16 rows into 96 chunks.  Of its two 64-lane loads, the first
  fills chunks 0-63 and the second, placed 32 chunks later, 32-95, so lane L
  of a load with second = 0 or 1 fills chunk c = 32 * second + L: row c / 6,
  slot c % 6.  Both loads fetch chunks 32-63, writing the same bytes.  Rows
  8-15 are rotated by 48 B, slot s holding chunk (s + 3) % 6, so a lane's
  24 B operand stays contiguous and the reads of rows r and r + 8 land on
  different banks.

  One VGPR per load; subtile rows step by a whole number of tiles through the
  shared soffset, so they keep the layout.
  """
  tc = tileInfo.tc
  strideRef = "StrideA0I" if tc == 'A' else "StrideB1J"
  rowsPerTile = int(tileInfo.mmaTileShape[0])
  rowsPerLoad = rowsPerTile // 2
  chunkBytes = tileInfo.loadWidthGR
  rowBytes = int(tileInfo.mmaTileShape[1] * tileInfo.subtileShape[1] * tileInfo.globalBpe)
  chunksPerRow = rowBytes // chunkBytes
  wavesize = kernel["WavefrontSize"]
  secondShift = rowsPerTile * chunksPerRow - wavesize
  assert chunksPerRow == 6 and secondShift == 32
  assert tileInfo.ldsLoadBackoff == chunkBytes * (wavesize - rowsPerLoad * chunksPerRow)
  loadRows = int(math.ceil(rowsPerTile * tileInfo.loadRatioGR))
  rowStep = int(math.ceil(tileInfo.numGRPerSubtile * tileInfo.loadRatioGR * rowsPerTile))
  assert loadRows % rowsPerLoad == 0 and rowStep % rowsPerTile == 0

  v = writer.vgprPool.checkOut(3, tag="_grComputeOffsetsFp6Rows_v")
  row, chunk, tmp = range(v, v + 3)
  module.addComment0("%s: fp6 packed-row GR offsets" % tc)
  for i in range(tileInfo.numGRPerSubtile):
    out = tileInfo.sharedVgprGROffset[i]
    module.add(VAddU32(dst=vgpr(row), src0=i * loadRows, src1=vgpr(rowOffset), comment="%s: first row of load %u" % (tc, i)))
    # c = 32 * second + lane
    module.add(VBfeU32(dst=vgpr(chunk), src0=vgpr(row), src1=rowsPerLoad.bit_length() - 1, src2=1,
                       comment="%s: tile's second load" % tc))
    module.add(VMadU32U24(dst=vgpr(chunk), src0=secondShift, src1=vgpr(chunk), src2=vgpr(laneId),
                          comment="%s: chunk in tile" % tc))
    # row in tile = c / 6, exact as (c * 43) >> 8 below 128
    module.add(VMulLOU32(dst=vgpr(tmp), src0=43, src1=vgpr(chunk), comment=""))
    module.add(VLShiftRightB32(dst=vgpr(tmp), shiftHex=hex(8), src=vgpr(tmp), comment="%s: row in tile" % tc))
    module.add(VAndB32(dst=vgpr(row), src0=hex(~(rowsPerTile - 1) & 0xffffffff), src1=vgpr(row), comment="%s: tile row" % tc))
    module.add(VAddU32(dst=vgpr(row), src0=vgpr(row), src1=vgpr(tmp), comment="%s: row" % tc))
    # slot = c - 6 * row in tile; chunk = (slot + 3 * (row in tile / 8)) % 6
    module.add(VMulLOU32(dst=vgpr(out), src0=chunksPerRow, src1=vgpr(tmp), comment=""))
    module.add(VSubU32(dst=vgpr(chunk), src0=vgpr(chunk), src1=vgpr(out), comment="%s: LDS slot in row" % tc))
    module.add(VLShiftRightB32(dst=vgpr(tmp), shiftHex=hex(rowsPerLoad.bit_length() - 1), src=vgpr(tmp),
                               comment="%s: rows 8-15" % tc))
    module.add(VMadU32U24(dst=vgpr(chunk), src0=chunksPerRow // 2, src1=vgpr(tmp), src2=vgpr(chunk),
                          comment="%s: rotated" % tc))
    # the sum is at most 8, and >= 6 iff (sum + 2) >> 3
    module.add(VAddU32(dst=vgpr(tmp), src0=2, src1=vgpr(chunk), comment=""))
    module.add(VLShiftRightB32(dst=vgpr(tmp), shiftHex=hex(3), src=vgpr(tmp), comment="%s: wrapped" % tc))
    module.add(VMulLOU32(dst=vgpr(tmp), src0=chunksPerRow, src1=vgpr(tmp), comment=""))
    module.add(VSubU32(dst=vgpr(chunk), src0=vgpr(chunk), src1=vgpr(tmp), comment="%s: chunk" % tc))
    module.add(VLShiftLeftB32(dst=vgpr(chunk), shiftHex=hex(chunkBytes.bit_length() - 1), src=vgpr(chunk),
                              comment="%s: chunk * %u" % (tc, chunkBytes)))
    module.add(VMulLOU32(dst=vgpr(out), src0=sgpr(strideRef), src1=vgpr(row), comment="%s: row * stride" % tc))
    _emitFp6GlobalBytes(module, out, out, "%s: row*stride" % tc)
    module.add(VAddU32(dst=vgpr(out), src0=vgpr(out), src1=vgpr(chunk), comment="%s: GR offset" % tc))
  writer.vgprPool.checkIn(v)


def _grComputeOffsetsFp6Cachelines(module, writer, kernel, tileInfo, laneId, rowOffset):
  """Per-lane GR offsets of a canonical fp6 operand loaded as cacheline images.

  A load fills one 8-row group of an image (SubtileFp6Cachelines): lane L fetches
  16 B unit (L % 8) ^ (r / 2) of the group's row L / 8, r being that row in
  its tile, and writes it at 16 * L.  The image rides in the instruction
  offset and subtile rows in soffset, so the per-load VGPR holds only the
  row and unit.
  """
  tc = tileInfo.tc
  strideRef = "StrideA0I" if tc == 'A' else "StrideB1J"
  rowsPerTile = int(tileInfo.mmaTileShape[0])
  loadRows = int(math.ceil(rowsPerTile * tileInfo.loadRatioGR))
  # A load round covers half a tile up to two tiles (when every wave loads
  # one operand whose wave group spans a single wave along it); each wave's
  # load is still one 8-row group, at its row offset.
  assert tileInfo.loadRatioGR in (0.5, 1.0, 2.0) and loadRows % GROUP_ROWS == 0
  unitsPerCacheline = CACHELINE_BYTES // UNIT_BYTES
  assert kernel["WavefrontSize"] == GROUP_ROWS * unitsPerCacheline

  v = writer.vgprPool.checkOut(3, tag="_grComputeOffsetsFp6Cachelines_v")
  row, unit, tmp = range(v, v + 3)
  module.addComment0("%s: fp6 cacheline-image GR offsets" % tc)
  module.add(VAndB32(dst=vgpr(unit), src0=unitsPerCacheline - 1, src1=vgpr(laneId), comment="%s: slot = lane %% 8" % tc))
  for i in range(tileInfo.numGRPerSubtile):
    out = tileInfo.sharedVgprGROffset[i]
    module.add(VAddU32(dst=vgpr(row), src0=i * loadRows, src1=vgpr(rowOffset), comment="%s: first row of load %u" % (tc, i)))
    module.add(VLShiftRightB32(dst=vgpr(out), shiftHex=hex(unitsPerCacheline.bit_length() - 1), src=vgpr(laneId),
                               comment="%s: row in group = lane / 8" % tc))
    module.add(VAddU32(dst=vgpr(row), src0=vgpr(row), src1=vgpr(out), comment="%s: row" % tc))
    # Tiles start on 16-row boundaries, so (row / 2) % 8 is the tile row / 2.
    module.add(VBfeU32(dst=vgpr(tmp), src0=vgpr(row), src1=1, src2=(SWIZZLE_BLOCK_ROWS // 2).bit_length() - 1,
                       comment="%s: tile row / 2" % tc))
    module.add(VXorB32(dst=vgpr(tmp), src0=vgpr(unit), src1=vgpr(tmp), comment="%s: swizzled unit" % tc))
    module.add(VLShiftLeftB32(dst=vgpr(tmp), shiftHex=hex(UNIT_BYTES.bit_length() - 1), src=vgpr(tmp),
                              comment="%s: unit * %u" % (tc, UNIT_BYTES)))
    module.add(VMulLOU32(dst=vgpr(out), src0=sgpr(strideRef), src1=vgpr(row), comment="%s: row * stride" % tc))
    _emitFp6GlobalBytes(module, out, out, "%s: row*stride" % tc)
    module.add(VAddU32(dst=vgpr(out), src0=vgpr(out), src1=vgpr(tmp), comment="%s: GR offset" % tc))
  writer.vgprPool.checkIn(v)


def _grSwizzleColIds(module, kernel, writer, pairs, blockSize, numRowsPerLDSBanks,
                     laneId, waveId, swizzleBpe):
  """Row-major GR colId swizzle for the tensors sharing this layout.

  `pairs` is [(tileInfo, colId), ...].  The base swizzle does not depend on the
  tensor, so it is computed on the first colId and copied to the rest; only the
  loadRatioGR rotation is per tensor.  NN and TT pass a single pair, since there
  only one operand is row-major.  `swizzleBpe` selects the swizzle family (1 for
  FP8 and BF8); with both operands it is sharedSwizzleBpe, not each tensor's
  own bpe.
  """
  tmpVgpr = writer.vgprPool.checkOut(3, tag="_grSwizzleColIds_tmpVgpr")
  ldsRowId = tmpVgpr
  tmp = tmpVgpr + 1
  waveRotation = tmpVgpr + 2
  # The rotation staggers waves across the LDS banks of one tile, so like the
  # row partition it is indexed within a LocalSplitU group.  The local read
  # undoes it from the group-local wave id too; the two have to agree or a
  # wave reads back a column it did not write.
  lsuWaveId = contextlib.ExitStack()
  waveId = lsuWaveId.enter_context(
      waveIdInLsuGroup(writer, kernel, module, waveId, "GR swizzle"))
  half = blockSize // 2
  baseInfo, baseColId = pairs[0]
  copies = pairs[1:]
  baseName = "colIdA" if copies else "colId"
  module.addComment0("Swizzling" if copies else "Swizzling (%s)" % baseInfo.tc)
  module.add(VLShiftRightB32(dst=vgpr(ldsRowId), shiftHex=hex(blockSize.bit_length()-1), src=vgpr(laneId), comment="row id within wave"))
  module.add(VLShiftRightB32(dst=vgpr(ldsRowId), shiftHex=hex(numRowsPerLDSBanks.bit_length()-1), src=vgpr(ldsRowId), comment="lds row id"))
  module.add(VAndB32(dst=vgpr(tmp), src0=vgpr(ldsRowId), src1=hex(1), comment="swap_bit = ldsRowId & 1"))
  if swizzleBpe == 1:  # FP8: step1=block-swap, step2=wave K_group rotation
    module.add(VLShiftLeftB32(dst=vgpr(tmp), shiftHex=hex(int(math.log2(half))), src=vgpr(tmp),
               comment=f"swap_bit * {half}"))
    module.add(VXorB32(dst=vgpr(baseColId), src0=vgpr(baseColId), src1=vgpr(tmp),
               comment="FP8 step1: block-swap %s" % baseName))
    for _, cId in copies:
      module.add(VMovB32(dst=vgpr(cId), src=vgpr(baseColId), comment="colIdB = colIdA"))
    module.add(VAndB32(dst=vgpr(tmp), src0=vgpr(waveId), src1=hex(1), comment="wave_half = waveId & 1"))
    module.add(VLShiftLeftB32(dst=vgpr(tmp), shiftHex=hex(1), src=vgpr(tmp), comment="rotation = wave_half * 2"))
    for tInfo, cId in pairs:
      if tInfo.loadRatioGR != 0.5:
        module.add(VAndB32(dst=vgpr(waveRotation), src0=vgpr(cId), src1=hex(4), comment="FP8 step2: block_bit = colId & 4"))
        module.add(VAndB32(dst=vgpr(cId), src0=vgpr(cId), src1=hex(3), comment="K_group = colId & 3"))
        module.add(VAddU32(dst=vgpr(cId), src0=vgpr(cId), src1=vgpr(tmp), comment="K_group + rotation"))
        module.add(VAndB32(dst=vgpr(cId), src0=vgpr(cId), src1=hex(3), comment="(K_group+rotation) % 4"))
        module.add(VAddU32(dst=vgpr(cId), src0=vgpr(cId), src1=vgpr(waveRotation), comment="K_group_rot + block_bit"))
  else:  # FP4/FP16: pair-swap (even ldsRowId) + intra/inter-wave rotation
    module.add(VCmpXEqU32(dst=VCC(), src0=0, src1=vgpr(tmp), comment="lds row id % 2 == 0 ?"))
    module.add(VMovB32(dst=vgpr(baseColId), src=vgpr(baseColId), dpp=DPPModifiers(quad_perm=[1,0,3,2]), comment="swap colId pairs for swizzling"))
    module.add(SMovB64(dst=EXEC(), src=-1))
    for _, cId in copies:
      module.add(VMovB32(dst=vgpr(cId), src=vgpr(baseColId), comment=""))
    module.addComment0("Rotation within a single wave")
    module.add(VLShiftRightB32(dst=vgpr(tmp), shiftHex=hex(1), src=vgpr(ldsRowId), comment=""))
    module.add(VLShiftLeftB32(dst=vgpr(tmp), shiftHex=hex(1), src=vgpr(tmp), comment="(ldsRowId //2) * 2"))
    module.add(VSubU32(dst=vgpr(tmp), src0=hex(blockSize), src1=vgpr(tmp), comment="rotation offset : blockSize - (ldsRowId//2)*2"))
    for tInfo, cId in pairs:
      if tInfo.loadRatioGR != 0.5:
        module.addComment0("Rotation per wave")
        module.add(VAndB32(dst=vgpr(waveRotation), src0=vgpr(waveId), src1=hex(1), comment=""))
        module.add(VLShiftLeftB32(dst=vgpr(waveRotation), shiftHex=hex((2*numRowsPerLDSBanks).bit_length() - 1), src=vgpr(waveRotation), comment=""))
        module.add(VSubU32(dst=vgpr(waveRotation), src0=vgpr(tmp), src1=vgpr(waveRotation), comment=""))
        module.add(VAddU32(dst=vgpr(cId), src0=vgpr(waveRotation), src1=vgpr(cId), comment=""))
      else:
        module.add(VAddU32(dst=vgpr(cId), src0=vgpr(tmp), src1=vgpr(cId), comment=""))
    for _, cId in pairs:
      module.add(VAndB32(dst=vgpr(cId), src0=vgpr(cId), src1=hex(blockSize-1), comment="(col + offset) % block_size"))
  lsuWaveId.close()
  writer.vgprPool.checkIn(tmpVgpr)

def _isGRTLU1(tileInfo):
  return bool(tileInfo.gr and isinstance(tileInfo.gr.config.tag, GRTag_TLU1))


def _graTileAssignment_rowMajorSingle(writer, kernel, module, tileInfo):
  """Row-major (TLU=0) GR offsets for a single tensor.

  Mirrors the interleaved A+B path, but every parameter comes from this
  tensor's own geometry so it can be paired with a TLU=1 operand (NN / TT).
  """
  wavesize = kernel["WavefrontSize"]
  loadWidth = tileInfo.loadWidthGR
  blockSize, numRowsPerLDSBanks = _grRowTiling(writer, tileInfo)
  tmpVgpr = writer.vgprPool.checkOut(5, tag="_graTileAssignment_rowMajorSingle_tmpVgpr")
  colId, rowId, rowOffset, waveId, laneId = range(tmpVgpr, tmpVgpr + 5)
  module.add(VLShiftRightB32(dst=vgpr(waveId), shiftHex=hex(wavesize.bit_length()-1), src=vgpr("Serial"), comment="Wave Id"))
  module.add(VAndB32(dst=vgpr(laneId), src0=vgpr("Serial"), src1=wavesize-1, comment=""))
  module.add(VAndB32(dst=vgpr(colId), src0=vgpr("Serial"), src1=(blockSize-1), comment="get col_id in wave for %uB load"%loadWidth))
  module.add(VLShiftRightB32(dst=vgpr(rowId), shiftHex=hex(blockSize.bit_length()-1), src=vgpr(laneId), comment="row id within wave"))
  _grSwizzleColIds(module, kernel, writer, [(tileInfo, colId)], blockSize,
                   numRowsPerLDSBanks, laneId, waveId, tileInfo.bpe)
  _grComputeRowPartition_legacy(module, kernel, writer, tileInfo, waveId, rowOffset, forGlobal=True)
  _grComputeAllOffsets_legacy(module, writer, tileInfo, colId, rowId, rowOffset, tileInfo.bpe)
  writer.vgprPool.checkIn(tmpVgpr)


def _graTileAssignment_legacy(writer, kernel, useSwizzling=True):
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
  # A pre-shuffled tensor already carries the host's layout, and fp6 keeps the
  # identity layout its LR assumes, so neither is swizzled.
  skipsSwizzle = lambda t: t.isPreShuffled or t.isFp6
  # The swizzle derives colIdB from colIdA, so only seed it separately when one
  # of the two skips the swizzle.
  if skipsSwizzle(tileInfoA) or skipsSwizzle(tileInfoB):
    module.add(VAndB32(dst=vgpr(colIdB), src0=vgpr("Serial"), src1=(blockSize-1), comment="colIdB base"))
  module.add(VLShiftRightB32(dst=vgpr(rowId), shiftHex=hex(blockSize.bit_length()-1), src=vgpr(laneId), comment="row id within wave"))
  swizzlePairs = [(t, c) for t, c in ((tileInfoA, colIdA), (tileInfoB, colIdB))
                  if not skipsSwizzle(t)]
  # B's base swizzle and second-load rotation follow the shared swizzle, not B's
  # own bpe, except with a pre-shuffled A: no mixed-type layout is validated for
  # that case (the FP8 LR path ignores A's pre-shuffled layout), so B's swizzle
  # follows B's own bpe there.
  swizzleBpe = tileInfoB.bpe if tileInfoA.isPreShuffled else sharedSwizzleBpe(tileInfoA)
  if swizzlePairs:
    _grSwizzleColIds(module, kernel, writer, swizzlePairs,
                     blockSize, numRowsPerLDSBanks, laneId, waveId, swizzleBpe)
  _grComputeRowPartition_legacy(module, kernel, writer, tileInfoA, waveId, rowOffsetA, forGlobal=True)
  _grComputeRowPartition_legacy(module, kernel, writer, tileInfoB, waveId, rowOffsetB, forGlobal=True)
  for tile, colId, rowOff in ((tileInfoA, colIdA, rowOffsetA), (tileInfoB, colIdB, rowOffsetB)):
    if tile.fp6Paired and tile.isPreShuffledFp6:
      _grComputeOffsetsPreShuffledFp6Paired(module, writer, kernel, tile, laneId, waveId)
      continue
    if tile.fp6Paired:
      _grComputeOffsetsFp6RowsPaired(module, writer, kernel, tile, laneId, waveId)
      continue
    if tile.isCachelineImages:
      _grComputeOffsetsFp6Cachelines(module, writer, kernel, tile, laneId, rowOff)
      continue
    if tile.isFp6:
      _grComputeOffsetsFp6Rows(module, writer, kernel, tile, laneId, rowOff)
      continue
    _grComputeAllOffsets_legacy(module, writer, tile, colId, rowId, rowOff, swizzleBpe)
    if tile.isPreShuffled:
      _addPreShuffleCorrectionToGROffsets(module, writer, kernel, tile, rowOff)

  writer.vgprPool.checkIn(tmpVgpr)
  for tile in (tileInfoA, tileInfoB):
    if not tile.isPreShuffledFp6 and not tile.fp6Paired:
      _grComputeSubtileOffsets_legacy(writer, module, tile)
  return module


def _tluPadFreeExtent(kernel, tileInfo):
  """Real free-dim element extent when the GR strip is padded, else None.

  A padded stack fetches tiles that are never read, and the SRD limit cannot
  exclude them (one linear bound over the K window), so the caller uses this
  extent to push the pad lanes out of range.  Only a single strip pads, and
  only at wave group 1 is m_chunk the absolute free-dim position.
  """
  tc = tileInfo.tc
  wgIdx = 0 if tc == 'A' else 1
  if int(kernel["MIWaveGroup"][wgIdx]) != 1:
    return None
  freeElems = int(kernel["MacroTile0" if tc == 'A' else "MacroTile1"])
  mtTiles = freeElems // int(tileInfo.mmaTileShape[0])
  stack = int(tileInfo.subtileShape[0])
  if stack <= 0 or mtTiles % stack == 0:
    return None
  return freeElems


def _graTileAssignment_tlu_colScatter(writer, kernel, tileInfo, module, laneId,
                                      strideK, cs):
  """GR per-lane offsets for the column-scatter TLU layout (8x1 fp4 and up).

  Thread T within load i holds logical (m_chunk, col_group), de-interleaved from
  T as the inverse of the LR read's bit-interleave, giving::

      offset(T, i) = ((col_group*N + i) * strideK + m_chunk * elemsPerChunk) * bpe

  col_group and m_chunk are load-independent, so they are computed once per lane
  and the loop only adds ``i * strideK``.  See SubtileTLUSwizzle.
  """
  tc = tileInfo.tc
  tile = tileInfo.gr
  bpeBits = int(8 * tileInfo.bpe)
  elemsPerChunk = int(16 / tileInfo.bpe)
  N = cs.N

  module.addComment0("%s: TLU=1 GR offset (col_scatter, %ux1)" % (tc, N))
  # De-interleave laneId (= thread T within the load) into m_chunk and col_group.
  mc = writer.vgprPool.checkOut(1, tag="_graColScatter_mc")
  cg = writer.vgprPool.checkOut(1, tag="_graColScatter_cg")
  bit = writer.vgprPool.checkOut(1, tag="_graColScatter_bit")
  # m_chunk: gather thread bits cs.mChunkThreadBits[j] -> m_chunk bit j.
  # A stack of 2 has cBits == 0 (no m_chunk bits), so the loop below leaves mc
  # untouched and this zero is the value that is used.
  module.add(VMovB32(dst=vgpr(mc), src=0, comment="%s: m_chunk = 0" % tc))
  for j, tb in enumerate(cs.mChunkThreadBits):
    module.add(VLShiftRightB32(dst=vgpr(bit), shiftHex=hex(tb), src=vgpr(laneId),
               comment="%s: laneId >> %u" % (tc, tb)))
    module.add(VAndB32(dst=vgpr(bit), src0=vgpr(bit), src1=hex(1),
               comment="%s: thread bit %u" % (tc, tb)))
    if j == 0:
      module.add(VMovB32(dst=vgpr(mc), src=vgpr(bit), comment="%s: m_chunk bit 0" % tc))
    else:
      module.add(VLShiftLeftB32(dst=vgpr(bit), shiftHex=hex(j), src=vgpr(bit),
                 comment="%s: -> m_chunk bit %u" % (tc, j)))
      module.add(VOrB32(dst=vgpr(mc), src0=vgpr(mc), src1=vgpr(bit),
                 comment="%s: accumulate m_chunk" % tc))
  # col_group: gather thread bits cs.cgThreadBits[i] -> col_group bit i.
  # gBits (= 7 - log2(N)) is never 0, so i == 0 below always writes cg first.
  for i, tb in enumerate(cs.cgThreadBits):
    module.add(VLShiftRightB32(dst=vgpr(bit), shiftHex=hex(tb), src=vgpr(laneId),
               comment="%s: laneId >> %u" % (tc, tb)))
    module.add(VAndB32(dst=vgpr(bit), src0=vgpr(bit), src1=hex(1),
               comment="%s: thread bit %u" % (tc, tb)))
    if i == 0:
      module.add(VMovB32(dst=vgpr(cg), src=vgpr(bit), comment="%s: col_group bit 0" % tc))
    else:
      module.add(VLShiftLeftB32(dst=vgpr(bit), shiftHex=hex(i), src=vgpr(bit),
                 comment="%s: -> col_group bit %u" % (tc, i)))
      module.add(VOrB32(dst=vgpr(cg), src0=vgpr(cg), src1=vgpr(bit),
                 comment="%s: accumulate col_group" % tc))
  # col_group * N (load-independent K-column base).
  module.add(VLShiftLeftB32(dst=vgpr(cg), shiftHex=hex(N.bit_length() - 1), src=vgpr(cg),
             comment="%s: col_group * %u (= K-column at load 0)" % (tc, N)))
  # A padded strip carries lanes whose free-dim chunk starts past the operand's
  # real tiles.  Compare while mc is still a chunk index: the bound is then small
  # enough to be an inline constant, where the element extent (192, 224) is not.
  # m_chunk is load-independent, so one compare covers every load; the select has
  # to come last though, after the per-wave offset is folded in, because the steps
  # between would mangle an out-of-range value back into a valid address.
  padFreeElems = _tluPadFreeExtent(kernel, tileInfo)
  laneSGPRCount = writer.states.laneSGPRCount
  with contextlib.ExitStack() as padStack:
    padMaskSgpr = None
    oobVgpr = None
    if padFreeElems is not None:
      padChunks = -(-padFreeElems // elemsPerChunk)
      oobVgpr = writer.vgprPool.checkOut(1, tag="_graColScatter_oob")
      module.add(VMovB32(dst=vgpr(oobVgpr), src="BufferOOB",
                 comment="%s: offset that the buffer bound rejects" % tc))
      padMaskSgpr = padStack.enter_context(
          writer.allocTmpSgpr(laneSGPRCount, alignment=laneSGPRCount,
                              tag="_graColScatter_padMask")).idx
      module.add(VCmpLtI32(dst=sgpr(padMaskSgpr, laneSGPRCount), src0=vgpr(mc),
                 src1=padChunks,
                 comment="%s: m_chunk < %u, i.e. lane inside the real %u elements?"
                         % (tc, padChunks, padFreeElems)))

    # m_chunk * elemsPerChunk (free-dim element start, load-independent).
    module.add(VLShiftLeftB32(dst=vgpr(mc), shiftHex=hex(elemsPerChunk.bit_length() - 1),
               src=vgpr(mc), comment="%s: m_chunk * %u (free-dim start)" % (tc, elemsPerChunk)))

    waveAxisOffVgpr = _tluWaveAxisGlobalOffset(writer, kernel, module, tileInfo)
    colK = writer.vgprPool.checkOut(1, tag="_graColScatter_colK")
    for i in range(tileInfo.numGRPerSubtile):
      out = tile.sharedVgprGROffset[i]
      # K-column for load i = col_group*N + i.
      module.add(VAddU32(dst=vgpr(colK), src0=hex(i), src1=vgpr(cg),
                 comment="%s: K-column = col_group*%u + %u" % (tc, N, i)))
      # colK * strideK (elements).
      module.add(VMulLOU32(dst=vgpr(colK), src0=strideK, src1=vgpr(colK),
                 comment="%s: K-column * strideK" % tc))
      # + m_chunk*elemsPerChunk (free dim is unit stride).
      module.add(VAddU32(dst=vgpr(colK), src0=vgpr(colK), src1=vgpr(mc),
                 comment="%s: + free-dim start" % tc))
      # * bpe (sub-byte safe).
      module.add(VLShiftLeftB32(dst=vgpr(colK), shiftHex=hex(bpeBits.bit_length() - 1),
                 src=vgpr(colK), comment="%s: * bpe" % tc))
      module.add(VLShiftRightB32(dst=vgpr(out), shiftHex=hex(3), src=vgpr(colK),
                 comment="%s: to bytes" % tc))
      if waveAxisOffVgpr is not None:
        module.add(VAddU32(dst=vgpr(out), src0=vgpr(out), src1=vgpr(waveAxisOffVgpr),
                   comment="%s: + per-wave free-dim (M/N) global offset" % tc))
      if padMaskSgpr is not None:
        module.add(VCndMaskB32(dst=vgpr(out), src0=vgpr(oobVgpr), src1=vgpr(out),
                   src2=sgpr(padMaskSgpr, laneSGPRCount),
                   comment="%s: pad lane -> BufferOOB, dropping its global read" % tc))

    if oobVgpr is not None:
      writer.vgprPool.checkIn(oobVgpr)

  if waveAxisOffVgpr is not None:
    writer.vgprPool.checkIn(waveAxisOffVgpr)
  writer.vgprPool.checkIn(colK)
  writer.vgprPool.checkIn(bit)
  writer.vgprPool.checkIn(cg)
  writer.vgprPool.checkIn(mc)
  return module


def _b128ChunkTiling(tileInfo, mStripBytes):
  """How one lane's b128 divides a strip: (chunks per K row, elements per chunk).

  A b128 covers 16/bpe contiguous free-dim elements at one K row.  Only fp4
  subdivides a row; every other TLU dtype keeps one chunk per K row, making the
  per-lane offset a pure K ramp.
  """
  chunksPerK = max(1, mStripBytes // 16) if float(tileInfo.bpe) == 0.5 else 1
  return chunksPerK, int(16 / tileInfo.bpe)


def _graTileAssignment_tlu(writer, kernel, tileInfo):
  """GR per-lane offset for TLU=1 (NT / free-dim contiguous) subtile tiles.

  The free dim is contiguous, so when one 128-bit buffer_load covers a whole
  free-dim strip at one K row the per-lane byte offset is a pure K ramp::

      offset(lane, i) = (laneId + i * wavesize) * strideK * bpe

  One VGPR per GR load into sharedVgprGROffset[]; the M/N position lives inside
  the load width, so there is no free-dim term and no bank swizzle.
  """
  module = Module()
  tc = tileInfo.tc
  tile = tileInfo.gr
  wavesize = kernel["WavefrontSize"]
  bpeBits = int(8 * tileInfo.bpe)
  unrollIdx = kernel["ProblemType"]["IndexUnroll"]
  # strideRef returns an sgpr(...) container, or a "constStride.." string when
  # the index is the packed unit-stride dim (not the case for the K index here).
  strideK = writer.strideRef(tc, unrollIdx)

  module.addComment0("%s: TLU=1 GR offset (K ramp)" % tc)
  laneId = writer.vgprPool.checkOut(1, tag="_graTileAssignment_tlu_laneId")
  module.add(VAndB32(dst=vgpr(laneId), src0=vgpr("Serial"), src1=wavesize - 1,
             comment="%s: laneId" % tc))

  # Column-scatter GR (8x1 and up): a single-bit XOR can no longer reach 1-way,
  # so each DTL load owns a scattered set of K-columns.  Handled in full by the
  # helper below (per-lane deinterleave -> global K/M offset per load).
  cs = selectTLUColScatter(tileInfo)
  if cs is not None:
    _graTileAssignment_tlu_colScatter(writer, kernel, tileInfo, module, laneId,
                                      strideK, cs)
    writer.vgprPool.checkIn(laneId)
    return module

  swz = selectTLUSwizzle(tileInfo)
  tmpVgpr = writer.vgprPool.checkOut(1, tag="_graTileAssignment_tlu_tmpVgpr")
  swzTmp = writer.vgprPool.checkOut(1, tag="_graTileAssignment_tlu_swzTmp") if swz else None

  instM = int(tileInfo.mmaTileShape[0])
  mStripBytes = int(tileInfo.subtileShape[0] * instM * tileInfo.bpe)
  chunksPerK, elemsPerChunk = _b128ChunkTiling(tileInfo, mStripBytes)
  mTileTmp = writer.vgprPool.checkOut(1, tag="_graTileAssignment_tlu_mTileTmp") if chunksPerK > 1 else None

  # Multi-wave: waves split the free dim (M for A via MIWaveGroup[0], N for B
  # via MIWaveGroup[1]).  Each axis-wave owns localSubtileGrid[0] strips, so its
  # global read starts subtileM*localSub0 free-dim elements later.  The free dim
  # is unit-stride, so this is a flat byte offset added to every GR load.
  waveAxisOffVgpr = _tluWaveAxisGlobalOffset(writer, kernel, module, tileInfo)

  for i in range(tileInfo.numGRPerSubtile):
    out = tile.sharedVgprGROffset[i]
    # Physical chunk P handled by this lane in load i: laneId + i*wavesize
    module.add(VAddU32(dst=vgpr(tmpVgpr), src0=hex(i * wavesize), src1=vgpr(laneId),
               comment="%s: chunk P = laneId + %u" % (tc, i * wavesize)))
    # Bank-conflict swizzle (NT LDS layout): permute which global K-row this
    # lane loads so physical LDS chunk P holds logical K = fswz(P).  fswz is an
    # involution, so the LR read applies the same flip and A round-trips.  See
    # SubtileTLUSwizzle and format.md.
    if swz:
      module.add(VLShiftRightB32(dst=vgpr(swzTmp), shiftHex=hex(swz.xorFromBit),
                 src=vgpr(tmpVgpr), comment="%s: chunk >> %u" % (tc, swz.xorFromBit)))
      module.add(VAndB32(dst=vgpr(swzTmp), src0=vgpr(swzTmp), src1=hex(1),
                 comment="%s: chunk[%u]" % (tc, swz.xorFromBit)))
      module.add(VLShiftLeftB32(dst=vgpr(swzTmp), shiftHex=hex(swz.xorToBit),
                 src=vgpr(swzTmp), comment="%s: -> bit %u" % (tc, swz.xorToBit)))
      module.add(VXorB32(dst=vgpr(tmpVgpr), src0=vgpr(tmpVgpr), src1=vgpr(swzTmp),
                 comment="%s: chunk[%u] ^= chunk[%u]" % (tc, swz.xorToBit, swz.xorFromBit)))
    if chunksPerK > 1:
      # Split chunk P into K row (P // chunksPerK) and intra-row M block
      # (P % chunksPerK) of elemsPerChunk elements.  chunksPerK is a power of 2.
      cpkBits = chunksPerK.bit_length() - 1
      module.add(VAndB32(dst=vgpr(mTileTmp), src0=vgpr(tmpVgpr), src1=hex(chunksPerK - 1),
                 comment="%s: M block = P %% %u" % (tc, chunksPerK)))
      module.add(VLShiftRightB32(dst=vgpr(tmpVgpr), shiftHex=hex(cpkBits), src=vgpr(tmpVgpr),
                 comment="%s: K row = P // %u" % (tc, chunksPerK)))
      # K row * strideK (elements)
      module.add(VMulLOU32(dst=vgpr(tmpVgpr), src0=strideK,
                 src1=vgpr(tmpVgpr), comment="%s: K row * strideK" % tc))
      # + M block * elemsPerChunk (free dim is unit stride)
      module.add(VLShiftLeftB32(dst=vgpr(mTileTmp), shiftHex=hex(elemsPerChunk.bit_length() - 1),
                 src=vgpr(mTileTmp), comment="%s: M block * %u" % (tc, elemsPerChunk)))
      module.add(VAddU32(dst=vgpr(tmpVgpr), src0=vgpr(tmpVgpr), src1=vgpr(mTileTmp),
                 comment="%s: K*strideK + M block" % tc))
    else:
      # * strideK (elements)
      module.add(VMulLOU32(dst=vgpr(tmpVgpr), src0=strideK,
                 src1=vgpr(tmpVgpr), comment="%s: * strideK" % tc))
    # * bpe (sub-byte safe: <<(bpeBits.bit_length()-1) then >>3)
    module.add(VLShiftLeftB32(dst=vgpr(tmpVgpr), shiftHex=hex(bpeBits.bit_length() - 1),
               src=vgpr(tmpVgpr), comment="%s: K*stride*bpe" % tc))
    module.add(VLShiftRightB32(dst=vgpr(out), shiftHex=hex(3), src=vgpr(tmpVgpr),
               comment="%s: to bytes" % tc))
    if waveAxisOffVgpr is not None:
      module.add(VAddU32(dst=vgpr(out), src0=vgpr(out), src1=vgpr(waveAxisOffVgpr),
                 comment="%s: + per-wave free-dim (M/N) global offset" % tc))
  if swzTmp is not None:
    writer.vgprPool.checkIn(swzTmp)
  if mTileTmp is not None:
    writer.vgprPool.checkIn(mTileTmp)
  if waveAxisOffVgpr is not None:
    writer.vgprPool.checkIn(waveAxisOffVgpr)
  writer.vgprPool.checkIn(tmpVgpr)
  writer.vgprPool.checkIn(laneId)
  return module


def _tluKRowsPerWave(tileInfo, coopWaves):
  """K rows one wave owns when several share a strip.

  The unit matches what the per-lane GR offset walks: under col_scatter the load
  index is itself the K column, so a wave owning numGRPerSubtile loads starts
  that many columns in; on the plain K ramp the strip's K rows divide by the
  group.
  """
  if selectTLUColScatter(tileInfo) is not None:
    return int(tileInfo.numGRPerSubtile)
  kRows = int(tileInfo.mmaTileShape[1] * tileInfo.subtileShape[1])
  return kRows // coopWaves


def _tluWaveAxisId(writer, kernel, module, tc, dst):
  """Compute this wave's axis index for TLU multi-wave partitioning into dst.

  A splits along M (MIWaveGroup[0]): axisId = waveId % mWaves.
  B splits along N (MIWaveGroup[1]): axisId = waveId // mWaves.
  Returns True if the axis actually splits (axisWaves > 1), else leaves dst=0.
  """
  wavesize = kernel["WavefrontSize"]
  mWaves = kernel["MIWaveGroup"][0]
  axisWaves = kernel["MIWaveGroup"][0] if tc == 'A' else kernel["MIWaveGroup"][1]
  if axisWaves <= 1:
    module.add(VMovB32(dst=vgpr(dst), src=0, comment="%s: single axis-wave" % tc))
    return False
  module.add(VLShiftRightB32(dst=vgpr(dst), shiftHex=hex(wavesize.bit_length() - 1),
             src=vgpr("Serial"), comment="%s: waveId" % tc))
  if tc == 'A':
    module.add(VAndB32(dst=vgpr(dst), src0=vgpr(dst), src1=hex(mWaves - 1),
               comment="%s: waveIdM = waveId %% %d" % (tc, mWaves)))
  else:
    module.add(VLShiftRightB32(dst=vgpr(dst), shiftHex=hex(mWaves.bit_length() - 1),
               src=vgpr(dst), comment="%s: waveIdN = waveId / %d" % (tc, mWaves)))
    # LocalSplitU stacks the group index above the M x N wave grid, so the
    # shift alone leaves waveIdN + nWaves*lsuId here.  Emits nothing at
    # LocalSplitU=1.
    if lsuEnabled(kernel):
      module.add(VAndB32(dst=vgpr(dst), src0=vgpr(dst), src1=hex(axisWaves - 1),
                 comment="%s: drop the LSU group bits above waveIdN" % tc))
  return True


def _tluCoopWaveId(writer, kernel, module, tileInfo, dst):
  """Index of this wave within the group cooperating on one strip's fetch.

  When only the axis-waves fetch (grCoopWaves == grWavesPerStrip) that index is
  the axis id.  When every wave fetches, it is the full waveId, so the whole
  wavefront covers the strip once instead of each other-axis wave refetching it.
  Returns True if the index can be non-zero.
  """
  tc = tileInfo.tc
  coop = int(tileInfo.grCoopWaves)
  if coop <= 1:
    module.add(VMovB32(dst=vgpr(dst), src=0, comment="%s: single fetching wave" % tc))
    return False
  perStrip = max(1, int(tileInfo.grWavesPerStrip))
  kSplit = max(1, coop // perStrip)
  if kSplit <= 1:
    ok = _tluWaveAxisId(writer, kernel, module, tc, dst)
    # The index is a position inside one strip, so it wraps at perStrip.  Only
    # when a single strip spans every axis wave is that the axis id itself; with
    # more than one strip the axis waves past the first group repeat the same
    # positions in the next strip, which _tluStripIdx then steps to.
    if ok and perStrip > 1:
      module.add(VAndB32(dst=vgpr(dst), src0=vgpr(dst), src1=hex(perStrip - 1),
                 comment="%s: position within the strip (axisId %% %u)" % (tc, perStrip)))
    return ok
  # index = (axisId % perStrip) * kSplit + otherId, a bijection onto [0, coop).
  wavesize = kernel["WavefrontSize"]
  mWaves = kernel["MIWaveGroup"][0]
  wid = writer.vgprPool.checkOut(1, tag="_tluCoopWaveId_wid_%s" % tc)
  module.add(VLShiftRightB32(dst=vgpr(wid), shiftHex=hex(wavesize.bit_length() - 1),
             src=vgpr("Serial"), comment="%s: waveId" % tc))
  if tc == 'A':
    module.add(VLShiftRightB32(dst=vgpr(dst), shiftHex=hex(mWaves.bit_length() - 1),
               src=vgpr(wid), comment="%s: otherId = waveId / %d" % (tc, mWaves)))
  else:
    module.add(VAndB32(dst=vgpr(dst), src0=vgpr(wid), src1=hex(mWaves - 1),
               comment="%s: otherId = waveId %% %d" % (tc, mWaves)))
  if perStrip > 1:
    ax = writer.vgprPool.checkOut(1, tag="_tluCoopWaveId_ax_%s" % tc)
    if tc == 'A':
      module.add(VAndB32(dst=vgpr(ax), src0=vgpr(wid), src1=hex(mWaves - 1),
                 comment="%s: axisId = waveId %% %d" % (tc, mWaves)))
    else:
      module.add(VLShiftRightB32(dst=vgpr(ax), shiftHex=hex(mWaves.bit_length() - 1),
                 src=vgpr(wid), comment="%s: axisId = waveId / %d" % (tc, mWaves)))
    module.add(VAndB32(dst=vgpr(ax), src0=vgpr(ax), src1=hex(perStrip - 1),
               comment="%s: axisId %% %d" % (tc, perStrip)))
    module.add(VLShiftLeftB32(dst=vgpr(ax), shiftHex=hex(kSplit.bit_length() - 1),
               src=vgpr(ax), comment="%s: * %d K slices" % (tc, kSplit)))
    module.add(VAddU32(dst=vgpr(dst), src0=vgpr(dst), src1=vgpr(ax),
               comment="%s: fetch-group index" % tc))
    writer.vgprPool.checkIn(ax)
  writer.vgprPool.checkIn(wid)
  return True


def _tluStripIdx(writer, kernel, module, tc, ti, dst):
  """Which free-dim strip this wave's fetch group owns, into dst.

  grWavesPerStrip axis waves share a strip; the axis waves past that own the
  next strip along the free dim.  Returns False when the free dim is a single
  strip, so callers can skip the step.
  """
  strips = int(ti.globalSubtileGrid[0])
  perStrip = max(1, int(ti.grWavesPerStrip))
  if strips <= 1 or perStrip <= 1:
    return False
  assert perStrip & (perStrip - 1) == 0, \
         "grWavesPerStrip must be a power of two to shift, got %u" % perStrip
  if not _tluWaveAxisId(writer, kernel, module, tc, dst):
    return False
  module.add(VLShiftRightB32(dst=vgpr(dst), shiftHex=hex(perStrip.bit_length() - 1),
             src=vgpr(dst), comment="%s: strip = axisId / %u" % (tc, perStrip)))
  return True


def _tluWaveAxisGlobalOffset(writer, kernel, module, tileInfo):
  """VGPR holding this wave's free-dim (M/N) global byte offset, or None.

  Each axis-wave owns localSubtileGrid[0] strips of subtileM free-dim elements;
  the free dim is unit-stride, so the byte offset is
  axisId * localSub0 * subtileM * bpe.  Returns None when the axis does not
  split (single wave) so callers can skip the add.
  """
  tc = tileInfo.tc
  axisWaves = kernel["MIWaveGroup"][0] if tc == 'A' else kernel["MIWaveGroup"][1]
  wavesPerStrip = int(tileInfo.grWavesPerStrip)
  coopWaves = int(tileInfo.grCoopWaves)
  winSplit = int(tileInfo.grKWindowSplit)
  if axisWaves <= 1 and coopWaves <= 1 and winSplit <= 1:
    return None
  dst = writer.vgprPool.checkOut(1, tag="_tluWaveAxisGlobalOffset_%s" % tc)
  # Shared strips split by K across the fetching waves; whole-strip ownership
  # steps along the free dim by axis id.
  idOk = (_tluCoopWaveId(writer, kernel, module, tileInfo, dst) if wavesPerStrip > 1
           else _tluWaveAxisId(writer, kernel, module, tc, dst))
  if not idOk:
    # No free-dim step, but the other-axis waves may still be taking K slices of
    # the single strip this wave owns.
    writer.vgprPool.checkIn(dst)
    return _tluKSliceGlobalOffset(writer, kernel, module, tileInfo) if wavesPerStrip <= 1 else None
  if wavesPerStrip > 1:
    # Waves sharing a strip split its K rows, so wave a starts at K row
    # a * kRowsPerWave.  K is the strided dim on TLU=1, hence the runtime stride.
    kRowsPerWave = _tluKRowsPerWave(tileInfo, coopWaves)
    unrollIdx = kernel["ProblemType"]["IndexUnroll"]
    strideK = writer.strideRef(tc, unrollIdx)
    tmpS = writer.sgprPool.checkOut(1, tag="_tluWaveAxisKOffset_s_%s" % tc, preventOverflow=False)
    module.add(SMovB32(dst=sgpr(tmpS), src=hex(kRowsPerWave), comment="%s: K rows per wave" % tc))
    module.add(VMulLOU32(dst=vgpr(dst), src0=sgpr(tmpS), src1=vgpr(dst),
          comment="%s: wave K-row base = axisId*%d" % (tc, kRowsPerWave)))
    module.add(VMulLOU32(dst=vgpr(dst), src0=strideK, src1=vgpr(dst),
          comment="%s: K row * strideK (elements)" % tc))
    # bpe is per-operand: 0.5 for fp4 shifts right, but the bf16 TLU=1 geometry
    # has a bpe of 2 and has to shift left, so let the helper pick.
    module.add(vectorMultiplyBpe(dst, dst, float(tileInfo.bpe),
          comment="%s: elements -> bytes" % tc))
    writer.sgprPool.checkIn(tmpS)
    stripVgpr = writer.vgprPool.checkOut(1, tag="_tluWaveAxisStrip_%s" % tc)
    if _tluStripIdx(writer, kernel, module, tc, tileInfo, stripVgpr):
      subtileM = int(tileInfo.subtileShape[0] * tileInfo.mmaTileShape[0])
      stripBytes = int(subtileM * tileInfo.bpe)
      tmpS2 = writer.sgprPool.checkOut(1, tag="_tluWaveAxisStrip_s_%s" % tc,
                                       preventOverflow=False)
      module.add(SMovB32(dst=sgpr(tmpS2), src=hex(stripBytes),
            comment="%s: free-dim bytes per strip" % tc))
      module.add(VMulLOU32(dst=vgpr(stripVgpr), src0=sgpr(tmpS2), src1=vgpr(stripVgpr),
            comment="%s: strip * %u" % (tc, stripBytes)))
      module.add(VAddU32(dst=vgpr(dst), src0=vgpr(dst), src1=vgpr(stripVgpr),
            comment="%s: + free-dim strip offset" % tc))
      writer.sgprPool.checkIn(tmpS2)
    writer.vgprPool.checkIn(stripVgpr)
    return dst
  localSub0 = int(tileInfo.localSubtileGrid[0])
  subtileM = int(tileInfo.subtileShape[0] * tileInfo.mmaTileShape[0])
  strideBytes = int(localSub0 * subtileM * tileInfo.bpe)
  tmpS = writer.sgprPool.checkOut(1, tag="_tluWaveAxisGlobalOffset_s_%s" % tc, preventOverflow=False)
  module.add(SMovB32(dst=sgpr(tmpS), src=hex(strideBytes), comment="%s: free-dim wave stride" % tc))
  module.add(VMulLOU32(dst=vgpr(dst), src0=sgpr(tmpS), src1=vgpr(dst),
        comment="%s: wave free-dim global offset = axisId*%d" % (tc, strideBytes)))
  writer.sgprPool.checkIn(tmpS)
  # Whole-strip ownership plus a K split: the other-axis waves take a slice of
  # this strip's K rows on top of the free-dim step.
  kOff = _tluKSliceGlobalOffset(writer, kernel, module, tileInfo)
  if kOff is not None:
    module.add(VAddU32(dst=vgpr(dst), src0=vgpr(dst), src1=vgpr(kOff),
          comment="%s: + K-slice offset" % tc))
    writer.vgprPool.checkIn(kOff)
  return dst


def _tluKWaveSlots(tileInfo):
  """(kSplit, winSplit, rowsPerSlice, rowsPerWindowRun) for one tile's fetch group.

  A strip column is cut kSplit ways inside a single K window and winSplit ways
  across whole K windows.  Fetch-group index g decomposes as
  ``slice = g % kSplit`` and ``run = (g // kSplit) % winSplit``; the two row
  counts convert each of those to K rows.  The sId1 an emit sees is the first
  window of a winSplit-sized group, so one run is one window.
  """
  coop = int(tileInfo.grCoopWaves)
  perStrip = max(1, int(tileInfo.grWavesPerStrip))
  kSplit = max(1, coop // perStrip)
  winSplit = max(1, int(tileInfo.grKWindowSplit))
  kRowsPerWindow = int(tileInfo.mmaTileShape[1] * tileInfo.subtileShape[1])
  if selectTLUColScatter(tileInfo) is not None:
    # col_scatter: the load index IS the K column (col = col_group*N + L), so a
    # wave owning numGRPerSubtile consecutive loads starts that many K rows in.
    rowsPerSlice = int(tileInfo.numGRPerSubtile)
  else:
    rowsPerSlice = kRowsPerWindow // kSplit
  return kSplit, winSplit, rowsPerSlice, kRowsPerWindow


def _tluOtherAxisId(writer, kernel, module, tc, dst):
  """Emit dst = this wave's index along the axis the operand does NOT depend on."""
  mWaves = kernel["MIWaveGroup"][0]
  wavesize = kernel["WavefrontSize"]
  module.add(VLShiftRightB32(dst=vgpr(dst), shiftHex=hex(wavesize.bit_length() - 1),
             src=vgpr("Serial"), comment="%s: waveId" % tc))
  if tc == 'A':
    module.add(VLShiftRightB32(dst=vgpr(dst), shiftHex=hex(mWaves.bit_length() - 1),
               src=vgpr(dst), comment="%s: otherId = waveId / %d" % (tc, mWaves)))
  else:
    module.add(VAndB32(dst=vgpr(dst), src0=vgpr(dst), src1=hex(mWaves - 1),
               comment="%s: otherId = waveId %% %d" % (tc, mWaves)))


def _tluKSliceTerms(writer, kernel, module, tileInfo, src, dst, sliceUnit, runUnit, tag):
  """dst = (src % kSplit)*sliceUnit + ((src // kSplit) % winSplit)*runUnit.

  ``src`` holds the fetch-group index (this wave's other-axis id).  Driven with
  K-row units for the global address and byte units for the LDS write address
  so the two stay in lock step.
  """
  tc = tileInfo.tc
  kSplit, winSplit, _, _ = _tluKWaveSlots(tileInfo)
  otherWaves = int(tileInfo.grOtherAxisWaves)
  tmpS = writer.sgprPool.checkOut(1, tag="%s_s_%s" % (tag, tc), preventOverflow=False)
  if kSplit > 1:
    if kSplit < otherWaves:
      # The group is narrower than the other-axis wave count, so several waves
      # land on the same slice -- a residual refetch the strip cannot avoid.
      module.add(VAndB32(dst=vgpr(dst), src0=vgpr(src), src1=hex(kSplit - 1),
                 comment="%s: K slice = index %% %d" % (tc, kSplit)))
    else:
      module.add(VMovB32(dst=vgpr(dst), src=vgpr(src), comment="%s: K slice" % tc))
    module.add(SMovB32(dst=sgpr(tmpS), src=hex(sliceUnit), comment="%s: per K slice" % tc))
    module.add(VMulLOU32(dst=vgpr(dst), src0=sgpr(tmpS), src1=vgpr(dst),
               comment="%s: K-slice base = slice*%d" % (tc, sliceUnit)))
  else:
    module.add(VMovB32(dst=vgpr(dst), src=0, comment="%s: no K slice within a window" % tc))
  if winSplit > 1:
    run = writer.vgprPool.checkOut(1, tag="%s_run_%s" % (tag, tc))
    module.add(VLShiftRightB32(dst=vgpr(run), shiftHex=hex(kSplit.bit_length() - 1),
               src=vgpr(src), comment="%s: drop the K-slice bits" % tc))
    module.add(VAndB32(dst=vgpr(run), src0=vgpr(run), src1=hex(winSplit - 1),
               comment="%s: K-window run = index / %d %% %d" % (tc, kSplit, winSplit)))
    module.add(SMovB32(dst=sgpr(tmpS), src=hex(runUnit), comment="%s: per K-window run" % tc))
    module.add(VMulLOU32(dst=vgpr(run), src0=sgpr(tmpS), src1=vgpr(run),
               comment="%s: K-window base = run*%d" % (tc, runUnit)))
    module.add(VAddU32(dst=vgpr(dst), src0=vgpr(dst), src1=vgpr(run),
               comment="%s: + K-window run" % tc))
    writer.vgprPool.checkIn(run)
  writer.sgprPool.checkIn(tmpS)


def _tluKSliceGlobalOffset(writer, kernel, module, tileInfo):
  """Global byte offset of this wave's K slice within the strip column it fetches.

  Returns None when the column is not K-split across the other-axis waves.
  """
  tc = tileInfo.tc
  kSplit, winSplit, rowsPerSlice, rowsPerRun = _tluKWaveSlots(tileInfo)
  if kSplit <= 1 and winSplit <= 1:
    return None
  dst = writer.vgprPool.checkOut(1, tag="_tluKSlice_%s" % tc)
  other = writer.vgprPool.checkOut(1, tag="_tluKSliceOther_%s" % tc)
  _tluOtherAxisId(writer, kernel, module, tc, other)
  _tluKSliceTerms(writer, kernel, module, tileInfo, other, dst,
                  rowsPerSlice, rowsPerRun, "_tluKSlice")
  writer.vgprPool.checkIn(other)
  unrollIdx = kernel["ProblemType"]["IndexUnroll"]
  strideK = writer.strideRef(tc, unrollIdx)
  module.add(VMulLOU32(dst=vgpr(dst), src0=strideK, src1=vgpr(dst),
        comment="%s: K row * strideK (elements)" % tc))
  module.add(vectorMultiplyBpe(dst, dst, float(tileInfo.bpe),
        comment="%s: elements -> bytes" % tc))
  return dst


def _grComputeSubtileOffsets_tlu(writer, module, tileInfo):
  """Fill per-subtile-row global-M soffset registers for TLU=1 (NT).

  Each subtile strip covers ``subtileM = subtileShape[0]*instM`` free-dim rows.
  For NT the free dim (M for A, N for B) is unit-stride, so the global byte
  offset between adjacent strips is ``subtileM * bpe``.  Row 0 needs no soffset
  (RegList empty); row r>=1 gets r*subtileM*bpe.  These feed the ``soffset``
  field of the per-strip buffer_load in emitSingleBufferLoad.
  """
  tc = tileInfo.tc
  subtileM = int(tileInfo.subtileShape[0] * tileInfo.mmaTileShape[0])
  strideBytes = int(subtileM * tileInfo.bpe)
  for regId in range(len(tileInfo.localSubtilesRegister)):
    rl = tileInfo.localSubtilesRegister[regId]
    if len(rl) == 0:
      continue  # row 0: soffset stays 0
    off = strideBytes * regId
    if rl.is_sgpr:
      module.add(SMovB32(dst=rl.ref(0), src=hex(off),
                 comment="%s: subtile row %u soffset = %u*subtileM*bpe" % (tc, regId, regId)))
    else:
      # VGPR fallback: bake soffset into each per-load offset VGPR.
      for i, reg in enumerate(rl):
        module.add(VAddU32(dst=vgpr(reg), src0=vgpr(tileInfo.sharedVgprGROffset[i]),
                   src1=hex(off), comment="%s: subtile row %u offset (vgpr)" % (tc, regId)))
  return module
def _addPreShuffleCorrectionToGROffsets(module, writer, kernel, tile, rowOffset):
  """Fold aligned 16-row HBM padding into pre-shuffled GR offsets."""
  tc = tile.tc
  strideRef = "StrideA0I" if tc == 'A' else "StrideB1J"
  depthU = int(tile.subIterKBytes / tile.bpe)
  nTileRows = tile.mmaTileShape[0]
  corrVgpr = writer.vgprPool.checkOut(
      1, tag="_addPreShuffleCorrectionToGROffsets_corrVgpr")
  tmpSgpr = writer.sgprPool.checkOut(
      1, tag="_addPreShuffleCorrectionToGROffsets_tmpSgpr", preventOverflow=False)

  module.add(VAndB32(dst=vgpr(corrVgpr),
                     src0=hex(~(nTileRows - 1) & 0xFFFFFFFF),
                     src1=vgpr(rowOffset), comment="aligned pre-shuffled row"))
  if tile.bpe == 0.5:
    # Halve the stride rather than the product: a K shorter than one DepthU
    # window makes this step legitimately negative, and shifting the product
    # right is a logical shift, which would turn it into roughly 2**31.
    module.add(SLShiftRightB32(dst=sgpr(tmpSgpr), shiftHex=hex(1),
                               src=sgpr(strideRef), comment="FP4 elements to bytes"))
    module.add(SSubU32(dst=sgpr(tmpSgpr), src0=sgpr(tmpSgpr), src1=hex(depthU // 2),
                       comment="stride - DepthU"))
  else:
    module.add(SSubU32(dst=sgpr(tmpSgpr), src0=sgpr(strideRef), src1=hex(depthU),
                       comment="stride - DepthU"))
  module.add(VMulLOU32(dst=vgpr(corrVgpr), src0=sgpr(tmpSgpr),
                       src1=vgpr(corrVgpr), comment="row padding correction"))

  for i, grOffset in enumerate(tile.sharedVgprGROffset):
    module.add(VAddU32(dst=vgpr(grOffset), src0=vgpr(grOffset),
                       src1=vgpr(corrVgpr),
                       comment="pre-shuffled %s GR[%u] correction" % (tc, i)))
  writer.vgprPool.checkIn(corrVgpr)
  writer.sgprPool.checkIn(tmpSgpr)


##################################################
# Subroutine to generate GR load code
#
def _emitFp6PairedLoads(tileInfo, kernel, sId1):
  """The wave's loads of the slot starting at K step sId1 (TileInfo.fp6Paired):
  load i fills chunk waveId + fp6PairedRoundStart(i), at that many KB into
  the slot (the wave's KB is in LocalWriteBase).  The K step's global offset rides in the
  load immediate, or past it in the address VGPR.
  """
  module = Module()
  tc = tileInfo.tc
  assert sId1 % tileInfo.fp6PairKSteps == 0
  loadBytes = tileInfo.waveSize * tileInfo.loadWidthGR
  base = tileInfo.ldsSubtileOffset(0, sId1)
  offsetK = sId1 * tileInfo.fp6KStepBytes
  inImmediate = _fp6PairedKStepInImmediate(tileInfo, sId1)
  writeBase = sgpr("LocalWriteBaseAddr%s" % tc)
  for i, voff in enumerate(tileInfo.sharedVgprGROffset):
    m0Offset = base + tileInfo.fp6PairedRoundStart(i) * loadBytes
    if inImmediate:
      mubuf = MUBUFModifiers(offen=True, offset12=offsetK, lds=True, **_ntModifiers(kernel, tc))
      module.add(SAddU32(dst=mgpr(0), src0=writeBase, src1=m0Offset - offsetK))
    else:
      mubuf = MUBUFModifiers(offen=True, lds=True, **_ntModifiers(kernel, tc))
      module.add(VAddU32(dst=vgpr(tileInfo.grAddrVgpr), src0=hex(offsetK), src1=vgpr(voff),
                         comment="%s: K step %u" % (tc, sId1)))
      voff = tileInfo.grAddrVgpr
      module.add(SAddU32(dst=mgpr(0), src0=writeBase, src1=m0Offset))
    module.add(BufferLoadB128(dst=None, vaddr=vgpr(voff), saddr=sgpr("Srd%s" % tc, 4), soffset=0, mubuf=mubuf,
                              comment="%s fp6 K %u load %u" % (tc, sId1, i)))
  return module


def _ntModifiers(kernel, tc):
  """glc / slc / nt of tc's loads, from NonTemporal<tc>."""
  nt = kernel.get("NonTemporal%s" % tc, 0)
  return dict(glc=bool(nt & 0x1), slc=bool(nt & 0x2), nt=bool(nt & 0x4))


def emitSingleBufferLoad(tileInfo, kernel, sId0, sId1, writer=None, mt=None):
  """Emit buffer_load instructions for a single subtile (sId0, sId1).

  When loadRatioGR > 1, multiple local subtiles share the same global read.
  Only the first subtile in each group emits the load; others return empty.

  Args:
      tileInfo: TileInfo or TileInfo for the tensor component
      sId0:     Subtile row index
      sId1:     Subtile column index (K-dimension)
      writer:   KernelWriter (needed on the TLU=1 path to look up the runtime
                K stride for K-window (sId1>0) global-address advances).
  """
  module = Module()

  # TDM path: emit one tensor_load_to_lds per tensor, skip all per-subtile DTL loads
  if kernel.get("enableTDM%s" % tileInfo.tc[0], False):
    if sId0 == 0 and sId1 == 0:
      tc = tileInfo.tc
      group0 = "tdm%sGroup0" % tc
      group1 = "tdm%sGroup1" % tc
      isSubtileIter = _isSubtileIterateMode(kernel, tc)
      group2 = sgpr("tdm%sGroup2" % tc, 4) if isSubtileIter else None
      group3 = sgpr("tdm%sGroup3" % tc, 4) if isSubtileIter else None
      tensor = writer.tdmLoadModifiers(kernel, tc) if writer is not None else None
      module.add(TensorLoadToLds(sgpr(group0, 4), sgpr(group1, 8), group2, group3,
                                 comment="TDM: global->LDS for %s" % tc, tensor=tensor))
    return module

  if tileInfo.fp6Paired:
    return _emitFp6PairedLoads(tileInfo, kernel, sId1)

  linearId = tileInfo.getLocalSubtileLinearId(sId0, sId1)
  grBaseId = int(math.floor(linearId / tileInfo.loadRatioGR))

  if tileInfo.loadRatioGR > 1:
    firstInGroup = int(grBaseId * tileInfo.loadRatioGR)
    if linearId != firstInGroup:
      return module

  tc = tileInfo.tc

  # For TLU=1 the scheduler yields sId0 in MMA-tile units (steps by
  # subtileShape[0]); convert to a subtile-row index so multi-strip macro tiles
  # (MT > one subtile) address the right LDS strip and soffset group.
  isTLU1 = bool(tileInfo.gr and isinstance(tileInfo.gr.config.tag, GRTag_TLU1))
  stackM = int(tileInfo.subtileShape[0])
  subtileRow = (sId0 // stackM) if isTLU1 else sId0

  regListIdx = tileInfo.grRegGroupForSubtileRow(subtileRow)
  regList = tileInfo.localSubtilesRegister[regListIdx]
  useSgpr = regList.is_sgpr

  if tileInfo.isCachelineImages:
    offsetK = sId1 * CACHELINE_BYTES  # sId1 is the cacheline
  else:
    offsetK = _globalKBytes(tileInfo, sId1)
    if tileInfo.isPreShuffled:
      offsetK = _preShuffledKStepBytes(tileInfo, offsetK)

  subtileOffset = int(math.ceil(tileInfo.loadRatioGR*tileInfo.ldsSubtileSize))
  # loadRatioGR folds in grLoadWaves, so subtileOffset is the bytes one
  # *cooperative* load round covers.  Waves that share a strip are separated
  # within it by whole load-blocks (each takes a slice of the strip's
  # K rows) rather than interleaved within one block, so a wave still advances
  # m0 by its own single-wave block, not by the cooperative total.
  coopWaves = int(tileInfo.grCoopWaves)
  if isTLU1 and coopWaves > 1:
    # TLU=1 only: loadRatioGR folds in every cooperating wave, so undo it to get
    # the bytes a single wave's own load block covers.  TLU=0 keeps the
    # cooperative stride, which is what its m0 walk expects.
    subtileOffset = int(subtileOffset // coopWaves)
  WriteBaseAddr = "LocalWriteBaseAddr%s"%tc
  padBytes = tluPadBytes(tileInfo)
  # Pad-aware LDS stride between subtile strips (M/N direction).
  stripStride = stripStrideBytes(tileInfo) if isTLU1 else int(tileInfo.subtileSize)
  # K-window (sId1) global-address advance for TLU=1.
  #
  # For NT the free (M/N) dim is unit-stride and the K (unroll) dim is strided,
  # so stepping to K-window sId1 must move the GLOBAL read address by
  # sId1*instK*stackK*strideK*bpe bytes.  The unit-stride byte count for that
  # step is exactly offsetK; scaling it by the runtime K stride gives the
  # strided global offset.  This CANNOT be encoded via the DTL offset12
  # immediate (that shifts the LDS m0 write, not the global fetch), so it is
  # folded into soffset instead.  The LDS placement of the window is already
  # carried by the (sId1 * globalSubtileGrid[0]) * stripStride term in m0Offset.
  baseSoffset = regList.ref(0) if len(regList) > 0 and useSgpr else 0
  kWindowSoffset = None
  if isTLU1 and sId1 > 0:
    assert writer is not None, "TLU=1 K-window GR load needs writer for strideK"
    unrollIdx = kernel["ProblemType"]["IndexUnroll"]
    strideK = writer.strideRef(tc, unrollIdx)
    kWindowSoffset = writer.sgprPool.checkOut(1, tag="grKWindowSoffset%s" % tc,
                                              preventOverflow=False)
    if writer.isConstUnitStride(strideK):
      module.add(SMovB32(dst=sgpr(kWindowSoffset), src=hex(offsetK),
                 comment="%s: K-window %u global byte offset (unit stride)" % (tc, sId1)))
    else:
      module.add(SMulI32(dst=sgpr(kWindowSoffset), src0=offsetK, src1=strideK,
                 comment="%s: K-window %u global offset = offsetK*strideK" % (tc, sId1)))
    if baseSoffset != 0:
      module.add(SAddU32(dst=sgpr(kWindowSoffset), src0=sgpr(kWindowSoffset),
                 src1=baseSoffset, comment="%s: + subtile-row M soffset" % tc))
  for i in range(tileInfo.numGRPerSubtile):
    if isTLU1:
      m0Offset = int(i * subtileOffset
                     + (subtileRow + sId1 * tileInfo.globalSubtileGrid[0]) * stripStride)
    else:
      m0Offset = int(tileInfo.ldsLoadOffset(i) + tileInfo.ldsSubtileOffset(sId0, sId1))
    # Bank-conflict swizzle / col_scatter: insert padBytes between load-blocks so
    # each GR load i (one wavesize-chunk block) shifts by i*padBytes.  The LR
    # read applies the same pad. See SubtileTLUSwizzle.
    if padBytes:
      m0Offset += i * padBytes
    voff = tileInfo.sharedVgprGROffset[i] if useSgpr or len(regList) == 0 else regList.indices[i]
    # An SGPR soffset costs the load issue cycles, so where an address VGPR is
    # set aside the subtile-row offset goes into it instead.
    soffsetInVgpr = tileInfo.grAddrVgpr is not None and not isinstance(baseSoffset, int)
    if soffsetInVgpr:
      module.add(VAddU32(dst=vgpr(tileInfo.grAddrVgpr), src0=baseSoffset, src1=vgpr(voff),
                         comment="%s: + subtile-row offset" % tc))
    if isTLU1:
      # LDS m0 already carries the window placement; the K-window global step
      # rides on soffset, so no offset12 immediate is needed here.
      module.add(SAddU32(dst=mgpr(0), src0=sgpr(WriteBaseAddr), src1=m0Offset))
      mubuf = MUBUFModifiers(offen=True, lds=True, **_ntModifiers(kernel, tc))
      soffset = sgpr(kWindowSoffset) if kWindowSoffset is not None else baseSoffset
    else:
      module.add(SAddU32(dst=mgpr(0), src0=sgpr(WriteBaseAddr), src1=(m0Offset - offsetK)))
      mubuf = MUBUFModifiers(offen=True, offset12=offsetK, lds=True, **_ntModifiers(kernel, tc))
      soffset = baseSoffset
    if soffsetInVgpr:
      voff, soffset = tileInfo.grAddrVgpr, 0
    if mt is None:
      loadComment = "grBaseId = %u, i= %u" % (grBaseId, i)
    else:
      mt_s = " MT=n" if int(mt) == 0 else " MT=n+%d" % int(mt)
      loadComment = "%s%s tile=%u K=%u i=%u" % (tc, mt_s, sId0, sId1, i)
    module.add(BufferLoadB128(dst=None, vaddr=vgpr(voff), saddr=sgpr("Srd%s"%tc, 4), soffset=soffset, mubuf=mubuf, comment=loadComment))

  if kWindowSoffset is not None:
    writer.sgprPool.checkIn(kWindowSoffset)

  return module


def emitSubtileBufferLoad(tc, writer, kernel, subtileId):
  tileInfo = writer.states.a.tileInfo if tc == 'A' else writer.states.b.tileInfo
  return emitSingleBufferLoad(tileInfo, kernel, subtileId[0], subtileId[1], writer=writer)

##################################################
# Subroutine to generate GR load code
# Initial idea: maybe store asm in modules in a separate obj?
#
def globalReadDoSubtile(tc, writer, kernel):
  module = Module()

  tileInfo = writer.states.a.tileInfo if tc == 'A' else writer.states.b.tileInfo

  # A K-window split hands each wave every grKWindowSplit'th run of windows, so
  # the loop issues one window per run and the runtime base picks the run.
  winSplit = int(tileInfo.grKWindowSplit)
  for j in range(0, int(tileInfo.localSubtileGrid[1]), winSplit):
    for i in range(tileInfo.localSubtileGrid[0]):
      module.addComment0("Emit load for %s subtile: [%u, %u]"%(tc, i, j))
      module.add(emitSubtileBufferLoad(tc, writer, kernel, [i, j]))

  return module

##################################################
# Subroutine to generate DTL M0 LDS buffer swap
#
def globalReadDTLInitCommonSgpr(writer, kernel):
  module = Module()
  tileInfoA = writer.states.a.tileInfo
  tileInfoB = writer.states.b.tileInfo
  wavesize = kernel["WavefrontSize"]
  aTLU1 = _isGRTLU1(tileInfoA)
  bTLU1 = _isGRTLU1(tileInfoB)
  if aTLU1 and bTLU1:
    return _globalReadDTLInitCommonSgpr_tlu(writer, kernel, module, tileInfoA, tileInfoB)
  if aTLU1 or bTLU1:
    # NN / TT: each tensor's DTL write base comes from its own layout.
    module.addComment0("Mixed TLU: per-operand DTL write base")
    for tc, ti, isTLU1 in (("A", tileInfoA, aTLU1), ("B", tileInfoB, bTLU1)):
      if isTLU1:
        _grDTLInitBase_tlu(writer, kernel, module, tc, ti)
      else:
        _grDTLInitBase_rowMajor(writer, kernel, module, tc, ti)
      _grDTLInitSwap(writer, module, ti, kernel)
    return module
  vgprWaveId = writer.vgprPool.checkOut(1, tag="globalReadDTLInitCommonSgpr_vgprWaveId")
  module.addComment0("Compute shared offsets used by m0 in DTL loads")
  module.add(VLShiftRightB32(dst=vgpr(vgprWaveId), shiftHex=hex(wavesize.bit_length()-1), src=vgpr("Serial"), comment="Wave Id"))
  tmpVgpr = writer.vgprPool.checkOut(2, tag="globalReadDTLInitCommonSgpr_tmpVgpr")
  rowOffsetA = tmpVgpr
  rowOffsetB = tmpVgpr + 1
  _grComputeRowPartition_legacy(module, kernel, writer, tileInfoA, vgprWaveId, rowOffsetA)
  _grComputeRowPartition_legacy(module, kernel, writer, tileInfoB, vgprWaveId, rowOffsetB)
  for ti, rowOff in ((tileInfoA, rowOffsetA), (tileInfoB, rowOffsetB)):
    if ti.fp6Paired:
      # The wave's first chunk (_emitFp6PairedLoads).
      loadBytes = ti.waveSize * ti.loadWidthGR
      module.add(VLShiftLeftB32(dst=vgpr(rowOff), shiftHex=hex(loadBytes.bit_length() - 1), src=vgpr(vgprWaveId),
                                comment="%s: wave * %u" % (ti.tc, loadBytes)))
      continue
    _emitLdsRowBytes(writer, module, rowOff, ti, "Apply wave-specific offset for %s" % ti.tc)
  module.add(SNop(waitState=0, comment="Wait for VGPR to be ready"))
  module.add(VReadfirstlaneB32(dst=sgpr("LocalWriteBaseAddrA"), src=vgpr(rowOffsetA), comment="Store base LDS offset, will be modified"))
  module.add(VReadfirstlaneB32(dst=sgpr("LocalWriteBaseAddrB"), src=vgpr(rowOffsetB), comment="Store base LDS offset, will be modified"))
  for ti in (tileInfoA, tileInfoB):
    _grDTLInitSwap(writer, module, ti, kernel)
  writer.vgprPool.checkIn(vgprWaveId)
  writer.vgprPool.checkIn(tmpVgpr)
  return module


def _globalReadDTLInitCommonSgpr_tlu(writer, kernel, module, tileInfoA, tileInfoB):
  """LocalWriteBaseAddr + Swap for TLU=1 (NT), including multi-wave partition.

  LDS holds the full macro tile (all subtile strips).  Each axis-wave owns
  localSubtileGrid[0] consecutive strips, so its DTL write base is
  axisId * localSub0 * stripStride bytes into the tensor's LDS region.  Single
  axis-wave -> base 0 (+ ldsStartOffset for B).
  """
  module.addComment0("TLU: per-wave DTL write base (M/N strip partition)")
  for tc, ti in (("A", tileInfoA), ("B", tileInfoB)):
    _grDTLInitBase_tlu(writer, kernel, module, tc, ti)
    _grDTLInitSwap(writer, module, ti, kernel)
  return module


def _grDTLInitBase_tlu(writer, kernel, module, tc, ti):
  """LocalWriteBaseAddr for one TLU=1 tensor (multi-wave strip partition)."""
  base = "LocalWriteBaseAddr%s" % tc
  axisWaves = kernel["MIWaveGroup"][0] if tc == 'A' else kernel["MIWaveGroup"][1]
  stripStride = stripStrideBytes(ti)
  localSub0 = int(ti.localSubtileGrid[0])
  wavesPerStrip = int(ti.grWavesPerStrip)
  coopWaves = int(ti.grCoopWaves)
  if wavesPerStrip > 1:
    # Shared strip: the waves sharing one write into it at a contiguous run of
    # DTL load-blocks each (its share of the strip's K rows).  numGRPerSubtile is
    # already the per-wave load count, and one load block occupies
    # wavesize*loadWidth bytes plus the swizzle pad.  Groups owning a later strip
    # add its stride below, matching the free-dim step on the global side.
    blkBytes = grLoadBlockBytes(kernel["WavefrontSize"], ti)
    perWaveBytes = int(ti.numGRPerSubtile * blkBytes)
  else:
    perWaveBytes = int(localSub0 * stripStride)
  winSplit = int(ti.grKWindowSplit)
  # The write base must be keyed the same way as the global offset: by the
  # fetching-wave index for shared strips, by the axis id otherwise.
  if (coopWaves > 1) if wavesPerStrip > 1 else (axisWaves > 1 or coopWaves > 1 or winSplit > 1):
    wv = writer.vgprPool.checkOut(1, tag="_grDTLInit_tlu_wave_%s" % tc)
    if wavesPerStrip > 1:
      _tluCoopWaveId(writer, kernel, module, ti, wv)
    elif not _tluWaveAxisId(writer, kernel, module, tc, wv):
      module.add(VMovB32(dst=vgpr(wv), src=0, comment="%s: single axis-wave" % tc))
    tmpS = writer.sgprPool.checkOut(1, tag="_grDTLInit_tlu_s_%s" % tc, preventOverflow=False)
    module.add(SMovB32(dst=sgpr(tmpS), src=hex(perWaveBytes), comment="%s: LDS wave stride" % tc))
    module.add(VMulLOU32(dst=vgpr(wv), src0=sgpr(tmpS), src1=vgpr(wv),
               comment="%s: wave LDS base = axisId*%d" % (tc, perWaveBytes)))
    writer.sgprPool.checkIn(tmpS)
    if wavesPerStrip > 1:
      st = writer.vgprPool.checkOut(1, tag="_grDTLInit_tlu_strip_%s" % tc)
      if _tluStripIdx(writer, kernel, module, tc, ti, st):
        tmpS2 = writer.sgprPool.checkOut(1, tag="_grDTLInit_tlu_strip_s_%s" % tc,
                                         preventOverflow=False)
        module.add(SMovB32(dst=sgpr(tmpS2), src=hex(int(stripStride)),
                   comment="%s: LDS bytes per strip" % tc))
        module.add(VMulLOU32(dst=vgpr(st), src0=sgpr(tmpS2), src1=vgpr(st),
                   comment="%s: strip * %u" % (tc, int(stripStride))))
        module.add(VAddU32(dst=vgpr(wv), src0=vgpr(wv), src1=vgpr(st),
                   comment="%s: + strip LDS offset" % tc))
        writer.sgprPool.checkIn(tmpS2)
      writer.vgprPool.checkIn(st)
    else:
      _grDTLAddKSlice(writer, kernel, module, tc, ti, wv)
    module.add(SNop(waitState=0, comment="wait for VGPR"))
    module.add(VReadfirstlaneB32(dst=sgpr(base), src=vgpr(wv),
               comment="%s: per-wave DTL write base" % tc))
    writer.vgprPool.checkIn(wv)
  else:
    module.add(SMovB32(dst=sgpr(base), src=0, comment="%s: single axis-wave, base 0" % tc))


def _emitLdsRowBytes(writer, module, rows, ti, comment):
  """rows = LDS byte offset of the load starting at row `rows`, in place.

  Load starts are whole loads apart, so with a load backoff (packed fp6) a
  load that is a tile's second also moves back by the backoff.
  """
  pitch = int(ti.ldsRowBytes)
  backoff = int(ti.ldsLoadBackoff)
  if backoff:
    rowsPerLoad = int(ti.mmaTileShape[0]) // 2
    second = writer.vgprPool.checkOut(1, tag="_emitLdsRowBytes_second")
    module.add(VBfeU32(dst=vgpr(second), src0=vgpr(rows), src1=rowsPerLoad.bit_length() - 1, src2=1,
                       comment="%s: tile's second load" % ti.tc))
  if pitch & (pitch - 1):
    module.add(VMulU32U24(dst=vgpr(rows), src0=pitch, src1=vgpr(rows), comment=comment))
  else:
    module.add(VLShiftLeftB32(dst=vgpr(rows), shiftHex=hex(pitch.bit_length()-1), src=vgpr(rows), comment=comment))
  if backoff:
    module.add(VMulU32U24(dst=vgpr(second), src0=backoff, src1=vgpr(second), comment=""))
    module.add(VSubU32(dst=vgpr(rows), src0=vgpr(rows), src1=vgpr(second), comment="%s: - load backoff" % ti.tc))
    writer.vgprPool.checkIn(second)


def _grDTLInitBase_rowMajor(writer, kernel, module, tc, ti):
  """LocalWriteBaseAddr for one TLU=0 tensor."""
  base = "LocalWriteBaseAddr%s" % tc
  wavesize = kernel["WavefrontSize"]
  vgprWaveId = writer.vgprPool.checkOut(1, tag="_grDTLInit_rm_wave_%s" % tc)
  rowOffset = writer.vgprPool.checkOut(1, tag="_grDTLInit_rm_row_%s" % tc)
  module.add(VLShiftRightB32(dst=vgpr(vgprWaveId), shiftHex=hex(wavesize.bit_length()-1),
             src=vgpr("Serial"), comment="Wave Id"))
  _grComputeRowPartition_legacy(module, kernel, writer, ti, vgprWaveId, rowOffset)
  _emitLdsRowBytes(writer, module, rowOffset, ti, "Apply wave-specific offset for %s" % tc)
  module.add(SNop(waitState=0, comment="Wait for VGPR to be ready"))
  module.add(VReadfirstlaneB32(dst=sgpr(base), src=vgpr(rowOffset),
             comment="Store base LDS offset, will be modified"))
  writer.vgprPool.checkIn(vgprWaveId)
  writer.vgprPool.checkIn(rowOffset)


def _grDTLInitSwap(writer, module, ti, kernel):
  """Fold in the tensor's LDS start offset and, when it is double-buffered,
  build its Swap mask."""
  tc = ti.tc
  base = "LocalWriteBaseAddr%s" % tc
  # Must precede Swap, which is derived from whatever the base holds; the XOR
  # delta is ldsTotalSize regardless, so every group still toggles between the
  # same pair of buffers, just at its own offset within them.
  emitAddLsuSgprOffset(writer, kernel, module, base,
                       ldsGroupStride(writer, tc), "%s LDS write base" % tc)
  startOffset = writer.ldsStartOffsetA if tc == 'A' else writer.ldsStartOffsetB
  if startOffset:
    module.add(SAddU32(dst=sgpr(base), src0=sgpr(base), src1=hex(startOffset),
               comment="%s: + ldsStartOffset" % tc))
  if ti.singleLdsBuffer:
    return
  swap = "Swap%s" % tc
  module.add(SAddU32(dst=sgpr(swap), src0=sgpr(base), src1=writer.ldsTotalSize, comment=""))
  module.add(SXorB32(dst=sgpr(swap), src0=sgpr(base), src1=sgpr(swap), comment=""))

##################################################
# Subroutine to generate DTL M0 LDS buffer swap
#
def globalReadLDSBufferSwap(tc, writer, kernel):
  if tc in ['A', 'B']:
    ti_ = writer.states.a.tileInfo if tc == 'A' else writer.states.b.tileInfo
    if kernel.get("enableTDM%s" % tc, False):
      ldsAddrSgpr = "tdmLdsAddr%s" % tc
      swapSgpr = "tdmLdsSwapMask%s" % tc
      module = Module()
      module.addComment0("TDM: swap %s LDS buffer (XOR with per-tensor swap mask)" % tc)
      module.add(SXorB32(dst=sgpr(ldsAddrSgpr), src0=sgpr(ldsAddrSgpr), src1=sgpr(swapSgpr), comment=""))
      group0 = "tdm%sGroup0" % tc
      module.add(SMovB32(dst=sgpr("%s+1" % group0), src=sgpr(ldsAddrSgpr), comment="sync descriptor LDS addr"))
      return module
    return ti_.emitGRLDSBufferSwap(writer, kernel)
  else:
    ti_ = writer.states.mxsa.tileInfo if tc == 'MXSA' else writer.states.mxsb.tileInfo
    return emitScaleGRLDSSwap(ti_, writer, kernel)



################################################################################
# TDM subtile functions (global offset, descriptor init, StreamK offset)
################################################################################

def tdmGlobalOffsetSubtile(writer, kernel, tP):
  """Per-wave global address for subtile TDM.

  All waves cooperatively load the tile: wave w covers M-rows
  [w*mt/numWaves, (w+1)*mt/numWaves) across the full wave count, rather
  than only this tensor's wave axis. Splitting over every wave avoids the
  duplicate loads the axis-only split issued for waves sharing an axis id.
  The LDS tile end-state (identity map global-row r -> LDS-row r) is
  unchanged; the barrier before local reads (WaitGROp has_sync) makes
  every wave's rows visible to all consumers.
  """
  tc = tP["tensorChar"]
  ti = tP["idx"]
  bpe = tP["bpeGR"]
  tlu = tP["tlu"]
  mt = kernel[f"MacroTile{ti}"]
  wavelen = kernel["WavefrontSize"]
  numWaves = prod(kernel["MIWaveGroup"])
  mod = Module(f"TDM Global Offset Subtile {tc}")

  with writer.allocTmpSgpr(max(3, writer.states.laneSGPRCount)) as tmpSgprRes:
    tmp = tmpSgprRes.idx
    waveOff = tmpSgprRes.idx + 2

    # Load tc[batch] into Address{tc} before tile and strided-batch offsets.
    mod.add(writer._resolveTDMGlobalAddr(
        kernel, tc, f"Address{tc}", tmpSgprRes))

    tileStride = writer.strideRef(tc, ti)
    mod.add(SMulI32(dst=sgpr(tmp), src0=tileStride, src1=int(mt * bpe),
                     comment=f"stride * MT({mt}) * bpe({bpe})"))
    mod.add(SMulI32(dst=sgpr(tmp), src0=sgpr(tmp), src1=sgpr(f"WorkGroup{ti}"),
                     comment="*= wgId"))

    if numWaves > 1:
      mod.add(VReadfirstlaneB32(dst=sgpr(waveOff), src=vgpr("Serial"), comment="first tId"))
      mod.add(SLShiftRightB32(dst=sgpr(waveOff), src=sgpr(waveOff),
                               shiftHex=hex(int(ceil(log2(wavelen)))), comment=f"wId = tId / {wavelen}"))
      tileStrideSep = writer.strideRef(tc, 3) if tlu else writer.strideRef(tc, ti)
      mod.add(SMulI32(dst=sgpr(waveOff), src0=sgpr(waveOff), src1=int(mt // numWaves * bpe),
                       comment=f"waveOff = waveId * {mt // numWaves} * {bpe}"))
      mod.add(SMulI32(dst=sgpr(waveOff), src0=sgpr(waveOff), src1=tileStrideSep,
                       comment="waveOff *= stride"))
      mod.add(SAddU32(dst=sgpr(tmp), src0=sgpr(tmp), src1=sgpr(waveOff), comment="+= waveOff"))

    mod.add(SAddU32(dst=sgpr(f"Address{tc}"), src0=sgpr(f"Address{tc}"), src1=sgpr(tmp),
                     comment=f"+= offset(lo)"))
    mod.add(SAddCU32(dst=sgpr(f"Address{tc}+1"), src0=sgpr(f"Address{tc}+1"), src1=0,
                      comment=f"+= offset(hi)"))

    if kernel["ProblemType"]["Batched"] and kernel["ProblemType"]["StridedBatched"]:
      ia = tP["ia"]
      batchStrideName = f"Stride{tc}{writer.states.indexChars[ia[2]]}"
      batchIdx = sgpr("WorkGroup2")
      if kernel["ProblemType"]["SupportUserArgs"] and tc in ("A", "B"):
        writer.cmpNamedArgTypeEq(
            mod, 3, "ArgType == 3 for General Batched GEMM")
        mod.add(SCSelectB32(
            dst=sgpr(waveOff),
            src0=0,
            src1=batchIdx,
            comment="general batch uses an already-dereferenced matrix base"))
        batchIdx = sgpr(waveOff)
      mod.addModuleAsFlatItems(writer.s_mul_u64_u32(sgpr(tmp), sgpr(tmp+1),
                                                     sgpr(batchStrideName), batchIdx,
                                                     comment="Batch: Stride*WG"))
      mod.add(SLShiftLeftB64(dst=sgpr(tmp, 2), src=sgpr(tmp, 2),
                              shiftHex=int(log2(bpe)), comment="scale by bpe"))
      mod.add(SAddU64(dst=sgpr(f"Address{tc}", 2), src0=sgpr(tmp, 2), src1=sgpr(f"Address{tc}", 2),
                       comment="+= batch"))

  return mod


def initTDMDescriptorSubtile(writer, kernel, tP):
  """Subtile variant of initTDMDescriptor()."""
  from ...Components.TensorDataMover import TensorDataMoverLoad
  comp = TensorDataMoverLoad.find(writer)
  tc = tP['tensorChar']
  ti = tP["idx"]
  tileChar = tP["tileChar"]
  mod = Module(f"Init TDM Descriptor Subtile {tc}")

  def descSgprName(idx):
    maxIdx = 4 if isSubtileIter else 2
    assert idx < maxIdx, f"descSgprName({idx}) out of range (iterate={isSubtileIter})"
    return f"tdm{tc}Group{idx}"

  def strideRefName():
    return f"Stride{tc}{tileChar}"

  def sizeRefName(idx):
    idxChar = INDEX_CHARS[idx]
    return f"Size{idxChar}"

  dtype = kernel["ProblemType"][f"DataType{tc}"]
  mt = kernel[f"MacroTile{ti}"]
  du = kernel["DepthU"]
  bpe = tP["bpeGR"]
  isSubtileIter = _isSubtileIterateMode(kernel, tc)

  numWaves = prod(kernel["MIWaveGroup"])
  wavelen = kernel["WavefrontSize"]

  # Use subtile LDS offsets from writer state (not kernel["LdsOffset{tc}"])
  ldsOffsetMap = {
    'A': writer.ldsStartOffsetA,
    'B': writer.ldsStartOffsetB,
  }
  ldsConstOffset = ldsOffsetMap.get(tc, 0)

  sizeTile0, sizeTile1 = du, mt
  # TDM D# Group1 pad fields
  #   padAmountBytes   -> pad_amount   [31:25], bytes inserted per pad event
  #   padIntervalBytes -> pad_interval [24:22], bytes written between pads
  # Sourced from TileInfo.ldsRowPadBytes so GR and LR
  # see the same value.
  tileInfoForTc = writer.states.a.tileInfo if tc == 'A' else writer.states.b.tileInfo
  padAmountBytes = int(tileInfoForTc.ldsRowPadBytes)
  padIntervalBytes = int(du * bpe) if padAmountBytes else 0

  mod.add(comp.initOperands(descSgprName(0), descSgprName(1), None, None))
  mod.add(comp.setDataType(dtype, descSgprName(1)))
  mod.add(comp.setGlobalAddr(descSgprName(0), f"Address{tc}"))
  # OR the per-tensor broadcast mask into the descriptor for TDM multicast.
  # Subtile loads both A and B on every wave, so it uses split masks
  # (MulticastMask{tc}), not the non-subtile single parity mask.
  from ...Components.ClusterLoad import ClusterLoadTDM
  clusterComp = ClusterLoadTDM.find(writer)
  if clusterComp:
    mod.add(clusterComp.applyToDescriptor(writer, kernel, descSgprName(1), tc, subtile=True))

  with writer.allocTmpSgpr(1) as tmpSgprRes:
    waveOffsetSgprIdx = tmpSgprRes.idx
    mod.add(VReadfirstlaneB32(sgpr(waveOffsetSgprIdx), vgpr("Serial"), "first tId"))
    mod.add(SLShiftRightB32(sgpr(waveOffsetSgprIdx), ceil(log2(wavelen)), sgpr(waveOffsetSgprIdx), "wId=fTid // wavelen"))
    # Each wave writes its mt/numWaves rows to a distinct LDS region,
    # matching the cooperative full-wave global split in
    # tdmGlobalOffsetSubtile. The union over all waves covers the whole
    # mt-row tile (identity map global-row r -> LDS-row r).
    if padIntervalBytes != 0 and padAmountBytes != 0:
      tileBytes = round(mt // numWaves * du * bpe)
      padBytes = tileBytes // padIntervalBytes * padAmountBytes
      mod.add(SMulI32(sgpr(waveOffsetSgprIdx), sgpr(waveOffsetSgprIdx), tileBytes + padBytes,
              f"woffset = wId * ({tileBytes}+{padBytes})"))
    else:
      mod.add(SMulI32(sgpr(waveOffsetSgprIdx), sgpr(waveOffsetSgprIdx), round(mt // numWaves * du * bpe),
              "woffset = wId * (mt // numWaves * du * bpe)"))
    mod.add(SAddU32(sgpr(waveOffsetSgprIdx), sgpr(waveOffsetSgprIdx), ldsConstOffset,
            f"ldsOffset = woffset + {ldsConstOffset} (subtile LDS offset for {tc})"))
    mod.add(comp.setLdsAddr(descSgprName(0), sgpr(waveOffsetSgprIdx)))
    # Save LDS offset to tracking SGPR for runtime double-buffer swap
    ldsTrackSgpr = f"tdmLdsAddr{tc}"
    mod.add(SMovB32(dst=sgpr(ldsTrackSgpr), src=sgpr(waveOffsetSgprIdx), comment=f"init {ldsTrackSgpr} for buffer tracking"))
    # Compute swap mask: swapMask = addr XOR (addr + ldsTotalSize)
    # Used by globalReadLDSBufferSwap to toggle between buffer 0 and buffer 1.
    swapMaskSgpr = f"tdmLdsSwapMask{tc}"
    ldsTotalSize = writer.ldsTotalSize
    mod.add(SAddU32(dst=sgpr(swapMaskSgpr), src0=sgpr(waveOffsetSgprIdx), src1=ldsTotalSize, comment=f"addr + ldsTotalSize({ldsTotalSize})"))
    mod.add(SXorB32(dst=sgpr(swapMaskSgpr), src0=sgpr(waveOffsetSgprIdx), src1=sgpr(swapMaskSgpr), comment=f"swapMask = addr XOR (addr + ldsTotalSize)"))
  sizeShifter = 1 if dtype.isFloat4() else 0
  sizeShifterDim = sizeShifter

  mod.add(comp.setIterationEnabled(descSgprName(1), False))
  if isSubtileIter:
    mod.add(comp.setPadding(descSgprName(1), 0, 0))
  else:
    mod.add(comp.setPadding(descSgprName(1), padIntervalBytes, padAmountBytes))
  mod.add(comp.setTensorDim0(descSgprName(1), sizeRefName(3), writer, sizeShifterDim))
  mod.add(comp.setTensorDim1(descSgprName(1), sizeRefName(ti), writer))

  sizeShifterTile = sizeShifter
  mod.add(comp.setTensorTile0(descSgprName(1), sizeTile0, writer, sizeShifterTile))

  if isSubtileIter:
    # Iterate mode: one row per iteration.
    mod.add(comp.setTensorTile1(descSgprName(1), 1, writer))
  else:
    # Clamp each wave's Tile1 (free-dim-1) load extent to the valid remainder.
    # tdmGlobalOffsetSubtile bases wave w at row w*(mt//numWaves), but the
    # descriptor Dim1 does not bound the walk, so an edge tile (free dim < mt)
    # reads past the tensor. setTensorTile1 takes a compile-time int, so write its
    # field (+4[15:0]) with a runtime clamp. No-op when the tile fits.
    perWaveRows = sizeTile1 // numWaves
    if numWaves > 1:
      with writer.allocTmpSgpr(2) as tileClampRes:
        validRows = tileClampRes.idx
        waveRowStart = tileClampRes.idx + 1
        mod.add(VReadfirstlaneB32(sgpr(waveRowStart), vgpr("Serial"), "first tId"))
        mod.add(SLShiftRightB32(sgpr(waveRowStart), ceil(log2(wavelen)), sgpr(waveRowStart),
                "wId = fTid // wavelen"))
        mod.add(SMulI32(sgpr(waveRowStart), sgpr(waveRowStart), perWaveRows,
                f"waveGlobalRowStart = wId * {perWaveRows}"))
        mod.add(SSubI32(dst=sgpr(validRows), src0=sgpr(sizeRefName(ti)), src1=sgpr(waveRowStart),
                comment="Size_free - waveGlobalRowStart"))
        mod.add(SMaxI32(dst=sgpr(validRows), src0=sgpr(validRows), src1=0,
                comment="saturate negative remainder to 0"))
        mod.add(SMinU32(dst=sgpr(validRows), src0=sgpr(validRows), src1=perWaveRows,
                comment=f"clamp to per-wave rows ({perWaveRows})"))
        mod.add(SAndB32(sgpr(f"{descSgprName(1)}+4"), sgpr(f"{descSgprName(1)}+4"),
                hex(0xFFFF0000), "clear tile1 field"))
        mod.add(SOrB32(sgpr(f"{descSgprName(1)}+4"), sgpr(f"{descSgprName(1)}+4"),
                sgpr(validRows), "set tile1 = clamped validRows"))
    else:
      mod.add(comp.setTensorTile1(descSgprName(1), perWaveRows, writer))
  mod.add(comp.setTensorStride0(descSgprName(1), strideRefName(), sizeShifterTile))

  if isSubtileIter:
    dss = comp.dataSizeShift(dtype)
    lds_inc = (padIntervalBytes + padAmountBytes) >> dss
    iter_count = sizeTile1 // numWaves
    mod.add(comp.setIterationEnabled(descSgprName(1), True))
    with writer.allocTmpSgpr(2) as tmp:
      sIter, sGInc = tmp.idx, tmp.idx + 1
      mod.add(SMovB32(sgpr(sGInc), sgpr(strideRefName()), "global_inc = stride"))
      if dtype.isFloat4():
        mod.add(SLShiftRightB32(sgpr(sGInc), 1, sgpr(sGInc),
                                "fp4 sub-byte: global_inc bytes = elements / 2"))
      mod.add(comp.setIterationIncrements(descSgprName(2), lds_inc, sGInc))
      mod.add(SMovB32(sgpr(sIter), hex(iter_count - 1), f"iter_count={iter_count}-1"))
      mod.add(comp.setIterations(descSgprName(2), sIter))

  return mod


def tdmApplyTileKOffsetSubtile(writer, kernel, tP):
  """Apply the StreamK K-offset to the subtile TDM descriptor.

  StreamK=3 DP-partial work items have a nonzero StreamKLocalStart and must read
  their own K-slice. Advance Address{tc} by StreamKLocalStart unroll iterations
  (inc = ti.loopDepthUBytes, matching _emitGRPtrUpdate_TLU0's per-iteration advance)
  and re-sync the descriptor. No-op when StreamKLocalStart == 0.
  """
  tc = tP["tensorChar"]
  ti = writer.states.a.tileInfo if tc == 'A' else writer.states.b.tileInfo
  inc = int(ti.loopDepthUBytes)  # per-unroll TDM advance; same source as _emitGRPtrUpdate_TLU0
  group0 = f"tdm{tc}Group0"
  mod = Module(f"TDM StreamK K-offset subtile {tc}")
  # DP-only: StreamKLocalStart == 0, so the K-start offset is 0 and this is a
  # no-op. StreamKLocalStart is not allocated in DP-only mode.
  if isPersistentDataParallel(kernel):
    return mod
  with writer.allocTmpSgpr(2, alignment=2, tag="tdmSkOffset") as tmpSgprRes:
    o = tmpSgprRes.idx
    mod.add(SMulI32(dst=sgpr(o), src0=sgpr("StreamKLocalStart"), src1=inc,
                    comment=f"SK K-start * depthU*bpe ({inc})"))
    mod.add(SMovB32(dst=sgpr(o + 1), src=0, comment="SK K-start offset hi = 0"))
    mod.add(SAddU32(dst=sgpr(f"Address{tc}+0"), src0=sgpr(f"Address{tc}+0"), src1=sgpr(o),
                    comment="Address += SK K-start offset (lo)"))
    mod.add(SAddCU32(dst=sgpr(f"Address{tc}+1"), src0=sgpr(f"Address{tc}+1"), src1=sgpr(o + 1),
                     comment="Address += SK K-start offset (hi, carry)"))
  mod.add(SMovB64(dst=sgpr(f"{group0}+2", 2), src=sgpr(f"Address{tc}", 2),
                  comment="sync descriptor global addr"))
  mod.add(SOrB32(dst=sgpr(f"{group0}+3"), src0=sgpr(f"{group0}+3"), src1=hex(2 << 30),
                 comment="restore descriptor type field"))
  return mod

##################################################
# Subroutine to update ptrs
#
def globalReadPtrUpdates(tc, writer, kernel, holdOnLastIter=False, tightenLimit=False):
  ti_ = writer.states.a.tileInfo if tc == 'A' else writer.states.b.tileInfo
  return ti_.emitGRPtrUpdate(writer, kernel, holdOnLastIter, tightenLimit)


def _grDTLAddKSlice(writer, kernel, module, tc, ti, dstVgpr):
  """Add this wave's K-slice LDS byte offset within its strip column to dstVgpr.

  Mirrors the K term _tluKSliceGlobalOffset adds to the global address, so the
  DTL write lands where the read expects it.
  """
  kSplit, winSplit, _, _ = _tluKWaveSlots(ti)
  if kSplit <= 1 and winSplit <= 1:
    return
  blkBytes = grLoadBlockBytes(kernel["WavefrontSize"], ti)
  sliceBytes = int(ti.numGRPerSubtile * blkBytes)
  # A K window sits one whole strip column of the macro tile further into LDS
  # (the same term emitSingleBufferLoad applies statically for sId1 > 0).
  runBytes = int(int(ti.globalSubtileGrid[0]) * stripStrideBytes(ti))
  o = writer.vgprPool.checkOut(1, tag="_grDTLKSlice_%s" % tc)
  other = writer.vgprPool.checkOut(1, tag="_grDTLKSliceOther_%s" % tc)
  _tluOtherAxisId(writer, kernel, module, tc, other)
  _tluKSliceTerms(writer, kernel, module, ti, other, o, sliceBytes, runBytes, "_grDTLKSlice")
  writer.vgprPool.checkIn(other)
  module.add(VAddU32(dst=vgpr(dstVgpr), src0=vgpr(dstVgpr), src1=vgpr(o),
             comment="%s: + K slice within the strip column" % tc))
  writer.vgprPool.checkIn(o)
