# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import math
from abc import ABC, abstractmethod
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from functools import singledispatch
from typing import Dict, List, NamedTuple, Optional, Tuple, Type
from .LogicalScheduler import (
      LogicalScheduler, SchedulerConfig as MFMASchedulerConfig,
      ReadGranularity, CachelineReadGranularity, GRPlacementStrategy, HalfDisjointPlanRefused)

from ...Common import printWarning, roundUp, print2, DebugConfig, DataDirection, \
  INDEX_CHARS, IsaVersion, ceilDivide, plsinBlockSchedTile, isMxf4SubtilePath
from ...Common.MxScaleLayout import splatFirst
from ...Common.Utilities import SWIZZLE_BLOCK_ROWS, SWIZZLE_FP6_BLOCK_BYTES


from rocisa.code import Module, TextBlock, StructuredModule, KernelBody, Label
from rocisa.label import LabelManager

from rocisa.container import MUBUFModifiers, vgpr, sgpr, accvgpr, mgpr
from rocisa.enum import InstType, SelectBit, CacheScope
from rocisa.instruction import MFMAInstruction

import math
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Dict, List, NamedTuple, Optional, Tuple, Type
from contextlib import contextmanager, ExitStack
from rocisa import rocIsa, countInstruction, countGlobalRead, \
  countLocalRead, countLocalWrite, countDSStoreB256, getMFMAs
from rocisa.asmpass import rocIsaPass, rocIsaPassOption
from rocisa.code import KernelBody, Label, Module, StructuredModule, TextBlock
from rocisa.container import (
  DPPModifiers, DSModifiers, EXEC, HWRegContainer, MUBUFModifiers,
  RegisterContainer, VCC, VOP3PModifiers,
  accvgpr, mgpr, replaceHolder, sgpr, vgpr,
)
from rocisa.enum import CacheScope, DataTypeEnum, InstType, RegisterType, SelectBit
from rocisa.instruction import (
  BufferLoadB128, BufferLoadB32, BufferLoadB64,
  BufferLoadD16B16, BufferLoadD16U8,
  DSLoad2B32, DSLoad2B64, DSLoadB128, DSLoadB32, DSLoadB64,
  DSLoadB64TrB16, DSLoadInstruction, DSLoadU16, DSLoadU8,
  DSStore2B32, DSStore2B64, DSStoreB128, DSStoreB16, DSStoreB256,
  DSStoreB32, DSStoreB64, DSStoreB8, DSStoreInstruction,
  FlatLoadB128, FlatLoadB32, FlatLoadB64,
  FlatStoreB128, FlatStoreB32, FlatStoreB64,
  Instruction, MacroInstruction,
  MFMAInstruction, MXMFMAInstruction, SMFMAInstruction,
  SAddCU32, SAddU32, SBarrier, SBranch,
  SBitcmp1B32,
  SCBranchSCC0, SCBranchSCC1, SCBranchVCCNZ,
  SCmpEQU32, SCmpLeU32, SCSelectB32, SLShiftLeftB32, SLongBranchPositive,
  SMovB32, SMovB64, SMulI32, SNop,
  SSetPrior, SSetRegIMM32B32, SSubBU32, SSubU32, SWaitAlu, SWaitCnt, SXorB32,
  VAccvgprWrite, VAddCCOU32, VAddCOU32, VAddU32, VAndB32,
  VCmpXEqU32, VCndMaskB32, VFmaMixF32, VMadMixF32,
  VLShiftLeftB32, VLShiftRightB32, VMovB32, VMovB64,
  VMulLOU32, VPermlane16SwapB32, VReadfirstlaneB32, VSubU32, VXorB32,
)
from rocisa.label import LabelManager
from rocisa.register import RegisterPool

from .SubtileFp6Pipeline import usesKRing, usesCachelineImages
from .SubtileFp6Cachelines import CACHELINE_BYTES, OPERAND_READS, cachelineKRange
from .SubtileGeometry import (
  RegList,
  LoadShape,
  MMALayout,
  MMAScaleLayout,
  MFMA_16x16_1B_4K_4V,
  MFMA_16x16_1B_4K_8V,
  MFMA_16x16_1B_4K_6V,
  MFMA_16x16_1B_4N_4V,
  MFMA_SCALE_16x16_1B_MX32_8V,
  TileGeometry,
  ABInputGeometry,
  ABGRGeometry,
  ABLRGeometry,
  GRTag_1x1, GRTag_1x2, GRTag_2x2, GRTag_TLU1,
  LRTag_1x1, LRTag_1x2, LRTag_TLU1,
  GRCoopSpread, planGRCoopSpread,
  ABTilePair,
  CDTileGeometry,
  MXScaleInputGeometry,
  MXScaleGRGeometry,
  MXScaleLRGeometry,
  MXScaleTilePair,
)

################################################################################
# Concrete tile classes and pre-defined config instances
#
# Config objects (frozen): ABGRGeometry / ABLRGeometry instances, each with a
#   tag field (GRTag_1x2 | GRTag_TLU1 / LRTag_1x2 | LRTag_TLU1) imported from
#   SubtileGeometry. The tag selects the emit implementation via singledispatch.
#
# Runtime tile classes (mutable): ABGRTile, ABLRTile — hold any frozen
#   ABGRGeometry / ABLRGeometry config + mutable register state + emit logic.
#   Created by TileInfo.__init__; emit dispatch is via self.config.tag.
#
# Pre-defined pair instances (e.g. AB_B16): ABTilePair of frozen configs.
#   The code generator passes these to TileInfo, which creates the mutable
#   tile instances automatically.
################################################################################

from .SubtileGREmit import (
    _emitGlobalReadOffset, _emitGlobalRead, _emitLocalWrite,
    _allocGROffsetRegisters, _deallocGROffsetRegisters,
    _emitDTLInit, _emitGRLDSBufferSwap, _emitGRPtrUpdate,
    emitLsuGroupKOffset, graInitPointer, graTileAssignment,
    emitSingleBufferLoad, emitSubtileBufferLoad, globalReadDoSubtile,
    globalReadDTLInitCommonSgpr, globalReadLDSBufferSwap, globalReadPtrUpdates,
    tdmGlobalOffsetSubtile, initTDMDescriptorSubtile, tdmApplyTileKOffsetSubtile,
)
from .SubtileLsu import emitLsuTailSrdClamp
from .SubtileLREmit import (
    _emitLocalReadOffset, _emitLocalRead,
    _allocLROffsetRegisters, _deallocLROffsetRegisters,
    _emitLRDTLInit, _emitLRLDSBufferSwap,
    lraTileAssignment, localReadDoSubtile, localReadDTLInitCommonSwapVgpr,
    localReadLDSBufferSwap, localReadResetOffsetsSubtile,
    emitSingleDsRead, emitSubtileDsRead, setExecMask,
)
from .SubtileScaleEmit import (
    emitScaleGRLoad, emitScaleLRLoad, OddScaleResourceError, OddScaleSchemeError,
    emitScaleGRPtrUpdate, emitScaleGRLDSSwap, emitScaleLRLDSSwap,
    graTileAssignmentScaleSwizzled, lraTileAssignmentScaleSwizzled,
    globalReadDoScaleSubtile, localReadDoScaleSubtile,
    globalReadScalePtrUpdates, globalReadScaleSwizzledDTLInitCommonSgpr,
    emitSubtileScaleDsRead, scaleLocalReadTiles,
    SCALE_SUBTILES_PER_GROUP,
)

class ABGRTile:
  """Mutable GR tile for A/B global reads.

  Holds any frozen ABGRGeometry config. Shape-dependent parameters are
  computed once in __init__ from the config; emit methods read those
  parameters directly with no isinstance branching.

  Migration path: as offset formulas are auto-computed from config fields,
  the isinstance block in __init__ collapses into direct field reads and
  eventually disappears.
  """

  def __init__(self, config: ABGRGeometry):
    self.config = config
    self.sharedVgprGROffset: List[int] = []

    # Shape descriptor — computed once, read by emit methods generically.
    # contiguousDim:      dimension that is stride-1 in memory ('K' or 'M').
    # contiguousElements: elements per load in the contiguous dimension.
    # Memory stride is supplied by LDA/LDB kernel parameters, not stored here.
    if isinstance(config.tag, GRTag_TLU1):
      self.contiguousDim      = 'M'
      self.contiguousElements = config.loadShape.m
    else:  # row-major (GRTag_1x2 and future row-major shapes)
      self.contiguousDim      = 'K'
      self.contiguousElements = config.loadShape.k

  @property
  def subtileShape(self) -> Tuple[int, int]:
    return self.config.subtileShape

  @property
  def subtileCount(self) -> int:
    return self.config.subtileCount

  @property
  def subtileStride(self) -> int:
    return self.config.subtileStride

  def localGRGranularity(self, numWaves: int) -> Tuple[int, int]:
    return self.config.localGRGranularity(numWaves)


  @property
  def loadShape(self):
    return self.config.loadShape

  # --- Register allocation ---

  def allocOffsetRegisters(self, ti, writer, kernel):
    return _allocGROffsetRegisters(self.config.tag, self, ti, writer, kernel)

  def deallocOffsetRegisters(self, ti, writer, kernel):
    return _deallocGROffsetRegisters(self.config.tag, self, ti, writer, kernel)

  # --- Emit ---

  def emitGlobalReadOffset(self, ti, writer, kernel):
    return _emitGlobalReadOffset(self.config.tag, self, ti, writer, kernel)

  def emitGlobalRead(self, ti, writer, kernel):
    return _emitGlobalRead(self.config.tag, self, ti, writer, kernel)

  def emitLocalWrite(self, ti, writer, kernel):
    return _emitLocalWrite(self.config.tag, self, ti, writer, kernel)

  def emitDTLInit(self, ti, writer, kernel):
    return _emitDTLInit(self.config.tag, self, ti, writer, kernel)

  def emitLDSBufferSwap(self, ti, writer, kernel):
    return _emitGRLDSBufferSwap(self.config.tag, self, ti, writer, kernel)

  def emitPtrUpdate(self, ti, writer, kernel, holdOnLastIter=False, tightenLimit=False):
    return _emitGRPtrUpdate(self.config.tag, self, ti, writer, kernel, holdOnLastIter,
                            tightenLimit)


class ABLRTile:
  """Mutable LR tile for A/B local reads.

  Holds any frozen ABLRGeometry config. Shape-dependent parameters are
  computed once in __init__ from the config; emit methods read those
  parameters directly with no isinstance branching.
  """

  def __init__(self, config: ABLRGeometry):
    self.config = config
    self.sharedVgprLROffset: List[int] = []
    self.sharedVgprLROffsetSwap: List[int] = []
    self.localSubtiles: List = []

    # Shape descriptor — same convention as ABGRTile.
    if isinstance(config.tag, LRTag_TLU1):
      self.contiguousDim      = 'M'
      self.contiguousElements = config.loadShape.m
    else:  # row-major
      self.contiguousDim      = 'K'
      self.contiguousElements = config.loadShape.k

  @property
  def subtileShape(self) -> Tuple[int, int]:
    return self.config.subtileShape

  @property
  def loadShape(self):
    return self.config.loadShape

  # --- Register allocation ---

  def allocOffsetRegisters(self, ti, writer, kernel):
    return _allocLROffsetRegisters(self.config.tag, self, ti, writer, kernel)

  def deallocOffsetRegisters(self, ti, writer, kernel):
    return _deallocLROffsetRegisters(self.config.tag, self, ti, writer, kernel)

  # --- Emit ---

  def emitLocalReadOffset(self, ti, writer, kernel):
    return _emitLocalReadOffset(self.config.tag, self, ti, writer, kernel)

  def emitLocalRead(self, ti, writer, kernel):
    return _emitLocalRead(self.config.tag, self, ti, writer, kernel)

  def emitDTLInit(self, ti, writer, kernel):
    return _emitLRDTLInit(self.config.tag, self, ti, writer, kernel)

  def emitLDSBufferSwap(self, ti, writer, kernel):
    return _emitLRLDSBufferSwap(self.config.tag, self, ti, writer, kernel)



# MX scale tile and C/D tile (still frozen — no register state yet)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CDTile_1x1(CDTileGeometry):
  """C/D tile with subtileShape (1, 1) — 1 MMA tile in both M and N."""
  subtileShape: Tuple[int, int] = (1, 1)

  def emitStoreD(self, ti: 'TileInfo', writer, kernel): pass
  def emitLoadC(self, ti: 'TileInfo', writer, kernel): pass


# ---------------------------------------------------------------------------
# Pre-defined instances (frozen config pairs)
# TODO: rename configs to make the geometry explicit (subtileShape, subtileCount
#       derivation policy, TLU) — e.g. AB_B16_1x2_bcN, AB_B16_2x2_bc1
# ---------------------------------------------------------------------------

_B16 = dict(mmaLayout=MFMA_16x16_1B_4K_4V, instK=32,  bpe=2,   supportedTypes=('bf16', 'fp16'))
_B4  = dict(mmaLayout=MFMA_16x16_1B_4K_4V, instK=128, bpe=0.5, supportedTypes=('fp4',))
_B8  = dict(mmaLayout=MFMA_16x16_1B_4K_8V, instK=128, bpe=1,   supportedTypes=('fp8', 'bf8'))
# fp6: 0.75 B/elem in global memory, fp8 footprint in LDS (see globalBpe).
_B6  = dict(mmaLayout=MFMA_16x16_1B_4K_6V, instK=128, bpe=1, globalBpe=0.75, supportedTypes=('fp6', 'bf6'))

# Row-major A/B: GR and LR both contiguous along K
AB_B16 = ABTilePair(
    gr=ABGRGeometry(tag=GRTag_1x2(), **_B16, subtileShape=(1, 2), loadShape=LoadShape(m=1, k=8)),   # 128-bit GR: 8 bf16 along K
    lr=ABLRGeometry(tag=LRTag_1x2(), **_B16, subtileShape=(1, 2), loadShape=LoadShape(m=1, k=8)), # 128-bit LR: 8 bf16 along K
)

# Wave32 bf16: 8 VGPRs per operand (WMMA V3 gfx1250)
_B16_W32 = dict(mmaLayout=MMALayout(instM=16, blocks=1, vgprs=8, waveSize=32), instK=32, bpe=2, supportedTypes=('bf16', 'fp16'))
AB_B16_W32 = ABTilePair(
    gr=ABGRGeometry(tag=GRTag_1x2(), **_B16_W32, subtileShape=(1, 2), loadShape=LoadShape(m=1, k=8)),
    lr=ABLRGeometry(tag=LRTag_1x2(), **_B16_W32, subtileShape=(1, 2), loadShape=LoadShape(m=1, k=8)),
)

AB_B4 = ABTilePair(
    gr=ABGRGeometry(tag=GRTag_1x2(), **_B4, subtileShape=(1, 2), loadShape=LoadShape(m=1, k=32)),   # 128-bit GR: 32 fp4 along K
    lr=ABLRGeometry(tag=LRTag_1x2(), **_B4, subtileShape=(1, 2), loadShape=LoadShape(m=1, k=32)), # 128-bit LR: 32 fp4 along K
)
AB_B8 = ABTilePair(
    gr=ABGRGeometry(tag=GRTag_1x1(), **_B8, subtileShape=(1, 1), loadShape=LoadShape(m=1, k=16)),  # 128-bit GR: 16 fp8 along K
    lr=ABLRGeometry(tag=LRTag_1x1(), **_B8, subtileShape=(1, 1), loadShape=LoadShape(m=1, k=16)), # 128-bit LR: 16 fp8 along K
)
AB_B6 = ABTilePair(
    gr=ABGRGeometry(tag=GRTag_1x1(), **_B6, subtileShape=(1, 1), loadShape=LoadShape(m=1, k=16)),  # 96-bit GR: 16 fp6 along K into a 16 B LDS slot
    lr=ABLRGeometry(tag=LRTag_1x1(), **_B6, subtileShape=(1, 1), loadShape=LoadShape(m=1, k=16)),
)

AB_B4_2x2 = ABTilePair(
    gr=ABGRGeometry(tag=GRTag_2x2(), **_B4, subtileShape=(2, 2), subtileCount=1, subtileStride=0, loadShape=LoadShape(m=1, k=32)),
    lr=ABLRGeometry(tag=LRTag_1x2(), **_B4, subtileShape=(2, 2), loadShape=LoadShape(m=1, k=32)),
)
AB_B16_2x2 = ABTilePair(
    gr=ABGRGeometry(tag=GRTag_2x2(), **_B16, subtileShape=(2, 2), subtileCount=1, subtileStride=0, loadShape=LoadShape(m=1, k=8)),
    lr=ABLRGeometry(tag=LRTag_1x2(), **_B16, subtileShape=(2, 2), loadShape=LoadShape(m=1, k=8)),
)

# Column-major A/B (TLU=1): GR and LR contiguous along M
AB_B16_TLU1 = ABTilePair(
    gr=ABGRGeometry(tag=GRTag_TLU1(), **_B16, tlu=True, subtileShape=(8, 1), subtileCount=1, subtileStride=0, loadShape=LoadShape(m=8, k=1)),   # 128-bit GR: 8 bf16 along M
    lr=ABLRGeometry(tag=LRTag_TLU1(), **_B16, tlu=True, subtileShape=(8, 1), loadShape=LoadShape(m=8, k=1)),                              # 128-bit LR: 8 bf16 along M
)
AB_B16_TLU1_16x1 = ABTilePair(
    gr=ABGRGeometry(tag=GRTag_TLU1(), **_B16, tlu=True, subtileShape=(16, 1), subtileCount=1, subtileStride=0, loadShape=LoadShape(m=16, k=1), loadWidth=32), # 256-bit GR: 16 bf16 along M
    lr=ABLRGeometry(tag=LRTag_TLU1(), **_B16, tlu=True, subtileShape=(16, 1), loadShape=LoadShape(m=16, k=1), loadWidth=32),                            # 256-bit LR: 16 bf16 along M
)

# Column-major FP4 (TLU=1, NT): the MFMA-K layout is recovered on the LDS read
# via ds_read_b64_tr_b4.  A stack of N packs N MFMA-M tiles into one contiguous
# strip (N * 16 fp4 = N * 8 bytes) at the same b128 load width, so N also fixes
# the GR load count per strip.  Everything else is identical across stacks, so
# the geometries are built rather than written out.
AB_B4_TLU1_STACKS = (2, 4, 8, 16)
_AB_B4_TLU1_UNSUFFIXED_STACK = 2


def abB4Tlu1Name(stack: int) -> str:
  """AB_GEOMETRY_MAP key for the fp4 TLU=1 geometry with this stack height."""
  if stack == _AB_B4_TLU1_UNSUFFIXED_STACK:
    return "AB_B4_TLU1"
  return "AB_B4_TLU1_%ux1" % stack


def _abB4Tlu1(stack: int) -> ABTilePair:
  shape = (stack, 1)
  return ABTilePair(
      gr=ABGRGeometry(tag=GRTag_TLU1(), **_B4, tlu=True, subtileShape=shape, subtileCount=1, subtileStride=0, loadShape=LoadShape(m=32, k=1)),
      lr=ABLRGeometry(tag=LRTag_TLU1(), **_B4, tlu=True, subtileShape=shape, loadShape=LoadShape(m=32, k=1)),
  )


# MX scale factor inputs (one scale per mxBlock data elements)
_MXS_B4 = dict(scaleLayout=MFMA_SCALE_16x16_1B_MX32_8V, instK=128, bpe=1, supportedTypes=('fp4',))
_MXS_B8 = dict(scaleLayout=MFMA_SCALE_16x16_1B_MX32_8V, instK=128, bpe=1, supportedTypes=('fp8', 'bf8'))

# GR: subtileShape=None -> derived from kernel as (mt_mma, du_scale) to span entire macro tile
# LR: subtileShape=(2,2) -> 2 scale MMA tiles in M x 2 in K per local read
MXSA_B4 = MXScaleTilePair(gr=MXScaleGRGeometry(**_MXS_B4, loadWidth=16), lr=MXScaleLRGeometry(**_MXS_B4, loadWidth=4))
MXSB_B4 = MXScaleTilePair(gr=MXScaleGRGeometry(**_MXS_B4, loadWidth=16), lr=MXScaleLRGeometry(**_MXS_B4, loadWidth=4))
MXSA_B8 = MXScaleTilePair(gr=MXScaleGRGeometry(**_MXS_B8, loadWidth=16), lr=MXScaleLRGeometry(**_MXS_B8, loadWidth=4))
MXSB_B8 = MXScaleTilePair(gr=MXScaleGRGeometry(**_MXS_B8, loadWidth=16), lr=MXScaleLRGeometry(**_MXS_B8, loadWidth=4))

# C/D output: 128-bit store = 4 f32 elements along N
CD_F32 = CDTile_1x1(mmaLayout=MFMA_16x16_1B_4N_4V, bpe=4, supportedTypes=('f32',), storeShape=LoadShape(m=1, k=4))
# Wave32 f32 output: 8 VGPRs per lane (WMMA V3 gfx1250)
CD_F32_W32 = CDTile_1x1(mmaLayout=MMALayout(instM=16, blocks=1, vgprs=8, waveSize=32), bpe=4, supportedTypes=('f32',), storeShape=LoadShape(m=1, k=8))

def selectMXScaleGeometry(kernel: dict, tc: str) -> MXScaleTilePair:
  """Return the MXScaleTilePair for scale tensor tc ('MXSA' or 'MXSB')."""
  data_tc = 'A' if tc == 'MXSA' else 'B'
  dtype = kernel["ProblemType"][f"DataType{data_tc}"]
  if dtype.is6bitFloat() or dtype.isFloat4():
    return MXSA_B4 if tc == 'MXSA' else MXSB_B4
  if dtype.is8bitFloat():
    return MXSA_B8 if tc == 'MXSA' else MXSB_B8
  raise NotImplementedError(f"selectMXScaleGeometry: unsupported dtype {dtype} for tc={tc}")


AB_GEOMETRY_MAP = {
  "AB_B16":      AB_B16,
  "AB_B16_2x2":  AB_B16_2x2,
  "AB_B4":       AB_B4,
  "AB_B4_2x2":   AB_B4_2x2,
  "AB_B8":       AB_B8,
  "AB_B6":       AB_B6,
  "AB_B16_TLU1": AB_B16_TLU1,
  "AB_B16_TLU1_16x1": AB_B16_TLU1_16x1,
  "AB_B16_W32":  AB_B16_W32,
  **{abB4Tlu1Name(stack): _abB4Tlu1(stack) for stack in AB_B4_TLU1_STACKS},
}


def selectABGeometry(kernel: dict, tc: str) -> ABTilePair:
  """Return the ABTilePair selected by Solution.py for tc ('A' or 'B')."""
  key = kernel[f"_ABTilePair{tc}"]
  return AB_GEOMETRY_MAP[key]


def selectDGeometry(kernel: dict) -> CDTileGeometry:
  """Return the CDTileGeometry for the D (output/accumulator) tile."""
  if kernel["WavefrontSize"] == 32:
    return CD_F32_W32
  return CD_F32


################################################################################
# TileInfo — runtime tile state
################################################################################

def _wholeStripsAlongFreeDim(gr_cfg, macroTile, depthU):
  """Subtile grid whose free-dim strip count is rounded up to whole strips.

  A macro tile that is not a multiple of the stack (96 free-dim elements over an
  8-tile stack) still occupies a whole strip.  LDS sizing, the GR m0 walk and the
  LR K-window stride all key off this, so the round-up happens once, here.
  """
  grid = list(gr_cfg.globalSubtileGrid(macroTile, depthU))
  grid[0] = math.ceil(grid[0])
  return grid


def _wavesSharingOneStrip(stackM, perWaveMTiles):
  """Waves that split one GR strip's K rows between them.

  Normally 1, since a strip is one wave's M extent.  A tall stack makes the
  strip span several waves' extents, leaving fewer tiles per wave than the stack
  itself, where the plain ratio would floor to 0.
  """
  return max(1, stackM // perWaveMTiles) if perWaveMTiles else 1


class TileInfo:
  """Runtime tile state combining frozen geometry with kernel/writer config.

  Takes an immutable TileGeometry (defines the MMA/subtile structure) and
  binds it to a specific kernel configuration (macro tile, wave group,
  depthU) and writer (register pools). This is the mutable working object
  used during code generation.

  Args:
    geometry: A concrete TileGeometry instance (e.g. AB_B16, CD_F32).
    tc:       Tensor component ('A', 'B', 'MXSA', 'MXSB', 'C').
    writer:   KernelWriter with register pools (vgprPool, sgprPool, agprPool).
    kernel:   Kernel configuration dictionary.
  """

  # GR cooperative-spread defaults for the tiles that take no part in it (D and
  # the MX scales).  Real attributes rather than getattr fallbacks at the call
  # sites, so a rename raises instead of silently selecting another swizzle.
  grWavesPerStrip  = 1
  grCoopWaves      = 1
  grKSplit         = 1
  grKWindowSplit   = 1
  grWindowsPerWave = 1
  grOtherAxisWaves = 1
  # Row padding is a TDM (gfx1250) concern, so non-AB tiles carry none.
  ldsRowPadBytes   = 0

  def __init__(self, geometry: TileGeometry, tc: str, writer, kernel):
    self.geometry = geometry
    self.tc = tc

    isA = tc in ['A', 'MXSA']
    isAB = tc in ['A', 'B']
    isMXSAB = tc in ['MXSA', 'MXSB']
    _tc = 'A' if isA else 'B'
    # SwizzleTensor{A,B} means the host has already transformed the data into
    # the MFMA-friendly 16-row interleaved layout.  The GR/LR emitters must not
    # apply the ordinary LDS swizzle to these tensors.
    self.isPreShuffled = isAB and kernel["ProblemType"].get(
        "SwizzleTensor%s" % _tc, False)

    # --- Extract kernel config ---
    if isinstance(geometry, (ABTilePair, MXScaleTilePair)):
      self.macroTile = kernel["MacroTileA"] if isA else kernel["MacroTileB"]
      if isinstance(geometry, MXScaleTilePair):
        # The MX scale tile spans one scale epoch in K, which the solution
        # records as _ScalePeriodU*: the loop DepthU on the single-period paths,
        # the fixed 256-K swizzle tile on dual-period MXFP8, where the data loop
        # is finer (DepthU=128) than the scale epoch.  Solution assignment sets
        # it for every real solution; a kernel dict built by hand falls back to
        # the loop DepthU, which is what the single-period paths resolve to.
        self.depthU = kernel.get("_ScalePeriodU%s" % _tc, kernel["DepthU"])
        self.scaleDepthU = kernel["_DepthU%s" % tc]  # scale DepthU (e.g. _DepthUMXSA = 8)
      else:
        self.depthU = kernel["_DepthU%s" % tc]
        self.scaleDepthU = self.depthU
      self.waveGroupSize = kernel["MIWaveGroup"][0 if isA else 1]
      self.isSwizzled = isinstance(geometry, MXScaleTilePair)
      # LocalSplitU cuts the loop's K extent across LSU wave groups: group g
      # owns [g*depthU/LSU, (g+1)*depthU/LSU).  Every grid below is therefore a
      # per-group view -- the geometry reads exactly as it would for an LSU=1
      # kernel at depthU/LSU, and the group's own K origin enters later as a
      # displacement in the LDS and global addresses.  loopDepthU keeps the
      # undivided extent for the one quantity that is still whole-loop: the
      # per-iteration global pointer advance, which steps over every group's
      # slice at once.
      #
      # An MX scale tile's K extent is the scale epoch (_ScalePeriodU) rather
      # than the loop DepthU.  On every path but one they are the same number,
      # so the scales split exactly like the data they scale and the grids
      # below become the same per-group view.  The exception is dual-period
      # MXFP8, where one epoch feeds several data iterations: a group's scale
      # slice would then not line up with its data slice, so the epoch stays
      # whole here and Solution.py rejects the combination outright.
      self.lsu = int(kernel.get("LocalSplitU", 1))
      if isMXSAB and kernel.get("_DualPeriodMXFP8"):
        self.lsu = 1
      self.loopDepthU = self.depthU
      if self.lsu > 1:
        assert self.depthU % self.lsu == 0, \
            "LocalSplitU=%d does not divide %s depthU=%d; Solution.py's duUnit " \
            "check should have rejected this solution" % (self.lsu, tc, self.depthU)
        self.depthU //= self.lsu
    elif isinstance(geometry, CDTileGeometry):
      self.macroTile = None  # C/D uses macroTile0/1
      self.macroTile0 = kernel["MacroTile0"]
      self.macroTile1 = kernel["MacroTile1"]
      self.waveGroup = (kernel["MIWaveGroup"][0], kernel["MIWaveGroup"][1])
      self.depthU = None
      self.isSwizzled = False

    self.waveSize = kernel["WavefrontSize"]
    self.numWaves = kernel["MIWaveGroup"][0] * kernel["MIWaveGroup"][1]
    # Waves whose loads tile one strip between them.  Every wave, until the A/B
    # branch below narrows it to the cooperative fetch group.  Depends on
    # numWaves, so it cannot be a class default like the rest.
    self.grLoadWaves = self.numWaves

    # --- Compute instantiated grids (geometry + kernel config) ---
    # Subtile grid is global (waves cooperate on subtiles).
    # MMA tile grid has both global and local (per-wave) views.
    if isinstance(geometry, ABTilePair):
      gr_cfg = geometry.gr.for_kernel(kernel, tc)
      lr_cfg = geometry.lr

      # Create mutable runtime tile instances (hold frozen config + register state)
      self.gr = ABGRTile(gr_cfg)
      self.lr = ABLRTile(lr_cfg)

      # MMA tile grids (shared — GR and LR use the same MMA instruction)
      self.globalMMATileGrid = list(gr_cfg.globalMMATileGrid(self.macroTile, self.depthU))
      self.localMMATileGrid  = list(gr_cfg.localMMATileGrid(self.macroTile, self.depthU, self.waveGroupSize))

      # GR strip grid — primary scheduler-facing grid
      self.subtileShape        = list(gr_cfg.subtileShape)
      self.subtileCount        = gr_cfg.subtileCount
      self.subtileStride       = gr_cfg.subtileStride
      grStackM      = int(self.subtileShape[0])
      perWaveMTiles = int(self.localMMATileGrid[0])
      self.globalSubtileGrid = _wholeStripsAlongFreeDim(gr_cfg, self.macroTile, self.depthU)
      self.grWavesPerStrip   = _wavesSharingOneStrip(grStackM, perWaveMTiles)
      self.localSubtileGrid  = [max(1, int(perWaveMTiles / grStackM)),
                                 int(self.localMMATileGrid[1] / self.subtileShape[1])]
      self.subtileSize       = gr_cfg.subtileSizeBytes()

      # The fetch group, which is not grWavesPerStrip: that counts waves sharing
      # a strip on read-back.  TLU=0 fetches with every wave and does not slice.
      isTLU1 = isinstance(getattr(gr_cfg, "tag", None), GRTag_TLU1)
      otherWaves = max(1, self.numWaves // self.waveGroupSize)
      numWin = int(self.localSubtileGrid[1])
      if isTLU1:
        stripBytes = self.subtileSize * (int(self.subtileCount) if self.subtileCount else 1)
        spread = planGRCoopSpread(wavesPerStrip=self.grWavesPerStrip,
                                   otherWaves=otherWaves,
                                   stripBytes=stripBytes,
                                   numWindows=numWin,
                                   bytesPerLoad=gr_cfg.bytesPerLoad)
      else:
        spread = GRCoopSpread(self.numWaves, 1)

      self.grOtherAxisWaves = otherWaves
      self.grCoopWaves = spread.coopWaves
      # K slices a strip is cut into so the other-axis waves stop refetching it.
      # >1 means a per-wave sub-strip offset is applied, which the XOR swizzle
      # cannot absorb -- SubtileTLUSwizzle keys off this to pick col_scatter.
      self.grKSplit = max(1, spread.coopWaves // max(1, self.grWavesPerStrip)) if isTLU1 else 1
      # K windows the fetch group is additionally spread over.  A wave issues
      # only grWindowsPerWave of them and reaches its own set through a runtime
      # window offset applied to both the global and the LDS write address.
      self.grKWindowSplit = spread.windowSplit
      self.grWindowsPerWave = max(1, numWin // spread.windowSplit)
      # Effective wave count for GR cooperative-load math (numGRPerSubtile,
      # localGRGranularity): the waves whose loads tile one strip between them.
      self.grLoadWaves = spread.coopWaves
      coopBytesPerLoad      = gr_cfg.bytesPerLoad(self.grLoadWaves)
      globalGRTileSize    = self.subtileSize * (int(self.subtileCount) if self.subtileCount else 1)
      self.loadRatioGR     = coopBytesPerLoad / globalGRTileSize if globalGRTileSize else 0
      self.numGRPerSubtile = int(math.ceil(1.0 / self.loadRatioGR)) if self.loadRatioGR else 0
      self.numGRTotal      = int(self.localSubtileGrid[0] * self.grWindowsPerWave / self.loadRatioGR) if self.loadRatioGR else 0

      # LR subtile grid — used by LR emit dispatch (may differ from GR)
      self.lrGlobalSubtileGrid = list(lr_cfg.globalSubtileGrid(self.macroTile, self.depthU))
      self.lrGlobalSubtileGrid[0] = math.ceil(self.lrGlobalSubtileGrid[0])
      self.lrSubtileSize       = lr_cfg.subtileSizeBytes()
      self.lrSubtileShape      = list(lr_cfg.subtileShape)
      self.lrLocalSubtileGrid  = list(self.localSubtileGrid)  # AB: LR iterates over GR subtile grid
      # LR load counts: one ds_read per wave covers loadWidthLR * waveSize bytes
      _lrBytesPerLoad      = geometry.lr.loadWidth * self.waveSize
      self.loadRatioLR     = _lrBytesPerLoad / self.lrSubtileSize if self.lrSubtileSize else 0
      self.numLRPerSubtile = int(math.ceil(1.0 / self.loadRatioLR)) if self.loadRatioLR else 0

      # Derived byte-counts for emit logic.  depthUBytes is the group's own K
      # extent, matching the per-group grids above; loopDepthUBytes is the whole
      # iteration's, which only the GR pointer advance wants.
      self.depthUBytes     = int(self.depthU * geometry.bpe)
      self.loopDepthUBytes = int(self.loopDepthU * geometry.bpe)
      self.subIterKBytes   = self.depthUBytes // self.localSubtileGrid[1]
      # TDM path. We apply 16 Bytes padding to each row.
      # TDM only exists on gfx1250, which is never swizzled (gfx950-only).
      isTDM = kernel.get("enableTDM%s" % tc, False)
      self.ldsRowPadBytes = 16 if isTDM else 0

      # Convenience counts for scheduler / diagram
      self.mmaTileLocalTotalCount = self.localMMATileGrid[0] * self.localMMATileGrid[1]
      self.grGlobalSubtileGrid  = self.globalSubtileGrid           # GR subtile grid alias
      self.grSubtileTotalCount  = int(self.globalSubtileGrid[0] * self.globalSubtileGrid[1])
      self.grSubtileSizeBytes   = self.subtileSize
      self.grBytesPerLoad       = int(gr_cfg.bytesPerLoad(self.numWaves))
      self.grLoadsPerSubtile    = self.numGRPerSubtile
      self.lrSubtileTotalCount  = int(self.lrGlobalSubtileGrid[0] * self.lrGlobalSubtileGrid[1])
      self.lrSubtileSizeBytes   = self.lrSubtileSize
      self.subtileTotalCount    = self.grSubtileTotalCount
      self.subtileSizeBytes     = self.subtileSize
      self.bytesPerLoad         = self.grBytesPerLoad
      self.loadsPerSubtile      = self.numGRPerSubtile

    elif isinstance(geometry, MXScaleTilePair):
      gr_cfg = geometry.gr.for_kernel(kernel, _tc)
      lr_cfg = geometry.lr
      self.gr = None
      self.lr = None
      self.globalMMATileGrid   = list(gr_cfg.globalMMATileGrid(self.macroTile, self.depthU))
      self.localMMATileGrid    = [self.globalMMATileGrid[0] // self.waveGroupSize, self.globalMMATileGrid[1]]
      self.subtileShape          = list(gr_cfg.subtileShape)
      self.subtileShape        = self.subtileShape
      self.globalSubtileGrid   = [1, 1]  # all waves load the full scale tile in one round
      self.localSubtileGrid    = [1, 1]
      self.subtileSize         = lr_cfg.subtileSizeBytes() // lr_cfg.subtileShape[0]
      self.lrGlobalSubtileGrid = list(lr_cfg.globalSubtileGrid(self.macroTile, self.depthU))
      # Odd MIWaveTile (mxfp8 skinny/odd macrotiles) leaves an odd scale MMA-tile
      # count in M; the (2,2) scale pack divides it to a fractional subtile grid.
      # Round the M dim up (mirrors the AB branch) so the odd trailing tile gets a
      # full scale group whose unused half is inert, instead of flooring it away.
      self.lrGlobalSubtileGrid[0] = math.ceil(self.lrGlobalSubtileGrid[0])
      self.lrSubtileSize       = lr_cfg.subtileSizeBytes()
      self.lrSubtileShape      = list(lr_cfg.subtileShape)
      self.lrLocalSubtileGrid  = [math.ceil(self.localMMATileGrid[0] / lr_cfg.subtileShape[0]),
                                   int(self.localMMATileGrid[1] / lr_cfg.subtileShape[1])]
      # An odd per-wave MMA-tile count means a wave (or a workgroup) can start
      # in the second half of a 32-row scale swizzle group, so which two tiles
      # share a scale dword depends on that start parity and cannot be fixed at
      # compile time.  How such a dimension resolves the parity ("perm" or
      # "modtile") is the kernel's one decision (SubtileScaleEmit.
      # oddScaleSchemes, made in _initKernel); it is None for an even dimension,
      # which keeps the pair-per-register path, and without a writer state that
      # holds the decision.
      schemes                  = getattr(getattr(writer, "states", None), "oddScaleScheme", None)
      self.scaleMode           = schemes[0 if isA else 1] if isinstance(schemes, tuple) else None
      self.oddTileScale        = self.scaleMode is not None
      self.loadRatioGR         = 0
      self.numGRPerSubtile     = 1
      self.numGRTotal          = 1  # one buffer_load covers the full scale tile grid
      dataType = kernel.get("ProblemType", {}).get("DataType%s" % _tc)
      if dataType is not None and dataType.is6bitFloat():
        # Each thread copies one 16 B chunk of the tile's scales per load; a
        # 512-row side or two waves at DepthU 512 take two loads, and a side
        # such as 320 rows a partial last one, whose spare chunks land past
        # the image inside the scale region.
        imageBytes = int(self.lrSubtileSize * self.lrGlobalSubtileGrid[0] * self.lrGlobalSubtileGrid[1])
        threadBytes = self.numWaves * self.waveSize * gr_cfg.loadWidth
        self.numGRTotal = self.numGRPerSubtile = max(1, -(-imageBytes // threadBytes))
      self.grBytesPerLoad      = gr_cfg.subtileShape[0] * gr_cfg.subtileShape[1] * gr_cfg.mmaTileSize
      self._mxBlock            = geometry.gr.scaleLayout.mxBlock

      _lrBytesPerLoad          = geometry.lr.loadWidth * self.waveSize
      self.loadRatioLR         = _lrBytesPerLoad / self.lrSubtileSize if self.lrSubtileSize else 0

    elif isinstance(geometry, CDTileGeometry):
      self.gr = None
      self.lr = None
      self.globalMMATileGrid = list(geometry.globalMMATileGrid(self.macroTile0, self.macroTile1))
      self.localMMATileGrid  = list(geometry.localMMATileGrid(self.macroTile0, self.macroTile1, self.waveGroup))
      self.subtileShape      = list(geometry.subtileShape)
      self.globalSubtileGrid = list(geometry.globalSubtileGrid(self.macroTile0, self.macroTile1, geometry.subtileShape))
      self.localSubtileGrid  = list(geometry.localSubtileGrid(self.macroTile0, self.macroTile1, self.waveGroup, geometry.subtileShape))
      self.subtileSize       = geometry.subtileShape[0] * geometry.subtileShape[1] * geometry.mmaTileSize
      self.subtileLocalTotalCount = self.localSubtileGrid[0] * self.localSubtileGrid[1]

    # --- Convenience accessors delegated to geometry ---
    self.bpe = geometry.bpe
    self.mmaTileShape = list(geometry.mmaTileShape)
    self.mmaTileSize = geometry.mmaTileSize
    self.mmaTileRegCount = geometry.mmaTileRegCount
    # Global-side byte math (addresses, K advance) uses globalBpe; everything
    # that sizes or addresses LDS uses bpe.  They differ only for fp6.
    self.globalBpe = getattr(geometry, "globalBpe", geometry.bpe)
    self.isFp6 = self.globalBpe != geometry.bpe
    # LDS pipeline (_initLdsImage)
    self.isCachelineImages = False
    self.kRingSlots = 0
    self.fp6Paired = False
    self.fp6PairKSteps = 1     # K steps a paired slot holds (_initFp6Pairs)
    self.grAddrVgpr = None     # per-load GR address VGPR (SubtileGREmit.emitSingleBufferLoad)
    if isinstance(geometry, ABTilePair):
      self.loadWidthGR = geometry.gr.loadWidth
      self.loadWidthLR = geometry.lr.loadWidth
      if self.depthU is not None:
        self.depthUGlobalBytes = int(self.depthU * self.globalBpe)
        self.loopDepthUGlobalBytes = int(self.loopDepthU * self.globalBpe)
        self._initLdsImage(kernel)
    elif isinstance(geometry, MXScaleTilePair):
      self.loadWidthGR = geometry.gr.loadWidth
      self.loadWidthLR = geometry.lr.loadWidth
    elif isinstance(geometry, CDTileGeometry):
      self.loadWidthGR = int(geometry.storeShape.m * geometry.storeShape.k * geometry.bpe)
      self.loadWidthLR = self.loadWidthGR

    # --- Mutable register state (filled by allocOffsetRegisters) ---
    self.localSubtilesRegister: List = []

    # --- Consistency checks ---
    if isinstance(geometry, ABTilePair):
      gr_cfg = self.gr.config
      lr_cfg = self.lr.config
      mmaM, mmaK = geometry.mmaTileShape
      # The free dim may be over-covered by up to one strip when the macro tile
      # is not a multiple of the stack; the K dim must still tile exactly.
      self._check_dim(self.macroTile, gr_cfg.subtileShape[0] * mmaM, self.globalSubtileGrid[0], self.waveGroupSize, 'macroTile[GR]', allowOver=True)
      self._check_dim(self.depthU,    gr_cfg.subtileShape[1] * mmaK, self.globalSubtileGrid[1], 1,                 'depthU[GR]')
      self._check_dim(self.macroTile, lr_cfg.subtileShape[0] * mmaM, self.lrGlobalSubtileGrid[0], self.waveGroupSize, 'macroTile[LR]', allowOver=True)
      self._check_dim(self.depthU,    lr_cfg.subtileShape[1] * mmaK, self.lrGlobalSubtileGrid[1], 1,                 'depthU[LR]')
    elif isinstance(geometry, MXScaleTilePair):
      # GR covers the full scale MMA tile grid (subtileShape = entire grid, globalSubtileGrid=[1,1])
      # LR uses subtileShape; check coverage in scale MMA tile units.
      mmaM, mmaK = geometry.mmaTileShape
      lr_st = geometry.lr.subtileShape
      scale_K_tiles = self.depthU // geometry.instK  # data depthU → scale MMA K tile count
      # allowOver: an odd scale MMA-tile count in M rounds its subtile grid up
      # (see lrGlobalSubtileGrid ceil above), over-covering by less than one
      # subtile; the surplus half-tile is loaded but never read.
      self._check_dim(self.macroTile // mmaM, lr_st[0], self.lrGlobalSubtileGrid[0], self.waveGroupSize, 'macroTile[LR]',
                      allowOver=(self.macroTile // mmaM) % lr_st[0] != 0)
      self._check_dim(scale_K_tiles,          lr_st[1], self.lrGlobalSubtileGrid[1], 1,                 'depthU[LR]')
    elif isinstance(geometry, CDTileGeometry):
      st = geometry.subtileShape
      mmaM, mmaN = geometry.mmaTileShape
      wg0, wg1 = self.waveGroup
      self._check_dim(self.macroTile0, st[0] * mmaM, self.globalSubtileGrid[0], wg0, 'macroTile0')
      self._check_dim(self.macroTile1, st[1] * mmaN, self.globalSubtileGrid[1], wg1, 'macroTile1')

  @property
  def isPreShuffledFp6(self):
    return self.isPreShuffled and self.isFp6

  @property
  def singleLdsBuffer(self):
    """Cacheline images and K-step rings refill in place, so LDS holds them once."""
    return self.isCachelineImages or bool(self.kRingSlots)

  # --- Consistency validation ---

  def _initLdsImage(self, kernel):
    """Byte layout of this operand's LDS image.

    Load and partition math is done in the bpe footprint (subtileSize,
    subIterKBytes).  fp6 is instead stored packed at its global 0.75 B/elem,
    which a 64-lane DTL load overfills: an MFMA tile is two loads of 1 KB in
    1536 B.  The second load of a tile is placed ldsLoadBackoff bytes before
    its packed position so both stay inside the tile, and where they overlap
    they fetch the same bytes (see _grComputeOffsetsFp6Rows).
    """
    packing = self.globalBpe / self.bpe
    self.ldsSubtileSize = int(self.subtileSize * packing)
    self.ldsRowBytes = int(self.subIterKBytes * packing)
    self.ldsLoadBackoff = int(self.waveSize * self.loadWidthGR * (1 - packing))
    if not self.isFp6:
      return
    pgr = kernel["PrefetchGlobalRead"]
    # Cacheline images (SubtileFp6Pipeline): a K window is a cacheline image, a
    # tile's LDS its 16 rows of 128 B in each image.
    self.isCachelineImages = usesCachelineImages(self.isPreShuffled, self.depthU, pgr,
                                       self.numWaves // self.waveGroupSize)
    if self.isCachelineImages:
      self.numCachelines = self.depthUGlobalBytes // CACHELINE_BYTES
      self.cachelineKRanges = [cachelineKRange(p) for p in range(self.numCachelines)]
      self.ldsRowBytes = CACHELINE_BYTES
      self.ldsSubtileSize = SWIZZLE_BLOCK_ROWS * CACHELINE_BYTES
      self.ldsLoadBackoff = 0
      self.cachelineImageBytes = int(self.globalSubtileGrid[0]) * self.ldsSubtileSize
      # One LR address VGPR per (K step, b64) read; the ds_read offset holds
      # the tile offset.
      self.cachelineLRReps = [(k, c) for k in range(int(self.localSubtileGrid[1]))
                              for c in range(OPERAND_READS)]
      self.numLRPerSubtile = len(self.cachelineLRReps)
      self.numGRTotal = int(self.localSubtileGrid[0] * self.numCachelines / self.loadRatioGR)
    else:
      self._initFp6Pairs()
    if usesKRing(self.isPreShuffled, self.depthU, pgr):
      self.kRingSlots = 2

  def _initFp6Pairs(self):
    """Fill fp6 tiles in 1 KB chunks, one load each with no overlap, two
    1536 B tile images being 3 chunks.  A slot holds fp6PairKSteps K steps:

      pre-shuffled  one K step; a pair of tiles is their two images in turn.
      canonical     two K steps; each tile's two K-step images in turn, so a
                    tile is 3 chunks and the slot its tiles in turn.

    Chunk c goes to c KB of its slot, and in round i wave w copies chunk
    fp6PairedRoundStart(i) + w (SubtileGREmit).  A last round that is not
    every wave's starts early and repeats chunks of the round before, so the
    slot is just its chunks.

    Pre-shuffled pairs need single-tile subtiles and an even tile count,
    which AB_B6 and the even MIWaveTile that MX subtile kernels require
    guarantee.  Canonical pairs need single-tile subtiles and an even K-step
    count; otherwise, or where pairing saves a wave no loads, each tile's K
    step is two overlapping loads (ldsLoadBackoff).
    """
    tiles = int(self.globalSubtileGrid[0])
    numKSteps = int(self.localSubtileGrid[1])
    loadBytes = self.waveSize * self.loadWidthGR
    singleTiles = tuple(self.subtileShape) == (1, 1) and 2 * SWIZZLE_FP6_BLOCK_BYTES == 3 * loadBytes
    if self.isPreShuffled:
      assert singleTiles and tiles % 2 == 0, \
          "%s: pre-shuffled fp6 needs pairs of single-tile subtiles" % self.tc
      kSteps, chunks = 1, tiles // 2 * 3
    else:
      if not singleTiles or numKSteps % 2:
        return
      kSteps, chunks = 2, tiles * 3
    rounds = -(-chunks // self.numWaves)
    numSlots = numKSteps // kSteps
    if not self.isPreShuffled and rounds * numSlots >= self.numGRTotal:
      return
    self.fp6Paired = True
    self.fp6PairKSteps = kSteps
    # Global bytes between a tile's K steps.
    self.fp6KStepBytes = SWIZZLE_FP6_BLOCK_BYTES if self.isPreShuffled else int(self.mmaTileShape[1] * self.globalBpe)
    self.fp6PairedChunks = chunks
    self.fp6PairedRounds = rounds
    self.numGRTotal = rounds * numSlots
    self.fp6PairedSlotBytes = max(self.fp6PairedChunks, self.numWaves) * loadBytes

  def fp6PairedRoundStart(self, i):
    """First chunk of a paired slot's load round i, wave w copying chunk
    start + w."""
    return min(self.numWaves * i, max(self.fp6PairedChunks - self.numWaves, 0))

  def ldsSubtileOffset(self, sId0, sId1):
    """LDS byte offset of subtile (sId0, sId1), sId1 being the K window (the
    cacheline image for cacheline images)."""
    if self.isCachelineImages:
      return int(sId0 * self.ldsSubtileSize + sId1 * self.cachelineImageBytes)
    if self.fp6Paired:
      slot, k = divmod(sId1, self.fp6PairKSteps)
      if self.kRingSlots:
        slot %= self.kRingSlots
      return int((sId0 * self.fp6PairKSteps + k) * self.ldsSubtileSize + slot * self.fp6PairedSlotBytes)
    return int((sId0 + sId1 * self.globalSubtileGrid[0]) * self.ldsSubtileSize)

  def ldsLoadOffset(self, i):
    """LDS byte offset of a subtile's load i from its first load."""
    step = int(math.ceil(self.loadRatioGR * self.ldsSubtileSize))
    return i * step - (i % 2) * self.ldsLoadBackoff

  def _check_dim(self, mt, subtile_span, num_subtiles, wg_size, label, allowOver=False):
    """Verify subtile_span * num_subtiles * wg_size == mt for one tile dimension.

    subtile_span : elements covered by one subtile in this dim
    num_subtiles : globalSubtileGrid value for this dim (may be float)
    wg_size      : wave group count partitioning this dim (1 = no partitioning)
    allowOver    : accept over-coverage by less than one subtile.  The free dim
                   rounds its strip count up, so a macro tile that is not a
                   multiple of the stack is covered by a strip whose surplus is
                   loaded but never read.  More than one whole surplus strip
                   would mean a strip nothing reads at all, which is a bug.
    """
    covered = subtile_span * num_subtiles
    if allowOver and mt <= covered < mt + subtile_span:
      return
    if covered != mt:
      raise ValueError(
        f"TileInfo({self.tc}): {label}={mt} not covered exactly. "
        f"subtile_span({subtile_span}) x globalSubtileGrid({num_subtiles}) "
        f"= {subtile_span * num_subtiles} (expected {mt}). "
        f"Minimum {label} = subtile_span({subtile_span}) x waveGroupSize({wg_size}) = {subtile_span * wg_size}."
      )

  # --- Grid utility methods ---

  def getLocalSubtileLinearId(self, sId0, sId1):
    return sId1 * self.localSubtileGrid[0] + sId0

  def getLocalSubtileIdFromLinearId(self, linearId):
    sId0 = linearId % self.localSubtileGrid[0]
    sId1 = linearId // self.localSubtileGrid[0]
    return [sId0, sId1]

  def getLocalMMATileLinearId(self, mmaId0, mmaId1):
    return mmaId1 * self.localMMATileGrid[0] + mmaId0

  def getLocalSubtileIdFromMMATile(self, mmaId0, mmaId1):
    st = self.subtileShape
    return [mmaId0 // st[0], mmaId1 // st[1]]

  def getSubtileShapeLinearId(self, k0, k1):
    st = self.subtileShape
    return k1 * st[0] + k0

  # --- Tile index mappings ---

  def grLoadIndexForSubtile(self, sId0, sId1, loadIdx=0):
    """Return the global-read load index for subtile (sId0, sId1).

    Each GR load is a buffer_load that fetches one tile-shaped region from
    global memory.  When loadRatioGR > 1, multiple subtiles share a single
    GR load (they are serviced by the same buffer_load instruction).
    loadIdx selects among the numGRPerSubtile loads within that subtile.
    """
    linearId = self.getLocalSubtileLinearId(sId0, sId1)
    baseGR = int(linearId // self.loadRatioGR) if self.loadRatioGR else 0
    return baseGR + loadIdx

  def lrTileIndexForSubtile(self, sId0, sId1, mfmaId=0):
    """Return the local-read vgprTile index for subtile (sId0, sId1).

    Each vgprTile is a ds_read destination register group that feeds one
    MFMA instruction.  mfmaId selects among the MMA tiles within the
    subtile (0 .. lrSubtileShape[0]*lrSubtileShape[1]-1).

    The base index is linearId * tilesPerSubtile, where tilesPerSubtile
    is the total number of MMA tiles in the LR subtile (M * K).
    Uses lrLocalSubtileGrid for linearization — for AB this equals
    localSubtileGrid; for scale it is derived from lrSubtileShape.
    """
    linearId = sId1 * self.lrLocalSubtileGrid[0] + sId0
    tilesPerSubtile = int(self.lrSubtileShape[0]) * int(self.lrSubtileShape[1])
    return linearId * tilesPerSubtile + mfmaId

  def globalMmaTilesForSubtile(self, sId0, sId1):
    """Return all global MMA tile coordinates belonging to subtile (sId0, sId1).

    Uses gr_cfg.subtileForMmaTile to account for subtileCount/subtileStride.
    The returned list is in geometric order (M-outer, K-inner).
    """
    st = self.subtileShape
    baseRow = sId0 * int(st[0])
    baseCol = sId1 * int(st[1])
    _, _, mma_tiles = self.gr.config.subtileForMmaTile(baseRow, baseCol)
    return mma_tiles

  def waveMmaTilesForSubtile(self, sId0, sId1):
    """Return the local MMA tile coordinates this wave uses from subtile (sId0, sId1).

    Each wave covers localMMATileGrid rows; within that, subtile (sId0, sId1)
    spans subtileShape[0] rows x subtileShape[1] columns of MMA tiles.
    """
    st = self.subtileShape
    baseRow = sId0 * int(st[0])
    baseCol = sId1 * int(st[1])
    return [(baseRow + m, baseCol + k)
            for m in range(int(st[0]))
            for k in range(int(st[1]))]

  def grRegGroupForSubtileRow(self, sId0):
    """Return the GR offset-register group index for subtile row sId0.

    Offset VGPRs for GR buffer_loads are stored in localSubtilesRegister,
    grouped by load.  When loadRatioGR >= 2, multiple subtile rows share
    the same buffer_load and therefore the same register group.
    """
    if self.loadRatioGR >= 2.0:
      return int(sId0 // self.loadRatioGR)
    return sId0

  # --- Register allocation ---

  def allocOffsetRegisters(self, writer, kernel):
    if self.gr is not None:
      self.gr.allocOffsetRegisters(self, writer, kernel)
    if self.lr is not None:
      self.lr.allocOffsetRegisters(self, writer, kernel)
    # MXScaleTilePair offset registers
    # should be managed by scale-specific alloc in SubtileScaleEmit.py
    if isinstance(self.geometry, MXScaleTilePair):
      self._sharedVgprGROffset = [writer.vgprPool.checkOut(1, tag="allocOffsetRegisters_sharedVgprGROffset")
                                  for _ in range(self.numGRTotal)]
      numLR = 1
      if self.oddTileScale:
        # Aligned pair reads through one address register (+ its LDS swap) and a
        # persistent byte selector for the v_perm fix-up.
        numLR = 2 if self.scaleMode == "modtile" else 1   # modtile: pair part, mod tile
        self._scalePermSelVgpr = writer.vgprPool.checkOut(1, tag="allocOffsetRegisters_scalePermSel")
      self._sharedVgprLROffset = [writer.vgprPool.checkOut(1, tag="allocOffsetRegisters_sharedVgprLROffset") for _ in range(numLR)]
      self._sharedVgprLROffsetSwap = [writer.vgprPool.checkOut(1, tag="allocOffsetRegisters_sharedVgprLROffsetSwap") for _ in range(numLR)]

  def allocVgprTileRegisters_legacy(self, writer, kernel):
    """Allocate data tile registers for A/B/D MMA operands.
    """
    self.vgprTiles = []
    numMMATiles = int(self.localMMATileGrid[0] * self.localMMATileGrid[1])
    numMMATilesPerReg = max(1, int(1 // self.mmaTileRegCount))
    # Scale tiles: legacy MXSA/MXSB used bpe=1 (scale byte) which gives mmaTileRegCount=0.25
    # and numMMATilesPerReg=4. TileInfo uses data bpe (0.5 for f4), halving mmaTileRegCount.
    # The scale emit code (SubtileScaleEmit.py) uses stride 4 to index vgprTiles, so override.
    if isinstance(self.geometry, MXScaleTilePair):
      numMMATilesPerReg = 4
    numDword = int(math.ceil(self.mmaTileRegCount))

    isDTile = isinstance(self.geometry, CDTileGeometry)
    maxAgpr = writer.states.regCaps["PhysicalMaxVgpr"] - writer.states.regCaps["MaxVgpr"] if isDTile else 0

    for i in range(numMMATiles):
      if isDTile and writer.agprPool.size() < maxAgpr:
        pool = writer.agprPool
        regType = RegisterType.Accvgpr
      else:
        pool = writer.vgprPool
        regType = RegisterType.Vgpr
      self.vgprTiles.append(RegisterTileInfo(pool, regType))
      if i % numMMATilesPerReg != 0:
        continue
      vstart = pool.checkOutAligned(numDword, numDword, tag="allocVgprTileRegisters_legacy_vstart")
      if isDTile and pool is writer.vgprPool:
        # D tile spilled out of the agpr file into arch vgprs; record it so the
        # store paths can assert they never target a live accumulator.
        writer.states.subtileSpilledDRanges.append((vstart, vstart + numDword))
      for k in range(numDword):
        self.vgprTiles[-1].append(vstart + k)

  def deallocOffsetRegisters(self, writer, kernel):
    if self.gr is not None:
      self.gr.deallocOffsetRegisters(self, writer, kernel)
    if self.lr is not None:
      self.lr.deallocOffsetRegisters(self, writer, kernel)
    # MXScaleTilePair dealloc
    for attr in ('_sharedVgprGROffset', '_sharedVgprLROffset', '_sharedVgprLROffsetSwap'):
      for v in getattr(self, attr, []):
        writer.vgprPool.checkIn(v)
      if hasattr(self, attr):
        setattr(self, attr, [])
    v = getattr(self, '_scalePermSelVgpr', None)
    if v is not None:
      writer.vgprPool.checkIn(v)
      self._scalePermSelVgpr = None

  # --- Emit dispatchers ---
  # For ABTilePair: route through self.gr / self.lr (mutable runtime tiles).
  # For MXScale/CD: route directly to geometry (still frozen with emit stubs).

  def emitGlobalReadOffset(self, writer, kernel):
    if self.gr is not None:
      return self.gr.emitGlobalReadOffset(self, writer, kernel)
    return self.geometry.emitGlobalReadOffset(self, writer, kernel)

  def emitGlobalRead(self, writer, kernel):
    if self.gr is not None:
      return self.gr.emitGlobalRead(self, writer, kernel)
    return self.geometry.emitGlobalRead(self, writer, kernel)

  def emitLocalWrite(self, writer, kernel):
    if self.gr is not None:
      return self.gr.emitLocalWrite(self, writer, kernel)
    return self.geometry.emitLocalWrite(self, writer, kernel)

  def emitLocalReadOffset(self, writer, kernel):
    if self.lr is not None:
      return self.lr.emitLocalReadOffset(self, writer, kernel)
    return self.geometry.emitLocalReadOffset(self, writer, kernel)

  def emitLocalRead(self, writer, kernel):
    if self.lr is not None:
      return self.lr.emitLocalRead(self, writer, kernel)
    return self.geometry.emitLocalRead(self, writer, kernel)

  def emitLRDTLInit(self, writer, kernel):
    if self.lr is not None:
      return self.lr.emitDTLInit(self, writer, kernel)
    return Module()

  def emitLRLDSBufferSwap(self, writer, kernel):
    if self.lr is not None:
      return self.lr.emitLDSBufferSwap(self, writer, kernel)
    return Module()

  def emitGRDTLInit(self, writer, kernel):
    if self.gr is not None:
      return self.gr.emitDTLInit(self, writer, kernel)
    return Module()

  def emitGRLDSBufferSwap(self, writer, kernel):
    if self.gr is not None:
      return self.gr.emitLDSBufferSwap(self, writer, kernel)
    return Module()

  def emitGRPtrUpdate(self, writer, kernel, holdOnLastIter=False, tightenLimit=False):
    if self.gr is not None:
      return self.gr.emitPtrUpdate(self, writer, kernel, holdOnLastIter, tightenLimit)
    return Module()

  def emitStoreD(self, writer, kernel):
    return self.geometry.emitStoreD(self, writer, kernel)

  def emitLoadC(self, writer, kernel):
    return self.geometry.emitLoadC(self, writer, kernel)

  # --- Register accessors ---
  # Uniform interface for emit code to access offset registers.
  # GR registers: sharedVgprGROffset (per-lane byte offsets) live on ABGRTile;
  #               localSubtilesRegister (per-subtile-row soffsets) live on TileInfo.
  # LR registers: sharedVgprLROffset/Swap live on ABLRTile.
  # MXScale registers: _sharedVgpr* live directly on TileInfo (no tile object).

  @property
  def sharedVgprGROffset(self):
    if self.gr: return self.gr.sharedVgprGROffset
    return getattr(self, '_sharedVgprGROffset', [])

  @property
  def scalePermSelVgpr(self):
    """The vgpr holding the byte selector of an odd scale dimension's v_perm fix-up (None without a scheme)."""
    return getattr(self, '_scalePermSelVgpr', None)

  @property
  def sharedVgprLROffset(self):
    if self.lr: return self.lr.sharedVgprLROffset
    return getattr(self, '_sharedVgprLROffset', [])

  @property
  def sharedVgprLROffsetSwap(self):
    if self.lr: return self.lr.sharedVgprLROffsetSwap
    return getattr(self, '_sharedVgprLROffsetSwap', [])

  def grOffsetVgpr(self, idx: int) -> int:
    """VGPR holding per-lane GR byte offset for load `idx` within a subtile."""
    return self.sharedVgprGROffset[idx]

  def grSubtileRegList(self, rowIdx: int):
    """RegList for subtile row `rowIdx` (soffset registers in M dimension).
    Row 0 returns an empty RegList (soffset=0)."""
    return self.localSubtilesRegister[rowIdx]

  def lrOffsetVgpr(self, idx: int) -> int:
    """VGPR holding per-lane LR byte offset for ds_read `idx` within a subtile."""
    return self.sharedVgprLROffset[idx]

  def lrSwapVgpr(self, idx: int) -> int:
    """VGPR holding the double-buffer swap offset for LR load `idx`."""
    return self.sharedVgprLROffsetSwap[idx]

  @property
  def numGROffsetVgprs(self) -> int:
    return len(self.sharedVgprGROffset)

  @property
  def numSubtileRows(self) -> int:
    """Number of perpendicular (M) subtile rows with distinct soffsets."""
    return len(self.localSubtilesRegister)

  @property
  def numLROffsetVgprs(self) -> int:
    return len(self.sharedVgprLROffset)

  @property
  def localSubtiles(self):
    """Empty — SubtileInfo objects not used by TileInfo emit."""
    return []

  @property
  def mxBlock(self):
    """Scale mxBlock from geometry."""
    return getattr(self, '_mxBlock', 0)

  @property
  def numLRTotal(self):
    return int((self.localSubtileGrid[0] * self.localSubtileGrid[1]) / self.loadRatioLR) if self.loadRatioLR else 0

  @property
  def vgprTileFactor(self):
    return 1.0

  def deallocVgprTileRegisters_legacy(self, writer, kernel):
    """Deallocate vgprTiles.
    TODO: Remove after full migration — temporary port from legacy TileInfo."""
    numMMATilesPerReg = max(1, int(1 // self.mmaTileRegCount))
    if isinstance(self.geometry, MXScaleTilePair):
      numMMATilesPerReg = 4  # mirror allocVgprTileRegisters_legacy override for scale tiles
    for i, vtiles in enumerate(self.vgprTiles):
      if i % numMMATilesPerReg != 0:
        continue
      if vtiles.regList.indices:
        vtiles.regList.pool.checkIn(vtiles.regList.indices[0])
    self.vgprTiles = []

  def __str__(self):
    return (f"TileInfo(tc={self.tc}, geometry={type(self.geometry).__name__}, "
            f"mmaTileShape={self.mmaTileShape}, "
            f"localMMATileGrid={self.localMMATileGrid}, "
            f"localSubtileGrid={self.localSubtileGrid})")

################################################################################
# Legacy subtile-based kernel classes (incremental migration in progress)
################################################################################

class RegisterTileInfo:
  """Holds a list of register indices for a single MMA tile slot."""
  tileSize: int = 0

  def __init__(self, pool, regType=RegisterType.Vgpr):
    self.regList = RegList(pool, regType)

  def append(self, val):
    self.regList.append(val)

  def index(self, val):
    return self.regList.index(val)

  def __iter__(self):
    for vals in self.regList:
      yield vals

  def __str__(self):
    return str(self.regList)


def _zeroRegRange(module, writer, tileInfo, firstReg, totalRegs, isAgpr):
  """Zero a contiguous register range using MFMA (16/inst) or WMMA (8/inst).

  Uses the last MFMA-sized chunk of the D range itself as the zero source:
  scalar-zero that chunk first, then use it as the A/B operand to MFMA-zero
  all preceding chunks. No external scratch VGPRs are needed.

  The A/B source is addressed via tileAlias so it lives in the same register
  file as the accumulator: VGPRs for WMMA / VGPR accumulation, AGPRs for AGPR
  accumulation (gfx90a+/CDNA MFMA can read A/B from AGPRs). Using vgpr() here
  unconditionally would read an unzeroed VGPR of the same index on the AGPR path
  and produce -nan.
  """
  useWmma = writer.states.asmCaps.get("HasWMMA_AccImmZero", False)
  tileAlias = vgpr if useWmma else (accvgpr if isAgpr else vgpr)
  tileCopyInst = VMovB32 if useWmma else (VAccvgprWrite if isAgpr else VMovB32)

  if useWmma:
    regsPerInst = 8
    instType, accType = InstType.INST_F32, InstType.INST_F32
    variant = [16, 16, 4, 1]
    acc2_kwargs = {"acc2_imm": 0}
  else:
    regsPerInst = 16
    instType, accType = InstType.INST_I8, InstType.INST_I32
    variant = [32, 32, 16, 1]
    acc2_kwargs = {"acc2": 0}

  numInst = totalRegs // regsPerInst
  # Scalar-zero the last full chunk (or the only chunk). When numInst > 1 this
  # chunk doubles as the MFMA zero-source for all preceding chunks, saving one
  # MFMA and avoiding any scratch allocation.
  lastChunkBase = firstReg + max(0, numInst - 1) * regsPerInst
  for i in range(min(regsPerInst, totalRegs)):
    module.add(tileCopyInst(dst=tileAlias(lastChunkBase + i), src=0,
                            comment="init%s zero-src v%u" % (tileInfo.tc, lastChunkBase + i)))
  if numInst > 1:
    # gfx1250 runs in expert scheduling mode, wait explicitly on the VALU dest.
    isGfx1250 = writer.states.archCaps.get("HasWmmaArbStallBit", False)
    if isGfx1250:
      module.add(SWaitAlu(va_vdst=0, comment="wait for vgpr writes before matrix inst"))
    else:
      module.add(SNop(waitState=1, comment="wait for vgpr before matrix inst"))
    # gfx1250: all initC MFMAs share the same A/B source, so enable matrix reuse
    # on all but the last (the last has no successor to reuse into).
    canReuse = useWmma and isGfx1250
    for i in range(numInst - 1):
      r = firstReg + i * regsPerInst
      reuseHint = {'reuseA': True, 'reuseB': True} if canReuse and i < numInst - 2 else {}
      module.add(MFMAInstruction(instType=instType, accType=accType,
                                 variant=variant, mfma1k=False,
                                 acc=tileAlias(r, regsPerInst),
                                 a=tileAlias(lastChunkBase, 2), b=tileAlias(lastChunkBase, 2),
                                 **acc2_kwargs, **reuseHint,
                                 comment="init%s: [%u:%u]"%(tileInfo.tc, r, r + regsPerInst - 1)))
  # Remainder registers (< regsPerInst) that don't fill a full MFMA
  for i in range(numInst * regsPerInst, totalRegs):
    module.add(tileCopyInst(dst=tileAlias(firstReg + i), src=0, comment="init%s"%(tileInfo.tc)))

def initVgprTilesToZero(writer, kernel, tileInfo):
  """Initialize vgprTiles to zero using MFMA for blocks of 16, scalar writes for remainder.

  Uses the last MFMA-chunk of D itself as the zero source (no external scratch needed).
  """
  module = Module()
  module.addComment0("Init %s vgprTiles to zero"%(tileInfo.tc))

  if not tileInfo.vgprTiles:
    return module

  # Group contiguous tiles by pool type (agpr vs vgpr) since D tiles can use both
  firstReg = tileInfo.vgprTiles[0].regList.indices[0]
  totalRegs = 0
  curPool = tileInfo.vgprTiles[0].regList.pool

  for tile in tileInfo.vgprTiles:
    pool = tile.regList.pool
    numRegs = len(tile.regList.indices)
    if pool != curPool:
      _zeroRegRange(module, writer, tileInfo, firstReg, totalRegs, curPool == writer.agprPool)
      firstReg = tile.regList.indices[0]
      totalRegs = numRegs
      curPool = pool
    else:
      totalRegs += numRegs

  _zeroRegRange(module, writer, tileInfo, firstReg, totalRegs, curPool == writer.agprPool)

  return module

# ---------------------------------------------------------------------------
# Pick the MXMFMAInstruction instType for the V_MFMA_SCALE_F32_<MxNxK>_F8F6F4
# family from kernel data types.
#
# The CBSZ/BLGP fields:
#       000 E4M3 (FP8)        010 E2M3 (FP6)        100 E2M1 (FP4)
#       001 E5M2 (BF8)        011 E3M2 (BF6)
#
# Returns None when DataType{A,B} aren't populated
# ---------------------------------------------------------------------------
def _selectF8F6F4InstType(kernel):
  pt = kernel.get("ProblemType")
  if pt is None:
    return None

  aType = pt.get("DataTypeA")
  bType = pt.get("DataTypeB")
  if aType is None or bType is None:
    raise RuntimeError(f"Unsupported data types for MFMA instruction: A = {aType}, B = {bType}\n")

  sourceSwap = bool(kernel.get("SourceSwap", False))
  if sourceSwap:
    aType, bType = bType, aType

  # Defensive: support MagicMock / minimal stubs that don't define predicates.
  def _pred(t, name):
    fn = getattr(t, name, None)
    return bool(fn()) if callable(fn) else False

  # Pure types
  aIsF8  = _pred(aType, "isFloat8")
  bIsF8  = _pred(bType, "isFloat8")
  if aIsF8 and bIsF8:
    return InstType.INST_F8

  aIsBF8 = _pred(aType, "isBFloat8")
  bIsBF8 = _pred(bType, "isBFloat8")
  if aIsBF8 and bIsBF8:
    return InstType.INST_BF8

  aIsF4  = _pred(aType, "isFloat4")
  bIsF4  = _pred(bType, "isFloat4")
  if aIsF4 and bIsF4:
    return InstType.INST_F4

  aIsF6  = _pred(aType, "isFloat6")
  bIsF6  = _pred(bType, "isFloat6")
  aIsBF6 = _pred(aType, "isBFloat6")
  bIsBF6 = _pred(bType, "isBFloat6")
  if aIsF6 and bIsF6:
    return InstType.INST_F6
  if aIsBF6 and bIsBF6:
    return InstType.INST_BF6
  if aIsF6 and bIsBF6:
    return InstType.INST_F6_B6
  if aIsBF6 and bIsF6:
    return InstType.INST_B6_F6

  # Mixed FP8/BF8 (8-bit only)
  if aIsF8 and bIsBF8:
    return InstType.INST_F8_BF8

  if aIsBF8 and bIsF8:
    return InstType.INST_BF8_F8

  # Mixed F8 and F4
  if aIsF8 and bIsF4:
    return InstType.INST_F8_F4

  if aIsF4 and bIsF8:
    return InstType.INST_F4_F8

  # Mixed BF8 and F4
  if aIsBF8 and bIsF4:
    return InstType.INST_B8_F4

  if aIsF4 and bIsBF8:
    return InstType.INST_F4_B8

  raise RuntimeError(f"Unsupported data types for MFMA instruction: A = {aType}, B = {bType}\n")


##################################################
# Subroutine to generate MMA Instruction
# Given RegisterTileInfo inputs for A,B,C,D operands
# emit corresponding mfma instruction
#
def emitMfmaInstruction(writer, kernel, vgprTileA, vgprTileB, vgprTileC, vgprTileD, scaleAVgpr=-1, scaleBVgpr=-1, scaleAsel=-1, scaleBsel=-1, comment = ""):
  module = Module()

  vgprAStart = vgprTileA.regList.indices[0]
  vgprBStart = vgprTileB.regList.indices[0]
  vgprCStart = vgprTileC.regList.indices[0]
  vgprDStart = vgprTileD.regList.indices[0]

  opASize = len(vgprTileA.regList.indices)
  opBSize = len(vgprTileB.regList.indices)
  opCSize = len(vgprTileC.regList.indices)
  opDSize = len(vgprTileD.regList.indices)

  # For subtile kernels with agpr overflow, D/C tiles that spilled to the vgpr
  # pool must use vgpr() in the MFMA operands, not accvgpr().
  dIsVgpr = (vgprTileD.regList.pool == writer.vgprPool)
  cIsVgpr = (vgprTileC.regList.pool == writer.vgprPool)
  dAccAlias = vgpr if (dIsVgpr or kernel["MIArchVgpr"]) else accvgpr
  cAccAlias = vgpr if (cIsVgpr or kernel["MIArchVgpr"]) else accvgpr

  aOperand = vgpr(vgprBStart,opBSize) if kernel["SourceSwap"] else vgpr(vgprAStart,opASize)
  bOperand = vgpr(vgprAStart,opASize) if kernel["SourceSwap"] else vgpr(vgprBStart,opBSize)

  miK = kernel["MatrixInstK"]

  if miK == 128:
    # MX FP4: 16x16x128
    mxInstType = _selectF8F6F4InstType(kernel)
    if scaleAVgpr >= 0 and scaleBVgpr >= 0:
      # Use actual loaded scale VGPRs
      module.add(MXMFMAInstruction(instType=mxInstType, accType=InstType.INST_F32, variant=[16,16,miK,1], \
                                   acc=dAccAlias(vgprDStart,opDSize), \
                                   a=aOperand, \
                                   b=bOperand, \
                                   acc2=cAccAlias(vgprCStart,opCSize), \
                                   mxsa=vgpr(scaleAVgpr), mxsb=vgpr(scaleBVgpr), \
                                   vop3=VOP3PModifiers(op_sel=[scaleAsel%2, scaleBsel%2], op_sel_hi=[(scaleAsel>>1)%2, (scaleBsel>>1)%2]), \
                                   comment=comment))
    else:
      # Fallback: use unit scale VGPR pre-initialized to 0x7f7f7f7f (scale=1.0 E8M0).
      # Initialized once in mainLoop() before emitMainAndExitLoops() — VMovB32 cannot live here
      # because InstructionScheduler drops non-MFMA instructions from the MFMA module.
      unitScaleVgpr = kernel.get("_subtileUnitScaleVgpr", -1)
      assert unitScaleVgpr >= 0, \
          "emitMfmaInstruction: plain FP8 fallback requires _subtileUnitScaleVgpr in kernel dict"
      module.add(MXMFMAInstruction(instType=mxInstType, accType=InstType.INST_F32, variant=[16,16,miK,1], \
                                   acc=dAccAlias(vgprDStart,opDSize), \
                                   a=aOperand, \
                                   b=bOperand, \
                                   acc2=cAccAlias(vgprCStart,opCSize), \
                                   mxsa=vgpr(unitScaleVgpr), mxsb=vgpr(unitScaleVgpr), \
                                   comment=comment))
  else:
    # BF16: 16x16x32
    module.add(MFMAInstruction(instType=InstType.INST_BF16, accType=InstType.INST_F32, variant=[16,16,miK,1], mfma1k=False, \
                               acc=dAccAlias(vgprDStart,opDSize), \
                               a=aOperand, \
                               b=bOperand, \
                               acc2=cAccAlias(vgprCStart,opCSize), \
                               comment=comment))

  return module


##################################################
# Subroutine entry point for preloop
#
# We will need to support different PGR values
# We will need to support different PLR values
#
def preLoop(writer, kernel):
  module = Module()
  module.addComment("")
  module.addComment("")
  pgr = kernel["PrefetchGlobalRead"]
  plr = kernel["PrefetchLocalRead"]
  module.addComment0("REMOVE WHEN IMPLEMNTED: Placeholder for subtile based Preloop code with PGR=%u"%pgr)

  # Just sample impl, we can also interleave A/B loads
  for i in range(pgr):
    module.addComment0("Emitting %u-th set of GRs"%i)
    for tc in splatFirst(kernel, ("A", "B", "MXSA", "MXSB")):
      if tc.startswith("MXS"):
        module.add(globalReadDoScaleSubtile(tc[3], writer, kernel))
      else:
        module.add(globalReadDoSubtile(tc, writer, kernel))
    module.addComment("Add appropriate GR offset swap logic")
  module.addComment("")

  for i in range(plr):
    module.addComment("Add correct waits..")
    module.addComment0("Emitting LR to read data loaded by %u-th set of GRs"%(i))
    module.add(localReadDoSubtile('A', writer, kernel))
    module.add(localReadDoSubtile('B', writer, kernel))
    # Scale LR in preloop
    module.add(localReadDoScaleSubtile('A', writer, kernel))
    module.add(localReadDoScaleSubtile('B', writer, kernel))
    module.addComment("Add appropriate LR offset swap logic")

  module.addComment("")
  return module

##################################################
# Subroutine entry point for main loop
#
#
def _emitMultiDUTailSrdRewind(writer, kernel, numUnroll, tiA, tiB, scaleTiA, scaleTiB,
                              mainIterSgpr):
  """Multi-DU (PGR=1) partial-macro-tile fix for the subtile path.

  With PrefetchGlobalRead=1 the unroll loop prefetches one macro-DU iteration
  ahead, so after the last main iteration every GR SRD (A, B and, when present,
  the MX scale SRDs MXSA/MXSB) sits one macro-DU increment *past* the start of
  the partial last macro tile. The legacy `setTailSrd` rewind that compensates
  for this lives in `KernelWriterAssembly.calculateLoopNumIter` but is only
  emitted under `SuppressNoLoadLoop`, which the subtile path does not use.
  Without it the partial tail reads the wrong global-K window for both data and
  scale (silently wrong results when K % _ScaleDepthU == 128 with >=1 main iter).

  Undo exactly one per-macro-iteration GR advance on each SRD. On this branch the
  per-macro-iteration advance is what the multi-DU GR_INC pass emits as one
  GRIncOp per (tensor, uid): `numUnroll[tensor]` increments per tensor, each of
  `loopDepthUBytes` for data (SubtileGREmit._emitGRPtrUpdate_TLU0) and of
  `lrSubtileSize*lrGlobalSubtileGrid[1]` for scale (SubtileScaleEmit.emitScaleGRPtrUpdate).
  So the rewind is numUnroll[tensor] * (per-inc bytes). Verified by codegen + a
  runtime SrdX-AddressX probe: each of the four SRDs is over-advanced by exactly
  one macro-DU (256B for the MT256x256 MXFP8 repro).

  Gated at runtime on this workgroup having actually run >=1 main macro iteration.
  The gate is the *per-WG* main-iter count (`mainIterSgpr`, a snapshot of
  `OrigLoopCounter` taken before `calculateLoopNumIter(-1)` repurposes it to 0),
  NOT the global `SizesSum`. Under StreamK each WG is assigned a different local
  K-slice, so a WG that gets only the partial final macro tile runs 0 main
  iterations and its SRD is never over-advanced; gating on the per-WG count
  rewinds exactly those WGs that incurred the over-advance and leaves the
  tail-only WGs alone. (The legacy `setTailSrd` gates the same way, on per-WG
  `OrigLoopCounter == 0`.) For data-parallel (one WG per tile, full K) the per-WG
  count equals K // _ScaleDepthU, so tail-only (K < _ScaleDepthU) has count 0 and
  skips the rewind. Even-K (K % _ScaleDepthU == 0) never reaches here (tail loop
  skipped). Single-DU never reaches here (not _is_multi_du()).
  """
  module = Module("MultiDU tail SRD rewind (partial macro tile)")
  scaleInc = lambda ti: int(ti.lrSubtileSize * ti.lrGlobalSubtileGrid[1])
  dataInc = lambda ti: int(ti.loopDepthUBytes) * (
      int(ti.mmaTileShape[0]) if ti.isPreShuffled else 1)
  incs = [("A", int(numUnroll.get('A', 1)) * dataInc(tiA)),
          ("B", int(numUnroll.get('B', 1)) * dataInc(tiB))]
  if scaleTiA is not None:
    incs.append(("MXSA", int(numUnroll.get('SA', 1)) * scaleInc(scaleTiA)))
  if scaleTiB is not None:
    incs.append(("MXSB", int(numUnroll.get('SB', 1)) * scaleInc(scaleTiB)))
  module.addComment0(
      "Undo the PGR=1 prefetch over-advance of one macro-DU on the data/scale "
      "GR SRDs for the partial last macro tile (only for WGs that ran a main "
      "iter; per-WG count is StreamK-safe).")
  with writer.allocTmpSgpr(1) as tmpSgprRes:
    gate = tmpSgprRes.idx
    for tc, inc in incs:
      if inc == 0:
        continue
      # SSubU32 below clobbers SCC, so re-issue the compare for each SRD.
      module.add(SCmpEQU32(src0=sgpr(mainIterSgpr), src1=0,
                           comment=f"{tc}: this WG ran no main macro-iter?"))
      module.add(SCSelectB32(dst=sgpr(gate), src0=0, src1=inc,
                             comment=f"{tc}: rewind = 0 if no main iter else {inc}"))
      module.add(SSubU32(dst=sgpr(f"Srd{tc}+0"), src0=sgpr(f"Srd{tc}+0"), src1=sgpr(gate),
                         comment=f"{tc}: undo prefetch over-advance (lo)"))
      module.add(SSubBU32(dst=sgpr(f"Srd{tc}+1"), src0=sgpr(f"Srd{tc}+1"), src1=0,
                          comment=f"{tc}: borrow (hi)"))
  return module


def _emitDualPeriodTailScalePhase(writer, kernel, unrollIdx, scaleTiA, scaleTiB):
  """Point the tail's scale DTL write at the half the tail reads from.

  A dual-period scale epoch spans two data DepthU iterations, so the scale
  stream takes one double-buffer step per two data steps while the local
  reads take one per epoch they consume.  The two stay in phase while the
  epoch count is whole: each exit path that reads an epoch also swaps both
  halves.  A residual tail after an odd number of complete data-DUs breaks
  that -- it re-enters mid-epoch, leaving the GR write half one step behind
  the half its own local reads will take.  Swap the write half so the tail's
  scale load lands where the tail reads it.  After an even number of
  complete data-DUs the two halves already agree.

  The scale SRDs need no correction: with one epoch seeded in the preloop,
  the increments the kernel has executed by here name exactly the epoch the
  tail starts in, and num_records has shrunk in lock-step with them.

  The completed-DepthU parity is bit log2(DepthU) of global K.  The tail is
  the final global K interval under both data-parallel and StreamK execution,
  and StreamK starts every workgroup on a whole epoch (skKGranularity), so
  global K parity equals the parity of this workgroup's DU count.
  """
  assert kernel["DepthU"] > 0 and \
      kernel["DepthU"] & (kernel["DepthU"] - 1) == 0, \
      "dual-period tail scale phase requires a power-of-two DepthU"

  module = Module("Dual-period tail scale buffer phase")
  aligned = Label("SubtileTailScalePhased", "")
  phaseBit = kernel["DepthU"].bit_length() - 1
  module.add(SBitcmp1B32(
      src0=sgpr(f"SizesSum+{unrollIdx}"),
      src1=phaseBit,
      comment="dual-period tail: test completed-DepthU parity for scale LDS"))
  module.add(SCBranchSCC0(
      labelName=aligned.getLabelName(),
      comment="even completed DepthU count: scale LDS halves already in phase"))

  for ti in (scaleTiA, scaleTiB):
    if ti is None:
      continue
    module.add(emitScaleGRLDSSwap(ti, writer, kernel))

  module.add(aligned)
  return module


def mainLoop(writer, kernel):
  module = Module()
  tensorParametersA = writer.tPA
  tensorParametersB = writer.tPB

  pgr = kernel["PrefetchGlobalRead"]
  assert pgr in (0, 1, 2), "SubtileBasedKernel only supports PGR=0, PGR=1, and PGR=2, got PGR=%d" % pgr

  tiA = writer.states.a.tileInfo
  tiB = writer.states.b.tileInfo
  scaleTiA = writer.states.mxsa.tileInfo if kernel["ProblemType"].get("MXBlockA", 0) else None
  scaleTiB = writer.states.mxsb.tileInfo if kernel["ProblemType"].get("MXBlockB", 0) else None

  lrAGran = ReadGranularity(mn=1, k=1)
  lrBGran = ReadGranularity(mn=1, k=1)
  # A K-window split spreads grKWindowSplit consecutive K windows over the
  # fetch group, so one GR round covers that many windows' worth of subIterK
  # even though a wave issues only its own.
  grMNA, grKA = tiA.subtileShape[0], tiA.subtileShape[1] * int(tiA.grKWindowSplit)
  grMNB, grKB = tiB.subtileShape[0], tiB.subtileShape[1] * int(tiB.grKWindowSplit)
  # TDM: one tensor_load_to_lds covers the full localMMATileGrid.
  if kernel.get("enableTDMA", False):
    grAGran = ReadGranularity(mn=tiA.localMMATileGrid[0], k=tiA.localMMATileGrid[1])
  else:
    grAGran = ReadGranularity(mn=grMNA, k=grKA) if tiA.loadRatioGR <= 1.0 else ReadGranularity(mn=2*grMNA, k=grKA)
  if kernel.get("enableTDMB", False):
    grBGran = ReadGranularity(mn=tiB.localMMATileGrid[0], k=tiB.localMMATileGrid[1])
  else:
    grBGran = ReadGranularity(mn=grMNB, k=grKB) if tiB.loadRatioGR <= 1.0 else ReadGranularity(mn=2*grMNB, k=grKB)
  # A paired fp6 operand copies a slot of every tile in one atom per wave.
  if tiA.fp6Paired:
    grAGran = ReadGranularity(mn=tiA.localMMATileGrid[0], k=tiA.fp6PairKSteps)
  if tiB.fp6Paired:
    grBGran = ReadGranularity(mn=tiB.localMMATileGrid[0], k=tiB.fp6PairKSteps)
  # Cacheline images load by cacheline rather than by K step.
  if tiA.isCachelineImages:
    grAGran = CachelineReadGranularity(mn=grAGran.mn, k=1, imageKRanges=tuple(tiA.cachelineKRanges))
  if tiB.isCachelineImages:
    grBGran = CachelineReadGranularity(mn=grBGran.mn, k=1, imageKRanges=tuple(tiB.cachelineKRanges))
  def _scaleLRGran(ti):
    return ReadGranularity(mn=scaleLocalReadTiles(ti.oddTileScale, ti.lrSubtileShape[0]), k=ti.lrSubtileShape[1])
  lrSAGran = _scaleLRGran(scaleTiA) if scaleTiA else None
  lrSBGran = _scaleLRGran(scaleTiB) if scaleTiB else None
  grSAGran = ReadGranularity(mn=scaleTiA.localMMATileGrid[0], k=scaleTiA.localMMATileGrid[1]) if scaleTiA else None
  grSBGran = ReadGranularity(mn=scaleTiB.localMMATileGrid[0], k=scaleTiB.localMMATileGrid[1]) if scaleTiB else None

  schedulerPgr = pgr
  # PrefetchLocalRead selects operand VGPR double-buffering (plr=1) vs a single
  # operand set (plr=0). plr=0 uses the single-partition LR placement, so it
  # pins a single partition (like pgr=0). This enables PGR2+PLR0 (prefetch
  # global reads two DUs deep into LDS with one operand set), matching the
  # non-subtile F8 MT256x256 register profile so large MTs fit in 256 VGPRs.
  #
  # The dual-period path pins a plr=0 base and overlays its own partition-directed
  # prefetch, so it never consults the solution's PrefetchLocalRead -- exactly as
  # ForceUnrollSubIter pins numItersPLR/numVgprBuffer in the non-subtile path.
  # Every other subtile kernel keeps the legacy derivation
  # (plr = 0 if pgr == 0 else 1, selected by plr=-1): honouring an explicit
  # PrefetchLocalRead=1 on a pgr=0 kernel would double-buffer operands that used
  # to share one set, which overflows the VGPR budget on wide tiles
  # (e.g. BBS MT496x64 MIWaveTile [31,1] needs 256).
  schedulerPlr = 0 if kernel.get("_DualPeriodMXFP8") else -1

  M = tiA.localMMATileGrid[0]
  N = tiB.localMMATileGrid[0]

  # Partition-directed PLR for the MT256x256 DU128 dual-period MXFP8 subtile
  # kernel.  Each compute partition local-reads the operands needed by the NEXT
  # partition (rather than the next K slot), with the A/B operand VGPRs
  # double-buffered and an n-major (c00,c01,c10,c11) partition traversal.
  #
  # This is selected purely from the solution parameters: the dual-period MXFP8
  # path (gfx950, MXFP8, PGR2, HostPreSwizzle scales, DepthU=128 -> ScaleReuse>=2)
  # on a plr=0 base.  No other subtile configuration enables it, so the behavior
  # of every non-MXFP8 / non-dual-period subtile kernel is unchanged.
  schedulerDoubleBuffer = ()
  schedulerPartitionPrefetch = bool(kernel.get("_DualPeriodMXFP8"))
  schedulerPartitionOrder = "m-major"
  forcedPartition = None
  if schedulerPartitionPrefetch:
      schedulerPartitionOrder = "n-major"
      schedulerDoubleBuffer = ('A', 'B')
      # Split the wave's MFMA-tile grid in half along each dim -> a 2x2 partition
      # grid (8x4 -> 4x2 for the 8-wave MI, 8x8 -> 4x4 for the 4-wave MI).
      #
      # The half is rounded UP to the local-read granularity mn so that the
      # split is always into an EVEN number of partitions -- the prefetch cycle
      # is 2-coloured by partition-index parity and an odd cycle would make the
      # last partition prefetch into the set it is still reading.  See
      # MFMASchedulerConfig._even_split_size.
      mnM = max(1, int(lrSAGran.mn) if lrSAGran else 1)
      mnN = max(1, int(lrSBGran.mn) if lrSBGran else 1)
      forcedPartition = (MFMASchedulerConfig._even_split_size(M, mnM),
                         MFMASchedulerConfig._even_split_size(N, mnN))

  # A wave group stacked along one axis splits each atom on that axis over
  # several cooperative buffer loads.  The half-disjoint plan balances those loads.
  grLoadsPerAtom = {}
  if schedulerPartitionPrefetch:
    for tc, ti, gran, tiles in (('A', tiA, grAGran, M), ('B', tiB, grBGran, N)):
      atoms = ceilDivide(tiles, max(1, int(gran.mn)))
      if atoms and ti.numGRTotal and ti.numGRTotal % atoms == 0:
        grLoadsPerAtom[tc] = ti.numGRTotal // atoms

  vgprBudget = writer.states.regCaps["MaxVgpr"]
  vgprUsed = writer.vgprPool.size() - writer.vgprPool.available()
  singlePartition = ((pgr == 0) or (schedulerPlr == 0)) \
      and not schedulerPartitionPrefetch
  if forcedPartition is not None:
      candidates = [forcedPartition]
  else:
      candidates = [(M, N)] if singlePartition else MFMASchedulerConfig.get_partition_candidates(tiA, tiB)
  # A K-step ring runs one partition, so a whole tile over the VGPR budget is
  # a register overflow.
  if tiA.kRingSlots or tiB.kRingSlots:
      candidates = [(M, N)]
  # Block scheduling cuts the tile into blocks that each run a whole K reduction
  # and then store while the next block's MFMAs are still issuing. Partitioning
  # is otherwise a VGPR-pressure escape valve whose full-size candidate always
  # fits and always wins, so these tiles ask for a floor instead.
  #
  # Only the tail is partitioned: the mainloop keeps the one-partition candidate
  # and comes out identical to baseline, while the tail gets its own VGPR tile
  # layout and reuses the registers the mainloop held for B. MT>256x256 is out
  # because it stores by lending, which stages nothing.
  #
  # The resulting grid on MT256x256, where M and N are 8 MFMA tiles each:
  #
  #       N ->  0,1    2,3    4,5    6,7       sizeN = 2: the MX scale read
  #   M 0..3  |  s0  |  s1  |  s2  |  s3  |    granularity forbids narrower
  #   | 4..7  |  s4  |  s5  |  s6  |  s7  |    sizeM = 4: 2 does not assemble
  #   v                                        (tile assignment diverges)
  #
  # The M split is what makes the grid finer than N alone can. It is not free:
  # A and scale-A become partition-varying, so their LDS reads are re-issued per
  # partition.
  blockSched = plsinBlockSchedTile(kernel)
  minParts = 4 if blockSched else 1
  wider = []
  if minParts > 1 and pgr != 0:
    def _stageable(sizeM, sizeN):
      return sizeM == M and N % sizeN == 0 and ceilDivide(N, sizeN) >= minParts
    wider = [c for c in candidates if _stageable(*c)]
  lendStore = kernel["MacroTile0"] > 256 or kernel["MacroTile1"] > 256
  tailOwnTiles = bool(wider) and not lendStore
  tailPartitionSizeN = wider[0][1] if tailOwnTiles else 0
  tailPartitionSizeM = (4 if blockSched else 0) if tailOwnTiles else 0
  # An uneven M split is worse than none: _plsinStagedStoreCount requires
  # uniform partition sizes, so the kernel would lose the N-only staging it has
  # today and get nothing back.
  if tailPartitionSizeM and M % tailPartitionSizeM != 0:
      tailPartitionSizeM = 0
  if wider and not tailOwnTiles:
      candidates = wider
  # Odd-tile scale dimensions read by aligned group dwords ("perm", "modtile";
  # decided per kernel, states.oddScaleScheme).  A schedule serves such a
  # dimension or it does not (LogicalScheduler.scaleSchemeUnserved); one that
  # does not is not a candidate.
  scaleModeOf = {t: ti.scaleMode for t, ti in (('SA', scaleTiA), ('SB', scaleTiB))
                 if ti is not None and ti.oddTileScale}
  groupReadTensors = tuple(t for t in ('SA', 'SB') if t in scaleModeOf)
  # These schemes read one aligned dword per tile pair, so a partition boundary
  # must not split a pair: only cuts at an even tile are tried.  The
  # dual-period schedule reads the scales of a dimension as one event whatever
  # the partitioning, so it keeps its forced split.  Otherwise the candidates
  # of a partitioned dimension of n tiles are, in this order:
  #   - the whole dimension;
  #   - the cuts in two at an even tile with the larger piece first, from the
  #     most balanced one (the smallest first piece of at least half the
  #     dimension) up.  The first that fits is taken, so the cut is the most
  #     balanced one the registers allow, the same for a Stream-K and a
  #     GlobalSplitU kernel wherever it fits both: 13 tiles are 8 + 5, 9 are
  #     6 + 3.  (A smaller last piece measured about 2% slower on 13 and 9
  #     tiles and no faster elsewhere.)
  # Pieces are multiples of the global-read width, as for every odd dimension
  # (MFMASchedulerConfig._normalize_partition_sizes aligns a size).
  #   "modtile": the pairs need no fix-up; the mod tile is in the last piece.
  #   "perm": every piece but the last also reads the dword of the group
  #     behind it (LogicalScheduler._attach_scale_fix_ops).
  # The candidates built above cut one dimension, the larger one
  # (MFMASchedulerConfig.get_partition_candidates), and keep the other whole:
  # at most one of the two iterations below finds cuts and rebuilds the list,
  # with the whole other dimension.  The block-scheduling filter of the
  # candidates (wider) is for the MXFP4 subtile path, which has no odd scale
  # dimension (oddScaleSchemeRefusal), so no filtered list is rebuilt here.
  cutDim = None
  if forcedPartition is None and len(candidates) > 1:
    for t_, idx_, full_ in (('SA', 0, M), ('SB', 1, N)):
      if t_ in scaleModeOf and any(c[idx_] != full_ for c in candidates):
        cutDim = (t_, idx_)
        other_ = candidates[0][1 - idx_]
        sizes_ = [full_] + [s_ for s_ in range(1, full_) if s_ % SCALE_SUBTILES_PER_GROUP == 0 and 2 * s_ >= full_]
        candidates = [((s_, other_) if idx_ == 0 else (other_, s_)) for s_ in sizes_]

  def buildSchedule(partSizeM, partSizeN):
    hasTDM = bool(kernel.get("enableTDMA")) and bool(kernel.get("enableTDMB"))
    grPlacement = (GRPlacementStrategy.BUNCHED if hasTDM
                   else GRPlacementStrategy.SPREAD)
    cfg = MFMASchedulerConfig(
        numMFMATilesM=M,
        numMFMATilesN=N,
        numSubIterK=tiA.localMMATileGrid[1],
        lrA=lrAGran,
        lrB=lrBGran,
        grA=grAGran,
        grB=grBGran,
        lrSA=lrSAGran,
        lrSB=lrSBGran,
        grSA=grSAGran,
        grSB=grSBGran,
        partitionSizeM=partSizeM,
        partitionSizeN=partSizeN,
        pgr=schedulerPgr,
        kRing={t: ti.kRingSlots for t, ti in (('A', tiA), ('B', tiB)) if ti.kRingSlots} or None,
        plr=schedulerPlr,
        doubleBufferTensors=schedulerDoubleBuffer,
        prefetchNextPartition=schedulerPartitionPrefetch,
        uniformPgrEpoch=(schedulerPartitionPrefetch and schedulerPgr == 2),
        grLoadsPerAtom=grLoadsPerAtom,
        partitionOrder=schedulerPartitionOrder,
        grPlacement=grPlacement,
        pgl=kernel.get("PrefetchGL2", 0),
        scaleReuse=(kernel.get("_ScaleReuseA", 1)
                    if kernel.get("_DualPeriodMXFP8") else 1),
        blockSched=blockSched,
        isMxf4Subtile=isMxf4SubtilePath(kernel),
        tailOwnTiles=tailOwnTiles,
        tailPartitionSizeN=tailPartitionSizeN,
        tailPartitionSizeM=tailPartitionSizeM,
        scalePermTensors=tuple(t for t in groupReadTensors if scaleModeOf[t] == "perm"),
        scaleModTensors=tuple(t for t in groupReadTensors if scaleModeOf[t] == "modtile"),
    )

    scheduler = LogicalScheduler(cfg)
    scheduler.build()
    return scheduler

  # What a partition has to fit: the loop's tiles and, for a kernel with an
  # odd scale dimension, what the kernel takes on top of them while the loop
  # still holds them: the scratch of the tail's iteration count
  # (KernelWriterAssembly.tailLoopNumIterVgprs; emitted below when the kernel
  # has a tail loop).  A partition that fits the tiles exactly would overflow
  # the kernel there.  Kernels without an odd scale dimension are searched on
  # the tiles alone (tailScratch is 0).
  tailScratch = writer.tailLoopNumIterVgprs(kernel) if groupReadTensors else 0

  def fitsBudget(scheduler):
    return vgprUsed + scheduler.getNumVgpr(tiA, tiB, scaleTiA, scaleTiB) + tailScratch <= vgprBudget

  # The first candidate that fits the registers; the last one built when none
  # does (the register overflow is then reported where it happens).
  scheduler, chosen, fits, refused = None, None, False, []
  # Candidates whose dual-period main loop has no half-disjoint schedule.
  refusals = []
  for partSizeM, partSizeN in candidates:
    try:
      candidate = buildSchedule(partSizeM, partSizeN)
    except HalfDisjointPlanRefused as refusal:
      refusals.append(f"partition {partSizeM}x{partSizeN}: {refusal}")
      continue
    if candidate.scaleSchemeUnserved:
      refused.append("%r x %r: its scale reads do not serve %s" % (
          partSizeM, partSizeN, ", ".join("\"%s\" on %s" % (scaleModeOf[t], t) for t in sorted(candidate.scaleSchemeUnserved))))
      continue
    scheduler, chosen = candidate, (partSizeM, partSizeN)
    if fitsBudget(scheduler):
      fits = True
      break
    refused.append("%r x %r: %d vgprs%s, %d available" % (
        partSizeM, partSizeN, scheduler.getNumVgpr(tiA, tiB, scaleTiA, scaleTiB),
        " + %d for the tail's iteration count" % tailScratch if tailScratch else "", vgprBudget - vgprUsed))
  # A half-disjoint dual-period main loop has no fallback.  getSourceFileString
  # turns the RuntimeError into a codegen failure: tuning drops the kernel, and
  # a library build stops unless it is error tolerant.
  if scheduler is None and refusals:
    raise RuntimeError(
        "%s: no dual-period MXFP8 partition candidate has a half-disjoint schedule (%s)"
        % (writer.states.kernelName, "; ".join(refusals)))
  if scheduler is None or (cutDim is not None and not fits):
    # No partition for the scale scheme decided for this kernel; the kernel is
    # not generated with another scheme.  When a schedule serves the scheme
    # and only the registers do not suffice, the kernel is dropped as any
    # kernel that overflows its registers is (error code -2).  When no
    # schedule serves the scheme at all, registers are not the reason: a hard
    # error.
    error = OddScaleSchemeError if scheduler is None else OddScaleResourceError
    raise error(
        "%s: no partition of the %ux%u MFMA tiles per wave serves the odd-tile scale scheme (%s); tried %s"
        % (writer.states.kernelName, M, N,
           ", ".join("\"%s\" on %s" % (scaleModeOf[t], t) for t in groupReadTensors) or "none",
           "; ".join(refused)))
  # What was chosen and what was passed over on the way, for whoever asks why
  # a kernel has the cut it has (a passed-over candidate leaves no other trace).
  writer.states.subtilePartition = chosen
  writer.states.subtilePartitionsPassedOver = tuple(refused)
  for dim, ti in enumerate((scaleTiA, scaleTiB)):
    if ti is None:
      continue
    if ti.scaleMode == "modtile":
      # The ownership is realised in the global-read rows by one path only.
      # Which path a kernel takes is refused up front where its parameters
      # decide it (SubtileScaleEmit._modTileRefusal); this is the emitted
      # code agreeing with that.
      if dim not in writer.states.modTileGlobalReadDims:
        raise OddScaleSchemeError("%s: \"modtile\" on dimension %d, but its global read does not follow the ownership"
                                  % (writer.states.kernelName, dim))
  scheduler.allocVgprTiles(writer, tiA, tiB,
                           scaleTileInfoA=scaleTiA, scaleTileInfoB=scaleTiB)
  dtileInfo = writer.states.d.tileInfo

  # For plain FP8 (miK=128, no MX scale): allocate a unit scale VGPR and initialize
  # it once here, before the loop. emitMfmaInstruction will reference it via kernel dict.
  miK = kernel["MatrixInstK"]
  unitScaleVgpr = -1
  # The plain-FP8 MFMA fallback (emitMfmaInstruction) substitutes a unit scale
  # for BOTH operands whenever either real scale VGPR is missing, so the unit
  # scale must be allocated whenever either operand is unscaled (including the
  # asymmetric mixed-scale case where one of A/B has an MX scale and the other
  # does not). Requiring both unscaled would leave the fallback asserting on a
  # missing _subtileUnitScaleVgpr.
  if miK == 128 and (scaleTiA is None or scaleTiB is None):
      unitScaleVgpr = writer.vgprPool.checkOut(1)
      module.add(VMovB32(dst=vgpr(unitScaleVgpr), src=hex(0x7f7f7f7f),
                         comment="unit scale=1.0 (E8M0) for plain FP8 MFMA"))
      kernel["_subtileUnitScaleVgpr"] = unitScaleVgpr
  scheduler.populate_instructions(
      writer, kernel,
      tileInfoA=tiA, tileInfoB=tiB, dtileInfo=dtileInfo,
      scaleTileInfoA=scaleTiA, scaleTileInfoB=scaleTiB,
      tensorParametersA=tensorParametersA,
      tensorParametersB=tensorParametersB)
  # gfx1250: enable expert scheduling mode and disable WMMA arb stall
  # before entering the mainloop / any wmma issue.
  if writer.states.archCaps.get("HasWmmaArbStallBit", False):
    module.add(SNop(waitState=0, comment="nop before SSetReg"))
    module.add(SSetRegIMM32B32(dst=HWRegContainer(reg="26", value=[0, 2]),
                               src=2,
                               comment="enable expert scheduling mode"))
    module.add(SNop(waitState=0, comment="nop after SSetReg"))

  module.add(scheduler.emitMainAndExitLoops(writer, kernel, tensorParametersA, tensorParametersB))

  # gfx1250: disable expert scheduling mode after NLL.
  if writer.states.archCaps.get("HasWmmaArbStallBit", False):
    module.add(SNop(waitState=0, comment="nop before SSetReg"))
    module.add(SSetRegIMM32B32(dst=HWRegContainer(reg="26", value=[0, 2]),
                               src=0,
                               comment="disable expert scheduling mode"))
    module.add(SNop(waitState=0, comment="nop after SSetReg"))

  # Wrap the tail loop with the runtime K%DU counter setup and skip branch,
  # mirroring the legacy KernelWriter pattern (KernelWriter.py:5237 / 5618).
  if not kernel["NoTailLoop"]:
    # Multi-DU (PGR=1) partial-macro-tile fix: undo the prefetch over-advance of
    # the data/scale GR SRDs before the tail loop. Gated to the explicit multi-DU
    # path (scheduler._is_multi_du()) so single-DU stays byte-identical; the per-WG
    # runtime gate inside skips it for WGs that ran no main iter, and even-K skips
    # the whole tail loop at runtime, keeping their output unchanged.
    needTailSrdRewind = scheduler._is_multi_du() and pgr == 1
    with ExitStack() as srdRewindStack:
      mainIterSgpr = None
      if needTailSrdRewind:
        # OrigLoopCounter currently holds this WG's main macro-iteration count
        # (per-WG: under StreamK it is localEnd-localStart minus the partial tail
        # iter, set in the unroll-loop calculateLoopNumIter). The
        # calculateLoopNumIter(-1) below repurposes OrigLoopCounter to 0
        # (KernelWriterAssembly.py) before the rewind runs, so snapshot it now
        # into a tmp SGPR that lives until the rewind is emitted.
        mainIterRes = srdRewindStack.enter_context(writer.allocTmpSgpr(1))
        mainIterSgpr = mainIterRes.idx
        module.add(SMovB32(dst=sgpr(mainIterSgpr), src=sgpr("OrigLoopCounter"),
                           comment="snapshot per-WG main macro-iter count (StreamK-safe SRD-rewind gate) before it is zeroed"))
      module.add(writer.calculateLoopNumIter(
          kernel, tensorParametersA, tensorParametersB, -1))
      # Tighten Srd{A,B}+2 OOB limit using the K remainder just computed
      # (no-op outside UseSubtileImpl A/B). Needed for bf16 (boundary DTL
      # load) and fp4 (regular tail-loop dwordx4 must see the actual K_rem
      # to avoid pulling stale OOB-zeroed dwords into LDS).
      module.add(writer.computeTailLoopSrdLimit(
          kernel, [tensorParametersA, tensorParametersB]))
      # MX scale operands: SrdMXS{A,B}+2 tightened with K_pad=256 (host scale
      # re-scatter granularity from DataInitialization.cpp::rearrangePaddedMXScaleLayout).
      # No-op when DepthU<=256 since host padding alone already covers K_rem.
      mxScaleTPs = []
      if kernel["ProblemType"].get("MXBlockA", 0) > 0 and "MX" in tensorParametersA:
        mxScaleTPs.append(tensorParametersA["MX"])
      if kernel["ProblemType"].get("MXBlockB", 0) > 0 and "MX" in tensorParametersB:
        mxScaleTPs.append(tensorParametersB["MX"])
      if mxScaleTPs:
        module.add(writer.computeTailLoopSrdLimit(kernel, mxScaleTPs))
      module.add(emitLsuTailSrdClamp(
          writer, kernel,
          [tensorParametersA["tensorChar"], tensorParametersB["tensorChar"]]
          + [tp["tensorChar"] for tp in mxScaleTPs]))
      if kernel.get("_DualPeriodMXFP8"):
        module.add(_emitDualPeriodTailScalePhase(
            writer, kernel, writer.states.unrollIdx, scaleTiA, scaleTiB))
      if needTailSrdRewind:
        module.add(_emitMultiDUTailSrdRewind(
            writer, kernel, scheduler.config.numUnroll, tiA, tiB, scaleTiA, scaleTiB,
            mainIterSgpr))
    module.add(scheduler.emitTailLoop(writer, kernel))
    module.add(writer.closeLoop(
        kernel, tensorParametersA, tensorParametersB,
        -1, None, emitEndLabelOnly=True))

  scheduler.deallocVgprTiles(writer)

  if unitScaleVgpr >= 0:
      writer.vgprPool.checkIn(unitScaleVgpr)

  return module
